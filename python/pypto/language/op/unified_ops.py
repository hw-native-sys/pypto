# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unified operation dispatch for PyPTO Language DSL.

Provides type-dispatched wrappers that auto-select between tensor and tile
operations based on the input type (Tensor vs Tile). Users can write
``pl.add(a, b)`` instead of explicitly choosing ``pl.tensor.add``
or ``pl.tile.add``.
"""

from collections.abc import Sequence
from typing import Any, Literal, NoReturn, TypeGuard, TypeVar, overload

__all__ = [
    "add",
    "sub",
    "mul",
    "div",
    "part_add",
    "part_mul",
    "part_max",
    "part_min",
    "fmod",
    "fmods",
    "maximum",
    "minimum",
    "exp",
    "log",
    "sin",
    "cos",
    "neg",
    "abs",
    "recip",
    "sqrt",
    "rsqrt",
    "row_expand",
    "row_expand_mul",
    "row_expand_div",
    "row_expand_add",
    "row_expand_sub",
    "row_expand_max",
    "row_expand_min",
    "row_expand_expdif",
    "col_expand",
    "col_expand_mul",
    "col_expand_div",
    "col_expand_sub",
    "col_expand_add",
    "col_expand_max",
    "col_expand_min",
    "col_expand_expdif",
    "concat",
    "expands",
    "reshape",
    "reinterpret_view",
    "transpose",
    "slice",
    "fillpad",
    "fillpad_expand",
    "matmul",
    "dequant",
    "quant",
    "quant_mx",
    "matmul_mx",
    "batch_matmul",
    "matmul_acc",
    "row_max",
    "row_sum",
    "row_min",
    "row_prod",
    "col_sum",
    "col_max",
    "col_min",
    "col_prod",
    "row_argmax",
    "row_argmin",
    "col_argmax",
    "col_argmin",
    "cast",
    "cmp",
    "select",
    "and_",
    "ands",
    "or_",
    "ors",
    "xor",
    "xors",
    "not_",
    "shl",
    "shls",
    "shr",
    "shrs",
    "set_validshape",
    "read",
    "write",
    "assemble",
    "gather_row",
    "scatter_update",
    "sort32",
    "mrgsort",
]

from pypto.ir.utils import (
    _elem_dtype,
    _get_span_or_capture,
    resolve_cast_mode,
    resolve_fixpipe_epilogue,
    resolve_saturation_mode,
)
from pypto.pypto_core import DataType
from pypto.pypto_core import ir as _ir_core
from pypto.pypto_core.ir import AccPhase, AtomicType, CompactMode, PadValue, TensorLayout

from ..typing import BoolLike, IntLike, Reg, Scalar, Tensor, Tile
from . import reg_ops as _reg
from . import tensor_ops as _tensor
from . import tile_ops as _tile

# ---------------------------------------------------------------------------
# TypeVar
# ---------------------------------------------------------------------------

# Bound (not constrained) so concrete subclasses propagate through ``T -> T``
# signatures — ``pl.slice(dist_tensor, ...)`` should return ``DistributedTensor``,
# not get downgraded to plain ``Tensor`` by a constrained ``TypeVar("T", Tensor,
# Tile)``. Mixed-kind two-arg uses (e.g. ``pl.matmul(tensor, tile)``) are still
# caught at runtime by each function's ``isinstance`` dispatch — the runtime
# error is more informative than a constrained-TypeVar type-check failure.
T = TypeVar("T", bound="Tensor | Tile")


def _raise_type_dispatch_error(op_name: str, *args: object) -> NoReturn:
    """Raise TypeError for mixed Tensor/Tile or unsupported argument types.

    Op-name prefix is auto-normalized to ``pl.<op>`` so the message reads
    consistently whether the user invoked the wrapper directly or the DSL
    parser surfaced the error.
    """
    qualified = op_name if op_name.startswith("pl.") else f"pl.{op_name}"
    has_tensor = any(isinstance(a, Tensor) for a in args)
    has_tile = any(isinstance(a, Tile) for a in args)
    types = ", ".join(type(a).__name__ for a in args)
    if op_name == "select":
        raise TypeError(f"{qualified}: expected a MaskReg or Tile condition, got ({types})")
    if has_tensor and has_tile:
        raise TypeError(
            f"{qualified}: cannot mix Tensor and Tile arguments "
            f"({types}). All operands must be the same type "
            f"level — either all Tensor or all Tile"
        )
    if len(args) == 1:
        raise TypeError(f"{qualified}: expected Tensor or Tile, got {types}")
    raise TypeError(f"{qualified}: expected Tensor or Tile operands, got ({types})")


# ---------------------------------------------------------------------------
# Cross-path kwarg guards
#
# These wrappers accept the union of both levels' kwargs, so a kwarg that only
# the *other* dispatch path can honour must raise rather than be dropped: a
# silently discarded ``b_trans`` compiles wrong math, and a discarded scratch
# tile leaves the caller's buffer dead while it still consumes UB budget.
# Only a non-default value raises — spelling out the documented default keeps
# working.
#
# **Every guard in this module raises ``TypeError``**, in both directions: an
# argument the dispatched path cannot honour, and one it requires but did not
# get. Both are "these arguments do not match this overload" — the class CPython
# itself raises for an unexpected keyword or a missing required argument — not a
# bad *value*. Deeper validation reached through these wrappers still raises
# ``ValueError`` (``pypto::ValueError`` from a C++ ``CHECK`` is registered as a
# Python ``ValueError`` subclass), so a direct-API caller guarding a whole call
# should catch both; the split here is only about which layer rejected it.
# The DSL path is unaffected either way: ``ast_parser`` catches ``(TypeError,
# ValueError)`` and re-raises ``InvalidOperationError`` with a span.
# ---------------------------------------------------------------------------

# The ``@overload`` declarations mirror that rule with ``Literal[False]`` /
# ``None`` defaults on the path that cannot honour a kwarg: the documented
# default still type-checks, while a non-default value is rejected statically as
# well as at runtime.

# Remedies for kwargs the Tile dispatch path cannot honour. Module constants so
# the guarded call sites stay one line per kwarg.
_TILE_TRANSPOSE_REMEDY = (
    "At tile level a transposed operand is an explicit zero-copy view, not an op flag: "
    "wrap the operand with pl.tile.transpose_view(...) and pass it directly."
)
_TILE_C_MATRIX_NZ_REMEDY = (
    "The tile matmul result layout is fixed by its Acc tile type; there is no "
    "tile-level equivalent of this tensor-level flag."
)


def _reject_tmp_for_tensor(op_name: str, tmp: Any, param: str = "tmp") -> None:
    """Guard the Tensor path of an op whose Tile form carries a scratch operand."""
    if tmp is not None:
        raise TypeError(
            f"pl.{op_name}: Tensor inputs must not pass {param} — the scratch tile is "
            f"allocated during Tensor-to-Tile lowering"
        )


def _require_tmp_for_tile(op_name: str, tmp: object, requirement: str) -> Tile:
    """Guard the Tile path of an op whose Tile form *requires* a scratch operand.

    The mirror image of ``_reject_tmp_for_tensor``: tile buffer lifetimes are
    user-managed, so the operand the Tensor path must omit is the same one the
    Tile path cannot synthesize. Both directions raise ``TypeError`` — this is a
    wrong-arguments-for-this-overload error, the same class CPython raises for a
    missing required argument, not a bad *value*.

    ``requirement`` completes the sentence "Tile inputs require ..." and carries
    the per-op constraint on the scratch operand. Returns the operand so the call
    site keeps the non-``None`` narrowing the inline ``is None`` check gave it.
    """
    if tmp is None:
        raise TypeError(f"pl.{op_name}: Tile inputs require {requirement}")
    if not isinstance(tmp, Tile):
        raise TypeError(f"pl.{op_name}: the scratch operand must be a Tile, got {type(tmp).__name__}")
    return tmp


# Scratch-operand requirements, shared by the ops that impose the same one.
_TMP_ROW_REDUCTION_REQUIREMENT = (
    "tmp_tile with the same dtype and rank as the input, and every dimension at least as large "
    "as the corresponding input dimension"
)
_TMP_ROW_ARG_REDUCTION_REQUIREMENT = "tmp_tile with exactly the same shape and dtype as the input"
_TMP_COL_ARG_REDUCTION_REQUIREMENT = (
    "tmp_tile with exactly the same shape and dtype as the input — the tile form takes "
    "caller-owned scratch, unlike pl.col_max / pl.col_min"
)


def _tmp_scratch_requirement(op_name: str) -> str:
    """Requirement text for the bitwise ops, whose scratch operand is positional."""
    return f"an explicit scratch tile — call pl.{op_name}(lhs, rhs, tmp) or pl.tile.{op_name}(lhs, rhs, tmp)"


def _reject_unsupported(op_name: str, kind: str, /, **flags: tuple[bool, str]) -> None:
    """Guard one dispatch path against flags only the other path can honour.

    Each entry maps a kwarg name to ``(is_non_default, remedy)``. ``op_name`` and
    ``kind`` are positional-only so neither can collide with a guarded kwarg of
    the same name.

    The rejection runs both ways. Tensor-only flags describe something a tile has
    no place for (an atomic combine needs a global-memory destination); Tile-only
    flags describe on-chip residency (memory spaces, the cube writeback) that a
    Tensor does not name, because its lowering chooses those itself.
    """
    for name, (given, remedy) in flags.items():
        if given:
            raise TypeError(f"pl.{op_name}: '{name}' is not supported for {kind} operands. {remedy}")


def _check_tile_matmul_out_dtype(result: Tile, out_dtype: int | DataType | None) -> None:
    """Accept a Tile-path ``out_dtype`` only when it matches the deduced dtype.

    ``tile.matmul``'s result dtype is fixed by the Cube accumulator, so the only
    honourable request is the one already satisfied. The deduced dtype is read
    off the built call rather than re-deriving the C++ rule here.

    The Tile ``@overload`` narrows ``out_dtype`` to ``DataType | None``, so a raw
    ``int`` dtype code is already a static error; this still accepts one at
    runtime and rejects it, because the DSL parser reaches this wrapper
    dynamically. ``DataType`` exposes no Python int conversion, so an int cannot
    be verified against the deduction — and skipping verification is the very
    defect this guard exists to prevent.
    """
    if out_dtype is None:
        return
    # ``deduced`` is None only if the built call were not tile/tensor-typed, which
    # tile.matmul never produces — the guard just avoids a nonsense "deduced as
    # None" message if that ever changes.
    deduced = _elem_dtype(result.unwrap())
    if deduced is not None and (not isinstance(out_dtype, DataType) or out_dtype != deduced):
        raise TypeError(
            f"pl.matmul: out_dtype={out_dtype} is not supported for Tile operands — the Cube "
            f"accumulator fixes the result dtype, deduced as {deduced} here. Convert the result "
            f"explicitly with pl.cast(result, <dtype>), or let pl.tile.store narrow it on the "
            f"way to GM."
        )


def _is_scalar_like(v: object) -> TypeGuard[Scalar | int | float | _ir_core.Expr]:
    """True for Scalar, Python int/float, or raw Expr with ScalarType.

    Used by the unified arithmetic wrappers so parser-shaped operands
    (raw ``ConstInt`` / ``ConstFloat`` literals, IR scalar Vars, etc.)
    flow through the scalar branch alongside DSL ``Scalar`` and Python
    literals.
    """
    if isinstance(v, (Scalar, int, float)):
        return True
    return isinstance(v, _ir_core.Expr) and isinstance(v.type, _ir_core.ScalarType)


def _int_scalar_like(v: object, op_name: str) -> TypeGuard[int | Scalar | _ir_core.Expr]:
    """Narrow a scalar-like to the integer ops' operand set.

    The bitwise/shift wrappers route a scalar ``rhs`` to their ``*s`` forms,
    whose C++ operands are integer scalars — a ``float`` is a bad value, not
    a missing feature, so it is rejected loudly here (the TypeGuard then
    narrows to the accepted set for the static surface)."""
    if isinstance(v, float):
        raise TypeError(f"pl.{op_name}: bitwise and shift ops take an integer scalar, got a float")
    return _is_scalar_like(v)


def _unify_operand(v: Any) -> Any:
    """Normalize a facade operand for type dispatch.

    Mirrors the parser frontend, whose parse-time typing flows from the arg
    exprs, never from a wrapper class. Returns ``v`` unchanged;
    the round-trip ``_YieldFacade`` (the historical wrapper subclass) is
    deleted, so there is nothing to unwrap here."""
    return v


# The runtime dispatch surface of the unified wrappers: any facade operand,
# Python scalar, or raw scalar-typed ``Expr`` (parser-shaped operands — see
# ``_is_scalar_like``). The overloads advertise the supported pairwise
# combinations; these implementation annotations state the accepted superset
# the dispatch branches narrow over, so pyright keeps checking each branch.
_BinaryOperand = Tensor | Tile | Scalar | int | float | _ir_core.Expr


def _to_scalar_expr(v: Any) -> _ir_core.Expr:
    """Coerce a scalar-like value to an ``Expr``.

    Caller must have already passed ``_is_scalar_like``. ``Scalar`` is
    unwrapped, raw ``Expr`` is returned as-is, and Python ``int`` / ``float``
    are materialized as ``ConstInt`` / ``ConstFloat`` with the parser-pinned
    span (or frame-captured fallback).
    """
    if isinstance(v, Scalar):
        return v.unwrap()
    if isinstance(v, _ir_core.Expr):
        return v
    if isinstance(v, bool):  # bool is an int subclass; reject explicitly
        raise TypeError(f"scalar arithmetic does not accept bool, got {v!r}")
    if isinstance(v, int):
        return _ir_core.ConstInt(v, DataType.INDEX, _get_span_or_capture())
    return _ir_core.ConstFloat(float(v), DataType.DEFAULT_CONST_FLOAT, _get_span_or_capture())


# ---------------------------------------------------------------------------
# Binary arithmetic with scalar auto-dispatch
# ---------------------------------------------------------------------------

# --- add ---


@overload
def add(lhs: Tensor, rhs: Tensor | int | float | Scalar) -> Tensor: ...
@overload
def add(lhs: Tile, rhs: Tile | int | float | Scalar) -> Tile: ...
@overload
def add(lhs: Scalar, rhs: Scalar | int | float) -> Scalar: ...
def add(lhs: object, rhs: object) -> Tensor | Tile | Scalar:
    """Element-wise addition, dispatched by input type."""
    lhs, rhs = _unify_operand(lhs), _unify_operand(rhs)
    if isinstance(lhs, Tensor) and isinstance(rhs, (Tensor, int, float, Scalar, _ir_core.Expr)):
        return _tensor.add(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.add(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, (int, float, Scalar, _ir_core.Expr)):
        return _tile.adds(lhs, rhs)
    if _is_scalar_like(lhs) and _is_scalar_like(rhs):
        return Scalar(expr=_to_scalar_expr(lhs) + _to_scalar_expr(rhs))
    _raise_type_dispatch_error("add", lhs, rhs)


# --- sub ---


@overload
def sub(lhs: Tensor, rhs: Tensor | int | float | Scalar) -> Tensor: ...
@overload
def sub(lhs: Tile, rhs: Tile | int | float | Scalar) -> Tile: ...
@overload
def sub(lhs: Scalar, rhs: Scalar | int | float) -> Scalar: ...
def sub(lhs: object, rhs: object) -> Tensor | Tile | Scalar:
    """Element-wise subtraction, dispatched by input type."""
    lhs, rhs = _unify_operand(lhs), _unify_operand(rhs)
    if isinstance(lhs, Tensor) and isinstance(rhs, (Tensor, int, float, Scalar, _ir_core.Expr)):
        return _tensor.sub(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.sub(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, (int, float, Scalar, _ir_core.Expr)):
        return _tile.subs(lhs, rhs)
    if _is_scalar_like(lhs) and _is_scalar_like(rhs):
        return Scalar(expr=_to_scalar_expr(lhs) - _to_scalar_expr(rhs))
    _raise_type_dispatch_error("sub", lhs, rhs)


# --- mul ---


@overload
def mul(lhs: Tensor, rhs: Tensor | int | float | Scalar) -> Tensor: ...
@overload
def mul(lhs: Tile, rhs: Tile | int | float | Scalar) -> Tile: ...
@overload
def mul(lhs: Scalar, rhs: Scalar | int | float) -> Scalar: ...
def mul(lhs: object, rhs: object) -> Tensor | Tile | Scalar:
    """Element-wise multiplication, dispatched by input type."""
    lhs, rhs = _unify_operand(lhs), _unify_operand(rhs)
    if isinstance(lhs, Tensor) and isinstance(rhs, (Tensor, int, float, Scalar, _ir_core.Expr)):
        return _tensor.mul(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.mul(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, (int, float, Scalar, _ir_core.Expr)):
        return _tile.muls(lhs, rhs)
    if _is_scalar_like(lhs) and _is_scalar_like(rhs):
        return Scalar(expr=_to_scalar_expr(lhs) * _to_scalar_expr(rhs))
    _raise_type_dispatch_error("mul", lhs, rhs)


# --- div ---


@overload
def div(
    lhs: Tensor,
    rhs: Tensor | int | float | Scalar | _ir_core.Expr,
    high_precision: bool = False,
) -> Tensor: ...
@overload
def div(
    lhs: Tile,
    rhs: Tile | int | float | Scalar | _ir_core.Expr,
    high_precision: bool = False,
) -> Tile: ...
@overload
def div(
    lhs: Scalar,
    rhs: Scalar | int | float,
    high_precision: bool = False,
) -> Scalar: ...
def div(lhs: object, rhs: object, high_precision: bool = False) -> Tensor | Tile | Scalar:
    """Element-wise division, dispatched by input type.

    A scalar ``rhs`` against a Tile dispatches to ``tile.divs``.

    Args:
        high_precision: Select PTOAS's high-precision divide. Available for
            Tensor/Tensor and Tile/Tile only -- a scalar divisor has no
            high-precision form, so passing it there raises rather than silently
            falling back. Honoured only on A5: A2/A3 PTO-ISA ignores it and
            returns the default result, which compilation warns about.
    """
    lhs, rhs = _unify_operand(lhs), _unify_operand(rhs)
    if isinstance(lhs, Tensor) and isinstance(rhs, (Tensor, int, float, Scalar, _ir_core.Expr)):
        return _tensor.div(lhs, rhs, high_precision=high_precision)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.div(lhs, rhs, high_precision=high_precision)
    if isinstance(lhs, Tile) and isinstance(rhs, (int, float, Scalar, _ir_core.Expr)):
        if high_precision:
            raise TypeError("pl.div: high_precision requires a Tile rhs")
        return _tile.divs(lhs, rhs)
    if _is_scalar_like(lhs) and _is_scalar_like(rhs):
        if high_precision:
            raise TypeError("pl.div: high_precision is only supported for Tensor or Tile division")
        return Scalar(expr=_to_scalar_expr(lhs) / _to_scalar_expr(rhs))
    _raise_type_dispatch_error("div", lhs, rhs)


# --- part_add / part_mul / part_max / part_min ---
# Partial-combine binary ops: tensor-tensor or tile-tile only (no scalar form).


@overload
def part_add(lhs: Tensor, rhs: Tensor) -> Tensor: ...
@overload
def part_add(lhs: Tile, rhs: Tile) -> Tile: ...
def part_add(lhs: object, rhs: object) -> Tensor | Tile:
    """Partial element-wise add, dispatched by input type."""
    lhs, rhs = _unify_operand(lhs), _unify_operand(rhs)
    if isinstance(lhs, Tensor) and isinstance(rhs, Tensor):
        return _tensor.part_add(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.part_add(lhs, rhs)
    _raise_type_dispatch_error("part_add", lhs, rhs)


@overload
def part_mul(lhs: Tensor, rhs: Tensor) -> Tensor: ...
@overload
def part_mul(lhs: Tile, rhs: Tile) -> Tile: ...
def part_mul(lhs: object, rhs: object) -> Tensor | Tile:
    """Partial element-wise multiply, dispatched by input type."""
    lhs, rhs = _unify_operand(lhs), _unify_operand(rhs)
    if isinstance(lhs, Tensor) and isinstance(rhs, Tensor):
        return _tensor.part_mul(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.part_mul(lhs, rhs)
    _raise_type_dispatch_error("part_mul", lhs, rhs)


@overload
def part_max(lhs: Tensor, rhs: Tensor) -> Tensor: ...
@overload
def part_max(lhs: Tile, rhs: Tile) -> Tile: ...
def part_max(lhs: object, rhs: object) -> Tensor | Tile:
    """Partial element-wise max, dispatched by input type."""
    lhs, rhs = _unify_operand(lhs), _unify_operand(rhs)
    if isinstance(lhs, Tensor) and isinstance(rhs, Tensor):
        return _tensor.part_max(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.part_max(lhs, rhs)
    _raise_type_dispatch_error("part_max", lhs, rhs)


@overload
def part_min(lhs: Tensor, rhs: Tensor) -> Tensor: ...
@overload
def part_min(lhs: Tile, rhs: Tile) -> Tile: ...
def part_min(lhs: object, rhs: object) -> Tensor | Tile:
    """Partial element-wise min, dispatched by input type."""
    lhs, rhs = _unify_operand(lhs), _unify_operand(rhs)
    if isinstance(lhs, Tensor) and isinstance(rhs, Tensor):
        return _tensor.part_min(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.part_min(lhs, rhs)
    _raise_type_dispatch_error("part_min", lhs, rhs)


# --- fmod ---


@overload
def fmod(
    lhs: Tensor,
    rhs: Tensor | int | float | Scalar,
    high_precision: Literal[False] = False,
) -> Tensor: ...
@overload
def fmod(lhs: Tile, rhs: Tile | int | float | Scalar, high_precision: bool = False) -> Tile: ...
def fmod(lhs: object, rhs: object, high_precision: bool = False) -> Tensor | Tile:
    """Element-wise truncating remainder, dispatched by input type.

    Matches ``torch.fmod`` (the remainder takes the sign of the dividend).
    ``high_precision`` is available only for the tile-tile form, and is honoured
    only on A5: A2/A3 PTO-ISA ignores it and returns the default result, which
    compilation warns about.
    """
    lhs, rhs = _unify_operand(lhs), _unify_operand(rhs)
    if isinstance(lhs, Tensor) and isinstance(rhs, (Tensor, int, float, Scalar, _ir_core.Expr)):
        if high_precision:
            raise TypeError("pl.fmod: high_precision is supported only for Tile operands")
        return _tensor.fmod(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.fmod(lhs, rhs, high_precision=high_precision)
    if isinstance(lhs, Tile) and isinstance(rhs, (int, float, Scalar, _ir_core.Expr)):
        if high_precision:
            raise TypeError("pl.fmod: high_precision requires a Tile rhs")
        return _tile.fmods(lhs, rhs)
    _raise_type_dispatch_error("fmod", lhs, rhs)


# --- fmods ---


@overload
def fmods(lhs: Tensor, rhs: int | float | Scalar) -> Tensor: ...
@overload
def fmods(lhs: Tile, rhs: int | float | Scalar) -> Tile: ...
def fmods(lhs: object, rhs: int | float | Scalar) -> Tensor | Tile:
    """Element-wise truncating remainder with a scalar, dispatched by input type."""
    lhs, rhs = _unify_operand(lhs), _unify_operand(rhs)
    if isinstance(lhs, Tensor):
        return _tensor.fmods(lhs, rhs)
    if isinstance(lhs, Tile):
        return _tile.fmods(lhs, rhs)
    _raise_type_dispatch_error("fmods", lhs, rhs)


# ---------------------------------------------------------------------------
# Simple overlapping ops (dispatch on first arg type)
# ---------------------------------------------------------------------------


@overload
def maximum(lhs: Tensor, rhs: Tensor | int | float | Scalar) -> Tensor: ...
@overload
def maximum(lhs: Tile, rhs: Tile | int | float | Scalar) -> Tile: ...
def maximum(lhs: object, rhs: object) -> Tensor | Tile:
    """Element-wise maximum, dispatched by input type."""
    lhs, rhs = _unify_operand(lhs), _unify_operand(rhs)
    if isinstance(lhs, Tensor) and isinstance(rhs, (Tensor, int, float, Scalar, _ir_core.Expr)):
        return _tensor.maximum(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.maximum(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, (int, float, Scalar, _ir_core.Expr)):
        return _tile.maximums(lhs, rhs)
    _raise_type_dispatch_error("maximum", lhs, rhs)


@overload
def minimum(lhs: Tensor, rhs: Tensor | int | float | Scalar) -> Tensor: ...
@overload
def minimum(lhs: Tile, rhs: Tile | int | float | Scalar) -> Tile: ...
def minimum(lhs: object, rhs: object) -> Tensor | Tile:
    """Element-wise minimum, dispatched by input type."""
    lhs, rhs = _unify_operand(lhs), _unify_operand(rhs)
    if isinstance(lhs, Tensor) and isinstance(rhs, (Tensor, int, float, Scalar, _ir_core.Expr)):
        return _tensor.minimum(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.minimum(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, (int, float, Scalar, _ir_core.Expr)):
        return _tile.minimums(lhs, rhs)
    _raise_type_dispatch_error("minimum", lhs, rhs)


@overload
def exp(input: Tensor) -> Tensor: ...
@overload
def exp(input: Tile) -> Tile: ...
def exp(input: object) -> Tensor | Tile:
    """Element-wise exponential, dispatched by input type."""
    input = _unify_operand(input)
    if isinstance(input, Tensor):
        return _tensor.exp(input)
    if isinstance(input, Tile):
        return _tile.exp(input)
    _raise_type_dispatch_error("exp", input)


@overload
def log(input: Tensor, high_precision: bool = False) -> Tensor: ...
@overload
def log(input: Tile, high_precision: bool = False) -> Tile: ...
def log(input: object, high_precision: bool = False) -> Tensor | Tile:
    """Element-wise natural logarithm, dispatched by input type.

    Args:
        input: Input tensor or tile.
        high_precision: Select PTOAS's high-precision logarithm mode. Honoured
            only on A5: A2/A3 PTO-ISA ignores it and returns the default result,
            which compilation warns about.
    """
    input = _unify_operand(input)
    if isinstance(input, Tensor):
        return _tensor.log(input, high_precision=high_precision)
    if isinstance(input, Tile):
        return _tile.log(input, high_precision=high_precision)
    _raise_type_dispatch_error("log", input)


@overload
def sin(input: Tensor) -> Tensor: ...
@overload
def sin(input: Tile) -> Tile: ...
def sin(input: object) -> Tensor | Tile:
    """Element-wise sine (input in radians), dispatched by input type. FP32 only."""
    if isinstance(input, Tensor):
        return _tensor.sin(input)
    if isinstance(input, Tile):
        return _tile.sin(input)
    raise TypeError(f"pl.sin: expected Tensor or Tile, got {type(input).__name__}")


@overload
def cos(input: Tensor) -> Tensor: ...
@overload
def cos(input: Tile) -> Tile: ...
def cos(input: object) -> Tensor | Tile:
    """Element-wise cosine (input in radians), dispatched by input type. FP32 only."""
    if isinstance(input, Tensor):
        return _tensor.cos(input)
    if isinstance(input, Tile):
        return _tile.cos(input)
    raise TypeError(f"pl.cos: expected Tensor or Tile, got {type(input).__name__}")


@overload
def neg(input: Tensor) -> Tensor: ...
@overload
def neg(input: Tile) -> Tile: ...
def neg(input: object) -> Tensor | Tile:
    """Element-wise negation, dispatched by input type."""
    input = _unify_operand(input)
    if isinstance(input, Tensor):
        return _tensor.neg(input)
    if isinstance(input, Tile):
        return _tile.neg(input)
    _raise_type_dispatch_error("neg", input)


@overload
def abs(input: Tensor) -> Tensor: ...
@overload
def abs(input: Tile) -> Tile: ...
def abs(input: object) -> Tensor | Tile:
    """Element-wise absolute value, dispatched by input type."""
    input = _unify_operand(input)
    if isinstance(input, Tensor):
        return _tensor.abs(input)
    if isinstance(input, Tile):
        return _tile.abs(input)
    _raise_type_dispatch_error("abs", input)


@overload
def recip(input: Tensor, high_precision: bool = False) -> Tensor: ...
@overload
def recip(input: Tile, high_precision: bool = False) -> Tile: ...
def recip(input: object, high_precision: bool = False) -> Tensor | Tile:
    """Element-wise reciprocal (1/x), dispatched by input type.

    Args:
        input: Input tensor or tile
        high_precision: Whether to select PTOAS's high-precision reciprocal mode
            (FP16/FP32 only). Honoured only on A5: A2/A3 PTO-ISA ignores it and
            returns the default result, which compilation warns about.
    """
    input = _unify_operand(input)
    if isinstance(input, Tensor):
        return _tensor.recip(input, high_precision=high_precision)
    if isinstance(input, Tile):
        return _tile.recip(input, high_precision=high_precision)
    _raise_type_dispatch_error("recip", input)


@overload
def sqrt(input: Tensor) -> Tensor: ...
@overload
def sqrt(input: Tile) -> Tile: ...
def sqrt(input: object) -> Tensor | Tile:
    """Element-wise square root, dispatched by input type."""
    input = _unify_operand(input)
    if isinstance(input, Tensor):
        return _tensor.sqrt(input)
    return _tile.sqrt(input)  # type: ignore[reportArgumentType]  # out-of-contract delegates to the callee's own loud rejection


@overload
def rsqrt(input: Tensor, high_precision: bool = ..., *, tmp: None = ...) -> Tensor: ...
@overload
def rsqrt(input: Tile, high_precision: Literal[False] = False, *, tmp: None = None) -> Tile: ...
@overload
def rsqrt(input: Tile, high_precision: Literal[True], *, tmp: Tile) -> Tile: ...
def rsqrt(input: object, high_precision: bool = False, *, tmp: Tile | None = None) -> Tensor | Tile:
    """Element-wise reciprocal square root with explicit precision selection.

    ``high_precision`` defaults to False on both paths. Tensor lowering allocates
    scratch automatically. Tile callers must provide ``tmp`` when requesting
    high precision and omit it in default mode; scratch alone never selects precision.
    """
    input = _unify_operand(input)
    if isinstance(input, Tensor):
        _reject_tmp_for_tensor("rsqrt", tmp, "tmp")
        return _tensor.rsqrt(input, high_precision=high_precision)
    if isinstance(input, Tile):
        if high_precision:
            if tmp is None:
                raise ValueError("tile.rsqrt: high_precision=True requires a tmp tile")
            return _tile.rsqrt(input, tmp=tmp, high_precision=True)
        if tmp is not None:
            raise ValueError("tile.rsqrt: tmp requires high_precision=True")
        return _tile.rsqrt(input)
    raise TypeError(f"pl.rsqrt: expected Tensor or Tile, got {type(input).__name__}")


@overload
def row_expand_mul(lhs: Tensor, rhs: Tensor) -> Tensor: ...
@overload
def row_expand_mul(lhs: Tile, rhs: Tile) -> Tile: ...
def row_expand_mul(lhs: object, rhs: object) -> Tensor | Tile:
    """Row-wise broadcast multiplication, dispatched by input type."""
    if isinstance(lhs, Tensor) and isinstance(rhs, Tensor):
        return _tensor.row_expand_mul(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.row_expand_mul(lhs, rhs)
    _raise_type_dispatch_error("row_expand_mul", lhs, rhs)


@overload
def row_expand_div(lhs: Tensor, rhs: Tensor) -> Tensor: ...
@overload
def row_expand_div(lhs: Tile, rhs: Tile) -> Tile: ...
def row_expand_div(lhs: object, rhs: object) -> Tensor | Tile:
    """Row-wise broadcast division, dispatched by input type."""
    if isinstance(lhs, Tensor) and isinstance(rhs, Tensor):
        return _tensor.row_expand_div(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.row_expand_div(lhs, rhs)
    _raise_type_dispatch_error("row_expand_div", lhs, rhs)


@overload
def col_expand_mul(lhs: Tensor, rhs: Tensor) -> Tensor: ...
@overload
def col_expand_mul(lhs: Tile, rhs: Tile) -> Tile: ...
def col_expand_mul(lhs: object, rhs: object) -> Tensor | Tile:
    """Column-wise broadcast multiplication, dispatched by input type."""
    if isinstance(lhs, Tensor) and isinstance(rhs, Tensor):
        return _tensor.col_expand_mul(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.col_expand_mul(lhs, rhs)
    _raise_type_dispatch_error("col_expand_mul", lhs, rhs)


@overload
def row_expand(lhs: Tensor, rhs: Tensor) -> Tensor: ...
@overload
def row_expand(lhs: Tile, rhs: Tile) -> Tile: ...
def row_expand(lhs: object, rhs: object) -> Tensor | Tile:
    """Row-wise expansion, dispatched by input type."""
    if isinstance(lhs, Tensor) and isinstance(rhs, Tensor):
        return _tensor.row_expand(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.row_expand(lhs, rhs)
    _raise_type_dispatch_error("row_expand", lhs, rhs)


@overload
def row_expand_add(lhs: Tensor, rhs: Tensor) -> Tensor: ...
@overload
def row_expand_add(lhs: Tile, rhs: Tile, tmp: Tile | None = None) -> Tile: ...
def row_expand_add(lhs: object, rhs: object, tmp: Tile | None = None) -> Tensor | Tile:
    """Row-wise broadcast addition; ``tmp`` is available only for Tile inputs."""
    if isinstance(lhs, Tensor) and isinstance(rhs, Tensor):
        _reject_tmp_for_tensor("row_expand_add", tmp)
        return _tensor.row_expand_add(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.row_expand_add(lhs, rhs, tmp)
    _raise_type_dispatch_error("row_expand_add", lhs, rhs)


@overload
def row_expand_sub(lhs: Tensor, rhs: Tensor) -> Tensor: ...
@overload
def row_expand_sub(lhs: Tile, rhs: Tile) -> Tile: ...
def row_expand_sub(lhs: object, rhs: object) -> Tensor | Tile:
    """Row-wise broadcast subtraction, dispatched by input type."""
    if isinstance(lhs, Tensor) and isinstance(rhs, Tensor):
        return _tensor.row_expand_sub(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.row_expand_sub(lhs, rhs)
    _raise_type_dispatch_error("row_expand_sub", lhs, rhs)


@overload
def col_expand(lhs: Tensor, rhs: Tensor) -> Tensor: ...
@overload
def col_expand(lhs: Tile, rhs: Tile) -> Tile: ...
def col_expand(lhs: object, rhs: object) -> Tensor | Tile:
    """Column-wise expansion, dispatched by input type."""
    if isinstance(lhs, Tensor) and isinstance(rhs, Tensor):
        return _tensor.col_expand(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.col_expand(lhs, rhs)
    _raise_type_dispatch_error("col_expand", lhs, rhs)


@overload
def col_expand_div(lhs: Tensor, rhs: Tensor) -> Tensor: ...
@overload
def col_expand_div(lhs: Tile, rhs: Tile) -> Tile: ...
def col_expand_div(lhs: object, rhs: object) -> Tensor | Tile:
    """Column-wise broadcast division, dispatched by input type."""
    if isinstance(lhs, Tensor) and isinstance(rhs, Tensor):
        return _tensor.col_expand_div(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.col_expand_div(lhs, rhs)
    _raise_type_dispatch_error("col_expand_div", lhs, rhs)


@overload
def col_expand_sub(lhs: Tensor, rhs: Tensor) -> Tensor: ...
@overload
def col_expand_sub(lhs: Tile, rhs: Tile) -> Tile: ...
def col_expand_sub(lhs: object, rhs: object) -> Tensor | Tile:
    """Column-wise broadcast subtraction, dispatched by input type."""
    if isinstance(lhs, Tensor) and isinstance(rhs, Tensor):
        return _tensor.col_expand_sub(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.col_expand_sub(lhs, rhs)
    _raise_type_dispatch_error("col_expand_sub", lhs, rhs)


@overload
def col_expand_add(lhs: Tensor, rhs: Tensor) -> Tensor: ...
@overload
def col_expand_add(lhs: Tile, rhs: Tile) -> Tile: ...
def col_expand_add(lhs: object, rhs: object) -> Tensor | Tile:
    """Column-wise broadcast addition, dispatched by input type."""
    if isinstance(lhs, Tensor) and isinstance(rhs, Tensor):
        return _tensor.col_expand_add(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.col_expand_add(lhs, rhs)
    _raise_type_dispatch_error("col_expand_add", lhs, rhs)


@overload
def row_expand_max(lhs: Tensor, rhs: Tensor) -> Tensor: ...
@overload
def row_expand_max(lhs: Tile, rhs: Tile) -> Tile: ...
def row_expand_max(lhs: object, rhs: object) -> Tensor | Tile:
    """Row-wise broadcast maximum, dispatched by input type."""
    if isinstance(lhs, Tensor) and isinstance(rhs, Tensor):
        return _tensor.row_expand_max(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.row_expand_max(lhs, rhs)
    _raise_type_dispatch_error("row_expand_max", lhs, rhs)


@overload
def row_expand_min(lhs: Tensor, rhs: Tensor) -> Tensor: ...
@overload
def row_expand_min(lhs: Tile, rhs: Tile) -> Tile: ...
def row_expand_min(lhs: object, rhs: object) -> Tensor | Tile:
    """Row-wise broadcast minimum, dispatched by input type."""
    if isinstance(lhs, Tensor) and isinstance(rhs, Tensor):
        return _tensor.row_expand_min(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.row_expand_min(lhs, rhs)
    _raise_type_dispatch_error("row_expand_min", lhs, rhs)


@overload
def row_expand_expdif(lhs: Tensor, rhs: Tensor) -> Tensor: ...
@overload
def row_expand_expdif(lhs: Tile, rhs: Tile) -> Tile: ...
def row_expand_expdif(lhs: object, rhs: object) -> Tensor | Tile:
    """Row-wise exp-diff (exp(lhs - rhs) with per-row scalar), dispatched by input type."""
    if isinstance(lhs, Tensor) and isinstance(rhs, Tensor):
        return _tensor.row_expand_expdif(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.row_expand_expdif(lhs, rhs)
    _raise_type_dispatch_error("row_expand_expdif", lhs, rhs)


@overload
def col_expand_max(lhs: Tensor, rhs: Tensor) -> Tensor: ...
@overload
def col_expand_max(lhs: Tile, rhs: Tile) -> Tile: ...
def col_expand_max(lhs: object, rhs: object) -> Tensor | Tile:
    """Column-wise broadcast maximum, dispatched by input type."""
    if isinstance(lhs, Tensor) and isinstance(rhs, Tensor):
        return _tensor.col_expand_max(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.col_expand_max(lhs, rhs)
    _raise_type_dispatch_error("col_expand_max", lhs, rhs)


@overload
def col_expand_min(lhs: Tensor, rhs: Tensor) -> Tensor: ...
@overload
def col_expand_min(lhs: Tile, rhs: Tile) -> Tile: ...
def col_expand_min(lhs: object, rhs: object) -> Tensor | Tile:
    """Column-wise broadcast minimum, dispatched by input type."""
    if isinstance(lhs, Tensor) and isinstance(rhs, Tensor):
        return _tensor.col_expand_min(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.col_expand_min(lhs, rhs)
    _raise_type_dispatch_error("col_expand_min", lhs, rhs)


@overload
def col_expand_expdif(lhs: Tensor, rhs: Tensor) -> Tensor: ...
@overload
def col_expand_expdif(lhs: Tile, rhs: Tile) -> Tile: ...
def col_expand_expdif(lhs: object, rhs: object) -> Tensor | Tile:
    """Column-wise exp-diff (exp(lhs - rhs) with per-column scalar), dispatched by input type."""
    if isinstance(lhs, Tensor) and isinstance(rhs, Tensor):
        return _tensor.col_expand_expdif(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.col_expand_expdif(lhs, rhs)
    _raise_type_dispatch_error("col_expand_expdif", lhs, rhs)


@overload
def expands(target: Tensor, scalar: int | float | Scalar) -> Tensor: ...
@overload
def expands(target: Tile, scalar: int | float | Scalar) -> Tile: ...
def expands(target: object, scalar: int | float | Scalar) -> Tensor | Tile:
    """Expand scalar to target shape, dispatched by target type.

    Note the argument order: the value being broadcast is the *second* argument.
    ``target`` supplies the shape and dtype; it is not read.

    Args:
        target: Value whose shape the scalar is broadcast to.
        scalar: Value to broadcast into every element.
    """
    if isinstance(target, Tensor):
        return _tensor.expands(target, scalar)
    return _tile.expands(
        target,  # type: ignore[reportArgumentType]  # out-of-contract delegates to the callee's own loud rejection
        scalar,
    )


@overload
def reshape(input: Tensor, shape: Sequence[IntLike]) -> Tensor: ...
@overload
def reshape(input: Tile, shape: Sequence[IntLike]) -> Tile: ...
def reshape(input: object, shape: Sequence[IntLike]) -> Tensor | Tile:
    """Reshape operation, dispatched by input type.

    A reshape is a zero-copy view, so it never widens the valid region: the
    result holds real data in exactly the cells the input did, re-expressed in
    ``shape``. Because a valid region is an origin-anchored box, not every input
    region survives a repartition — reshaping a region that no box of ``shape``
    can describe is rejected rather than silently rounded up to fully valid.
    Reshapes that only add or drop fully-valid unit axes always work, as does a
    region occupying a contiguous prefix of the buffer.
    """
    if isinstance(input, Tensor):
        return _tensor.reshape(input, shape)
    return _tile.reshape(
        input,  # type: ignore[reportArgumentType]  # out-of-contract delegates to the callee's own loud rejection
        shape,
    )


@overload
def reinterpret_view(
    data: Tensor,
    dtype: DataType,
    *,
    shape: Sequence[IntLike] | None = None,
    attrs: dict[str, Any] | None = None,
) -> Tensor: ...
@overload
def reinterpret_view(
    data: Tile,
    dtype: DataType,
    *,
    shape: Sequence[IntLike] | None = None,
    attrs: dict[str, Any] | None = None,
) -> Tile: ...
def reinterpret_view(
    data: object,
    dtype: DataType,
    *,
    shape: Sequence[IntLike] | None = None,
    attrs: dict[str, Any] | None = None,
) -> Tensor | Tile:
    """Reinterpret the same bytes with a different dtype.

    Either packed FP4 format <-> UINT8/INT8 preserves the carrier shape. On A5, InCore
    tensor and tile aliases require dense address-backed 2D row-major Vec
    storage, a static UB offset, and PYPTO or DSA_RP memory planning.
    Reshape the byte view separately; orchestration tensor aliases are unsupported.

    Args:
        data: Input tensor or tile.
        dtype: Target element dtype, which must differ from the source dtype.
        shape: Optional byte-equivalent target shape. When omitted, the
            physically contiguous dimension is scaled according to the
            source/target dtype byte ratio.
        attrs: Machine-only call attrs (e.g. ``pipeline_membership``)
            round-tripped through the printer — forwarded to the
            tensor/tile facades.

    Returns:
        A zero-copy view of the same kind as ``data``.
    """
    if isinstance(data, Tensor):
        return _tensor.reinterpret_view(data, dtype, shape=shape, attrs=attrs)
    return _tile.reinterpret_view(
        data,  # type: ignore[reportArgumentType]  # out-of-contract delegates to the callee's own loud rejection
        dtype,
        shape=shape,
        attrs=attrs,
    )  # out-of-contract delegates to the callee's own loud rejection


@overload
def transpose(input: Tensor, axis1: int, axis2: int) -> Tensor: ...
@overload
def transpose(input: Tile, axis1: int, axis2: int) -> Tile: ...
def transpose(input: object, axis1: int, axis2: int) -> Tensor | Tile:
    """Transpose operation, dispatched by input type.

    Args:
        input: Value to transpose.
        axis1: First axis to exchange. Must be a compile-time constant; negative
            indexing is supported.
        axis2: Second axis to exchange. Must differ from ``axis1`` after negative
            indexing is resolved -- naming the same axis twice is rejected, not
            treated as a no-op.
    """
    if isinstance(input, Tensor):
        return _tensor.transpose(input, axis1, axis2)
    return _tile.transpose(
        input,  # type: ignore[reportArgumentType]  # out-of-contract delegates to the callee's own loud rejection
        axis1,
        axis2,
    )


@overload
def concat(src0: Tensor, src1: Tensor) -> Tensor: ...
@overload
def concat(src0: Tile, src1: Tile) -> Tile: ...
def concat(src0: object, src1: object) -> Tensor | Tile:
    """Column-wise concatenation, dispatched by input type."""
    if isinstance(src0, Tensor) and isinstance(src1, Tensor):
        return _tensor.concat(src0, src1)
    if isinstance(src0, Tile) and isinstance(src1, Tile):
        return _tile.concat(src0, src1)
    _raise_type_dispatch_error("concat", src0, src1)


@overload
def slice(
    input: Tensor,
    shape: Sequence[IntLike],
    offset: Sequence[IntLike],
    valid_shape: Sequence[IntLike] | None = None,
    drop_dims: Sequence[int | _ir_core.Expr] | None = None,
    pad_value: PadValue | int | float | None = None,
    clamp: bool = False,
) -> Tensor: ...
@overload
def slice(
    input: Tile,
    shape: Sequence[IntLike],
    offset: Sequence[IntLike],
    valid_shape: Sequence[IntLike] | None = None,
    drop_dims: Sequence[int | _ir_core.Expr] | None = None,
    pad_value: PadValue | int | float | None = None,
    clamp: bool = False,
) -> Tile: ...
def slice(
    input: object,
    shape: Sequence[IntLike],
    offset: Sequence[IntLike],
    valid_shape: Sequence[IntLike] | None = None,
    drop_dims: Sequence[int | _ir_core.Expr] | None = None,
    pad_value: PadValue | int | float | None = None,
    clamp: bool = False,
) -> Tensor | Tile:
    """Slice operation, dispatched by input type.

    The slice is never valid where the source is not: the source's valid region,
    shifted by ``offset`` and cut to the window, bounds the result.

    ``drop_dims`` lists axes to erase from the result type (numpy-style rank
    reduction); each must be a static unit dim of ``shape`` that is still fully
    valid after that intersection. ``None`` / ``[]`` drops nothing.

    ``pad_value`` sets the padding mode for elements outside the effective valid
    region, on either path. ``None`` carries the source's mode through. Accepts
    ``PadValue.zero`` / ``PadValue.max`` / ``PadValue.min``, or the literal
    sugars ``0``, ``math.inf``, ``-math.inf`` (same spelling as [`fillpad`][pypto.language.fillpad]).
    It only bites when the valid region is smaller than ``shape`` — which an
    explicit ``valid_shape``, a partially-valid source, or (Tensor-only)
    ``clamp=True`` can each bring about; passing it otherwise warns.

    ``clamp`` sanctions a window that runs off the end of the source: by default
    the slice asserts ``offset + shape`` stays inside the source and is rejected
    when that provably fails, whereas ``clamp=True`` lets the window overhang and
    cuts the valid region back to the source edge. It is only available on a
    Tensor — an on-chip tile window has nothing that could clamp it.
    """
    if isinstance(input, Tensor):
        return _tensor.slice(input, shape, offset, valid_shape, drop_dims, pad_value, clamp=clamp)
    if isinstance(input, Tile):
        if clamp:
            raise TypeError(
                "pl.slice: clamp=True is not supported for a Tile. An on-chip window has no "
                "clamping mechanism, so offset + shape must stay inside the source tile. "
                "Clamp the read at the tensor boundary instead — pl.load(..., clamp=True) or "
                "pl.slice(tensor, ..., clamp=True) — and slice the resulting tile in bounds."
            )
        return _tile.slice(input, shape, offset, valid_shape, drop_dims, pad_value)
    raise TypeError(f"pl.slice: expected Tensor or Tile, got {type(input).__name__}")


@overload
def fillpad(value: Tensor, pad_value: PadValue | int | float = PadValue.zero) -> Tensor: ...
@overload
def fillpad(value: Tile, pad_value: PadValue | int | float = PadValue.zero) -> Tile: ...
def fillpad(value: object, pad_value: PadValue | int | float = PadValue.zero) -> Tensor | Tile:
    """Fill invalid elements, dispatched by input type.

    ``pad_value`` accepts the ``PadValue`` enum or the literal sugars ``0``,
    ``math.inf``, ``-math.inf``. Other values raise — the hardware only
    supports the three padding modes.
    """
    if isinstance(value, Tensor):
        return _tensor.fillpad(value, pad_value)
    return _tile.fillpad(
        value,  # type: ignore[reportArgumentType]  # out-of-contract delegates to the callee's own loud rejection
        pad_value,
    )


@overload
def fillpad_expand(
    value: Tensor, shape: Sequence[IntLike], pad_value: PadValue | int | float = PadValue.zero
) -> Tensor: ...
@overload
def fillpad_expand(
    value: Tile, shape: Sequence[IntLike], pad_value: PadValue | int | float = PadValue.zero
) -> Tile: ...
def fillpad_expand(
    value: object, shape: Sequence[IntLike], pad_value: PadValue | int | float = PadValue.zero
) -> Tensor | Tile:
    """Copy a smaller source into a larger destination, padding the rest.

    Dispatched by input type. The destination ``shape`` may be larger than the
    source in either dimension; the source's valid region is copied into the
    top-left of the destination and every other element is filled with
    ``pad_value`` (``PadValue`` enum or the literal sugars ``0``, ``math.inf``,
    ``-math.inf``).
    """
    if isinstance(value, Tensor):
        return _tensor.fillpad_expand(value, shape, pad_value)
    return _tile.fillpad_expand(
        value,  # type: ignore[reportArgumentType]  # out-of-contract delegates to the callee's own loud rejection
        shape,
        pad_value,
    )


# ---------------------------------------------------------------------------
# Different-signature ops (accept superset of kwargs)
# ---------------------------------------------------------------------------


@overload
def quant(src: Tensor, scale: Tensor, offset: Tensor | None = ...) -> Tensor: ...
@overload
def quant(src: Tile, scale: Tile, offset: Tile | None = ...) -> Tile: ...
def quant(src: object, scale: object, offset: object = None) -> Tensor | Tile:
    """Quantize FP32 to signed INT8 or, with per-row offsets, UINT8 on Ascend950."""
    if (
        isinstance(src, Tensor)
        and isinstance(scale, Tensor)
        and (offset is None or isinstance(offset, Tensor))
    ):
        return _tensor.quant(src, scale, offset)
    if isinstance(src, Tile) and isinstance(scale, Tile) and (offset is None or isinstance(offset, Tile)):
        return _tile.quant(src, scale, offset)
    _raise_type_dispatch_error("quant", src, scale, offset)


@overload
def dequant(src: Tensor, scale: Tensor, offset: Tensor) -> Tensor: ...
@overload
def dequant(src: Tile, scale: Tile, offset: Tile) -> Tile: ...
def dequant(src: object, scale: object, offset: object) -> Tensor | Tile:
    """Dequantize INT8 or INT16 to FP32 using per-row offsets and scales on targets supporting TDEQUANT."""
    if isinstance(src, Tensor) and isinstance(scale, Tensor) and isinstance(offset, Tensor):
        return _tensor.dequant(src, scale, offset)
    if isinstance(src, Tile) and isinstance(scale, Tile) and isinstance(offset, Tile):
        return _tile.dequant(src, scale, offset)
    _raise_type_dispatch_error("dequant", src, scale, offset)


@overload
def quant_mx(
    src: Tensor, *, group_axis: int, dtype: DataType = ..., quant_scale_alg: str = ...
) -> tuple[Tensor, Tensor]: ...
@overload
def quant_mx(
    src: Tile, *, group_axis: int, dtype: DataType = ..., quant_scale_alg: str = ...
) -> tuple[Tile, Tile]: ...


def quant_mx(
    src: object, group_axis: int, dtype: DataType = DataType.FP8E4M3FN, quant_scale_alg: str = "ocp"
) -> tuple[Tensor, Tensor] | tuple[Tile, Tile]:
    """MXFP8/MXFP4 quantization, dispatched for GM tensors and tiles.

    Available as ``pl.mx.quant_mx`` on backends declaring ``ir.mx_quant``.

    Tensor calls materialize data and correctly laid-out scale tensors in GM;
    tile calls retain the existing on-chip behavior. Both forms use
    ``group_axis=1`` for A-oriented input and ``group_axis=0`` for B-oriented
    input. ``dtype=FP8E5M2`` requires OCP scaling on A5.
    """
    if isinstance(src, Tensor):
        return _tensor.quant_mx(src, group_axis=group_axis, dtype=dtype, quant_scale_alg=quant_scale_alg)
    if isinstance(src, Tile):
        return _tile.quant_mx(src, group_axis=group_axis, dtype=dtype, quant_scale_alg=quant_scale_alg)
    _raise_type_dispatch_error("quant_mx", src)


@overload
def matmul_mx(lhs: Tensor, lhs_scale: Tensor, rhs: Tensor, rhs_scale: Tensor) -> Tensor: ...
@overload
def matmul_mx(
    lhs: Tile,
    lhs_scale: Tile,
    rhs: Tile,
    rhs_scale: Tile,
    *,
    acc_phase: AccPhase = ...,
) -> Tile: ...


def matmul_mx(
    lhs: object,
    lhs_scale: object,
    rhs: object,
    rhs_scale: object,
    *,
    acc_phase: AccPhase = AccPhase.Unspecified,
) -> Tensor | Tile:
    """MXFP8/MXFP4 matrix multiplication with an optional tile accumulator phase."""

    if (
        isinstance(lhs, Tensor)
        and isinstance(lhs_scale, Tensor)
        and isinstance(rhs, Tensor)
        and isinstance(rhs_scale, Tensor)
    ):
        if acc_phase != AccPhase.Unspecified:
            raise ValueError("matmul_mx acc_phase requires Tile operands")
        return _tensor.matmul_mx(lhs, lhs_scale, rhs, rhs_scale)
    if (
        isinstance(lhs, Tile)
        and isinstance(lhs_scale, Tile)
        and isinstance(rhs, Tile)
        and isinstance(rhs_scale, Tile)
    ):
        return _tile.matmul_mx(lhs, lhs_scale, rhs, rhs_scale, acc_phase=acc_phase)
    _raise_type_dispatch_error("matmul_mx", lhs, lhs_scale, rhs, rhs_scale)


@overload
def matmul(
    lhs: Tensor,
    rhs: Tensor,
    out_dtype: int | DataType | None = ...,
    a_trans: bool = ...,
    b_trans: bool = ...,
    c_matrix_nz: bool = ...,
    *,
    tf32_mode: str | None = None,
) -> Tensor: ...
@overload
def matmul(
    lhs: Tile,
    rhs: Tile,
    out_dtype: DataType | None = ...,
    a_trans: Literal[False] = ...,
    b_trans: Literal[False] = ...,
    c_matrix_nz: Literal[False] = ...,
    *,
    tf32_mode: str | None = None,
) -> Tile: ...


def matmul(
    lhs: object,
    rhs: object,
    out_dtype: int | DataType | None = None,
    a_trans: bool = False,
    b_trans: bool = False,
    c_matrix_nz: bool = False,
    *,
    tf32_mode: str | None = None,
) -> Tensor | Tile:
    """Matrix multiplication, dispatched by input type.

    ``tf32_mode`` opts rank-2 FP32 operands into HF32 input rounding on Ascend950:
    ``"round_even"`` rounds ties to even and ``"round_away"`` rounds ties away
    from zero. Accumulation stays FP32. ``None`` preserves ordinary FP32 matmul.

    ``a_trans`` / ``b_trans`` / ``c_matrix_nz`` are Tensor-only: a tensor value
    carries no layout, so a flag is the only place the information can live. At
    tile level transposition is a *type* property, so passing any of them with a
    Tile operand raises rather than being dropped.

    A transpose flag swaps its own operand's two trailing axes, so that operand
    must be at least 2D — ``a_trans`` with a 1D ``lhs`` (or ``b_trans`` with a 1D
    ``rhs``) raises rather than being ignored. On the mixed mat-vec / vec-mat
    forms the flag applies to the matrix side: a ``lhs`` stored ``[K, M]`` with
    ``a_trans=True`` against a ``[K]`` ``rhs`` deduces ``[M]``.

    ``out_dtype`` is likewise Tensor-only. ``tile.matmul``'s result dtype is
    fixed by the Cube accumulator (FP32 for float operands, INT32 for int), so
    the Tile path accepts ``out_dtype`` only when it already agrees with that
    deduction and raises otherwise.

    The Tensor path allows one conversion on top of that deduction, because the
    result drains L0C through the FIXPIPE, whose unscaled writeback narrows
    ``FP32 -> FP16`` / ``FP32 -> BF16``. So float operands accept ``FP32``,
    ``FP16`` or ``BF16``, and int operands accept only ``INT32``. Every rejected
    pair is a *scale-bearing* conversion the FIXPIPE can only do with quantization
    parameters this call has nowhere to carry — ``INT32 -> FP32`` is a
    dequantization, ``FP32 -> INT8`` a quantization, ``INT32 -> INT8`` a
    requantization. Requesting one (notably ``out_dtype=FP32`` on INT8 operands)
    raises here rather than lowering to a backend type error. Convert explicitly
    with ``pl.cast`` instead.

    For Tensor inputs with rank > 2 on either operand, the call is lowered to
    ``tile.batch_matmul`` (with batch broadcasting) by ``ConvertTensorToTileOps``
    and then unrolled to per-batch ``tile.matmul`` by ``FlattenTileNdTo2D``.
    Use this entry point (rather than ``pl.batch_matmul``) for tensor-level ND
    matmul.

    **A transposed operand may not be a sub-window of an on-chip Mat tile.** The
    flag is realised by a zero-copy ``tile.transpose_view``, which relabels a
    whole buffer's layout; a strided window has no transposed form on A2/A3, so
    codegen raises instead of aliasing the wrong bytes. In practice this means a
    resident parent cannot be sliced per iteration and fed to ``b_trans``::

        parent = pl.slice(query, [512, 128], [0, 0])      # loaded to Mat once
        for q in pl.range(8):
            window = pl.slice(parent, [64, 128], [q * 64, 0])
            dot = pl.matmul(key, window, b_trans=True)    # raises at codegen

    Slice the GM tensor and load each window on its own instead -- the transpose
    is still zero-copy there -- or pre-transpose the data in GM and drop the
    flag. A slice covering its parent's full extent at offset ``[0, 0]`` is
    exempt: it names the same bytes, so it folds back to the parent.
    """
    if isinstance(lhs, Tensor) and isinstance(rhs, Tensor):
        return _tensor.matmul(lhs, rhs, out_dtype, a_trans, b_trans, c_matrix_nz, tf32_mode=tf32_mode)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        _reject_unsupported(
            "matmul",
            "Tile",
            a_trans=(a_trans, _TILE_TRANSPOSE_REMEDY),
            b_trans=(b_trans, _TILE_TRANSPOSE_REMEDY),
            c_matrix_nz=(c_matrix_nz, _TILE_C_MATRIX_NZ_REMEDY),
        )
        result = _tile.matmul(lhs, rhs, tf32_mode=tf32_mode)
        _check_tile_matmul_out_dtype(result, out_dtype)
        return result
    _raise_type_dispatch_error("matmul", lhs, rhs)


def batch_matmul(lhs: object, rhs: object) -> Tile:
    """Tile-only batched matrix multiplication.

    Tensor batched matmul is handled by ``pl.matmul`` / ``pl.tensor.matmul``:
    when any operand has rank > 2, ``ConvertTensorToTileOps`` automatically
    dispatches to ``tile.batch_matmul`` (and ``FlattenTileNdTo2D`` later
    unrolls it). Use this op only when you are working at the tile level.
    """
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.batch_matmul(lhs, rhs)
    _raise_type_dispatch_error("batch_matmul", lhs, rhs)


# ---------------------------------------------------------------------------
# matmul_acc (Tensor or Tile)
# ---------------------------------------------------------------------------


@overload
def matmul_acc(
    acc: Tensor,
    lhs: Tensor,
    rhs: Tensor,
    a_trans: bool = ...,
    b_trans: bool = ...,
    init_cond: BoolLike | None = ...,
    *,
    tf32_mode: str | None = None,
) -> Tensor: ...
@overload
def matmul_acc(
    acc: Tile,
    lhs: Tile,
    rhs: Tile,
    a_trans: Literal[False] = ...,
    b_trans: Literal[False] = ...,
    init_cond: BoolLike | None = ...,
    *,
    tf32_mode: str | None = None,
) -> Tile: ...


def matmul_acc(
    acc: object,
    lhs: object,
    rhs: object,
    a_trans: bool = False,
    b_trans: bool = False,
    init_cond: BoolLike | None = None,
    *,
    tf32_mode: str | None = None,
) -> Tensor | Tile:
    """Matrix multiplication with accumulation, dispatched by input type.

    ``tf32_mode="round_even"`` or ``"round_away"`` selects HF32 input rounding
    for 2D FP32 operands on Ascend950 (PTOAS 0.77+). ``None`` keeps ordinary FP32.

    ``a_trans`` / ``b_trans`` are Tensor-only for the same reason as in
    [`matmul`][pypto.language.matmul] — at tile level transposition is a type property, not an op
    flag — so passing either with Tile operands raises rather than being
    dropped.

    ``init_cond`` makes the accumulator's initial value conditional: on the steps
    where it holds, ``acc`` is overwritten with ``lhs @ rhs`` rather than
    accumulated into, which is the split-K ``k == 0`` idiom. It applies to 2D
    operands only.

    For Tensor inputs with rank > 2 on any of acc/lhs/rhs, the call is lowered
    to ``tile.batch_matmul_acc`` (with batch broadcasting on lhs/rhs vs the
    fixed acc batch) by ``ConvertTensorToTileOps`` and then unrolled to
    per-batch ``tile.matmul_acc`` by ``FlattenTileNdTo2D``.
    """
    if isinstance(acc, Tensor) and isinstance(lhs, Tensor) and isinstance(rhs, Tensor):
        return _tensor.matmul_acc(acc, lhs, rhs, a_trans, b_trans, init_cond, tf32_mode=tf32_mode)
    if isinstance(acc, Tile) and isinstance(lhs, Tile) and isinstance(rhs, Tile):
        _reject_unsupported(
            "matmul_acc",
            "Tile",
            a_trans=(a_trans, _TILE_TRANSPOSE_REMEDY),
            b_trans=(b_trans, _TILE_TRANSPOSE_REMEDY),
        )
        return _tile.matmul_acc(acc, lhs, rhs, init_cond, tf32_mode=tf32_mode)
    _raise_type_dispatch_error("matmul_acc", acc, lhs, rhs)


@overload
def row_max(input: Tensor, tmp_tile: None = ...) -> Tensor: ...
@overload
def row_max(input: Tile, tmp_tile: Tile) -> Tile: ...
def row_max(input: object, tmp_tile: object = None) -> Tensor | Tile:
    """Row-wise max reduction, dispatched by input type.

    For Tile inputs, ``tmp_tile`` is required and must have the same dtype and
    rank as the input, with every dimension at least as large as the input dimension.
    Tensor inputs must omit it — the scratch tile is allocated during
    Tensor-to-Tile lowering — and passing one raises.
    """
    if isinstance(input, Tensor):
        _reject_tmp_for_tensor("row_max", tmp_tile, "tmp_tile")
        return _tensor.row_max(input)
    if isinstance(input, Tile):
        tmp_tile = _require_tmp_for_tile("row_max", tmp_tile, _TMP_ROW_REDUCTION_REQUIREMENT)
        return _tile.row_max(input, tmp_tile)
    raise TypeError(f"pl.row_max: expected Tensor or Tile, got {type(input).__name__}")


@overload
def row_sum(input: Tensor, tmp_tile: None = ...) -> Tensor: ...
@overload
def row_sum(input: Tile, tmp_tile: Tile) -> Tile: ...
def row_sum(input: object, tmp_tile: object = None) -> Tensor | Tile:
    """Row-wise sum reduction, dispatched by input type.

    For Tile inputs, ``tmp_tile`` is required and must have the same dtype and
    rank as the input, with every dimension at least as large as the input dimension.
    Tensor inputs must omit it — the scratch tile is allocated during
    Tensor-to-Tile lowering — and passing one raises.
    """
    if isinstance(input, Tensor):
        _reject_tmp_for_tensor("row_sum", tmp_tile, "tmp_tile")
        return _tensor.row_sum(input)
    if isinstance(input, Tile):
        tmp_tile = _require_tmp_for_tile("row_sum", tmp_tile, _TMP_ROW_REDUCTION_REQUIREMENT)
        return _tile.row_sum(input, tmp_tile)
    raise TypeError(f"pl.row_sum: expected Tensor or Tile, got {type(input).__name__}")


@overload
def row_min(input: Tensor, tmp_tile: None = ...) -> Tensor: ...
@overload
def row_min(input: Tile, tmp_tile: Tile) -> Tile: ...
def row_min(input: object, tmp_tile: object = None) -> Tensor | Tile:
    """Row-wise min reduction, dispatched by input type.

    For Tile inputs, ``tmp_tile`` is required and must have the same dtype and
    rank as the input, with every dimension at least as large as the input dimension.
    Tensor inputs must omit it — the scratch tile is allocated during
    Tensor-to-Tile lowering — and passing one raises.
    """
    if isinstance(input, Tensor):
        _reject_tmp_for_tensor("row_min", tmp_tile, "tmp_tile")
        return _tensor.row_min(input)
    if isinstance(input, Tile):
        tmp_tile = _require_tmp_for_tile("row_min", tmp_tile, _TMP_ROW_REDUCTION_REQUIREMENT)
        return _tile.row_min(input, tmp_tile)
    raise TypeError(f"pl.row_min: expected Tensor or Tile, got {type(input).__name__}")


@overload
def row_prod(input: Tensor, tmp_tile: None = ...) -> Tensor: ...
@overload
def row_prod(input: Tile, tmp_tile: Tile) -> Tile: ...
def row_prod(input: object, tmp_tile: object = None) -> Tensor | Tile:
    """Row-wise product reduction, dispatched by input type.

    For Tile inputs, ``tmp_tile`` is required and must have the same dtype and
    rank as the input, with every dimension at least as large as the input dimension.
    Tensor inputs must omit it — the scratch tile is allocated during
    Tensor-to-Tile lowering — and passing one raises.
    """
    if isinstance(input, Tensor):
        _reject_tmp_for_tensor("row_prod", tmp_tile, "tmp_tile")
        return _tensor.row_prod(input)
    if isinstance(input, Tile):
        tmp_tile = _require_tmp_for_tile("row_prod", tmp_tile, _TMP_ROW_REDUCTION_REQUIREMENT)
        return _tile.row_prod(input, tmp_tile)
    raise TypeError(f"pl.row_prod: expected Tensor or Tile, got {type(input).__name__}")


@overload
def col_sum(input: Tensor, tmp_tile: None = ..., *, is_binary: bool = False) -> Tensor: ...
@overload
def col_sum(input: Tile, tmp_tile: Tile | None = ...) -> Tile: ...
def col_sum(input: object, tmp_tile: Tile | None = None, is_binary: bool = False) -> Tensor | Tile:
    """Column-wise sum reduction, dispatched by input type.

    Tensor inputs accept ``is_binary=True`` to request compiler-managed scratch
    and binary-tree reduction; the default is sequential. Tile inputs select
    the tree by passing ``tmp_tile``. The tree changes floating-point sum order.
    """
    if isinstance(input, Tensor):
        _reject_tmp_for_tensor("col_sum", tmp_tile, "tmp_tile")
        return _tensor.col_sum(input, is_binary=is_binary)
    if is_binary:
        raise TypeError("pl.col_sum is_binary is Tensor-only; pass tmp_tile for Tile inputs")
    return _tile.col_sum(
        input,  # type: ignore[reportArgumentType]  # out-of-contract delegates to the callee's own loud rejection
        tmp_tile,
    )


@overload
def col_max(input: Tensor) -> Tensor: ...
@overload
def col_max(input: Tile) -> Tile: ...
def col_max(input: object) -> Tensor | Tile:
    """Column-wise max reduction, dispatched by input type.

    For Tensor inputs, the tensor-to-tile conversion lowers to ``tile.col_max``.
    """
    if isinstance(input, Tensor):
        return _tensor.col_max(input)
    return _tile.col_max(input)  # type: ignore[reportArgumentType]  # out-of-contract delegates to the callee's own loud rejection


@overload
def col_min(input: Tensor) -> Tensor: ...
@overload
def col_min(input: Tile) -> Tile: ...
def col_min(input: object) -> Tensor | Tile:
    """Column-wise min reduction, dispatched by input type.

    For Tensor inputs, the tensor-to-tile conversion lowers to ``tile.col_min``.
    """
    if isinstance(input, Tensor):
        return _tensor.col_min(input)
    return _tile.col_min(input)  # type: ignore[reportArgumentType]  # out-of-contract delegates to the callee's own loud rejection


@overload
def col_prod(input: Tensor) -> Tensor: ...
@overload
def col_prod(input: Tile) -> Tile: ...
def col_prod(input: object) -> Tensor | Tile:
    """Column-wise product reduction, dispatched by input type.

    For Tensor inputs, the tensor-to-tile conversion lowers to ``tile.col_prod``.
    """
    if isinstance(input, Tensor):
        return _tensor.col_prod(input)
    return _tile.col_prod(input)  # type: ignore[reportArgumentType]  # out-of-contract delegates to the callee's own loud rejection


@overload
def row_argmax(input: Tensor, tmp_tile: None = ...) -> Tensor: ...
@overload
def row_argmax(input: Tile, tmp_tile: Tile) -> Tile: ...
def row_argmax(input: object, tmp_tile: object = None) -> Tensor | Tile:
    """Row-wise argmax (per-row max index, int32), dispatched by input type.

    For Tile inputs, tmp_tile is required with exactly the same shape and dtype.
    Tensor inputs must omit it — the conversion injects the scratch tile — and
    passing one raises.
    """
    if isinstance(input, Tensor):
        _reject_tmp_for_tensor("row_argmax", tmp_tile, "tmp_tile")
        return _tensor.row_argmax(input)
    if isinstance(input, Tile):
        tmp_tile = _require_tmp_for_tile("row_argmax", tmp_tile, _TMP_ROW_ARG_REDUCTION_REQUIREMENT)
        return _tile.row_argmax(input, tmp_tile)
    raise TypeError(f"pl.row_argmax: expected Tensor or Tile, got {type(input).__name__}")


@overload
def row_argmin(input: Tensor, tmp_tile: None = ...) -> Tensor: ...
@overload
def row_argmin(input: Tile, tmp_tile: Tile) -> Tile: ...
def row_argmin(input: object, tmp_tile: object = None) -> Tensor | Tile:
    """Row-wise argmin (per-row min index, int32), dispatched by input type.

    For Tile inputs, tmp_tile is required with exactly the same shape and dtype.
    Tensor inputs must omit it — the conversion injects the scratch tile — and
    passing one raises.
    """
    if isinstance(input, Tensor):
        _reject_tmp_for_tensor("row_argmin", tmp_tile, "tmp_tile")
        return _tensor.row_argmin(input)
    if isinstance(input, Tile):
        tmp_tile = _require_tmp_for_tile("row_argmin", tmp_tile, _TMP_ROW_ARG_REDUCTION_REQUIREMENT)
        return _tile.row_argmin(input, tmp_tile)
    raise TypeError(f"pl.row_argmin: expected Tensor or Tile, got {type(input).__name__}")


@overload
def col_argmax(input: Tensor, tmp_tile: None = ...) -> Tensor: ...
@overload
def col_argmax(input: Tile, tmp_tile: Tile) -> Tile: ...
def col_argmax(input: object, tmp_tile: object = None) -> Tensor | Tile:
    """Column-wise argmax (per-column max index, int32), dispatched by input type.

    For Tile inputs, tmp_tile is required (unlike col_max) and must have exactly
    the same shape and dtype as the input: the pto-isa kernel reads the column
    count from the tmp/src extent, so an oversized scratch walks past the valid
    columns. Tensor inputs must omit it — the conversion injects the tmp tile —
    and passing one raises.
    """
    if isinstance(input, Tensor):
        _reject_tmp_for_tensor("col_argmax", tmp_tile, "tmp_tile")
        return _tensor.col_argmax(input)
    if isinstance(input, Tile):
        tmp_tile = _require_tmp_for_tile("col_argmax", tmp_tile, _TMP_COL_ARG_REDUCTION_REQUIREMENT)
        return _tile.col_argmax(input, tmp_tile)
    raise TypeError(f"pl.col_argmax: expected Tensor or Tile, got {type(input).__name__}")


@overload
def col_argmin(input: Tensor, tmp_tile: None = ...) -> Tensor: ...
@overload
def col_argmin(input: Tile, tmp_tile: Tile) -> Tile: ...
def col_argmin(input: object, tmp_tile: object = None) -> Tensor | Tile:
    """Column-wise argmin (per-column min index, int32), dispatched by input type.

    For Tile inputs, tmp_tile is required (unlike col_min) and must have exactly
    the same shape and dtype as the input: the pto-isa kernel reads the column
    count from the tmp/src extent, so an oversized scratch walks past the valid
    columns. Tensor inputs must omit it — the conversion injects the tmp tile —
    and passing one raises.
    """
    if isinstance(input, Tensor):
        _reject_tmp_for_tensor("col_argmin", tmp_tile, "tmp_tile")
        return _tensor.col_argmin(input)
    if isinstance(input, Tile):
        tmp_tile = _require_tmp_for_tile("col_argmin", tmp_tile, _TMP_COL_ARG_REDUCTION_REQUIREMENT)
        return _tile.col_argmin(input, tmp_tile)
    raise TypeError(f"pl.col_argmin: expected Tensor or Tile, got {type(input).__name__}")


@overload
def cast(
    input: Tensor,
    target_type: int | DataType,
    mode: str | int = "round",
    *,
    saturation_mode: str | int | None = None,
) -> Tensor: ...


@overload
def cast(
    input: Tile,
    target_type: int | DataType,
    mode: str | int = "round",
    *,
    saturation_mode: str | int | None = None,
    layout: TensorLayout | None = None,
    compact: CompactMode | None = None,
) -> Tile: ...


@overload
def cast(
    input: Scalar | int | float,
    target_type: DataType,
    mode: str | int = "round",
    *,
    saturation_mode: str | int | None = None,
) -> Scalar: ...


def cast(
    input: object,
    target_type: int | DataType,
    mode: str | int = "round",
    saturation_mode: str | int | None = None,
    *,
    layout: TensorLayout | None = None,
    compact: CompactMode | None = None,
) -> Tensor | Tile | Scalar:
    """Type casting, dispatched by input type.

    Args:
        input: Value to convert.
        target_type: Destination dtype.
        mode: Rounding mode, as a name or its int code -- ``"none"`` (0),
            ``"rint"`` (1), ``"round"`` (2, the default), ``"floor"`` (3),
            ``"ceil"`` (4), ``"trunc"`` (5), ``"odd"`` (6). A ``Scalar`` input
            supports the default only and raises for any other mode.
        saturation_mode: Destination saturation for a ``Tensor`` or ``Tile``
            input, as a name or its int code -- ``"off"`` (0) or ``"on"`` (1).
            ``"on"`` clamps a rounded value that falls outside the destination
            range to that range; ``"off"`` keeps the target's non-saturating
            conversion, including its overflow and non-finite behavior.
            **Defaults to** ``"on"`` **for an integer destination**: nothing
            standard fixes what an overflowing conversion to an integer produces,
            clamping is the safer of the two to get by accident, and it is what
            the hardware converts natively. A float destination keeps the
            target's own IEEE behavior (an out-of-range narrowing yields an
            infinity) unless you ask otherwise. When the cast lowers to a chain
            of native conversions the mode applies to the final hop. A ``Scalar``
            input does not support this option, so passing it one is an error
            rather than a silent no-op.

        layout: Tile-only output layout. ``pl.NZ`` selects the fused A5
            E2M1-to-E4M3 decoder.
        compact: Set ``pl.CompactMode.row_plus_one`` to pad each destination
            NZ panel by one row.

    Example:
        >>> quantized = pl.cast(rounded_fp16, pl.INT8, mode="trunc", saturation_mode="on")
    """
    if not isinstance(input, Tile) and layout is not None:
        raise TypeError("pl.cast: layout is supported only for Tile inputs")
    if not isinstance(input, Tile) and compact is not None:
        raise TypeError("pl.cast: compact is supported only for Tile inputs")
    if isinstance(input, Tensor):
        return _tensor.cast(input, target_type, mode, saturation_mode=saturation_mode)
    if isinstance(input, Tile):
        return _tile.cast(
            input, target_type, mode, saturation_mode=saturation_mode, layout=layout, compact=compact
        )
    if _is_scalar_like(input):
        # ``resolve_cast_mode`` runs first, so an invalid mode is still a ValueError;
        # only a *valid* mode this path cannot honour reaches the TypeError below.
        if resolve_cast_mode(mode) != 2:
            raise TypeError(f"pl.cast: Scalar inputs do not support non-default mode, got mode={mode!r}")
        # Same ordering rule for saturation: reject an invalid *value* as a
        # ValueError before reporting that this path supports no saturation at all.
        if saturation_mode is not None:
            resolve_saturation_mode(saturation_mode)
            raise TypeError(
                f"pl.cast: Scalar inputs do not support saturation_mode, got "
                f"saturation_mode={saturation_mode!r}"
            )
        # NOTE: the int spelling has no runtime path — DataType has no constructor
        # from a type code (also true at the endpoint); kept verbatim under ignore.
        dtype = DataType(target_type) if isinstance(target_type, int) else target_type  # type: ignore[reportCallIssue]
        return Scalar(expr=_ir_core.cast(_to_scalar_expr(input), dtype))
    raise TypeError(f"pl.cast: expected Tensor, Tile, or Scalar, got {type(input).__name__}")


@overload
def select(
    condition: Reg,
    true_value: Reg | Scalar | _ir_core.Expr | int | float,
    false_value: Reg | Scalar | _ir_core.Expr | int | float,
) -> Reg: ...


@overload
def select(
    condition: Tile,
    true_value: Tile | Scalar | _ir_core.Expr | int | float,
    false_value: Tile | Scalar | _ir_core.Expr | int | float,
) -> Tile: ...


def select(condition: object, true_value: Any, false_value: Any) -> Reg | Tile:
    """Choose a value per lane using a register comparison or a packed Tile predicate.

    At least one branch must be a vector or tile. A register scalar branch can
    be a literal or a runtime scalar matching the vector dtype. A tile scalar
    branch must be constant. Both branches are evaluated.
    """
    if isinstance(condition, Reg):
        reg_type = condition.unwrap().type
        if not isinstance(reg_type, _ir_core.RegType) or reg_type.kind != _ir_core.RegKind.MaskReg:
            raise TypeError(
                "pl.select requires a MaskReg condition. Compare first to produce a predicate mask."
            )
        return _reg.select(condition, true_value, false_value)
    if isinstance(condition, Tile):
        return _tile.select(condition, true_value, false_value)
    _raise_type_dispatch_error("select", condition, true_value, false_value)


@overload
def cmp(lhs: Tensor, rhs: Tensor | int | float | Scalar, cmp_type: int = 0) -> Tensor: ...
@overload
def cmp(lhs: Tile, rhs: Tile | int | float | Scalar, cmp_type: int = 0) -> Tile: ...
def cmp(lhs: object, rhs: object, cmp_type: int = 0) -> Tensor | Tile:
    """Element-wise comparison, dispatched by input type.

    Comparison type codes: ``0=eq, 1=ne, 2=lt, 3=le, 4=gt, 5=ge``. For Tile
    inputs with a scalar ``rhs``, dispatches to ``tile.cmps`` automatically.
    """
    if isinstance(lhs, Tensor) and isinstance(rhs, (Tensor, int, float, Scalar, _ir_core.Expr)):
        return _tensor.cmp(lhs, rhs, cmp_type=cmp_type)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.cmp(lhs, rhs, cmp_type=cmp_type)
    if isinstance(lhs, Tile) and _is_scalar_like(rhs):
        return _tile.cmps(lhs, rhs, cmp_type=cmp_type)
    _raise_type_dispatch_error("cmp", lhs, rhs)


# ---------------------------------------------------------------------------
# Bitwise / shift ops
#
# The tile forms of xor/xors take an explicit ``tmp`` scratch tile because buffer
# lifetimes are user-managed there; the tensor forms do not, since the conversion
# pass allocates it. That Tile-only trailing operand follows ``row_expand_add`` and
# the ``row_*`` / ``col_*`` reduction family above, which take the same
# ``tmp_tile: Tile | None = None`` and reject it on the Tensor path via the shared
# ``_reject_tmp_for_tensor`` guard.
# ---------------------------------------------------------------------------


@overload
def and_(lhs: Tensor, rhs: Tensor | int | Scalar) -> Tensor: ...
@overload
def and_(lhs: Tile, rhs: Tile | int | Scalar) -> Tile: ...
def and_(lhs: object, rhs: object) -> Tensor | Tile:
    """Element-wise bitwise AND, dispatched by input type."""
    if isinstance(lhs, Tensor) and isinstance(rhs, (Tensor, int, Scalar, _ir_core.Expr)):
        return _tensor.and_(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.and_(lhs, rhs)
    if isinstance(lhs, Tile) and _int_scalar_like(rhs, "and_"):
        return _tile.ands(lhs, rhs)
    _raise_type_dispatch_error("and_", lhs, rhs)


@overload
def ands(lhs: Tensor, rhs: int | Scalar) -> Tensor: ...
@overload
def ands(lhs: Tile, rhs: int | Scalar) -> Tile: ...
def ands(lhs: object, rhs: int | Scalar) -> Tensor | Tile:
    """Element-wise bitwise AND with a scalar, dispatched by input type."""
    if isinstance(lhs, Tensor):
        return _tensor.ands(lhs, rhs)
    if isinstance(lhs, Tile):
        return _tile.ands(lhs, rhs)
    _raise_type_dispatch_error("ands", lhs, rhs)


@overload
def or_(lhs: Tensor, rhs: Tensor | int | Scalar) -> Tensor: ...
@overload
def or_(lhs: Tile, rhs: Tile | int | Scalar) -> Tile: ...
def or_(lhs: object, rhs: object) -> Tensor | Tile:
    """Element-wise bitwise OR, dispatched by input type."""
    if isinstance(lhs, Tensor) and isinstance(rhs, (Tensor, int, Scalar, _ir_core.Expr)):
        return _tensor.or_(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.or_(lhs, rhs)
    if isinstance(lhs, Tile) and _int_scalar_like(rhs, "or_"):
        return _tile.ors(lhs, rhs)
    _raise_type_dispatch_error("or_", lhs, rhs)


@overload
def ors(lhs: Tensor, rhs: int | Scalar) -> Tensor: ...
@overload
def ors(lhs: Tile, rhs: int | Scalar) -> Tile: ...
def ors(lhs: object, rhs: int | Scalar) -> Tensor | Tile:
    """Element-wise bitwise OR with a scalar, dispatched by input type."""
    if isinstance(lhs, Tensor):
        return _tensor.ors(lhs, rhs)
    if isinstance(lhs, Tile):
        return _tile.ors(lhs, rhs)
    _raise_type_dispatch_error("ors", lhs, rhs)


@overload
def xor(lhs: Tensor, rhs: Tensor | int | Scalar) -> Tensor: ...
@overload
def xor(lhs: Tile, rhs: Tile | int | Scalar, tmp: Tile) -> Tile: ...
def xor(lhs: object, rhs: object, tmp: Tile | None = None) -> Tensor | Tile:
    """Element-wise bitwise XOR, dispatched by input type.

    ``pto.txor`` needs a scratch buffer. Tile buffer lifetimes are user-managed,
    so the tile path takes it as ``tmp``; the tensor path omits it because
    ConvertTensorToTileOps allocates it — the same asymmetry ``rsqrt`` carries.
    """
    if isinstance(lhs, Tensor):
        _reject_tmp_for_tensor("xor", tmp)
        return _tensor.xor(lhs, rhs)  # type: ignore[reportArgumentType]  # out-of-contract rhs (float / garbage) delegates to the op's own loud rejection
    if isinstance(lhs, Tile):
        tmp = _require_tmp_for_tile("xor", tmp, _tmp_scratch_requirement("xor"))
        if isinstance(rhs, Tile):
            return _tile.xor(lhs, rhs, tmp)
        if _int_scalar_like(rhs, "xor"):
            return _tile.xors(lhs, rhs, tmp)
    _raise_type_dispatch_error("xor", lhs, rhs)


@overload
def xors(lhs: Tensor, rhs: int | Scalar) -> Tensor: ...
@overload
def xors(lhs: Tile, rhs: int | Scalar, tmp: Tile) -> Tile: ...
def xors(lhs: object, rhs: int | Scalar, tmp: Tile | None = None) -> Tensor | Tile:
    """Element-wise bitwise XOR with a scalar, dispatched by input type.

    See [`xor`][pypto.language.xor] for why only the tile path takes ``tmp``.
    """
    if isinstance(lhs, Tensor):
        _reject_tmp_for_tensor("xors", tmp)
        return _tensor.xors(lhs, rhs)
    if isinstance(lhs, Tile):
        tmp = _require_tmp_for_tile("xors", tmp, _tmp_scratch_requirement("xors"))
        return _tile.xors(lhs, rhs, tmp)
    _raise_type_dispatch_error("xors", lhs, rhs)


@overload
def not_(input: Tensor) -> Tensor: ...
@overload
def not_(input: Tile) -> Tile: ...
def not_(input: object) -> Tensor | Tile:
    """Element-wise bitwise NOT, dispatched by input type (int16/uint16 only)."""
    if isinstance(input, Tensor):
        return _tensor.not_(input)
    if isinstance(input, Tile):
        return _tile.not_(input)
    raise TypeError(f"pl.not_: expected Tensor or Tile, got {type(input).__name__}")


@overload
def shl(lhs: Tensor, rhs: Tensor | int | Scalar) -> Tensor: ...
@overload
def shl(lhs: Tile, rhs: Tile | int | Scalar) -> Tile: ...
def shl(lhs: object, rhs: object) -> Tensor | Tile:
    """Element-wise bitwise left shift, dispatched by input type."""
    if isinstance(lhs, Tensor) and isinstance(rhs, (Tensor, int, Scalar, _ir_core.Expr)):
        return _tensor.shl(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.shl(lhs, rhs)
    if isinstance(lhs, Tile) and _int_scalar_like(rhs, "shl"):
        return _tile.shls(lhs, rhs)
    _raise_type_dispatch_error("shl", lhs, rhs)


@overload
def shls(lhs: Tensor, rhs: int | Scalar) -> Tensor: ...
@overload
def shls(lhs: Tile, rhs: int | Scalar) -> Tile: ...
def shls(lhs: object, rhs: int | Scalar) -> Tensor | Tile:
    """Element-wise bitwise left shift by a scalar, dispatched by input type."""
    if isinstance(lhs, Tensor):
        return _tensor.shls(lhs, rhs)
    if isinstance(lhs, Tile):
        return _tile.shls(lhs, rhs)
    _raise_type_dispatch_error("shls", lhs, rhs)


@overload
def shr(lhs: Tensor, rhs: Tensor | int | Scalar) -> Tensor: ...
@overload
def shr(lhs: Tile, rhs: Tile | int | Scalar) -> Tile: ...
def shr(lhs: object, rhs: object) -> Tensor | Tile:
    """Element-wise bitwise right shift, dispatched by input type."""
    if isinstance(lhs, Tensor) and isinstance(rhs, (Tensor, int, Scalar, _ir_core.Expr)):
        return _tensor.shr(lhs, rhs)
    if isinstance(lhs, Tile) and isinstance(rhs, Tile):
        return _tile.shr(lhs, rhs)
    if isinstance(lhs, Tile) and _int_scalar_like(rhs, "shr"):
        return _tile.shrs(lhs, rhs)
    _raise_type_dispatch_error("shr", lhs, rhs)


@overload
def shrs(lhs: Tensor, rhs: int | Scalar) -> Tensor: ...
@overload
def shrs(lhs: Tile, rhs: int | Scalar) -> Tile: ...
def shrs(lhs: object, rhs: int | Scalar) -> Tensor | Tile:
    """Element-wise bitwise right shift by a scalar, dispatched by input type."""
    if isinstance(lhs, Tensor):
        return _tensor.shrs(lhs, rhs)
    if isinstance(lhs, Tile):
        return _tile.shrs(lhs, rhs)
    _raise_type_dispatch_error("shrs", lhs, rhs)


@overload
def set_validshape(input: Tensor, valid_rows: IntLike, valid_cols: IntLike) -> Tensor: ...
@overload
def set_validshape(input: Tile, valid_rows: IntLike, valid_cols: IntLike) -> Tile: ...
def set_validshape(input: object, valid_rows: IntLike, valid_cols: IntLike) -> Tensor | Tile:
    """Update valid-shape metadata without data movement, dispatched by input type.

    .. note::
        Prefer expressing the extent at its source where possible —
        ``pl.load(..., valid_shape=...)`` or a slice's ``valid_shape=``. A tile
        view (slice / reshape result) is rejected: it carries its valid extent in
        its type, so there are no runtime operands to update.
    """
    if isinstance(input, Tensor):
        return _tensor.set_validshape(input, valid_rows, valid_cols)
    return _tile.set_validshape(
        input,  # type: ignore[reportArgumentType]  # out-of-contract delegates to the callee's own loud rejection
        valid_rows,
        valid_cols,
    )


# ---------------------------------------------------------------------------
# Tile-only ops promoted to unified namespace
# ---------------------------------------------------------------------------


create_tile = _tile.create


# ---------------------------------------------------------------------------
# Scalar read/write with type dispatch
# ---------------------------------------------------------------------------


@overload
def read(
    src: Tensor, offset: IntLike | Sequence[IntLike], *, cache: _ir_core.CachePolicy | None = None
) -> Scalar: ...
@overload
def read(src: Tile, offset: IntLike | Sequence[IntLike]) -> Scalar: ...
def read(
    src: object, offset: IntLike | Sequence[IntLike], *, cache: _ir_core.CachePolicy | None = None
) -> Scalar:
    """Read a scalar value at given indices, dispatched by source type.

    Args:
        cache: DEFAULT or DCACHE_BYPASS for a scalar GM access.
        src: Source tensor (global memory) or tile (unified buffer)
        offset: A single index expression (for 1-D flat access) or index list
            (one per dimension) into the source

    Returns:
        Scalar wrapping the read value
    """
    if isinstance(src, Tensor):
        return _tensor.read(src, offset, cache=cache)
    if isinstance(src, Tile):
        if cache is not None:
            raise TypeError("pl.read cache applies only to GM tensors")
        return _tile.read(src, offset)
    raise TypeError(f"pl.read: expected Tensor or Tile, got {type(src).__name__}")


@overload
def write(
    dst: Tensor,
    offset: IntLike | Sequence[IntLike],
    value: Scalar | _ir_core.Expr | int | float,
    *,
    cache: _ir_core.CachePolicy | None = None,
) -> Tensor: ...
@overload
def write(
    dst: Tile,
    offset: IntLike | Sequence[IntLike],
    value: Scalar | _ir_core.Expr | int | float,
) -> Tile: ...


def write(
    dst: object,
    offset: IntLike | Sequence[IntLike],
    value: Scalar | _ir_core.Expr | int | float,
    *,
    cache: _ir_core.CachePolicy | None = None,
) -> Tensor | Tile:
    """Write a scalar value to a tensor or tile at given indices.

    Args:
        cache: DEFAULT or DCACHE_BYPASS for a scalar GM access.
        dst: Destination tensor (global memory) or tile (unified buffer)
        offset: A single index expression (for 1-D flat access) or index list
            (one per dimension) into the destination
        value: Scalar value to write

    Returns:
        The destination Tensor or Tile facade wrapping the write call. The
        result can be chained or carried; bare callers still lower it as an
        ``EvalStmt``.
    """
    if isinstance(dst, Tensor):
        return _tensor.write(dst, offset, value, cache=cache)
    if isinstance(dst, Tile):
        if cache is not None:
            raise TypeError("pl.write cache applies only to GM tensors")
        return _tile.write(dst, offset, value)
    raise TypeError(f"pl.write: expected Tensor or Tile, got {type(dst).__name__}")


# ---------------------------------------------------------------------------
# Sub-region write / gather / scatter / sort with type dispatch
# ---------------------------------------------------------------------------

# Remedy for the Tensor-only ``atomic`` combine mode on ``assemble``.
_TILE_ATOMIC_REMEDY = (
    "An atomic combine needs a global-memory destination, and a tile-to-tile assemble has "
    "none. Write the accumulation into a Tensor target instead — inside an InCore function "
    "that is pl.assemble(out_tensor, tile, offset, atomic=...)."
)


_TENSOR_FIXPIPE_REMEDY = (
    "The FIXPIPE pre-ops describe how one cube accumulator is drained, so they need an "
    "Acc-resident tile source and an on-chip Mat target — a Tensor-level assemble names "
    "neither. Write the tile-level form instead: pl.tile.assemble(mat_scratch, acc_tile, "
    "offset, pre_quant=..., pre_relu=...)."
)


@overload
def assemble(
    target: Tensor,
    source: Tensor,
    offset: Sequence[IntLike],
    *,
    atomic: AtomicType = ...,
    # Narrowed to the defaults rather than omitted: leaving them off this overload
    # would make a Tensor call that passes either one select the *Tile* overload
    # and fail as an operand-type error, so the runtime rejection below — and its
    # remedy naming the tile-level form — could never be reached from
    # type-checked code. Spelling the defaults keeps `pl.assemble(t1, t2, off,
    # pre_relu=False)` a legal no-op on both paths, which is what the two
    # dispatch paths agreeing actually means.
    pre_quant: None = ...,
    pre_relu: Literal[False] = ...,
) -> Tensor: ...
@overload
def assemble(
    target: Tile,
    source: Tile,
    offset: Sequence[IntLike],
    *,
    atomic: Literal[AtomicType.None_] = ...,
    pre_quant: float | Scalar | Tile | None = ...,
    pre_relu: bool = ...,
) -> Tile: ...
def assemble(
    target: object,
    source: object,
    offset: Sequence[IntLike],
    atomic: AtomicType = AtomicType.None_,
    pre_quant: float | Scalar | Tile | _ir_core.Expr | None = None,
    pre_relu: bool | _ir_core.Expr = False,
) -> Tensor | Tile:
    """Write ``source`` into ``target`` at ``offset``, dispatched by target type.

    ``atomic`` is Tensor-only: the combine lowers to an atomic-add store into
    global memory, which a tile-to-tile assemble has no destination for. Passing
    the documented default keeps working on both paths; any other value with a
    Tile target raises.

    ``pre_quant`` / ``pre_relu`` are the mirror image — Tile-only. They configure
    the cube's FIXPIPE writeback that drains an ``Acc`` source into a ``Mat``
    target, so they are meaningless without memory spaces to name. See
    [`pypto.language.tile.assemble`][pypto.language.tile.assemble].
    """
    if isinstance(target, Tile) and isinstance(source, Tile):
        _reject_unsupported("assemble", "Tile", atomic=(atomic != AtomicType.None_, _TILE_ATOMIC_REMEDY))
        return _tile.assemble(target, source, offset, pre_quant=pre_quant, pre_relu=pre_relu)
    _, relu = resolve_fixpipe_epilogue("assemble", None, pre_relu)
    if isinstance(target, Tensor) and isinstance(source, Tensor):
        _reject_unsupported(
            "assemble",
            "Tensor",
            pre_quant=(pre_quant is not None, _TENSOR_FIXPIPE_REMEDY),
            pre_relu=(relu, _TENSOR_FIXPIPE_REMEDY),
        )
        return _tensor.assemble(target, source, offset, atomic=atomic)
    _raise_type_dispatch_error("assemble", target, source)


@overload
def gather_row(
    dst: Tensor,
    src: Tensor,
    dst_offset: Sequence[IntLike],
    src_offset: Sequence[IntLike],
    shapes: Sequence[IntLike],
    transpose: bool = False,
    *,
    valid_shape: Sequence[IntLike] | None = None,
    cache: _ir_core.CachePolicy | None = None,
) -> Tensor: ...
@overload
def gather_row(
    dst: Tile,
    src: Tensor,
    dst_offset: Sequence[IntLike],
    src_offset: Sequence[IntLike],
    shapes: Sequence[IntLike],
    transpose: bool = False,
    *,
    valid_shape: Sequence[IntLike] | None = None,
    cache: _ir_core.CachePolicy | None = None,
) -> Tile: ...
def gather_row(
    dst: object,
    src: Tensor,
    dst_offset: Sequence[IntLike],
    src_offset: Sequence[IntLike],
    shapes: Sequence[IntLike],
    transpose: bool = False,
    *,
    valid_shape: Sequence[IntLike] | None = None,
    cache: _ir_core.CachePolicy | None = None,
) -> Tensor | Tile:
    """Load a GM window into a sub-region of an on-chip accumulator in place.

    The optional ``cache`` keyword applies the same GM read policies as ``pl.load``
    to this transfer. Dispatches on the type of ``dst``. For a tile destination, see
    ``pypto.language.op.tile_ops.gather_row`` for ``MX_A_ND`` requirements.
    """
    args = (src, dst_offset, src_offset, shapes, transpose)
    if isinstance(dst, Tensor):
        return _tensor.gather_row(dst, *args, valid_shape=valid_shape, cache=cache)
    if isinstance(dst, Tile):
        return _tile.gather_row(dst, *args, valid_shape=valid_shape, cache=cache)
    raise TypeError(f"pl.gather_row: expected Tensor or Tile destination, got {type(dst).__name__}")


# ``T -> T`` (not Tensor/Tile overloads, unlike the neighbors) keeps the
# input→output relationship and subclass returns alive — see the bound-TypeVar
# note near ``T``'s definition; the two branches differ in no argument shape,
# so overloads would only downgrade subclasses to plain ``Tensor``.
def scatter_update(input: T, *args: object, **kwargs: object) -> T:
    """Update rows at positions given by a 2D index, dispatched by input type.

    Accepts the same flexible call shapes as either level's wrapper — the
    positional/keyword forms are identical on both, so the arguments are
    forwarded unchanged.
    """
    if isinstance(input, Tensor):
        return _tensor.scatter_update(input, *args, **kwargs)
    # Unnecessary only because T's bound is exactly Tensor | Tile — a plain
    # object would still reach this branch, so the guard is not dead code.
    if isinstance(input, Tile):  # pyright: ignore[reportUnnecessaryIsInstance]
        return _tile.scatter_update(input, *args, **kwargs)
    raise TypeError(f"pl.scatter_update: expected Tensor or Tile, got {type(input).__name__}")


@overload
def sort32(src: Tensor, idx: Tensor) -> Tensor: ...
@overload
def sort32(src: Tile, idx: Tile) -> Tile: ...
def sort32(src: object, idx: object) -> Tensor | Tile:
    """Sort fixed 32-element blocks, permuting ``idx`` alongside ``src``.

    Dispatched by input type. Returns 8-byte value-index pairs; the last
    dimension is 2x the input width for FP32 and 4x for FP16.
    """
    if isinstance(src, Tensor) and isinstance(idx, Tensor):
        return _tensor.sort32(src, idx)
    if isinstance(src, Tile) and isinstance(idx, Tile):
        return _tile.sort32(src, idx)
    _raise_type_dispatch_error("sort32", src, idx)


@overload
def mrgsort(
    src0: Tensor,
    src1: Tensor | None = None,
    src2: Tensor | None = None,
    src3: Tensor | None = None,
    tmp: Tensor | None = None,
    *,
    exhausted: bool = False,
    block_len: int | Scalar | None = None,
) -> Tensor: ...
@overload
def mrgsort(
    src0: Tile,
    src1: Tile | None = None,
    src2: Tile | None = None,
    src3: Tile | None = None,
    tmp: Tile | None = None,
    *,
    exhausted: bool = False,
    block_len: int | Scalar | None = None,
) -> Tile: ...
def mrgsort(
    src0: object,
    src1: object = None,
    src2: object = None,
    src3: object = None,
    tmp: object = None,
    *,
    exhausted: bool = False,
    block_len: int | Scalar | None = None,
) -> Tensor | Tile:
    """Merge sort — format1 (single-list) or format2 (2-4 way), dispatched by input type.

    ``tmp`` is Tile-only: at tensor level the scratch buffer is synthesized
    during Tensor-to-Tile lowering, so passing one is rejected rather than
    silently dropped. The tile path's format2 requires it, and ``pl.tile.mrgsort``
    raises with the per-format guidance when it is missing.

    ``exhausted`` is keyword-only here. The tile wrapper also accepts it as a
    sixth positional argument; that spelling stays available as
    ``pl.tile.mrgsort(...)``.
    """
    if (
        isinstance(src0, Tensor)
        and isinstance(src1, Tensor | None)
        and isinstance(src2, Tensor | None)
        and isinstance(src3, Tensor | None)
        and isinstance(tmp, Tensor | None)
    ):
        _reject_tmp_for_tensor("mrgsort", tmp)
        return _tensor.mrgsort(src0, src1, src2, src3, exhausted=exhausted, block_len=block_len)
    if (
        isinstance(src0, Tile)
        and isinstance(src1, Tile | None)
        and isinstance(src2, Tile | None)
        and isinstance(src3, Tile | None)
        and isinstance(tmp, Tile | None)
    ):
        return _tile.mrgsort(src0, src1, src2, src3, tmp, exhausted, block_len=block_len)
    raise TypeError(f"pl.mrgsort: expected Tensor or Tile, got {type(src0).__name__}")


# The op-call error boundary: classify user-facing (TypeError, ValueError)
# as InvalidOperationError at the module surface (see _validation.py).
from ._validation import wrap_module_ops  # noqa: E402

wrap_module_ops(__name__)
