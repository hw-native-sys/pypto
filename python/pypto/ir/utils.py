# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Utility functions for IR construction."""

import contextvars
import inspect
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, TypeGuard

from pypto.pypto_core import DataType
from pypto.pypto_core import ir as _ir

# Span pinned by the DSL parser while invoking a wrapper. When set, IR
# builders that fall back via ``_get_span_or_capture`` use this in preference
# to frame-capture, so nodes constructed inside DSL wrappers carry the
# call-site span rather than the wrapper file's own line.
_PARSER_SPAN: ContextVar[_ir.Span | None] = ContextVar("_PARSER_SPAN", default=None)
_PYPTO_PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _normalize_reg_block_stride(value: object) -> int | None:
    """Normalize a literal register stride in 32-byte blocks."""
    # The DSL parser wraps literals in ConstInt, unlike direct Python calls.
    if isinstance(value, _ir.ConstInt):
        value = value.value
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("block_stride must be a positive static integer")
    if not 1 <= value <= 32767:
        raise ValueError("block_stride must be a positive i16 integer (1..32767)")
    return value


@contextmanager
def use_parser_span(span: _ir.Span) -> Iterator[None]:
    """Temporarily pin the parser span seen by ``_get_span_or_capture``."""
    token = _PARSER_SPAN.set(span)
    try:
        yield
    finally:
        _PARSER_SPAN.reset(token)


def set_pinned_span(span: _ir.Span) -> "contextvars.Token[_ir.Span | None]":
    """Set the pinned span and return its reset token.

    Two pinners: the DSL parser pins per DSL call
    (:func:`use_parser_span`), and the trace interpreter pins per
    instrumented row (the Sema routes ``rt._span`` events here) so the op
    and builder layers never walk the Python stack during a trace.
    """
    return _PARSER_SPAN.set(span)


def reset_pinned_span(token: "contextvars.Token[_ir.Span | None]") -> None:
    """Restore the pinned span to its pre-pin value."""
    _PARSER_SPAN.reset(token)


def current_pinned_span() -> _ir.Span | None:
    """The pinned span, if the current context has one active."""
    return _PARSER_SPAN.get()


def _get_span_or_capture(span: _ir.Span | None = None, frame_offset: int = 1) -> _ir.Span:
    """Get explicit span, parser-pinned span, or captured frame span.

    Resolution order:
      1. Explicit ``span`` argument when provided.
      2. ``_PARSER_SPAN`` contextvar (set by the DSL parser per DSL call,
         or by the trace interpreter per instrumented row).
      3. Frame capture from ``frame_offset`` levels up the Python stack.

    Args:
        span: Explicit span if provided
        frame_offset: Additional frames to skip beyond immediate caller

    Returns:
        Provided span, parser-pinned span, or captured span from call site
    """
    if span is not None:
        return span

    parser_span = _PARSER_SPAN.get()
    if parser_span is not None:
        return parser_span

    frame = inspect.currentframe()
    if frame is not None:
        frame = frame.f_back

    for _ in range(frame_offset):
        if frame is None:
            break
        frame = frame.f_back

    while frame is not None:
        info = inspect.getframeinfo(frame)
        try:
            is_pypto_frame = Path(info.filename).resolve().is_relative_to(_PYPTO_PACKAGE_ROOT)
        except ValueError:
            is_pypto_frame = False
        if not is_pypto_frame:
            return _ir.Span(info.filename, info.lineno, -1)
        frame = frame.f_back

    return _ir.Span.unknown()


def _is_nonscalar_sequence(value: object) -> TypeGuard["Sequence[object]"]:
    """A Sequence that is not str/bytes — the one-bracket-level-too-many mistake."""
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _normalize_expr(
    value: Any,
    span: _ir.Span | None = None,
    int_dtype: DataType = DataType.INDEX,
    float_dtype: DataType = DataType.FP32,
) -> _ir.Expr:
    """Convert Python values to IR expressions.

    The operand-boundary converter (``_submit_expr``'s doctrine): the value
    arrives from dynamic callers, so the parameter is honestly ``Any`` and
    the isinstance chain is the contract — everything but int/float/Expr is
    loud.

    Args:
        value: Python int/float or existing Expr
        span: Optional span for created constants
        int_dtype: Data type to use for integer constants (default: INDEX)
        float_dtype: Data type to use for float constants (default: FP32)

    Returns:
        IR expression node

    Raises:
        TypeError: If value is not int, float, or ir.Expr
    """
    if isinstance(value, _ir.Expr):
        return value

    actual_span = span if span is not None else _ir.Span.unknown()

    if isinstance(value, int):
        return _ir.ConstInt(value, int_dtype, actual_span)
    elif isinstance(value, float):
        return _ir.ConstFloat(value, float_dtype, actual_span)
    elif _is_nonscalar_sequence(value):
        # A nested sequence where a scalar belongs — almost always one bracket
        # level too many in an offsets / shapes / valid_shape argument. No
        # operator accepts a nested tuple, so name the mistake here rather than
        # letting the generic "cannot convert" message stand.
        raise TypeError(
            f"Cannot convert {type(value)} to IR expression: expected a scalar, but got the "
            f"sequence {value!r}. Each element of an offsets / shapes / valid_shape argument is "
            f"one dimension's extent, so the argument takes a flat sequence of integer scalars "
            f"-- one bracket level, not nested pairs."
        )
    else:
        raise TypeError(f"Cannot convert {type(value)} to IR expression")


def _normalize_shape(
    shape: Sequence[int | _ir.Expr],
    span: _ir.Span | None = None,
) -> list[_ir.Expr]:
    """Convert shape dimensions to IR expressions.

    Args:
        shape: Sequence of integers or Expr nodes representing shape dimensions
        span: Optional span for created constants

    Returns:
        List of IR expression nodes

    Raises:
        TypeError: If shape contains non-int, non-Expr values
    """
    return [_normalize_expr(dim, span, int_dtype=DataType.INDEX) for dim in shape]


def _to_make_tuple(
    value: _ir.MakeTuple | Sequence[int | float | _ir.Expr],
    span: _ir.Span | None = None,
) -> _ir.MakeTuple:
    """Normalize a sequence or MakeTuple into a MakeTuple IR node.

    Args:
        value: Either an existing MakeTuple (returned as-is) or a sequence
            of ints/floats/Exprs to wrap
        span: Optional span for created constants

    Returns:
        MakeTuple IR expression
    """
    if isinstance(value, _ir.MakeTuple):
        return value
    actual_span = span if span is not None else _ir.Span.unknown()
    elements = [_normalize_expr(v, actual_span) for v in value]
    return _ir.MakeTuple(elements, actual_span)


CAST_MODE_NAMES: dict[str, int] = {
    "none": 0,
    "rint": 1,
    "round": 2,
    "floor": 3,
    "ceil": 4,
    "trunc": 5,
    "odd": 6,
}


def resolve_cast_mode(mode: str | int) -> int:
    """Resolve cast mode to int, accepting both string names and int values.

    Args:
        mode: String name ("none", "rint", "round", "floor", "ceil", "trunc",
              "odd") or int (0-6)

    Returns:
        Integer mode value

    Raises:
        ValueError: If mode is not a valid name or is out of range [0, 6]
    """
    if isinstance(mode, bool):
        raise ValueError(f"Invalid rounding mode {mode!r}. Expected str name or int in range [0, 6].")
    if isinstance(mode, int):
        max_mode = max(CAST_MODE_NAMES.values())
        if not 0 <= mode <= max_mode:
            raise ValueError(f"Invalid rounding mode {mode}. Expected int in range [0, {max_mode}].")
        return mode
    mode_val = CAST_MODE_NAMES.get(mode)
    if mode_val is None:
        raise ValueError(f"Invalid rounding mode '{mode}'. Expected one of {list(CAST_MODE_NAMES.keys())}.")
    return mode_val


SATURATION_MODE_NAMES: dict[str, int] = {
    "off": 0,
    "on": 1,
}

#: What a cast does when it carries no ``saturation_mode`` kwarg, for an
#: **integer** destination. That is where the two modes are a genuine choice: no
#: standard fixes what a float-to-int or a narrowing int-to-int overflow
#: produces, clamping is the safer of the two to get by accident, and on A2/A3 it
#: is also the conversion the assembler performs natively rather than emulating.
#:
#: A **float** destination has no default here — see
#: :func:`default_saturation_mode_for`.
#:
#: Only a *deviation* from the applicable default is recorded on the call, so a
#: cast that wants it carries no kwarg — the same shape a pass-synthesized cast
#: has, which is what keeps a printed cast re-parsing to the same IR. Mirrors
#: ``ir::DefaultSaturationModeFor`` in ``include/pypto/ir/cast_saturation.h``.
DEFAULT_SATURATION_MODE: str = "on"


def default_saturation_mode_for(target_dtype: DataType | int | None) -> int | None:
    """The saturation a cast to ``target_dtype`` gets when it does not ask, or None.

    None means "whatever the target does": no ``satmode`` is emitted and the
    lowering is exactly what it was before this kwarg existed. Only an integer
    destination defaults to saturating.

    A float destination is a different question with an existing answer: IEEE says
    an out-of-range narrowing yields an infinity, ``torch`` agrees, and
    ``docs/en/user/precision/00-workflow.md`` asserts PyPTO matches them
    bit-for-bit on ``INT32 -> FP16``. Defaulting those to saturating broke that
    block on the a2a3 simulator (65520 clamped to 65504 instead of overflowing to
    inf), so float destinations keep the target's own behavior unless asked.

    Args:
        target_dtype: The cast's destination dtype, or None when unknown

    Returns:
        The default saturation int, or None to leave it to the target
    """
    if target_dtype is None:
        return None
    # DataType has no constructor from a type code (mirrors pl.cast in
    # unified_ops); kept verbatim under ignore.
    dtype = DataType(target_dtype) if isinstance(target_dtype, int) else target_dtype  # type: ignore[reportCallIssue]
    if not dtype.is_int():
        return None
    return SATURATION_MODE_NAMES[DEFAULT_SATURATION_MODE]


def resolve_saturation_mode(saturation_mode: object) -> int:
    """Resolve destination saturation to int, accepting both names and int values.

    Args:
        saturation_mode: String name ("off", "on") or int (0 or 1)

    Returns:
        Integer saturation mode value

    Raises:
        ValueError: If the value is not a valid name and not 0 or 1
    """
    if isinstance(saturation_mode, bool):
        # ``True``/``False`` read as 1/0 but say nothing about saturation; refuse
        # them so a stray predicate cannot silently select a conversion mode.
        raise ValueError(
            f"Invalid saturation_mode {saturation_mode!r}. Expected one of "
            f"{list(SATURATION_MODE_NAMES.keys())} or an int in (0, 1)."
        )
    if isinstance(saturation_mode, int):
        if saturation_mode not in SATURATION_MODE_NAMES.values():
            raise ValueError(f"Invalid saturation_mode {saturation_mode}. Expected int 0 (off) or 1 (on).")
        return saturation_mode
    value = SATURATION_MODE_NAMES.get(saturation_mode) if isinstance(saturation_mode, str) else None
    if value is None:
        raise ValueError(
            f"Invalid saturation_mode {saturation_mode!r}. "
            f"Expected one of {list(SATURATION_MODE_NAMES.keys())} or an int in (0, 1)."
        )
    return value


def resolve_saturation_deviation(
    saturation_mode: str | int | None, target_dtype: DataType | int | None = None
) -> int | None:
    """The ``saturation_mode`` int to record on a cast, or None to record nothing.

    A cast carries the kwarg only when it *deviates* from what the destination
    already defaults to, so this is the single place the record-a-deviation rule
    lives. Asking for None, or naming the destination's own default explicitly,
    both leave the call bare — which is also the shape a pass-synthesized cast
    has, so the two print and re-parse alike.

    Args:
        saturation_mode: "off"/"on", 0/1, or None to take the destination default
        target_dtype: The cast's destination dtype, which selects that default

    Returns:
        The int to store, or None when the request is already the default

    Raises:
        ValueError: If the value is not a valid name and not 0 or 1
    """
    default = default_saturation_mode_for(target_dtype)
    if saturation_mode is None:
        return None
    requested = resolve_saturation_mode(saturation_mode)
    return None if requested == default else requested


def has_partial_valid_region(expr: _ir.Expr) -> bool:
    """Whether a tensor/tile value already declares less valid data than it can hold.

    An explicit ``valid_shape`` survives type canonicalization only when it really
    differs from the physical shape, so a non-empty one means the value carries
    padding that a reader has to respect.

    Args:
        expr: A tensor- or tile-typed expression

    Returns:
        True when the expression's view narrows it below its physical shape
    """
    expr_type = expr.type
    view = getattr(expr_type, "tensor_view", None)
    if view is None:
        view = getattr(expr_type, "tile_view", None)
    return view is not None and bool(view.valid_shape)


# Directory holding the ``pypto`` package, with a trailing separator so the
# match is on a path *component*. A frame whose file lives under it is library
# code, never the call site a user-facing warning should name. Without the
# separator a sibling like ``<parent>/pypto_kernels/k.py`` would prefix-match
# ``<parent>/pypto`` and a real user frame would be skipped.
#
# Normalized with ``abspath``, never ``resolve()``: this is compared against
# frames' ``co_filename``, which keeps the spelling the import used and does
# *not* follow symlinks. Resolving only this side makes the two disagree
# whenever the package is reached through a symlinked path -- every library
# frame then reads as user code, the walk below stops at 1, and the warning
# names its own line. ``abspath`` normalizes without following links, so both
# sides stay in the spelling the import system recorded.
_PYPTO_PACKAGE_PREFIX = f"{Path(os.path.abspath(__file__)).parent.parent}{os.sep}"


def caller_warning_stacklevel() -> int:
    """``stacklevel`` naming the nearest frame outside the ``pypto`` package.

    A literal ``stacklevel=2`` names the *immediate* caller, which is user code
    only when the warning site is called directly. Reached through a wrapper —
    ``pl.slice`` dispatching to ``tensor.slice``, say — that frame is library
    code instead, and the damage is worse than a misleading filename: Python's
    default filter dedupes on ``(text, category, lineno)`` recorded in the
    frame at ``stacklevel``, so every user call site collapses onto one fixed
    library line and only the first warning of many is ever shown.

    Walking out to the first non-``pypto`` frame keeps one warning per real
    call site through any depth of forwarding. Call it from the frame that
    invokes :func:`warnings.warn`.

    Returns:
        A ``stacklevel`` for :func:`warnings.warn`, at least 1
    """
    frame = inspect.currentframe()
    if frame is not None:
        frame = frame.f_back  # the caller, i.e. the frame that will warn
    level = 1
    while frame is not None:
        if not frame.f_code.co_filename.startswith(_PYPTO_PACKAGE_PREFIX):
            return level
        frame = frame.f_back
        level += 1
    # Every frame is library code (e.g. the DSL parser drives the wrapper with
    # no user frame below it). Name the outermost one rather than a bare 1.
    return max(level - 1, 1)


def _to_int32_scalar(value: int | _ir.Expr, span: _ir.Span) -> _ir.Expr:
    """Normalize a seed value to an INT32 scalar expression.

    Shared by the counter-based ``random`` ops (tensor and tile), which coerce
    every key/counter word to an INT32 scalar before building the call.
    """
    if isinstance(value, _ir.Expr):
        if isinstance(value, _ir.ConstInt) and value.dtype != DataType.INT32:
            return _ir.ConstInt(value.value, DataType.INT32, span)
        return value
    return _ir.ConstInt(value, DataType.INT32, span)


def _elem_dtype(operand: _ir.Expr) -> DataType | None:
    """Element dtype of a tile/tensor operand, or None if not statically known."""
    operand_type = operand.type
    if isinstance(operand_type, (_ir.TileType, _ir.TensorType, _ir.DistributedTensorType)):
        return operand_type.dtype
    return None


def _check_not_index_scalar(scalar: _ir.Expr, target: DataType | None) -> None:
    """Reject a non-constant ``index`` scalar operand with an actionable hint.

    ``index`` is never a legal operand type for a ``pto.t*s`` instruction. A
    *constant* carrying it is merely the parser's placeholder and is re-typed
    silently, but a *value* -- a loop variable, ``pl.dim(...)``, an offset -- needs
    a real conversion whose target only the user can choose.

    Raises:
        ValueError: If ``scalar`` is an ``index``-typed scalar expression.
    """
    scalar_type = scalar.type
    if not isinstance(scalar_type, _ir.ScalarType) or scalar_type.dtype != DataType.INDEX:
        return

    # Codegen lowers index->int via arith.index_cast but rejects index<->float
    # outright (pto_scalar_expr_codegen.cpp), so a float operand routes via INT32 --
    # an integer scalar against a float tile is accepted by the hardware ops.
    if target is not None and target.is_int():
        hint = f"pl.cast(<value>, pl.{str(target).upper()})"
    else:
        hint = "pl.cast(<value>, pl.INT32)"
    raise ValueError(
        f"Scalar operand has dtype `index`, which tile/tensor scalar instructions do "
        f"not accept. Convert it explicitly, e.g. {hint}."
    )


def _const_at_dtype(value: int | float, dtype: DataType, span: _ir.Span) -> _ir.Expr:
    """Build a scalar constant carrying exactly ``dtype``.

    The node kind follows ``dtype``, not the Python type of ``value``: codegen
    dispatches on ConstInt vs ConstFloat, so an int paired with a float dtype
    must become a ConstFloat or MLIR receives ``arith.constant 5 : f32``.

    Raises:
        ValueError: If ``value`` is a non-integral float and ``dtype`` is not
            floating-point.
    """
    if dtype.is_float():
        return _ir.ConstFloat(float(value), dtype, span)
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"Cannot represent non-integral floating-point constant {value} as {dtype}")
    return _ir.ConstInt(int(value), dtype, span)


def _placeholder_value(scalar: int | float | _ir.Expr, hint_dtype: DataType | None) -> int | float | None:
    """Numeric value of a re-typable scalar placeholder, or ``None`` to pass through.

    A scalar is a re-typable placeholder when it is a raw Python literal or the
    parser's ``ConstInt(v, INDEX)`` -- these carry no deliberate dtype, so a caller
    may stamp one on. Any other expression already declares its dtype and is
    signalled with ``None`` so the caller keeps it unchanged; the sole exception is
    a non-constant ``index`` value, rejected here via ``_check_not_index_scalar``
    (``hint_dtype`` shapes the ``pl.cast`` hint).

    Returns:
        The literal/placeholder value to re-stamp, or ``None`` for an already-typed
        expression that must be left as-is.
    """
    if not isinstance(scalar, _ir.Expr):
        return scalar  # raw Python literal
    if isinstance(scalar, _ir.ConstInt) and scalar.dtype == DataType.INDEX:
        return scalar.value  # parser's INDEX placeholder
    _check_not_index_scalar(scalar, hint_dtype)
    return None  # already-typed expr -- leave untouched


def _normalize_scalar_operand(
    operand: _ir.Expr,
    scalar: int | float | _ir.Expr,
    span: _ir.Span,
    *,
    fallback_int_dtype: DataType = DataType.INT32,
    fallback_float_dtype: DataType = DataType.FP32,
    retype_constants: bool = False,
) -> _ir.Expr:
    """Normalize an untyped scalar constant to the paired tile/tensor element dtype.

    The DSL parser turns every bare int literal into ``ConstInt(v, INDEX)``
    (``ast_parser.parse_constant``). ``index`` is not a legal operand type for any
    ``pto.t*s`` instruction, and at the tensor level it also propagates through
    ``PromoteDataTypes`` into the *result* tensor dtype. ``INDEX`` is therefore
    treated as "dtype not yet decided" and re-stamped to the ``operand`` element
    dtype, alongside raw Python literals which carry no dtype at all.

    Any constant that already carries a real dtype is normally left untouched -- an
    explicit ``pl.const(42, pl.INT32)`` is a deliberate user annotation, not a
    placeholder. Operators whose instruction contract requires immediate constants
    to match the paired operand can opt into retyping all constants.
    Unless ``retype_constants`` is enabled, a float literal paired with an integer
    operand keeps ``fallback_float_dtype`` so existing promotion semantics
    (``int32_tensor * 2.5 -> fp32``) are preserved.

    Args:
        operand: The tile/tensor the scalar is paired with.
        scalar: Python int/float, or an existing IR expression.
        span: Span for any constant created here.
        fallback_int_dtype: Int dtype used when ``operand`` is not statically typed.
        fallback_float_dtype: Float dtype used when ``operand`` is not statically typed.
        retype_constants: Restamp typed integer/float constants to the operand dtype.

    Returns:
        An expression whose dtype matches the operand element dtype where the rule
        above applies; otherwise ``scalar`` unchanged.

    Raises:
        ValueError: If ``scalar`` is a non-constant ``index`` value (see
            ``_check_not_index_scalar``) -- convert it with ``pl.cast``.
    """
    target = _elem_dtype(operand)
    if retype_constants and isinstance(scalar, (_ir.ConstInt, _ir.ConstFloat)):
        value = scalar.value
    else:
        value = _placeholder_value(scalar, target)
    if value is None:
        assert isinstance(scalar, _ir.Expr)  # _placeholder_value returns None only for exprs
        return scalar  # already-typed expr, kept as-is

    # Unknown operand type, or a float constant on an integer operand: fall back
    # to the literal-kind default so promotion behaviour is unchanged.
    if target is None or (not retype_constants and isinstance(value, float) and target.is_int()):
        target = fallback_float_dtype if isinstance(value, float) else fallback_int_dtype

    if retype_constants and target.is_int() and isinstance(value, float) and not value.is_integer():
        raise ValueError(
            f"Cannot retype non-integral floating-point constant {value} to integer dtype "
            f"{target}; use an integral value or an explicit cast"
        )

    if target.is_float() or target.is_int():
        return _const_at_dtype(value, target, span)

    # Neither int nor float (e.g. BOOL): keep prior behaviour.
    return _normalize_expr(scalar, span, int_dtype=fallback_int_dtype, float_dtype=fallback_float_dtype)


def _normalize_signless_same_width_scalar_operand(
    operand: _ir.Expr,
    scalar: int | float | _ir.Expr,
    span: _ir.Span,
    *,
    retype_constants: bool = False,
) -> _ir.Expr:
    """Normalize constants to PTOAS's same-width signless scalar encoding."""
    is_placeholder = not isinstance(scalar, _ir.Expr) or (
        isinstance(scalar, _ir.ConstInt) and scalar.dtype == DataType.INDEX
    )
    scalar_expr = _normalize_scalar_operand(
        operand,
        scalar,
        span,
        retype_constants=retype_constants,
    )
    if not is_placeholder and not retype_constants:
        return scalar_expr
    operand_dtype = _elem_dtype(operand)
    if operand_dtype is None or not isinstance(scalar_expr, _ir.ConstInt):
        return scalar_expr

    signed_dtype_and_bits = {
        DataType.UINT8: (DataType.INT8, 8),
        DataType.UINT16: (DataType.INT16, 16),
        DataType.UINT32: (DataType.INT32, 32),
    }.get(operand_dtype)
    if signed_dtype_and_bits is None:
        return scalar_expr

    signed_dtype, bits = signed_dtype_and_bits
    value = scalar_expr.value
    if value >= 1 << (bits - 1):
        value -= 1 << bits
    return _ir.ConstInt(value, signed_dtype, span)


def _normalize_const_to_dtype(
    scalar: int | float | _ir.Expr,
    dtype: DataType,
    span: _ir.Span,
    *,
    float_dtype: DataType = DataType.FP32,
) -> _ir.Expr:
    """Re-stamp an untyped scalar constant whose dtype is fixed by the operator.

    Handles constant-only scalar slots such as a ``full`` fill value, a mode
    flag, or a float coefficient. Shares the placeholder rule via
    ``_placeholder_value`` (only the parser's ``INDEX`` constants and raw Python
    literals are re-typed; an already-typed constant is returned unchanged so a
    parser-folded value keeps its dtype), and a float literal paired with an
    integer ``dtype`` keeps ``float_dtype``.

    Raises:
        ValueError: If ``scalar`` is a non-constant ``index`` value (see
            ``_check_not_index_scalar``) -- convert it with ``pl.cast``.
    """
    value = _placeholder_value(scalar, dtype)
    if value is None:
        assert isinstance(scalar, _ir.Expr)  # _placeholder_value returns None only for exprs
        return scalar  # already-typed expr, kept as-is

    target = float_dtype if (isinstance(value, float) and dtype.is_int()) else dtype
    return _const_at_dtype(value, target, span)


def resolve_fixpipe_epilogue(
    op_name: str, pre_quant: float | _ir.Expr | None, pre_relu: bool | _ir.Expr
) -> tuple[float | None, bool]:
    """Normalize the FIXPIPE ``pre_quant`` / ``pre_relu`` pair to plain Python values.

    Both reach the op builders two ways. From Python they arrive as a ``float``
    and a ``bool``; from a ``@pl.program`` body the DSL parser has already folded
    the literal into a ``ConstFloat`` / ``ConstInt`` node. That difference is not
    cosmetic in either direction — ``float()`` raises on a folded scale, and a
    folded ``pre_relu=False`` is truthy *as an object*, so a naive check would
    turn the activation on. Every caller resolves through here so the two cannot
    disagree about what the author wrote.

    A genuinely runtime value is rejected rather than reinterpreted: the fix-pipe
    reads its scale from a configuration register written at assembly time and
    picks its activation as an instruction mode, so neither can depend on a value
    the kernel computes.

    Args:
        op_name: Operator name, used in the error message.
        pre_quant: FP32 scale, ``None``, or a parser-folded constant node.
        pre_relu: Bool, or a parser-folded constant node.

    Returns:
        ``(scale or None, relu)`` as plain Python values.

    Raises:
        TypeError: If either argument is a runtime expression.
    """
    scale: float | None = None
    if pre_quant is not None:
        if isinstance(pre_quant, (_ir.ConstFloat, _ir.ConstInt)):
            scale = float(pre_quant.value)
        elif isinstance(pre_quant, _ir.Expr):
            raise TypeError(
                f"{op_name}: pre_quant must be a compile-time constant scale, got a "
                f"{type(pre_quant).__name__} expression. The fix-pipe reads the scale out of a "
                "configuration register written at assembly time, so a runtime scalar cannot be "
                "encoded into it; hoist the value to a Python float, or scale in the vector unit."
            )
        else:
            scale = float(pre_quant)

    if isinstance(pre_relu, (_ir.ConstFloat, _ir.ConstInt)):
        relu = bool(pre_relu.value)
    elif isinstance(pre_relu, _ir.Expr):
        raise TypeError(
            f"{op_name}: pre_relu must be a compile-time bool, got a {type(pre_relu).__name__} "
            "expression. The activation is an instruction mode chosen at assembly time, not a "
            "runtime predicate."
        )
    else:
        relu = bool(pre_relu)

    return scale, relu


__all__ = [
    "CAST_MODE_NAMES",
    "DEFAULT_SATURATION_MODE",
    "default_saturation_mode_for",
    "SATURATION_MODE_NAMES",
    "_get_span_or_capture",
    "_normalize_const_to_dtype",
    "_normalize_expr",
    "_normalize_reg_block_stride",
    "_normalize_scalar_operand",
    "_normalize_shape",
    "_normalize_signless_same_width_scalar_operand",
    "_to_int32_scalar",
    "_to_make_tuple",
    "derived_return_types",
    "first_return_types_from_body",
    "first_return_value_types",
    "has_partial_valid_region",
    "resolve_cast_mode",
    "resolve_fixpipe_epilogue",
    "resolve_saturation_deviation",
    "resolve_saturation_mode",
    "signature_expressible",
    "use_parser_span",
    "set_pinned_span",
    "reset_pinned_span",
    "current_pinned_span",
]


def return_value_types(fn: "_ir.Function") -> list["_ir.Type"]:
    """Return one consistent type list shared by all traced return paths.

    Staged ``if``/loop tracing retains a ReturnStmt in each mutually
    exclusive branch. Those statements describe alternative paths, not extra
    function results. Merge equivalent paths and return an UnknownType marker
    when paths disagree so the declared-return check still rejects the program.
    """
    paths: list[list[_ir.Type]] = []

    class _V(_ir.IRVisitor):
        def visit_return_stmt(self, op: _ir.ReturnStmt) -> None:
            values = [value.type for value in op.value]
            # A direct multi-return call is represented as one TupleType
            # expression in the body, while the function signature carries
            # the parser-compatible flat element list. Recover that boundary
            # before comparing the trace with the declaration.
            if (
                len(values) == 1
                and isinstance(values[0], _ir.TupleType)
                and (not fn.return_types or len(fn.return_types) > 1)
            ):
                values = list(values[0].types)
            paths.append(values)
            super().visit_return_stmt(op)

    _V().visit_function(fn)
    if not paths:
        return []
    first = paths[0]
    if all(
        len(path) == len(first)
        and all(
            _ir.structural_equal(expected, actual, enable_auto_mapping=False)
            for expected, actual in zip(first, path)
        )
        for path in paths[1:]
    ):
        return first
    return [_ir.UnknownType()]


def _param_extent_symbols(fn: "_ir.Function") -> set[int]:
    """The ids of the Vars ``fn``'s printed signature can name: every param
    Var itself (a scalar param is spellable inside an annotation, e.g. a view's
    ``valid_shape``) and the shape-extent Vars its shaped params declare
    (module-scoped ``pl.dynamic`` Vars)."""
    ids: set[int] = set()
    for param in fn.params:
        ids.add(param.unique_id)
        param_type = param.type
        if isinstance(param_type, _ir.ShapedType):
            for extent in param_type.shape:
                if isinstance(extent, _ir.Var):
                    ids.add(extent.unique_id)
    return ids


def _type_extent_symbols(t: "_ir.Type") -> set[int]:
    """The ids of every Var the printed form of *t* names: shape dims (also
    inside extent expressions) and view metadata
    (``valid_shape``/``stride``/``start_offset``), recursively through tuple
    elements."""
    ids: set[int] = set()

    def walk_expr(expr: "_ir.Expr | None") -> None:
        if expr is None:
            return
        if isinstance(expr, _ir.Var):
            ids.add(expr.unique_id)
            return
        for attr in ("left", "right", "operand"):
            child = getattr(expr, attr, None)
            if isinstance(child, _ir.Expr):
                walk_expr(child)

    def walk_type(type_: "_ir.Type") -> None:
        if isinstance(type_, _ir.TupleType):
            for element in type_.types:
                walk_type(element)
        elif isinstance(type_, _ir.ShapedType):
            for dim in type_.shape:
                walk_expr(dim)
            tensor_view = getattr(type_, "tensor_view", None)
            if tensor_view is not None:
                for dim in [*tensor_view.valid_shape, *tensor_view.stride]:
                    walk_expr(dim)
            tile_view = getattr(type_, "tile_view", None)
            if tile_view is not None:
                for dim in [*tile_view.valid_shape, *tile_view.stride]:
                    walk_expr(dim)
                walk_expr(tile_view.start_offset)

    walk_type(t)
    return ids


def signature_expressible(t: "_ir.Type", fn: "_ir.Function") -> bool:
    """Can ``t`` be spelled in ``fn``'s printed signature (the ``->``
    annotation)? Every Var its printed form names must be one of the
    function's param-declared symbols or a constant; a body-local Var has no
    name in scope at the signature."""
    return _type_extent_symbols(t) <= _param_extent_symbols(fn)


def derived_return_types(fn: "_ir.Function") -> list["_ir.Type"]:
    """The sound annotationless-return derivation: the return types
    recovered from ``fn``'s traced body, when the printed signature can
    spell every one of them. ``[]`` otherwise — the derivation is
    all-or-nothing, never partial.

    Two guards keep the pin from lying (the migration contract: no
    annotation that misreports the values operations produce):

    * Paths disagree (``return_value_types`` yields an UnknownType) → no
      pin. A signature carrying UnknownType would type every caller query
      as Unknown — and a Submit's ``Tuple[<ret>, TASK_ID]`` built from it
      is exactly the silently-wrong state. The parser's call-typing
      fallback (``first_return_value_types`` below) keeps ``[]`` for the
      same reason.
    * Any recovered type is inexpressible (a body-local extent Var) → no
      pin for the *whole* function. Pinning the expressible subset of a
      multi-return would change the signature's arity — a stronger lie
      than keeping ``[]`` (the AST keeps ``return_types=[]`` for exactly
      this case).
    """
    actual = return_value_types(fn)
    if not actual or any(isinstance(t, _ir.UnknownType) for t in actual):
        return []
    if not all(signature_expressible(t, fn) for t in actual):
        return []
    return actual


class _FirstReturnTypeCollector(_ir.IRVisitor):
    """Capture the value types of the first ``return <values>`` in a body."""

    def __init__(self) -> None:
        super().__init__()
        self.types: list[_ir.Type] | None = None

    def visit_return_stmt(self, op: _ir.ReturnStmt) -> None:
        if self.types is None and op.value:
            self.types = [v.type for v in op.value]
        super().visit_return_stmt(op)


def first_return_types_from_body(body: "_ir.Stmt | None") -> list["_ir.Type"]:
    """Recover concrete types from the first value-bearing return in *body*.

    Parser and tracing callers share this fallback for annotationless callees.
    Keeping the body traversal here prevents their return-type contracts from
    drifting while preserving an empty result for void, missing, or unknown
    returns.
    """
    if body is None:
        return []
    collector = _FirstReturnTypeCollector()
    collector.visit_stmt(body)
    types = collector.types
    if not types or any(isinstance(t, _ir.UnknownType) for t in types):
        return []
    return types


def first_return_value_types(fn: "_ir.Function") -> list["_ir.Type"]:
    """Effective return types derived from a function body's first return.

    The call-typing fallback for a callee that declared no ``->``: the
    function signature stays empty (a body-local extent cannot be spelled
    there, and the printed round-trip is unaffected), while a *call* recovers
    a concrete result type — the parser's ``_effective_return_types`` rule,
    shared here so the two frontends cannot drift. Recording only the first
    value-bearing return is sufficient: a function's returns are
    type-consistent. ``[]`` when the body has no value-bearing return or any
    recovered type is ``UnknownType`` — nothing to recover, and the call
    stays untyped exactly as before.
    """
    return first_return_types_from_body(fn.body)
