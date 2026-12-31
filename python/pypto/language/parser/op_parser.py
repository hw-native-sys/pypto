# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""DSL operator dispatch, argument conversion and buffer metadata."""

import ast
import inspect
from typing import Any, TypeGuard, cast

from pypto.ir import op as ir_op
from pypto.ir.utils import _const_at_dtype  # noqa: PLC2701
from pypto.language.distributed import op as _dsl_pld
from pypto.language.op import array_ops as _dsl_array
from pypto.language.op import mx_ops as _dsl_mx
from pypto.language.op import prefetch_ops as _dsl_prefetch
from pypto.language.op import reg_ops as _dsl_reg
from pypto.language.op import simt_ops as _dsl_simt
from pypto.language.op import system_ops as _dsl_system
from pypto.language.op import tensor_ops as _dsl_tensor
from pypto.language.op import tile_ops as _dsl_tile
from pypto.pypto_core import DataType, ir

from ._dsl_invoker import invoke_dsl
from .attr_parser import AttrParser
from .diagnostics import (
    BUG_CLASS_EXCEPTIONS,
    InvalidOperationError,
    ParserError,
    ParserSyntaxError,
    ParserTypeError,
    UnsupportedFeatureError,
    concise_error_message,
)
from .dispatch_semantics import DispatchSemantics
from .parser_state import (
    FunctionContext,
    ParseCallbacks,
    ParserServices,
    ProgramBindings,
)
from .region_context import RegionContext
from .syntax_helpers import (
    ENUM_VALUE_TYPES,
    PLD_CATEGORIES,
    references_ir_binding,
)
from .type_resolver import (
    _is_dump_call,  # noqa: PLC2701
)

# Position and keyword of the operand whose wrapper selects the dtype of Python constants.
_INFERRED_OPERANDS = {
    (_dsl_system, "set_outer_calendar_hash"): (0, "bucket"),
    (_dsl_tensor, "gather_compare"): (1, "kvalue"),
}


class OpParser:
    """DSL operator dispatch, argument conversion and buffer metadata."""

    def __init__(
        self,
        *,
        attrs: AttrParser,
        bindings: ProgramBindings,
        callbacks: ParseCallbacks,
        dispatch: DispatchSemantics,
        function: FunctionContext,
        regions: RegionContext,
        services: ParserServices,
    ) -> None:
        self.attrs = attrs
        self.bindings = bindings
        self.callbacks = callbacks
        self.dispatch = dispatch
        self.function = function
        self.regions = regions
        self.services = services
        # Buffer metadata registry for reserve_buffer().base attribute access
        self.buffer_meta: dict[str, dict[str, Any]] = {}
        # Ptr vars produced by printer-emitted pl.tile.alloc(...); allowed in
        # initialize_pipe so normalized IR round-trips while user pl.Ptr stays rejected.
        self.printed_tile_alloc_ptrs: set[int] = set()

    def parse_mx_op(self, name: str, call: ast.Call) -> ir.Expr:
        """Use the same Tensor/Tile wrappers as the top-level MX aliases."""
        if name not in _dsl_mx.__all__ or not inspect.isfunction(getattr(_dsl_mx, name)):
            raise InvalidOperationError(
                f"Unknown pl.mx operation: {name}", span=self.services.span_tracker.get_span(call)
            )
        return self.dispatch_op(_dsl_mx, "pl.mx", name, call)

    def parse_reg_op(self, name: str, call: ast.Call) -> ir.Expr:
        """Require a lexical register region before schema-validated dispatch."""
        self.regions.require_reg_scope(self.services.span_tracker.get_span(call))
        if name == "mem_bar":
            span = self.services.span_tracker.get_span(call)
            if len(call.args) == 1 and not call.keywords:
                node = call.args[0]
            elif not call.args and len(call.keywords) == 1 and call.keywords[0].arg == "kind":
                node = call.keywords[0].value
            else:
                raise ParserSyntaxError("reg.mem_bar requires exactly one kind", span=span)
            if references_ir_binding(node, self.services.scope_manager.lookup_var):
                raise ParserSyntaxError("reg.mem_bar kind must be a compile-time string", span=span)
            success, kind = self.services.expr_evaluator.try_eval_expr(node)
            if not success or not isinstance(kind, str):
                raise ParserSyntaxError("reg.mem_bar kind must be a compile-time string", span=span)
            # String operands are attributes, not scalar IR expressions. Keep
            # positional and printer-emitted keyword spellings equivalent.
            return ir.create_op_call("reg.mem_bar", [], {"kind": kind}, span)
        return self.dispatch_op(_dsl_reg, "pl.reg", name, call)

    def parse_simt_op(self, name: str, call: ast.Call) -> ir.Expr:
        """Parse the public and canonical SIMT operation spellings."""
        if name in {
            "abs",
            "min",
            "max",
            "exp",
            "log",
            "sqrt",
            "sin",
            "cos",
            "ceil",
            "floor",
            "rint",
            "round",
            "pow",
            "fma",
            "prmt",
            "mulhi",
            "mul_i32toi64",
            "div",
            "rem",
            "ftoi",
            "itof",
        }:
            return self.dispatch_op(
                _dsl_simt,
                "pl.simt",
                name,
                call,
                expression_args=True,
                expression_keywords=frozenset({"value", "lhs", "rhs", "acc", "selector"}),
                preserve_omitted_kwargs=True,
            )
        if name in {
            "bitcast",
            "ftof",
            "trap",
            "assert_",
            "atomic_sub",
            "atomic_and",
            "atomic_or",
            "atomic_xor",
            "atomic_add",
            "atomic_min",
            "atomic_max",
            "atomic_exch",
            "atomic_cas",
            "syncthreads",
            "threadfence",
            "threadfence_block",
            "vote_all",
            "vote_any",
            "vote_uni",
            "vote_ballot",
            "shuffle_idx",
            "shuffle_up",
            "shuffle_down",
            "shuffle_bfly",
            "redux_add",
            "redux_min",
            "redux_max",
        }:
            # The public wrappers own keyword binding and literal normalization,
            # just as they do for other schema-validated DSL operations.
            return self.dispatch_op(
                _dsl_simt,
                "pl.simt",
                name,
                call,
                expression_arg_indices=frozenset({0}) if name == "ftof" else frozenset(),
                expression_keywords=frozenset({"value"}) if name == "ftof" else frozenset(),
                preserve_omitted_kwargs=name
                in {"atomic_min", "atomic_max", "redux_min", "redux_max", "ftof"},
            )
        kwargs = self.parse_op_kwargs(call)
        args = call.args
        if name in {"thread_idx", "block_idx", "block_dim", "grid_dim"}:
            if len(args) == 1 and "axis" not in kwargs:
                if (
                    isinstance(args[0], ast.Name)
                    and self.services.scope_manager.lookup_var(args[0].id) is not None
                ):
                    raise ParserSyntaxError(
                        "SIMT coordinate queries require one typed pl.simt.Axis",
                        span=self.services.span_tracker.get_span(call),
                    )
                kwargs["axis"] = self.services.expr_evaluator.eval_expr(args[0])
                args = []
            if args or not isinstance(kwargs.get("axis"), ir.SimtAxis):
                raise ParserSyntaxError(
                    "SIMT coordinate queries require one typed pl.simt.Axis",
                    span=self.services.span_tracker.get_span(call),
                )
        result = ir.create_op_call(
            f"simt.{name}",
            [self.callbacks.expression(arg) for arg in args],
            kwargs,
            self.services.span_tracker.get_span(call),
        )
        return self.attrs.attach_op_attrs(result, self.attrs.parse_op_attrs(call))

    @staticmethod
    def _op_path(node: ast.expr) -> list[str]:
        """Split the qualified name of an operation or handle method."""
        parts: list[str] = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name):
            parts.append(node.id)
        parts.reverse()
        return parts

    def parse_op_call(self, call: ast.Call) -> ir.Expr:
        """Parse operation call like pl.tensor.create() or pl.add().

        Args:
            call: Call AST node

        Returns:
            IR expression from operation
        """
        func = call.func

        attrs = self._op_path(func)

        # pl.aiv_shard / pl.aic_gather (also pl.tile.aiv_shard / pl.tile.aic_gather
        # and the printed pl.tensor.aiv_shard / pl.tensor.aic_gather high-level
        # form): the split mode is inherited from the enclosing ``pl.split_aiv``
        # scope, so intercept before the generic dispatch (the DSL wrapper raises
        # since it cannot resolve the scope mode). The emitted op namespace is
        # type-dispatched inside ``_parse_split_transfer_op`` (tensor.* for a
        # high-level Tensor operand, tile.* otherwise), so a printed
        # ``pl.tensor.aiv_shard(...)`` must also route here for print -> parse.
        if (
            attrs
            and attrs[0] == "pl"
            and attrs[-1] in ("aiv_shard", "aic_gather")
            and (len(attrs) == 2 or (len(attrs) == 3 and attrs[1] in ("tile", "tensor")))
        ):
            return self.parse_split_transfer_op(attrs[-1], call)

        # Both spellings go through the same typed DSL wrapper and source span.
        if isinstance(func, ast.Attribute) and func.attr == "set_config" and isinstance(func.value, ast.Name):
            setter = ast.copy_location(
                ast.Call(func=func, args=[func.value, *call.args], keywords=call.keywords), call
            )
            return self.parse_pld_category_op("system", "set_session_config", setter)

        # pld.<op> (2-segment unified short form)
        if len(attrs) == 2 and attrs[0] == "pld":
            return self.parse_pld_op(attrs[1], call)

        # pld.<category>.<op> (3-segment canonical form; category = system/tensor/tile)
        if len(attrs) == 3 and attrs[0] == "pld":
            return self.parse_pld_category_op(attrs[1], attrs[2], call)

        # pl.builtin.<category>.<op> (4-segment) — printer-emitted internal
        # builtin dispatch, e.g. ``pl.builtin.tensor.allreduce(...)``. Matched
        # on ``attrs[1]`` alone so a malformed spelling gets the namespace's own
        # diagnostic instead of falling through to the 2-segment unified path
        # and reporting the useless "Unknown operation 'pl.builtin'".
        if len(attrs) >= 2 and attrs[0] == "pl" and attrs[1] == "builtin":
            return self.parse_builtin_op(attrs[2:], call)

        scoped_ops = {
            "reg": self.parse_reg_op,
            "simt": self.parse_simt_op,
            "mx": self.parse_mx_op,
        }
        if len(attrs) == 3 and attrs[0] == "pl" and attrs[1] in scoped_ops:
            return scoped_ops[attrs[1]](attrs[2], call)

        # pl.tensor.{operation} (3-segment)
        if len(attrs) >= 3 and attrs[0] == "pl" and attrs[1] == "tensor":
            op_name = attrs[2]
            return self.parse_tensor_op(op_name, call)

        # pl.tile.{operation} (3-segment)
        if len(attrs) >= 3 and attrs[0] == "pl" and attrs[1] == "tile":
            op_name = attrs[2]
            return self.parse_tile_op(op_name, call)

        # pl.system.{operation} (3-segment)
        if len(attrs) >= 3 and attrs[0] == "pl" and attrs[1] == "system":
            op_name = attrs[2]
            return self.parse_system_op(op_name, call)

        # pl.array.{operation} (3-segment)
        if len(attrs) >= 3 and attrs[0] == "pl" and attrs[1] == "array":
            op_name = attrs[2]
            return self.parse_array_op(op_name, call)

        # pl.prefetch.{operation} (3-segment)
        if len(attrs) >= 3 and attrs[0] == "pl" and attrs[1] == "prefetch":
            op_name = attrs[2]
            return self.parse_prefetch_op(op_name, call)

        # pl.const(value, dtype) — typed constant literal
        if len(attrs) >= 2 and attrs[0] == "pl" and attrs[1] == "const":
            return self.parse_typed_constant(call)

        # pl.<DataType>.get_byte() — fold into compile-time int constant.
        # e.g. ``pl.FP32.get_byte()`` → 4, ``pl.INT32.get_byte()`` → 4.
        # The call has no side effects (GetByte is a pure accessor) so folding
        # at parse time is safe and lets it work directly inside traced bodies
        # without a separate import of the _window_byte_constants module.
        mx_dtype = (
            len(attrs) == 4
            and attrs[:2] == ["pl", "mx"]
            and attrs[2] in _dsl_mx.__all__
            and isinstance(getattr(_dsl_mx, attrs[2]), DataType)
        )
        if attrs[-1:] == ["get_byte"] and (mx_dtype or (len(attrs) == 3 and attrs[0] == "pl")):
            return self.parse_dtype_get_byte(attrs[-2], call)

        # pl.{operation} (2-segment, unified dispatch or promoted ops)
        if (
            len(attrs) >= 2
            and attrs[0] == "pl"
            and attrs[1] not in ("tensor", "tile", "system", "array", "prefetch")
        ):
            op_name = attrs[1]
            return self.parse_unified_op(op_name, call)

        raise UnsupportedFeatureError(
            f"Unsupported operation call: {ast.unparse(call)}",
            span=self.services.span_tracker.get_span(call),
            hint="Use pl.*, pl.tensor.*, pl.tile.*, or pl.system.* operations",
        )

    def parse_split_transfer_op(self, op_name: str, call: ast.Call) -> ir.Expr:
        """Parse ``pl.aiv_shard(x)`` / ``pl.aic_gather(x)``.

        The emitted op namespace is **type-dispatched** on the operand:

        - A high-level **Tensor** operand (``@pl.jit`` / ``pl.spmd`` author-facing
          form, e.g. a ``pl.matmul`` result or a GM tensor param) lowers to
          ``tensor.aiv_shard`` / ``tensor.aic_gather``. This form is
          **region-only** — it is reachable solely through the high-level scoped
          path below (which requires an enclosing ``pl.split_aiv`` region). A
          ``tensor.*`` op is lowered 1:1 to the matching ``tile.*`` op at
          ``ConvertTensorToTileOps``.
        - A **Tile** (or not-yet-typed) operand keeps the ``tile.aiv_shard`` /
          ``tile.aic_gather`` form, preserving the legacy ``@pl.program`` path.
        - A **distributed** tensor operand is rejected (AIV/AIC split only).

        Two surface forms reach this method:

        - **High-level scoped form** ``pl.aiv_shard(x)`` inside a
          ``for aiv_id in pl.split_aiv(mode=...)`` loop. The op inherits the
          split mode from the enclosing scope — the user does not (and must not)
          pass a ``split=`` / ``mode=`` kwarg. The mode is read off
          :attr:`_split_aiv_mode_stack` and stamped as the ``split`` attr. Both
          the tile and tensor forms are valid here.
        - **Outlined low-level form** ``pl.tile.aiv_shard(tile, split=N)`` with an
          explicit ``split=`` kwarg and NO enclosing ``pl.split_aiv`` loop. This
          is what the python printer emits for a function already lowered into
          the explicit ``split_aiv`` form (e.g. after ``LowerAutoVectorSplit`` /
          ``OutlineIncoreScopes``, or a hand-written ``split_aiv`` kernel). The
          split is carried on the op itself, so the form must round-trip without
          re-synthesising the loop wrapper. The explicit ``split`` is taken
          verbatim and stamped as the ``split`` attr. This form is **tile-only**:
          a high-level Tensor operand is rejected (wrap it in a
          ``pl.split_aiv`` region instead).
        """
        span = self.services.span_tracker.get_span(call)
        hint = (
            f"Write 'x = pl.{op_name}(tile)' inside a "
            "'for aiv_id in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):' loop; "
            "the split mode is taken from that scope."
        )

        # Detect the outlined low-level form: an explicit ``split=`` kwarg. A
        # ``mode=`` kwarg is never accepted (the mode is an integer ``split``
        # attr on the lowered op, never a SplitMode literal); any other kwarg is
        # rejected as well.
        explicit_split: ast.expr | None = None
        explicit_lane_stride: ast.expr | None = None
        for kw in call.keywords:
            if kw.arg == "split":
                explicit_split = kw.value
                continue
            if kw.arg == "lane_stride":
                # Compiler bookkeeping stamped by LowerAutoVectorSplit when it
                # balances a ragged boundary across the two AIV lanes; it only
                # ever appears alongside an explicit ``split=`` in the printed
                # outlined form, and is accepted here so that round-trips.
                explicit_lane_stride = kw.value
                continue
            if kw.arg == "mode":
                raise ParserSyntaxError(
                    f"pl.{op_name}() does not take a mode= argument — pass the lowered "
                    "integer 'split=' (outlined form) or rely on the enclosing "
                    "pl.split_aiv(mode=...) scope (high-level form)",
                    span=span,
                    hint=hint,
                )
            raise ParserSyntaxError(
                f"pl.{op_name}() does not accept keyword argument '{kw.arg}'",
                span=span,
                hint=hint,
            )

        if len(call.args) != 1:
            raise ParserSyntaxError(
                f"pl.{op_name}() takes exactly one positional argument (the tile to "
                f"{'shard' if op_name == 'aiv_shard' else 'gather'}), got {len(call.args)}",
                span=span,
                hint=hint,
            )
        operand_expr = self.callbacks.expression(call.args[0])

        # Reject distributed tensors outright — AIV/AIC split only. This must
        # come BEFORE the TensorType dispatch: ``DistributedTensorType`` is a
        # subclass of ``TensorType`` and would otherwise route to the tensor op.
        if isinstance(operand_expr.type, ir.DistributedTensorType):
            raise ParserSyntaxError(
                f"pl.{op_name} does not support distributed tensors (AIV/AIC split only)",
                span=span,
                hint=hint,
            )
        # Type-dispatch the emitted op namespace: a high-level Tensor operand
        # lowers to ``tensor.{op}`` (region-only, converted to the tile op at
        # ConvertTensorToTileOps); a Tile / not-yet-typed operand keeps the
        # legacy ``tile.{op}`` form.
        is_tensor_operand = isinstance(operand_expr.type, ir.TensorType)
        op_ns = "tensor" if is_tensor_operand else "tile"

        if explicit_split is not None:
            # Outlined form — bypass the scope-stack requirement; the split is
            # carried on the op. The printer emits a plain integer literal.
            # An explicit ``split=`` is ONLY valid in the outlined form (no
            # enclosing ``pl.split_aiv`` loop); inside such a loop the mode is
            # inherited from the scope and passing ``split=`` would silently
            # override it, so reject it there.
            if self.regions.split_aiv_mode_stack:
                raise ParserSyntaxError(
                    f"pl.{op_name}() does not take a split= argument inside a "
                    "'for ... in pl.split_aiv(...)' loop — the split mode is inherited "
                    "from that scope",
                    span=span,
                    hint=hint,
                )
            # The outlined form is tile-only: a high-level Tensor operand is not
            # valid here. The tensor form is reachable solely through the
            # region-scoped path (which carries the split mode on the region).
            if is_tensor_operand:
                raise ParserSyntaxError(
                    f"pl.{op_name}(..., split=N) does not accept a high-level Tensor "
                    "operand — the outlined split= form is tile-only. Wrap the Tensor "
                    "in a 'for aiv_id in pl.split_aiv(...)' region instead, which supplies "
                    "the split mode and lowers to the tile op.",
                    span=span,
                    hint=hint,
                )
            if not (isinstance(explicit_split, ast.Constant) and isinstance(explicit_split.value, int)):
                raise ParserSyntaxError(
                    f"pl.{op_name}(..., split=N) requires an integer split (the lowered "
                    "SplitMode value), got "
                    f"'{ast.unparse(explicit_split)}'",
                    span=span,
                    hint=hint,
                )
            kwargs: dict[str, Any] = {"split": int(explicit_split.value)}
            if explicit_lane_stride is not None:
                if op_name == "aic_gather":
                    raise ParserSyntaxError(
                        "pl.aic_gather() does not take a lane_stride= argument: only the Cube -> "
                        "Vector shard is ever rebalanced onto a ragged boundary's valid region, so "
                        "the gather always re-joins the lanes on the box partition",
                        span=span,
                        hint=hint,
                    )
                if not (
                    isinstance(explicit_lane_stride, ast.Constant)
                    and isinstance(explicit_lane_stride.value, int)
                ):
                    raise ParserSyntaxError(
                        f"pl.{op_name}(..., lane_stride=N) requires an integer partition stride, got "
                        f"'{ast.unparse(explicit_lane_stride)}'",
                        span=span,
                        hint=hint,
                    )
                kwargs["lane_stride"] = int(explicit_lane_stride.value)
            return ir.create_op_call(f"{op_ns}.{op_name}", [operand_expr], kwargs, span)

        # High-level scoped form — inherit the mode from the enclosing scope.
        # This is the only path that emits the tensor form (region-only).
        if not self.regions.split_aiv_mode_stack:
            raise ParserSyntaxError(
                f"pl.{op_name}() must be used inside a 'for ... in pl.split_aiv(...)' loop "
                "(or pass an explicit integer 'split=' in the outlined form); it otherwise "
                "inherits the split mode from that scope",
                span=span,
                hint=hint,
            )
        if explicit_lane_stride is not None:
            raise ParserSyntaxError(
                f"pl.{op_name}() does not take a lane_stride= argument inside a "
                "'for ... in pl.split_aiv(...)' loop — the partition follows the region's own "
                "per-lane offsets",
                span=span,
                hint=hint,
            )
        mode = self.regions.split_aiv_mode_stack[-1]
        return ir.create_op_call(f"{op_ns}.{op_name}", [operand_expr], {"split": int(mode.value)}, span)

    def parse_op_positional_arg(self, arg: ast.expr) -> Any:
        """Parse a positional op argument.

        Positional and keyword op arguments must agree: ``pl.fillpad(t,
        pl.PadValue.zero)`` means exactly what ``pl.fillpad(t,
        pad_value=pl.PadValue.zero)`` means. Wrappers have non-Expr parameter
        slots (dtypes, memory spaces, pad modes) that ``parse_expression``
        cannot represent, so those spellings are resolved here the same way
        ``_parse_op_kwargs`` resolves them.

        For ``ast.Attribute`` nodes (e.g. ``pl.INDEX``, ``pl.FP32``), try
        dtype resolution first so wrappers receive a ``DataType`` for slots
        like ``pl.cast(value, dtype)``, then closure evaluation for enum and
        numeric constants (``pl.PadValue.zero``, ``math.inf``) — neither of
        which ``parse_expression`` accepts. ``ast.Name`` resolves enums from
        the closure only when the name is not an IR variable; numeric closure
        names stay on the existing path, which materializes them as
        ``ConstInt`` / ``ConstFloat`` carrying the parser's chosen dtype.
        Everything else falls through to ``parse_expression``, which keeps
        Tensor/Tile/Scalar var lookups, list literals, etc. unchanged.
        """
        dumped_float = self.parse_dump_float_arg(arg)
        if dumped_float is not None:
            return dumped_float
        if isinstance(arg, ast.Attribute):
            # Tensor/Tile x.dtype comes from IR type metadata, not closure
            # evaluation. Preserve this path before guarding Python evaluation.
            try:
                return self.services.type_resolver.resolve_dtype(arg)
            except ParserError:
                pass
        attribute = arg.operand if isinstance(arg, ast.UnaryOp) and isinstance(arg.op, ast.USub) else arg
        if isinstance(attribute, ast.Attribute):
            # Closure evaluation must not bypass a runtime binding that shadows
            # any name in a compound base, including the operand of -math.inf.
            if references_ir_binding(attribute, self.services.scope_manager.lookup_var):
                return self.callbacks.expression(arg)
        if isinstance(arg, ast.Attribute):
            success, value = self.services.expr_evaluator.try_eval_expr(arg)
            # bool subclasses int — a positional ``True`` is not a numeric
            # constant slot, so leave it on the expression path.
            if success and (
                isinstance(value, ENUM_VALUE_TYPES)
                or (isinstance(value, (int, float)) and not isinstance(value, bool))
            ):
                return value
        elif isinstance(arg, ast.Name) and self.services.scope_manager.lookup_var(arg.id) is None:
            success, value = self.services.expr_evaluator.try_eval_expr(arg)
            if success and isinstance(value, ENUM_VALUE_TYPES):
                return value
        elif isinstance(arg, ast.UnaryOp) and isinstance(arg.op, ast.USub):
            # ``-math.inf`` — parse_expression would descend into the operand
            # and hit the standalone-attribute rejection. Only attributes are
            # intercepted; ``-<name>`` and ``-<literal>`` keep their existing
            # expression handling.
            if isinstance(arg.operand, ast.Attribute):
                success, value = self.services.expr_evaluator.try_eval_expr(arg.operand)
                if success and isinstance(value, (int, float)) and not isinstance(value, bool):
                    return -value
        return self.callbacks.expression(arg)

    def parse_dump_float_arg(self, arg: ast.expr) -> float | None:
        """Decode a lossless float spelling as an untyped Python operator argument.

        Operators choose literal dtypes from their inputs (e.g. FP16 adds), and
        full/padding slots require a Python number. Explicit ``pl.const`` keeps
        its typed IR path; the IR printer uses it to preserve constant dtypes.
        """
        operand = arg
        while isinstance(operand, ast.UnaryOp) and isinstance(operand.op, ast.USub):
            operand = operand.operand
        if not _is_dump_call(operand, "float64"):
            return None
        constant = self.callbacks.expression(arg)
        assert isinstance(constant, ir.ConstFloat)
        return constant.value

    def parse_op_kwargs(
        self,
        call: ast.Call,
        *,
        expression_keywords: frozenset[str] = frozenset(),
        inferred_operand: str | None = None,
    ) -> dict[str, Any]:
        """Parse keyword arguments for an operation call.

        Shared helper for tensor, tile, system, and unified op parsing.

        Args:
            call: Call AST node
            expression_keywords: Operand names that use positional expression parsing.
            inferred_operand: Operand whose wrapper infers the dtype of Python constants.

        Returns:
            Dictionary of keyword argument names to values
        """
        kwargs: dict[str, Any] = {}
        for keyword in call.keywords:
            # Op-call kwargs are always named; ``**`` spreads are not part of
            # the op-call grammar (keyword.arg is None only for those).
            key = cast("str", keyword.arg)
            value = keyword.value

            # ``attrs={...}`` is a generic compiler-internal attr dict (e.g.
            # ``pipeline_membership``), NOT an op kwarg. The dispatch helpers
            # extract it via ``_parse_op_attrs`` and re-attach it to the built
            # Call, so skip it here.
            if key == "attrs":
                continue

            if key == "acc_push_epilogue" and isinstance(value, ast.Dict):
                kwargs[key] = self.attrs.parse_acc_push_epilogue(value)
            elif key in expression_keywords:
                # Operand literals need the same dtype as positional operands;
                # compile-time attributes still use the value parsing below.
                kwargs[key] = self.callbacks.expression(value)
            elif key == "dtype":
                kwargs[key] = self.services.type_resolver.resolve_dtype(value)
            else:
                kwargs[key] = self.parse_op_value(value, infer_dtype=key == inferred_operand)
        return kwargs

    def parse_op_value(self, value: ast.expr, *, infer_dtype: bool = False) -> Any:
        """Preserve Python literals and captured values until the wrapper selects an operand dtype."""
        if (dumped_float := self.parse_dump_float_arg(value)) is not None:
            return dumped_float
        if isinstance(value, ast.Constant):
            return value.value
        if (
            infer_dtype
            and isinstance(value, (ast.BinOp, ast.UnaryOp))
            and self.callbacks.can_fold_expr(value)
        ):
            # Keep closure arithmetic in Python until the wrapper knows the source dtype.
            # The expression parser applies the same scope check before folding into IR.
            success, folded = self.services.expr_evaluator.try_eval_expr(value)
            if success:
                return folded
        if isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.USub):
            return self.resolve_unary_kwarg(value)
        if isinstance(value, ast.Name):
            return self.resolve_name_kwarg(value)
        if isinstance(value, ast.Attribute):
            return self.resolve_attribute_kwarg(value)
        if isinstance(value, ast.List):
            return self.resolve_list_kwarg(value)
        return self.callbacks.expression(value)

    def resolve_unary_kwarg(self, value: ast.UnaryOp) -> Any:
        """Resolve a unary op kwarg value (e.g., -1)."""
        if isinstance(value.operand, ast.Constant) and isinstance(value.operand.value, (int, float)):
            return -value.operand.value
        return self.parse_op_positional_arg(value)

    def resolve_name_kwarg(self, value: ast.Name) -> Any:
        """Resolve a Name kwarg value via scope lookup or closure eval."""
        if value.id in ["True", "False"]:
            return value.id == "True"
        if self.services.scope_manager.lookup_var(value.id) is not None:
            return self.callbacks.expression(value)  # IR var from scope
        # Not in IR scope — evaluate from closure (raises ParserTypeError if undefined)
        return self.services.expr_evaluator.eval_expr(value)

    def resolve_attribute_kwarg(self, value: ast.Attribute) -> Any:
        """Resolve an Attribute kwarg value (e.g., pl.FP32, config.field, pipe_buf.base)."""
        try:
            return self.services.type_resolver.resolve_dtype(value)
        except ParserTypeError:
            pass

        # Check buffer metadata registry (e.g., pipe_buf.base from reserve_buffer)
        if isinstance(value.value, ast.Name):
            meta = self.buffer_meta.get(value.value.id)
            if meta is not None and value.attr in meta:
                if value.attr == "base":
                    # Preserve the SSA handle rather than folding to an integer so
                    # normalization keeps the link to reserve_buffer / import_peer_buffer.
                    buf_var = self.services.scope_manager.lookup_var(value.value.id)
                    if isinstance(buf_var, ir.Expr) and isinstance(buf_var.type, ir.ScalarType):
                        return buf_var
                return meta[value.attr]
            tensor = self.services.scope_manager.lookup_var(value.value.id)
            if (
                value.attr == "shape"
                and isinstance(tensor, ir.Expr)
                and isinstance(tensor.type, ir.TensorType)
            ):
                return self.callbacks.expression(value)

        # Not a dtype or buffer attr — evaluate as a general expression from closure.
        if references_ir_binding(value, self.services.scope_manager.lookup_var):
            return self.callbacks.expression(value)
        return self.services.expr_evaluator.eval_expr(value)

    def track_buffer_meta(self, var_name: str, call: ast.Call) -> None:
        """Track kwargs from reserve_buffer and import_peer_buffer calls for later attribute access.

        Enables patterns like:
            pipe_buf = pl.reserve_buffer(..., base=0x1000)
            pl.aic_initialize_pipe(..., v2c_consumer_buf=pipe_buf.base)

            peer_buf = pl.import_peer_buffer(name="c2v_slot_buffer", peer_func="vector_bidir")
            pl.aic_initialize_pipe(..., c2v_consumer_buf=peer_buf.base)
        """
        func = call.func
        if not isinstance(func, ast.Attribute):
            return
        if func.attr not in ("reserve_buffer", "import_peer_buffer"):
            return
        meta: dict[str, Any] = {}
        for kw in call.keywords:
            if kw.arg is not None and isinstance(kw.value, ast.Constant):
                meta[kw.arg] = kw.value.value
        if func.attr == "reserve_buffer":
            # Index by (func_name, buffer_name) for cross-function import_peer_buffer resolution
            buf_name = meta.get("name")
            if buf_name is not None:
                self.bindings.buffer_name_meta[(self.function.func_name, buf_name)] = meta
        elif func.attr == "import_peer_buffer":
            # Resolve base from peer's reserve_buffer if available
            buf_name = meta.get("name")
            peer_func_name = meta.get("peer_func")
            if buf_name is not None and peer_func_name is not None:
                peer_key = (peer_func_name, buf_name)
                if peer_key in self.bindings.buffer_name_meta:
                    peer_meta = self.bindings.buffer_name_meta[peer_key]
                    if "base" in peer_meta:
                        meta["base"] = peer_meta["base"]
            if "base" not in meta:
                meta["base"] = -1  # AUTO sentinel
        if meta:
            self.buffer_meta[var_name] = meta

    def resolve_list_kwarg(self, value: ast.List) -> Any:
        """Resolve a List kwarg value, trying closure eval first."""
        # If any element refers to a name in IR scope, parse as IR expressions
        # (mirrors _resolve_name_kwarg: IR scope takes priority over closure)
        if any(
            isinstance(elt, ast.Name) and self.services.scope_manager.lookup_var(elt.id) is not None
            for elt in value.elts
        ):
            return self.callbacks.expression(value)
        success, result = self.services.expr_evaluator.try_eval_expr(value)
        if success and isinstance(result, list):
            return cast("list[Any]", result)
        return self.callbacks.expression(value)

    def parse_ptr_reservation(self, call: ast.Call) -> ir.Expr | None:
        """Only a direct annotated reservation chooses a Ptr result."""
        import pypto.language.op as pl_op  # noqa: PLC0415

        func = call.func
        if not isinstance(func, ast.Attribute) or func.attr not in ("reserve_buffer", "import_peer_buffer"):
            return None
        root = func.value
        if isinstance(root, ast.Attribute) and root.attr == "system":
            root = root.value
        elif getattr(pl_op, func.attr, None) is not getattr(_dsl_system, func.attr):
            return None
        if not isinstance(root, ast.Name) or root.id != "pl":
            return None
        span = self.services.span_tracker.get_span(call)
        args = [self.parse_op_positional_arg(arg) for arg in call.args]
        kwargs = self.parse_op_kwargs(call)
        attrs = self.attrs.parse_op_attrs(call)
        try:
            # Bind the public signature before adding the private IR selector.
            bound = inspect.signature(getattr(_dsl_system, func.attr)).bind(*args, **kwargs)
            bound.apply_defaults()
            bound.arguments.pop("span")
            result = ir.create_op_call(f"system.{func.attr}", [], {**bound.arguments, "as_ptr": True}, span)
        except (TypeError, ValueError) as exc:
            raise InvalidOperationError(f"pl.system.{func.attr}: {exc}", span=span) from exc
        return self.attrs.attach_op_attrs(result, attrs)

    def record_ptr_binding(self, target: ir.Var, value: ir.Expr) -> None:
        """Keep the allocation origin across Ptr copies and drop it on reassignment."""
        if not isinstance(target.type, ir.PtrType):
            return
        if (isinstance(value, ir.Call) and value.op.name == ir.get_op("tile.alloc").name) or (
            isinstance(value, ir.Var) and value.unique_id in self.printed_tile_alloc_ptrs
        ):
            self.printed_tile_alloc_ptrs.add(target.unique_id)
        else:
            self.printed_tile_alloc_ptrs.discard(target.unique_id)

    def _extract_printed_pipe_ptrs(
        self, op_name: str, args: list[object], kwargs: dict[str, Any]
    ) -> dict[int, ir.Var]:
        """Swap printer-emitted tile.alloc Ptr vars out of initialize_pipe during validation."""
        printed_pipe_ptrs: dict[int, ir.Var] = {}
        if op_name not in ("aic_initialize_pipe", "aiv_initialize_pipe") or not self.printed_tile_alloc_ptrs:
            return printed_pipe_ptrs
        for idx, key in enumerate(("c2v_consumer_buf", "v2c_consumer_buf")):
            if idx < len(args):
                val = args[idx]
                if isinstance(val, ir.Var) and val.unique_id in self.printed_tile_alloc_ptrs:
                    printed_pipe_ptrs[idx] = val
                    args[idx] = 1
            elif key in kwargs:
                val = kwargs[key]
                if isinstance(val, ir.Var) and val.unique_id in self.printed_tile_alloc_ptrs:
                    printed_pipe_ptrs[idx] = val
                    kwargs[key] = 1
        return printed_pipe_ptrs

    @staticmethod
    def _restore_printed_pipe_ptrs(result: Any, printed_pipe_ptrs: dict[int, ir.Var], span: ir.Span) -> Any:
        if not printed_pipe_ptrs or not isinstance(result, ir.Call):
            return result
        call_args = list(result.args)
        for idx, ptr_var in printed_pipe_ptrs.items():
            call_args[idx] = ptr_var
        return ir.create_op_call(result.op.name, call_args, result.kwargs, span)

    def dispatch_op(
        self,
        module: Any,
        module_name: str,
        op_name: str,
        call: ast.Call,
        *,
        expression_args: bool = False,
        expression_arg_indices: frozenset[int] = frozenset(),
        expression_keywords: frozenset[str] = frozenset(),
        preserve_omitted_kwargs: bool = False,
    ) -> ir.Expr:
        """Dispatch an op call to a DSL wrapper module.

        The wrapper owns type-checking and dispatch (e.g. ``tile.add`` already
        routes scalar rhs to ``tile.adds``); the parser only parses args, wraps
        them as DSL types via :func:`invoke_dsl`, pins the call-site span
        through a contextvar, and unwraps the result.

        Args:
            module: A DSL op submodule (``_dsl_tensor`` / ``_dsl_tile`` /
                ``_dsl_system``) or the unified ``pypto.language.op`` namespace.
            module_name: Human-readable module name for error messages.
            op_name: Name of the operation to look up on the module.
            call: Call AST node.
            expression_args: Parse all positional operands as typed IR expressions.
            expression_arg_indices: Positional operand slots requiring typed expressions.
            expression_keywords: Keyword operands parsed as typed IR expressions.
            preserve_omitted_kwargs: Preserve implicit IR defaults during text round trips.

        Returns:
            IR expression from the operation.
        """
        if not hasattr(module, op_name):
            raise InvalidOperationError(
                f"Unknown {module_name} operation: {op_name}",
                span=self.services.span_tracker.get_span(call),
                hint=f"Check if '{op_name}' is a valid {module_name} operation",
            )
        # SIMT math requires typed scalar operands. Generic wrappers retain
        # Python numeric values for slots such as full/padding and choose their
        # own literal dtype, so keep the two argument contracts explicit.
        # Mixed signatures such as ftof(value, dtype) need typed value operands
        # while retaining dtype/enum resolution in their other positional slots.
        args: list[object] = []
        inferred_index, inferred_operand = _INFERRED_OPERANDS.get((module, op_name), (None, None))
        for index, arg in enumerate(call.args):
            if expression_args or index in expression_arg_indices:
                args.append(self.callbacks.expression(arg))
            elif op_name in ("aic_initialize_pipe", "aiv_initialize_pipe") and index < 2:
                # Buffer handles use the keyword semantics, including None and .base.
                args.append(self.parse_op_value(arg))
            elif index == inferred_index:
                args.append(self.parse_op_value(arg, infer_dtype=True))
            else:
                args.append(self.parse_op_positional_arg(arg))
        kwargs = self.parse_op_kwargs(
            call,
            expression_keywords=expression_keywords,
            inferred_operand=inferred_operand,
        )
        attrs = self.attrs.parse_op_attrs(call)
        op_func = getattr(module, op_name)
        span = self.services.span_tracker.get_span(call)
        printed_pipe_ptrs = self._extract_printed_pipe_ptrs(op_name, args, kwargs)
        if module_name == "pl" and any(
            isinstance(arg, ir.Expr) and isinstance(arg.type, ir.RegType) for arg in (*args, *kwargs.values())
        ):
            self.regions.require_reg_scope(span)
        try:
            result = self._restore_printed_pipe_ptrs(
                invoke_dsl(op_func, args, kwargs, span), printed_pipe_ptrs, span
            )
            if module_name == "pl" and isinstance(result, ir.Expr) and isinstance(result.type, ir.RegType):
                self.regions.require_reg_scope(span)
            if preserve_omitted_kwargs and isinstance(result, ir.Call):
                # DSL wrappers materialize conversion defaults, but raw IR may
                # intentionally omit them. Keep only attributes present in the
                # source so printing/reparsing preserves structural identity.
                # Attributes such as ftof's dtype can also be passed positionally.
                supplied = inspect.signature(op_func).bind(*args, **kwargs).arguments
                explicit_kwargs = {key: value for key, value in result.kwargs.items() if key in supplied}
                if len(explicit_kwargs) != len(result.kwargs):
                    result = ir.create_op_call(result.op.name, result.args, explicit_kwargs, span)
            return self.attrs.attach_op_attrs(result, attrs)
        except ParserError:
            raise
        except BUG_CLASS_EXCEPTIONS:
            # Compiler bug, not a bad kernel - surface it with its type and trace intact.
            raise
        except (TypeError, ValueError) as e:
            # Wrapper may have prefixed its message (``pl.<op>:`` from
            # ``_raise_type_dispatch_error`` or ``pl.<module>.<op>:``) or raised
            # bare text from a deeper helper (e.g. ``ValueError("Invalid
            # rounding mode ...")``). Make sure the surfaced error always names
            # the op so users can locate the bad call. When any operand was a
            # Scalar, append a hint pointing at Python operators.
            #
            # Sanitize first: most ops type-check in C++, and a ``CHECK`` throws
            # ``pypto::ValueError`` -- so backend op-validation failures land *here*, not
            # in the ``except Exception`` branch below. Their message still carries
            # FatalLogger's "Check failed: <C++ expr> at <absolute path>.cpp:<line>" tail,
            # which the renderer would splice into the bold ``Error:`` header ahead of the
            # ``-->`` source arrow. It stays reachable through ``__cause__`` under
            # PTO_BACKTRACE=1. A pure-Python ValueError has no tail, so this is a no-op.
            # ``strip_trailing_span`` additionally drops the ``[<file>:<line>:<col>]`` a
            # ``CHECK_SPAN`` leaves in the payload: we raise with ``span=`` below, so the
            # arrow and snippet locate the call anyway, and the inline copy is an absolute
            # path in the middle of the header (often naming an operand's *definition*,
            # not the call, which reads as a contradiction against the arrow).
            msg = concise_error_message(e, strip_trailing_span=True)
            if not msg.startswith(f"pl.{op_name}") and not msg.startswith(f"{module_name}.{op_name}"):
                msg = f"{module_name} operation '{op_name}': {msg}"
            hint = self.scalar_operand_hint(args, kwargs)
            raise InvalidOperationError(msg, span=span, hint=hint) from e
        except Exception as e:
            # ``span=`` below gives the renderer its ``-->`` arrow, so strip the inline
            # ``[<file>:<line>:<col>]`` a ``CHECK_SPAN`` leaves in the payload rather than
            # printing an absolute path inside the bold ``Error:`` header.
            raise InvalidOperationError(
                f"Error in {module_name} operation '{op_name}': "
                f"{concise_error_message(e, strip_trailing_span=True)}",
                span=span,
            ) from e

    @staticmethod
    def scalar_operand_hint(args: list[Any], kwargs: dict[str, Any]) -> str | None:
        """Return the Python-operators hint when any operand has ScalarType.

        Replaces a fragile ``"Scalar" in msg`` substring check; the parsed
        operands carry their IR type explicitly, so we can decide based on
        that rather than the wrapper's error wording.
        """
        for v in (*args, *kwargs.values()):
            if isinstance(v, ir.Expr) and isinstance(v.type, ir.ScalarType):
                return (
                    "For scalar arithmetic / comparison, use Python operators directly "
                    "(e.g. `s1 + s2`, `s1 % s2`, `s1 == s2`)."
                )
        return None

    def parse_tensor_op(self, op_name: str, call: ast.Call) -> ir.Expr:
        """Parse tensor operation."""
        if op_name == "alloc":
            return self.parse_printed_alloc_call(call)
        if op_name == "dim":
            folded = self.fold_tensor_dim(call)
            if folded is not None:
                return folded
        # Prefer the DSL wrapper (owns type-checking + dispatch); fall back to
        # the IR-builder layer for pass-internal ops
        # that are emitted by the printer but have no DSL wrapper.
        if hasattr(_dsl_tensor, op_name):
            return self.dispatch_op(_dsl_tensor, "pl.tensor", op_name, call)
        return self.dispatch_ir_builder_op(ir_op.tensor, "pl.tensor", op_name, call)

    @staticmethod
    def static_int(node: ast.expr) -> int | None:
        """Return the value of an integer literal AST node (``0``, ``-1``), else None."""
        if isinstance(node, ast.Constant):
            value = node.value
            return value if isinstance(value, int) and not isinstance(value, bool) else None
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            inner = OpParser.static_int(node.operand)
            return None if inner is None else -inner
        return None

    def is_param_dim_symbol(self, expr: Any) -> TypeGuard[ir.Var]:
        """Whether ``expr`` is a dyn-dim symbol this signature declares (see __init__).

        Takes ``Any``: a scope lookup can yield ``None`` or a ``str`` placeholder
        (loop yields), and both must simply answer "no".
        """
        return isinstance(expr, ir.Var) and expr.unique_id in self.function.param_dim_symbols

    def fold_tensor_dim(self, call: ast.Call) -> ir.Expr | None:
        """Fold ``pl.tensor.dim(x, i)`` onto the extent ``x``'s type already names.

        A tensor's declared extent *is* its runtime extent, so reading it back
        mints a *second* scalar for the same quantity, which nothing downstream can
        prove equal to the symbol the tensor types carry. Shapes built from the copy
        then disagree structurally with shapes built from the symbol — breaking, for
        one, calls into a callee that declares that same symbol. Fold instead: one
        runtime extent, one IR name.

        Orchestration bodies only. That is where the symbol is a value: codegen
        defines it there from the declaring param's task-arg descriptor. An
        Inline/InCore callee's placeholder is not the caller's (``InlineFunctions``
        does not substitute callee symbols, and the callee may be reached with a
        statically-shaped actual), so there ``tensor.dim`` stays a runtime read.

        Returns the folded extent, or None to emit ``tensor.dim`` as usual.
        """
        # A Graph body is orchestration too. Skipping it here would mint a second
        # runtime scalar for an extent the signature already names, so shapes built
        # from it can disagree structurally with a callee that uses the symbol.
        if not ir.is_orchestration_like(self.function.func_type):
            return None
        # Every spelling the DSL accepts must fold. The printer normalizes them all
        # to ``dim(x, 0)``, so a spelling that did not fold here would fold on
        # reparse — breaking the round-trip, and leaving the original source with
        # the second-name-for-one-extent bug this fold exists to remove.
        by_keyword = {kw.arg: kw.value for kw in call.keywords}
        if set(by_keyword) - {"tensor", "axis"}:
            return None
        positional = list(call.args)
        tensor_arg = by_keyword.get("tensor") or (positional.pop(0) if positional else None)
        axis_arg = by_keyword.get("axis") or (positional.pop(0) if positional else None)
        if tensor_arg is None or axis_arg is None or positional:
            return None
        # The *tensor* argument must be a bare name: the generic dispatch re-parses
        # the AST, so parsing a non-trivial argument here would emit its statements
        # twice. The axis is under no such constraint — resolving it parses nothing.
        if not isinstance(tensor_arg, ast.Name):
            return None
        axis = self.static_int(axis_arg)
        if axis is None:
            # A named constant (``pl.tensor.dim(x, ROWS)``) is still a static axis.
            evaluated, value = self.services.expr_evaluator.try_eval_expr(axis_arg)
            if not evaluated or not isinstance(value, int) or isinstance(value, bool):
                return None
            axis = value
        tensor_var = self.services.scope_manager.lookup_var(tensor_arg.id)
        tensor_type = getattr(tensor_var, "type", None)
        if not isinstance(tensor_type, ir.TensorType):
            return None
        shape = tensor_type.shape
        if axis < 0:
            axis += len(shape)
        # An out-of-range axis is the op's error to raise, not ours to fold.
        if not 0 <= axis < len(shape):
            return None
        # Only a symbol this signature declares: those are the extents codegen
        # materializes, so the folded value is sure to have a definition in the
        # emitted host code. A local scalar in the shape may since have been
        # reassigned, so it is left alone.
        extent = shape[axis]
        return extent if self.is_param_dim_symbol(extent) else None

    def _check_offset_arithmetic(self, call: ast.Call) -> None:
        # Ordinary Python constant folding can hide an overflowing intermediate
        # behind a later subtraction. Check each foldable subtree before parsing.
        for keyword in call.keywords:
            if keyword.arg != "byte_offset" or not isinstance(keyword.value, (ast.BinOp, ast.UnaryOp)):
                continue
            for node in ast.walk(keyword.value):
                if not isinstance(node, (ast.BinOp, ast.UnaryOp)) or not self.callbacks.can_fold_expr(node):
                    continue
                ok, value = self.services.expr_evaluator.try_eval_expr(node)
                if ok and isinstance(value, int) and not -(1 << 63) <= value < (1 << 63):
                    raise ParserTypeError(
                        "tile.from_buffer byte_offset overflows int64",
                        span=self.services.span_tracker.get_span(node),
                    )

    def parse_tile_op(self, op_name: str, call: ast.Call) -> ir.Expr:
        """Parse tile operation."""
        if op_name == "alloc":
            return self.parse_printed_alloc_call(call)
        if op_name == "from_buffer":
            self._check_offset_arithmetic(call)
        if hasattr(_dsl_tile, op_name):
            return self.dispatch_op(_dsl_tile, "pl.tile", op_name, call)
        return self.dispatch_ir_builder_op(ir_op.tile, "pl.tile", op_name, call)

    def dispatch_ir_builder_op(self, module: Any, module_name: str, op_name: str, call: ast.Call) -> ir.Expr:
        """Dispatch to a raw IR-builder op (no DSL wrapping).

        Used as a fallback when the DSL layer doesn't expose an op that the
        printer emitted (e.g. pass-internal lowerings like ``tile.gather_mask``,
        ``tile.mrgsort_format1``). IR builders take ``span=`` explicitly and
        accept raw ``ir.Expr`` arguments — no DSL wrap/unwrap round-trip.
        """
        # The raw IR builders retain constructor aliases removed from the DSL.
        if (module_name, op_name) in (("pl.tensor", "create_tensor"), ("pl.tile", "create_tile")):
            raise InvalidOperationError(
                f"{module_name}.{op_name} was removed",
                span=self.services.span_tracker.get_span(call),
                hint=f"Use pl.{op_name}(...) or {module_name}.create(...).",
            )
        if not hasattr(module, op_name):
            raise InvalidOperationError(
                f"Unknown {module_name} operation: {op_name}",
                span=self.services.span_tracker.get_span(call),
                hint=f"Check if '{op_name}' is a valid {module_name} operation",
            )
        args = [self.parse_op_positional_arg(arg) for arg in call.args]
        kwargs = self.parse_op_kwargs(call)
        attrs = self.attrs.parse_op_attrs(call)
        op_func = getattr(module, op_name)
        span = self.services.span_tracker.get_span(call)
        try:
            return self.attrs.attach_op_attrs(op_func(*args, **kwargs, span=span), attrs)
        except ParserError:
            raise
        except BUG_CLASS_EXCEPTIONS:
            # Compiler bug, not a bad kernel - surface it with its type and trace intact.
            raise
        except Exception as e:
            # ``span=`` below gives the renderer its ``-->`` arrow, so strip the inline
            # ``[<file>:<line>:<col>]`` a ``CHECK_SPAN`` leaves in the payload rather than
            # printing an absolute path inside the bold ``Error:`` header.
            raise InvalidOperationError(
                f"Error in {module_name} operation '{op_name}': "
                f"{concise_error_message(e, strip_trailing_span=True)}",
                span=span,
            ) from e

    @staticmethod
    def is_printed_alloc_call(call: ast.Call) -> bool:
        """Return whether the AST call matches printer-emitted ``pl.tile.alloc(...)``
        or ``pl.tensor.alloc(...)``."""
        func = call.func
        return (
            isinstance(func, ast.Attribute)
            and func.attr == "alloc"
            and isinstance(func.value, ast.Attribute)
            and func.value.attr in ("tile", "tensor")
            and isinstance(func.value.value, ast.Name)
            and func.value.value.id == "pl"
        )

    def parse_printed_alloc_call(self, call: ast.Call) -> ir.Call:
        """Parse printer-emitted ``pl.{tile,tensor}.alloc(...)`` into a raw IR call."""
        func = call.func
        assert isinstance(func, ast.Attribute) and isinstance(func.value, ast.Attribute)
        namespace = func.value.attr  # "tile" or "tensor"
        op_name = f"{namespace}.alloc"

        # Allowed keyword args for printed `{tile,tensor}.alloc`:
        # - `pinned`: author-declared allocation isolated from compiler packing
        # - `shared_id`: canonical `<group>::<base>` id linking cross-core allocs
        # - `is_remote`: proxy alloc aliasing a peer core's physical SRAM
        # - `fixed_base`: legacy reserve_buffer(base=X >= 0) placement constraint
        # - `addr`: physical byte address assigned by AllocateMemoryAddr
        # - `peer_func`: peer owner function name for remote FIFO/reserved-Mat proxy
        span = self.services.span_tracker.get_span(call)
        kwargs: dict[str, Any] = {}
        for keyword in call.keywords:
            if (
                keyword.arg in ("shared_id", "is_remote", "fixed_base", "addr", "peer_func")
                and op_name != "tile.alloc"
            ):
                raise InvalidOperationError(
                    f"{op_name} in printed IR accepts no keyword argument '{keyword.arg}'",
                    span=span,
                )
            if keyword.arg in ("pinned", "is_remote"):
                if not (isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, bool)):
                    raise InvalidOperationError(
                        f"{op_name} '{keyword.arg}' must be a bool literal",
                        span=span,
                    )
                kwargs[keyword.arg] = keyword.value.value
            elif keyword.arg in ("shared_id", "peer_func"):
                if not (
                    isinstance(keyword.value, ast.Constant)
                    and isinstance(keyword.value.value, str)
                    and keyword.value.value
                ):
                    raise InvalidOperationError(
                        f"{op_name} '{keyword.arg}' must be a non-empty string literal",
                        span=span,
                    )
                kwargs[keyword.arg] = keyword.value.value
            elif keyword.arg in ("fixed_base", "addr"):
                if not (
                    isinstance(keyword.value, ast.Constant)
                    and isinstance(keyword.value.value, int)
                    and not isinstance(keyword.value.value, bool)
                    and keyword.value.value >= 0
                ):
                    raise InvalidOperationError(
                        f"{op_name} '{keyword.arg}' must be a non-negative int literal",
                        span=span,
                    )
                kwargs[keyword.arg] = keyword.value.value
            else:
                raise InvalidOperationError(
                    f"{op_name} in printed IR accepts no keyword argument '{keyword.arg}'",
                    span=span,
                )
        args = [self.callbacks.expression(arg) for arg in call.args]
        if len(args) != 2:
            raise InvalidOperationError(
                f"{op_name} in printed IR expects 2 positional args (memory_space, size), got {len(args)}",
                span=span,
            )
        return ir.create_op_call(op_name, args, kwargs, span)

    def parse_system_op(self, op_name: str, call: ast.Call) -> ir.Expr:
        """Parse system operation."""
        if op_name == "task_dummy":
            return self.parse_task_dummy(call)
        return self.dispatch_op(_dsl_system, "pl.system", op_name, call)

    def parse_task_dummy(self, call: ast.Call) -> ir.Expr:
        """Parse user-written ``pl.system.task_dummy(deps=[...])``."""
        span = self.services.span_tracker.get_span(call)
        if call.args:
            raise InvalidOperationError(
                "pl.system.task_dummy must not use positional arguments",
                span=span,
            )
        # ``attrs=`` is the machine-only round-trip surface, not a user API: the
        # printer's denylist emits every non-bespoke attr into it, so rejecting
        # it here would turn a printed attr into an unparseable program.
        allowed_kwargs = {"deps", "attrs"}
        for kw in call.keywords:
            if kw.arg not in allowed_kwargs:
                raise ParserTypeError(
                    f"pl.system.task_dummy does not accept keyword argument '{kw.arg}'",
                    span=span,
                    hint="Use pl.system.task_dummy(deps=[task_id]) where each dep is a TaskId value",
                )
        if not any(kw.arg == "deps" for kw in call.keywords):
            raise ParserTypeError(
                "pl.system.task_dummy requires keyword argument 'deps'",
                span=span,
                hint="Use pl.system.task_dummy(deps=[]) for an empty dummy barrier",
            )
        deps = self.dispatch.parse_submit_deps_kwarg("pl.system.task_dummy", call.keywords, span)
        base = ir.create_op_call("system.task_dummy", [], {}, span)
        attrs: list[tuple[str, Any]] = [("dummy_task", True)]
        if deps:
            attrs.append(("manual_dep_edges", deps))
        # ``deps=`` and the op identity are the bespoke carriers for
        # ``manual_dep_edges`` / ``dummy_task``, reconstructed above; both are
        # rejected inside a generic attrs dict, so everything left here is an
        # ordinary attr to recover.
        attrs.extend((self.attrs.parse_op_attrs(call) or {}).items())
        return ir.Call(base.op, base.args, base.kwargs, attrs, base.type, base.span)

    def parse_array_op(self, op_name: str, call: ast.Call) -> ir.Expr:
        """Parse array operation (create / get_element / update_element)."""
        return self.dispatch_op(_dsl_array, "pl.array", op_name, call)

    def parse_prefetch_op(self, op_name: str, call: ast.Call) -> ir.Expr:
        """Parse async-prefetch operation (make_context / async_prefetch / session / wait)."""
        return self.dispatch_op(_dsl_prefetch, "pl.prefetch", op_name, call)

    def validate_pld_op_call(self, op_name: str, call: ast.Call) -> None:
        """Parser-context checks shared by 2-segment and 3-segment pld paths.

        - ``alloc_window_buffer``: must be intercepted at assignment-LHS.
          Reaching here means it was used outside that context.
        - ``world_size`` and ``num_workers``: orchestration-level topology queries.
        """
        span = self.services.span_tracker.get_span(call)

        if op_name == "alloc_window_buffer":
            raise ParserSyntaxError(
                "pld.tensor.alloc_window_buffer must appear as the RHS of a simple assignment "
                "(its result must be bound to a named variable)",
                span=span,
                hint="Write 'buf = pld.tensor.alloc_window_buffer(N)' "
                "(or the short form 'buf = pld.alloc_window_buffer(N)')",
            )

        if op_name == "rank_idx" and not self.regions.in_host_spmd:
            raise ParserSyntaxError("pld.rank_idx() requires an enclosing pld.spmd() scope", span=span)

        if op_name in ("world_size", "num_workers") and not self.regions.in_host_spmd:
            self.validate_host_or_cluster_scope(f"pld.system.{op_name}", span)

    def validate_host_or_cluster_scope(self, op_name: str, span: ir.Span) -> None:
        level = self.regions.effective_level
        in_device_scope = any(
            self.regions.is_inside_scope(kind) for kind in (ir.ScopeKind.InCore, ir.ScopeKind.Spmd)
        )
        if (
            level is None
            or level.value not in (ir.Level.HOST.value, ir.Level.CLUSTER_0.value)
            or in_device_scope
        ):
            raise ParserSyntaxError(
                f"{op_name}() can only be called in HOST or CLUSTER_0 orchestration context "
                f"(not inside InCore / SPMD scopes); current hierarchy level: {level}",
                span=span,
                hint="Call from a HOST or CLUSTER_0 orchestrator outside any nested device-side scope",
            )

    def parse_pld_op(self, op_name: str, call: ast.Call) -> ir.Expr:
        """Parse ``pld.<op>(...)`` — 2-segment unified short form.

        Forwards to the 3-segment surface via the unified-dispatch shim in
        :mod:`pypto.language.distributed.op.unified_ops`.
        """
        self.validate_pld_op_call(op_name, call)
        span = self.services.span_tracker.get_span(call)

        if not hasattr(_dsl_pld, op_name):
            raise InvalidOperationError(
                f"Unknown distributed operation 'pld.{op_name}'",
                span=span,
                hint="Available short forms: pld.world_size, pld.get_comm_ctx, pld.rank, "
                "pld.rank_idx, pld.nranks, pld.alloc_window_buffer, pld.window, pld.remote_load, "
                "pld.remote_store",
            )

        return self.dispatch_op(_dsl_pld, "pld", op_name, call)

    def parse_pld_category_op(self, category: str, op_name: str, call: ast.Call) -> ir.Expr:
        """Parse ``pld.<category>.<op>(...)`` — 3-segment canonical form.

        Categories: ``system`` / ``tensor`` / ``tile`` (mirrors ``pl.system`` /
        ``pl.tensor`` / ``pl.tile``).
        """
        span = self.services.span_tracker.get_span(call)
        self.validate_pld_op_call(op_name, call)

        if category not in PLD_CATEGORIES or not hasattr(_dsl_pld, category):
            raise InvalidOperationError(
                f"Unknown distributed category 'pld.{category}'",
                span=span,
                hint="Available categories: pld.system, pld.tensor, pld.tile",
            )

        # MaterializeAsyncSessions prints this internal policy binding for a shared queue.
        if category == "system" and op_name == "session_view":
            if len(call.args) != 1 or call.keywords:
                raise InvalidOperationError("pld.system.session_view expects one queue", span=span)
            queue = self.callbacks.expression(call.args[0])
            return ir._create_internal_op_call("pld.system.session_view", [queue], {}, span)

        submodule = getattr(_dsl_pld, category)
        if not hasattr(submodule, op_name):
            raise InvalidOperationError(
                f"Unknown distributed operation 'pld.{category}.{op_name}'",
                span=span,
                hint=f"Check spelling, or list available ops in pypto.language.distributed.op.{category}_ops",
            )

        return self.dispatch_op(submodule, f"pld.{category}", op_name, call)

    def parse_builtin_op(self, segments: list[str], call: ast.Call) -> ir.Expr:
        """Parse printer-emitted ``pl.builtin.<category>.<op>(...)``.

        ``builtin.*`` operators are compiler-internal chip dispatches that
        passes synthesize — today ``builtin.tensor.*``, emitted by
        ``LowerHostTensorCollectives`` for the host ``pld.tensor.*``
        collectives. They are ``internal_only`` in the registry, so no DSL
        wrapper spells them and users write the composite ``pld.tensor.*``
        form instead.

        This path exists so the printer's output past those passes re-parses:
        the print -> parse round-trip must hold for every IR the pipeline can
        produce, and the printer renders a registered ``builtin.<ns>.<op>`` as
        ``pl.builtin.<ns>.<op>`` like any other non-``pld`` operator. It is the
        machine-only reader for that writer — the counterpart of
        ``_parse_printed_alloc_call`` — so it builds through
        ``ir._create_internal_op_call`` and is scoped to the ``builtin.``
        namespace: no other internal operator becomes reachable, and the
        user-facing ``create_op_call`` guard is untouched.

        The launch domain determines all members of a HOST collective. The
        printer records one argument direction per operand and leaves worker
        placement to the domain. A per-worker dispatch could block waiting for
        peers that have entered a different collective.
        """
        span = self.services.span_tracker.get_span(call)
        if len(segments) != 2:
            raise InvalidOperationError(
                f"Unknown operation '{ast.unparse(call.func)}'",
                span=span,
                hint="pl.builtin is the compiler-internal operator namespace and is spelled "
                "pl.builtin.<category>.<op> (e.g. pl.builtin.tensor.allreduce); it is emitted by "
                "the printer, not written by hand — use the pld.tensor.* collective instead",
            )
        category, op_name = segments
        full_name = f"builtin.{category}.{op_name}"
        if not ir.is_op_registered(full_name):
            raise InvalidOperationError(
                f"Unknown builtin operation 'pl.builtin.{category}.{op_name}'",
                span=span,
                hint="pl.builtin.* names compiler-internal dispatches emitted by lowering passes "
                "(e.g. pl.builtin.tensor.allreduce); check spelling, or use the public "
                "pld.tensor.* collective",
            )

        args = [self.callbacks.expression(arg) for arg in call.args]
        kwargs = self.parse_op_kwargs(call)
        attrs = self.attrs.parse_op_attrs(call, dispatch_placement=True) or {}
        self.check_builtin_op_printer_invariants(full_name, args, attrs, span)
        try:
            built = ir._create_internal_op_call(full_name, args, kwargs, span)
        except BUG_CLASS_EXCEPTIONS:
            # Compiler bug, not a bad kernel - surface it with its type and trace intact.
            raise
        except Exception as e:
            raise InvalidOperationError(
                f"Error in builtin operation '{full_name}': "
                f"{concise_error_message(e, strip_trailing_span=True)}",
                span=span,
            ) from e
        return self.attrs.attach_op_attrs(built, attrs)

    def check_builtin_op_printer_invariants(
        self, full_name: str, args: list[Any], attrs: dict[str, object], span: ir.Span
    ) -> None:
        """Reject a ``pl.builtin.*`` call the printer could not have written.

        The enclosing HOST SPMD call carries the communication domain's
        workers. The builtin supplies only its member argument directions.
        """
        hint = (
            f"pl.builtin.* is emitted by the python printer, not written by hand — "
            f"{full_name} is reached by writing the public pld.{full_name.split('.', 1)[1]} "
            f"collective and letting LowerHostTensorCollectives lower it"
        )
        if {"worker", "device", "workers"}.intersection(attrs):
            raise InvalidOperationError(
                f"'pl.{full_name}' takes its workers from the communication domain",
                span=span,
                hint=hint,
            )
        directions = attrs.get("arg_directions")
        if directions is None:
            raise InvalidOperationError(
                f"'pl.{full_name}' requires an arg_directions attr "
                f'(attrs={{"arg_directions": [pl.adir.<dir>, ...]}})',
                span=span,
                hint=hint,
            )
        if len(cast("list[object]", directions)) != len(args):
            raise InvalidOperationError(
                f"'pl.{full_name}' has {len(args)} positional args but "
                f"{len(cast('list[object]', directions))} arg_directions entries; "
                "orchestration codegen requires one direction per arg",
                span=span,
                hint=hint,
            )

    def parse_unified_op(self, op_name: str, call: ast.Call) -> ir.Expr:
        """Parse a ``pl.<op>(...)`` call by delegating to the matching DSL wrapper.

        Lookup is restricted to ``pypto.language.op`` rather than the broader
        ``pypto.language`` namespace. The op package re-exports only callable
        ops (unified + promoted tensor/tile/system), so non-op DSL symbols
        like ``pl.range``, ``pl.dynamic``, or ``pl.const`` cannot be invoked
        here as ops — they're handled by their own parser entry points
        upstream of this method. The wrapper itself owns type-checking and
        dispatch (e.g. ``unified_ops.add`` routes Tile+Scalar to
        ``tile.adds``); the parser only forwards arguments and the call-site
        span.
        """
        import pypto.language.op as _pl_op  # noqa: PLC0415 (circular import — `pypto.language` re-exports parser)

        op_func = getattr(_pl_op, op_name, None)
        if op_func is None or not callable(op_func):
            raise InvalidOperationError(
                f"Unknown operation 'pl.{op_name}'",
                span=self.services.span_tracker.get_span(call),
                hint="Check spelling, or use pl.tensor.*/pl.tile.*/pl.system.* for explicit namespacing",
            )
        return self.dispatch_op(_pl_op, "pl", op_name, call)

    def parse_typed_constant(self, call: ast.Call) -> ir.Expr:
        """Parse pl.const(value, dtype) → ConstBool, ConstInt, or ConstFloat.

        Args:
            call: Call AST node for pl.const(value, dtype)

        Returns:
            ConstBool, ConstInt, or ConstFloat with the specified dtype
        """
        span = self.services.span_tracker.get_span(call)

        if len(call.args) != 2 or call.keywords:
            raise ParserSyntaxError(
                "pl.const() requires exactly 2 arguments: value and dtype",
                span=span,
                hint="Use pl.const(42, pl.INT32) or pl.const(1.0, pl.FP16)",
            )

        # Extract numeric value from first argument (handles Constant and -Constant)
        value_node = call.args[0]
        if _is_dump_call(value_node, "float64"):
            value_expr = self.callbacks.expression(value_node)
            assert isinstance(value_expr, ir.ConstFloat)
            dtype = self.services.type_resolver.resolve_dtype(call.args[1])
            if not dtype.is_float():
                raise ParserTypeError("float64 constants require a floating-point dtype", span=span)
            return ir.ConstFloat(value_expr.value, dtype, span)
        # Reuse expression parsing so literals, numeric closure bindings, and
        # math.nan / +/-math.inf follow one resolution path. Runtime IR values
        # still cannot be reinterpreted as compile-time constants.
        constant = self.callbacks.expression(call.args[0])
        if not isinstance(constant, (ir.ConstInt, ir.ConstFloat, ir.ConstBool)):
            raise ParserSyntaxError(
                "pl.const() first argument must be a compile-time numeric constant",
                span=span,
                hint="Use a numeric literal or Python constant, such as pl.const(math.inf, pl.FP32)",
            )
        value = constant.value

        # Resolve dtype from second argument
        dtype = self.services.type_resolver.resolve_dtype(call.args[1])

        if isinstance(constant, ir.ConstBool):
            if dtype != DataType.BOOL:
                raise ParserTypeError("boolean constants require dtype=pl.BOOL", span=span)
            return ir.ConstBool(bool(value), span)
        try:
            return _const_at_dtype(value, dtype, span)
        except ValueError as e:
            raise ParserTypeError(str(e), span=span) from e

    def parse_dtype_get_byte(self, dtype_name: str, call: ast.Call) -> ir.Expr:
        """Parse ``pl.<DataType>.get_byte()`` as a compile-time int constant.

        ``DataType.get_byte()`` is a pure accessor returning ``ceil(bit_width / 8)``
        with no side effects, so folding at parse time is safe. This lets traced
        ``@pl.function`` / ``@pl.jit.host`` bodies use the canonical API directly:
        ``pld.alloc_window_buffer(256 * pl.FP32.get_byte())`` works without an
        external import.

        Args:
            dtype_name: The DataType attribute name (e.g. "FP32", "INT32", "BF16").
            call: The Call AST node (for span tracking).

        Returns:
            ``ir.ConstInt(nbytes, INDEX)`` with the byte-size of the data type.
        """
        span = self.services.span_tracker.get_span(call)

        # Lazily build the mapping from dtype attribute name → get_byte() value.
        # Module-level caching via a class attribute avoids re-scanning on every
        # call site within a single parser instance (a function body may contain
        # many alloc_window_buffer calls).
        try:
            cache = OpParser._dtype_byte_cache
        except AttributeError:
            import pypto.language as _pl  # noqa: PLC0415 (lazy import of DataType constants)

            cache: dict[str, int] = {}
            for attr_name in dir(_pl):
                val = getattr(_pl, attr_name)
                if isinstance(val, DataType):
                    cache[attr_name] = val.get_byte()
            OpParser._dtype_byte_cache = cache

        if dtype_name not in cache:
            known = ", ".join(sorted(cache.keys()))
            raise ParserTypeError(
                f"Unknown DataType '{dtype_name}' in pl.{dtype_name}.get_byte()",
                span=span,
                hint=f"Valid DataType names: {known}",
            )

        return ir.ConstInt(cache[dtype_name], DataType.INDEX, span)
