# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Centralized expression evaluator for resolving Python expressions against closure variables."""

import ast
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, cast

from pypto.pypto_core import DataType, ir

from ..typing.dynamic import DynVar
from ..typing.scalar import Scalar
from .diagnostics import BUG_CLASS_EXCEPTIONS, ParserTypeError
from .span_tracker import get_span_or_unknown
from .syntax_helpers import references_ir_binding

if TYPE_CHECKING:
    from .span_tracker import SpanTracker

# Safe subset of builtins allowed during expression evaluation
_SAFE_BUILTINS: dict[str, Any] = {
    "len": len,
    "max": max,
    "min": min,
    "abs": abs,
    "sum": sum,
    "round": round,
    "int": int,
    "float": float,
    "bool": bool,
    "list": list,
    "tuple": tuple,
    "range": range,
    "isinstance": isinstance,
    "type": type,
    "True": True,
    "False": False,
    "None": None,
}


class ExprEvaluator:
    """Evaluates Python AST expressions against closure variables.

    Uses Python's eval() with a restricted builtins whitelist for safety.
    Can return raw Python values or convert them to IR expressions.
    """

    def __init__(
        self,
        closure_vars: dict[str, Any],
        span_tracker: "SpanTracker | None" = None,
        scope_lookup: Callable[[str], object | None] | None = None,
    ):
        """Initialize expression evaluator.

        Args:
            closure_vars: Variables from the enclosing scope
            span_tracker: Optional span tracker for source locations in errors
            scope_lookup: Current DSL bindings that shadow names in the Python closure
                when folding via ``try_eval_expr`` / ``try_eval_as_ir``
        """
        self.closure_vars = closure_vars
        self.scope_lookup = scope_lookup
        self.span_tracker = span_tracker
        self.dynvar_cache: dict[str, ir.Var] = {}
        self._local_dynamic_symbols: dict[str, ir.Var] = {}

    def eval_expr(self, node: ast.expr) -> Any:
        """Evaluate an AST expression node against closure variables.

        Args:
            node: AST expression node to evaluate

        Returns:
            The Python value resulting from evaluation

        Raises:
            ParserTypeError: If expression cannot be evaluated
        """
        span = self._get_span(node)
        expr_str = ast.unparse(node)

        try:
            code = compile(ast.Expression(body=node), "<pypto-eval>", "eval")
            # Security note: closure_vars come from the user's own enclosing Python scope.
            # The DSL parser is not a sandbox — users already have full control of the
            # Python process. The builtins whitelist prevents accidental access to dangerous
            # builtins (open, __import__, exec) but does not prevent calling methods on
            # objects the user placed in scope, which is by design.
            return eval(code, {"__builtins__": _SAFE_BUILTINS}, dict(self.closure_vars))  # noqa: S307
        except BUG_CLASS_EXCEPTIONS:
            # Compiler bug, not an unevaluatable expression - surface it with its type and
            # trace intact. try_eval_expr only swallows ParserTypeError, so this propagates
            # there too rather than silently falling through to another resolution strategy.
            raise
        except NameError as e:
            raise ParserTypeError(
                f"Cannot resolve expression '{expr_str}': {e}",
                span=span,
                hint="Make sure the variable is defined in the enclosing scope",
            ) from e
        except Exception as e:
            raise ParserTypeError(
                f"Failed to evaluate expression '{expr_str}': {e}",
                span=span,
            ) from e

    def try_eval_expr(self, node: ast.expr) -> tuple[bool, Any]:
        """Try to evaluate an AST expression, returning success status.

        Non-throwing variant of eval_expr for cases where evaluation failure
        should fall through to other resolution strategies.

        Args:
            node: AST expression node to evaluate

        Returns:
            Tuple of (success, value). On failure, value is None.
        """
        # A local binding blocks folding even when it is nested in an index
        # expression or the parser has not materialized its IR value yet.
        if self.scope_lookup is not None and references_ir_binding(node, self.scope_lookup):
            return False, None
        try:
            return (True, self.eval_expr(node))
        except ParserTypeError:
            return (False, None)

    def python_value_to_ir(self, value: Any, span: ir.Span) -> ir.Expr:
        """Convert a Python value to an IR expression.

        Args:
            value: Python value (bool, int, float, ir.Expr, DynVar, list, or tuple)
            span: Source span for the expression

        Returns:
            IR expression representing the value
        """
        # bool before int because isinstance(True, int) is True
        if isinstance(value, bool):
            return ir.ConstBool(value, span)
        if isinstance(value, int):
            return ir.ConstInt(value, DataType.INDEX, span)
        if isinstance(value, float):
            return ir.ConstFloat(value, DataType.DEFAULT_CONST_FLOAT, span)
        if isinstance(value, ir.Expr):
            return value
        if isinstance(value, DynVar):
            return self.get_or_create_dynvar(value, span)
        if isinstance(value, Scalar) and not value._annotation_only and value.expr is not None:
            # Composite over DynVars (e.g. `m + 0`) built via DSL operator
            # overloading — keep the IR tree as-is (no constant folding).
            return value.expr
        if isinstance(value, (list, tuple)):
            elements = [self.python_value_to_ir(elt, span) for elt in cast("Sequence[Any]", value)]
            return ir.MakeTuple(elements, span)
        raise ParserTypeError(
            f"Unsupported closure variable type: {type(value).__name__}",
            span=span,
            hint="Closure variables must be int, float, bool, list, tuple, or IR expressions",
        )

    def bind_local_dynamic_symbol(self, name: str, var: ir.Var) -> None:
        """Override a symbol locally without synchronizing shared closure objects."""
        self._local_dynamic_symbols[name] = var

    def get_or_create_dynvar(self, dv: DynVar, span: ir.Span) -> ir.Var:
        """Return a cached ir.Var for the given DynVar, creating one if needed.

        This ensures the same DynVar always maps to the same ir.Var instance,
        so pointer-based shape compatibility checks succeed.
        """
        local = self._local_dynamic_symbols.get(dv.name)
        if local is not None:
            return local
        cached = self.dynvar_cache.get(dv.name)
        if cached is not None:
            # Always re-sync the DynVar so a stale _ir_var from an earlier
            # parse cannot diverge from this parse's cached Var.
            dv._ir_var = cached
            dv.expr = cached
            return cached
        # Share the DynVar's lazily-created ir.Var so annotation shapes and
        # call arguments resolve to the same Var instance, creating it with
        # the call-site span (DynVar.unwrap() would use Span.unknown()).
        if dv._ir_var is None:
            dv._ir_var = ir.Var(dv.name, ir.ScalarType(DataType.INDEX), span)
        var = cast(ir.Var, dv.unwrap())
        self.dynvar_cache[dv.name] = var
        return var

    def try_eval_as_ir(self, node: ast.expr) -> ir.Expr | None:
        """Try to evaluate an AST node and convert to an IR expression.

        Combines try_eval_expr + python_value_to_ir. Returns None when the
        name cannot be resolved from closure variables.

        Args:
            node: AST expression node to evaluate

        Returns:
            IR expression, or None if the name cannot be resolved.

        Raises:
            ParserTypeError: If the value is resolved but has an unsupported type.
        """
        success, value = self.try_eval_expr(node)
        if not success:
            return None
        return self.python_value_to_ir(value, self._get_span(node))

    def _get_span(self, node: ast.AST) -> "ir.Span":
        """Get span for an AST node, falling back to unknown."""
        return get_span_or_unknown(self.span_tracker, node)


__all__ = ["ExprEvaluator"]
