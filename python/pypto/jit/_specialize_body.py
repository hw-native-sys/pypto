# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Stateful AST body rewriting for JIT source specialization.

Each transformer owns one function's tensor metadata, folded dimensions, and lexical
scope state. Metadata previews subclass the same transformer so their folding
and rebinding rules stay aligned with emitted source.
"""

import ast
from collections.abc import Iterator, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, TypeVar, cast

from pypto.language.diagnostics import ParserError
from pypto.pypto_core import DataType, arith, ir

from . import _specialize_values as values
from ._call_syntax import (
    GRAPH_DISPATCH_KEYWORDS,
    PLACEMENT_KEYWORDS,
    SUBMIT_DISPATCH_KEYWORDS,
    call_operand,
    dependency_call,
    writeback_return_operand,
)
from ._specialize_types import DynDim, TensorMeta, merge_tensor_metas

if TYPE_CHECKING:
    from .specializer import SpecializeContext

_BindingValue = TypeVar("_BindingValue")


def return_value(node: ast.Return | None) -> ast.expr | None:
    """Treat a literal `return None` and a bare return as the same JIT return."""
    if node is None or (isinstance(node.value, ast.Constant) and node.value.value is None):
        return None
    return node.value


def entry_binding_index(body: list[ast.stmt]) -> int:
    """Insert generated bindings after the docstring and all function attributes."""
    from pypto.language.parser.syntax_helpers import is_docstring_stmt, is_pl_call  # noqa: PLC0415

    index = 1 if body and is_docstring_stmt(body[0]) else 0
    while index < len(body) and is_pl_call(getattr(body[index], "value", None), "func_attr"):
        index += 1
    return index


def _restore_bindings(
    current: dict[str, _BindingValue], before: dict[str, _BindingValue], names: set[str]
) -> None:
    for name in names:
        if name in before:
            current[name] = before[name]
        else:
            current.pop(name, None)


def _scope_call_name(value: ast.expr | None) -> str | None:
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute):
        return value.func.attr
    return None


def _with_scope_names(node: ast.With) -> set[str | None]:
    return {_scope_call_name(item.context_expr) for item in node.items}


def _constant_condition(node: ast.expr) -> bool | None:
    """Resolve a literal-only condition using the DSL's expression semantics."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, bool) else None
    if not isinstance(node, (ast.Compare, ast.BoolOp, ast.UnaryOp)):
        return None
    literal_nodes = (
        ast.Constant,
        ast.Compare,
        ast.BoolOp,
        ast.UnaryOp,
        ast.BinOp,
        ast.cmpop,
        ast.boolop,
        ast.unaryop,
        ast.operator,
    )
    if not all(isinstance(child, literal_nodes) for child in ast.walk(node)):
        return None

    from pypto.language.parser.ast_parser import ASTParser  # noqa: PLC0415

    # Names and calls would need the actual function scope. Let the normal
    # parser handle those conditions, and retain diagnostics for invalid DSL.
    try:
        condition = ASTParser("<JIT condition>", []).parse_expression(ast.fix_missing_locations(node))
        folded = arith.Analyzer().simplify(condition)
    except (ParserError, TypeError, ValueError, OverflowError):
        return None
    return folded.value if isinstance(folded, ir.ConstBool) else None


class BodyTransformer(ast.NodeTransformer):
    """Rewrites a JIT function body for use inside @pl.program.

    Transformations applied:
    - Remove ``param.bind_dynamic(...)`` statements.
    - Remove ``M = pl.dynamic(...)`` assignments (promoted to module level).
    - Replace ``a.shape`` with a tuple literal ``(128, 128)``.
    - Replace ``a.shape[i]`` with an integer literal.
    - Replace ``M, N = a.shape`` tuple-unpack with individual assignments.
    - Replace ``a.dtype`` with the pl.XXX dtype name.
    - Multi-function: rewrite bare ``dep_func(...)`` calls to ``self.dep_func(...)``.
    """

    def __init__(
        self,
        tensor_meta: dict[str, TensorMeta],
        dep_names: set[str],
        param_names: list[str] | None = None,
        local_names: set[str] | None = None,
        py_globals: Mapping[str, Any] | None = None,
        callee_contexts: "Mapping[str, SpecializeContext] | None" = None,
        dep_func_names: dict[str, str] | None = None,
        constexpr_values: Mapping[str, str] | None = None,
        dep_call_targets: Mapping[int, str] | None = None,
    ) -> None:
        super().__init__()
        self._meta = dict(tensor_meta)
        self._constexpr = dict(constexpr_values or {})
        self._callee_contexts = callee_contexts or {}
        self._dep_names = dep_names
        # Call name → generated function name, for deps this body reaches
        # under a different name (an aliased import). ``visit_Call`` resolves
        # through it so ``kern(...)`` becomes ``self.kernel(...)``; a name
        # absent from the map is its own generated name.
        self._dep_func_names = dep_func_names or {}
        # ``id(call node) → generated function name``. Consulted first, so two
        # call sites of one name that were compiled against different
        # ``pl.constexpr`` values reach their own generated function instead of
        # both resolving to whichever one the name happens to map to. Empty
        # unless some name really does reach more than one function.
        self._dep_call_targets = dict(dep_call_targets or {})
        # DynVar name → (anchor_param, anchor_dim_idx). ``visit_Name`` uses
        # this to rewrite runtime references like ``pl.create_tensor([M, ...])``
        # via ``_dyn_dim_expr`` so the annotation-only DynVar doesn't leak past
        # SSA conversion. Each DynVar anchors at the first parameter dim it's
        # bound to; the AST is built fresh per use site to avoid node sharing.
        self._entry_dims: dict[str, str] = {}
        self._dynvar_anchors: dict[str, tuple[str, int]] = {}
        for pname, meta in tensor_meta.items():
            for i, dim in enumerate(meta.shape):
                if isinstance(dim, DynDim) and dim.name not in self._dynvar_anchors:
                    self._dynvar_anchors[dim.name] = (pname, i)
        # Module-level globals from the originating function. Used by
        # ``visit_Name`` to inline imported int/float/bool constants
        # (e.g. ``BATCH = 16`` from a config module) at their use sites.
        self._py_globals = py_globals or {}
        # Maps local variable names (from `M, N = a.shape`) to their concrete
        # constant values when all dimensions are static.  Used by visit_Name
        # to inline constants and by visit_Assign to suppress the assignment.
        self._shape_inlined: dict[str, int] = {}
        # Locals shadow Python globals even before their first assignment.
        self._local_names = set(local_names or ()) | set(param_names or ()) | tensor_meta.keys()
        self._runtime_shapes: set[str] = set()
        self._conditional_shapes: set[str] = set()
        self._graph_captures: set[str] | None = None
        self._simt_depth = 0
        self._simt_runtime_names: set[str] = set()

    def _forget(self, name: str) -> None:
        self._local_names.add(name)
        self._shape_inlined.pop(name, None)
        self._meta.pop(name, None)
        if self._graph_captures is not None:
            self._graph_captures.discard(name)

    def tensor_meta(self, name: str) -> TensorMeta | None:
        """Known metadata for the currently visible tensor binding."""
        if self._graph_captures is not None and name in self._graph_captures:
            return None
        return self._meta.get(name)

    def _assigned_tensor_meta(self, value: ast.expr | None) -> TensorMeta | None:
        """Track exact shape/dtype facts after specializing a producer's operands."""
        if isinstance(value, ast.Name):
            return self.tensor_meta(value.id)
        if not isinstance(value, ast.Call):
            return None
        destination = writeback_return_operand(value)
        if isinstance(destination, ast.Name):
            return self.tensor_meta(destination.id)
        op = ast.unparse(value.func)
        if op not in {"pl.cast", "pl.tensor.cast", "pl.create_tensor", "pl.tensor.create"}:
            return None
        create = op in {"pl.create_tensor", "pl.tensor.create"}
        dtype = call_operand(value, 1, "dtype" if create else "target_type")
        if (
            not isinstance(dtype, ast.Attribute)
            or not isinstance(dtype.value, ast.Name)
            or dtype.value.id != "pl"
        ):
            return None
        result_dtype = getattr(DataType, dtype.attr, None)
        if not isinstance(result_dtype, DataType):
            return None
        if create:
            shape = call_operand(value, 0, "shape")
            if isinstance(shape, (ast.List, ast.Tuple)) and all(
                isinstance(dim, ast.Constant) and type(dim.value) is int for dim in shape.elts
            ):
                layout = ir.TensorLayout.ND
                if (layout_node := call_operand(value, 2, "layout")) is not None:
                    spelling = ast.unparse(layout_node)
                    if not spelling.startswith(("pl.TensorLayout.", "pl.")):
                        return None
                    layout = getattr(ir.TensorLayout, spelling.rsplit(".", 1)[-1], None)
                    if not isinstance(layout, ir.TensorLayout):
                        return None
                return TensorMeta(
                    tuple(cast(int, cast(ast.Constant, dim).value) for dim in shape.elts),
                    result_dtype,
                    layout,
                )
        else:
            source = call_operand(value, 0, "input") or call_operand(value, 0, "tensor")
            if isinstance(source, ast.Name) and (meta := self.tensor_meta(source.id)) is not None:
                # Packed FP4 casts change the storage extent along the packing axis.
                # Leave sub-byte geometry to tensor.cast's layout-aware deducer.
                packed = (DataType.FP4E1M2X2, DataType.FP4E2M1X2)
                if any(dt in packed or dt.get_bit() < 8 for dt in (meta.dtype, result_dtype)):
                    return None
                return replace(meta, dtype=result_dtype)
        return None

    def _visit_simple_assign(self, node: ast.Assign | ast.AnnAssign) -> ast.stmt:
        target = node.targets[0] if isinstance(node, ast.Assign) else node.target
        assert isinstance(target, ast.Name)
        # Evaluate the RHS (and any annotation) against the previous binding.
        self.generic_visit(node)
        if (
            self._graph_captures is not None
            and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) in {"pl.system.task_dummy", "pl.system.task_invalid"}
        ):
            self._graph_captures.add(target.id)
            return node
        meta = self._assigned_tensor_meta(node.value)
        self._forget(target.id)
        if meta is not None:
            self._meta[target.id] = meta
        return node

    def _visit_chained_assign(self, node: ast.Assign) -> list[ast.stmt]:
        """Evaluate a chain's RHS once before rebinding and copying to its targets."""
        first_name = cast(ast.Name, node.targets[0]).id
        value = node.value
        assignments: list[ast.stmt] = []
        for target in node.targets:
            assignment = ast.copy_location(ast.Assign(targets=[target], value=value), node)
            assignments.append(self._visit_simple_assign(assignment))
            value = ast.copy_location(ast.Name(id=first_name, ctx=ast.Load()), node.value)
        return assignments

    def _dyn_dim_expr(self, param_name: str, dim_idx: int) -> ast.expr:
        """Emit ``pl.tensor.dim(<param>, <dim_idx>)`` for a dynamic dim.

        Used by ``_shape_tuple_node`` / ``_shape_dim_node`` / the
        ``M, N = a.shape`` Case 2 emission so DynVar references never
        materialize as bare names in runtime expressions. Going through the
        anchor expression directly keeps these emitted nodes outside the
        scope where ``visit_Name``'s DynVar→anchor substitution would have
        rewritten them anyway, and avoids the "Variable 'M' used outside
        its defining scope" SSA error.
        """
        pl_tensor = ast.Attribute(
            value=ast.Name(id="pl", ctx=ast.Load()),
            attr="tensor",
            ctx=ast.Load(),
        )
        return ast.fix_missing_locations(
            ast.Call(
                func=ast.Attribute(value=pl_tensor, attr="dim", ctx=ast.Load()),
                args=[ast.Name(id=param_name, ctx=ast.Load()), ast.Constant(value=dim_idx)],
                keywords=[],
            )
        )

    def _anchor_expr(self, name: str) -> ast.expr:
        if name in self._entry_dims:
            return ast.Name(self._entry_dims[name], ast.Load())
        return self._dyn_dim_expr(*self._dynvar_anchors[name])

    def _shape_tuple_node(self, param_name: str) -> ast.Tuple:
        meta = self._meta[param_name]
        elts = [self._shape_dim_node(param_name, i) for i in range(len(meta.shape))]
        return ast.Tuple(elts=elts, ctx=ast.Load())

    def _shape_dim_node(self, param_name: str, dim_idx: int) -> ast.expr:
        d = self._meta[param_name].actual_dim(dim_idx)
        if not isinstance(d, int):
            return self._dyn_dim_expr(param_name, dim_idx)
        return ast.Constant(value=d)

    # ------------------------------------------------------------------
    # Statement-level transforms
    # ------------------------------------------------------------------

    def visit_Return(self, node: ast.Return) -> ast.Return:
        # The IR parser treats a None expression as a TaskId sentinel. Emit
        # a bare return for the JIT spelling of a zero-result return.
        node.value = return_value(node)
        return cast("ast.Return", self.generic_visit(node))

    def visit_Expr(self, node: ast.Expr) -> ast.stmt | None:
        """Remove bind_dynamic(...) and dynvar assignment statements."""
        if isinstance(node.value, ast.Call):
            call = node.value
            func = call.func
            # param.bind_dynamic(dim, dynvar) → delete
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "bind_dynamic"
                and isinstance(func.value, ast.Name)
                and func.value.id in self._meta
            ):
                return None
        return cast("ast.stmt", self.generic_visit(node))

    def _needs_runtime_shape_write(self, name: str) -> bool:
        return name in self._runtime_shapes or (self._simt_depth > 0 and name in self._simt_runtime_names)

    def _expand_shape_unpacking(
        self, node: ast.Assign, param_name: str, targets: list[ast.expr]
    ) -> list[ast.stmt]:
        meta = self._meta[param_name]
        stmts: list[ast.stmt] = []
        # Read the original tensor for every axis. Rebinding the source is
        # deferred until the end, and only its last occurrence is observable.
        source_write: ast.stmt | None = None
        for axis, target in enumerate(targets):
            if not isinstance(target, ast.Name):
                continue
            dim = meta.actual_dim(axis)
            if target.id == param_name:
                source_write = None
            self._forget(target.id)
            if not isinstance(dim, int):
                value = self._dyn_dim_expr(param_name, axis)
            elif self._needs_runtime_shape_write(target.id):
                value = ast.Constant(value=dim)
                if target.id in self._conditional_shapes:
                    self._shape_inlined[target.id] = dim
            else:
                self._shape_inlined[target.id] = dim
                continue
            assignment = ast.copy_location(ast.Assign(targets=[target], value=value), node)
            if target.id == param_name:
                source_write = assignment
            else:
                stmts.append(assignment)
        if source_write is not None:
            stmts.append(source_write)
        return stmts

    def visit_Assign(self, node: ast.Assign) -> ast.stmt | list[ast.stmt] | None:
        """Handle special assignment patterns.

        1. ``M = pl.dynamic("M")`` → delete (promoted to module level).
        2. ``M, N = a.shape`` → expand into individual assignments.
        """
        # Case 1: M = pl.dynamic("M") → remove
        if isinstance(node.value, ast.Call):
            func = node.value.func
            is_pl_dynamic = (
                isinstance(func, ast.Attribute)
                and func.attr == "dynamic"
                and isinstance(func.value, ast.Name)
                and func.value.id == "pl"
            ) or (isinstance(func, ast.Name) and func.id == "dynamic")
            if is_pl_dynamic:
                anchor = next(
                    (
                        target.id
                        for target in node.targets
                        if isinstance(target, ast.Name) and target.id in self._dynvar_anchors
                    ),
                    None,
                )
                if len(node.targets) == 1 or anchor is None:
                    return None
                # The declaration is promoted, but its chained aliases still
                # need the same runtime value even when only one is anchored.
                node.value = ast.copy_location(self._anchor_expr(anchor), node.value)

        if len(node.targets) > 1 and all(isinstance(target, ast.Name) for target in node.targets):
            return self._visit_chained_assign(node)

        # Case 2: M, N = a.shape  →  individual assignments (dynamic) or inline (static)
        if (
            len(node.targets) == 1
            and isinstance(node.targets[0], ast.Tuple)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "shape"
            and isinstance(node.value.value, ast.Name)
            and self.tensor_meta(param_name := node.value.value.id) is not None
        ):
            meta = self._meta[param_name]
            target_names = node.targets[0].elts
            if len(target_names) == len(meta.shape):
                return self._expand_shape_unpacking(node, param_name, target_names) or None

        # Case 3: K = a.shape[1]  →  inline static dim, suppress assignment
        if (
            len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Subscript)
            and isinstance(node.value.value, ast.Attribute)
            and node.value.value.attr == "shape"
            and isinstance(node.value.value.value, ast.Name)
            and self.tensor_meta(node.value.value.value.id) is not None
            and isinstance(node.value.slice, ast.Constant)
            and isinstance(node.value.slice.value, int)
        ):
            param_name = node.value.value.value.id
            dim_idx = node.value.slice.value
            dim = self._meta[param_name].actual_dim(dim_idx)
            if isinstance(dim, int):
                name = node.targets[0].id
                self._forget(name)
                runtime = self._needs_runtime_shape_write(name)
                if not runtime or name in self._conditional_shapes:
                    self._shape_inlined[name] = dim
                node.value = ast.copy_location(ast.Constant(value=dim), node.value)
                return node if runtime else None

        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            return self._visit_simple_assign(node)

        self.generic_visit(node)
        for target in node.targets:
            for name in self._names_by_ctx(target, ast.Store):
                self._forget(name)
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.stmt:
        if node.value is not None and isinstance(node.target, ast.Name):
            return self._visit_simple_assign(node)
        return cast("ast.stmt", self.generic_visit(node))

    def visit_Name(self, node: ast.Name) -> ast.expr:
        """Replace inlined shape constants, DynVar runtime
        references, and free names bound to renderable values.

        Scalar *parameters* are deliberately not replaced: they are runtime
        values and must survive as real ``pl.Scalar`` parameters. A body that
        needs a compile-time constant either declares a ``pl.constexpr``
        parameter (folded below) or reads a module-level or closure name (folded
        by the free-name rule further down) — the two share one renderer, so
        they admit exactly the same values.
        """
        if isinstance(node.ctx, ast.Load):
            constexpr_text = self._constexpr.get(node.id)
            if constexpr_text is not None:
                folded = ast.parse(constexpr_text, mode="eval").body
                return ast.fix_missing_locations(ast.copy_location(folded, node))
            if node.id in self._shape_inlined and not (
                self._graph_captures and node.id in self._graph_captures
            ):
                return ast.Constant(value=self._shape_inlined[node.id])
            # DynVar runtime references — e.g. pl.create_tensor([M, HIDDEN], ...).
            # Substitute M with pl.tensor.dim(P, k) where (P, k) is the first
            # parameter dim bound to M. This keeps the IR free of annotation-only
            # DynVar references in runtime expressions; without it ConvertToSSA
            # raises "Variable 'M' used outside its defining scope".
            #
            # Skipped when the name was assigned earlier in the body (a
            # ``M, N = a.shape`` Case 2 rebind, the ``M = pl.dynamic("M")``
            # assignment, or any user shadowing) — ``_local_names`` covers all
            # those cases. Otherwise the substitution fires for the bare
            # module-level DynVar reference.
            if node.id in self._dynvar_anchors and node.id not in self._local_names:
                return self._anchor_expr(node.id)
            # Free-name inlining: only when the name is not also a local (function
            # param or assigned-in-body) — those take priority. ``_py_globals``
            # is the defining function's own globals plus its closure cells, so a
            # constant from an enclosing factory folds the same as a module one.
            if node.id not in self._local_names:
                folded = values.fold_free_name(node.id, self._py_globals, node)
                if folded is not None:
                    return folded
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.expr:
        """Replace a.shape → tuple and a.dtype → pl.XXX."""
        reference = values.math_constant_reference(node)
        if reference is not None and reference.split(".", 1)[0] not in self._local_names:
            folded = values.fold_free_name(reference, self._py_globals, node)
            if folded is not None:
                return folded
        if isinstance(node.value, ast.Name) and self.tensor_meta(param_name := node.value.id) is not None:
            if node.attr == "shape":
                return self._shape_tuple_node(param_name)
            if node.attr == "dtype":
                dtype_s = values.dtype_str(self._meta[param_name].dtype)
                # Build attribute access: pl.FP32 → Attribute(Name("pl"), "FP32")
                parts = dtype_s.split(".")
                result: ast.expr = ast.Name(id=parts[0], ctx=ast.Load())
                for part in parts[1:]:
                    result = ast.Attribute(value=result, attr=part, ctx=ast.Load())
                return result
        return cast("ast.expr", self.generic_visit(node))

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        """Replace a.shape[i] → integer constant."""
        if (
            isinstance(node.value, ast.Attribute)
            and node.value.attr == "shape"
            and isinstance(node.value.value, ast.Name)
            and self.tensor_meta(node.value.value.id) is not None
        ):
            param_name = node.value.value.id
            if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, int):
                return self._shape_dim_node(param_name, node.slice.value)
        return cast("ast.expr", self.generic_visit(node))

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """Rewrite dep_func(args) → self.dep_func(args) for multi-function JIT.

        The attribute is the dep's *generated* function name, which differs
        from the name at the call site when the body reaches the dep through
        an aliased import (``kern(...)`` → ``self.kernel(...)``) and when this
        site's ``pl.constexpr`` values select one of several compilations of
        the same dep (``helper(x, 16)`` → ``self.helper(...)`` while
        ``helper(x, 32)`` → ``self.helper__2(...)``). The per-site map is
        consulted first for exactly that reason.

        Keyword args are normalised to positional based on the dep's
        parameter order (so ``dep(a, out=out)`` becomes ``self.dep(a, out)``).
        Inter-function calls inside ``@pl.program`` only accept positional
        args — preserving keyword form would make the parser reject the call.
        """
        original = node
        normalized = dependency_call(node)
        if (
            normalized is not None
            and isinstance(normalized.func, ast.Name)
            and normalized.func.id in self._dep_names
        ):
            callee_name = normalized.func.id
            node = normalized
            dep_name = self._dep_call_targets.get(
                id(original), self._dep_func_names.get(callee_name, callee_name)
            )
            new_func = ast.Attribute(
                value=ast.Name(id="self", ctx=ast.Load()),
                attr=dep_name,
                ctx=ast.Load(),
            )
            is_submit = original is not normalized
            callee = self._callee_contexts.get(dep_name)
            # Only HOST entries discover chip orchestrators as JIT dependencies.
            if is_submit:
                dispatch_keys = SUBMIT_DISPATCH_KEYWORDS
            elif callee is not None and callee.func_type == "graph":
                dispatch_keys = GRAPH_DISPATCH_KEYWORDS
            elif callee is not None and callee.func_type in (None, "orchestration"):
                dispatch_keys = PLACEMENT_KEYWORDS
            else:
                dispatch_keys = frozenset[str]()
            callee_keywords = [kw for kw in original.keywords if kw.arg not in dispatch_keys]
            if callee is not None and (callee_keywords or callee.constexpr_values):
                param_order = callee.param_names
                constexpr_params = callee.constexpr_values
                bound_args = [
                    (param_order[index] if index < len(param_order) else None, arg)
                    for index, arg in enumerate(node.args)
                ]
                kw_by_name = {kw.arg: kw.value for kw in callee_keywords if kw.arg is not None}
                # Append keyword-bound args in dep's parameter order, skipping
                # params already covered by positional args.
                for param in param_order[len(node.args) :]:
                    if param in kw_by_name:
                        bound_args.append((param, kw_by_name.pop(param)))
                # Any remaining keywords (e.g. **kwargs splats or unknown names)
                # are kept as-is so we don't silently drop them; the parser
                # will surface them as a clear error.
                remaining_kw = [kw for kw in callee_keywords if kw.arg is None or kw.arg in kw_by_name]
                if constexpr_params:
                    # Drop the callee's compile-time arguments. It resolved them
                    # during specialization and its generated signature no longer
                    # declares them, so passing one would be an arity mismatch.
                    # Preserve formal identities before compacting omitted Out
                    # slots: a later keyword constexpr is not the missing output.
                    bound_args = [(param, arg) for param, arg in bound_args if param not in constexpr_params]
                    remaining_kw = [kw for kw in remaining_kw if kw.arg not in constexpr_params]
                if is_submit:
                    # Submit can allocate a suffix of omitted outputs. The
                    # native ABI has no way to encode a hole in that prefix.
                    runtime_params = [param for param in param_order if param not in constexpr_params]
                    supplied = [param for param, _ in bound_args if param is not None]
                    if supplied != runtime_params[: len(supplied)]:
                        raise ValueError(
                            f"Submit to {callee_name!r} cannot skip a runtime argument before a supplied one"
                        )
                new_node = ast.Call(func=new_func, args=[arg for _, arg in bound_args], keywords=remaining_kw)
            else:
                new_node = ast.Call(func=new_func, args=node.args, keywords=callee_keywords)
            if is_submit:
                new_node = ast.Call(
                    func=original.func, args=[new_func, *new_node.args], keywords=new_node.keywords
                )
            new_node.keywords.extend(kw for kw in original.keywords if kw.arg in dispatch_keys)
            ast.copy_location(new_node, original)
            return cast("ast.expr", self.generic_visit(new_node))
        return cast("ast.expr", self.generic_visit(node))

    def transform_function_body(
        self, body: list[ast.stmt], written: set[str], params: list[str]
    ) -> list[ast.stmt]:
        """Bind annotation extents at entry when their source parameter can be overwritten."""
        if not any(param in written for param, _ in self._dynvar_anchors.values()):
            return self._visit_scoped_body(body)
        used = set[str]().union(*(self._names_by_ctx(stmt, ast.Load) for stmt in body))
        referenced = used | written
        reserved = self._local_names | referenced | self._dynvar_anchors.keys()
        prefix: list[ast.stmt] = []
        for name, (param, axis) in self._dynvar_anchors.items():
            if param not in written or name not in referenced or name in params:
                continue
            local = f"_entry_{param}_dim_{axis}"
            while local in reserved:
                local += "_"
            reserved.add(local)
            self._local_names.add(local)
            self._entry_dims[name] = local
            prefix.append(
                ast.Assign(targets=[ast.Name(local, ast.Store())], value=self._dyn_dim_expr(param, axis))
            )
            if name in written and name in used:
                # Source writes shadow this local, leaving the captured extent
                # available for any later explicit dynamic declaration.
                prefix.append(
                    ast.Assign(targets=[ast.Name(name, ast.Store())], value=ast.Name(local, ast.Load()))
                )
        rewritten = self._visit_scoped_body(body)
        index = entry_binding_index(rewritten)
        rewritten[index:index] = prefix
        return rewritten

    def _visit_scoped_body(self, statements: list[ast.stmt]) -> list[ast.stmt]:
        """Visit statements within a nested scope, flattening lists and dropping None."""
        result: list[ast.stmt] = []
        for stmt in statements:
            visited = self.visit(stmt)
            if visited is None:
                pass
            elif isinstance(visited, list):
                result.extend(cast("list[ast.stmt]", visited))
            else:
                result.append(visited)
        return result or [ast.Pass()]

    @staticmethod
    def _names_by_ctx(node: ast.AST, ctx_type: type) -> set[str]:
        """Collect ``Name`` ids appearing under the given context (Load/Store)."""
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ctx_type)}

    def _collect_upward_exposed(
        self,
        statements: list[ast.stmt],
        written: set[str],
        exposed: set[str],
    ) -> None:
        """Record names *read before being written* within ``statements``.

        SIMT private writes can require materializing a folded incoming scalar.
        A loop can execute zero times and only writes in both if arms are definite.
        """
        for stmt in statements:
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                # RHS is evaluated before the target binds.
                if stmt.value is not None:
                    exposed.update(self._names_by_ctx(stmt.value, ast.Load) - written)
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                for tgt in targets:
                    # Subscript/attribute targets read their base (``t[i] = ...``).
                    exposed.update(self._names_by_ctx(tgt, ast.Load) - written)
                    written.update(self._names_by_ctx(tgt, ast.Store))
            elif isinstance(stmt, ast.AugAssign):
                exposed.update(self._names_by_ctx(stmt.value, ast.Load) - written)
                # ``x += v`` reads then writes ``x``.
                tgt_names = self._names_by_ctx(stmt.target, ast.Store)
                exposed.update(tgt_names - written)
                written.update(tgt_names)
            elif isinstance(stmt, ast.For):
                exposed.update(self._names_by_ctx(stmt.iter, ast.Load) - written)
                body_written = set(written)
                body_written.update(self._names_by_ctx(stmt.target, ast.Store))
                self._collect_upward_exposed(stmt.body, body_written, exposed)
                self._collect_upward_exposed(stmt.orelse, written, exposed)
            elif isinstance(stmt, ast.While):
                exposed.update(self._names_by_ctx(stmt.test, ast.Load) - written)
                self._collect_upward_exposed(stmt.body, set(written), exposed)
                self._collect_upward_exposed(stmt.orelse, written, exposed)
            elif isinstance(stmt, ast.If):
                exposed.update(self._names_by_ctx(stmt.test, ast.Load) - written)
                # then/else are alternative paths: analyze each from the same
                # incoming ``written`` so a read in one branch is not masked by
                # a write in the other.  A name is exposed if read-before-write
                # on either path; it is definitely written after the ``if``
                # only if written on both (no ``else`` → no definite write).
                then_written = set(written)
                self._collect_upward_exposed(stmt.body, then_written, exposed)
                if stmt.orelse:
                    else_written = set(written)
                    self._collect_upward_exposed(stmt.orelse, else_written, exposed)
                    written.update(then_written & else_written)
            elif isinstance(stmt, ast.With):
                for item in stmt.items:
                    exposed.update(self._names_by_ctx(item.context_expr, ast.Load) - written)
                    if item.optional_vars is not None:
                        written.update(self._names_by_ctx(item.optional_vars, ast.Store))
                # SIMT can read enclosing values, but its writes are private.
                body_written = written.copy() if "simt_scope" in _with_scope_names(stmt) else written
                self._collect_upward_exposed(stmt.body, body_written, exposed)
            else:
                # Expr / Return / Assert / ... — pure reads.
                exposed.update(self._names_by_ctx(stmt, ast.Load) - written)

    def _materialize_shapes(self, names: set[str], site: ast.stmt) -> list[ast.stmt]:
        prefix: list[ast.stmt] = []
        for name in sorted(names & self._shape_inlined.keys()):
            if self._graph_captures and name in self._graph_captures:
                continue
            value = ast.Constant(value=self._shape_inlined.pop(name))
            prefix.append(
                ast.copy_location(ast.Assign(targets=[ast.Name(name, ast.Store())], value=value), site)
            )
        return prefix

    def _visit_loop(self, node: ast.For | ast.While, scoped: set[str]) -> ast.stmt | list[ast.stmt]:
        from pypto.language.parser.control_flow_parser import ControlFlowParser  # noqa: PLC0415

        written: set[str] = set()
        invalidated: set[str] = set()
        for stmt in node.body:
            for name, rhs in ControlFlowParser.enclosing_assignments(stmt):
                written.add(name)
                destination = writeback_return_operand(rhs) if isinstance(rhs, ast.Call) else None
                if not isinstance(destination, ast.Name) or destination.id != name:
                    invalidated.add(name)
        outputs = ControlFlowParser.loop_yield_names(node.body)
        before_meta, before_shapes = self._meta.copy(), self._shape_inlined.copy()
        prefix = self._materialize_shapes(written - scoped, node)
        private_captures = (self._graph_captures or set()) & (scoped - outputs)
        for name in scoped:
            self._forget(name)
        # Loop writes may reach both the next iteration and the zero-trip exit.
        # Fold expressions only with facts valid on every visit to the body.
        # A self-writeback returns its destination on every iteration. Its
        # incoming metadata is invariant only if every write has this form.
        for name in invalidated:
            self._meta.pop(name, None)
        runtime = self._runtime_shapes
        self._runtime_shapes = runtime | written
        if isinstance(node, ast.While):
            node.test = self.visit(node.test)
        node.body = self._visit_scoped_body(node.body)
        self._runtime_shapes = runtime
        for name in written | outputs:
            if (merged := merge_tensor_metas(self._meta.get(name), before_meta.get(name))) is None:
                self._meta.pop(name, None)
            else:
                self._meta[name] = merged
            self._shape_inlined.pop(name, None)
        if self._graph_captures is not None:
            self._graph_captures.difference_update(scoped - outputs)
            self._graph_captures.update(private_captures)
        _restore_bindings(self._meta, before_meta, scoped - outputs)
        _restore_bindings(self._shape_inlined, before_shapes, scoped - outputs)
        return [*prefix, node] if prefix else node

    def visit_For(self, node: ast.For) -> ast.stmt | list[ast.stmt]:
        node.iter = self.visit(node.iter)
        return self._visit_loop(node, self._names_by_ctx(node.target, ast.Store))

    def visit_While(self, node: ast.While) -> ast.stmt | list[ast.stmt]:
        return self._visit_loop(node, set())

    @staticmethod
    def _is_attribute_call(expr: ast.expr | None, name: str) -> bool:
        return isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute) and expr.func.attr == name

    @classmethod
    def selected_yield_assignments(
        cls, statements: list[ast.stmt]
    ) -> Iterator[tuple[ast.Assign | ast.AnnAssign, ast.expr]]:
        """Yield the ordinary RHS for each explicit result of a selected if arm."""
        for stmt in statements:
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                value = stmt.value
                if not isinstance(value, ast.Call) or not cls._is_attribute_call(value, "yield_"):
                    continue
                if isinstance(stmt, ast.Assign) and len(stmt.targets) != 1:
                    continue
                target = stmt.targets[0] if isinstance(stmt, ast.Assign) else stmt.target
                if isinstance(target, ast.Tuple) and len(target.elts) == len(value.args):
                    yield stmt, ast.copy_location(ast.Tuple(elts=value.args, ctx=ast.Load()), value)
                elif isinstance(target, ast.Name) and len(value.args) == 1:
                    yield stmt, value.args[0]
            # These parser scopes are transparent to the enclosing if's yields.
            # Nested ifs and real loops keep ownership of their own yields.
            elif isinstance(stmt, ast.With) and any(
                cls._is_attribute_call(item.context_expr, name)
                for item in stmt.items
                for name in ("scope", "manual_scope")
            ):
                yield from cls.selected_yield_assignments(stmt.body)
            elif isinstance(stmt, ast.For) and cls._is_attribute_call(stmt.iter, "split_aiv"):
                yield from cls.selected_yield_assignments(stmt.body)

    def _visit_literal_if(self, node: ast.If, condition: bool) -> list[ast.stmt]:
        """Emit only the live arm, binding explicit results without an IfStmt."""
        selected = node.body if condition else node.orelse
        for assignment, value in self.selected_yield_assignments(selected):
            assignment.value = value
        return self._visit_scoped_body(selected)

    def visit_If(self, node: ast.If) -> ast.stmt | list[ast.stmt]:
        from pypto.language.parser.control_flow_parser import ControlFlowParser  # noqa: PLC0415

        node.test = self.visit(node.test)
        condition = values.literal_condition(node.test)
        if condition is None:
            condition = _constant_condition(node.test)
        if condition is not None:
            return self._visit_literal_if(node, condition)

        written = ControlFlowParser.enclosing_writes(node)
        conditional = self._conditional_shapes
        self._conditional_shapes = conditional | written
        before_shapes = self._shape_inlined.copy()
        prefix = self._materialize_shapes(written, node)
        self._shape_inlined = before_shapes.copy()
        before_meta = self._meta.copy()
        runtime = self._runtime_shapes
        self._runtime_shapes = runtime | written
        captures = self._graph_captures
        if captures is not None:
            self._graph_captures = captures.copy()
        node.body = self._visit_scoped_body(node.body)
        then_meta, then_shapes, then_captures = self._meta, self._shape_inlined, self._graph_captures
        self._meta, self._shape_inlined, self._graph_captures = before_meta, before_shapes, captures
        if node.orelse:
            node.orelse = self._visit_scoped_body(node.orelse)
        self._meta = {
            name: merged
            for name, value in self._meta.items()
            if (merged := merge_tensor_metas(then_meta.get(name), value)) is not None
        }
        self._shape_inlined = {k: v for k, v in self._shape_inlined.items() if then_shapes.get(k) == v}
        if captures is not None and then_captures is not None:
            captures.update(then_captures)
        self._runtime_shapes = runtime
        self._conditional_shapes = conditional
        return [*prefix, node] if prefix else node

    def visit_With(self, node: ast.With) -> ast.stmt | list[ast.stmt]:
        kinds = _with_scope_names(node)
        captures: set[str] = set()
        prefix: list[ast.stmt] = []
        enclosing_graph = self._graph_captures
        for item in node.items:
            item.context_expr = self.visit(item.context_expr)
            if isinstance(item.optional_vars, ast.Name):
                name = item.optional_vars.id
                captures.add(name)
                if enclosing_graph is None:
                    prefix.extend(self._materialize_shapes({name}, node))
                if _scope_call_name(item.context_expr) != "graph":
                    if enclosing_graph is None:
                        self._forget(name)
                    else:
                        enclosing_graph.add(name)

        if "simt_scope" in kinds:
            # Private scalars can read a folded host value before their first write.
            meta, shapes = self._meta.copy(), self._shape_inlined.copy()
            runtime = self._simt_runtime_names
            self._simt_runtime_names = set[str]().union(
                *(
                    self._names_by_ctx(child, ast.Store)
                    for child in ast.walk(node)
                    if isinstance(child, (ast.If, ast.For, ast.While))
                )
            )
            written = self._names_by_ctx(node, ast.Store)
            exposed: set[str] = set()
            self._collect_upward_exposed(node.body, set(), exposed)
            private = self._materialize_shapes(written & exposed, node)
            for name in written:
                self._shape_inlined.pop(name, None)
            if enclosing_graph is not None:
                self._graph_captures = enclosing_graph.copy()
            self._simt_depth += 1
            node.body = private + self._visit_scoped_body(node.body)
            self._simt_depth -= 1
            self._graph_captures = enclosing_graph
            self._meta, self._shape_inlined, self._simt_runtime_names = meta, shapes, runtime
        else:
            if "graph" in kinds:
                from pypto.language.parser.control_flow_parser import ControlFlowParser  # noqa: PLC0415

                self._graph_captures = set()
                # Ordinary TaskId assignments are graph-local too. Give the
                # parser a real predecessor for any folded scalar they hide.
                written = set[str]().union(*(ControlFlowParser.enclosing_writes(stmt) for stmt in node.body))
                shapes = self._shape_inlined.copy()
                prefix.extend(self._materialize_shapes(written, node))
                self._shape_inlined = shapes
            node.body = self._visit_scoped_body(node.body)
            self._graph_captures = enclosing_graph
        for name in captures:
            if enclosing_graph is None:
                self._forget(name)
                # A later folded assignment restores a real scalar over this TaskId.
                self._runtime_shapes.add(name)
            else:
                enclosing_graph.add(name)
        return [*prefix, node] if prefix else node


class _PeerReferenceTransformer(ast.NodeTransformer):
    """Rewrite symbolic peer names after ordinary body specialization."""

    def __init__(
        self, names: Mapping[str, str | None], py_globals: Mapping[str, Any], *, ambiguous_scope: bool = False
    ) -> None:
        self._peer_func_names = names
        self._py_globals = py_globals
        self._ambiguous_scope = ambiguous_scope

    def visit_Call(self, node: ast.Call) -> ast.Call:
        node = cast(ast.Call, self.generic_visit(node))
        # Only DSL imports carry Group peer references; unrelated user
        # functions may also have a peer_func keyword.
        if not any(kw.arg == "peer_func" for kw in node.keywords):
            return node
        attrs: list[str] = []
        root: ast.expr = node.func
        while isinstance(root, ast.Attribute):
            attrs.append(root.attr)
            root = root.value
        target = self._py_globals.get(root.id) if isinstance(root, ast.Name) else None
        for attr in reversed(attrs):
            target = getattr(target, attr, None)
        if (
            getattr(target, "__module__", None)
            not in {"pypto.ir.op.system_ops", "pypto.language.op.system_ops"}
            or getattr(target, "__name__", None) != "import_peer_buffer"
        ):
            return node
        for kw in node.keywords:
            if kw.arg != "peer_func" or not isinstance(kw.value, ast.Constant):
                continue
            name = kw.value.value
            if not isinstance(name, str):
                continue
            if self._ambiguous_scope:
                raise ValueError(f"peer_func={name!r} is ambiguous across groups; use separate peer helpers")
            if name not in self._peer_func_names:
                continue
            generated = self._peer_func_names[name]
            if generated is None:
                raise ValueError(f"peer_func={name!r} is ambiguous across groups; use separate peer helpers")
            kw.value = ast.copy_location(ast.Constant(value=generated), kw.value)
        return node


def remap_peer_references(
    body: list[ast.stmt],
    names: Mapping[str, str | None],
    py_globals: Mapping[str, Any],
    *,
    ambiguous_scope: bool = False,
) -> None:
    """Resolve Group-local symbols in one additional linear AST walk."""
    if not names and not ambiguous_scope:
        return
    transformer = _PeerReferenceTransformer(names, py_globals, ambiguous_scope=ambiguous_scope)
    for stmt in body:
        transformer.visit(stmt)
