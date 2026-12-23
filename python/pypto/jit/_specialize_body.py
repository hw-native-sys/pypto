# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Stateful AST body rewriting for JIT source specialization.

Each transformer owns one function's tensor metadata, renaming, and lexical
scope state. Metadata previews subclass the same transformer so their folding
and rebinding rules stay aligned with emitted source.
"""

import ast
from collections.abc import Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Any, TypeVar, cast

from pypto.language.diagnostics import ParserError
from pypto.pypto_core import arith, ir

from . import _specialize_values as values
from ._call_syntax import (
    GRAPH_DISPATCH_KEYWORDS,
    ORCHESTRATOR_DISPATCH_KEYWORDS,
    SUBMIT_DISPATCH_KEYWORDS,
    dependency_call,
)
from ._specialize_types import DynDim, TensorMeta

if TYPE_CHECKING:
    from .specializer import SpecializeContext

_BindingValue = TypeVar("_BindingValue")


def return_value(node: ast.Return | None) -> ast.expr | None:
    """Treat a literal `return None` and a bare return as the same JIT return."""
    if node is None or (isinstance(node.value, ast.Constant) and node.value.value is None):
        return None
    return node.value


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


def _needs_capture_merge(node: ast.If, can_select: bool) -> bool:
    """Keep the parser's branch merge for dispatch-local TaskId rebindings."""
    pending: list[ast.AST] = [*node.body, *node.orelse]
    while pending:
        stmt = pending.pop()
        if isinstance(stmt, ast.With):
            # A Graph exports one completion. Its internal dispatch IDs do
            # not escape, so they cannot require a merge in the outer if.
            if can_select and "graph" in _with_scope_names(stmt):
                continue
            if any(isinstance(item.optional_vars, ast.Name) for item in stmt.items):
                return True
        pending.extend(ast.iter_child_nodes(stmt))
    return False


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
        initial_used_names: set[str] | None = None,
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
        # Alpha-renaming support: tracks how many times each local has been assigned
        # (so we can generate x_v1, x_v2, ... on rebindings).
        self._assign_count: dict[str, int] = {}
        # Maps local variable name → current (latest) renamed alias.
        # Empty until the variable is assigned a second time.
        self._var_renames: dict[str, str] = {}
        # Only materialize a common result if a later read needs it. Two
        # branches may use the same scratch name with unrelated local types.
        self._branch_joins: dict[str, tuple[ast.If, str | int, str | int]] = {}
        # Publish renamed loop locals only if read outside the loop. Until
        # then, sibling loops may reuse a scratch name with different types.
        self._loop_outputs: dict[str, list[tuple[ast.For | ast.While, set[str]]]] = {}
        self._loop_exits: list[dict[str, str]] = []
        self._loop_inputs: dict[tuple[str, int], bool] = {}
        # Reverse map: generated alias → original user variable name.
        # Used to rewrite error messages so users see their original names.
        self._alias_to_original: dict[str, str] = {}
        # Tracks the scope depth at which each variable was first assigned.
        # Rebindings at a deeper scope (e.g. inside a for/with) are loop-carried
        # updates and must NOT be renamed.
        self._assign_depth: dict[str, int] = {}
        self._scope_depth: int = 0
        self._graph_captures: dict[str, str] | None = None
        self.graph_rebinds: dict[str, str | int] = {}
        self.has_scope_capture = False
        self._simt_depth: int = 0
        self._simt_runtime_names: set[str] = set()
        self._while_runtime_names: set[str] = set()
        # Pre-register function parameters as "already assigned at depth 0" so
        # that body assignments like `x = pl.load(x, ...)` are treated as
        # rebindings and get alpha-renamed to `x_v1`.
        for name in param_names or []:
            self._assign_count[name] = 1
            self._assign_depth[name] = 0
        # Track all names pre-defined by the user (params + all Store targets) to
        # avoid generating aliases that collide with user-defined variables.
        self._used_names: set[str] = (initial_used_names or set()) | set(param_names or [])

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _record_first_assign(self, var_name: str) -> None:
        """Record a first (or tuple-unpack) assignment so later rebindings can be renamed."""
        if var_name not in self._assign_count:
            self._assign_count[var_name] = 1
            self._assign_depth[var_name] = self._scope_depth
        self._used_names.add(var_name)

    def _rebind(self, var_name: str) -> str:
        """Generate a fresh name for a rebinding of ``var_name``.

        Returns the new name and updates ``_var_renames`` so subsequent reads
        of ``var_name`` resolve to the new alias.  Skips candidate names that
        are already used by the user to avoid collisions.
        """
        count = self._assign_count[var_name]
        new_name = f"{var_name}_v{count}"
        # Skip any candidate that collides with a user-defined name.
        while new_name in self._used_names:
            count += 1
            new_name = f"{var_name}_v{count}"
        self._assign_count[var_name] = count + 1
        if self._graph_captures is not None:
            folded = self._active_shape_fold(var_name)
            previous = self._var_renames.get(var_name, var_name)
            self.graph_rebinds[new_name] = previous if folded is None else folded
        self._var_renames[var_name] = new_name
        self._alias_to_original[new_name] = var_name
        self._used_names.add(new_name)
        return new_name

    @property
    def rename_map(self) -> dict[str, str]:
        """Return mapping from generated alias → original user variable name."""
        return dict(self._alias_to_original)

    def _known_tensor_name(self, name: str) -> str | None:
        """Resolve known metadata without falling back to a rebound parameter."""
        current = self._var_renames.get(name, name)
        if current == name and name in self._var_renames:
            return None
        return current if current in self._meta else None

    def _record_tensor_meta(self, name: str, meta: TensorMeta | None, *, reuses_name: bool = False) -> None:
        """Keep metadata per emitted SSA name; invalidate conflicting scoped writes."""
        if not reuses_name:
            if meta is None:
                self._meta.pop(name, None)
            else:
                self._meta[name] = meta
        elif meta is None or meta != self._meta.get(name):
            if name in self._alias_to_original:
                self._meta.pop(name, None)
            elif name in self._meta:
                # Keep the original parameter metadata for its original version.
                self._var_renames[name] = name
        elif self._var_renames.get(name) == name:
            self._var_renames.pop(name)

    def _active_shape_fold(self, name: str) -> int | None:
        # A fold from a forgotten sibling binding can still be needed after
        # a constexpr branch, but cannot serve as this scope's predecessor.
        if name in self._assign_count and name not in self._var_renames:
            return self._shape_inlined.get(name)
        return None

    def _is_folded_graph_capture(self, name: str) -> bool:
        # A capture of a folded name has an alias for the TaskId but no
        # runtime predecessor for an assignment to reuse.
        alias = self._var_renames.get(name)
        return (
            self._graph_captures is not None
            and alias is not None
            and self._graph_captures.get(name) == alias
            and isinstance(self.graph_rebinds.get(alias), int)
        )

    def _needs_alpha_rename(self, name: str) -> bool:
        local = self._scope_depth == self._assign_depth[name]
        version = (name, self._assign_count[name])
        if local and version in self._loop_inputs and self._active_shape_fold(name) is None:
            # Only reads before the first write identify an implicit carry.
            if not self._loop_inputs[version]:
                del self._loop_inputs[version]
                # A fresh write must not consume a previous loop's pending
                # result when this iteration subsequently reads its own value.
                local = name in self._var_renames
            else:
                local = False
        # A folded name has no IR binding for the Graph body to assign to.
        return local or (
            self._graph_captures is not None
            and (self._active_shape_fold(name) is not None or self._is_folded_graph_capture(name))
        )

    def _visit_simple_assign(self, node: ast.Assign) -> ast.stmt:
        """Handle a single-target name assignment with alpha-renaming support."""
        var_name = cast(ast.Name, node.targets[0]).id
        source = self._known_tensor_name(node.value.id) if isinstance(node.value, ast.Name) else None
        value_meta = self._meta.get(source) if source is not None else None
        visited_value = self.visit(node.value)
        if self._simt_depth:
            self._shape_inlined.pop(var_name, None)
        if var_name in self._assign_count:
            # Only rename at the same scope where the variable was first defined.
            # Rebindings at a deeper scope (inside for/with) are loop-carried
            # updates — do not rename them.
            if self._needs_alpha_rename(var_name):
                new_name = self._rebind(var_name)
                self._record_tensor_meta(new_name, value_meta)
                new_node = ast.Assign(
                    targets=[ast.Name(id=new_name, ctx=ast.Store())],
                    value=visited_value,
                )
                ast.copy_location(new_node, node)
                ast.fix_missing_locations(new_node)
                return new_node
            # Deeper scope: if the variable has an active rename (from a bridge
            # assignment), apply it to the LHS so the loop body consistently
            # uses the renamed alias (e.g. x_v1 = some_op(x_v1)).
            if var_name in self._var_renames:
                renamed = self._var_renames[var_name]
                node.targets = [ast.Name(id=renamed, ctx=ast.Store())]
            self._record_tensor_meta(self._var_renames.get(var_name, var_name), value_meta, reuses_name=True)
            node.value = visited_value
            return node
        # First assignment: record and keep original name.
        self._record_first_assign(var_name)
        self._record_tensor_meta(var_name, value_meta)
        node.value = visited_value
        return node

    def _visit_chained_assign(self, node: ast.Assign) -> list[ast.stmt]:
        """Evaluate a chain's RHS once before rebinding and copying to its targets."""
        first_name = cast(ast.Name, node.targets[0]).id
        value = node.value
        assignments: list[ast.stmt] = []
        for target in node.targets:
            assignment = ast.copy_location(ast.Assign(targets=[target], value=value), node)
            assignments.append(self._visit_simple_assign(assignment))
            # Clear an old inlined shape after reading the original RHS.
            self._shape_inlined.pop(cast(ast.Name, target).id, None)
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
                args=[self._read_alias(param_name), ast.Constant(value=dim_idx)],
                keywords=[],
            )
        )

    def _shape_tuple_node(self, param_name: str) -> ast.Tuple:
        meta = self._meta[param_name]
        elts = [self._shape_dim_node(param_name, i) for i in range(len(meta.shape))]
        return ast.Tuple(elts=elts, ctx=ast.Load())

    def _shape_dim_node(self, param_name: str, dim_idx: int) -> ast.expr:
        d = self._meta[param_name].shape[dim_idx]
        if isinstance(d, DynDim) or param_name in self._alias_to_original:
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
        return name in self._while_runtime_names or (
            self._simt_depth > 0 and name in self._simt_runtime_names
        )

    def _expand_shape_unpacking(
        self, node: ast.Assign, param_name: str, target_names: list[ast.expr]
    ) -> list[ast.stmt]:
        """Expand known shape dimensions without introducing tuple values."""
        meta = self._meta[param_name]
        stmts: list[ast.stmt] = []
        for i, (tgt, dim) in enumerate(zip(target_names, meta.shape, strict=True)):
            if not isinstance(tgt, ast.Name):
                continue
            if tgt.id in self._var_renames or self._needs_runtime_shape_write(tgt.id):
                # Keep the current binding updated after scalar renaming or a
                # conditional write. Folding only the source name would leave
                # reads pointing at its old alias. Expand tuples into scalars
                # because a tuple temporary is illegal inside SIMT.
                value = (
                    self._dyn_dim_expr(param_name, i)
                    if isinstance(dim, DynDim) or param_name in self._alias_to_original
                    else ast.Constant(value=dim)
                )
                assignment = ast.Assign(
                    targets=[tgt], value=value, lineno=node.lineno, col_offset=node.col_offset
                )
                stmts.append(self._visit_simple_assign(assignment))
            elif isinstance(dim, DynDim) or param_name in self._alias_to_original:
                # Dynamic dim: emit M = pl.tensor.dim(<param>, i) so the
                # DynVar name never appears as a runtime expression.
                lhs_name = tgt.id
                if lhs_name in self._assign_count:
                    lhs_name = self._rebind(lhs_name)
                else:
                    self._record_first_assign(tgt.id)
                stmts.append(
                    ast.Assign(
                        targets=[ast.Name(id=lhs_name, ctx=ast.Store())],
                        value=self._dyn_dim_expr(param_name, i),
                        lineno=node.lineno,
                        col_offset=node.col_offset,
                    )
                )
            else:
                # Static dim: inline constant, suppress assignment
                self._record_first_assign(tgt.id)
                if self._is_folded_graph_capture(tgt.id):
                    self._var_renames.pop(tgt.id)
                self._shape_inlined[tgt.id] = dim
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
                        self._dynvar_anchors[target.id]
                        for target in node.targets
                        if isinstance(target, ast.Name) and target.id in self._dynvar_anchors
                    ),
                    None,
                )
                if len(node.targets) == 1 or anchor is None:
                    return None
                # The declaration is promoted, but its chained aliases still
                # need the same runtime value even when only one is anchored.
                node.value = ast.copy_location(self._dyn_dim_expr(*anchor), node.value)

        if len(node.targets) > 1 and all(isinstance(target, ast.Name) for target in node.targets):
            return self._visit_chained_assign(node)

        # Case 2: M, N = a.shape  →  individual assignments (dynamic) or inline (static)
        if (
            len(node.targets) == 1
            and isinstance(node.targets[0], ast.Tuple)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "shape"
            and isinstance(node.value.value, ast.Name)
            and (param_name := self._known_tensor_name(node.value.value.id)) is not None
        ):
            meta = self._meta[param_name]
            target_names = node.targets[0].elts
            if len(target_names) == len(meta.shape):
                return self._expand_shape_unpacking(node, param_name, target_names) or None

        # Case 3: K = a.shape[1]  →  inline static dim, suppress assignment
        if (
            len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            # An active alias normally needs a scalar write. A capture
            # backed by a folded shape has no scalar Var to update.
            and (
                node.targets[0].id not in self._var_renames
                or self._is_folded_graph_capture(node.targets[0].id)
            )
            and not self._needs_runtime_shape_write(node.targets[0].id)
            and isinstance(node.value, ast.Subscript)
            and isinstance(node.value.value, ast.Attribute)
            and node.value.value.attr == "shape"
            and isinstance(node.value.value.value, ast.Name)
            and node.value.value.value.id in self._meta
            and node.value.value.value.id not in self._var_renames
            and isinstance(node.value.slice, ast.Constant)
            and isinstance(node.value.slice.value, int)
        ):
            param_name = node.value.value.value.id
            dim_idx = node.value.slice.value
            dim = self._meta[param_name].shape[dim_idx]
            if not isinstance(dim, DynDim):
                self._var_renames.pop(node.targets[0].id, None)
                self._shape_inlined[node.targets[0].id] = dim
                self._record_first_assign(node.targets[0].id)
                return None

        # Default: visit the RHS first (applies existing renames to operands),
        # then handle rebinding rename on the LHS.
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            return self._visit_simple_assign(node)

        # Keep destructuring as one assignment so all RHS reads see the
        # previous iteration, including when two loop-carried values swap.
        if self._while_runtime_names:
            for target in node.targets:
                self._retarget_while_store(target)
        return cast("ast.stmt", self.generic_visit(node))

    def _retarget_while_store(self, target: ast.expr) -> None:
        if isinstance(target, ast.Name) and target.id in self._while_runtime_names:
            target.id = self._var_renames.get(target.id, target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for item in target.elts:
                self._retarget_while_store(item)
        elif isinstance(target, ast.Starred):
            self._retarget_while_store(target.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.stmt | None:
        """Handle annotated assignments (``x: T = value``) with alpha-renaming."""
        if node.value is None:
            return cast("ast.stmt", self.generic_visit(node))
        if not isinstance(node.target, ast.Name):
            return cast("ast.stmt", self.generic_visit(node))
        var_name = node.target.id
        source = self._known_tensor_name(node.value.id) if isinstance(node.value, ast.Name) else None
        value_meta = self._meta.get(source) if source is not None else None
        node.value = self.visit(node.value)
        # Inline shape constants in the local annotation too (e.g. a body-level
        # ``x: pl.Tile[[1, W_PAD], pl.FP32]`` where ``W_PAD`` is a module-level
        # int). Without this the un-inlined name leaks into the generated source
        # and the parser rejects it ("Unknown shape variable: W_PAD").
        node.annotation = self.visit(node.annotation)
        if self._simt_depth:
            self._shape_inlined.pop(var_name, None)
        if var_name in self._assign_count:
            if self._needs_alpha_rename(var_name):
                new_name = self._rebind(var_name)
                self._record_tensor_meta(new_name, value_meta)
                new_node = ast.AnnAssign(
                    target=ast.Name(id=new_name, ctx=ast.Store()),
                    annotation=node.annotation,
                    value=node.value,
                    simple=node.simple,
                )
                ast.copy_location(new_node, node)
                ast.fix_missing_locations(new_node)
                return new_node
            current_name = self._var_renames.get(var_name, var_name)
            node.target = ast.copy_location(ast.Name(id=current_name, ctx=ast.Store()), node.target)
            self._record_tensor_meta(current_name, value_meta, reuses_name=True)
        else:
            self._record_first_assign(var_name)
            self._record_tensor_meta(var_name, value_meta)
        return cast("ast.stmt", node)

    # ------------------------------------------------------------------
    # Expression-level transforms
    # ------------------------------------------------------------------

    def visit_Name(self, node: ast.Name) -> ast.expr:
        """Replace inlined shape constants, renamed rebindings, DynVar runtime
        references, and free names bound to renderable values.

        Scalar *parameters* are deliberately not replaced: they are runtime
        values and must survive as real ``pl.Scalar`` parameters. A body that
        needs a compile-time constant either declares a ``pl.constexpr``
        parameter (folded below) or reads a module-level or closure name (folded
        by the free-name rule further down) — the two share one renderer, so
        they admit exactly the same values.
        """
        if isinstance(node.ctx, ast.Load):
            if self._loop_inputs:
                version = (node.id, self._assign_count.get(node.id, 0))
                if version in self._loop_inputs:
                    self._loop_inputs[version] = True
            # Check active renames first — a rebinding supersedes any earlier inlining.
            if node.id in self._var_renames:
                return self._read_alias(self._var_renames[node.id])
            # A constexpr parameter folds to its call-site value. This must
            # precede the ``_used_names`` guard below: a parameter is always a
            # local, so that guard would skip it and the name would survive into
            # the generated source as an undefined free variable.
            constexpr_text = self._constexpr.get(node.id)
            if constexpr_text is not None:
                folded = ast.parse(constexpr_text, mode="eval").body
                return ast.fix_missing_locations(ast.copy_location(folded, node))
            if node.id in self._shape_inlined:
                return ast.Constant(value=self._shape_inlined[node.id])
            # DynVar runtime references — e.g. pl.create_tensor([M, HIDDEN], ...).
            # Substitute M with pl.tensor.dim(P, k) where (P, k) is the first
            # parameter dim bound to M. This keeps the IR free of annotation-only
            # DynVar references in runtime expressions; without it ConvertToSSA
            # raises "Variable 'M' used outside its defining scope".
            #
            # Skipped when the name was assigned earlier in the body (a
            # ``M, N = a.shape`` Case 2 rebind, the ``M = pl.dynamic("M")``
            # assignment, or any user shadowing) — ``_used_names`` covers all
            # those cases. Otherwise the substitution fires for the bare
            # module-level DynVar reference.
            if node.id in self._dynvar_anchors and node.id not in self._used_names:
                pname, dim_idx = self._dynvar_anchors[node.id]
                return self._dyn_dim_expr(pname, dim_idx)
            # Free-name inlining: only when the name is not also a local (function
            # param or assigned-in-body) — those take priority. ``_py_globals``
            # is the defining function's own globals plus its closure cells, so a
            # constant from an enclosing factory folds the same as a module one.
            if node.id not in self._used_names:
                folded = values.fold_free_name(node.id, self._py_globals, node)
                if folded is not None:
                    return folded
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.expr:
        """Replace a.shape → tuple and a.dtype → pl.XXX."""
        reference = values.math_constant_reference(node)
        if reference is not None and reference.split(".", 1)[0] not in self._used_names:
            folded = values.fold_free_name(reference, self._py_globals, node)
            if folded is not None:
                return folded
        if (
            isinstance(node.value, ast.Name)
            and (param_name := self._known_tensor_name(node.value.id)) is not None
        ):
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
            and node.value.value.id in self._meta
        ):
            param_name = node.value.value.id
            if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, int):
                if param_name in self._var_renames:
                    # The parameter's original shape no longer describes this value.
                    return self._dyn_dim_expr(self._var_renames[param_name], node.slice.value)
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
                dispatch_keys = ORCHESTRATOR_DISPATCH_KEYWORDS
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
                    bound_args = [(param, arg) for param, arg in bound_args if param not in constexpr_params]
                    remaining_kw = [kw for kw in remaining_kw if kw.arg not in constexpr_params]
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
        *,
        may_skip_loops: bool = False,
    ) -> None:
        """Record names *read before being written* within ``statements``.

        A name whose first appearance (in execution order) is a read is
        *upward-exposed* — live on entry to this body, hence a genuine
        loop-carried value.  A name first written is a fresh body-local.
        ``_classify_loop_locals`` uses this to tell genuine carries apart
        from fresh per-loop locals that merely share a name with a sibling
        scope's local: a write-before-read name in a sibling loop is a new
        variable, and bridging it (``x_v1 = x``) would emit a read of ``x``
        outside its defining scope.

        ``written`` and ``exposed`` are accumulators threaded through nested
        bodies so execution order is respected across compound statements.

        SIMT callers set ``may_skip_loops`` because an assignment in a loop
        body does not initialize a private scalar when the loop runs zero times.

        Names bound only inside a comprehension or lambda are not
        statement-level assignments, so they never enter ``_assign_count`` and
        are never ``_classify_loop_locals`` candidates.  ``_names_by_ctx`` does
        walk into those nested scopes, but only statement *targets* feed
        ``written`` here — a comprehension/lambda local can at most leak a
        harmless extra entry into ``exposed``, never affecting classification.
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
                body_written = set(written) if may_skip_loops else written
                body_written.update(self._names_by_ctx(stmt.target, ast.Store))
                self._collect_upward_exposed(stmt.body, body_written, exposed, may_skip_loops=may_skip_loops)
                self._collect_upward_exposed(stmt.orelse, written, exposed, may_skip_loops=may_skip_loops)
            elif isinstance(stmt, ast.While) and may_skip_loops:
                exposed.update(self._names_by_ctx(stmt.test, ast.Load) - written)
                self._collect_upward_exposed(stmt.body, set(written), exposed, may_skip_loops=may_skip_loops)
                self._collect_upward_exposed(stmt.orelse, written, exposed, may_skip_loops=may_skip_loops)
            elif isinstance(stmt, ast.If):
                exposed.update(self._names_by_ctx(stmt.test, ast.Load) - written)
                # then/else are alternative paths: analyze each from the same
                # incoming ``written`` so a read in one branch is not masked by
                # a write in the other.  A name is exposed if read-before-write
                # on either path; it is definitely written after the ``if``
                # only if written on both (no ``else`` → no definite write).
                then_written = set(written)
                self._collect_upward_exposed(stmt.body, then_written, exposed, may_skip_loops=may_skip_loops)
                if stmt.orelse:
                    else_written = set(written)
                    self._collect_upward_exposed(
                        stmt.orelse, else_written, exposed, may_skip_loops=may_skip_loops
                    )
                    written.update(then_written & else_written)
            elif isinstance(stmt, ast.With):
                for item in stmt.items:
                    exposed.update(self._names_by_ctx(item.context_expr, ast.Load) - written)
                    if item.optional_vars is not None:
                        written.update(self._names_by_ctx(item.optional_vars, ast.Store))
                # SIMT can read enclosing values, but its writes are private.
                body_written = written.copy() if "simt_scope" in _with_scope_names(stmt) else written
                self._collect_upward_exposed(stmt.body, body_written, exposed, may_skip_loops=may_skip_loops)
            else:
                # Expr / Return / Assert / ... — pure reads.
                exposed.update(self._names_by_ctx(stmt, ast.Load) - written)

    def visit_Break(self, node: ast.Break) -> ast.Break:
        self._loop_exits.append(self._var_renames.copy())
        return node

    def visit_Continue(self, node: ast.Continue) -> ast.Continue:
        self._loop_exits.append(self._var_renames.copy())
        return node

    def _visit_loop_body(self, node: ast.For | ast.While, scoped: set[str], fresh: list[str]) -> None:
        """Keep the incoming binding on zero trips without merging unrelated scratch locals."""
        previous = self._loop_inputs
        incoming = {
            name: self._var_renames.get(name, name)
            for name, depth in self._assign_depth.items()
            if depth == self._scope_depth and name not in scoped and self._active_shape_fold(name) is None
        }
        for name in fresh:
            # A renamed predecessor is the only up-to-date binding when the
            # new loop is empty. A bare name can simply be declared afresh.
            if name in incoming and name in self._var_renames:
                continue
            self._forget_rename_bookkeeping(name)
            self._shape_inlined.pop(name, None)
        self._loop_inputs = {
            (name, self._assign_count[name]): False for name in incoming if name in self._assign_count
        }
        # Nested loops own their own exits. A jump may precede a later
        # straight-line write, so the final binding alone is insufficient.
        previous_exits, self._loop_exits = self._loop_exits, []
        try:
            if isinstance(node, ast.While):
                node.test = self.visit(node.test)
            node.body = self._visit_scoped_body(node.body)
            exits = [*self._loop_exits, self._var_renames]
        finally:
            self._loop_inputs = previous
            self._loop_exits = previous_exits
        # A zero-trip loop still returns the incoming version. Defer linking
        # the body result to it until a consumer actually needs that result.
        for name, target in incoming.items():
            sources = {
                path[name]
                for path in exits
                if name in path and path[name] != target and path[name] in self._alias_to_original
            }
            if sources and self._active_shape_fold(name) is None:
                self._loop_outputs.setdefault(target, []).append((node, sources))
                self._var_renames[name] = target

    def _classify_loop_locals(self, statements: list[ast.stmt]) -> tuple[list[str], list[str]]:
        """Classify same-depth name collisions in a loop body into ``(carried, fresh)``.

        A name is considered only if it (1) is already in ``_assign_count`` and
        (2) had its first assignment at the current scope depth — i.e. it
        collides with an existing same-depth binding.  Such a name is:

        - *carried* — a genuine loop-carried rebind — when it is upward-exposed
          (read before written) in the body.  It needs a bridge assignment
          (``x_v1 = x``) so the carried value threads across the loop boundary.
        - *fresh* — a new body-local that merely reuses a sibling scope's name
          (both sit at the same ``_scope_depth``).  It must be neither bridged
          (the source ``x`` would be read outside its defining scope) nor
          renamed (the alias would be undefined when the loop runs zero times).

        Depth alone cannot tell these apart — two sibling loop bodies share a
        depth.  ``visit_For`` drops *fresh* names from the rename bookkeeping so
        the body re-declares them cleanly, exactly how the ``@pl.program``
        parser scopes sibling loop bodies.
        """
        carried: list[str] = []
        fresh: list[str] = []
        seen: set[str] = set()
        # Names read before written in the body — the only valid bridge sources.
        exposed: set[str] = set()
        self._collect_upward_exposed(statements, set(), exposed)
        for stmt in statements:
            if isinstance(stmt, ast.Assign):
                targets = stmt.targets
            elif isinstance(stmt, ast.AnnAssign):
                targets = [stmt.target]
            else:
                continue
            # Collect every stored name — covers plain, tuple-unpacking
            # (``x, y = ...``) and chained (``a = b = ...``) targets.
            # Subscript/attribute targets contribute nothing: their base is a
            # Load, not a rebind.
            for target in targets:
                for name in self._names_by_ctx(target, ast.Store):
                    if name in seen:
                        continue
                    if name in self._assign_count and self._scope_depth == self._assign_depth.get(name, -1):
                        seen.add(name)
                        (carried if name in exposed else fresh).append(name)
        return carried, fresh

    def _forget_rename_bookkeeping(self, name: str) -> None:
        """Drop all rename bookkeeping for ``name``.

        After this call ``name`` is unknown to the renamer, so the next
        assignment to it is treated as a first binding (no rename, no bridge).
        Used to discard sibling-scope locals — fresh loop-body locals and
        then-branch locals — that must not leak into a sibling scope.
        """
        self._assign_count.pop(name, None)
        self._assign_depth.pop(name, None)
        self._var_renames.pop(name, None)
        self._meta.pop(name, None)

    def _make_bridge_assignments(self, rebind_vars: list[str]) -> list[ast.stmt]:
        """Create bridge assignments (``x_v1 = x``) and apply renames for each variable.

        After this call, ``_var_renames`` is updated so that subsequent reads of the
        original name resolve to the new alias.  The ``_assign_depth`` is updated to
        the current (outer) scope depth so that assignments inside the loop body are
        treated as deeper-scope (loop-carried) and NOT renamed again.

        The returned statements should be inserted before the scope that contains
        the rebinding assignments.
        """
        bridges: list[ast.stmt] = []
        for var_name in rebind_vars:
            # Get the current read-name for this variable (could already be an alias)
            current_name = self._var_renames.get(var_name, var_name)
            folded = self._active_shape_fold(var_name)
            source = self._known_tensor_name(var_name)
            value_meta = self._meta.get(source) if source is not None else None
            new_name = self._rebind(var_name)
            self._record_tensor_meta(new_name, value_meta)
            # Update assign_depth to the outer scope so the loop body sees a
            # depth mismatch and does NOT trigger another rebind.
            self._assign_depth[var_name] = self._scope_depth
            bridge = ast.Assign(
                targets=[ast.Name(id=new_name, ctx=ast.Store())],
                value=self._read_alias(current_name) if folded is None else ast.Constant(value=folded),
                lineno=0,
                col_offset=0,
            )
            ast.fix_missing_locations(bridge)
            bridges.append(bridge)
        return bridges

    @classmethod
    def _loop_yield_targets(cls, statements: list[ast.stmt]) -> set[str]:
        """Collect outputs using the parser's yield ownership boundaries."""
        from pypto.language.parser.control_flow_parser import ControlFlowParser  # noqa: PLC0415

        names: set[str] = set()
        for stmt in ControlFlowParser.iter_yield_assignments(statements):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            for target in targets:
                names.update(cls._names_by_ctx(target, ast.Store))
        return names

    @classmethod
    def _for_scoped_names(cls, node: ast.For) -> set[str]:
        if _scope_call_name(node.iter) == "while_":
            return cls._names_by_ctx(node.target, ast.Store)
        target = node.target
        if isinstance(target, ast.Tuple) and target.elts:
            target = target.elts[0]
        return {target.id} if isinstance(target, ast.Name) else set()

    @classmethod
    def _enclosing_writes(cls, node: ast.AST) -> set[str]:
        """Collect stores visible to the enclosing loop, respecting nested loop bindings."""
        if isinstance(node, ast.Name):
            return {node.id} if isinstance(node.ctx, ast.Store) else set()
        written: set[str] = set()
        if isinstance(node, ast.For):
            for child in (node.target, *node.body):
                written.update(cls._enclosing_writes(child))
            written.difference_update(cls._for_scoped_names(node))
            # An assignment-form yield publishes its target even when it has
            # the same name as a private loop binding.
            written.update(cls._loop_yield_targets(node.body))
            children = (node.iter, *node.orelse)
        elif isinstance(node, ast.With) and "simt_scope" in _with_scope_names(node):
            # visit_With processes the context items before saving the outer
            # bindings and restores those bindings after the SIMT body.
            children = node.items
        else:
            children = ast.iter_child_nodes(node)
        for child in children:
            written.update(cls._enclosing_writes(child))
        return written

    def visit_For(self, node: ast.For) -> ast.stmt | list[ast.stmt]:
        """Visit For loop, incrementing scope depth for its body.

        Before entering the body, classify same-depth name collisions
        (:meth:`_classify_loop_locals`).  A *carried* name gets a bridge
        assignment (``x_v1 = x``) before the loop plus a rename inside it,
        preserving loop-carried semantics across two sibling loops.  A *fresh*
        name — a new body-local that merely reuses a sibling loop's name — is
        dropped from the rename bookkeeping so the body re-declares it cleanly:
        neither bridged nor renamed.
        """
        node.iter = self.visit(node.iter)
        # Range-like iterators bind an induction variable; pl.while_ binds only
        # carries. Both shadow incoming aliases/folds inside the body, but the
        # parser publishes assignment-form yield targets as post-loop results.
        is_explicit_while = _scope_call_name(node.iter) == "while_"
        scoped_names = self._for_scoped_names(node)
        yielded_names = self._loop_yield_targets(node.body)
        saved = (
            {name: self._meta[name] for name in scoped_names if name in self._meta},
            {name: self._shape_inlined[name] for name in scoped_names if name in self._shape_inlined},
            {name: self._assign_count[name] for name in scoped_names if name in self._assign_count},
            {name: self._assign_depth[name] for name in scoped_names if name in self._assign_depth},
            {name: self._var_renames[name] for name in scoped_names if name in self._var_renames},
        )
        outer_depth = self._scope_depth
        for name in scoped_names:
            self._forget_rename_bookkeeping(name)
            self._shape_inlined.pop(name, None)
            self._var_renames[name] = name  # Also shadows constexpr/free-name folding.
            self._assign_count[name] = 1
            # Carry updates belong to the loop's incoming binding. Marking
            # them body-local would alpha-rename the yield target unnecessarily.
            self._assign_depth[name] = outer_depth if is_explicit_while else outer_depth + 1
        try:
            self._scope_depth += 1
            carried, fresh = self._classify_loop_locals(node.body)
            carried = [name for name in carried if name not in scoped_names]
            fresh = [name for name in fresh if name not in scoped_names]
            self._scope_depth -= 1
            # Carried names: bridge + rename so the carried value threads across.
            bridges = self._make_bridge_assignments(carried)
            # Fresh names: forget the same-depth sibling binding so the body's
            # assignment is treated as a first binding (no rename, no bridge).
            self._scope_depth += 1
            self._visit_loop_body(node, scoped_names, fresh)
            self._scope_depth -= 1
            # An explicit yield publishes an output in the enclosing scope.
            for name in yielded_names:
                if self._assign_depth.get(name) == outer_depth + 1:
                    self._assign_depth[name] = outer_depth
            if bridges:
                return bridges + [node]
            return node
        finally:
            self._scope_depth = outer_depth
            # A yield-LHS is an output definition even when it reuses a target
            # name. Only unpublished loop-local bindings restore the outer value.
            restore_names = scoped_names - yielded_names
            _restore_bindings(self._meta, saved[0], restore_names)
            _restore_bindings(self._shape_inlined, saved[1], restore_names)
            _restore_bindings(self._assign_count, saved[2], restore_names)
            _restore_bindings(self._assign_depth, saved[3], restore_names)
            _restore_bindings(self._var_renames, saved[4], restore_names)

    def visit_While(self, node: ast.While) -> ast.stmt | list[ast.stmt]:
        """Keep the condition, body writes, and loop exit on the same binding."""
        bridges: list[ast.stmt] = []
        outer_runtime_names = self._while_runtime_names
        fresh: list[str] = []
        if not self._simt_depth:
            # Sibling loops can reuse a body-local name. A read in the
            # condition counts as a read before the first body assignment.
            self._scope_depth += 1
            try:
                carried, fresh = self._classify_loop_locals([ast.Expr(value=node.test), *node.body])
            finally:
                self._scope_depth -= 1
            # A folded dimension has no defining IR assignment. Materialize
            # it before testing the condition, including for zero iterations.
            written = self._enclosing_writes(node) & self._assign_count.keys()
            runtime_names = written.difference(fresh)
            folded = sorted(name for name in runtime_names if self._active_shape_fold(name) is not None)
            bridges = self._make_bridge_assignments(list(dict.fromkeys([*carried, *folded])))
            self._while_runtime_names = outer_runtime_names | runtime_names
        self._scope_depth += 1
        try:
            self._visit_loop_body(node, set(), fresh)
        finally:
            self._scope_depth -= 1
            self._while_runtime_names = outer_runtime_names
        if node.orelse:
            node.orelse = self._visit_scoped_body(node.orelse)
        return [*bridges, node] if bridges else node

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

    def _visit_inactive_branch(self, statements: list[ast.stmt]) -> list[ast.stmt]:
        """Transform a constexpr-dead branch without publishing its bindings."""
        state = (
            self._meta.copy(),
            self._shape_inlined.copy(),
            self._assign_count.copy(),
            self._assign_depth.copy(),
            self._var_renames.copy(),
        )
        graph_captures = self._graph_captures
        if graph_captures is not None:
            self._graph_captures = graph_captures.copy()
        try:
            return self._visit_scoped_body(statements)
        finally:
            self._meta, self._shape_inlined, self._assign_count, self._assign_depth, self._var_renames = state
            self._graph_captures = graph_captures

    def _visit_literal_if(self, node: ast.If, condition: bool) -> list[ast.stmt]:
        """Emit only the live arm, binding explicit results without an IfStmt."""
        selected = node.body if condition else node.orelse
        for assignment, value in self.selected_yield_assignments(selected):
            assignment.value = value
        return self._visit_scoped_body(selected)

    @classmethod
    def _runtime_writes(cls, body: Iterable[ast.stmt]) -> set[str | ast.If]:
        """Collect definite writes and their pending joins in transparent scopes."""
        written: set[str | ast.If] = set()
        for stmt in body:
            if isinstance(stmt, ast.With) and _with_scope_names(stmt) <= {"scope", "manual_scope"}:
                written.update(cls._runtime_writes(stmt.body))
            elif isinstance(stmt, ast.If) and stmt.orelse:
                # A join belongs to this If even before its first use emits
                # the assignments. An outlined kernel's If never reaches here.
                written.add(stmt)
                written.update(cls._runtime_writes(stmt.body) & cls._runtime_writes(stmt.orelse))
            elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                for target in targets:
                    written.update(cls._names_by_ctx(target, ast.Store))
        return written

    def _branch_results(self, before: set[str], body: list[ast.stmt]) -> dict[str, str | int]:
        """Capture each new local's final alias or folded dimension at branch exit."""
        results: dict[str, str | int] = {}
        # A transparent scope can export a value even though the assignment
        # sits one level deeper. Conditional and zero-trip writes do not count.
        exported = self._runtime_writes(stmt for stmt in body if isinstance(stmt, ast.With))
        for name in self._assign_count.keys() - before:
            alias = self._var_renames.get(name, name)
            if self._assign_depth[name] != self._scope_depth and alias not in exported:
                join = self._branch_joins.get(alias)
                if join is None or join[0] not in exported:
                    continue
            folded = self._active_shape_fold(name)
            results[name] = alias if folded is None else folded
        return results

    def _merge_branch_results(self, node: ast.If, left: dict[str, str | int], before: set[str]) -> None:
        """Record both reaching values without forcing a join for unused locals."""
        if not left or any(
            isinstance(body[-1], ast.Return) or self._loop_yield_targets(body)
            for body in (node.body, node.orelse)
        ):
            return
        right = self._branch_results(before, node.orelse)
        for name in sorted(left.keys() & right.keys()):
            # Both arms define the result, so it can also reach an outer join.
            self._assign_depth[name] = self._scope_depth - 1
            if left[name] == right[name]:
                continue
            self._branch_joins[self._rebind(name)] = (node, left[name], right[name])

    def _read_alias(self, name: str) -> ast.Name:
        """On first use, publish the reaching values under the incoming alias."""
        for loop, sources in self._loop_outputs.pop(name, []):
            # Generated aliases are unique. Link their definitions and uses
            # in place: a copy at the back edge would miss break/continue.
            for source in sorted(sources):
                self._read_alias(source)
            for ref in ast.walk(loop):
                if isinstance(ref, ast.Name) and ref.id in sources:
                    ref.id = name
        join = self._branch_joins.pop(name, None)
        if join is not None:
            node, left, right = join
            for body, source in ((node.body, left), (node.orelse, right)):
                value = self._read_alias(source) if isinstance(source, str) else ast.Constant(source)
                assign = ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=value)
                # Control-flow lowering expects a loop exit to stay last.
                index = -1 if isinstance(body[-1], (ast.Break, ast.Continue)) else len(body)
                body.insert(index, ast.fix_missing_locations(ast.copy_location(assign, body[-1])))
        return ast.Name(id=name, ctx=ast.Load())

    def visit_If(self, node: ast.If) -> ast.stmt | list[ast.stmt]:
        """Visit If; treat the two branches as mutually-exclusive sibling scopes.

        A name first-assigned inside the then-branch is branch-local: the
        else-branch can never *read* it, so an else-branch assignment of the
        same name is a fresh local, not a rebind.  Drop then-branch-introduced
        names before visiting the else-branch so it re-declares them cleanly —
        no cross-branch rename.  Without this the else-branch assignment is
        treated as a same-depth rebind (then/else share one ``_scope_depth``)
        and aliased to ``x_v1``, which is then read out of its defining branch.

        This mirrors :meth:`_classify_loop_locals` for sibling loops.  Per-branch
        leaks and the conditional merge are handled by the Parser
        (``exit_scope(leak_vars=True)``) and ConvertToSSA, as for ``@pl.program``.
        """
        node.test = self.visit(node.test)
        literal = values.literal_condition(node.test)
        condition = literal if literal is not None else values.decisive_boolean_condition(node.test)
        capture_condition = _constant_condition(node.test)
        if capture_condition is not None and _needs_capture_merge(node, condition is not None):
            # Keep both bodies for the parser's yield handling. Isolate the
            # inactive capture so it cannot overwrite the live binding.
            self._scope_depth += 1
            if capture_condition:
                if node.orelse:
                    node.orelse = self._visit_inactive_branch(node.orelse)
                node.body = self._visit_scoped_body(node.body)
            else:
                node.body = self._visit_inactive_branch(node.body)
                if node.orelse:
                    node.orelse = self._visit_scoped_body(node.orelse)
            self._scope_depth -= 1
            return node

        if condition is not None:
            # The surviving arm is ordinary straight-line code. In particular,
            # a local may change dtype or shape through a fresh binding.
            selected = self._visit_literal_if(node, condition)
            if literal is not None:
                return selected
            # A mixed guard still needs name and type checks. An empty guard
            # introduces no bindings and Simplify removes it after parsing.
            guard = ast.If(test=node.test, body=[ast.copy_location(ast.Pass(), node)], orelse=[])
            return [ast.copy_location(guard, node), *selected]
        self._scope_depth += 1
        before = set(self._assign_count)
        node.body = self._visit_scoped_body(node.body)
        if node.orelse:
            # then-branch locals are invisible to the else-branch: forget them
            # so a same-named else-branch assignment is a fresh first binding.
            left = self._branch_results(before, node.body)
            for name in set(self._assign_count) - before:
                self._forget_rename_bookkeeping(name)
                self._shape_inlined.pop(name, None)
            node.orelse = self._visit_scoped_body(node.orelse)
            self._merge_branch_results(node, left, before)
        self._scope_depth -= 1
        return node

    def _visit_with_captures(self, node: ast.With) -> tuple[dict[str, str], list[ast.stmt]]:
        """Rewrite capture names and materialize folded host predecessors."""
        captures: dict[str, str] = {}
        prefix: list[ast.stmt] = []
        for item in node.items:
            item.context_expr = self.visit(item.context_expr)
            if isinstance(item.optional_vars, ast.Name):
                self.has_scope_capture = True
                original = item.optional_vars
                # Use a fresh capture alias when the caller only has a
                # folded literal, so the parser can restore that predecessor.
                folded = self._active_shape_fold(original.id)
                captured = (
                    self._rebind(original.id)
                    if self._graph_captures is not None and folded is not None
                    else self._var_renames.get(original.id, original.id)
                )
                # An outer dispatch may be followed by a write to this scalar.
                # Materialize the folded predecessor so the parser can restore
                # it when the temporary TaskId binding is overwritten.
                if self._graph_captures is None and folded is not None:
                    assignment = ast.Assign(
                        targets=[ast.Name(id=captured, ctx=ast.Store())], value=ast.Constant(value=folded)
                    )
                    prefix.append(ast.copy_location(assignment, node))
                if self._graph_captures is not None:
                    self._graph_captures[original.id] = captured
                item.optional_vars = ast.copy_location(ast.Name(id=captured, ctx=ast.Store()), original)
                captures[original.id] = captured
                if _scope_call_name(item.context_expr) != "graph":
                    self._var_renames[original.id] = captured
                    self._shape_inlined.pop(original.id, None)
                    self._record_tensor_meta(captured, None)
            elif item.optional_vars is not None:
                item.optional_vars = self.visit(item.optional_vars)
        return captures, prefix

    def visit_With(self, node: ast.With) -> ast.stmt | list[ast.stmt]:
        """Visit With block, incrementing scope depth for its body."""
        scope_names = _with_scope_names(node)
        graph = "graph" in scope_names
        captures, capture_prefix = self._visit_with_captures(node)
        simt = "simt_scope" in scope_names
        # SIMT assignments are per-thread. Folding a local shape or renaming a
        # shadowed scalar must not change the caller's later specialization.
        # Generated-name reservations and diagnostic aliases remain global to
        # this function so distinct regions never reuse a generated name.
        state = None
        if simt or graph:
            state = (
                self._meta.copy(),
                self._shape_inlined.copy(),
                self._assign_count.copy(),
                self._assign_depth.copy(),
                self._var_renames.copy(),
                self._simt_runtime_names,
            )
        if simt:
            self._simt_runtime_names = set()
            pending: list[tuple[ast.AST, bool]] = [(stmt, False) for stmt in node.body]
            while pending:
                current, conditional = pending.pop()
                conditional = conditional or isinstance(current, (ast.If, ast.For, ast.While))
                if conditional and isinstance(current, ast.Name) and isinstance(current.ctx, ast.Store):
                    self._simt_runtime_names.add(current.id)
                pending.extend((child, conditional) for child in ast.iter_child_nodes(current))
            # A private binding is a runtime scalar even when its incoming
            # value came from a folded shape. Materialize live-in constants,
            # and retain conditionally rebound scalar assignments so conditional
            # writes cannot leave either stale constants or undefined names.
            written = self._names_by_ctx(node, ast.Store)
            exposed: set[str] = set()
            self._collect_upward_exposed(node.body, set(), exposed, may_skip_loops=True)
            incoming = [(name, value) for name, value in self._shape_inlined.items() if name in written]
            prefix: list[ast.stmt] = []
            for name, value in incoming:
                self._shape_inlined.pop(name)
                if name in exposed:
                    assignment = ast.Assign(
                        targets=[ast.Name(id=name, ctx=ast.Store())], value=ast.Constant(value=value)
                    )
                    prefix.append(ast.fix_missing_locations(ast.copy_location(assignment, node)))
            node.body = prefix + node.body
            self._simt_depth += 1
        previous_graph = self._graph_captures
        if graph:
            self._graph_captures = {}
        self._scope_depth += 1
        try:
            node.body = self._visit_scoped_body(node.body)
        finally:
            self._scope_depth -= 1
            graph_locals = self._graph_captures if graph else None
            self._graph_captures = previous_graph
            if simt:
                self._simt_depth -= 1
            if state is not None and simt:
                (
                    self._meta,
                    self._shape_inlined,
                    self._assign_count,
                    self._assign_depth,
                    self._var_renames,
                    self._simt_runtime_names,
                ) = state
            elif state is not None and graph_locals:
                old_meta, old_shapes, old_counts, old_depths, old_renames, _ = state
                # Keep a new shape fold or a later alpha-renamed live-out.
                # The parser handles any alpha-renamed local TaskIds.
                graph_locals = {
                    name
                    for name in graph_locals
                    if self._active_shape_fold(name) is None
                    and (
                        (current := self._var_renames.get(name, name)) == old_renames.get(name, name)
                        or current not in self.graph_rebinds
                    )
                }
                meta_names = (
                    graph_locals
                    | {old_renames.get(name, name) for name in graph_locals}
                    | {self._var_renames.get(name, name) for name in graph_locals}
                )
                _restore_bindings(self._meta, old_meta, meta_names)
                _restore_bindings(self._shape_inlined, old_shapes, graph_locals)
                _restore_bindings(self._assign_count, old_counts, graph_locals)
                _restore_bindings(self._assign_depth, old_depths, graph_locals)
                _restore_bindings(self._var_renames, old_renames, graph_locals)
                # The parser may recover a tensor written by the captured
                # dispatch under the old spelling. Resolve later shape and
                # dtype reads from that typed binding.
                for name in graph_locals:
                    self._meta.pop(self._var_renames.get(name, name), None)
        # A capture binds the dispatch result, not a body-local reassignment
        # of the same spelling. Do not create another alpha version here:
        # the parser reuses the source Var and native SSA builds carries/phis.
        for original, captured in captures.items():
            self._var_renames[original] = captured
            self._shape_inlined.pop(original, None)
            self._record_tensor_meta(captured, None)
        return [*capture_prefix, node] if capture_prefix else node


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
