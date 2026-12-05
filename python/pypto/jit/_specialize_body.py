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
scope state. A dependency-driven scan tracks reachable writes and metadata
values before specializing loops.
"""

import ast
import copy
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import TYPE_CHECKING, Any, TypeVar, cast

from pypto.language.diagnostics import ParserError
from pypto.pypto_core import DataType, arith, ir

from . import _specialize_values as values
from ._call_syntax import (
    GRAPH_DISPATCH_KEYWORDS,
    PLACEMENT_KEYWORDS,
    SUBMIT_DISPATCH_KEYWORDS,
    dependency_call,
    submit_target,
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


def _shape_index_annotation(node: ast.expr) -> bool:
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Attribute)
        and isinstance(node.value.value, ast.Name)
        and node.value.value.id == "pl"
        and node.value.attr == "Scalar"
    ):
        node = node.slice
    return (isinstance(node, ast.Name) and node.id == "int") or (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "pl"
        and node.attr in {"INT64", "INDEX"}
    )


def _pure_scalar_expression(node: ast.expr, names: set[str] | frozenset[str]) -> bool:
    """Recognize scalar reads and arithmetic that cannot trap on runtime inputs."""
    if isinstance(node, ast.Name):
        return node.id in names
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (bool, int, float))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub, ast.Invert, ast.Not)):
        return _pure_scalar_expression(node.operand, names)
    if isinstance(node, ast.BinOp):
        safe = isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.BitAnd, ast.BitOr, ast.BitXor))
        return (
            safe and _pure_scalar_expression(node.left, names) and _pure_scalar_expression(node.right, names)
        )
    if isinstance(node, ast.Compare):
        return all(
            isinstance(op, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in node.ops
        ) and all(_pure_scalar_expression(operand, names) for operand in (node.left, *node.comparators))
    if isinstance(node, ast.BoolOp):
        return all(_pure_scalar_expression(operand, names) for operand in node.values)
    return False


def _constant_condition(
    node: ast.expr,
    pure_names: set[str] | frozenset[str] = frozenset(),
    scalar_dtypes: Mapping[str, DataType] | None = None,
) -> bool | None:
    """Fold Boolean constants without discarding effectful runtime prefixes."""

    def resolve(current: ast.expr) -> tuple[bool | None, bool]:
        if isinstance(current, ast.Name):
            return None, current.id in pure_names and (scalar_dtypes or {}).get(current.id) == DataType.BOOL
        if isinstance(current, ast.Constant):
            literal = values.literal_condition(current)
            return literal, literal is not None
        if isinstance(current, ast.BoolOp):
            known = True
            for operand in current.values:
                value, pure = resolve(operand)
                if not pure:
                    return None, False
                if value is None:
                    known = False
                elif isinstance(current.op, ast.And) and not value:
                    return False, True
                elif isinstance(current.op, ast.Or) and value:
                    return True, True
            return (isinstance(current.op, ast.And) if known else None), True
        if isinstance(current, ast.UnaryOp) and isinstance(current.op, ast.Not):
            value, pure = resolve(current.operand)
            return (None if value is None else not value), pure
        if not isinstance(current, (ast.Compare, ast.UnaryOp, ast.BinOp)):
            return None, False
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
        runtime = not all(isinstance(child, literal_nodes) for child in ast.walk(current))
        names = {child.id for child in ast.walk(current) if isinstance(child, ast.Name)}
        if runtime and (
            not _pure_scalar_expression(current, pure_names) or not names <= (scalar_dtypes or {}).keys()
        ):
            return None, False

        from pypto.language.parser.ast_parser import ASTParser  # noqa: PLC0415

        try:
            parser = ASTParser("<JIT condition>", [])
            if runtime and scalar_dtypes is not None:
                parser.scope_manager.enter_scope("function")
                for name in names:
                    variable = ir.Var(name, ir.ScalarType(scalar_dtypes[name]), ir.Span.unknown())
                    parser.scope_manager.define_var(name, variable)
            condition = parser.parse_expression(ast.fix_missing_locations(current))
            if runtime:
                return None, isinstance(
                    condition.type, ir.ScalarType
                ) and condition.type.dtype == DataType.BOOL
            folded = arith.Analyzer().simplify(condition)
        except (ParserError, TypeError, ValueError, OverflowError):
            return None, False
        return (bool(folded.value), True) if isinstance(folded, ir.ConstBool) else (None, False)

    return resolve(node)[0]


def _literal_loop_has_iterations(node: ast.For | ast.While) -> bool | None:
    """Classify literal bounds without bypassing the parser's header checks."""
    if isinstance(node, ast.While):
        return values.literal_condition(node.test)
    iterator = node.iter
    if not (
        isinstance(iterator, ast.Call)
        and isinstance(iterator.func, ast.Attribute)
        and isinstance(iterator.func.value, ast.Name)
        and iterator.func.value.id == "pl"
        and iterator.func.attr in {"range", "parallel", "unroll", "pipeline", "hardware_loop"}
    ):
        return None
    arguments = iterator.args
    if iterator.func.attr == "hardware_loop":
        bounds_keywords = [keyword for keyword in iterator.keywords if keyword.arg != "init_values"]
        if not arguments and len(bounds_keywords) == 1 and bounds_keywords[0].arg == "stop":
            arguments = [bounds_keywords[0].value]
        elif len(arguments) != 1 or bounds_keywords:
            return None
    elif not (
        1 <= len(arguments) <= 3
        and all(
            keyword.arg in {"attrs", "init_values"}
            or (iterator.func.attr == "pipeline" and keyword.arg == "stage")
            for keyword in iterator.keywords
        )
    ):
        return None
    try:
        bounds = [ast.literal_eval(arg) for arg in arguments]
        # Attributes do not change the trip count. Only accept literal values;
        # keep the original header for the parser's schema/type validation.
        for keyword in iterator.keywords:
            if keyword.arg != "init_values":
                ast.literal_eval(keyword.value)
    except (TypeError, ValueError, SyntaxError):
        return None
    if not all(type(bound) is int for bound in bounds):
        return None
    start, stop = (0, bounds[0]) if len(bounds) == 1 else bounds[:2]
    step = bounds[2] if len(bounds) == 3 else 1
    return (start < stop if step > 0 else start > stop) if step else None


def _statically_empty_loop(node: ast.For | ast.While) -> bool:
    return _literal_loop_has_iterations(node) is False


@dataclass
class _BindingMerge:
    """A control-flow value, emitted only if a later statement needs it.

    Keeping the arm bodies lets a later read publish their final bindings
    without forcing unused, possibly differently typed locals into SSA phis.
    Branches and loop exits share these objects; materialize each join once.
    """

    paths: list[tuple[list[ast.stmt], "ast.expr | _BindingMerge"]]
    meta: TensorMeta | None
    alias: str | None = None
    target_alias: str | None = None
    entry_alias: str | None = None
    backedge: bool = False
    static_shape: tuple[int | None, ...] | None = None
    dtype: DataType | None = None


def _common_static_shape(shapes: list[tuple[int | None, ...] | None]) -> tuple[int | None, ...] | None:
    """Keep each exact dimension shared by all incoming tensor shapes."""
    known = [shape for shape in shapes if shape is not None]
    if len(known) != len(shapes) or not known or any(len(shape) != len(known[0]) for shape in known):
        return None
    return tuple(
        dims[0] if all(dim == dims[0] for dim in dims) else None for dims in zip(*known, strict=True)
    )


def _static_tensor_shape(meta: TensorMeta) -> tuple[int | None, ...]:
    return tuple(
        dim if isinstance(dim := meta.actual_dim(axis), int) else None for axis in range(len(meta.shape))
    )


def _common_dtype(dtypes: list[DataType | None]) -> DataType | None:
    first = dtypes[0]
    if first is not None and all(dtype is not None and dtype == first for dtype in dtypes):
        return first
    return None


@dataclass
class _Bindings:
    """Path-sensitive facts, saved independently for mutually exclusive arms."""

    meta: dict[str, TensorMeta]
    shapes: dict[str, int]
    counts: dict[str, int]
    depths: dict[str, int]
    renames: dict[str, str]
    merges: dict[str, _BindingMerge]

    def declared_alias(self, name: str) -> str:
        """Return the existing spelling beneath an unmaterialized join."""
        if (merge := self.merges.get(name)) is not None:
            return merge.alias or merge.entry_alias or self.renames.get(name, name)
        return self.renames.get(name, name)

    def value(self, name: str) -> ast.expr | _BindingMerge:
        if name in self.merges:
            pending = self.merges[name]
            if pending.alias is None:
                return pending
            return ast.Name(id=pending.alias, ctx=ast.Load())
        if name not in self.renames and name in self.shapes:
            return ast.Constant(value=self.shapes[name])
        return ast.Name(id=self.renames.get(name, name), ctx=ast.Load())

    def metadata(self, name: str) -> TensorMeta | None:
        """Read facts from the current value, including pending or unknown ones."""
        if name in self.merges:
            return self.merges[name].meta
        if self.renames.get(name) == name:
            return None
        value = self.value(name)
        return self.meta.get(value.id) if isinstance(value, ast.Name) else None

    def static_shape(self, name: str) -> tuple[int | None, ...] | None:
        if name in self.merges:
            return self.merges[name].static_shape
        meta = self.metadata(name)
        if meta is None:
            return None
        return _static_tensor_shape(meta)

    def dtype(self, name: str) -> DataType | None:
        if name in self.merges:
            return self.merges[name].dtype
        meta = self.metadata(name)
        return meta.dtype if meta is not None else None


@dataclass(eq=False)
class _TensorFact:
    """A value's metadata and the consumers invalidated when it can change."""

    meta: TensorMeta | None
    shape: tuple[int | None, ...]
    valid: bool = True
    dependents: list[Callable[[], None]] = field(default_factory=list[Callable[[], None]])


class _ScanExit(Enum):
    LOOP = "loop"
    BREAK = "break"
    RETURN = "return"


class _LexicalNames(ast.NodeVisitor):
    """Collect enclosing reads or writes without comprehension/lambda locals."""

    def __init__(self, ctx_type: type[ast.expr_context] = ast.Load) -> None:
        self.ctx_type = ctx_type
        self.names: set[str] = set()
        self.private: dict[str, int] = {}

    @contextmanager
    def bind(self, names: set[str]) -> Iterator[None]:
        for name in names:
            self.private[name] = self.private.get(name, 0) + 1
        try:
            yield
        finally:
            for name in names:
                self.private[name] -= 1

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, self.ctx_type) and not self.private.get(node.id, 0):
            self.names.add(node.id)

    def visit_For(self, node: ast.For) -> None:
        if self.ctx_type is ast.Store:
            self.visit(node.iter)
            for statement in [*node.body, *node.orelse]:
                self.visit(statement)
        else:
            self.generic_visit(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for default in [*node.args.defaults, *node.args.kw_defaults]:
            if default is not None:
                self.visit(default)
        arguments = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
        arguments.extend(arg for arg in (node.args.vararg, node.args.kwarg) if arg is not None)
        with self.bind({arg.arg for arg in arguments}):
            self.visit(node.body)

    def comprehension(self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp) -> None:
        with ExitStack() as scopes:
            for generator in node.generators:
                self.visit(generator.iter)
                names = {
                    item.id
                    for item in ast.walk(generator.target)
                    if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store)
                }
                scopes.enter_context(self.bind(names))
                for condition in generator.ifs:
                    self.visit(condition)
            if isinstance(node, ast.DictComp):
                self.visit(node.key)
                self.visit(node.value)
            else:
                self.visit(node.elt)

    visit_ListComp = comprehension
    visit_SetComp = comprehension
    visit_DictComp = comprehension
    visit_GeneratorExp = comprehension


class _LoopWriteScanner:
    """Track lexical tensor facts and activate dependent writes once."""

    def __init__(
        self,
        owner: "BodyTransformer",
        node: ast.AST,
        *,
        include_with_captures: bool = True,
        invariant_shapes: bool = False,
        shape_folds: dict[str, int] | None = None,
    ) -> None:
        self.owner = owner
        self.node = node
        self.include_with_captures = include_with_captures
        self.invariant_shapes = invariant_shapes
        self.folds = shape_folds or {}
        self.blocked = self.owner._names_by_ctx(self.node, ast.Store)
        self.written: set[str] = set()
        self.conditions: dict[int, bool | None] = {}
        self.waiting: dict[str, list[Callable[[], None]]] = {}
        self.pending: list[Callable[[], None]] = []
        self.private: dict[str, int] = {}
        self.entry_facts: dict[str, _TensorFact] = {}
        self.local_facts: dict[str, _TensorFact | None] = {}
        self.fact_history: list[tuple[str, bool, _TensorFact | None]] = []
        self.loop_depth = 0
        self.break_depth = int(isinstance(node, (ast.For, ast.While)))

    def remember(self, name: str, fact: _TensorFact | None) -> None:
        if not self.private.get(name, 0):
            self.fact_history.append((name, name in self.local_facts, self.local_facts.get(name)))
            self.local_facts[name] = fact

    def restore(self, mark: int) -> dict[str, _TensorFact | None]:
        changed: dict[str, _TensorFact | None] = {}
        while len(self.fact_history) > mark:
            name, existed, previous = self.fact_history.pop()
            changed.setdefault(name, self.local_facts[name])
            if existed:
                self.local_facts[name] = previous
            else:
                self.local_facts.pop(name)
        return changed

    def invalidate(self, fact: _TensorFact) -> None:
        if fact.valid:
            fact.valid = False
            self.pending.extend(fact.dependents)
            fact.dependents.clear()

    def watch(self, fact: _TensorFact, action: Callable[[], None]) -> None:
        if fact.valid:
            fact.dependents.append(action)
        else:
            self.pending.append(action)

    def tensor_fact(self, name: str) -> _TensorFact | None:
        if self.private.get(name, 0):
            return None
        if name in self.local_facts:
            return self.local_facts[name]
        if self.owner._var_renames.get(name) == name:
            return None
        if name in self.entry_facts:
            return self.entry_facts[name]
        merge = self.owner._branch_merges.get(name)
        meta = (
            merge.meta if merge is not None else self.owner._meta.get(self.owner._var_renames.get(name, name))
        )
        shape = merge.static_shape if merge is not None else _static_tensor_shape(meta) if meta else None
        if shape is None:
            return None
        fact = self.entry_facts[name] = _TensorFact(meta, shape)
        self.waiting.setdefault(name, []).append(lambda: self.invalidate(fact))
        return fact

    def join_facts(self, left: _TensorFact | None, right: _TensorFact | None) -> _TensorFact | None:
        if left is right:
            return left
        if left is None or right is None:
            return None
        shape = _common_static_shape([left.shape, right.shape])
        if shape is None:
            return None
        merged = _TensorFact(left.meta if left.meta == right.meta else None, shape)
        self.watch(left, lambda: self.invalidate(merged))
        self.watch(right, lambda: self.invalidate(merged))
        return merged

    def guarded_fact(
        self, fact: _TensorFact | None, shapes: Mapping[str, int], tensors: Mapping[str, _TensorFact]
    ) -> _TensorFact | None:
        if fact is None:
            return None
        selected = _TensorFact(fact.meta, fact.shape)

        def invalidate() -> None:
            self.invalidate(selected)

        self.watch(fact, invalidate)
        for name in shapes:
            self.waiting.setdefault(name, []).append(invalidate)
        for condition_fact in tensors.values():
            self.watch(condition_fact, invalidate)
        return selected

    def write(self, name: str) -> None:
        if name not in self.written:
            self.written.add(name)
            self.pending.extend(self.waiting.pop(name, ()))

    def store(self, name: str, source: _TensorFact | None, actions: list[Callable[[], None]]) -> None:
        if self.private.get(name, 0):
            return

        def activate() -> None:
            if source is None:
                self.write(name)
            else:
                self.watch(source, lambda: self.write(name))

        actions.append(activate)

    def alias_target(self, target: ast.expr, value: ast.expr, actions: list[Callable[[], None]]) -> None:
        bindings: list[tuple[str, _TensorFact | None, _TensorFact | None]] = []

        def collect(pattern: ast.expr, rhs: ast.expr) -> None:
            if isinstance(pattern, ast.Name):
                shape_source = (
                    self.tensor_fact(rhs.value.value.id)
                    if isinstance(rhs, ast.Subscript)
                    and isinstance(rhs.value, ast.Attribute)
                    and isinstance(rhs.value.value, ast.Name)
                    and pattern.id in self.invariant_shape_targets(ast.Assign(targets=[pattern], value=rhs))
                    else None
                )
                bindings.append(
                    (
                        pattern.id,
                        self.tensor_fact(rhs.id) if isinstance(rhs, ast.Name) else None,
                        shape_source,
                    )
                )
            elif (
                isinstance(pattern, (ast.Tuple, ast.List))
                and isinstance(rhs, (ast.Tuple, ast.List))
                and len(pattern.elts) == len(rhs.elts)
                and not any(isinstance(item, ast.Starred) for item in pattern.elts)
            ):
                for item, incoming in zip(pattern.elts, rhs.elts, strict=True):
                    collect(item, incoming)
            else:
                self.plan(pattern, actions)

        collect(target, value)
        for name, incoming, shape_source in bindings:
            if shape_source is not None:
                self.remember(name, None)
                self.store(name, shape_source, actions)
                continue
            previous = self.tensor_fact(name)
            fresh = name not in self.local_facts and name not in self.owner._assign_count
            stable = incoming is not None and (
                fresh
                or (
                    previous is not None
                    and incoming.meta == previous.meta
                    and incoming.shape == previous.shape
                )
            )
            self.remember(name, incoming)
            self.store(name, incoming if stable else None, actions)

    def statements(
        self, body: list[ast.stmt], actions: list[Callable[[], None]]
    ) -> list[Callable[[], None]] | _ScanExit:
        """Return the next statement's actions, or distinguish loop and function exits."""
        for statement in body:
            following = self.plan(statement, actions)
            if isinstance(following, _ScanExit):
                return following
            actions = following
        return actions

    def branch(
        self, current: ast.If, actions: list[Callable[[], None]]
    ) -> list[Callable[[], None]] | _ScanExit:
        local = self.owner._unpublished_shape_names(current)
        for name in local:
            self.private[name] = self.private.get(name, 0) + 1
        try:
            return self._branch(current, actions, local)
        finally:
            for name in local:
                self.private[name] -= 1

    def _branch(
        self, current: ast.If, actions: list[Callable[[], None]], local: set[str]
    ) -> list[Callable[[], None]] | _ScanExit:
        left: list[Callable[[], None]] = []
        right: list[Callable[[], None]] = []
        names = {
            name
            for name in self.owner._names_by_ctx(current.test, ast.Load)
            if not self.private.get(name, 0) or (name in local and self.private[name] == 1)
        }
        facts = {name: self.folds[name] for name in names if name in self.folds}
        tensor_facts = {name: fact for name in names if (fact := self.tensor_fact(name)) is not None}
        constant = self.owner._scan_condition(current.test, self.blocked, {}, {})
        initial_condition = self.owner._scan_condition(
            current.test, self.blocked, facts, {name: fact.shape for name, fact in tensor_facts.items()}
        )
        mark = len(self.fact_history)
        if constant is not None:
            (inactive, active) = (
                (current.orelse, current.body) if constant else (current.body, current.orelse)
            )
            (inactive_actions, active_actions) = (right, left) if constant else (left, right)
            inactive_exit = self.statements(inactive, inactive_actions)
            self.restore(mark)
            active_exit = self.statements(active, active_actions)
            then_exit, else_exit = (active_exit, inactive_exit) if constant else (inactive_exit, active_exit)
            falls_through = isinstance(active_exit, list)
        else:
            then_exit = self.statements(current.body, left)
            then_facts = self.restore(mark)
            else_exit = self.statements(current.orelse, right)
            else_facts = self.restore(mark)
            then_live, else_live = isinstance(then_exit, list), isinstance(else_exit, list)
            falls_through = then_live or else_live
            if then_live and else_live:
                for name in then_facts.keys() | else_facts.keys():
                    previous = self.tensor_fact(name)
                    left_fact = then_facts.get(name, previous)
                    right_fact = else_facts.get(name, previous)
                    merged = (
                        self.guarded_fact(left_fact if initial_condition else right_fact, facts, tensor_facts)
                        if initial_condition is not None and left_fact is not right_fact
                        else self.join_facts(left_fact, right_fact)
                    )
                    self.remember(name, merged)
            elif falls_through:
                for name, fact in (then_facts if then_live else else_facts).items():
                    self.remember(name, fact)

        continuation: list[Callable[[], None]] = []
        resumed = False

        def resume() -> None:
            nonlocal resumed
            if not resumed:
                resumed = True
                self.pending.extend(continuation)

        # Later statements are live only after a continuing selected arm.
        # A changed condition can activate another arm through the worklist.
        for arm_exit, arm_actions in ((then_exit, left), (else_exit, right)):
            if isinstance(arm_exit, list):
                arm_exit.append(resume)
            elif arm_exit in (_ScanExit.RETURN, _ScanExit.BREAK):
                arm_actions.clear()

        def select() -> None:
            active = {name: dim for (name, dim) in facts.items() if name not in self.written}
            active_tensors = {name: fact.shape for name, fact in tensor_facts.items() if fact.valid}
            condition = self.owner._scan_condition(current.test, self.blocked, active, active_tensors)
            self.conditions[id(current)] = condition
            if condition is None:
                self.pending.extend(left)
                self.pending.extend(right)
                return
            self.pending.extend(left if condition else right)
            if self.owner._scan_condition(current.test, self.blocked, {}, {}) == condition:
                return
            inactive = right if condition else left
            awakened = False

            def wake() -> None:
                nonlocal awakened
                if not awakened:
                    awakened = True
                    self.conditions[id(current)] = None
                    self.pending.extend(inactive)

            for name in active:
                self.waiting.setdefault(name, []).append(wake)
            for name in active_tensors:
                self.watch(tensor_facts[name], wake)

        actions.append(select)
        if falls_through:
            return continuation
        if constant is not None:
            return then_exit if constant else else_exit
        if then_exit is else_exit is _ScanExit.RETURN:
            return _ScanExit.RETURN
        return (
            _ScanExit.BREAK
            if then_exit in (_ScanExit.RETURN, _ScanExit.BREAK)
            and else_exit in (_ScanExit.RETURN, _ScanExit.BREAK)
            else _ScanExit.LOOP
        )

    def loop(self, current: ast.For | ast.While, actions: list[Callable[[], None]]) -> None:
        if _statically_empty_loop(current):
            if isinstance(current, ast.For):
                self.plan(current.iter, actions)
            self.statements(self.owner._empty_loop_assignments(current), actions)
            self.statements(current.orelse, actions)
            return
        scoped: set[str] = set()
        mark = len(self.fact_history)
        if isinstance(current, ast.For):
            self.plan(current.iter, actions)
            scoped = (
                self.owner._for_scoped_names(current) - self.owner._loop_yield_targets(current.body)
            ) | self.owner._unpublished_shape_names(current)
            for name in scoped:
                self.private[name] = self.private.get(name, 0) + 1
            self.plan(current.target, actions)
        else:
            self.plan(current.test, actions)
        body_actions: list[Callable[[], None]] = []
        self.loop_depth += 1
        body_exit = self.statements(current.body, body_actions)
        self.loop_depth -= 1
        if body_exit not in (_ScanExit.RETURN, _ScanExit.BREAK):
            actions.extend(body_actions)
        for name in scoped:
            self.private[name] -= 1
        self.restore(mark)
        self.statements(current.orelse, actions)
        self.restore(mark)

    def invariant_shape_targets(self, node: ast.Assign) -> set[str]:
        """Recognize unchanged dimensions using facts available at this statement."""
        source = node.value
        index = None
        if isinstance(source, ast.Subscript):
            try:
                index = ast.literal_eval(source.slice)
            except (TypeError, ValueError, SyntaxError):
                return set()
            source = source.value
        if not (
            isinstance(source, ast.Attribute)
            and source.attr == "shape"
            and isinstance(source.value, ast.Name)
        ):
            return set()
        fact = self.tensor_fact(source.value.id)
        if fact is None:
            return set()
        shape = fact.shape
        target = node.targets[0]
        if (
            len(node.targets) == 1
            and index is None
            and isinstance(target, (ast.Tuple, ast.List))
            and len(target.elts) == len(shape)
        ):
            pairs = zip(target.elts, shape, strict=True)
        elif (
            type(index) is int
            and all(isinstance(item, ast.Name) for item in node.targets)
            and -len(shape) <= index < len(shape)
        ):
            pairs = iter((item, shape[index]) for item in node.targets)
        else:
            return set()
        return {
            target.id
            for target, dim in pairs
            if isinstance(target, ast.Name)
            and isinstance(dim, int)
            and self.owner._active_shape_fold(target.id) == dim
        }

    def assignment(self, current: ast.Assign, actions: list[Callable[[], None]]) -> None:
        invariant = self.invariant_shape_targets(current)
        source = current.value
        if isinstance(source, ast.Subscript):
            source = source.value
        tensor = (
            source.value.id
            if isinstance(source, ast.Attribute) and isinstance(source.value, ast.Name)
            else None
        )
        if tensor is not None and (not self.private.get(tensor, 0)):
            self.plan(current.value, actions)
            for target in current.targets:
                for item in ast.walk(target):
                    if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store):
                        self.store(
                            item.id, self.tensor_fact(tensor) if item.id in invariant else None, actions
                        )
                        self.remember(item.id, None)
            return
        self.plan(current.value, actions)
        for target in current.targets:
            self.alias_target(target, current.value, actions)

    def scope(
        self, current: ast.With, actions: list[Callable[[], None]]
    ) -> list[Callable[[], None]] | _ScanExit:
        if "simt_scope" in _with_scope_names(current):
            if self.include_with_captures:
                for item in current.items:
                    self.plan(item, actions)
            return actions
        for item in current.items:
            self.plan(item, actions)
        return self.statements(current.body, actions)

    def comprehension(
        self,
        current: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp,
        actions: list[Callable[[], None]],
    ) -> None:
        """Iteration targets are private; each iterable precedes its own binding."""
        private: list[str] = []
        try:
            for generator in current.generators:
                self.plan(generator.iter, actions)
                for name in self.owner._names_by_ctx(generator.target, ast.Store):
                    self.private[name] = self.private.get(name, 0) + 1
                    private.append(name)
                self.plan(generator.target, actions)
                for condition in generator.ifs:
                    self.plan(condition, actions)
            if isinstance(current, ast.DictComp):
                self.plan(current.key, actions)
                self.plan(current.value, actions)
            else:
                self.plan(current.elt, actions)
        finally:
            for name in private:
                self.private[name] -= 1

    def plan(
        self, current: ast.AST, actions: list[Callable[[], None]]
    ) -> list[Callable[[], None]] | _ScanExit:
        if isinstance(current, ast.Name):
            if isinstance(current.ctx, ast.Store):
                self.store(current.id, None, actions)
                self.remember(current.id, None)
            return actions
        if isinstance(current, ast.Module):
            return self.statements(current.body, actions)
        if isinstance(current, ast.If):
            self.plan(current.test, actions)
            return self.branch(current, actions)
        if isinstance(current, (ast.For, ast.While)):
            self.loop(current, actions)
            return actions
        if isinstance(current, ast.With):
            return self.scope(current, actions)
        if isinstance(current, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            self.comprehension(current, actions)
            return actions
        if isinstance(current, ast.withitem) and (not self.include_with_captures):
            self.plan(current.context_expr, actions)
            return actions
        if self.invariant_shapes and isinstance(current, ast.Assign):
            self.assignment(current, actions)
            return actions
        if self.invariant_shapes and isinstance(current, ast.AnnAssign) and (current.value is not None):
            self.plan(current.annotation, actions)
            if _shape_index_annotation(current.annotation):
                self.assignment(ast.Assign(targets=[current.target], value=current.value), actions)
            else:
                self.plan(current.value, actions)
                self.alias_target(current.target, current.value, actions)
            return actions
        for child in ast.iter_child_nodes(current):
            self.plan(child, actions)
        if isinstance(current, ast.Return):
            return _ScanExit.RETURN
        if isinstance(current, ast.Break) and self.loop_depth == self.break_depth:
            # This path cannot reach another iteration of the analyzed loop.
            # Nested-loop breaks still reach the enclosing loop's backedge.
            return _ScanExit.BREAK
        return _ScanExit.LOOP if isinstance(current, (ast.Break, ast.Continue)) else actions

    def run(self) -> set[str]:
        if self.plan(self.node, self.pending) in (_ScanExit.RETURN, _ScanExit.BREAK):
            self.pending.clear()
        while self.pending:
            self.pending.pop()()
        return self.written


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
        scalar_params: set[str] | Mapping[str, DataType] | None = None,
    ) -> None:
        super().__init__()
        self._meta = dict(tensor_meta)
        self._constexpr = dict(constexpr_values or {})
        # Types belong to the original emitted parameter names. A later alpha
        # rebind must not invalidate earlier reads or inherit the old type.
        self._scalar_types = dict(scalar_params) if isinstance(scalar_params, Mapping) else {}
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
        # Reverse map: generated alias → original user variable name.
        # Used to rewrite error messages so users see their original names.
        self._alias_to_original: dict[str, str] = {}
        # Tracks each binding's owning depth: its first store, or the enclosing
        # scope publishing a branch result or loop carry. Nested stores update
        # that binding; stores at or outside its depth start a new lifetime.
        # Alias allocation remains monotonic across these lifetime changes.
        self._assign_depth: dict[str, int] = {}
        self._scope_depth: int = 0
        self._loop_scope_depth: int = 0
        self._loop_carried_depths: dict[str, int] = {}
        self._loop_meta_invalidations: list[tuple[int, set[str]]] = []
        self._graph_captures: dict[str, str] | None = None
        self.graph_rebinds: dict[str, str | int] = {}
        self.has_scope_capture = False
        self._simt_depth: int = 0
        self._simt_runtime_names: set[str] = set()
        self._while_runtime_names: set[str] = set()
        self._branch_merges: dict[str, _BindingMerge] = {}
        self._loop_controls: list[list[tuple[ast.Break | ast.Continue, _Bindings]]] = []
        self._binding_prefixes: dict[int, list[ast.stmt]] = {}
        self._body_visit_depth = 0
        self._unpack_counter = 0
        self._comprehension_names: dict[str, int] = {}
        # Alias allocation is monotonic across path-state restores.
        self._next_alias: dict[str, int] = {}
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

    @property
    def _scalar_names(self) -> set[str]:
        return self._scalar_types.keys() - self._var_renames.keys() - self._branch_merges.keys()

    def _bindings(self) -> _Bindings:
        return _Bindings(
            self._meta.copy(),
            self._shape_inlined.copy(),
            self._assign_count.copy(),
            self._assign_depth.copy(),
            self._var_renames.copy(),
            self._branch_merges.copy(),
        )

    def _restore_path(self, state: _Bindings) -> None:
        self._meta = state.meta.copy()
        self._shape_inlined = state.shapes.copy()
        self._assign_count = state.counts.copy()
        self._assign_depth = state.depths.copy()
        self._var_renames = state.renames.copy()
        self._branch_merges = state.merges.copy()

    def _allocate_alias(self, var_name: str) -> str:
        count = max(self._assign_count[var_name], self._next_alias.get(var_name, 1))
        new_name = f"{var_name}_v{count}"
        while new_name in self._used_names:
            count += 1
            new_name = f"{var_name}_v{count}"
        self._assign_count[var_name] = count + 1
        self._next_alias[var_name] = count + 1
        self._alias_to_original[new_name] = var_name
        self._used_names.add(new_name)
        return new_name

    def _materialize_merge(self, name: str, merge: _BindingMerge) -> str:
        if merge.alias is None:
            paths = [
                (
                    body,
                    ast.Name(id=self._materialize_merge(name, value), ctx=ast.Load())
                    if isinstance(value, _BindingMerge)
                    else value,
                )
                for body, value in merge.paths
            ]
            merge.alias = merge.target_alias or self._allocate_alias(name)
            for body, value in paths:
                if not isinstance(value, ast.Name) or value.id != merge.alias:
                    self._append_binding(body, merge.alias, value)
        self._record_tensor_meta(merge.alias, merge.meta)
        return merge.alias

    @classmethod
    def _append_binding(cls, body: list[ast.stmt], alias: str, value: ast.expr) -> None:
        # Runtime scopes and split regions are transparent to the enclosing
        # construct's yield, matching ControlFlowParser.iter_yield_assignments.
        while body and (
            isinstance(body[-1], ast.With)
            and _with_scope_names(body[-1]) & {"scope", "manual_scope"}
            or isinstance(body[-1], ast.For)
            and cls._is_attribute_call(body[-1].iter, "split_aiv")
        ):
            body = body[-1].body
        assign = ast.Assign(targets=[ast.Name(id=alias, ctx=ast.Store())], value=value)
        anchor = body[-1] if body else ast.Pass(lineno=0, col_offset=0)
        ast.fix_missing_locations(ast.copy_location(assign, anchor))
        terminates = isinstance(anchor, (ast.Return, ast.Break, ast.Continue)) or (
            isinstance(anchor, (ast.Assign, ast.AnnAssign, ast.Expr))
            and cls._is_attribute_call(anchor.value, "yield_")
        )
        index = len(body) - int(terminates)
        body.insert(index, assign)

    def _read_binding(self, name: str) -> str:
        if name in self._branch_merges:
            merge = self._branch_merges.pop(name)
            alias = self._materialize_merge(name, merge)
            if alias == name and merge.meta is not None:
                self._var_renames.pop(name, None)
            else:
                self._var_renames[name] = alias
        return self._var_renames.get(name, name)

    def _rebind(self, var_name: str) -> str:
        """Generate a fresh name for a rebinding of ``var_name``.

        Returns the new name and updates ``_var_renames`` so subsequent reads
        of ``var_name`` resolve to the new alias.  Skips candidate names that
        are already used by the user to avoid collisions.
        """
        self._branch_merges.pop(var_name, None)
        new_name = self._allocate_alias(var_name)
        if self._graph_captures is not None:
            folded = self._active_shape_fold(var_name)
            previous = self._var_renames.get(var_name, var_name)
            self.graph_rebinds[new_name] = previous if folded is None else folded
        self._var_renames[var_name] = new_name
        return new_name

    @property
    def rename_map(self) -> dict[str, str]:
        """Return mapping from generated alias → original user variable name."""
        return dict(self._alias_to_original)

    def _known_tensor_name(self, name: str) -> str | None:
        """Resolve known metadata without falling back to a rebound parameter."""
        if self._comprehension_names.get(name, 0):
            return None
        current = self._read_binding(name)
        if current == name and name in self._var_renames:
            return None
        return current if current in self._meta else None

    def _record_tensor_meta(self, name: str, meta: TensorMeta | None, *, reuses_name: bool = False) -> None:
        """Keep metadata per emitted SSA name; invalidate conflicting scoped writes."""
        if reuses_name and self._loop_meta_invalidations:
            depth, invalidated = self._loop_meta_invalidations[-1]
            original = self._alias_to_original.get(name, name)
            if self._assign_depth.get(original, depth) < depth and (
                meta is None or meta != self._meta.get(name) or self._var_renames.get(name) == name
            ):
                # A body store may establish facts for later body reads, but
                # cannot establish them for skipped iterations or break exits.
                invalidated.add(name)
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
        if name in self._assign_count and name not in self._var_renames and name not in self._branch_merges:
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
        # Only writes nested within an owning scope can update its binding.
        # A store after leaving a branch starts a new lifetime as well.
        # Recorded Graph stores retain the identity written by device bodies;
        # the capture machinery restores that tensor beneath local TaskIds.
        # A folded name has no IR binding for the Graph body to assign to.
        return (
            self._scope_depth == self._assign_depth[name]
            or (self._scope_depth < self._assign_depth[name] and self._graph_captures is None)
            or (name in self._branch_merges and self._assign_depth[name] >= self._loop_scope_depth)
            or (
                self._graph_captures is not None
                and (self._active_shape_fold(name) is not None or self._is_folded_graph_capture(name))
            )
        )

    def _bind_assign_name(self, target: ast.Name, value_meta: TensorMeta | None) -> ast.Name:
        """Bind a store using the current scope's alpha-renaming policy."""
        name = target.id
        if name not in self._assign_count:
            self._record_first_assign(name)
            self._record_tensor_meta(name, value_meta)
            self._shape_inlined.pop(name, None)
            return target
        if self._needs_alpha_rename(name):
            if name in self._branch_merges:
                # A pure overwrite starts a fresh binding at this store's
                # actual depth, including stores nested inside a loop branch.
                self._assign_depth[name] = self._scope_depth
            alias = self._rebind(name)
            self._record_tensor_meta(alias, value_meta)
        else:
            # Scoped writes update the current loop- or branch-carried name.
            alias = self._read_binding(name)
            self._record_tensor_meta(alias, value_meta, reuses_name=True)
        self._shape_inlined.pop(name, None)
        return ast.copy_location(ast.Name(id=alias, ctx=ast.Store()), target)

    def _visit_simple_assign(self, node: ast.Assign) -> ast.stmt:
        """Handle a single-target name assignment with alpha-renaming support."""
        target = cast(ast.Name, node.targets[0])
        source = self._known_tensor_name(node.value.id) if isinstance(node.value, ast.Name) else None
        value_meta = self._meta.get(source) if source is not None else None
        node.value = self.visit(node.value)
        node.targets[0] = self._bind_assign_name(target, value_meta)
        return node

    def _bind_unpack_target(
        self, target: ast.expr, value: ast.expr | None, incoming_meta: Mapping[str, TensorMeta]
    ) -> ast.expr:
        if isinstance(target, ast.Name):
            if self._preserves_shape_leaf(target, value):
                return ast.copy_location(ast.Name(id=self._new_unpack_name(), ctx=ast.Store()), target)
            meta = incoming_meta.get(value.id) if isinstance(value, ast.Name) else None
            return self._bind_assign_name(target, meta)
        if isinstance(target, (ast.Tuple, ast.List)):
            values = (
                value.elts
                if isinstance(value, (ast.Tuple, ast.List))
                and len(value.elts) == len(target.elts)
                and not any(isinstance(elt, ast.Starred) for elt in target.elts)
                else None
            )
            target.elts = [
                self._bind_unpack_target(item, values[index] if values is not None else None, incoming_meta)
                for index, item in enumerate(target.elts)
            ]
            return target
        if isinstance(target, ast.Starred):
            target.value = self._bind_unpack_target(target.value, None, incoming_meta)
            return target
        return cast("ast.expr", self.generic_visit(target))

    def _unpack_metadata(self, value: ast.expr) -> dict[str, TensorMeta]:
        """Snapshot known RHS leaves before any unpacked target can overwrite them."""
        # Metadata includes historical aliases. Scanning that growing table on
        # every assignment makes repeated swaps quadratic. Only literal
        # sequence leaves can supply metadata; a call's operands do not describe
        # its results. The RHS already contains resolved names, so do not apply
        # the renamer a second time here.
        incoming: dict[str, TensorMeta] = {}
        pending = [value]
        while pending:
            leaf = pending.pop()
            if isinstance(leaf, (ast.Tuple, ast.List)):
                pending.extend(leaf.elts)
            elif isinstance(leaf, ast.Name) and self._var_renames.get(leaf.id) != leaf.id:
                if (meta := self._meta.get(leaf.id)) is not None:
                    incoming[leaf.id] = meta
        return incoming

    def _preserves_shape_leaf(self, target: ast.Name, value: ast.expr | None) -> bool:
        """An unchanged folded leaf needs no runtime target update."""
        return (
            isinstance(value, ast.Constant)
            and type(value.value) is int
            and self._active_shape_fold(target.id) == value.value
            and not self._needs_runtime_shape_write(target.id)
        )

    def _new_unpack_name(self) -> str:
        while (name := f"_jit_unpack_{self._unpack_counter}") in self._used_names:
            self._unpack_counter += 1
        self._unpack_counter += 1
        self._used_names.add(name)
        return name

    def _normalize_unpack(self, node: ast.Assign) -> list[ast.stmt]:
        """Extract nested values once, then publish leaves in target order."""
        target = cast("ast.Tuple | ast.List", node.targets[0])
        if isinstance(node.value, ast.Call) and submit_target(node.value) is not None:
            # Submit's nested target encodes result arity for the parser.
            # Its RHS is already evaluated before any leaf is rebound.
            node.value = self.visit(node.value)
            node.targets[0] = self._bind_unpack_target(target, None, {})
            return [node]
        yield_call = node.value if self._is_attribute_call(node.value, "yield_") else None
        rhs = (
            ast.copy_location(ast.Tuple(elts=cast(ast.Call, yield_call).args, ctx=ast.Load()), node.value)
            if yield_call is not None
            else node.value
        )

        def normalize_rhs(pattern: ast.expr, value: ast.expr) -> ast.expr:
            if isinstance(pattern, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)):
                elements = value.elts
                if len(pattern.elts) == len(elements):
                    elements = [normalize_rhs(item, rhs) for item, rhs in zip(pattern.elts, elements)]
                return ast.copy_location(ast.Tuple(elts=elements, ctx=ast.Load()), value)
            return value

        value = self.visit(normalize_rhs(target, rhs))
        incoming = self._unpack_metadata(value)
        extracts: list[ast.stmt] = []
        leaves: list[tuple[ast.Name, ast.Name, TensorMeta | None, ast.expr | None]] = []

        def extract(pattern: ast.Tuple | ast.List, rhs: ast.expr, hint: ast.expr | None) -> None:
            temporaries: list[ast.Name] = []
            for item in pattern.elts:
                name = self._new_unpack_name()
                temporaries.append(ast.copy_location(ast.Name(id=name, ctx=ast.Store()), item))
            flat_target: ast.expr = ast.Tuple(elts=list[ast.expr](temporaries), ctx=ast.Store())
            extracts.append(ast.copy_location(ast.Assign(targets=[flat_target], value=rhs), node))
            hints = hint.elts if isinstance(hint, (ast.Tuple, ast.List)) else []
            for index, (item, temporary) in enumerate(zip(pattern.elts, temporaries)):
                read = ast.copy_location(ast.Name(id=temporary.id, ctx=ast.Load()), item)
                child = hints[index] if index < len(hints) else None
                if isinstance(item, (ast.Tuple, ast.List)):
                    extract(item, read, child)
                else:
                    assert isinstance(item, ast.Name)
                    meta = incoming.get(child.id) if isinstance(child, ast.Name) else None
                    leaves.append((item, read, meta, child))

        extract(target, value, value)
        bound_leaves: list[ast.expr] = []
        leaf_values: list[ast.expr] = []
        for leaf, rhs, meta, hint in leaves:
            if yield_call is None and self._preserves_shape_leaf(leaf, hint):
                continue
            bound = self._bind_assign_name(leaf, meta)
            if yield_call is None:
                extracts.append(ast.copy_location(ast.Assign(targets=[bound], value=rhs), node))
            else:
                bound_leaves.append(bound)
                leaf_values.append(rhs)
        if yield_call is not None:
            call = cast(ast.Call, yield_call)
            call.args = leaf_values
            flat = ast.Tuple(elts=bound_leaves, ctx=ast.Store())
            extracts.append(ast.copy_location(ast.Assign(targets=[flat], value=call), node))
        return [ast.fix_missing_locations(stmt) for stmt in extracts]

    def _visit_chained_assign(self, node: ast.Assign) -> list[ast.stmt]:
        """Evaluate a chain's RHS once before rebinding and copying to its targets."""
        dim = self._static_shape_copy(node.value)
        if dim is not None:
            node.targets = [
                target
                for target in node.targets
                if self._active_shape_fold(cast(ast.Name, target).id) != dim
                or self._needs_runtime_shape_write(cast(ast.Name, target).id)
            ]
            if not node.targets:
                return []
            node.value = ast.copy_location(ast.Constant(value=dim), node.value)
        first_name = cast(ast.Name, node.targets[0]).id
        value = node.value
        assignments: list[ast.stmt] = []
        for target in node.targets:
            assignment = ast.copy_location(ast.Assign(targets=[target], value=value), node)
            assignments.append(self._visit_simple_assign(assignment))
            value = ast.copy_location(ast.Name(id=first_name, ctx=ast.Load()), node.value)
        return assignments

    def _static_shape_copy(self, value: ast.expr) -> int | None:
        if not (
            isinstance(value, ast.Subscript)
            and isinstance(value.value, ast.Attribute)
            and value.value.attr == "shape"
            and isinstance(value.value.value, ast.Name)
        ):
            return None
        try:
            index = ast.literal_eval(value.slice)
        except (ValueError, TypeError):
            return None
        if not isinstance(index, int):
            return None
        name = value.value.value.id
        if self._comprehension_names.get(name, 0):
            return None
        if name in self._branch_merges:
            shape = self._branch_merges[name].static_shape
        else:
            if self._var_renames.get(name) == name:
                return None
            meta = self._meta.get(self._var_renames.get(name, name))
            shape = meta.shape if meta is not None else None
        if shape is None:
            return None
        if -len(shape) <= index < len(shape) and isinstance(dim := shape[index], int):
            return dim
        return None

    def _inline_shape_assignment(self, name: str, dim: int) -> bool:
        """Fold a scalar shape store only when it has no runtime binding to update."""
        if (name in self._var_renames and not self._is_folded_graph_capture(name)) or (
            self._needs_runtime_shape_write(name)
        ):
            return False
        self._branch_merges.pop(name, None)
        self._var_renames.pop(name, None)
        self._shape_inlined[name] = dim
        self._record_first_assign(name)
        return True

    def _unpack_pending_shape(
        self, node: ast.Assign, targets: list[ast.Name], merge: _BindingMerge
    ) -> list[ast.stmt]:
        """Project dimensions into fresh scalars, then update targets in statement order."""
        assert merge.static_shape is not None
        projected: dict[tuple[int, int], _BindingMerge] = {}

        def project(value: ast.expr | _BindingMerge, axis: int) -> ast.expr | _BindingMerge:
            if isinstance(value, ast.expr):
                # Tensor paths contain names; the parser resolves each dim
                # against that arm's tensor type, before the scalar join.
                assert isinstance(value, ast.Name)
                return self._dyn_dim_expr(value.id, axis)
            key = (id(value), axis)
            if key not in projected:
                projected[key] = _BindingMerge([], None, target_alias=self._new_unpack_name())
                projected[key].paths = [(body, project(item, axis)) for body, item in value.paths]
            return projected[key]

        # Snapshot every RHS component before a target can shadow its source.
        dimensions = [
            ast.Constant(value=dim) if dim is not None else project(merge, axis)
            for axis, dim in enumerate(merge.static_shape)
        ]
        statements: list[ast.stmt] = []
        for target, value in zip(targets, dimensions, strict=True):
            name = target.id
            if isinstance(value, _BindingMerge):
                value = ast.Name(id=self._materialize_merge(name, value), ctx=ast.Load())
            if isinstance(value, ast.Constant) and self._inline_shape_assignment(
                name, cast(int, value.value)
            ):
                continue
            else:
                assignment = ast.copy_location(ast.Assign(targets=[target], value=value), node)
                statements.append(self._visit_simple_assign(assignment))
        return statements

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

    def _shape_tuple_node(self, param_name: str) -> ast.Tuple:
        meta = self._meta[param_name]
        elts = [self._shape_dim_node(param_name, i) for i in range(len(meta.shape))]
        return ast.Tuple(elts=elts, ctx=ast.Load())

    def _shape_dim_node(self, param_name: str, dim_idx: int) -> ast.expr:
        d = self._meta[param_name].shape[dim_idx]
        if isinstance(d, DynDim):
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
        return (
            name in self._while_runtime_names
            or (self._simt_depth > 0 and name in self._simt_runtime_names)
            or (
                self._assign_depth.get(name, self._loop_scope_depth) < self._loop_scope_depth
                and self._active_shape_fold(name) is None
            )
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
                    self._dyn_dim_expr(param_name, i) if isinstance(dim, DynDim) else ast.Constant(value=dim)
                )
                assignment = ast.Assign(
                    targets=[tgt], value=value, lineno=node.lineno, col_offset=node.col_offset
                )
                stmts.append(self._visit_simple_assign(assignment))
            elif isinstance(dim, DynDim):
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
                self._branch_merges.pop(tgt.id, None)
                self._record_first_assign(tgt.id)
                if self._is_folded_graph_capture(tgt.id):
                    self._var_renames.pop(tgt.id)
                self._shape_inlined[tgt.id] = dim
        return stmts

    def _try_shape_unpack(self, node: ast.Assign) -> list[ast.stmt] | None:
        """Expand supported shape unpacking, or leave other assignments to the caller."""
        if not (
            len(node.targets) == 1
            and isinstance(node.targets[0], (ast.Tuple, ast.List))
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "shape"
            and isinstance(node.value.value, ast.Name)
        ):
            return None
        target_names = node.targets[0].elts
        pending = self._branch_merges.get(node.value.value.id)
        if (
            pending is not None
            and pending.static_shape is not None
            and len(target_names) == len(pending.static_shape)
            and all(isinstance(target, ast.Name) for target in target_names)
        ):
            return self._unpack_pending_shape(node, cast(list[ast.Name], target_names), pending)
        if (param_name := self._known_tensor_name(node.value.value.id)) is not None:
            if len(target_names) == len(self._meta[param_name].shape):
                return self._expand_shape_unpacking(node, param_name, target_names)
        return None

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
        if (expanded := self._try_shape_unpack(node)) is not None:
            return expanded or None

        # Case 3: K = a.shape[1]  →  inline static dim, suppress assignment
        if (
            len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and (dim := self._static_shape_copy(node.value)) is not None
            and self._inline_shape_assignment(node.targets[0].id, dim)
        ):
            return None

        # Default: visit the RHS first (applies existing renames to operands),
        # then handle rebinding rename on the LHS.
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            return self._visit_simple_assign(node)

        if len(node.targets) == 1 and isinstance(node.targets[0], (ast.Tuple, ast.List)):
            target = node.targets[0]
            if (
                isinstance(target, ast.List)
                or any(isinstance(item, (ast.Tuple, ast.List)) for item in target.elts)
            ) and all(
                isinstance(item, (ast.Name, ast.Tuple, ast.List, ast.Store)) for item in ast.walk(target)
            ):
                return self._normalize_unpack(node)
            if isinstance(node.value, ast.List):
                node.value = ast.copy_location(ast.Tuple(elts=node.value.elts, ctx=ast.Load()), node.value)
            # Resolve the full RHS before rebinding any of its destinations.
            node.value = self.visit(node.value)
            incoming_meta = self._unpack_metadata(node.value)
            node.targets[0] = self._bind_unpack_target(node.targets[0], node.value, incoming_meta)
            return node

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
        if _shape_index_annotation(node.annotation):
            dim = self._static_shape_copy(node.value)
            if (
                dim is not None
                and self._active_shape_fold(node.target.id) == dim
                and not self._needs_runtime_shape_write(node.target.id)
            ):
                return None
        source = self._known_tensor_name(node.value.id) if isinstance(node.value, ast.Name) else None
        value_meta = self._meta.get(source) if source is not None else None
        node.value = self.visit(node.value)
        # Inline shape constants in the local annotation too (e.g. a body-level
        # ``x: pl.Tile[[1, W_PAD], pl.FP32]`` where ``W_PAD`` is a module-level
        # int). Without this the un-inlined name leaks into the generated source
        # and the parser rejects it ("Unknown shape variable: W_PAD").
        node.annotation = self.visit(node.annotation)
        node.target = self._bind_assign_name(node.target, value_meta)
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
        if self._comprehension_names.get(node.id, 0):
            return node
        if isinstance(node.ctx, ast.Load):
            self._read_binding(node.id)
            # Check active renames first — a rebinding supersedes any earlier inlining.
            if node.id in self._var_renames:
                return ast.Name(id=self._var_renames[node.id], ctx=ast.Load())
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

    def _visit_comprehension(
        self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp
    ) -> ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp:
        """Visit each iterable before binding its private iteration targets."""
        private: list[str] = []
        try:
            for generator in node.generators:
                generator.iter = self.visit(generator.iter)
                for name in self._names_by_ctx(generator.target, ast.Store):
                    self._comprehension_names[name] = self._comprehension_names.get(name, 0) + 1
                    private.append(name)
                generator.ifs = [self.visit(condition) for condition in generator.ifs]
            if isinstance(node, ast.DictComp):
                node.key = self.visit(node.key)
                node.value = self.visit(node.value)
            else:
                node.elt = self.visit(node.elt)
            return node
        finally:
            for name in private:
                self._comprehension_names[name] -= 1

    visit_ListComp = _visit_comprehension
    visit_SetComp = _visit_comprehension
    visit_DictComp = _visit_comprehension
    visit_GeneratorExp = _visit_comprehension

    def visit_Attribute(self, node: ast.Attribute) -> ast.expr:
        """Replace a.shape → tuple and a.dtype → pl.XXX."""
        if isinstance(node.value, ast.Name) and self._comprehension_names.get(node.value.id, 0):
            return cast("ast.expr", self.generic_visit(node))
        reference = values.math_constant_reference(node)
        if reference is not None and reference.split(".", 1)[0] not in self._used_names:
            folded = values.fold_free_name(reference, self._py_globals, node)
            if folded is not None:
                return folded
        if (
            isinstance(node.value, ast.Name)
            and (pending := self._branch_merges.get(node.value.id)) is not None
        ):
            if node.attr == "dtype" and pending.dtype is not None:
                return ast.copy_location(ast.parse(values.dtype_str(pending.dtype), mode="eval").body, node)
            if (
                node.attr == "shape"
                and pending.static_shape is not None
                and all(dim is not None for dim in pending.static_shape)
            ):
                return ast.copy_location(
                    ast.Tuple(elts=[ast.Constant(value=dim) for dim in pending.static_shape], ctx=ast.Load()),
                    node,
                )
        if (
            isinstance(node.value, ast.Name)
            and (param_name := self._known_tensor_name(node.value.id)) is not None
        ):
            if node.attr == "shape":
                return self._shape_tuple_node(param_name)
            if node.attr == "dtype":
                return ast.copy_location(
                    ast.parse(values.dtype_str(self._meta[param_name].dtype), mode="eval").body, node
                )
        return cast("ast.expr", self.generic_visit(node))

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        """Replace a.shape[i] → integer constant."""
        if (
            isinstance(node.value, ast.Attribute)
            and isinstance(node.value.value, ast.Name)
            and self._comprehension_names.get(node.value.value.id, 0)
        ):
            return cast("ast.expr", self.generic_visit(node))
        if (dim := self._static_shape_copy(node)) is not None:
            return ast.copy_location(ast.Constant(value=dim), node)
        if (
            isinstance(node.value, ast.Attribute)
            and node.value.attr == "shape"
            and isinstance(node.value.value, ast.Name)
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, int)
        ):
            name = node.value.value.id
            if (param_name := self._known_tensor_name(name)) is not None:
                return self._shape_dim_node(param_name, node.slice.value)
            if name in self._meta:
                # A rebound tensor can have unknown metadata while its original
                # parameter still has an entry. Query the current runtime value.
                return self._dyn_dim_expr(self._var_renames.get(name, name), node.slice.value)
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

    def transform_body(self, statements: list[ast.stmt]) -> list[ast.stmt]:
        """Transform the complete function and publish deferred control-flow bindings."""
        return self._visit_scoped_body(statements)

    def _visit_scoped_body(self, statements: list[ast.stmt]) -> list[ast.stmt]:
        """Visit statements within a nested scope, flattening lists and dropping None."""
        result: list[ast.stmt] = []
        self._body_visit_depth += 1
        try:
            for stmt in statements:
                visited = self.visit(stmt)
                if visited is None:
                    pass
                elif isinstance(visited, list):
                    result.extend(cast("list[ast.stmt]", visited))
                else:
                    result.append(visited)
                if not self._falls_through(result):
                    break
        finally:
            self._body_visit_depth -= 1
        if not self._body_visit_depth and self._binding_prefixes:
            prefixes, self._binding_prefixes = self._binding_prefixes, {}

            class Publish(ast.NodeTransformer):
                def visit(self, node: ast.AST) -> Any:
                    rewritten = super().visit(node)
                    if isinstance(node, ast.stmt) and (prefix := prefixes.get(id(node))):
                        for statement in prefix:
                            for child in ast.walk(statement):
                                if isinstance(child, (ast.expr, ast.stmt)) and child.lineno <= 0:
                                    ast.copy_location(child, node)
                        return [*prefix, rewritten]
                    return rewritten

            result = Publish().visit(ast.Module(body=result, type_ignores=[])).body
        return result or [ast.Pass()]

    def visit_Break(self, node: ast.Break) -> ast.Break:
        if self._loop_controls:
            self._loop_controls[-1].append((node, self._bindings()))
        return node

    def visit_Continue(self, node: ast.Continue) -> ast.Continue:
        if self._loop_controls:
            self._loop_controls[-1].append((node, self._bindings()))
        return node

    @classmethod
    def _has_control_exit(cls, statements: list[ast.stmt], *, include_returns: bool = True) -> bool:
        for stmt in statements:
            if isinstance(stmt, (ast.Break, ast.Continue)) or (
                include_returns and isinstance(stmt, ast.Return)
            ):
                return True
            if isinstance(stmt, ast.If) and (
                cls._has_control_exit(stmt.body, include_returns=include_returns)
                or cls._has_control_exit(stmt.orelse, include_returns=include_returns)
            ):
                return True
            if isinstance(stmt, ast.With) and cls._has_control_exit(
                stmt.body, include_returns=include_returns
            ):
                return True
        return False

    @contextmanager
    def _loop_carried_bindings(self, node: ast.For | ast.While) -> Iterator[None]:
        """Keep only bindings read before a definite write on each iteration."""
        exposed: set[str] = set()
        body = [ast.Expr(value=node.test), *node.body] if isinstance(node, ast.While) else node.body
        self._collect_upward_exposed(
            body, set(), exposed, may_skip_loops=True, conditions=self._loop_condition_values(body)
        )
        previous = self._loop_carried_depths
        self._loop_carried_depths = {
            **dict.fromkeys(exposed, self._loop_scope_depth - 1),
            **previous,
        }
        try:
            yield
        finally:
            self._loop_carried_depths = previous

    @contextmanager
    def _loop_binding_exits(
        self,
        node: ast.For | ast.While,
        *,
        entry: _Bindings | None = None,
        zero_trip_names: set[str] | frozenset[str] = frozenset(),
        local_names: set[str] | frozenset[str] = frozenset(),
    ) -> Iterator[None]:
        if not self._has_control_exit(node.body) and not zero_trip_names:
            yield
            return
        entry = self._bindings() if entry is None else entry
        controls: list[tuple[ast.Break | ast.Continue, _Bindings]] = []
        self._loop_controls.append(controls)
        try:
            yield
        finally:
            self._loop_controls.pop()
        if not controls:
            if not self._falls_through(node.body):
                self._restore_path(entry)
                return
            if not zero_trip_names:
                return
        normal = self._bindings()
        states = [state for _, state in controls] + ([normal] if self._falls_through(node.body) else [])
        self._refresh_backedge_metadata(entry, states)
        self._publish_continue_bindings(node.body, controls, entry, local_names)
        paths = (
            []
            if _literal_loop_has_iterations(node) is True
            else [(self._binding_prefixes.setdefault(id(node), []), entry)]
        )
        paths.extend((self._binding_prefixes.setdefault(id(stmt), []), state) for stmt, state in controls)
        if self._falls_through(node.body):
            paths.append((node.body, normal))
        # Fresh stores need no incoming value inside the body. A later read
        # still needs the predecessor when the loop ran zero times.
        names = set[str]().union(*(state.counts for _, state in paths)) if controls else zero_trip_names
        names = names - local_names
        for name in names:
            owners = [(body, state) for body, state in paths if name in state.counts]
            values = [(body, state.value(name)) for body, state in owners]
            metadata = [state.metadata(name) for _, state in owners]
            dtypes = [state.dtype(name) for _, state in owners]
            first = values[0][1]
            if (
                all(
                    value is first
                    or (
                        isinstance(value, ast.expr)
                        and isinstance(first, ast.expr)
                        and ast.dump(value) == ast.dump(first)
                    )
                    for _, value in values
                )
                and name in normal.counts
                and all(meta == normal.metadata(name) for meta in metadata)
                # Publish overwrites through an enclosing binding even when
                # a nonempty loop has only one exit value.
                and name not in zero_trip_names
            ):
                continue
            self._assign_count[name] = max(state.counts[name] for _, state in owners)
            self._assign_depth[name] = (
                self._scope_depth
                if name in zero_trip_names
                else min(self._scope_depth - 1, *(state.depths[name] for _, state in owners))
            )
            self._branch_merges[name] = _BindingMerge(
                values,
                metadata[0] if all(meta == metadata[0] for meta in metadata) else None,
                target_alias=entry.renames.get(name, name),
                entry_alias=entry.declared_alias(name),
                static_shape=_common_static_shape([state.static_shape(name) for _, state in owners]),
                dtype=_common_dtype(dtypes),
            )
            self._shape_inlined.pop(name, None)

    @staticmethod
    def _refresh_backedge_metadata(entry: _Bindings, states: list[_Bindings]) -> None:
        """Derive late-exit facts from loop writes after its input is discarded.

        A backedge placeholder denotes the current loop value. The first-trip
        proof guarantees it was written, so its facts come from live update
        paths rather than the unused predecessor or its declared alias.
        """
        for name, incoming in entry.merges.items():
            if not incoming.backedge:
                continue
            pending: list[_BindingMerge] = []
            updates: list[_Bindings] = []
            for state in states:
                if name not in state.counts:
                    continue
                merge = state.merges.get(name)
                if merge is not None and merge.backedge and merge.alias == incoming.alias:
                    pending.append(merge)
                else:
                    updates.append(state)
            if not updates:
                continue
            metadata = [state.metadata(name) for state in updates]
            meta = metadata[0] if all(value == metadata[0] for value in metadata) else None
            shape = _common_static_shape([state.static_shape(name) for state in updates])
            dtype = _common_dtype([state.dtype(name) for state in updates])
            for merge in pending:
                merge.meta = meta
                merge.static_shape = shape
                merge.dtype = dtype

    def _publish_continue_bindings(
        self,
        body: list[ast.stmt],
        controls: list[tuple[ast.Break | ast.Continue, _Bindings]],
        entry: _Bindings,
        local_names: set[str] | frozenset[str],
    ) -> None:
        """Publish values read on the next iteration before each continue."""
        exposed: set[str] = set()
        self._collect_upward_exposed(body, set(), exposed, may_skip_loops=True)
        exposed -= local_names
        for stmt, state in controls:
            if not isinstance(stmt, ast.Continue):
                continue
            for name in exposed & state.counts.keys():
                value = state.value(name)
                if isinstance(value, _BindingMerge):
                    value = ast.Name(id=self._materialize_merge(name, value), ctx=ast.Load())
                alias = entry.renames.get(name, name)
                if not isinstance(value, ast.Name) or value.id != alias:
                    meta = state.metadata(name)
                    self._append_binding(self._binding_prefixes.setdefault(id(stmt), []), alias, value)
                    if alias == name:
                        state.renames.pop(name, None)
                    else:
                        state.renames[name] = alias
                    if meta is None:
                        state.meta.pop(alias, None)
                    else:
                        state.meta[alias] = meta
                    state.shapes.pop(name, None)

    @staticmethod
    def _names_by_ctx(node: ast.AST, ctx_type: type) -> set[str]:
        """Collect ``Name`` ids appearing under the given context (Load/Store)."""
        if ctx_type is ast.Load:
            visitor = _LexicalNames()
            visitor.visit(node)
            return visitor.names
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ctx_type)}

    def _unpublished_shape_names(self, node: ast.For | ast.If) -> set[str]:
        yielded = self._loop_yield_targets(node.body)
        if isinstance(node, ast.If):
            yielded |= self._loop_yield_targets(node.orelse)
        if not yielded and not (isinstance(node, ast.For) and self._for_carry_target(node) is not None):
            return set()
        writes = _LexicalNames(ast.Store)
        for statement in [*node.body, *node.orelse]:
            writes.visit(statement)
        return {name for name in writes.names if self._active_shape_fold(name) is not None} - yielded

    @staticmethod
    def _record_control_writes(node: ast.stmt, written: set[str], exits: list[set[str]] | None) -> None:
        """Keep definite writes on paths that skip the remaining loop body."""
        if exits is not None and isinstance(node, (ast.Break, ast.Continue)):
            exits.append(written.copy())

    def _collect_upward_exposed(
        self,
        statements: list[ast.stmt],
        written: set[str],
        exposed: set[str],
        *,
        may_skip_loops: bool = False,
        conditions: Mapping[int, bool | None] | None = None,
        control_writes: list[set[str]] | None = None,
    ) -> bool:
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
        The result reports whether any path reaches the next statement.

        Loop and SIMT analyses set ``may_skip_loops`` because a nested loop
        body does not establish a definite write when it runs zero times.

        Comprehension and lambda locals are excluded from enclosing reads;
        their iterables and defaults still read the surrounding bindings.
        """
        for stmt in statements:
            if isinstance(stmt, (ast.For, ast.While)) and _statically_empty_loop(stmt):
                header = stmt.iter if isinstance(stmt, ast.For) else stmt.test
                exposed.update(self._names_by_ctx(header, ast.Load) - written)
                self._collect_upward_exposed(
                    self._empty_loop_assignments(stmt),
                    written,
                    exposed,
                    may_skip_loops=may_skip_loops,
                    conditions=conditions,
                )
                if not self._collect_upward_exposed(
                    stmt.orelse,
                    written,
                    exposed,
                    may_skip_loops=may_skip_loops,
                    conditions=conditions,
                    control_writes=control_writes,
                ):
                    return False
                continue
            falls_through = True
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
                self._collect_upward_exposed(
                    stmt.body, body_written, exposed, may_skip_loops=may_skip_loops, conditions=conditions
                )
                self._collect_upward_exposed(
                    stmt.orelse, written, exposed, may_skip_loops=may_skip_loops, conditions=conditions
                )
            elif isinstance(stmt, ast.While) and may_skip_loops:
                exposed.update(self._names_by_ctx(stmt.test, ast.Load) - written)
                self._collect_upward_exposed(
                    stmt.body, set(written), exposed, may_skip_loops=may_skip_loops, conditions=conditions
                )
                self._collect_upward_exposed(
                    stmt.orelse, written, exposed, may_skip_loops=may_skip_loops, conditions=conditions
                )
            elif isinstance(stmt, ast.If):
                falls_through = self._collect_if_exposed(
                    stmt,
                    written,
                    exposed,
                    may_skip_loops=may_skip_loops,
                    conditions=conditions,
                    control_writes=control_writes,
                )
            elif isinstance(stmt, ast.With):
                for item in stmt.items:
                    exposed.update(self._names_by_ctx(item.context_expr, ast.Load) - written)
                    if item.optional_vars is not None:
                        written.update(self._names_by_ctx(item.optional_vars, ast.Store))
                scope_names = _with_scope_names(stmt)
                # SIMT writes are private. A first-trip proof also keeps
                # recorded Graph effects separate: its TaskIds do not replace
                # caller bindings. Later ordinary stores can still prove an
                # overwrite after the Graph. Local reads use the copied state.
                graph_proof = "graph" in scope_names and control_writes is not None
                private = "simt_scope" in scope_names or graph_proof
                body_written = written.copy() if private else written
                falls_through = self._collect_upward_exposed(
                    stmt.body,
                    body_written,
                    exposed,
                    may_skip_loops=may_skip_loops,
                    conditions=conditions,
                    control_writes=None if graph_proof else control_writes,
                )
            else:
                # Expr / Return / Assert / ... — pure reads.
                exposed.update(self._names_by_ctx(stmt, ast.Load) - written)
                self._record_control_writes(stmt, written, control_writes)
            if not falls_through or isinstance(stmt, (ast.Return, ast.Break, ast.Continue)):
                return False
        return True

    def _collect_if_exposed(
        self,
        node: ast.If,
        written: set[str],
        exposed: set[str],
        *,
        may_skip_loops: bool,
        conditions: Mapping[int, bool | None] | None,
        control_writes: list[set[str]] | None = None,
    ) -> bool:
        """Intersect definite writes only across arms that can continue."""
        condition = _constant_condition(node.test, self._scalar_names, self._scalar_types)
        if conditions is not None:
            condition = conditions.get(id(node), condition)
        arms = (
            [node.body if condition else node.orelse] if condition is not None else [node.body, node.orelse]
        )
        if condition is None:
            exposed.update(self._names_by_ctx(node.test, ast.Load) - written)
        continuing: list[set[str]] = []
        for arm in arms:
            arm_written = set(written)
            if self._collect_upward_exposed(
                arm,
                arm_written,
                exposed,
                may_skip_loops=may_skip_loops,
                conditions=conditions,
                control_writes=control_writes,
            ):
                continuing.append(arm_written)
        if continuing:
            written.update(continuing[0].intersection(*continuing[1:]))
        return bool(continuing)

    @staticmethod
    def _if_has_capture(node: ast.If) -> bool:
        return any(
            isinstance(item, ast.withitem) and isinstance(item.optional_vars, ast.Name)
            for stmt in (*node.body, *node.orelse)
            for item in ast.walk(stmt)
        )

    def _loop_candidate_assignments(
        self, statements: list[ast.stmt], conditions: Mapping[int, bool | None]
    ) -> Iterator[tuple[ast.Assign | ast.AnnAssign, frozenset[str], bool]]:
        """Visit live stores through transparent regions without capturing loop targets."""
        pending: list[tuple[Iterator[ast.stmt], frozenset[str], bool]] = []

        def enqueue(body: list[ast.stmt], shadowed: frozenset[str], nested_loop: bool) -> None:
            if self._falls_through(body, self._scalar_names, self._scalar_types) or self._has_control_exit(
                body, include_returns=False
            ):
                pending.append((iter(body), shadowed, nested_loop))

        enqueue(statements, frozenset(), False)
        while pending:
            block, shadowed, nested_loop = pending[-1]
            stmt = next(block, None)
            if stmt is None:
                pending.pop()
                continue
            if not self._falls_through([stmt], self._scalar_names, self._scalar_types):
                pending.pop()
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                yield stmt, shadowed, nested_loop
            elif isinstance(stmt, ast.With) and not (_with_scope_names(stmt) & {"simt_scope", "graph"}):
                # Device and runtime scopes export body bindings. Dispatch
                # captures are owned by the scope header, not its body stores.
                captures = frozenset(
                    name
                    for item in stmt.items
                    if item.optional_vars is not None
                    for name in self._names_by_ctx(item.optional_vars, ast.Store)
                )
                enqueue(stmt.body, shadowed | captures, nested_loop)
            elif isinstance(stmt, ast.If):
                condition = self._scan_condition(stmt.test, self._used_names, {}, {})
                condition = conditions.get(id(stmt), condition)
                bodies = (
                    [stmt.body, stmt.orelse]
                    if condition is None
                    else [stmt.body if condition else stmt.orelse]
                )
                for body in reversed(bodies):
                    enqueue(body, shadowed, nested_loop)
            elif isinstance(stmt, (ast.For, ast.While)):
                if _statically_empty_loop(stmt):
                    enqueue(stmt.orelse, shadowed, nested_loop)
                    enqueue(self._empty_loop_assignments(stmt), shadowed, nested_loop)
                    continue
                nested_shadowed = (
                    shadowed | self._names_by_ctx(stmt.target, ast.Store)
                    if isinstance(stmt, ast.For)
                    else shadowed
                )
                enqueue(stmt.body, nested_shadowed, True)

    def _classify_loop_locals(self, statements: list[ast.stmt]) -> tuple[list[str], list[str], list[str]]:
        """Classify loop-body name collisions into ``(carried, fresh, deferred)``.

        A name is considered only if it (1) is already in ``_assign_count`` and
        (2) belongs to a previous loop body or one of its nested scopes.
        Sibling locals need not have matching conditional or wrapper depths.
        A pending join at an enclosing depth is also considered when every body
        read follows a write. Unobserved skipped paths stay deferred. Such a name is:

        - *carried* — a genuine loop-carried rebind — when it is upward-exposed
          (read before written).
          It needs a bridge assignment
          (``x_v1 = x``) so the carried value threads across the loop boundary.
        - *fresh* — a new body-local that merely reuses a sibling scope's name
          and is written before any body read. It needs no entry bridge;
          deferred joins preserve the predecessor only if a later read can
          observe a skipped store or the zero-trip path.
        - *deferred* — a pure store belonging to a nested loop. Its own loop
          classifies the binding; this loop retains only the zero-trip exit.

        Depth alone cannot tell these apart — two sibling loop bodies share a
        depth. Fresh locals receive distinct aliases without a bridge reading
        the sibling's value. Their first store establishes the new lifetime.
        """
        carried: list[str] = []
        fresh: list[str] = []
        deferred: list[str] = []
        seen: set[str] = set()
        # Only a read before a definite write requires an incoming body value.
        exposed: set[str] = set()
        conditions = self._loop_condition_values(statements)
        self._collect_upward_exposed(statements, set(), exposed, may_skip_loops=True, conditions=conditions)
        for stmt, shadowed, nested_loop in self._loop_candidate_assignments(statements, conditions):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            # Collect every stored name — covers plain, tuple-unpacking
            # (``x, y = ...``) and chained (``a = b = ...``) targets.
            # Subscript/attribute targets contribute nothing: their base is a
            # Load, not a rebind.
            for target in targets:
                for name in self._names_by_ctx(target, ast.Store):
                    if name in seen or name in shadowed:
                        continue
                    if name in self._branch_merges and name not in exposed:
                        # A pure store needs no incoming join, even under a
                        # guard. Deferred joins still preserve skipped writes
                        # for a later read outside this body.
                        seen.add(name)
                        (deferred if nested_loop else fresh).append(name)
                        continue
                    if name in self._assign_count and self._scope_depth <= self._assign_depth.get(name, -1):
                        seen.add(name)
                        if nested_loop and name not in exposed:
                            deferred.append(name)
                            continue
                        (carried if name in exposed else fresh).append(name)
        return carried, fresh, deferred

    def _forget_rename_bookkeeping(self, name: str) -> None:
        """Drop all rename bookkeeping for ``name``.

        After this call ``name`` is unknown to the renamer, so the next
        assignment to it is treated as a first binding (no rename, no bridge).
        Used for loop-header names that shadow the enclosing binding.
        """
        self._assign_count.pop(name, None)
        self._assign_depth.pop(name, None)
        self._var_renames.pop(name, None)
        self._meta.pop(name, None)
        self._branch_merges.pop(name, None)

    def _loop_entry_bindings(
        self,
        zero_trip_names: set[str],
        *,
        nonempty: bool = False,
        overwritten: set[str] | frozenset[str] = frozenset(),
    ) -> _Bindings | None:
        """Reserve lazy predecessor names shared by nested loop backedges."""
        if not zero_trip_names:
            return None
        for name in zero_trip_names:
            if (merge := self._branch_merges.get(name)) is not None:
                # Reserving a name emits no read of the predecessor. If an
                # exit later observes it, nested skipped loops must reuse the
                # current carried value, not reset it to the pre-loop alias.
                alias = (
                    merge.alias or merge.entry_alias or self._var_renames.get(name, name)
                    if nonempty
                    else merge.alias or merge.target_alias or self._allocate_alias(name)
                )
                merge.target_alias = alias
                self._var_renames[name] = alias
                if name in overwritten:
                    # All live exits from the first iteration follow a write.
                    # Later continues carry that loop value, not this unread
                    # predecessor, which can have an incompatible type.
                    # Keep a declared-binding placeholder so fresh body stores
                    # still allocate their own aliases instead of retyping it.
                    meta = self._meta.get(alias)
                    self._branch_merges[name] = _BindingMerge(
                        [],
                        meta,
                        alias=alias,
                        entry_alias=alias,
                        backedge=True,
                        static_shape=_static_tensor_shape(meta) if meta is not None else None,
                        dtype=meta.dtype if meta is not None else None,
                    )
        return self._bindings()

    def _prepare_fresh_loop_bindings(self, node: ast.For | ast.While, names: list[str]) -> None:
        for name in names:
            if name not in self._branch_merges:
                # Keep the predecessor lazy: a guarded store may be skipped,
                # but an independent local must not read a sibling's value.
                # Reuse the declared alias if this predecessor is observed so
                # skipped stores see the current loop value on later iterations.
                alias = self._var_renames.get(name, name)
                folded = self._active_shape_fold(name)
                value = (
                    ast.Constant(value=folded) if folded is not None else ast.Name(id=alias, ctx=ast.Load())
                )
                meta = self._meta.get(alias) if self._var_renames.get(name) != name else None
                self._branch_merges[name] = _BindingMerge(
                    [(self._binding_prefixes.setdefault(id(node), []), value)],
                    meta,
                    target_alias=alias,
                    entry_alias=alias,
                    static_shape=_static_tensor_shape(meta) if meta is not None else None,
                    dtype=meta.dtype if meta is not None else None,
                )
            # The first store discards the pending predecessor and allocates a
            # distinct identity at its actual depth, including nested guards.
            self._assign_depth[name] = self._scope_depth + 1
            self._shape_inlined.pop(name, None)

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
            current_name = self._read_binding(var_name)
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
                value=ast.Name(id=current_name, ctx=ast.Load())
                if folded is None
                else ast.Constant(value=folded),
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
        return cls._names_by_ctx(node.target, ast.Store)

    @staticmethod
    def _for_carry_target(node: ast.For) -> ast.expr | None:
        if _scope_call_name(node.iter) == "while_":
            return node.target
        if isinstance(node.target, ast.Tuple) and len(node.target.elts) == 2:
            return node.target.elts[1]
        return None

    def _scan_condition(
        self,
        node: ast.expr,
        blocked: set[str],
        shapes: Mapping[str, int],
        tensors: Mapping[str, tuple[int | None, ...]],
    ) -> bool | None:
        """Fold entry shapes not yet written and immutable lexical constants."""
        owner = self

        class Constants(ast.NodeTransformer):
            def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
                source = node.value
                if (
                    isinstance(source, ast.Attribute)
                    and source.attr == "shape"
                    and isinstance(source.value, ast.Name)
                    and (shape := tensors.get(source.value.id)) is not None
                    and isinstance(node.slice, ast.Constant)
                    and isinstance(node.slice.value, int)
                    and -len(shape) <= node.slice.value < len(shape)
                    and isinstance(dim := shape[node.slice.value], int)
                ):
                    return ast.copy_location(ast.Constant(value=dim), node)
                return cast("ast.expr", self.generic_visit(node))

            def visit_Name(self, node: ast.Name) -> ast.expr:
                if node.id in shapes:
                    return ast.copy_location(ast.Constant(value=shapes[node.id]), node)
                if node.id in blocked or node.id in owner._var_renames:
                    return node
                if node.id in owner._constexpr:
                    return ast.parse(owner._constexpr[node.id], mode="eval").body
                if node.id not in owner._used_names:
                    return values.fold_free_name(node.id, owner._py_globals, node) or node
                return node

        condition = Constants().visit(copy.deepcopy(node))
        literal = values.literal_condition(condition)
        return (
            literal
            if literal is not None
            else _constant_condition(condition, self._scalar_names, self._scalar_types)
        )

    def _enclosing_writes(
        self,
        node: ast.AST,
        *,
        include_with_captures: bool = True,
        invariant_shapes: bool = False,
        shape_folds: dict[str, int] | None = None,
    ) -> set[str]:
        """Plan each AST node once and consume each invalidation dependency once."""
        return _LoopWriteScanner(
            self,
            node,
            include_with_captures=include_with_captures,
            invariant_shapes=invariant_shapes,
            shape_folds=shape_folds,
        ).run()

    def _loop_condition_values(
        self, statements: list[ast.stmt], *, initial_values: Mapping[str, int] | None = None
    ) -> dict[int, bool | None]:
        """Reuse loop-invariant facts to exclude unreachable reads and stores."""
        scanner = _LoopWriteScanner(
            self,
            ast.Module(body=statements, type_ignores=[]),
            invariant_shapes=True,
            shape_folds={
                **{
                    name: value
                    for name in self._shape_inlined
                    if (value := self._active_shape_fold(name)) is not None
                },
                **(initial_values or {}),
            },
        )
        scanner.run()
        return scanner.conditions

    def _first_iteration_overwrites(self, node: ast.For) -> set[str]:
        """Prove writes before every live first-iteration exit of a literal loop.

        Only the induction variable's initial value is substituted for analysis;
        the emitted loop and its guards remain unchanged. A body assignment to
        that variable disables the proof, including conservative nested shadows.
        """
        if _literal_loop_has_iterations(node) is not True or not isinstance(node.iter, ast.Call):
            return set()
        if not self._has_control_exit(node.body, include_returns=False):
            return set()
        target = (
            node.target.elts[0] if isinstance(node.target, ast.Tuple) and node.target.elts else node.target
        )
        if not isinstance(target, ast.Name):
            return set()
        writes = _LexicalNames(ast.Store)
        writes.visit(ast.Module(body=node.body, type_ignores=[]))
        if target.id in writes.names:
            return set()
        start = ast.literal_eval(node.iter.args[0]) if len(node.iter.args) > 1 else 0
        conditions = self._loop_condition_values(node.body, initial_values={target.id: start})
        written: set[str] = set()
        exposed: set[str] = set()
        exits: list[set[str]] = []
        if self._collect_upward_exposed(
            node.body,
            written,
            exposed,
            may_skip_loops=True,
            conditions=conditions,
            control_writes=exits,
        ):
            exits.append(written)
        return exits[0].intersection(*exits[1:]) - exposed if exits else set()

    def _folded_outer_writes(
        self,
        statements: list[ast.stmt],
        *,
        exclude: frozenset[str] | set[str] = frozenset(),
        entry_shapes: bool = True,
    ) -> list[str]:
        """Materialize a predecessor only if a live write can change its value."""
        if self._simt_depth:
            return []
        written = self._enclosing_writes(
            statements[0]
            if len(statements) == 1 and isinstance(statements[0], (ast.For, ast.While))
            else ast.Module(body=statements, type_ignores=[]),
            include_with_captures=False,
            invariant_shapes=True,
            shape_folds={
                name: value
                for name in self._shape_inlined
                if entry_shapes and (value := self._active_shape_fold(name)) is not None
            },
        )
        return sorted(
            name
            for name in written - exclude
            if self._active_shape_fold(name) is not None
            and self._assign_depth.get(name, self._scope_depth + 1) <= self._scope_depth
        )

    @contextmanager
    def _loop_tensor_metadata(self, node: ast.For | ast.While) -> Iterator[None]:
        """Keep only tensor facts valid for every iteration and exit path."""
        invalidated: set[str] = set()
        written: set[str] = set()
        self._loop_meta_invalidations.append((self._scope_depth, invalidated))
        try:
            # Later body writes can change the next iteration's entry facts.
            written = self._enclosing_writes(
                node,
                invariant_shapes=True,
                shape_folds={
                    name: value
                    for name in self._shape_inlined
                    if (value := self._active_shape_fold(name)) is not None
                },
            )
            for name in written:
                if name in self._branch_merges:
                    self._branch_merges[name] = replace(
                        self._branch_merges[name], meta=None, static_shape=None, dtype=None
                    )
                self._record_tensor_meta(self._var_renames.get(name, name), None, reuses_name=True)
            yield
        finally:
            self._loop_meta_invalidations.pop()
            for name in invalidated:
                if self._alias_to_original.get(name, name) in written:
                    self._record_tensor_meta(name, None, reuses_name=True)

    def _visit_empty_loop(self, node: ast.For | ast.While) -> ast.stmt:
        """Keep parser declarations without publishing unreachable body facts."""
        entry = self._bindings()
        outer_loop_depth = self._loop_scope_depth
        self._scope_depth += 1
        self._loop_scope_depth = self._scope_depth
        try:
            if isinstance(node, ast.For):
                for name in self._for_scoped_names(node):
                    self._forget_rename_bookkeeping(name)
                    self._shape_inlined.pop(name, None)
                    self._var_renames[name] = name
                    self._assign_count[name] = 1
                    self._assign_depth[name] = self._scope_depth
            node.body = self._visit_inactive_branch(node.body)
        finally:
            self._scope_depth -= 1
            self._loop_scope_depth = outer_loop_depth
            self._restore_path(entry)
        if isinstance(node, ast.For):
            self._publish_empty_loop_outputs(node)
        if node.orelse:
            node.orelse = self._visit_scoped_body(node.orelse)
        return node

    @staticmethod
    def _empty_loop_assignments(node: ast.For | ast.While) -> list[ast.stmt]:
        """Model explicit zero-trip outputs as stores of their initializers."""
        from pypto.language.parser.control_flow_parser import ControlFlowParser  # noqa: PLC0415

        if not isinstance(node, ast.For) or not isinstance(node.iter, ast.Call):
            return []
        initial = next((kw.value for kw in node.iter.keywords if kw.arg == "init_values"), None)
        if initial is None:
            return []
        results: list[ast.stmt] = []
        for assignment in ControlFlowParser.iter_yield_assignments(node.body):
            targets: list[ast.expr] = (
                assignment.targets if isinstance(assignment, ast.Assign) else [assignment.target]
            )
            value = initial
            if (
                len(targets) == 1
                and isinstance(targets[0], ast.Name)
                and isinstance(initial, (ast.Tuple, ast.List))
                and len(initial.elts) == 1
            ):
                value = initial.elts[0]
            results.append(ast.Assign(targets=targets, value=value))
        return results

    def _publish_empty_loop_outputs(self, node: ast.For) -> None:
        """Keep explicit result declarations and their initializer facts."""
        from pypto.language.parser.control_flow_parser import ControlFlowParser  # noqa: PLC0415

        initial = (
            next((kw.value for kw in node.iter.keywords if kw.arg == "init_values"), None)
            if isinstance(node.iter, ast.Call)
            else None
        )
        values = initial.elts if isinstance(initial, (ast.Tuple, ast.List)) else []
        facts = [self._meta.get(value.id) if isinstance(value, ast.Name) else None for value in values]
        for assignment in ControlFlowParser.iter_yield_assignments(node.body):
            targets = assignment.targets if isinstance(assignment, ast.Assign) else [assignment.target]
            names = [
                item.id
                for target in targets
                for item in ast.walk(target)
                if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store)
            ]
            for index, alias in enumerate(names):
                name = self._alias_to_original.get(alias, alias)
                self._assign_count[name] = max(1, self._assign_count.get(name, 0))
                self._assign_depth[name] = self._scope_depth
                self._branch_merges.pop(name, None)
                self._shape_inlined.pop(name, None)
                self._var_renames[name] = alias
                meta = facts[index] if index < len(facts) else None
                self._record_tensor_meta(alias, meta)
                if meta is not None and alias == name:
                    self._var_renames.pop(name, None)
                # The header has already specialized shape-derived integers.
                # A zero-trip result equals that initializer, even though its
                # declaration must remain for the parser to check the loop.
                if index < len(values) and isinstance(value := values[index], ast.Constant):
                    if type(value.value) is int:
                        self._shape_inlined[name] = value.value
                        self._var_renames.pop(name, None)

    def visit_For(self, node: ast.For) -> ast.stmt | list[ast.stmt]:
        """Visit For loop, incrementing scope depth for its body.

        Before entering the body, classify name collisions with sibling locals
        (:meth:`_classify_loop_locals`).  A *carried* name gets a bridge
        assignment (``x_v1 = x``) before the loop plus a rename inside it,
        preserving loop-carried semantics across two sibling loops.  A *fresh*
        name — a new body-local that merely reuses a sibling loop's name —
        starts a separate lifetime with a fresh alias and no incoming bridge.

        Pure stores owned by a nested loop keep their bookkeeping until that
        loop classifies them. Deferred exit joins cover skipped outer loops.
        """
        node.iter = self.visit(node.iter)
        if _statically_empty_loop(node):
            return self._visit_empty_loop(node)
        # Range-like iterators bind an induction variable and optional carries;
        # pl.while_ binds only carries. All headers shadow incoming aliases and
        # folds, while assignment-form yield targets publish post-loop results.
        carry_target = self._for_carry_target(node)
        carry_names = self._names_by_ctx(carry_target, ast.Store) if carry_target is not None else set[str]()
        scoped_names = self._for_scoped_names(node)
        yielded_names = self._loop_yield_targets(node.body)
        local_shapes = self._unpublished_shape_names(node)
        saved_names = scoped_names | local_shapes
        saved = (
            {name: self._meta[name] for name in saved_names if name in self._meta},
            {name: self._shape_inlined[name] for name in saved_names if name in self._shape_inlined},
            {name: self._assign_count[name] for name in saved_names if name in self._assign_count},
            {name: self._assign_depth[name] for name in saved_names if name in self._assign_depth},
            {name: self._var_renames[name] for name in saved_names if name in self._var_renames},
            {name: self._branch_merges[name] for name in saved_names if name in self._branch_merges},
        )
        outer_depth = self._scope_depth
        outer_loop_depth = self._loop_scope_depth
        for name in scoped_names:
            self._forget_rename_bookkeeping(name)
            self._shape_inlined.pop(name, None)
            self._var_renames[name] = name  # Also shadows constexpr/free-name folding.
            self._assign_count[name] = 1
            # Carry updates belong to the loop's incoming binding. Marking
            # them body-local would alpha-rename the yield target unnecessarily.
            self._assign_depth[name] = outer_depth if name in carry_names else outer_depth + 1
        try:
            self._scope_depth += 1
            carried, fresh, deferred = self._classify_loop_locals(node.body)
            carried = [name for name in carried if name not in saved_names]
            fresh = [name for name in fresh if name not in saved_names]
            zero_trip_names = (set(fresh) | set(deferred)) - saved_names
            self._scope_depth -= 1
            # Carried names and outer folded shapes written in the loop need a
            # materialized binding before the loop so skipped/zero-trip paths
            # keep their predecessor value.
            folded = self._folded_outer_writes([node], exclude=saved_names | set(fresh))
            bridges = self._make_bridge_assignments(list(dict.fromkeys([*carried, *folded])))
            loop_entry = self._loop_entry_bindings(
                zero_trip_names,
                nonempty=_literal_loop_has_iterations(node) is True,
                overwritten=self._first_iteration_overwrites(node) if zero_trip_names else set(),
            )
            # Fresh locals get separate identities without reading the sibling
            # binding. Their first stores establish the new assignment depths.
            self._prepare_fresh_loop_bindings(node, fresh)
            self._scope_depth += 1
            self._loop_scope_depth = self._scope_depth
            with (
                self._loop_carried_bindings(node),
                self._loop_binding_exits(
                    node, entry=loop_entry, zero_trip_names=zero_trip_names, local_names=local_shapes
                ),
                self._loop_tensor_metadata(node),
            ):
                node.body = self._visit_scoped_body(node.body)
            self._scope_depth -= 1
            if bridges:
                return bridges + [node]
            return node
        finally:
            self._scope_depth = outer_depth
            self._loop_scope_depth = outer_loop_depth
            # A yield-LHS is an output definition even when it reuses a target
            # name. Only unpublished loop-local bindings restore the outer value.
            restore_names = (scoped_names - yielded_names) | local_shapes
            _restore_bindings(self._meta, saved[0], restore_names)
            _restore_bindings(self._shape_inlined, saved[1], restore_names)
            _restore_bindings(self._assign_count, saved[2], restore_names)
            _restore_bindings(self._assign_depth, saved[3], restore_names)
            _restore_bindings(self._var_renames, saved[4], restore_names)
            _restore_bindings(self._branch_merges, saved[5], restore_names)

    def visit_While(self, node: ast.While) -> ast.stmt | list[ast.stmt]:
        """Keep the condition, body writes, and loop exit on the same binding."""
        if _statically_empty_loop(node):
            return self._visit_empty_loop(node)
        bridges: list[ast.stmt] = []
        outer_runtime_names = self._while_runtime_names
        loop_entry: _Bindings | None = None
        fresh: list[str] = []
        zero_trip_names: set[str] = set()
        if not self._simt_depth:
            # Sibling loops can reuse a body-local name. A read in the
            # condition counts as a read before the first body assignment.
            self._scope_depth += 1
            try:
                carried, fresh, deferred = self._classify_loop_locals([ast.Expr(value=node.test), *node.body])
                zero_trip_names = set(fresh) | set(deferred)
            finally:
                self._scope_depth -= 1
            # A folded dimension has no defining IR assignment. Materialize
            # it before testing the condition, including for zero iterations.
            written = (
                self._enclosing_writes(
                    node,
                    invariant_shapes=True,
                    shape_folds={
                        name: value
                        for name in self._shape_inlined
                        if (value := self._active_shape_fold(name)) is not None
                    },
                )
                & self._assign_count.keys()
            )
            runtime_names = written.difference(fresh)
            folded = sorted(name for name in runtime_names if self._active_shape_fold(name) is not None)
            bridges = self._make_bridge_assignments(list(dict.fromkeys([*carried, *folded])))
            self._while_runtime_names = outer_runtime_names | runtime_names
            loop_entry = self._loop_entry_bindings(zero_trip_names)
            self._prepare_fresh_loop_bindings(node, fresh)
        self._scope_depth += 1
        outer_loop_depth = self._loop_scope_depth
        self._loop_scope_depth = self._scope_depth
        try:
            with (
                self._loop_carried_bindings(node),
                self._loop_binding_exits(node, entry=loop_entry, zero_trip_names=zero_trip_names),
                self._loop_tensor_metadata(node),
            ):
                node.test = self.visit(node.test)
                node.body = self._visit_scoped_body(node.body)
        finally:
            self._scope_depth -= 1
            self._loop_scope_depth = outer_loop_depth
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
                if isinstance(target, (ast.Tuple, ast.List)) and len(target.elts) == len(value.args):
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
        state = self._bindings()
        # Keep already declared spellings for unreachable reads. Publishing a
        # pending join would mutate live predecessor bodies, which restoring
        # the binding dictionaries alone cannot undo.
        self._branch_merges = {}
        controls = self._loop_controls[-1] if self._loop_controls else None
        control_count = len(controls) if controls is not None else 0
        graph_captures = self._graph_captures
        if graph_captures is not None:
            self._graph_captures = graph_captures.copy()
        try:
            return self._visit_scoped_body(statements)
        finally:
            self._restore_path(state)
            self._graph_captures = graph_captures
            if controls is not None:
                del controls[control_count:]

    def _visit_literal_if(self, node: ast.If, condition: bool) -> list[ast.stmt]:
        """Emit only the live arm, binding explicit results without an IfStmt."""
        selected = node.body if condition else node.orelse
        for assignment, value in self.selected_yield_assignments(selected):
            assignment.value = value
        return self._visit_scoped_body(selected)

    def visit_If(self, node: ast.If) -> ast.stmt | list[ast.stmt]:
        """Specialize sibling branches from the same incoming bindings.

        Keep only metadata both paths agree on. When their final aliases
        differ, defer publishing a common name until a later read needs it;
        the parser and ConvertToSSA then merge that common name as usual.
        """
        node.test = self.visit(node.test)
        capture_condition = _constant_condition(
            node.test,
            self._scalar_names,
            self._scalar_types,
        )
        if capture_condition is not None and self._if_has_capture(node):
            # Keep both bodies for the parser's yield handling. Isolate the
            # inactive capture so it cannot overwrite the live binding.
            node.test = ast.copy_location(ast.Constant(value=capture_condition), node.test)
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

        condition = values.literal_condition(node.test)
        if condition is None:
            condition = capture_condition
        if condition is not None:
            return self._visit_literal_if(node, condition)
        # Both arms specialize against the same incoming facts. In particular,
        # visiting else must not undo the unknown-metadata marker from then.
        entry = self._bindings()
        yielded = self._loop_yield_targets(node.body) | self._loop_yield_targets(node.orelse)
        self._scope_depth += 1
        try:
            node.body = self._visit_scoped_body(node.body)
            then = self._bindings()
            self._restore_path(entry)
            if node.orelse:
                node.orelse = self._visit_scoped_body(node.orelse)
            other = self._bindings()
        finally:
            self._scope_depth -= 1

        self._join_if_bindings(node, entry, then, other, yielded)
        return node

    @classmethod
    def _falls_through(
        cls,
        body: list[ast.stmt],
        pure_names: set[str] | frozenset[str] = frozenset(),
        scalar_dtypes: Mapping[str, DataType] | None = None,
    ) -> bool:
        if not body:
            return True
        last = body[-1]
        if isinstance(last, (ast.Return, ast.Break, ast.Continue)):
            return False
        if isinstance(last, ast.If):
            condition = _constant_condition(last.test, pure_names, scalar_dtypes)
            if condition is not None:
                return cls._falls_through(last.body if condition else last.orelse, pure_names, scalar_dtypes)
            return cls._falls_through(last.body, pure_names, scalar_dtypes) or cls._falls_through(
                last.orelse, pure_names, scalar_dtypes
            )
        if isinstance(last, ast.With):
            return cls._falls_through(last.body, pure_names, scalar_dtypes)
        return True

    @staticmethod
    def _restore_unpublished_shapes(
        entry: _Bindings, states: tuple[_Bindings, _Bindings], yielded: set[str]
    ) -> None:
        """Restore constants shadowed by local stores in explicit-yield arms."""
        # A folded constant has no mutable IR slot. Without an explicit yield,
        # a store in a non-leaking arm creates a local and leaves the fold intact.
        local_shapes: set[str] = (
            (set(entry.shapes) & entry.counts.keys()) - entry.renames.keys() - entry.merges.keys() - yielded
            if yielded
            else set()
        )
        for state in states:
            _restore_bindings(state.meta, entry.meta, local_shapes)
            _restore_bindings(state.shapes, entry.shapes, local_shapes)
            _restore_bindings(state.counts, entry.counts, local_shapes)
            _restore_bindings(state.depths, entry.depths, local_shapes)
            _restore_bindings(state.renames, entry.renames, local_shapes)
            _restore_bindings(state.merges, entry.merges, local_shapes)

    def _join_if_bindings(
        self, node: ast.If, entry: _Bindings, then: _Bindings, other: _Bindings, yielded: set[str]
    ) -> None:
        """Publish branch results at the enclosing scope and intersect their facts."""
        self._restore_unpublished_shapes(entry, (then, other), yielded)
        # A conditional local read again on another iteration must keep one
        # carried binding, including after another write in this loop body.
        then_live, other_live = self._falls_through(node.body), self._falls_through(node.orelse)
        if not then_live or not other_live:
            self._restore_path(then if then_live else other if other_live else entry)
            for name in self._assign_count.keys() - entry.counts.keys():
                self._assign_depth[name] = self._loop_carried_depths.get(name, self._scope_depth)
            return
        self._meta = {name: meta for name, meta in then.meta.items() if other.meta.get(name) == meta}
        self._shape_inlined = {
            name: dim for name, dim in then.shapes.items() if other.shapes.get(name) == dim
        }
        self._assign_count = {**then.counts, **other.counts}
        self._assign_depth = {**then.depths, **other.depths}
        self._var_renames = entry.renames.copy()
        self._branch_merges = entry.merges.copy()

        # A one-arm local keeps its defining depth unless a later iteration
        # can read it before a definite write. Actual joins and explicit yields
        # publish their own results below; merely appearing in a branch does
        # not make a local an enclosing binding.
        for name in (self._assign_count.keys() - entry.counts.keys()) & self._loop_carried_depths.keys():
            self._assign_depth[name] = self._loop_carried_depths[name]

        # A name defined on just one path has no competing value on the other.
        # Keep the defining path's latest alias (or pending nested join), as
        # required by guard returns and subsequent guarded uses.
        for name in then.counts.keys() ^ other.counts.keys():
            owner = then if name in then.counts else other
            if name in owner.renames:
                self._var_renames[name] = owner.renames[name]
            if name in owner.shapes:
                self._shape_inlined[name] = owner.shapes[name]
            if name in owner.merges:
                self._branch_merges[name] = owner.merges[name]
            value = owner.value(name)
            if isinstance(value, ast.Name):
                self._record_tensor_meta(value.id, owner.metadata(name))

        yield_aliases: dict[str, str] = {}
        for name in then.counts.keys() & other.counts.keys():
            left, right = then.value(name), other.value(name)
            same = left is right or (
                isinstance(left, ast.expr)
                and isinstance(right, ast.expr)
                and ast.dump(left) == ast.dump(right)
            )
            if same and isinstance(left, _BindingMerge):
                self._branch_merges[name] = left
                continue
            if name in yielded or same:
                # Explicit yields already publish their outputs in the parser.
                self._branch_merges.pop(name, None)
                alias = left.id if isinstance(left, ast.Name) else then.renames.get(name, name)
                if name in yielded:
                    yield_aliases[name] = alias
                    self._assign_depth[name] = min(self._assign_depth[name], self._scope_depth)
                if alias != name or name in then.renames or name in other.renames:
                    self._var_renames[name] = alias
                else:
                    self._var_renames.pop(name, None)
                continue
            if not yielded:
                left_meta, right_meta = then.metadata(name), other.metadata(name)
                self._branch_merges[name] = _BindingMerge(
                    [(node.body, left), (node.orelse, right)],
                    left_meta if left_meta == right_meta else None,
                    entry_alias=entry.declared_alias(name),
                    static_shape=_common_static_shape([then.static_shape(name), other.static_shape(name)]),
                    dtype=_common_dtype([then.dtype(name), other.dtype(name)]),
                )
                self._shape_inlined.pop(name, None)
                self._assign_depth[name] = min(self._assign_depth[name], self._scope_depth)

        self._align_yield_targets(node, yield_aliases)

    def _align_yield_targets(self, node: ast.If, aliases: Mapping[str, str]) -> None:
        """Publish explicit results by one name without changing their operands."""
        if not aliases:
            return
        from pypto.language.parser.control_flow_parser import ControlFlowParser  # noqa: PLC0415

        # Branch-local writes may reach different aliases. Only their output
        # targets are shared; each arm's independently resolved values remain.
        for stmt in ControlFlowParser.iter_yield_assignments([*node.body, *node.orelse]):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            for target in targets:
                for item in ast.walk(target):
                    if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store):
                        original = self._alias_to_original.get(item.id, item.id)
                        item.id = aliases.get(original, item.id)

    def _visit_with_captures(self, node: ast.With) -> tuple[dict[str, str], list[ast.stmt]]:
        """Rewrite capture names and materialize folded host predecessors."""
        captures: dict[str, str] = {}
        prefix: list[ast.stmt] = []
        exposed: set[str] = set()
        if any(
            isinstance(item.optional_vars, ast.Name) and item.optional_vars.id in self._branch_merges
            for item in node.items
        ):
            self._collect_upward_exposed(
                node.body,
                set(),
                exposed,
                may_skip_loops=True,
                conditions=self._loop_condition_values(node.body),
            )
        for item in node.items:
            item.context_expr = self.visit(item.context_expr)
            if isinstance(item.optional_vars, ast.Name):
                self.has_scope_capture = True
                original = item.optional_vars
                if (
                    original.id in self._branch_merges
                    and original.id not in exposed
                    and self._needs_alpha_rename(original.id)
                ):
                    self._rebind(original.id)
                else:
                    self._read_binding(original.id)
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
        graph_writes = self._enclosing_writes(node, include_with_captures=False) if graph else set[str]()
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
                self._branch_merges.copy(),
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
                    self._branch_merges,
                ) = state
            elif state is not None and graph_locals:
                old_meta, old_shapes, old_counts, old_depths, old_renames, _, old_merges = state
                # Keep a new shape fold or a later alpha-renamed live-out.
                # The parser handles any alpha-renamed local TaskIds.
                graph_locals = {
                    name
                    for name in graph_locals
                    if self._active_shape_fold(name) is None
                    and (
                        (current := self._var_renames.get(name, name)) == old_renames.get(name, name)
                        or (current == graph_locals[name] and name not in graph_writes)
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
                _restore_bindings(self._branch_merges, old_merges, graph_locals)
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
