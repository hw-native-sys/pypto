# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compile-time ``pl.MemRef`` parameter binding and specialization for ``@pl.program``."""

import ast
import copy
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from pypto.pypto_core import DataType, ir

from .diagnostics import ParserTypeError
from .span_tracker import SpanTracker
from .syntax_helpers import is_pl_call, is_self_method_call
from .type_resolver import MemRefSymbols, TypeResolver, is_memref_param_annotation

_ALLOWED_CALLEE_TYPES = frozenset({ir.FunctionType.AIC, ir.FunctionType.AIV, ir.FunctionType.Inline})


def _called_self_method(node: ast.AST) -> str | None:
    """Return the callee method name for ``self.m(...)`` and ``pl.[spmd_]submit(self.m, ...)``."""
    if is_self_method_call(node) and isinstance(node.func, ast.Attribute):
        return node.func.attr
    if (is_pl_call(node, "submit") or is_pl_call(node, "spmd_submit")) and node.args:
        target = node.args[0]
        if (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "self"
        ):
            return target.attr
    return None


def _is_peer_buffer_call(node: ast.Call) -> bool:
    """Match pl.[system.]reserve_buffer(...) and pl.[system.]import_peer_buffer(...)."""
    func = node.func
    if not isinstance(func, ast.Attribute) or func.attr not in ("reserve_buffer", "import_peer_buffer"):
        return False
    root = func.value
    if isinstance(root, ast.Attribute) and root.attr == "system":
        root = root.value
    return isinstance(root, ast.Name) and root.id == "pl"


class _PeerFuncRewriter(ir.IRMutator):
    """Rewrite system.import_peer_buffer peer_func to the cloned sibling in the same Group."""

    def __init__(self, renames: dict[str, str]) -> None:
        super().__init__()
        self._renames = renames
        self._import_op = ir.get_op("system.import_peer_buffer").name

    def visit_call(self, op: ir.Call) -> ir.Expr:
        mutated = super().visit_call(op)
        if not isinstance(mutated, ir.Call) or mutated.op.name != self._import_op:
            return mutated
        peer = mutated.kwargs.get("peer_func")
        if not isinstance(peer, str):
            return mutated
        new_peer = self._renames.get(peer)
        if new_peer is None or new_peer == peer:
            return mutated
        new_kwargs = dict(mutated.kwargs)
        new_kwargs["peer_func"] = new_peer
        return ir.Call(
            mutated.op, list(mutated.args), new_kwargs, dict(mutated.attrs), mutated.type, mutated.span
        )


def _memref_param_names(func_def: ast.FunctionDef) -> list[str]:
    return [
        arg.arg
        for arg in func_def.args.args
        if arg.arg != "self" and is_memref_param_annotation(arg.annotation)
    ]


def _binding_key(memref: ir.MemRef) -> tuple[Any, ...]:
    """Semantic specialization key preserving base identity, slot selection, and layout metadata."""
    slot = memref.slot_index_.value if isinstance(memref.slot_index_, ir.ConstInt) else memref.slot_index_
    offset = (
        memref.byte_offset_.value if isinstance(memref.byte_offset_, ir.ConstInt) else memref.byte_offset_
    )
    return (
        memref.base_.unique_id,
        slot,
        offset,
        memref.slot_count_,
        memref.declared_space_,
        memref.scope_,
        memref.slot_bytes_,
    )


@dataclass
class MethodBindings:
    """One method specialization, in the declaration namespace of its caller."""

    source: ast.FunctionDef
    name: str
    symbols: MemRefSymbols
    arguments: dict[str, ir.MemRef]
    group_launch: bool = False

    def runtime_definition(self) -> ast.FunctionDef:
        """Drop compile-time parameters without mutating the template or its body."""
        if not self.arguments and self.name == self.source.name:
            return self.source
        fd = copy.copy(self.source)
        fd.name = self.name
        fd.args = copy.copy(self.source.args)
        fd.args.args = [arg for arg in fd.args.args if arg.arg not in self.arguments]
        return fd


_ParseMethod = Callable[[MethodBindings, bool], None]


def _resolve_argument(arg: ast.expr, resolver: TypeResolver, scope: ir.MemRefScope) -> ir.MemRef | None:
    """A caller's runtime slot expression cannot cross the device signature."""
    if isinstance(arg, ast.Subscript):
        base = _resolve_argument(arg.value, resolver, scope)
        if base is None or not base.is_pinned_:
            return None
        span = resolver._get_span(arg)
        success, index = resolver.expr_evaluator.try_eval_expr(arg.slice)
        if not success or isinstance(index, bool) or not isinstance(index, int):
            raise ParserTypeError(
                f"MemRef slot argument '{ast.unparse(arg)}' must use a compile-time constant "
                "integer slot index",
                span=span,
                hint="Pass a constant slot like ring[0], or pass the full MemRef and index inside the callee",
            )
        return resolver.select_memref_slot(base, ir.ConstInt(index, DataType.INDEX, span), span)
    if resolver._is_memref_node(arg):
        return resolver.resolve_memref(arg, default_scope=scope)
    return resolver.try_resolve_memref(arg)


class ProgramMemRefs:
    """Resolve declarations once for each Group and specialize calls by allocation identity.

    The caller and all its inlined methods share a lexical namespace. Body-local
    declarations belong to one method. Distinct Group declarations with identical
    names and geometry still require distinct member specializations.
    """

    def __init__(
        self,
        functions: list[ast.FunctionDef],
        function_type: Callable[[ast.FunctionDef], ir.FunctionType],
        closure: dict[str, Any],
        spans: SpanTracker,
    ) -> None:
        self.closure = closure
        self.spans = spans
        self._defs = {fd.name: fd for fd in functions}
        self._types = {fd.name: function_type(fd) for fd in functions}
        self._params = {fd.name: _memref_param_names(fd) for fd in functions}
        self._variants: dict[str, dict[tuple[Any, ...], MethodBindings]] = {fd.name: {} for fd in functions}
        self.global_vars = {name: ir.GlobalVar(name) for name in self._defs}
        self._active: set[str] = set()
        self._next_suffix: dict[str, int] = {}
        self._callees, self._fresh = self._binding_scopes()

    def _inline_nodes(self, fd: ast.FunctionDef) -> Iterator[tuple[ast.AST, dict[str, Any]]]:
        """An @pl.inline macro contributes declarations to its caller's lexical scope."""
        from .decorator import resolve_inline_reference  # noqa: PLC0415 (circular import)

        pending = [(fd, self.closure)]
        visited: set[tuple[int, frozenset[tuple[str, int]]]] = set()
        while pending:
            definition, closure = pending.pop()
            for node in ast.walk(definition):
                yield node, closure
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                    continue
                macro = resolve_inline_reference(node.func.id, closure, visited)
                if macro is not None:
                    pending.append(macro)

    def _group_member_sets(self) -> dict[str, set[str]]:
        """Follow each Group's launch wrappers up to its AIC/AIV core boundaries."""
        group_members: dict[str, set[str]] = {}
        for group_name, group_role in self._types.items():
            if group_role != ir.FunctionType.Group:
                continue
            members: set[str] = set()
            pending = [group_name]
            seen = {group_name}
            while pending:
                for node, _ in self._inline_nodes(self._defs[pending.pop()]):
                    target = _called_self_method(node)
                    if target is None:
                        continue
                    role = self._types.get(target)
                    if role in (ir.FunctionType.AIC, ir.FunctionType.AIV):
                        members.add(target)
                    elif role == ir.FunctionType.Inline and target not in seen:
                        seen.add(target)
                        pending.append(target)
            group_members[group_name] = members
        return group_members

    @staticmethod
    def _propagate(affected: set[str], dependents: dict[str, set[str]]) -> None:
        pending = list(affected)
        while pending:
            for name in dependents.get(pending.pop(), ()):
                if name not in affected:
                    affected.add(name)
                    pending.append(name)

    def _binding_scopes(self) -> tuple[set[str], set[str]]:
        """Find methods whose declarations must be bound at the call site."""
        group_members = self._group_member_sets()
        members: set[str] = {m for ms in group_members.values() for m in ms}
        scoped = {name for name, params in self._params.items() if params}
        fresh: set[str] = set()
        peer_buf_funcs: set[str] = set()
        callers: dict[str, set[str]] = {}
        for name, fd in self._defs.items():
            if name not in members and self._types[name] != ir.FunctionType.Inline:
                continue
            for node, closure in self._inline_nodes(fd):
                if isinstance(node, ast.Name) and isinstance(closure.get(node.id), ir.MemRef):
                    scoped.add(name)
                if not isinstance(node, ast.Call):
                    continue
                if TypeResolver._is_memref_node(node):
                    scoped.add(name)
                    if TypeResolver.is_unnamed_memref_decl(node):
                        fresh.add(name)
                elif _is_peer_buffer_call(node):
                    peer_buf_funcs.add(name)
                elif (target := _called_self_method(node)) is not None:
                    callers.setdefault(target, set()).add(name)

        # A wrapper inherits the scope needs of the helpers it expands.
        self._propagate(fresh, callers)
        self._propagate(peer_buf_funcs, callers)

        # A specialized caller needs its peer-buffer helpers in the same scope.
        # Route sibling edges through the Group so shared members connect all
        # their Groups without constructing a clique or depending on source order.
        dependents = {name: parents.copy() for name, parents in callers.items()}
        for callee in peer_buf_funcs:
            for caller in callers.get(callee, ()):
                dependents.setdefault(caller, set()).add(callee)
        for group, kernels in group_members.items():
            dependents[group] = kernels & peer_buf_funcs
            for kernel in kernels:
                dependents.setdefault(kernel, set()).add(group)
        self._propagate(scoped, dependents)
        scoped.difference_update(group_members)

        # A kernel is specialized once per Group. Only inline expansions need
        # a fresh allocation on each call within that Group.
        return scoped, fresh - members

    def sync_peer_funcs(self, gvar_to_func: dict[ir.GlobalVar, ir.Function]) -> None:
        """Rewrite system.import_peer_buffer peer_func to match cloned siblings in each Group."""
        by_scope: dict[int, list[MethodBindings]] = {}
        for variants in self._variants.values():
            for method in variants.values():
                if self._types[method.source.name] != ir.FunctionType.Group:
                    by_scope.setdefault(id(method.symbols), []).append(method)

        for methods in by_scope.values():
            orig_to_names: dict[str, set[str]] = {}
            for method in methods:
                orig_to_names.setdefault(method.source.name, set()).add(method.name)
            renames = {
                orig: next(iter(names))
                for orig, names in orig_to_names.items()
                if len(names) == 1 and next(iter(names)) != orig
            }
            if not renames:
                continue
            rewriter = _PeerFuncRewriter(renames)
            for method in methods:
                gvar = self.global_vars[method.name]
                gvar_to_func[gvar] = rewriter.visit_function(gvar_to_func[gvar])

    def bind(
        self,
        ordered: list[ast.FunctionDef],
        parse: _ParseMethod,
        gvar_to_func: dict[ir.GlobalVar, ir.Function] | None = None,
    ) -> list[str]:
        """Declare ordinary methods first. Parse templates when the caller knows its arguments."""
        for name, role in self._types.items():
            if self._params[name] and role not in _ALLOWED_CALLEE_TYPES:
                raise ParserTypeError(
                    f"Function '{name}' cannot declare pl.MemRef parameters",
                    span=self.spans.get_span(self._defs[name]),
                    hint="Use pl.MemRef parameters only on AIC, AIV, or Inline callees",
                )

        roots: list[MethodBindings] = []
        for fd in ordered:
            if fd.name in self._callees:
                continue
            is_group = self._types[fd.name] == ir.FunctionType.Group
            symbols = MemRefSymbols(group=is_group)
            method = MethodBindings(fd, fd.name, symbols, {}, group_launch=is_group)
            self._variants[fd.name][()] = method
            roots.append(method)
            parse(method, True)
        for method in roots:
            parse(method, False)

        # A template with no required handles is valid even when uncalled.
        for fd in reversed(ordered):
            if not self._variants[fd.name] and not self._params[fd.name]:
                self._instantiate(fd, MemRefSymbols(), {}, parse)
        if gvar_to_func is not None:
            self.sync_peer_funcs(gvar_to_func)
        result: list[str] = []
        for name, variants in self._variants.items():
            if not variants:
                source = (
                    "an inline caller"
                    if self._types[name] == ir.FunctionType.Inline
                    else "any FunctionType.Group method"
                )
                raise ParserTypeError(
                    f"Function '{name}' declares pl.MemRef parameters but is never called from {source}",
                    span=self.spans.get_span(self._defs[name]),
                )
            result.extend(variant.name for variant in variants.values())
        return result

    def _instantiate(
        self,
        source: ast.FunctionDef,
        symbols: MemRefSymbols,
        bound: dict[str, ir.MemRef],
        parse: _ParseMethod,
        *,
        group_launch: bool = False,
    ) -> str:
        name = source.name
        variants = self._variants[name]
        if name in self._active:
            raise ParserTypeError(
                f"Recursive call to '{name}' with pl.MemRef bindings is not supported",
                span=self.spans.get_span(source),
            )
        # Each anonymous local belongs to one expansion. Otherwise reuse a
        # specialization for identical handles, including their slot and view.
        key = (
            (len(variants),)
            if name in self._fresh
            else (symbols, group_launch, *map(_binding_key, bound.values()))
        )
        if key in variants:
            return variants[key].name
        if variants:
            suffix = self._next_suffix.get(name, 2)
            while f"{name}__{suffix}" in self.global_vars:
                suffix += 1
            self._next_suffix[name] = suffix + 1
            name = f"{name}__{suffix}"
            self.global_vars[name] = ir.GlobalVar(name)
        method = MethodBindings(source, name, symbols, bound, group_launch=group_launch)
        variants[key] = method
        self._active.add(source.name)
        try:
            parse(method, True)
            parse(method, False)
        finally:
            self._active.remove(source.name)
        return name

    def bind_call(
        self, caller: MethodBindings, parse: _ParseMethod, call: ast.Call, resolver: TypeResolver
    ) -> ast.Call:
        """Bind in the live parser scope, before the kernel call's runtime argument checks."""
        assert isinstance(call.func, ast.Attribute)
        name = call.func.attr
        if name not in self._callees:
            return call
        # The same AST can be expanded in different scopes. Only the call and its
        # operand lists change; never erase operands from a shared macro definition.
        target = copy.copy(call.func)
        call = copy.copy(call)
        call.func = target
        source = self._defs[name]
        bound: dict[str, ir.MemRef] = {}
        member = self._types[name] != ir.FunctionType.Inline
        group = caller.group_launch
        if self._params[name]:
            if member and not group:
                raise ParserTypeError(
                    f"Calling '{name}' with pl.MemRef requires a FunctionType.Group caller",
                    span=resolver._get_span(call),
                )
            scope = ir.MemRefScope.Group if group else ir.MemRefScope.Local
            for param, arg in self._take_arguments(call, source, resolver).items():
                mr = _resolve_argument(arg, resolver, scope)
                if mr is None or not mr.is_pinned_:
                    raise ParserTypeError(
                        f"Argument '{ast.unparse(arg)}' to '{name}.{param}' "
                        "is not a declared pl.MemRef handle",
                        span=resolver._get_span(arg),
                    )
                if member and mr.scope_ != ir.MemRefScope.Group:
                    raise ParserTypeError(
                        f"Group '{caller.name}' cannot pass Local-scoped pl.MemRef to '{name}.{param}'",
                        span=resolver._get_span(arg),
                    )
                bound[param] = mr
        target.attr = self._instantiate(
            source, caller.symbols, bound, parse, group_launch=group and not member
        )
        return call

    def _take_arguments(
        self, call: ast.Call, source: ast.FunctionDef, resolver: TypeResolver
    ) -> dict[str, ast.expr]:
        """Remove compile-time operands, leaving the runtime call in its original order."""
        name = source.name
        params = [arg.arg for arg in source.args.args if arg.arg != "self"]
        args = dict(zip(params, call.args))
        for kw in call.keywords:
            if kw.arg is None:
                raise ParserTypeError("Cannot unpack pl.MemRef arguments", span=resolver._get_span(kw))
            if kw.arg in args:
                raise ParserTypeError(
                    f"Call to '{name}' got multiple values for argument '{kw.arg}'",
                    span=resolver._get_span(kw),
                )
            args[kw.arg] = kw.value
        handles = self._params[name]
        for param in handles:
            if param not in args:
                raise ParserTypeError(
                    f"Call to '{name}' is missing pl.MemRef argument '{param}'",
                    span=resolver._get_span(call),
                )
        call.args = [arg for i, arg in enumerate(call.args) if i >= len(params) or params[i] not in handles]
        call.keywords = [kw for kw in call.keywords if kw.arg not in handles]
        return {param: args[param] for param in handles}
