# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Reuse descriptors for explicitly declared static rank orchestration."""

import ast
import inspect
import textwrap
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import FunctionType
from typing import TYPE_CHECKING, Any, cast

import torch

from .device_tensor import DeviceTensor, MpiDeviceTensor, StackedDeviceTensor

if TYPE_CHECKING:
    from pypto.ir.param_info import _ParamInfo

_CACHE_SIZE = 4
_MISSING = object()


class _ImpureEntry(Exception):
    """The entry is outside the deliberately small replay language."""


def _require(condition: bool) -> None:
    if not condition:
        raise _ImpureEntry


def _function_ast(fn: Any) -> ast.FunctionDef:
    _require(type(fn) is FunctionType and not fn.__closure__)
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    _require(len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef))
    node = cast(ast.FunctionDef, tree.body[0])
    _require(not node.decorator_list)
    return node


class _EntryValidator:
    """Type-check a whitelist of static descriptor construction, never execute it.

    Only fresh TaskArgs builders may be mutated. Tensor indexing produces views;
    dictionary stores must bind generated temporary views. Unknown syntax, object
    provenance, calls and source all reject replay. Helpers use the same checker,
    with metadata-only branches, a bounded call depth and no orchestration effects.
    """

    def __init__(self, fn: Any, params: set[str], trusted: dict[str, Any], depth: int = 0) -> None:
        self.fn = fn
        self.params = params
        self.trusted = trusted
        self.depth = depth
        self.locals: dict[str, str] = {}
        self.dependencies: list[tuple[dict[str, Any], str, Any]] = []

    def global_value(self, name: str) -> Any:
        namespace = self.fn.__globals__
        value = namespace.get(name, _MISSING)
        self.dependencies.append((namespace, name, value))
        if value is _MISSING:
            namespace = self.fn.__builtins__
            value = namespace.get(name, _MISSING)
            self.dependencies.append((namespace, name, value))
        _require(value is not _MISSING)
        return value

    def atom(self, node: ast.AST) -> str | None:
        if isinstance(node, ast.Constant):
            _require(type(node.value) in (int, float, str, bool, type(None)))
            return "index" if type(node.value) is int else "static"
        if isinstance(node, ast.Name):
            if node.id in self.locals:
                return self.locals[node.id]
            value = self.global_value(node.id)
            if type(value) in (int, float, str, bool, type(None)):
                return "index" if type(value) is int else "static"
            if type(value) is tuple and all(
                type(v) in (int, float, str, bool) for v in cast(tuple[Any, ...], value)
            ):
                return "static"
            for name in ("DataType", "TensorArgType"):
                if value is self.trusted[name]:
                    return name
            raise _ImpureEntry
        if isinstance(node, (ast.Tuple, ast.List)):
            for value in node.elts:
                if isinstance(value, ast.Starred):
                    _require(self.expr(value.value) == "range")
                else:
                    _require(self.expr(value) in ("static", "index"))
            return "static"
        if isinstance(node, ast.Slice):
            _require(all(self.expr(v) == "index" for v in (node.lower, node.upper, node.step) if v))
            return "static"
        return None

    def expr(self, node: ast.AST) -> str:
        atom = self.atom(node)
        if atom is not None:
            return atom
        if isinstance(node, ast.BinOp):
            _require(isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)))
            kinds = (self.expr(node.left), self.expr(node.right))
            _require(all(k in ("static", "index") for k in kinds))
            return "index" if kinds == ("index", "index") else "static"
        if isinstance(node, ast.UnaryOp):
            _require(isinstance(node.op, (ast.USub, ast.UAdd, ast.Not)))
            kind = self.expr(node.operand)
            _require(kind in ("static", "index"))
            return "index" if kind == "index" and not isinstance(node.op, ast.Not) else "static"
        if isinstance(node, ast.Compare):
            return self.compare(node)
        if isinstance(node, ast.IfExp):
            return self.conditional(node)
        if isinstance(node, ast.BoolOp):
            _require(all(self.expr(v) in ("static", "index") for v in node.values))
            return "static"
        if isinstance(node, ast.Attribute):
            kind = self.expr(node.value)
            attributes = {
                ("tensor", "shape"): "shape",
                ("tensor", "byte_offset"): "index",
                ("buffer", "nbytes"): "index",
                ("member", "buffers"): "buffers",
                ("member", "device_ctx"): "index",
                ("orch", "_worker"): "worker",
            }
            if kind in ("DataType", "TensorArgType"):
                _require(node.attr in vars(self.trusted[kind]) and not node.attr.startswith("_"))
                return "static"
            _require((kind, node.attr) in attributes)
            return attributes[kind, node.attr]
        if isinstance(node, ast.Subscript):
            kind = self.expr(node.value)
            if kind == "tensor":
                self.basic_index(node.slice)
                return "tensor"
            _require(self.expr(node.slice) in ("static", "index"))
            if kind == "shape":
                _require(self.expr(node.slice) == "index")
                return "index"
            if kind == "tensors":
                _require(isinstance(node.slice, ast.Constant) and type(node.slice.value) is str)
                return "tensor"
            if kind == "present_column":
                _require(isinstance(node.slice, ast.Constant) and type(node.slice.value) is int)
                column_index = cast(ast.Constant, node.slice).value
                _require(column_index in (0, 1))
                return "rank_views" if column_index == 0 else "rank_args"
            if kind in ("rank_views", "rank_args"):
                _require(self.expr(node.slice) == "index")
                return "tensor" if kind == "rank_views" else "tensor_arg"
            result = {
                "static": "static",
                "domain": "member",
                "buffers": "buffer",
                "callables": "callable",
            }
            _require(kind in result)
            return result[kind]
        if isinstance(node, ast.Call):
            return self.call(node, statement=False)
        raise _ImpureEntry

    def column_guard(self, node: ast.AST) -> tuple[str, bool] | None:
        """Recognize only a validated rank column's None test, never tensor data."""
        if (
            isinstance(node, ast.Compare)
            and isinstance(node.left, ast.Name)
            and self.locals.get(node.left.id) in ("rank_column", "present_column", "absent_column")
            and len(node.ops) == len(node.comparators) == 1
            and isinstance(node.ops[0], (ast.Is, ast.IsNot))
            and isinstance(node.comparators[0], ast.Constant)
            and node.comparators[0].value is None
        ):
            return node.left.id, isinstance(node.ops[0], ast.IsNot)
        return None

    def compare(self, node: ast.Compare) -> str:
        if self.column_guard(node) is not None:
            return "static"
        kinds = [self.expr(n) for n in (node.left, *node.comparators)]
        if all(isinstance(op, (ast.Eq, ast.NotEq, ast.Is, ast.IsNot)) for op in node.ops):
            _require(all(k in ("static", "index", "buffer") for k in kinds))
        else:
            _require(all(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in node.ops))
            _require(all(k == "index" for k in kinds))
        return "static"

    def branch_locals(self, test: ast.AST, *, positive: bool) -> dict[str, str]:
        result = self.locals.copy()
        guard = self.column_guard(test)
        if guard is not None:
            name, present = guard
            result[name] = "present_column" if present == positive else "absent_column"
        return result

    def conditional(self, node: ast.IfExp) -> str:
        _require(self.expr(node.test) == "static")
        before = self.locals
        self.locals = self.branch_locals(node.test, positive=True)
        left = self.expr(node.body)
        self.locals = before
        self.locals = self.branch_locals(node.test, positive=False)
        right = self.expr(node.orelse)
        self.locals = before
        if left == right:
            return left
        # A rank-column preamble can decline the optimization. The two guarded
        # argument paths both describe the same rank view, possibly prepacked.
        if left == "rank_column" and isinstance(node.orelse, ast.Constant) and node.orelse.value is None:
            return "rank_column"
        if {left, right} == {"tensor", "tensor_arg"}:
            return "tensor_arg"
        raise _ImpureEntry

    def basic_index(self, node: ast.AST) -> None:
        # Lists, boolean masks and tensor indices allocate copies. Their contents
        # would become stale on replay even though no explicit tensor write exists.
        if isinstance(node, ast.Tuple):
            for index in node.elts:
                self.basic_index(index)
        elif isinstance(node, ast.Slice):
            self.expr(node)
        else:
            _require(self.expr(node) == "index")

    def call(self, node: ast.Call, *, statement: bool) -> str:
        _require(not any(isinstance(a, ast.Starred) for a in node.args))
        _require(all(k.arg is not None for k in node.keywords))
        args = [self.expr(a) for a in node.args]
        keywords = {k.arg: self.expr(k.value) for k in node.keywords}
        if isinstance(node.func, ast.Name) and node.func.id not in self.locals:
            value = self.global_value(node.func.id)
            name = next((n for n, obj in self.trusted.items() if obj is value), None)
            if name == "TaskArgs":
                _require(not statement and not args and not keywords)
                return "builder"
            if name in ("range", "CommBufferSpec"):
                _require(not statement and all(k in ("static", "index") for k in (*args, *keywords.values())))
                return "range" if name == "range" else "static"
            if name == "getattr":
                _require(not statement and not keywords and len(args) == 3)
                _require(args[0] == "tensor" and ast.literal_eval(node.args[1]) == "buffer")
                _require(isinstance(node.args[2], ast.Constant) and node.args[2].value is None)
                return "buffer"
            if name == "prepare_rank_column":
                _require(not self.depth and not statement and not keywords)
                _require(args == ["callables", "worker", "static", "tensor", "static"])
                return "rank_column"
            if name == "make_tensor_arg":
                _require(not statement and args == ["worker", "tensor"] and not keywords)
                return "tensor_arg"
            if name == "add_chip_tensor_arg":
                _require(statement and args[:2] == ["builder", "worker"])
                _require(len(args) >= 3 and args[2] in ("tensor", "tensor_arg"))
                _require(args[3:] == ["static", "callables", "static", "index"] and not keywords)
                return "effect"
            if name == "_submit_chip":
                _require(not self.depth and statement and not keywords)
                _require(args == ["orch", "callable", "builder", "config", "index"])
                return "effect"
            # Imported Python helpers are accepted only as builder statements.
            _require(statement and self.depth < 4 and "builder" in args)
            _require(all(k in ("builder", "worker", "tensor", "static", "index") for k in args))
            _require(not keywords)
            helper = _function_ast(value)
            _require(not helper.args.vararg and not helper.args.kwarg and not helper.args.kwonlyargs)
            formals = [*helper.args.posonlyargs, *helper.args.args]
            _require(len(formals) == len(args) and not helper.args.defaults)
            checker = _EntryValidator(value, self.params, self.trusted, self.depth + 1)
            checker.locals = {a.arg: k for a, k in zip(formals, args, strict=True)}
            checker.body(helper.body)
            self.dependencies.extend(checker.dependencies)
            return "effect"
        if isinstance(node.func, ast.Attribute):
            kind = self.expr(node.func.value)
            method = node.func.attr
            if kind == "builder" and method in ("add_tensor", "add_scalar"):
                _require(statement and not keywords)
                _require(
                    (method == "add_tensor" and args in (["tensor", "static"], ["tensor_arg", "static"]))
                    or (method == "add_scalar" and args in (["static"], ["index"]))
                )
                return "effect"
            if kind == "keep" and method == "append":
                _require(not self.depth and statement and len(args) == 1 and not keywords)
                _require(args[0] in ("builder", "tensor", "tensor_arg", "domain", "buffer"))
                return "effect"
            if kind == "buffer" and method == "tensor":
                _require(
                    not statement and not args and all(k in ("static", "index") for k in keywords.values())
                )
                _require(set(keywords) <= {"shapes", "dtype", "byte_offset"})
                return "tensor"
        raise _ImpureEntry

    def assign(self, target: ast.AST, kind: str) -> None:
        if isinstance(target, ast.Name):
            _require(target.id not in self.locals or self.locals[target.id] == kind)
            _require(kind not in ("orch", "tensors", "keep", "provider", "callables", "config", "worker"))
            self.locals[target.id] = kind
            return
        # Only frame-local generated view bindings can be skipped on replay.
        _require(not self.depth and isinstance(target, ast.Subscript))
        target = cast(ast.Subscript, target)
        _require(isinstance(target.value, ast.Name) and self.locals.get(target.value.id) == "tensors")
        _require(isinstance(target.slice, ast.Constant) and type(target.slice.value) is str)
        key = cast(str, cast(ast.Constant, target.slice).value)
        # The runner clears this frame-local dictionary before each dispatch;
        # only parameter keys bind caller-visible tensors. Named SSA locals and
        # generated slice temporaries can both hold views without changing outputs.
        _require(key not in self.params and kind == "tensor")

    def body(self, nodes: list[ast.stmt]) -> None:
        for node in nodes:
            if isinstance(node, ast.Assign):
                _require(len(node.targets) == 1)
                self.assign(node.targets[0], self.expr(node.value))
            elif isinstance(node, ast.Expr):
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    continue  # Docstring.
                _require(isinstance(node.value, ast.Call))
                self.call(cast(ast.Call, node.value), statement=True)
            elif isinstance(node, ast.For):
                _require(not self.depth and not node.orelse and self.expr(node.iter) == "range")
                previous = self.locals.copy()
                self.assign(node.target, "index")
                self.body(node.body)
                self.locals = previous
            elif isinstance(node, ast.With):
                _require(not self.depth and len(node.items) == 1)
                item = node.items[0]
                call = item.context_expr
                _require(isinstance(call, ast.Call))
                call = cast(ast.Call, call)
                # Provider selection is the only permitted orchestration call.
                _require(
                    ast.dump(call.func)
                    == ast.dump(ast.parse("_domain_provider or orch.allocate_domain", mode="eval").body)
                )
                _require(
                    self.locals.get("_domain_provider") == "provider" and self.locals.get("orch") == "orch"
                )
                _require(
                    not call.args
                    and all(
                        k.arg is not None and self.expr(k.value) in ("static", "index") for k in call.keywords
                    )
                )
                _require(isinstance(item.optional_vars, ast.Name))
                self.assign(cast(ast.Name, item.optional_vars), "domain")
                self.body(node.body)
            elif isinstance(node, ast.If):
                _require(self.depth > 0 or self.column_guard(node.test) is not None)
                _require(self.expr(node.test) == "static")
                before = self.locals
                self.locals = self.branch_locals(node.test, positive=True)
                self.body(node.body)
                left = self.locals
                self.locals = before
                self.locals = self.branch_locals(node.test, positive=False)
                self.body(node.orelse)
                # Restore nullable column types after merging the guarded paths.
                for name, kind in before.items():
                    if kind in ("rank_column", "present_column", "absent_column"):
                        left[name] = self.locals[name] = kind
                self.locals = {n: k for n, k in self.locals.items() if left.get(n) == k}
            elif isinstance(node, ast.Return):
                _require(node.value is None)
            else:
                raise _ImpureEntry


def _validate_entry(
    entry_fn: Any, param_infos: "Sequence[_ParamInfo]"
) -> list[tuple[dict[str, Any], str, Any]]:
    from simpler.task_interface import CommBufferSpec, DataType, TaskArgs, TensorArgType  # noqa: PLC0415

    from .distributed_runner import _submit_chip, add_chip_tensor_arg, prepare_rank_column  # noqa: PLC0415
    from .tensor_arg import make_tensor_arg  # noqa: PLC0415

    trusted = dict(
        TaskArgs=TaskArgs,
        CommBufferSpec=CommBufferSpec,
        DataType=DataType,
        TensorArgType=TensorArgType,
        make_tensor_arg=make_tensor_arg,
        add_chip_tensor_arg=add_chip_tensor_arg,
        prepare_rank_column=prepare_rank_column,
        _submit_chip=_submit_chip,
        range=range,
        getattr=getattr,
    )
    checker = _EntryValidator(entry_fn, {p.name for p in param_infos}, trusted)
    node = _function_ast(entry_fn)
    checker.locals = {
        "orch": "orch",
        "config": "config",
        "tensors": "tensors",
        "callables": "callables",
        "_keep": "keep",
        "world_size": "index",
        "_domain_provider": "provider",
    }
    formals = {a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)}
    _require(formals - {"_window_sources"} == {*checker.locals, "_args", "sub_ids"})
    checker.locals.update({name: "unsupported" for name in ("_args", "sub_ids", "_window_sources")})
    _require(not node.args.vararg and not node.args.kwarg and not node.args.defaults)
    _require(all(v is None or isinstance(v, ast.Constant) and v.value is None for v in node.args.kw_defaults))
    checker.body(node.body)
    return list({(id(ns), name): (ns, name, value) for ns, name, value in checker.dependencies}.values())


def _tensor_key(value: Any) -> tuple[Any, ...]:
    if type(value) in (DeviceTensor, MpiDeviceTensor, StackedDeviceTensor):
        return (id(value),)
    if type(value) is torch.Tensor and value.layout == torch.strided and value.is_shared():
        return (
            id(value),
            value.data_ptr(),
            value.untyped_storage()._cdata,
            value.shape,
            value.stride(),
            value.dtype,
        )
    raise TypeError("Unsupported static rank binding")


def _capture_binding(value: Any) -> tuple[tuple[Any, ...], Any]:
    if type(value) is list or type(value) is tuple:
        # Generated CommDomain frames bind one ordering tensor per rank. Save
        # a tuple of the original elements so later list edits cannot drop them.
        tensors = tuple(cast(Sequence[Any], value))
        return tuple(map(_tensor_key, tensors)), tensors
    return _tensor_key(value), value


@dataclass
class _Capture:
    orch: Any
    config: Any
    ranks: list[tuple[int, Any, Any]] = field(default_factory=list[tuple[int, Any, Any]])
    domains: dict[str, tuple[dict[str, Any], Any]] = field(
        default_factory=dict[str, tuple[dict[str, Any], Any]]
    )
    eligible: bool = True


@dataclass(frozen=True)
class _PreparedRun:
    ranks: tuple[tuple[int, Any, Any], ...]
    domains: tuple[tuple[dict[str, Any], Any], ...]
    keepalive: tuple[Any, ...]


_capture: ContextVar[_Capture | None] = ContextVar("static_rank_capture", default=None)


def record_chip_task(orch: Any, callable_id: Any, args: Any, config: Any, rank: int) -> None:
    """Record a task accepted by the ordinary Simpler submit path."""
    capture = _capture.get()
    if capture is None or not capture.eligible:
        return
    if capture.orch is not orch or capture.config is not config or rank != len(capture.ranks):
        capture.eligible = False
        return
    # Keep a native copy, independent of the mutable builder's lifetime.
    snapshot = args.snapshot_for_replay()
    if snapshot is None:
        capture.eligible = False
        return
    capture.ranks.append((rank, callable_id, snapshot))


class PreparedDecode:
    """One bounded cache per opted-in program on a persistent Worker."""

    def __init__(self, dependencies: Sequence[tuple[dict[str, Any], str, Any]] = ()) -> None:
        self._dependencies = tuple(dependencies)
        self._entries: OrderedDict[tuple[Any, ...], _PreparedRun] = OrderedDict()

    def clear(self) -> None:
        self._entries.clear()

    def submit(  # noqa: PLR0913 -- stable binding, descriptor replay and ordinary entry callback.
        self,
        orch: Any,
        config: Any,
        tensors: Mapping[str, Any],
        keepalive: list[Any],
        *,
        world_size: int,
        live_domains: Callable[[], Mapping[str, Any]],
        domain_prefix: str,
        provider: Callable[..., Any],
        entry: Callable[[Callable[..., Any]], None],
    ) -> None:
        if any(namespace.get(name, _MISSING) is not value for namespace, name, value in self._dependencies):
            self.clear()
            entry(provider)
            return
        try:
            bindings = {name: _capture_binding(value) for name, value in tensors.items()}
        except TypeError:
            entry(provider)
            return

        key = tuple((name, binding[0]) for name, binding in bindings.items())
        cached = self._entries.get(key)
        if cached is not None:
            if self._replay(cached, orch, config, provider, live_domains, domain_prefix):
                self._entries.move_to_end(key)
                keepalive.extend(cached.keepalive)
                return
            del self._entries[key]

        capture = _Capture(orch, config)

        def record_domain(**kwargs: Any) -> Any:
            lease = provider(**kwargs)
            capture.domains[str(kwargs["name"])] = (
                {**kwargs, "workers": tuple(kwargs["workers"]), "buffers": tuple(kwargs.get("buffers", ()))},
                lease.handle,
            )
            return lease

        start = len(keepalive)
        mark = _capture.set(capture)
        try:
            entry(record_domain)
        finally:
            _capture.reset(mark)
        if capture.eligible and len(capture.ranks) == world_size:
            if len(self._entries) == _CACHE_SIZE:
                self._entries.popitem(last=False)
            roots = tuple(root for _, root in bindings.values())
            self._entries[key] = _PreparedRun(
                tuple(capture.ranks), tuple(capture.domains.values()), (*roots, *keepalive[start:])
            )

    @staticmethod
    def _replay(  # noqa: PLR0913 -- current submission context and domain admission.
        cached: _PreparedRun,
        orch: Any,
        config: Any,
        provider: Callable[..., Any],
        live_domains: Callable[[], Mapping[str, Any]],
        domain_prefix: str,
    ) -> bool:
        if cached.domains:
            current = live_domains()
            if any(
                current.get(f"{domain_prefix}:{kwargs['name']}") is not handle
                for kwargs, handle in cached.domains
            ):
                return False
            # Re-enroll the windows in this run's completion fence, even when
            # the physical allocations and the argument descriptors match.
            for kwargs, handle in cached.domains:
                if provider(**kwargs).handle is not handle:
                    return False
        for rank, callable_id, args in cached.ranks:
            orch.submit_next_level(callable_id, args, config, worker=rank)
        return True


def load(param_infos: "Sequence[_ParamInfo]", entry_fn: Any) -> PreparedDecode | None:
    """Create a replay cache if the program and native arguments are eligible."""
    if all(info.shape is not None for info in param_infos):
        from simpler.task_interface import TaskArgs  # noqa: PLC0415

        if callable(getattr(TaskArgs, "snapshot_for_replay", None)):
            try:
                return PreparedDecode(_validate_entry(entry_fn, param_infos))
            except (OSError, TypeError, ValueError, SyntaxError, RecursionError, _ImpureEntry):
                return None
    return None
