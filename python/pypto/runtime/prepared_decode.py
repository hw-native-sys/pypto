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
import warnings
from collections import OrderedDict
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from types import FunctionType
from typing import TYPE_CHECKING, Any, Literal, cast

import torch

from .device_tensor import DeviceTensor, StackedDeviceTensor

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
            if kind == "orch" and method == "get_or_allocate_domain":
                _require(not self.depth and not statement and not args)
                _require(
                    set(keywords)
                    <= {"name", "members", "window_size", "buffers", "retain_after_run", "workspace_engines"}
                )
                _require({"name", "members", "window_size", "retain_after_run"} <= keywords.keys())
                _require(all(value in ("static", "index") for value in keywords.values()))
                return "domain"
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
    }
    formals = {a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)}
    optional = {"_window_sources", "persistent", "domain_prefix"}
    _require(formals - optional == {*checker.locals, "_args", "sub_ids"})
    checker.locals.update({name: "static" for name in formals & {"persistent", "domain_prefix"}})
    checker.locals.update({name: "unsupported" for name in ("_args", "sub_ids", "_window_sources")})
    _require(not node.args.vararg and not node.args.kwarg and not node.args.defaults)
    defaults = {"_window_sources": None, "persistent": True, "domain_prefix": ""}
    for formal, value in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True):
        if value is not None:
            _require(
                formal.arg in defaults
                and isinstance(value, ast.Constant)
                and value.value == defaults[formal.arg]
            )
    checker.body(node.body)
    return list({(id(ns), name): (ns, name, value) for ns, name, value in checker.dependencies}.values())


def _tensor_key(value: Any) -> tuple[Any, ...]:
    # DeviceTensor covers both pointer-backed and Direct MPI resident buffers.
    if type(value) in (DeviceTensor, StackedDeviceTensor):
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
    raise TypeError(
        f"unsupported binding {type(value).__name__}; expected shared CPU storage or a resident tensor"
    )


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
    refusal: str | None = None


@dataclass(frozen=True)
class _PreparedRun:
    ranks: tuple[tuple[int, Any, Any], ...]
    domains: tuple[tuple[dict[str, Any], Any], ...]
    keepalive: tuple[Any, ...]
    worker: Any  # Keeps the worker identity alive for the cache key.


_capture: ContextVar[_Capture | None] = ContextVar("static_rank_capture", default=None)


def record_chip_task(orch: Any, callable_id: Any, args: Any, config: Any, rank: int) -> None:
    """Record a task accepted by the ordinary Simpler submit path."""
    capture = _capture.get()
    if capture is None or capture.refusal is not None:
        return
    if capture.orch is not orch or capture.config is not config or rank != len(capture.ranks):
        capture.refusal = "capture needs one CHIP submission per rank in rank order"
        return
    # Keep a native copy, independent of the mutable builder's lifetime.
    snapshot = args.snapshot_for_replay()
    if snapshot is None:
        capture.refusal = (
            "Simpler declined a descriptor snapshot (for example, a remote sidecar or run-scoped argument)"
        )
        return
    capture.ranks.append((rank, callable_id, snapshot))


ReplayMode = Literal["auto", "capture", "replay"]


class _CaptureOrchestrator:
    """Record generated domain requests while Simpler owns their lifetime."""

    def __init__(self, orch: Any) -> None:
        self.orch = orch
        self.domains: dict[str, tuple[dict[str, Any], Any]] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self.orch, name)

    def get_or_allocate_domain(self, **kwargs: Any) -> Any:
        handle = self.orch.get_or_allocate_domain(**kwargs)
        self.domains[kwargs["name"]] = (
            {**kwargs, "members": tuple(kwargs["members"]), "buffers": tuple(kwargs.get("buffers", ()))},
            handle,
        )
        return handle


class PreparedDecode:
    """A bounded set of replay plans for one generated HOST entry."""

    def __init__(
        self, entry: Callable[..., None], dependencies: Sequence[tuple[dict[str, Any], str, Any]] = ()
    ) -> None:
        self._entry = entry
        self._dependencies = tuple(dependencies)
        self._entries: OrderedDict[tuple[Any, ...], _PreparedRun] = OrderedDict()
        self._reported: set[str] = set()

    def clear(self) -> None:
        """Release the descriptors and bindings retained by the plan."""
        self._entries.clear()

    def _report(self, reason: str) -> None:
        if reason not in self._reported:
            self._reported.add(reason)
            warnings.warn(f"Static rank replay unavailable: {reason}", RuntimeWarning, stacklevel=3)

    def submit(  # noqa: PLR0913 -- current HOST invocation plus the explicit replay mode.
        self,
        entry: Callable[..., None],
        orch: Any,
        args: Any,
        config: Any,
        bindings: dict[str, Any],
        mode: ReplayMode,
    ) -> None:
        """Execute the exported entry in capture, replay, or automatic mode."""
        if entry is not self._entry:
            raise ValueError("The replay plan was created for a different HOST entry")
        if mode not in ("auto", "capture", "replay"):
            raise ValueError(f"Unknown static rank replay mode: {mode!r}")

        reason = self._ineligible_reason(config, bindings)
        if reason is not None:
            if mode != "auto":
                raise ValueError(f"Static rank {mode} unavailable: {reason}")
            self._report(reason)
            entry(orch, args, config, **bindings)
            return

        try:
            tensor_bindings = {name: _capture_binding(value) for name, value in bindings["tensors"].items()}
        except TypeError as exc:
            if mode != "auto":
                raise ValueError(f"Static rank {mode} unavailable: {exc}") from exc
            self._report(str(exc))
            entry(orch, args, config, **bindings)
            return

        worker = getattr(orch, "_worker", orch)
        callables = bindings["callables"]
        transfer_contract = getattr(callables, "host_tensor_indices", {})
        key = (
            id(worker),
            bindings["world_size"],
            bindings.get("domain_prefix", ""),
            tuple(sorted((name, id(handle)) for name, handle in callables.items())),
            tuple(sorted(transfer_contract.items())),
            tuple(sorted((name, binding[0]) for name, binding in tensor_bindings.items())),
        )
        cached = self._entries.get(key) if mode != "capture" else None
        if cached is not None:
            if self._replay(cached, orch, config, worker):
                self._entries.move_to_end(key)
                bindings["_keep"].extend(cached.keepalive)
                return
            del self._entries[key]
        if mode == "replay":
            raise ValueError("No captured static rank plan matches this worker, domain, and argument binding")

        proxy = _CaptureOrchestrator(orch)
        capture = _Capture(proxy, config)
        start = len(bindings["_keep"])
        mark = _capture.set(capture)
        try:
            entry(proxy, args, config, **bindings)
        finally:
            _capture.reset(mark)
        if capture.refusal is not None or len(capture.ranks) != bindings["world_size"]:
            self._report(capture.refusal or "capture needs one CHIP submission per rank in rank order")
            return

        roots = tuple(root for _, root in tensor_bindings.values())
        self._entries[key] = _PreparedRun(
            tuple(capture.ranks),
            tuple(proxy.domains.values()),
            (*roots, *bindings["_keep"][start:]),
            worker,
        )
        self._entries.move_to_end(key)
        if len(self._entries) > _CACHE_SIZE:
            self._entries.popitem(last=False)

    def _ineligible_reason(self, config: Any, bindings: dict[str, Any]) -> str | None:
        if getattr(config, "output_prefix", None):
            return "DFX capture uses ordinary HOST dispatch"
        if not bindings.get("persistent", True):
            return "the HOST invocation must retain its domains"
        if bindings.get("sub_ids") or bindings.get("_window_sources"):
            return "SubWorkers and initialized windows require ordinary HOST dispatch"
        if any(namespace.get(name, _MISSING) is not value for namespace, name, value in self._dependencies):
            self.clear()
            return "validated HOST globals changed"
        return None

    @staticmethod
    def _replay(cached: _PreparedRun, orch: Any, config: Any, worker: Any) -> bool:
        if cached.domains:
            current = worker.live_domains
            if any(current.get(kwargs["name"]) is not handle for kwargs, handle in cached.domains):
                return False
            # Simpler must enroll retained windows in this run's completion fence.
            for kwargs, handle in cached.domains:
                if orch.get_or_allocate_domain(**kwargs) is not handle:
                    return False
        for rank, callable_id, args in cached.ranks:
            orch.submit_next_level(callable_id, args, config, worker=rank)
        return True


def static_rank_host_entry(entry: Callable[..., None]) -> Callable[..., None]:
    """Expose ordinary dispatch, capture and replay through one generated entry."""

    @wraps(entry)
    def invoke(
        orch: Any,
        _args: Any,
        config: Any,
        *,
        replay_plan: PreparedDecode | None = None,
        replay_mode: ReplayMode = "auto",
        **bindings: Any,
    ) -> None:
        if replay_plan is None:
            if replay_mode != "auto":
                raise ValueError("An explicit capture or replay mode requires a static rank replay plan")
            entry(orch, _args, config, **bindings)
        else:
            # Generated view names belong to this invocation. A direct Simpler
            # caller may reuse the same bindings dictionary across invocations.
            bindings["tensors"] = dict(bindings["tensors"])
            replay_plan.submit(entry, orch, _args, config, bindings, replay_mode)

    return invoke


def load(
    param_infos: "Sequence[_ParamInfo]",
    entry_fn: Any,
    *,
    strict: bool = False,
    has_external_effects: bool = False,
) -> PreparedDecode | None:
    """Validate the generated HOST body before enabling descriptor replay."""
    from simpler.task_interface import TaskArgs  # noqa: PLC0415

    body = getattr(entry_fn, "__wrapped__", None)
    if has_external_effects:
        reason = "external or initialized windows and SubWorkers require ordinary HOST dispatch"
    elif body is None:
        reason = "recompile the HOST artifact to expose capture and replay through its entry"
    elif any(info.shape is None for info in param_infos):
        reason = "static rank replay requires tensor parameters with static shapes"
    elif not callable(getattr(TaskArgs, "snapshot_for_replay", None)):
        reason = "the Simpler runtime lacks TaskArgs.snapshot_for_replay"
    else:
        try:
            return PreparedDecode(body, _validate_entry(body, param_infos))
        except (OSError, TypeError, ValueError, SyntaxError, RecursionError, _ImpureEntry):
            reason = "the generated HOST entry is outside the static rank dispatch subset"
    if strict:
        raise ValueError(f"Static rank replay unavailable: {reason}")
    warnings.warn(f"Static rank replay unavailable: {reason}", RuntimeWarning, stacklevel=2)
    return None
