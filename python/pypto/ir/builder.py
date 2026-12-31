# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
IR Builder for incremental IR construction with context management.

Provides a Pythonic API for building IR using context managers with
automatic span tracking via the inspect module.
"""

import builtins
import inspect
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any, Generic, Protocol, TypeVar

from pypto.pypto_core import DataType, ir
from pypto.pypto_core.ir import IRBuilder as CppIRBuilder

from .type import _merge_annotation_metadata
from .utils import _get_span_or_capture, _normalize_expr, _normalize_reg_block_stride, current_pinned_span


def _pinned_span_or_unknown(span: ir.Span | None) -> ir.Span:
    """Explicit span, else the pinned span, else ``Span.unknown()``.

    The direct begin/end primitives never walk the Python stack — a
    value-oriented frontend sits too many frames below the user's source
    for frame capture to land anywhere useful. Under tracing, however,
    the interpreter pins one span per instrumented row (the same pin
    ``_capture_call_span`` honors for single-line methods), and that pin is
    the structural node's location: resolving it here is what keeps a
    traced ``ForStmt``/``IfStmt``/``WhileStmt``/``ScopeStmt`` from degrading
    to unknown. The parser always passes explicit spans, so its behavior
    is unchanged.
    """
    if span is not None:
        return span
    pinned = current_pinned_span()
    return pinned if pinned is not None else ir.Span.unknown()


class IRBuilder:
    """IR Builder with context management and automatic span tracking.

    The IRBuilder provides a convenient API for building IR incrementally
    using context managers. Spans are automatically captured from the call
    site using Python's inspect module, or can be explicitly provided.

    Example:
        >>> ib = IRBuilder()
        >>> with ib.function("my_func") as f:
        ...     x = f.param("x", ir.ScalarType(ir.DataType.INT64))
        ...     y = f.param("y", ir.ScalarType(ir.DataType.INT64))
        ...     f.return_type(ir.ScalarType(ir.DataType.INT64))
        ...     result = ib.var("result", ir.ScalarType(ir.DataType.INT64))
        ...     ib.assign(result, ir.Add(x, y, ir.DataType.INT64, ir.Span.unknown()))
        >>> func = f.get_result()
    """

    def __init__(self) -> None:
        """Initialize the IR builder."""
        # Import here to avoid circular dependency

        self._builder = CppIRBuilder()
        self._begin_spans: dict[int, ir.Span] = {}  # Track begin spans for multi-line contexts
        self._ctx_counter = 0  # Counter for unique context IDs
        # Open ``ScopeKind``s (mirror of the C++ scope stack, tracked on the
        # Python side so a trace-protocol object can answer structural wrap
        # questions — e.g.
        # ``SplitAivContext`` deciding whether the bare top-level form needs an
        # enclosing InCore wrapper. The mirror is write-tracking only:
        # ``begin_scope``/``end_scope`` keep it balanced; it observes no C++
        # state (the C++ LIFO remains the source of truth).
        self._scope_kinds: list[ir.ScopeKind] = []
        # Per-open-scope MANUAL flag (``Runtime`` scopes only; ``False``
        # otherwise). The runtime forbids a MANUAL scope nested in another
        # MANUAL one and an AUTO scope nested in a MANUAL one, so a
        # trace-protocol object must be able to ask "is a MANUAL scope open
        # above me?" before it opens its own. Mirrors the AST parser's
        # ``_manual_scope_depth`` (tracked here because the open-scope stack
        # is the builder's, and an in-trace expansion borrows it).
        self._scope_manuals: list[bool] = []
        # Per-open-scope user-declared ``pl.split(...)`` mode (``None`` unless
        # the scope is an InCore opened with an explicit ``split=``). Mirrors
        # the AST parser's ``_incore_user_split``: a ``pl.split_aiv`` region
        # inside a scope that declared a function-level split is the loud
        # "mutually exclusive" rejection, and the literal ``SplitMode.NONE``
        # spelling is only observable here — in IR it is indistinguishable
        # from no split.
        self._incore_user_splits: list[ir.SplitMode | None] = []
        # The pre-emit hook: called before any operation that inserts a
        # statement into the current region or opens a nested region. The
        # tracing Sema installs it so a deferred declarable scope (a
        # ``pl.at`` / ``pl.spmd`` carrier awaiting the body's leading
        # ``pl.set_cache_policy(...)`` declarations) opens before the first
        # statement lands — attrs are fixed at ``begin_scope``, so the scope
        # must see every declaration first. Re-entrant calls (the hook itself
        # emits through this builder) are suppressed by ``_emitting``; the
        # hook is ``None`` on the parser frontend, which never defers.
        self._pre_emit_hook: Callable[[], None] | None = None
        self._emitting: bool = False

    def set_pre_emit_hook(self, hook: Callable[[], None] | None) -> None:
        """Install (or clear) the pre-emit hook — one trace driver, one Frame.

        The hook is called at most once per outermost emission and must not
        raise to skip an emission: it runs *before* the caller's statement is
        built, so an exception aborts the emission exactly as the caller's
        own failure would."""
        self._pre_emit_hook = hook

    def _pre_emit(self) -> None:
        """Run the pre-emit hook unless already inside one (or none installed)."""
        if self._pre_emit_hook is not None and not self._emitting:
            self._emitting = True
            try:
                self._pre_emit_hook()
            finally:
                self._emitting = False

    def innermost_scope_kind(self) -> ir.ScopeKind | None:
        """The innermost open scope's kind, or ``None`` outside any scope.

        A read over the Python-side mirror (``_scope_kinds``); used by the
        tracing Frame to route scope-level declarations to their owning
        scope."""
        return self._scope_kinds[-1] if self._scope_kinds else None

    # ========== Direct begin/end primitives (contextmanager-free) ==========
    #
    # The scope-creating ``@contextmanager`` forms below (``function``/
    # ``for_loop``/…) are thin wrappers over these primitives: they add the
    # parser-frontend's span-capture/combine + the ``<X>Builder`` handle +
    # ``_result`` bookkeeping. The tracing frontend's thin handles call these
    # directly (a ``span=None`` argument resolves through the pinned span —
    # the trace interpreter's per-row pin — before falling back to
    # ``Span.unknown()``; no ``inspect`` capture, no retained ctx — the C++
    # builder's LIFO tracks the open scope).

    def begin_function(
        self,
        name: str,
        span: ir.Span | None = None,
        type: ir.FunctionType = ir.FunctionType.Opaque,
        level: ir.Level | None = None,
        role: ir.Role | None = None,
        attrs: dict[str, Any] | None = None,
        requires_runtime_binding: bool = False,
        ir_stage: ir.FunctionIRStage = ir.FunctionIRStage.Functional,
    ) -> None:
        actual_span = _pinned_span_or_unknown(span)
        self._builder.begin_function(
            name, actual_span, type, level, role, attrs or {}, requires_runtime_binding, ir_stage
        )

    def end_function(self, span: ir.Span | None = None) -> ir.Function:
        return self._builder.end_function(_pinned_span_or_unknown(span))

    def begin_for_loop(
        self,
        loop_var: ir.Var,
        start: int | ir.Expr,
        stop: int | ir.Expr,
        step: int | ir.Expr,
        span: ir.Span | None = None,
        kind: ir.ForKind = ir.ForKind.Sequential,
        attrs: dict[str, object] | None = None,
        hardware_loop_policy: ir.HardwareLoopPolicy = ir.HardwareLoopPolicy.Auto,
    ) -> None:
        actual_span = _pinned_span_or_unknown(span)
        attrs_list = list((attrs or {}).items())
        self._pre_emit()
        self._builder.begin_for_loop(
            loop_var,
            _normalize_expr(start, actual_span),
            _normalize_expr(stop, actual_span),
            _normalize_expr(step, actual_span),
            actual_span,
            kind,
            attrs=attrs_list,
            hardware_loop_policy=hardware_loop_policy,
        )

    def end_for_loop(self, span: ir.Span | None = None) -> ir.ForStmt:
        return self._builder.end_for_loop(_pinned_span_or_unknown(span))

    def begin_while_loop(self, condition: int | ir.Expr, span: ir.Span | None = None) -> None:
        self._pre_emit()
        actual_span = _pinned_span_or_unknown(span)
        self._builder.begin_while_loop(_normalize_expr(condition, actual_span), actual_span)

    def end_while_loop(self, span: ir.Span | None = None) -> ir.WhileStmt:
        return self._builder.end_while_loop(_pinned_span_or_unknown(span))

    def begin_if(self, condition: int | ir.Expr, span: ir.Span | None = None) -> None:
        self._pre_emit()
        actual_span = _pinned_span_or_unknown(span)
        self._builder.begin_if(_normalize_expr(condition, actual_span), actual_span)

    def begin_else(self, span: ir.Span | None = None) -> None:
        self._pre_emit()
        self._builder.begin_else(_pinned_span_or_unknown(span))

    def end_if(self, span: ir.Span | None = None) -> ir.IfStmt:
        return self._builder.end_if(_pinned_span_or_unknown(span))

    def add_iter_arg(self, iter_arg: ir.IterArg) -> None:
        """Add a loop-carried ``iter_arg`` to the innermost open for loop
        (text-parser explicit declaration).

        For a while loop, use :meth:`add_while_iter_arg`.

        Mirrors ``ForLoopBuilder.iter_arg``'s C++ reach-in so the caller
        does not reach into ``_builder._builder``."""
        self._builder.add_iter_arg(iter_arg)

    def add_return_var(self, var: ir.Var) -> None:
        """Add a ``return_var`` to the innermost open for loop.

        For a while loop, use :meth:`add_while_return_var`.
        """
        self._builder.add_return_var(var)

    def add_if_return_var(self, var: ir.Var) -> None:
        """Add a ``return_var`` (phi output) to the innermost open ``if``
        (text-parser explicit phi declaration)."""
        self._builder.add_if_return_var(var)

    def add_while_iter_arg(self, iter_arg: ir.IterArg) -> None:
        """Add a loop-carried ``iter_arg`` to the innermost open ``while``
        (the explicit while-assembly channel).

        Distinct from ``add_iter_arg`` (which targets the ``ForLoopContext``):
        the C++ ``IRBuilder::AddWhileIterArg`` casts to ``WhileLoopContext``,
        so the for-loop API would be wrong for a while. The while-side C++
        and bindings already exist (``ir_builder.cpp``); this is only the
        Python wrapper the trace context manager needs."""
        self._builder.add_while_iter_arg(iter_arg)

    def add_while_return_var(self, var: ir.Var) -> None:
        """Add a ``return_var`` to the innermost open ``while`` (the explicit
        while-assembly result channel). See ``add_while_iter_arg``."""
        self._builder.add_while_return_var(var)

    def set_while_condition(self, condition: int | ir.Expr, span: ir.Span | None = None) -> None:
        """Update the innermost open ``while``'s condition (for explicit carry
        where the predicate references the just-attached ``IterArg``s)."""
        actual_span = _pinned_span_or_unknown(span)
        self._builder.set_while_loop_condition(_normalize_expr(condition, actual_span))

    def begin_scope(
        self,
        scope_kind: ir.ScopeKind,
        span: ir.Span | None = None,
        level: ir.Level | None = None,
        role: ir.Role | None = None,
        split: ir.SplitMode | None = None,
        name_hint: str = "",
        core_num: int | ir.Expr | None = None,
        sync_start: bool | None = None,
        manual: bool | None = None,
        attrs: list[tuple[str, Any]] | None = None,
    ) -> None:
        actual_span = _pinned_span_or_unknown(span)
        core_num_expr = _normalize_expr(core_num, actual_span) if core_num is not None else None
        attrs_list = list(attrs) if attrs is not None else []
        self._pre_emit()
        self._builder.begin_scope(
            scope_kind,
            actual_span,
            level,
            role,
            split,
            name_hint,
            core_num_expr,
            sync_start,
            manual,
            attrs_list,
        )
        self._scope_kinds.append(scope_kind)  # append only on C++ success (the mirror stays balanced)
        self._scope_manuals.append(bool(manual) if scope_kind is ir.ScopeKind.Runtime else False)
        self._incore_user_splits.append(split if scope_kind is ir.ScopeKind.InCore else None)

    def end_scope(
        self,
        span: ir.Span | None = None,
        devices: Sequence[int] = (),
        slots: Sequence[ir.WindowBuffer] = (),
        attrs: dict[str, Any] | list[tuple[str, Any]] | None = None,
        engines: Sequence[str] = (),
    ) -> ir.ScopeStmt:
        result = self._builder.end_scope(_pinned_span_or_unknown(span), devices, slots, attrs, engines)
        # Pop only on C++ success — the mirror must not report a scope closed
        # that the native builder rejected (mirrors begin_scope's discipline).
        if self._scope_kinds:
            self._scope_kinds.pop()
            self._scope_manuals.pop()
            self._incore_user_splits.pop()
        return result

    def is_inside_scope(self, scope_kind: ir.ScopeKind) -> bool:
        """Whether the current build position is nested inside an open scope
        of the given kind (the Python-side mirror of the C++ scope stack).
        Read by trace-protocol objects for wrap decisions — e.g.
        ``SplitAivContext.begin`` emitting the bare-top-level form inside a
        synthesized InCore wrapper unless already inside a CORE_GROUP InCore
        scope (mirrors the AST parser's ``_is_inside_scope``)."""
        return scope_kind in self._scope_kinds

    def is_inside_manual_scope(self) -> bool:
        """Whether the current build position is nested inside an open MANUAL
        runtime scope (``RuntimeScopeStmt(manual=True)``).

        A read over the Python-side mirror (``_scope_manuals``); the runtime
        forbids a MANUAL scope nested in another MANUAL one and an AUTO scope
        nested in a MANUAL one, so the trace-protocol scope descriptors gate on
        this before ``begin_scope``. The AST parser tracks the same fact as
        ``_manual_scope_depth``."""
        return any(self._scope_manuals)

    def enclosing_user_split(self) -> ir.SplitMode | None:
        """The user-declared ``pl.split(...)`` mode of any open InCore scope.

        A second mirror read for trace-protocol objects: the innermost open
        scope that declared a function-level split wins (nested scopes without
        one inherit the parser's state rather than clearing it). None means no
        open scope declared a split."""
        for mode in reversed(self._incore_user_splits):
            if mode is not None:
                return mode
        return None

    def begin_program(self, name: str, span: ir.Span | None = None) -> None:
        self._builder.begin_program(name, _pinned_span_or_unknown(span))

    def end_program(self, span: ir.Span | None = None) -> ir.Program:
        return self._builder.end_program(_pinned_span_or_unknown(span))

    # —— the function/program handle-methods the tracing frontend uses directly
    #    (the ``<X>Builder`` handles below delegate to these; no
    #    ``_builder._builder`` private-attr reach) ——
    def func_arg(
        self,
        name: str,
        type: ir.Type,
        span: ir.Span | None = None,
        direction: ir.ParamDirection = ir.ParamDirection.In,
    ) -> ir.Var:
        return self._builder.func_arg(name, type, _pinned_span_or_unknown(span), direction)

    def return_type(self, type: ir.Type) -> None:
        self._builder.return_type(type)

    def declare_function(self, name: str) -> ir.GlobalVar:
        return self._builder.declare_function(name)

    def add_function(self, func: ir.Function) -> None:
        self._builder.add_function(func)

    def get_global_var(self, name: str) -> ir.GlobalVar:
        return self._builder.get_global_var(name)

    @contextmanager
    def simt_scope(
        self,
        block_dims: Sequence[ir.Expr],
        span: ir.Span | None = None,
        *,
        private_scalars: Sequence[ir.Var] = (),
    ) -> Iterator[None]:
        """Build a transient SIMT region; captures are resolved before SSA."""
        span = _get_span_or_capture(span, frame_offset=2)
        self._builder.begin_simt_scope(block_dims, span)
        try:
            yield
        finally:
            self._builder.end_simt_scope(span, private_scalars)

    @contextmanager
    def reg_scope(self, span: ir.Span | None = None, *, auto_sync: bool = True) -> Iterator[None]:
        """Build a register region with implicit captures and no yields."""
        # The generator starts in contextlib.__enter__, one frame beyond the
        # usual wrapper caller. Skip that frame to retain the user's with line.
        begin_span = _get_span_or_capture(span, frame_offset=2)
        if type(auto_sync) is not bool:
            raise TypeError("reg_scope auto_sync must be a compile-time bool")
        with self.scope(ir.ScopeKind.Reg, begin_span, attrs=[("auto_sync", False)] if not auto_sync else []):
            yield

    def emit_reg_mem_bar(self, kind: str, span: ir.Span | None = None) -> None:
        """Emit an explicit UB ordering statement inside a register scope."""
        self._builder.emit_reg_mem_bar(kind, span or self._capture_call_span())

    def emit_reg(
        self,
        name: str,
        op_name: str,
        args: Sequence[ir.Expr],
        kwargs: dict[str, Any] | None = None,
        span: ir.Span | None = None,
    ) -> ir.Var:
        """Infer, validate and assign a register operation."""
        return self._builder.emit_reg(name, op_name, args, kwargs or {}, span or self._capture_call_span())

    def emit_reg_store(
        self,
        name: str,
        tile: ir.Expr,
        value: ir.Expr,
        offset: int | ir.Expr = 0,
        mask: ir.Expr | None = None,
        span: ir.Span | None = None,
        *,
        block_stride: int | None = None,
    ) -> ir.Var:
        """Assign a store result with the destination Tile type and storage."""
        span = span or self._capture_call_span()
        off = ir.ConstInt(offset, DataType.INDEX, span) if isinstance(offset, int) else offset
        return self._builder.emit_reg_store(
            name, tile, off, value, mask, span, block_stride=_normalize_reg_block_stride(block_stride)
        )

    # ========== Context Managers for Multi-line Constructs ==========

    @contextmanager
    def function(
        self,
        name: str,
        span: ir.Span | None = None,
        type: ir.FunctionType = ir.FunctionType.Opaque,
        level: ir.Level | None = None,
        role: ir.Role | None = None,
        attrs: dict[str, Any] | None = None,
        requires_runtime_binding: bool = False,
        ir_stage: ir.FunctionIRStage = ir.FunctionIRStage.Functional,
    ) -> Iterator["FunctionBuilder"]:
        """Context manager for building functions.

        Args:
            name: Function name
            span: Optional explicit span. If None, automatically captured from call site.
            type: Function type (default: Opaque)
            level: Hierarchy level (default: None)
            role: Function role (default: None)
            attrs: Function-level attributes dict (default: None)
            requires_runtime_binding: True for abstract SubWorkers (``...`` body)
                whose implementation is bound at runtime (default: False)
            ir_stage: Function body representation (default: Functional)

        Yields:
            FunctionBuilder: Helper object for building the function

        Example:
            >>> with ib.function("add") as f:
            ...     x = f.param("x", ir.ScalarType(ir.DataType.INT64))
            ...     f.return_type(ir.ScalarType(ir.DataType.INT64))
            >>> # With function type:
            >>> with ib.function("orchestrator", type=ir.FunctionType.Orchestration) as f:
            ...     pass
        """
        begin_span = _get_span_or_capture(span, frame_offset=2)
        ctx_id = self._ctx_counter
        self._ctx_counter += 1
        self._begin_spans[ctx_id] = begin_span

        self.begin_function(name, begin_span, type, level, role, attrs, requires_runtime_binding, ir_stage)
        builder_obj = FunctionBuilder(self)
        failed = False
        try:
            yield builder_obj
        except BaseException:
            failed = True
            raise
        finally:
            end_span = _get_span_or_capture(span, frame_offset=2)
            combined_span = self._combine_spans(self._begin_spans[ctx_id], end_span)
            try:
                result = self.end_function(combined_span)
                builder_obj._result = result
            except Exception:
                # A malformed append can stop parsing between init and flush.
                # Verifying that incomplete body during cleanup must not hide
                # the original type/argument diagnostic with a lifetime error.
                if not failed:
                    raise
            finally:
                del self._begin_spans[ctx_id]

    @contextmanager
    def for_loop(
        self,
        loop_var: ir.Var,
        start: int | ir.Expr,
        stop: int | ir.Expr,
        step: int | ir.Expr,
        span: ir.Span | None = None,
        kind: ir.ForKind = ir.ForKind.Sequential,
        attrs: dict[str, object] | None = None,
        hardware_loop_policy: ir.HardwareLoopPolicy = ir.HardwareLoopPolicy.Auto,
    ) -> Iterator["ForLoopBuilder"]:
        """Context manager for building for loops.

        Args:
            loop_var: Loop variable
            start: Start value (int or Expr)
            stop: Stop value (int or Expr)
            step: Step value (int or Expr)
            span: Optional explicit span. If None, automatically captured.
            kind: Loop kind (default: Sequential)
            attrs: Loop-level attributes (key-value metadata, default: empty)
            hardware_loop_policy: Auto (default) or Require. Require needs a Sequential
                loop inside RegScope, INDEX start=0 and step=1, and empty attrs.

        Yields:
            ForLoopBuilder: Helper object for building the loop

        Example:
            >>> i = ib.var("i", ir.ScalarType(ir.DataType.INT64))
            >>> with ib.for_loop(i, 0, 10, 1) as loop:
            ...     sum_iter = loop.iter_arg("sum", init_val)
        """
        begin_span = span if span is not None else self._capture_call_span()
        ctx_id = self._ctx_counter
        self._ctx_counter += 1
        self._begin_spans[ctx_id] = begin_span

        self.begin_for_loop(loop_var, start, stop, step, begin_span, kind, attrs, hardware_loop_policy)
        builder_obj = ForLoopBuilder(self)
        body_ok = False
        try:
            yield builder_obj
            body_ok = True
        finally:
            end_span = self._capture_call_span() if span is None else span
            combined_span = self._combine_spans(self._begin_spans[ctx_id], end_span)
            try:
                result = self.end_for_loop(combined_span)
                builder_obj._result = result
            except Exception:
                # The body already raised, so the loop was never completed and
                # end_for_loop's own consistency check (e.g. "N iteration
                # arguments but 0 return variables") is a symptom of that abort,
                # not the cause. Letting it escape here would replace the real
                # diagnostic -- which carries the user's source span -- with a
                # confusing one about loop structure.
                if body_ok:
                    raise
            finally:
                del self._begin_spans[ctx_id]

    @contextmanager
    def while_loop(
        self, condition: int | ir.Expr, span: ir.Span | None = None
    ) -> Iterator["WhileLoopBuilder"]:
        """Context manager for building while loops.

        Args:
            condition: Condition expression (int or Expr)
            span: Optional explicit span. If None, automatically captured.

        Yields:
            WhileLoopBuilder: Helper object for building the loop

        Example:
            >>> x = ib.var("x", ir.ScalarType(ir.DataType.INT64))
            >>> with ib.while_loop(ir.Lt(x, ir.ConstInt(10, ir.DataType.INT64, span), span)) as loop:
            ...     x_iter = loop.iter_arg("x_iter", x)
            ...     # ... loop body ...
        """
        begin_span = span if span is not None else self._capture_call_span()
        ctx_id = self._ctx_counter
        self._ctx_counter += 1
        self._begin_spans[ctx_id] = begin_span

        self.begin_while_loop(condition, begin_span)
        builder_obj = WhileLoopBuilder(self)
        body_ok = False
        try:
            yield builder_obj
            body_ok = True
        finally:
            end_span = self._capture_call_span() if span is None else span
            combined_span = self._combine_spans(self._begin_spans[ctx_id], end_span)
            try:
                result = self.end_while_loop(combined_span)
                builder_obj._result = result
            except Exception:
                # See for_loop: keep the body's diagnostic, not the structural
                # symptom end_while_loop reports for a loop that never finished.
                if body_ok:
                    raise
            finally:
                del self._begin_spans[ctx_id]

    @contextmanager
    def if_stmt(self, condition: int | ir.Expr, span: ir.Span | None = None) -> Iterator["IfStmtBuilder"]:
        """Context manager for building if statements.

        Args:
            condition: Condition expression (int or Expr)
            span: Optional explicit span. If None, automatically captured.

        Yields:
            IfStmtBuilder: Helper object for building the if statement

        Example:
            >>> with ib.if_stmt(condition) as if_builder:
            ...     # then branch
            ...     ib.assign(x, value)
            ...     if_builder.else_()
            ...     # else branch
            ...     ib.assign(x, other_value)
        """
        begin_span = span if span is not None else self._capture_call_span()
        ctx_id = self._ctx_counter
        self._ctx_counter += 1
        self._begin_spans[ctx_id] = begin_span

        self.begin_if(condition, begin_span)
        builder_obj = IfStmtBuilder(self)
        body_ok = False
        try:
            yield builder_obj
            body_ok = True
        finally:
            end_span = self._capture_call_span() if span is None else span
            combined_span = self._combine_spans(self._begin_spans[ctx_id], end_span)
            try:
                builder_obj._result = self.end_if(combined_span)
            except Exception:
                if body_ok:
                    raise
            finally:
                del self._begin_spans[ctx_id]

    @contextmanager
    def scope(
        self,
        scope_kind: ir.ScopeKind,
        span: ir.Span | None = None,
        level: ir.Level | None = None,
        role: ir.Role | None = None,
        split: ir.SplitMode | None = None,
        name_hint: str = "",
        core_num: int | ir.Expr | None = None,
        sync_start: bool | None = None,
        manual: bool | None = None,
        attrs: list[tuple[str, Any]] | None = None,
    ) -> Iterator["ScopeBuilder"]:
        """Context manager for building scope statements.

        Args:
            scope_kind: The kind of scope (e.g., ir.ScopeKind.InCore)
            span: Optional explicit span. If None, automatically captured.
            level: Hierarchy level (for ScopeKind.Hierarchy)
            role: Function role (for ScopeKind.Hierarchy)
            split: Split mode. Required for ScopeKind.SplitAiv. For ScopeKind.InCore
                it is the cross-core transfer mode, and omitting it is equivalent to
                passing ``ir.SplitMode.NONE`` — the node has a single encoding of
                "no split".
            name_hint: User-provided scope name hint (empty = auto-generate)
            core_num: SPMD block count for ScopeKind.Spmd scopes. Accepts a
                Python ``int`` (auto-wrapped as ``ir.ConstInt``) or any
                ``ir.Expr`` that folds to a positive integer.
            sync_start: Require sync-start for SPMD dispatch (for ScopeKind.Spmd scopes)

        Yields:
            ScopeBuilder: Helper object for building the scope statement

        Example:
            >>> with ib.scope(ir.ScopeKind.InCore) as scope_builder:
            ...     # InCore scope body
            ...     ib.assign(y, add_expr)
        """
        begin_span = span if span is not None else self._capture_call_span()
        ctx_id = self._ctx_counter
        self._ctx_counter += 1
        self._begin_spans[ctx_id] = begin_span

        self.begin_scope(
            scope_kind,
            begin_span,
            level,
            role,
            split,
            name_hint,
            core_num,
            sync_start,
            manual,
            attrs,
        )
        builder_obj = ScopeBuilder(self)
        try:
            yield builder_obj
        finally:
            end_span = self._capture_call_span() if span is None else span
            combined_span = self._combine_spans(self._begin_spans[ctx_id], end_span)
            result = self.end_scope(combined_span)
            builder_obj._result = result
            del self._begin_spans[ctx_id]

    @contextmanager
    def comm_domain_scope(
        self,
        devices: list[int],
        slots: list[ir.WindowBuffer],
        name_hint: str,
        span: ir.Span,
        attrs: list[tuple[str, Any]] | None = None,
        engines: list[str] | None = None,
    ) -> Iterator["ScopeBuilder"]:
        """Build a communication scope, reading its slots when the body is complete.

        The parser fills ``slots`` after parsing body-local allocation definitions.
        An empty ``devices`` list represents all runtime devices.

        Args:
            devices: Ordered device indices, or an empty list for all devices.
            slots: Window definitions, read on context exit.
            name_hint: Communication-domain name.
            span: Source span of the complete scope.
            attrs: Scope metadata, read on context exit.
            engines: Required async workspace engines.

        Yields:
            A builder exposing the completed scope after context exit.
        """
        self.begin_scope(ir.ScopeKind.CommDomain, span, name_hint=name_hint)
        builder_obj = ScopeBuilder(self)
        try:
            yield builder_obj
        finally:
            builder_obj._result = self.end_scope(span, devices, slots, attrs, engines or [])

    @contextmanager
    def program(self, name: str, span: ir.Span | None = None) -> Iterator["ProgramBuilder"]:
        """Context manager for building programs.

        Args:
            name: Program name
            span: Optional explicit span. If None, automatically captured.

        Yields:
            ProgramBuilder: Helper object for building the program

        Example:
            >>> with ib.program("my_program") as p:
            ...     # Declare functions up front
            ...     helper_gvar = p.declare_function("helper")
            ...
            ...     # Build function1
            ...     with ib.function("func1") as f:
            ...         # function body
            ...     func1 = f.get_result()
            ...     p.add_function(func1)
            ...
            ...     # Build function2
            ...     with ib.function("func2") as f:
            ...         # function body
            ...     func2 = f.get_result()
            ...     p.add_function(func2)
            >>> program = p.get_result()
        """
        begin_span = span if span is not None else self._capture_call_span()
        ctx_id = self._ctx_counter
        self._ctx_counter += 1
        self._begin_spans[ctx_id] = begin_span

        self.begin_program(name, begin_span)
        builder_obj = ProgramBuilder(self)
        try:
            yield builder_obj
        finally:
            end_span = self._capture_call_span() if span is None else span
            combined_span = self._combine_spans(self._begin_spans[ctx_id], end_span)
            result = self.end_program(combined_span)
            builder_obj._result = result
            del self._begin_spans[ctx_id]

    # ========== Single-line Methods with Optional Explicit Span ==========

    def var(self, name: str, type: ir.Type, span: ir.Span | None = None) -> ir.Var:
        """Create a variable with span from call site or explicit span.

        Args:
            name: Variable name
            type: Variable type
            span: Optional explicit span. If None, captured from call site.

        Returns:
            Var: The created variable
        """
        actual_span = span if span is not None else self._capture_call_span()
        return self._builder.var(name, type, actual_span)

    def add_function_attrs(self, attrs: dict[str, Any]) -> None:
        """Merge attributes into the function currently being built.

        Attributes normally arrive at :meth:`function`. A ``pl.func_attr({...})``
        body prologue is evaluated only after the parameters bind — which is what
        lets an attribute reference one — so it merges here instead.

        Args:
            attrs: Attribute dict to merge

        Raises:
            RuntimeError: If not inside a function context
            ValueError: If a key is already present (attrs are unique-keyed)
        """
        self._builder.add_function_attrs(attrs)

    def assign(
        self,
        var: ir.Var,
        value: int | float | ir.Expr,
        span: ir.Span | None = None,
    ) -> ir.AssignStmt:
        """Create assignment statement and emit it.

        Args:
            var: Variable to assign to (must be an ir.Var)
            value: Expression value (int, float, or Expr)
            span: Optional explicit span. If None, captured from call site.

        Returns:
            AssignStmt: The created assignment statement
        """
        self._pre_emit()
        actual_span = span if span is not None else self._capture_call_span()
        value_expr = _normalize_expr(value, actual_span)
        return self._builder.assign(var, value_expr, actual_span)

    def let(
        self,
        name: str,
        value: int | float | ir.Expr,
        type: ir.Type | None = None,
        span: ir.Span | None = None,
    ) -> ir.Var:
        """Create a variable and assign a value to it in one statement.

        This is a convenience method that combines var() and assign() for the
        common pattern of creating a variable and immediately assigning to it.

        The type is automatically inferred from the value expression. If an explicit
        type is provided, it overrides the inferred type — but must be the same type
        kind (e.g., TensorType can only override TensorType). This supports
        annotation-driven metadata like memref on Tile/Tensor types.

        For Call expressions with GlobalVar ops, the return type is automatically
        inferred from the function signature if available.

        Args:
            name: Variable name
            value: Expression value (int, float, or Expr)
            type: Optional type override. Must be same type kind as inferred type.
            span: Optional explicit span. If None, captured from call site.

        Returns:
            Var: The created variable

        Raises:
            TypeError: If override type is incompatible with inferred type

        Example:
            >>> # Type is inferred from the expression:
            >>> x = ib.let("x", 42)
            >>> # Override with compatible type (same kind, adds memref):
            >>> x = ib.let("x", expr, type=ir.TensorType([64], dt, memref))
            >>> # For function calls, type is auto-inferred from function signature:
            >>> result = ib.let("result", ir.Call(func_gvar, [x], span))
        """
        self._pre_emit()
        actual_span = span if span is not None else self._capture_call_span()
        value_expr = _normalize_expr(value, actual_span)

        # Auto-infer return type for Call expressions with GlobalVar
        if isinstance(value_expr, ir.Call) and isinstance(value_expr.op, ir.GlobalVar):
            # Check if the Call has UnknownType and we're inside a program
            if isinstance(value_expr.type, ir.UnknownType) and self._builder.in_program():
                # Try to get return types from the function signature
                return_types = self._builder.get_function_return_types(value_expr.op)
                if len(return_types) == 1:
                    # Recreate the Call with the correct return type
                    value_expr = ir.Call(value_expr.op, value_expr.args, return_types[0], actual_span)
                elif len(return_types) > 1:
                    raise ValueError(
                        f"Function '{value_expr.op.name}' returns {len(return_types)} values, "
                        f"but let() can only assign single return values. "
                        f"Use explicit tuple unpacking or multiple let() statements."
                    )

        # Infer type from the value expression
        inferred_type = value_expr.type

        # If explicit type is provided, validate compatibility then use as override.
        # Overrides are only allowed when:
        # - inferred type is unknown (no inference available), OR
        # - override type is the same kind as inferred type (e.g., TensorType→TensorType)
        # This prevents creating vars with incompatible declared types.
        if type is not None:
            if not isinstance(inferred_type, ir.UnknownType) and builtins.type(type) is not builtins.type(
                inferred_type
            ):
                raise TypeError(
                    f"Type override for '{name}' is incompatible: "
                    f"inferred {builtins.type(inferred_type).__name__} "
                    f"but override is {builtins.type(type).__name__}"
                )
            final_type = type
        else:
            final_type = inferred_type

        var = self._builder.var(name, final_type, actual_span)
        self._builder.assign(var, value_expr, actual_span)
        return var

    def make_tuple(
        self,
        elements: Sequence[ir.Expr | ir.Var],
        span: ir.Span | None = None,
    ) -> ir.MakeTuple:
        """Create a tuple construction expression.

        Args:
            elements: Expressions to be tuple elements
            span: Optional explicit span. If None, captured from call site.

        Returns:
            MakeTuple: The created tuple expression

        Example:
            >>> with builder.function("my_func") as func:
            ...     x = builder.func_arg("x", ir.ScalarType(DataType.INT64))
            ...     y = builder.func_arg("y", ir.ScalarType(DataType.FP32))
            ...     tuple_val = builder.make_tuple([x, y])
        """
        actual_span = span if span is not None else self._capture_call_span()
        return ir.MakeTuple(list(elements), actual_span)

    def set_yield(self, values: list[ir.Expr], span: ir.Span) -> None:
        """Set the current control-flow body results."""
        self._pre_emit()
        self._builder.set_yield(values, span)

    def emit(self, stmt: ir.Stmt) -> None:
        """Add a statement to the current context.

        Args:
            stmt: Statement to emit
        """
        self._pre_emit()
        self._builder.emit(stmt)

    def push_pending_leading_comments(self, comments: list[str]) -> None:
        """Push leading comments onto the pending stack.

        The DSL parser calls this before dispatching to a ``parse_*`` helper.
        Pair every push with exactly one ``pop_pending_leading_comments``.

        Args:
            comments: Comment lines (without leading ``#``)
        """
        self._builder.push_pending_leading_comments(comments)

    def pop_pending_leading_comments(self) -> list[str]:
        """Pop the top pending entry, returning whatever stayed unconsumed.

        Returns ``[]`` when the matching emit already consumed the queue.
        """
        return self._builder.pop_pending_leading_comments()

    def return_stmt(
        self,
        values: int | float | ir.Expr | Sequence[int | float | ir.Expr] | None = None,
        span: ir.Span | None = None,
    ) -> ir.ReturnStmt:
        """Create return statement and emit it.

        Args:
            values: Expression value(s) to return. Can be:
                   - None for empty return
                   - Single expression (int, float, or Expr)
                   - List of expressions (int, float, or Expr)
            span: Optional explicit span. If None, captured from call site.

        Returns:
            ReturnStmt: The created return statement
        """
        self._pre_emit()
        actual_span = span if span is not None else self._capture_call_span()

        # Normalize values to list and convert each element
        if values is None:
            value_list = []
        elif isinstance(values, Sequence):
            value_list = [_normalize_expr(v, actual_span) for v in values]
        else:
            value_list = [_normalize_expr(values, actual_span)]

        return self._builder.return_(value_list, actual_span)

    def eval_stmt(
        self,
        expr: int | float | ir.Expr,
        span: ir.Span | None = None,
    ) -> ir.EvalStmt:
        """Create evaluation statement and emit it.

        Evaluation statements execute expressions for their side effects,
        discarding any return value. Useful for operations like barriers,
        synchronization primitives, or other side-effect-only operations.

        Args:
            expr: Expression to evaluate (int, float, or Expr)
            span: Optional explicit span. If None, captured from call site.

        Returns:
            EvalStmt: The created evaluation statement
        """
        self._pre_emit()
        actual_span = span if span is not None else self._capture_call_span()
        expr_normalized = _normalize_expr(expr, actual_span)
        stmt = ir.EvalStmt(expr_normalized, actual_span)
        self._builder.emit(stmt)
        return stmt

    def break_stmt(self, span: ir.Span | None = None) -> ir.BreakStmt:
        """Create break statement and emit it.

        Args:
            span: Optional explicit span. If None, captured from call site.

        Returns:
            The created break statement.
        """
        self._pre_emit()
        actual_span = span if span is not None else self._capture_call_span()
        stmt = ir.BreakStmt(actual_span)
        self._builder.emit(stmt)
        return stmt

    def continue_stmt(self, span: ir.Span | None = None) -> ir.ContinueStmt:
        """Create continue statement and emit it.

        Args:
            span: Optional explicit span. If None, captured from call site.

        Returns:
            The created continue statement.
        """
        self._pre_emit()
        actual_span = span if span is not None else self._capture_call_span()
        stmt = ir.ContinueStmt(actual_span)
        self._builder.emit(stmt)
        return stmt

    def inline_stmt(
        self,
        body: str,
        language: ir.InlineLanguage = ir.InlineLanguage.Python,
        span: ir.Span | None = None,
    ) -> ir.InlineStmt:
        """Create an inline statement carrying a verbatim source body and emit it.

        Args:
            body: Verbatim source text (e.g. a SubWorker's Python body).
            language: Language of ``body``. Defaults to Python.
            span: Optional explicit span. If None, captured from call site.

        Returns:
            The created inline statement.
        """
        self._pre_emit()
        actual_span = span if span is not None else self._capture_call_span()
        stmt = ir.InlineStmt(body, language, actual_span)
        self._builder.emit(stmt)
        return stmt

    # ========== Context State Queries ==========

    def in_function(self) -> bool:
        """Check if currently inside a function."""
        return self._builder.in_function()

    def in_loop(self) -> bool:
        """Check if currently inside a for loop."""
        return self._builder.in_loop()

    def in_if(self) -> bool:
        """Check if currently inside an if statement."""
        return self._builder.in_if()

    # ========== Type and MemRef Creation Helpers ==========

    def memref(
        self,
        memory_space_or_addr: ir.MemorySpace | int | ir.Expr,
        addr_or_size: int | ir.Expr,
        size_or_id: int,
        id: int | None = None,
        span: ir.Span | None = None,
    ) -> ir.MemRef:
        """Create a MemRef with normalized address expression.

        Args:
            memory_space_or_addr: Address expression, or legacy memory-space hint
            addr_or_size: Address expression or size in bytes
            size_or_id: Size in bytes or MemRef id
            id: Unique identifier for this MemRef when using the legacy signature
            span: Optional explicit span. If None, captured from call site.

        Returns:
            MemRef: The created memory reference

        Example:
            >>> addr = ir.ConstInt(0x1000, DataType.INT64, ir.Span.unknown())
            >>> memref = ib.memref(ir.MemorySpace.DDR, addr, 1024, 0)
        """
        actual_span = span if span is not None else self._capture_call_span()
        if isinstance(memory_space_or_addr, ir.MemorySpace):
            addr_expr = _normalize_expr(addr_or_size, actual_span)
            if id is None:
                raise TypeError("IRBuilder.memref(memory_space, addr, size, id) requires an explicit id")
            return ir.MemRef(memory_space_or_addr, addr_expr, size_or_id, id, actual_span)

        if id is not None:
            raise TypeError(
                "IRBuilder.memref(addr, size, id) accepts exactly three positional arguments; "
                "pass span via `span=`"
            )
        if not isinstance(addr_or_size, int):
            raise TypeError("IRBuilder.memref(addr, size, id) requires an integer size")
        if not isinstance(memory_space_or_addr, int):
            raise TypeError("IRBuilder.memref(addr, size, id) requires an integer addr")
        return ir.MemRef(memory_space_or_addr, addr_or_size, size_or_id, actual_span)

    def tile_view(
        self,
        valid_shape: Sequence[int | ir.Expr],
        stride: Sequence[int | ir.Expr],
        start_offset: int | ir.Expr,
        blayout: ir.TileLayout = ir.TileLayout.row_major,
        slayout: ir.TileLayout = ir.TileLayout.none_box,
        fractal: int = 512,
        pad: ir.PadValue = ir.PadValue.null,
        span: ir.Span | None = None,
        compact: ir.CompactMode = ir.CompactMode.null,
    ) -> ir.TileView:
        """Create a TileView with normalized expressions.

        Args:
            valid_shape: Valid shape dimensions (list of int or Expr)
            stride: Stride for each dimension (list of int or Expr)
            start_offset: Starting offset (int or Expr)
            blayout: Block layout (default: row_major)
            slayout: Scatter layout (default: none_box)
            fractal: Fractal size in bytes, not elements (default: 512)
            pad: Pad mode (default: null)
            span: Optional explicit span. If None, captured from call site.
            compact: Partial-tile compact mode (default: null)

        Returns:
            TileView: The created tile view

        Example:
            >>> valid_shape = [16, 16]
            >>> stride = [1, 16]
            >>> start_offset = 0
            >>> tv = ib.tile_view(valid_shape, stride, start_offset)
        """
        actual_span = span if span is not None else self._capture_call_span()
        valid_shape_exprs = [_normalize_expr(dim, actual_span) for dim in valid_shape]
        stride_exprs = [_normalize_expr(s, actual_span) for s in stride]
        start_offset_expr = _normalize_expr(start_offset, actual_span)
        return ir.TileView(
            valid_shape_exprs,
            stride_exprs,
            start_offset_expr,
            blayout,
            slayout,
            fractal,
            pad,
            compact,
        )

    def tensor_view(
        self,
        stride: Sequence[int | ir.Expr],
        layout: ir.TensorLayout,
        span: ir.Span | None = None,
    ) -> ir.TensorView:
        """Create a TensorView with normalized stride expressions.

        Args:
            stride: Stride for each dimension (list of int or Expr)
            layout: Tensor layout type (ND, DN, or NZ)
            span: Optional explicit span. If None, captured from call site.

        Returns:
            TensorView: The created tensor view

        Example:
            >>> stride = [1, 256]
            >>> tv = ib.tensor_view(stride, ir.TensorLayout.ND)
        """
        actual_span = span if span is not None else self._capture_call_span()
        stride_exprs = [_normalize_expr(s, actual_span) for s in stride]
        return ir.TensorView(stride_exprs, layout)

    def tensor_type(
        self,
        shape: Sequence[int | ir.Expr],
        dtype: DataType,
        memref: ir.MemRef | None = None,
        tensor_view: ir.TensorView | None = None,
        span: ir.Span | None = None,
    ) -> ir.TensorType:
        """Create a TensorType with normalized shape, optional memref and tensor_view.

        Args:
            shape: Shape dimensions (list of int or Expr)
            dtype: Element data type
            memref: Optional memory reference
            tensor_view: Optional tensor view information
            span: Optional explicit span. If None, captured from call site.

        Returns:
            TensorType: The created tensor type

        Example:
            >>> # Simple tensor type
            >>> tensor_t = ib.tensor_type([64, 128], DataType.FP32)
            >>> # Tensor type with memref
            >>> memref = ib.memref(ir.MemorySpace.DDR, 0x1000, 1024)
            >>> tensor_t = ib.tensor_type([64, 128], DataType.FP32, memref=memref)
            >>> # Tensor type with tensor_view
            >>> tv = ib.tensor_view([1, 64], ir.TensorLayout.ND)
            >>> tensor_t = ib.tensor_type([64, 128], DataType.FP32, tensor_view=tv)
        """
        actual_span = span if span is not None else self._capture_call_span()
        shape_exprs = [_normalize_expr(dim, actual_span) for dim in shape]
        return ir.TensorType(shape_exprs, dtype, memref, tensor_view)

    def tile_type(
        self,
        shape: Sequence[int | ir.Expr],
        dtype: DataType,
        memref: ir.MemRef | None = None,
        tile_view: ir.TileView | None = None,
        memory_space: ir.MemorySpace | None = None,
        span: ir.Span | None = None,
    ) -> ir.TileType:
        """Create a TileType with normalized shape, optional memref and tile_view.

        Args:
            shape: Shape dimensions (list of int or Expr)
            dtype: Element data type
            memref: Optional memory reference
            tile_view: Optional tile view information
            memory_space: Optional memory space for the tile type; required when memref is provided
            span: Optional explicit span. If None, captured from call site.

        Returns:
            TileType: The created tile type

        Example:
            >>> # Simple tile type
            >>> tile_t = ib.tile_type([16, 16], DataType.FP16)
            >>> # Tile type with memref and tile_view
            >>> memref = ib.memref(ir.MemorySpace.Left, 0, 512)
            >>> tv = ib.tile_view([16, 16], [1, 16], 0)
            >>> tile_t = ib.tile_type([16, 16], DataType.FP16, memref=memref, tile_view=tv)
        """
        actual_span = span if span is not None else self._capture_call_span()
        shape_exprs = [_normalize_expr(dim, actual_span) for dim in shape]
        return ir.TileType(shape_exprs, dtype, memref, tile_view, memory_space)

    # ========== Private Span Tracking Helpers ==========

    def _capture_call_span(self) -> ir.Span:
        """Pinned span, else the immediate caller's location.

        A pinned span (the DSL parser per DSL call, the trace interpreter
        per instrumented row) wins: in traced execution the two-frame
        caller is framework plumbing (the language Sema), so the grab would
        attribute IR statements to the wrong file.

        Returns:
            Span: Source location of the caller
        """
        pinned = current_pinned_span()
        if pinned is not None:
            return pinned
        # Go back 2 frames:
        # frame 0 = _capture_call_span
        # frame 1 = our wrapper method (var, assign, etc.)
        # frame 2 = user's code (what we want)
        frame = inspect.currentframe()
        if frame is not None and frame.f_back is not None:
            frame = frame.f_back.f_back
        if frame is not None:
            info = inspect.getframeinfo(frame)
            return ir.Span(info.filename, info.lineno, -1)
        return ir.Span.unknown()

    def _combine_spans(self, begin: ir.Span, end: ir.Span) -> ir.Span:
        """Combine begin and end spans into a multi-line span.

        Args:
            begin: Begin span (from context enter)
            end: End span (from context exit)

        Returns:
            Span: Combined span covering the range
        """
        return ir.Span(
            begin.filename,
            begin.begin_line,
            begin.begin_column,
            end.begin_line,
            end.begin_column,
        )


class FunctionBuilder:
    """Helper for building functions within a function context."""

    def __init__(self, builder: IRBuilder) -> None:
        """Initialize function builder.

        Args:
            builder: Parent IR builder
        """
        self._builder = builder
        self._result: ir.Function | None = None

    def param(
        self,
        name: str,
        type: ir.Type,
        span: ir.Span | None = None,
        direction: ir.ParamDirection = ir.ParamDirection.In,
    ) -> ir.Var:
        """Add function parameter.

        Args:
            name: Parameter name
            type: Parameter type
            span: Optional explicit span. If None, captured from call site.
            direction: Parameter direction (default: In)

        Returns:
            Var: The parameter variable
        """
        actual_span = span if span is not None else self._builder._capture_call_span()
        return self._builder.func_arg(name, type, actual_span, direction)

    def return_type(self, type: ir.Type) -> None:
        """Add return type to the function.

        Args:
            type: Return type
        """
        self._builder.return_type(type)

    def get_result(self) -> ir.Function:
        """Get the built Function.

        Returns:
            Function: The completed function IR node (or None if not yet finalized)
        """
        assert self._result is not None
        return self._result


class _HasReturnVars(Protocol):
    """The statement kinds a completed host builder holds in ``_result``."""

    @property
    def return_vars(self) -> Sequence[ir.Var]: ...


_ResultStmtT = TypeVar("_ResultStmtT", bound=_HasReturnVars)


class _ReturnVarsAccessor(Generic[_ResultStmtT]):
    """Mixin: ``output()`` / ``outputs()`` over a completed statement's return vars.

    Host builders (for / while / if) set the class attribute ``_result_kind``
    (e.g. ``"for loop"``) and, once built, hold the statement in ``self._result``
    with a ``return_vars`` sequence. The generic parameter is the concrete
    statement kind, so each subclass's ``_result`` stays precisely typed.
    """

    _result_kind: str
    _result: _ResultStmtT | None

    def output(self, index: int = 0) -> ir.Var:
        """Return a single return variable by index (default 0).

        Raises:
            RuntimeError: If the statement is not yet complete.
            IndexError: If ``index`` is out of range.
        """
        if self._result is None:
            raise RuntimeError(f"{self._result_kind.capitalize()} not yet complete")
        if index >= len(self._result.return_vars):
            raise IndexError(
                f"Return variable index {index} out of range "
                f"({self._result_kind} has {len(self._result.return_vars)} return vars)"
            )
        return self._result.return_vars[index]

    def outputs(self) -> list[ir.Var]:
        """Return all return variables as a list.

        Raises:
            RuntimeError: If the statement is not yet complete.
        """
        if self._result is None:
            raise RuntimeError(f"{self._result_kind.capitalize()} not yet complete")
        return list(self._result.return_vars)


class ForLoopBuilder(_ReturnVarsAccessor[ir.ForStmt]):
    """Helper for building for loops within a loop context."""

    _result_kind = "for loop"

    def __init__(self, builder: IRBuilder) -> None:
        """Initialize for loop builder.

        Args:
            builder: Parent IR builder
        """
        self._builder = builder
        self._result: ir.ForStmt | None = None
        self._iter_args: list[ir.IterArg] = []  # Track iter_args for type inference
        self._return_var_count = 0  # Track number of return_vars added

    def iter_arg(
        self,
        name: str,
        init_value: int | float | ir.Expr,
        type: ir.Type | None = None,
        span: ir.Span | None = None,
    ) -> ir.IterArg:
        """Add iteration argument (loop-carried value).

        The type is automatically inferred from the init_value expression. If an explicit
        type is provided, it is used to validate that the inferred type matches.

        Args:
            name: Iteration argument name
            init_value: Initial value (int, float, or Expr)
            type: Optional type for validation. If provided, must match the inferred type.
            span: Optional explicit span. If None, captured from call site.

        Returns:
            IterArg: The iteration argument variable

        Raises:
            ValueError: If explicit type is provided and doesn't match inferred type

        Example:
            >>> # Type is inferred from the initial value:
            >>> sum_iter = loop.iter_arg("sum", 0)
            >>> # Or with explicit type validation:
            >>> sum_iter = loop.iter_arg("sum", 0, type=ir.ScalarType(ir.DataType.INT64))
        """
        actual_span = span if span is not None else self._builder._capture_call_span()
        init_expr = _normalize_expr(init_value, actual_span)

        # Infer type from the init_value expression
        inferred_type = init_expr.type

        # If explicit type is provided, validate it matches the inferred type
        if type is not None and ir._without_type_memref(type) != ir._without_type_memref(inferred_type):
            raise ValueError(
                f"Type mismatch in iter_arg for '{name}':\n"
                f"  Inferred type: {inferred_type}\n"
                f"  Provided type: {type}"
            )
        final_type = inferred_type

        iter_arg = ir.IterArg(name, final_type, init_expr, actual_span)
        self._builder._builder.add_iter_arg(iter_arg)
        self._iter_args.append(iter_arg)  # Track for return_var type inference
        return iter_arg

    def return_var(self, name: str, type: ir.Type | None = None, span: ir.Span | None = None) -> ir.Var:
        """Add return variable to capture final iteration value.

        The type can be automatically inferred from the corresponding iter_arg (by index).
        If explicit type is provided, it is used to validate against the inferred type.

        Args:
            name: Return variable name
            type: Optional type. If None, inferred from corresponding iter_arg by index.
            span: Optional explicit span. If None, captured from call site.

        Returns:
            Var: The return variable

        Raises:
            ValueError: If type cannot be inferred or provided type doesn't match

        Example:
            >>> # Type is inferred from corresponding iter_arg:
            >>> sum_final = loop.return_var("sum_final")
            >>> # Or with explicit type validation:
            >>> sum_final = loop.return_var("sum_final", type=ir.ScalarType(ir.DataType.INT64))
        """
        actual_span = span if span is not None else self._builder._capture_call_span()

        # Try to infer type from corresponding iter_arg by index
        inferred_type = None
        if self._return_var_count < len(self._iter_args):
            inferred_type = self._iter_args[self._return_var_count].type

        # Determine final type
        if type is None:
            if inferred_type is None:
                raise ValueError(
                    f"Cannot infer type for return_var '{name}': "
                    f"no corresponding iter_arg found. Please provide explicit type."
                )
            final_type = inferred_type
        else:
            if inferred_type is not None:
                type = _merge_annotation_metadata(type, inferred_type)
            # Validate provided type if we have inferred type
            if inferred_type is not None and ir._without_type_memref(type) != ir._without_type_memref(
                inferred_type
            ):
                raise ValueError(
                    f"Type mismatch in return_var '{name}':\n"
                    f"  Inferred type (from iter_arg): {inferred_type}\n"
                    f"  Provided type: {type}"
                )
            final_type = type

        var = ir.Var(name, final_type, actual_span)
        self._builder._builder.add_return_var(var)
        self._return_var_count += 1
        return var

    def get_result(self) -> ir.ForStmt:
        """Get the built ForStmt.

        Returns:
            ForStmt: The completed for loop IR node
        """
        assert self._result is not None
        return self._result


class WhileLoopBuilder(_ReturnVarsAccessor[ir.WhileStmt]):
    """Helper for building while loops within a loop context."""

    _result_kind = "while loop"

    def __init__(self, builder: IRBuilder) -> None:
        """Initialize while loop builder.

        Args:
            builder: Parent IR builder
        """
        self._builder = builder
        self._result: ir.WhileStmt | None = None
        self._iter_args: list[ir.IterArg] = []  # Track iter_args for type inference
        self._return_var_count = 0  # Track number of return_vars added

    def iter_arg(
        self,
        name: str,
        init_value: int | float | ir.Expr,
        type: ir.Type | None = None,
        span: ir.Span | None = None,
    ) -> ir.IterArg:
        """Add iteration argument (loop-carried value).

        The type is automatically inferred from the init_value expression. If an explicit
        type is provided, it is used to validate that the inferred type matches.

        Args:
            name: Iteration argument name
            init_value: Initial value (int, float, or Expr)
            type: Optional type for validation. If provided, must match the inferred type.
            span: Optional explicit span. If None, captured from call site.

        Returns:
            IterArg: The iteration argument variable

        Raises:
            ValueError: If explicit type is provided and doesn't match inferred type

        Example:
            >>> # Type is inferred from the initial value:
            >>> x_iter = loop.iter_arg("x_iter", x_0)
            >>> # Or with explicit type validation:
            >>> x_iter = loop.iter_arg("x_iter", x_0, type=ir.ScalarType(ir.DataType.INT64))
        """
        actual_span = span if span is not None else self._builder._capture_call_span()
        init_expr = _normalize_expr(init_value, actual_span)

        # Infer type from the init_value expression
        inferred_type = init_expr.type

        # If explicit type is provided, validate it matches the inferred type
        if type is not None and ir._without_type_memref(type) != ir._without_type_memref(inferred_type):
            raise ValueError(
                f"Type mismatch in iter_arg for '{name}':\n"
                f"  Inferred type: {inferred_type}\n"
                f"  Provided type: {type}"
            )
        final_type = inferred_type

        iter_arg = ir.IterArg(name, final_type, init_expr, actual_span)
        self._builder._builder.add_while_iter_arg(iter_arg)
        self._iter_args.append(iter_arg)  # Track for return_var type inference
        return iter_arg

    def set_condition(self, condition: int | ir.Expr) -> None:
        """Set the condition for the while loop.

        Used to update the loop condition after setting up iter_args. This allows
        the condition to reference iter_arg variables.

        Args:
            condition: Condition expression (int or Expr)

        Example:
            >>> with ib.while_loop(ir.ConstBool(True, span), span) as loop:
            ...     x_iter = loop.iter_arg("x", x_0)
            ...     loop.set_condition(ir.Lt(x_iter, ir.ConstInt(10, ir.DataType.INT64, span), span))
        """
        actual_span = self._builder._capture_call_span()
        condition_expr = _normalize_expr(condition, actual_span)
        self._builder._builder.set_while_loop_condition(condition_expr)

    def return_var(self, name: str, type: ir.Type | None = None, span: ir.Span | None = None) -> ir.Var:
        """Add return variable to capture final iteration value.

        The type can be automatically inferred from the corresponding iter_arg (by index).
        If explicit type is provided, it is used to validate against the inferred type.

        Args:
            name: Return variable name
            type: Optional type. If None, inferred from corresponding iter_arg by index.
            span: Optional explicit span. If None, captured from call site.

        Returns:
            Var: The return variable

        Raises:
            ValueError: If type cannot be inferred or provided type doesn't match

        Example:
            >>> # Type is inferred from corresponding iter_arg:
            >>> x_final = loop.return_var("x_final")
            >>> # Or with explicit type validation:
            >>> x_final = loop.return_var("x_final", type=ir.ScalarType(ir.DataType.INT64))
        """
        actual_span = span if span is not None else self._builder._capture_call_span()

        # Try to infer type from corresponding iter_arg by index
        inferred_type = None
        if self._return_var_count < len(self._iter_args):
            inferred_type = self._iter_args[self._return_var_count].type

        # Determine final type
        if type is None:
            if inferred_type is None:
                raise ValueError(
                    f"Cannot infer type for return_var '{name}': "
                    f"no corresponding iter_arg found. Please provide explicit type."
                )
            final_type = inferred_type
        else:
            if inferred_type is not None:
                type = _merge_annotation_metadata(type, inferred_type)
            # Validate provided type if we have inferred type
            if inferred_type is not None and ir._without_type_memref(type) != ir._without_type_memref(
                inferred_type
            ):
                raise ValueError(
                    f"Type mismatch in return_var '{name}':\n"
                    f"  Inferred type (from iter_arg): {inferred_type}\n"
                    f"  Provided type: {type}"
                )
            final_type = type

        var = ir.Var(name, final_type, actual_span)
        self._builder._builder.add_while_return_var(var)
        self._return_var_count += 1
        return var

    def get_result(self) -> ir.WhileStmt:
        """Get the built WhileStmt.

        Returns:
            WhileStmt: The completed while loop IR node
        """
        assert self._result is not None
        return self._result


class ScopeBuilder:
    """Helper for building scope statements within a scope context."""

    def __init__(self, builder: IRBuilder) -> None:
        """Initialize scope statement builder.

        Args:
            builder: Parent IR builder
        """
        self._builder = builder
        self._result: ir.ScopeStmt | None = None

    def get_result(self) -> ir.ScopeStmt:
        """Get the built ScopeStmt.

        Returns:
            ScopeStmt: The completed scope statement IR node
        """
        assert self._result is not None
        return self._result


class IfStmtBuilder(_ReturnVarsAccessor[ir.IfStmt]):
    """Helper for building if statements within an if context."""

    _result_kind = "if statement"

    def __init__(self, builder: IRBuilder) -> None:
        """Initialize if statement builder.

        Args:
            builder: Parent IR builder
        """
        self._builder = builder
        self._result: ir.IfStmt | None = None

    def else_(self, span: ir.Span | None = None) -> None:
        """Begin else branch of the if statement.

        Args:
            span: Optional explicit span. If None, captured from call site.
        """
        actual_span = span if span is not None else self._builder._capture_call_span()
        self._builder.begin_else(actual_span)

    def return_var(self, name: str, type: ir.Type, span: ir.Span | None = None) -> None:
        """Add return variable for SSA phi node.

        Note: Provide the type explicitly. The builder declares if statement
        return variables before it finalizes the branch ControlFlowBody yield operands.

        Args:
            name: Return variable name
            type: Variable type (required)
            span: Optional explicit span. If None, captured from call site.

        Example:
            >>> # Type must be provided explicitly:
            >>> if_builder.return_var("result", ir.ScalarType(ir.DataType.INT64))
        """
        actual_span = span if span is not None else self._builder._capture_call_span()
        var = ir.Var(name, type, actual_span)
        self._builder._builder.add_if_return_var(var)

    def get_result(self) -> ir.IfStmt:
        """Get the built IfStmt.

        Returns:
            IfStmt: The completed if statement IR node
        """
        assert self._result is not None
        return self._result


class ProgramBuilder:
    """Helper for building programs within a program context."""

    def __init__(self, builder: IRBuilder) -> None:
        """Initialize program builder.

        Args:
            builder: Parent IR builder
        """
        self._builder = builder
        self._result: ir.Program | None = None

    def declare_function(self, name: str) -> ir.GlobalVar:
        """Declare a function and get its GlobalVar for cross-function calls.

        This should be called before building the function to enable other
        functions to reference it via Call expressions.

        Args:
            name: Function name to declare

        Returns:
            GlobalVar that can be used in Call expressions

        Example:
            >>> with ib.program("my_program") as p:
            ...     # Declare functions up front
            ...     helper_gvar = p.declare_function("helper")
            ...     main_gvar = p.declare_function("main")
            ...
            ...     # Build helper function
            ...     with ib.function("helper") as f:
            ...         # ... function body
            ...     p.add_function(f.get_result())
            ...
            ...     # Build main function that calls helper
            ...     with ib.function("main") as f:
            ...         x = f.param("x", ir.ScalarType(DataType.INT64))
            ...         # Call helper function using its GlobalVar
            ...         result = ib.let("result", ir.Call(helper_gvar, [x], span))
            ...         ib.return_stmt(result)
            ...     p.add_function(f.get_result())
        """
        return self._builder.declare_function(name)

    def get_global_var(self, name: str) -> ir.GlobalVar:
        """Get GlobalVar for a declared function.

        Args:
            name: Function name

        Returns:
            GlobalVar for the function

        Raises:
            ValueError: If the builder is not directly inside a program
            RuntimeError: If the function has not been declared
        """
        return self._builder.get_global_var(name)

    def add_function(self, func: ir.Function) -> None:
        """Add a function to the program.

        The function name must match a previously declared function name.

        Args:
            func: Function to add
        """
        self._builder.add_function(func)

    def get_result(self) -> ir.Program:
        """Get the built Program.

        Returns:
            Program: The completed program IR node

        Raises:
            AssertionError: If called before program is complete
        """
        assert self._result is not None, "Program not yet complete"
        return self._result


__all__ = [
    "IRBuilder",
    "FunctionBuilder",
    "ForLoopBuilder",
    "WhileLoopBuilder",
    "IfStmtBuilder",
    "ProgramBuilder",
]
