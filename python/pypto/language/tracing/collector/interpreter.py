# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Trace interpreter for the language-agnostic collector protocol.

The trace interpreter owns invocation state, instrumented locals, per-branch
locals mappings, and one ordered stack of active Construct objects — the only
logical representation of active structure. Every ``if``/``for``/``while``
installs exactly one Construct: a host-kind Construct, or a language
Frame-created staged Construct that inherits the matching host-kind class.

The trace interpreter routes every region-local callback to the exact selected
Construct, never asks the Frame to rediscover a target, and interprets only
generic facts: host kinds, shared Construct interfaces, the Frame protocol,
and typed binding/close results. It knows no language type, trace-protocol
object role, or builder operation.

A result-producing close leaves its exact Construct on top of the stack as a
*pending result construct*: ordinary operations reject it before mutation, and
only result bindings (``PartialResultBinding``/``FinalResultBinding``) may
address it. The interpreter removes it when a binding reports
``FinalResultBinding``.
"""

from collections.abc import Callable, Generator, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from types import FrameType, GeneratorType, TracebackType
from typing import Any, ClassVar, Generic, Protocol, TypeVar, cast, runtime_checkable

from .interface import (
    AwaitingResultBindings,
    BranchDisposition,
    Closed,
    CloseResult,
    FinalResultBinding,
    Frame,
    HostBinding,
    NullFrame,
    PartialResultBinding,
    Sema,
    StagedBinding,
    StatementDisposition,
)

V = TypeVar("V")

_IF = "if"
_FOR = "for"
_WHILE = "while"
_WITH = "with"
_LOOP_KINDS = frozenset({_FOR, _WHILE})
_CF_KINDS = frozenset({_IF, _FOR, _WHILE})

# Sentinel for "no binding" in branch-local merges: a branch mapping may hold
# any host object, including None, so plain ``dict.get`` defaults cannot tell
# an absent binding from a bound None.
_UNBOUND = object()


class _JoinPoisonedHost:
    """A host value whose staged-if join is control-dependent.

    Stored in the merged locals in place of the raw literal. The merge
    itself cannot know whether the name is read after the join — per-branch
    host scratch is legal as long as nothing reads it past the join (the
    host-knob rule in the *Parameter worlds* section of
    ``docs/en/dev/language/03-functions.md``) — so the rejection is deferred
    to the first instrumented read past the join. Any unconditional rebind
    overwrites the wrapper, restoring plain sequential host semantics.
    """

    __slots__ = ("value", "detail")

    def __init__(self, value: object, detail: str) -> None:
        self.value = value
        self.detail = detail

    def __repr__(self) -> str:  # never leaks into user-facing messages unwrapped
        return repr(self.value)


def _host_literals_agree(a: object, b: object) -> bool:
    """Prove agreement without executing user equality or coercion hooks.

    Exact built-in literal types retain both their type and representation
    (including signed zero). Immutable tuples recurse over the same vocabulary.
    Other host objects agree only by identity, not by an overloaded comparison
    that might hide observable state or mutate the trace during a join.
    """
    pending = [(a, b)]
    seen: set[tuple[int, int]] = set()
    literal_types = (type(None), bool, int, float, complex, str, bytes)
    while pending:
        left, right = pending.pop()
        if left is right:
            continue
        key = (id(left), id(right))
        if key in seen:
            continue
        seen.add(key)
        if type(left) is not type(right):
            return False
        if type(left) in literal_types:
            if left != right or repr(left) != repr(right):
                return False
        elif type(left) is tuple:
            # Equal but distinct tuples can still differ under an identity
            # comparison after a staged join. Preserve that uncertainty.
            return False
        else:
            return False
    return True


@runtime_checkable
class LoopTransfer(Protocol):
    """The staged loop's native-transfer callbacks.

    A staged loop Construct (a Frame-created ForConstruct/WhileConstruct subclass)
    implements this so ``break``/``continue`` can hand it the exact
    callback; the trace interpreter checks membership at selection time so a
    non-conforming Construct is a loud contract error, not an AttributeError
    mid-dispatch.
    """

    def on_break(self, rt: "Interpreter[V]") -> None: ...

    def on_continue(self, rt: "Interpreter[V]") -> None: ...


class ZeroOperandYieldAction(Enum):
    """A Construct's typed answer to the zero-operand yield question.

    A zero-operand yield terminator is not a result binding: the innermost
    Construct that answers ACCEPT terminates it; a Construct that answers
    BLOCK accepts result yields, so the zero-operand yield must address that
    exact Construct and its arity check reports the mismatch; CROSS means
    the Construct is outside zero-operand termination and the search may
    cross it.
    """

    ACCEPT = "accept"
    BLOCK = "block"
    CROSS = "cross"


class TransferTargetAction(Enum):
    """A Construct's typed answer to the ``break``/``continue`` target question.

    ACCEPT: a transfer here binds to this Construct (every host and staged
    loop). CROSS: this Construct lowers to a *scope*, not a loop, so the
    keyword binds to the nearest *enclosing* loop — the walk crosses it, and
    a transfer that finds no target above reaches the crossed Construct's
    :meth:`Construct.on_unbound_transfer`.
    """

    ACCEPT = "accept"
    CROSS = "cross"


@dataclass(frozen=True)
class ZeroOperandYieldSelection(Generic[V]):
    """The trace interpreter's ordered zero-operand-yield selection: the exact
    Construct plus its typed answer."""

    construct: "Construct[V]"
    action: ZeroOperandYieldAction


class InterpreterError(RuntimeError):
    """A trace-interpreter structural-contract violation from an invalid caller."""


class _SupportsWith(Protocol):
    """The host context-manager surface an instrumented ``with`` wraps.

    Static typing only: Python's native ``with`` owns runtime special-method
    lookup and suppression, including descriptor binding and exit capture.
    """

    def __enter__(self) -> object: ...

    def __exit__(self, *exc: object) -> object: ...


class Construct(Generic[V]):
    """One active construct.

    The trace interpreter owns the stack position and logical lifetime; this
    base class and the host-kind subclasses own host behavior and public
    routing. Language implementations inherit the matching class and
    implement staged hooks: the extension surface is the public host-kind
    methods themselves (``close`` and kind-specific routing, returning the
    same public contract) plus interface-tag, zero-operand-yield, and
    transfer-target hooks.
    The interpreter still owns installation, removal, order, and execution
    kind. The one strict Template Method is :meth:`WhileConstruct.test`:
    the algorithm and staging flag are base-owned, and a subclass overrides
    only the protected ``_activate`` hook.
    """

    kind: ClassVar[str] = "construct"

    def __init__(self) -> None:
        # Interface tags are opaque to the trace interpreter; language Constructs
        # advertise region-local semantics (yield, completion, split mode)
        # through them.
        self._interface_tags: frozenset[str] = frozenset()
        self._host_carry_entry: frozenset[str] | None = None

    def is_staged(self) -> bool:
        """Whether this Construct collects staged IR — its install-time
        classification, constant for its lifetime except for WhileConstruct's
        one-way lazy staging decision."""
        return False

    def supports_interface(self, interface_tag: str) -> bool:
        """Whether this Construct advertises ``interface_tag``.

        Tags are opaque to the trace interpreter — a language's Construct
        subclasses declare a closed vocabulary at construction, and `Frame`
        queries it through :meth:`Interpreter.nearest_supporting`.
        """
        return interface_tag in self._interface_tags

    def zero_operand_yield(self) -> ZeroOperandYieldAction:
        """This Construct's answer to a zero-operand yield terminator.

        The base classes are host Constructs: CROSS. A language subclass
        answers from its own region semantics (see
        :meth:`Interpreter.nearest_zero_operand_yield` for the selection contract).
        """
        return ZeroOperandYieldAction.CROSS

    def transfer_target_action(self) -> TransferTargetAction:
        """This Construct's answer to a ``break``/``continue`` target question.

        The base classes are loops: ACCEPT. A language subclass answers CROSS
        for a region that lowers to a scope rather than a ``ForStmt`` (see
        :meth:`Interpreter.break_` for the selection contract).
        """
        return TransferTargetAction.ACCEPT

    def on_unbound_transfer(self, rt: "Interpreter[V]", keyword: str) -> None:
        """This CROSS Construct's answer to a transfer with no target above it.

        Reached when the walk crossed a CROSS Construct and found no ACCEPT
        target: the transfer has no loop to bind to, and *must* be rejected
        here. The base answer is the interpreter's loud generic rejection; a
        language subclass reports its own user-facing rule (its region shapes
        have no loop).
        """
        del rt
        raise InterpreterError(
            f"'{keyword}' has no target loop: the nearest enclosing region lowers to a scope, not a loop"
        )

    def on_zero_operand_yield(self, rt: "Interpreter[V]") -> None:
        """The typed terminator callback for an ACCEPT-selected zero-operand yield
        terminator.

        Base classes answer CROSS and are never selected; reaching this
        default is a selection-contract violation.
        """
        del rt
        raise InterpreterError("this construct does not accept a zero-operand yield terminator")

    def close(self) -> CloseResult:
        """Normal completion of the Construct; the trace interpreter removes it
        unless the result is :class:`AwaitingResultBindings`."""
        return Closed()


class IfConstruct(Construct[V]):
    """A host ``if``: the host truth value selects the branch."""

    kind: ClassVar[str] = _IF

    def __init__(self, guard: bool) -> None:
        super().__init__()
        self._guard = guard

    def then_active(self) -> bool:
        return self._guard

    def enter_else(self) -> None:
        return None

    def else_active(self) -> bool:
        return not self._guard


class ForConstruct(Construct[V]):
    """A host ``for``: the host iterable drives the loop."""

    kind: ClassVar[str] = _FOR

    def __init__(self, iterable: Iterable[object]) -> None:
        super().__init__()
        self._iterable = iterable

    def iterations(self) -> Iterable[object]:
        """The object the host ``for`` iterates."""
        return self._iterable

    def activate_target(self, ctx: Any, name: str) -> Any:
        """Deferred loop-target binding — staged loops only."""
        raise InterpreterError("a host `for` construct has no deferred loop-target binding")


class WhileConstruct(Construct[V]):
    """A ``while`` with a lazy staging decision: starts in host execution,
    may activate staging at most once, and never reverses.

    ``test`` is the trace-interpreter-owned transition algorithm: only the
    language subclass's protected ``_activate`` hook decides activation, the
    base class sets the staging flag only after successful activation, and
    after activation the thunk is never reevaluated (the body traces one
    representative iteration).
    """

    kind: ClassVar[str] = _WHILE

    def __init__(self) -> None:
        super().__init__()
        self._staged = False
        self._activation_failed = False

    def is_staged(self) -> bool:
        return self._staged

    def test(self, thunk: Callable[[], object]) -> bool:
        if self._staged:
            # The representative body iteration already ran; terminate the host loop.
            return False
        pred = thunk()
        self._activation_failed = False
        try:
            activated = self._activate(pred)
        except BaseException:
            self._activation_failed = True
            raise
        if activated:
            self._staged = True
            return True  # trace one representative staged body iteration
        return bool(pred)

    def activation_failed(self) -> bool:
        return self._activation_failed

    def _activate(self, pred: object) -> bool:
        """Protected staging hook: may this predicate activate the loop?

        The base class never activates. A language subclass performs its
        builder construction here and returns True; it must not mutate the
        staging flag itself.
        """
        del pred
        return False


class WithConstruct(Construct[V]):
    """A ``with`` Construct wrapping the host context-manager protocol.

    The generated code has no trailing ``exit_construct`` for ``with``; the
    generated context manager below is the exit hook. ``enter``/``close``
    preserve the user context manager's entry, exit, exception triple, and
    suppression exactly once. A staged subclass supplies staged hooks behind
    the same public contract and stores its trace-protocol object instead of
    a host manager — hence ``object`` here, narrowed at host accessors.
    """

    kind: ClassVar[str] = _WITH

    def __init__(self, cm: object) -> None:
        super().__init__()
        self._cm = cm
        self._host_scope = self._host_cm()
        self._host_error: BaseException | None = None
        self._closed = False
        self.exit_result: object = False

    def _host_cm(self) -> Generator[object, None, None]:
        """Suspend a native with between entry and exit (host execution only)."""
        try:
            with cast(_SupportsWith, self._cm) as value:
                yield value
        except BaseException as exc:
            # Re-raise outside the generator: PEP 479 would otherwise replace a
            # user's StopIteration from entry/body/exit with RuntimeError.
            self._host_error = exc

    def enter(self) -> object:
        value = next(self._host_scope, None)
        if self._host_error is not None:
            raise self._host_error
        return value

    def close(self, exception_triple: tuple[object, ...] | None = None) -> CloseResult:
        if self._closed:
            return Closed()
        self._closed = True
        exc = exception_triple if exception_triple is not None else (None, None, None)
        if exc[0] is None:
            next(self._host_scope, None)
        else:
            error = cast(BaseException, exc[1])
            try:
                self._host_scope.throw(
                    BaseException.with_traceback(error, cast(TracebackType | None, exc[2]))
                )
            except StopIteration:
                pass  # The native with finished; user exceptions are stored above.
        if self._host_error is not None:
            raise self._host_error
        self.exit_result = exc[0] is not None
        return Closed()

    def out_of_order_exit(self, exception_triple: tuple[object, ...] | None = None) -> None:
        """The generated context manager exited while an inner Construct is
        still open: a host context manager still receives its exactly-one
        ``__exit__``; stack removal is deferred to interpreter unwinding. A
        staged Construct never finalizes here — its builder close defers to
        :meth:`close` on the success path or dies with the one-shot Sema
        (a language subclass with its own out-of-order policy overrides
        this hook)."""
        if self.is_staged():
            return
        self.close(exception_triple)


class _WithAdapter(Generic[V]):
    """The generated code's context manager for an instrumented ``with``.

    Both execution kinds route through the exact Construct: host execution
    preserves the user context manager's protocol (including suppression —
    the adapter returns the native with's suppression decision), and staged
    execution closes the language Construct. The trace interpreter removes
    the Construct from its stack when the adapter exits in LIFO order.
    """

    __slots__ = ("_rt", "_construct", "_binding")

    def __init__(self, rt: "Interpreter[V]", construct: WithConstruct[V], binding: object) -> None:
        self._rt = rt
        self._construct = construct
        self._binding = binding

    def __enter__(self) -> object:
        try:
            # A staged Frame returns the exact value that its ``as`` target
            # binds separately from the Construct that owns the region
            # lifetime. Host custom Constructs retain their native entry
            # surface.
            if self._construct.is_staged():
                return self._binding
            return self._construct.enter()
        except BaseException:
            # Python never calls __exit__ after a failed __enter__. Remove the
            # failed installation before an enclosing manager handles the error.
            self._rt._discard_construct(self._construct)
            raise

    def __exit__(self, *exc: object) -> object:
        self._rt._exit_with_construct(self._construct, exc)
        return self._construct.exit_result


@dataclass(frozen=True)
class _LocalBinding:
    """A value and its bind-result classification owned by one namespace.

    Branch commit/discard moves both together; there is no invocation-global
    classification set that could disagree with the currently visible value.
    """

    value: object
    is_host: bool


class _CompletionKind(Enum):
    """Source-path termination, independent of the already emitted IR event.

    BRANCHES means all paths terminated, possibly with different transfers.
    Staged branches save/reset this state beside their namespace ownership;
    actual loops consume it after their representative iteration.
    """

    RETURN = "return"
    BREAK = "break"
    CONTINUE = "continue"
    BRANCHES = "completed branches"


class _InvocationFrame(Generic[V]):
    """One function invocation: the host locals, the Frame, and the
    interpreter's host-binding facts for it."""

    __slots__ = ("ns", "sema_frame")

    def __init__(self, ns: dict[str, object], sema_frame: Frame[V]):
        # Parameters have not passed through Frame.bind yet, matching the
        # existing "was_host_bind" contract of current_binding.
        self.ns = {name: _LocalBinding(value, False) for name, value in ns.items()}
        self.sema_frame = sema_frame


class _Locals(Generic[V]):
    """Namespace proxy used by rewritten reads and assignments.

    Writes pass through the Frame before reaching the current frame's
    instrumented locals or per-branch mapping. Reads search mappings from
    inner to outer and then the frame locals. A missing name raises the same
    ``UnboundLocalError`` category that native local lookup would raise.
    """

    __slots__ = ("_rt",)

    def __init__(self, rt: "Interpreter[V]"):
        # Bypass the proxy's ``__setattr__`` to stash the interpreter back-reference.
        object.__setattr__(self, "_rt", rt)

    def __setattr__(self, name: str, value: object) -> None:
        rt = object.__getattribute__(self, "_rt")
        rt._route_bind(name, value)

    def __getattribute__(self, name: str) -> object:
        # Generated local names include valid identifiers such as _rt and
        # __doc__. They must not resolve to the proxy's slots or class members.
        rt = object.__getattribute__(self, "_rt")
        return rt._route_read(name)


class _UnwindGuard(Generic[V]):
    """The unwind scope guard around a transfer-affected construct.

    The source rewriter wraps a construct whose body holds a native
    ``break``/``continue`` bound to an enclosing loop. The keyword's own
    unwind then runs this guard's exit at the construct's exact lexical
    boundary — after inner source context managers and ``finally`` bodies,
    before outer ones — so the active Construct closes in Python's unwind
    order instead of eagerly before the keyword.

    The exit closes every Construct opened above the entry marker — the
    construct's own, plus any inner Construct whose trailing close the
    unwinding keyword (a return or the transfer itself) skipped. A Construct
    removed earlier — the loop-``else`` pre-close or a result binding —
    simply ends the sweep early; a pending result construct stops it because
    the result bindings that follow the guard must finish that region. An
    exception triple discards constructs above the marker without normal
    finalization, so enclosing native cleanup sees the restored boundary.
    """

    __slots__ = ("_rt", "_enter_top")

    def __init__(self, rt: "Interpreter[V]") -> None:
        self._rt = rt
        self._enter_top: Construct[V] | None = None

    def __enter__(self) -> None:
        # The enclosing Construct at entry: the Construct itself is created
        # inside the guard (eval_if / begin_for / eval_bool run in the wrapped
        # rows), so the exit sweeps down to this marker.
        self._enter_top = self._rt.current_construct()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool:
        rt = self._rt
        if exc_type is not None:
            # Restore the lexical boundary before a native finally or manager
            # runs. Failed staging remains invalid: there is no Frame rollback.
            while rt.current_construct() is not self._enter_top:
                top = rt.current_construct()
                if top is None:
                    break
                rt._discard_construct(top)
            return False
        while True:
            top = rt.current_construct()
            if top is None or top is self._enter_top:
                return False  # the boundary is restored (or was never crossed)
            if top is rt.pending_result():
                # Legal only when the pending result construct is this
                # construct's own result-producing close (or a region left by
                # its else suite): it must sit directly above the entry
                # marker, and the result bindings that follow the guard
                # finish it. An inner construct's pending result beneath
                # this construct's own still-open Construct cannot be
                # crossed — the construct's close would be deferred past
                # its boundary and nothing would close it after the result
                # bindings.
                constructs = rt.active_constructs()
                below = constructs[1] if len(constructs) > 1 else None
                if below is not self._enter_top:
                    raise InterpreterError(
                        f"the {top.kind} boundary cannot close while an inner "
                        "staged result construct awaits result bindings — finish "
                        "the result bindings inside the construct"
                    )
                return False
            rt.exit_construct()


class Interpreter(Generic[V]):
    """Driver for frames, instrumented locals, and the ordered Construct stack."""

    def __init__(self, sema: Sema[V], source_file: str | None = None):
        self._sema = sema
        # The instrumented kernel's original source file (the compiled code
        # object carries it); row-span events pair it with the rewriter's
        # original line/column.
        self._source_file = source_file
        self._frames: list[_InvocationFrame[V]] = []
        self._construct_stack: list[Construct[V]] = []
        self._branch_locals: list[dict[str, _LocalBinding]] = []
        # Each staged if owns its per-branch mapping pair.
        self._if_branch_locals: dict[
            IfConstruct[V], tuple[dict[str, _LocalBinding], dict[str, _LocalBinding] | None]
        ] = {}
        # Each staged loop owns a temporary body mapping.  The collector runs
        # one representative iteration, while the runtime loop may execute
        # zero iterations; keeping body writes separate lets the close merge
        # them with the pre-loop namespace using the same host-join rules as a
        # staged if.
        self._loop_body_locals: dict[Construct[V], dict[str, _LocalBinding]] = {}
        # Break/continue paths bypass the if's live continuation, but still
        # contribute host bindings when their target loop closes.
        self._loop_transfer_locals: dict[Construct[V], list[dict[str, _LocalBinding]]] = {}
        # While sites keyed by the hoisted predicate thunk's identity (the
        # source rewriter hoists one stable thunk per source loop).
        self._while_sites: dict[object, WhileConstruct[V]] = {}
        # The exact top pending result Construct, if a result-producing close
        # left it awaiting result bindings.
        self._pending_result: Construct[V] | None = None
        # Host returns are captured until native cleanup has completed. A
        # ``finally`` clause can replace a return value, so emitting the
        # callback at the source row would publish stale IR before Python has
        # selected the effective return.
        self._host_return_values: tuple[object, ...] | None = None
        # The open constructs and nearest native cleanup boundary that owned
        # the pending host return. A transfer created later in a ``finally``
        # may target an inner loop and leave that return effective, so its
        # cancellation must be tied to the boundary captured here.
        self._host_return_constructs: tuple[Construct[V], ...] = ()
        self._host_return_boundary: Construct[V] | None = None
        # Whether any statement-position event (bind, expression statement,
        # construct head, return) has been collected yet. The prologue query:
        # a body-prologue directive is legal only before the first statement,
        # and the interpreter — which sees every such event, host or staged —
        # is the sole owner of that fact. Comments are annotation state and
        # never flip it.
        self._collected_statement = False
        # The construct closed by the most recent ``exit_construct`` — the
        # kind named in a malformed-close rejection (the empty stack cannot
        # name one). No lifetime effect: it is overwritten, never read back
        # as a construct.
        self._last_closed: Construct[V] | None = None
        # The one-shot terminal state: ``close`` flips this, and every event
        # or frame operation after it is rejected — one trace, one close.
        self._finalized = False
        # A Frame has no rollback for an abandoned region or a failed binding.
        # Host __exit__ hooks still run, but suppression cannot resume that trace.
        self._abandoned_staging = False
        self._cleanup_depth = 0
        self._protected_scopes: list[Construct[V] | None] = []
        self._completion: _CompletionKind | None = None
        self._then_completion: dict[IfConstruct[V], _CompletionKind | None] = {}

    def _reject_finalized(self, op: str, *, cleanup: bool = False) -> None:
        """Reject finalized or abandoned traces, allowing native exit cleanup
        after abandonment so the original exception can keep propagating."""
        if self._abandoned_staging and not (cleanup or self._cleanup_depth):
            raise InterpreterError(
                "cannot resume a trace after an exception abandoned a staged construct, "
                "Frame binding or conditional expression"
            )
        if self._finalized:
            raise InterpreterError(
                f"{op}: the trace interpreter is closed — one trace, one close; "
                "every event and frame operation is rejected after finalization"
            )

    def suite_active(self) -> bool:
        """Whether the current source path can execute another statement.

        This guard surrounds source rows, never branch switches or construct
        closes. Thus termination skips host effects without losing collection
        of the alternative staged path. It uses no Python exception sentinel.
        """
        self._reject_finalized("source suite")
        return self._completion is None

    @contextmanager
    def protected_scope(self) -> Iterator[None]:
        """Track native try/finally ownership independently of IR constructs."""
        self._protected_scopes.append(self.current_construct())
        try:
            yield
        finally:
            self._protected_scopes.pop()

    @contextmanager
    def cleanup_scope(self) -> Iterator[None]:
        """Run required native finally cleanup even after staging was abandoned.

        The explicit lexical scope, not the ambient exception indicator, owns
        this exemption. Cleanup uses host events only after abandonment; normal
        resumption and successful finalization still reject the invalid trace.
        """
        self._cleanup_depth += 1
        try:
            yield
        finally:
            self._cleanup_depth -= 1

    def _clear_host_return(self) -> None:
        self._host_return_values = None
        self._host_return_constructs = ()
        self._host_return_boundary = None

    def _transfer_cancels_host_return(self, target: Construct[V]) -> bool:
        """Whether a host transfer exits the cleanup boundary of its return."""
        boundary = self._host_return_boundary
        if self._host_return_values is None or boundary is None:
            return False
        try:
            boundary_index = self._host_return_constructs.index(boundary)
            target_index = self._construct_stack.index(target)
        except ValueError:
            return False
        return target in self._host_return_constructs and target_index <= boundary_index

    def _complete(self, completion: _CompletionKind, target: Construct[V] | None = None) -> None:
        # Frame.return_ emits immediately and has no capture/emit split. Moving
        # it past finally would change source spans and non-SSA returned values.
        # Reject this boundary before emission rather than publish incorrect IR.
        # A break/continue inside a loop enclosed by a try/with does not leave
        # that cleanup scope. Only owners between the source and target count.
        crossed = (
            self._construct_stack
            if target is None
            else self._construct_stack[self._construct_stack.index(target) + 1 :]
        )
        crossed_set = set(crossed)
        crosses_finally = any(
            target is None or owner is target or owner in crossed_set for owner in self._protected_scopes
        )
        if crosses_finally or any(isinstance(c, WithConstruct) and not c.is_staged() for c in crossed):
            # A host manager may suppress this diagnostic. It must not turn the
            # missing transfer into a successfully published fallthrough trace.
            self._abandoned_staging = True
            raise InterpreterError(
                f"staged {completion.value} across native cleanup is unsupported: "
                "place the transfer after the with or try/finally scope"
            )
        self._completion = completion

    def collected_statement(self) -> bool:
        """Whether any statement-position event has been collected yet.

        The language-side prologue check (``pl.func_attr``): a prologue
        directive must precede every other statement, matching the host
        language's own "first statement" notion — the interpreter is
        responsible for ordering host and staged events. The Frame classifies
        annotation-only expression effects and checks this fact before
        processing a prologue directive."""
        return self._collected_statement

    # Frame lifecycle
    def enter_frame(self, /, **params: object) -> None:
        """Create a frame and bind invocation parameters into its host locals.

        Parameters arrive by keyword from the generated prologue. ``self`` is
        positional-only so a kernel parameter named ``self`` remains inside
        ``params`` rather than colliding with the interpreter instance.
        """
        self._reject_finalized("enter_frame")
        sema_frame = self._sema.begin_frame()
        # Installed once at frame entry so the Frame's named stdlib
        # operations can query the trace interpreter.
        sema_frame.note_interpreter(self)
        ns = dict(params)
        self._frames.append(_InvocationFrame(ns=ns, sema_frame=sema_frame))

    def exit_frame(self) -> None:
        """Pop the invocation frame and finalize the Frame.

        This is the direct/test API: the source rewriter never emits it, and
        the trace driver finalizes via :meth:`close` from the success path.
        Prefer :meth:`close` unless driving the trace interpreter directly.
        """
        self._reject_finalized("exit_frame")
        frame = self._frames.pop()
        frame.sema_frame.finish()

    def close(self) -> None:
        """Close every legally deferred open Construct and frame, in reverse
        nesting order, and finalize the trace (the one-shot terminal state).

        Called only on the success path: an exception escaping the
        instrumented function skips this entirely — the one-shot Sema (and
        its builder) is discarded by the caller and the original exception
        propagates unchanged.

        The constructs still open here are exactly the legally deferred ones:

        - an ordinary **host** construct of any kind: a host ``return``
          skips every trailing ``exit_construct`` between itself and the
          function end (the rewriter's ``in_host_mode`` return guard), so its
          enclosing constructs reach finalization open by design — the
          driver's early-return path relies on this close;
        - a **staged ``with``** whose generated exit was out of order without
          an exception: its builder close defers to here
          (:meth:`WithConstruct.out_of_order_exit`). Exceptional abandonment
          instead invalidates the trace if a host manager resumes execution.

        A staged ``if``/``for``/``while`` still open here has no legal
        producer — the rewriter always emits its close (the trailing
        ``exit_construct`` or the unwind guard) — so an exhausted event
        stream with one open is rejected loudly instead of silently
        finalizing inside the region.
        """
        self._reject_finalized("close")
        if self._pending_result is not None:
            raise InterpreterError(
                f"result bindings for the staged {self._pending_result.kind} "
                "must complete before trace finalization"
            )
        while self._construct_stack:
            top = self._construct_stack[-1]
            if top.is_staged() and top.kind != _WITH:
                raise InterpreterError(
                    f"the staged {top.kind} construct is still open at trace "
                    "finalization — its close is always the trailing "
                    "exit_construct or the unwind guard, never finalization; "
                    "the event stream ended inside its body"
                )
            result = self._finalize_construct(top)
            if isinstance(result, AwaitingResultBindings):
                # The registered pending-result case is the head guard above;
                # this is a deferred staged with whose close is result-producing
                # but was never finished by its result bindings — fail loudly
                # rather than discard the typed result.
                raise InterpreterError(
                    f"the staged {top.kind} produced results during trace "
                    "finalization — its result bindings must complete before "
                    "the trace ends"
                )
        if self._host_return_values is not None:
            values = self._host_return_values
            self._clear_host_return()
            with self._frame_callback():
                self._frame().return_(self, list(values) if values else None)
        while self._frames:
            self._frames.pop().sema_frame.finish()
        self._finalized = True

    @property
    def vars(self) -> _Locals[V]:
        """The instrumented-locals proxy — ``rt.vars.name`` reads and writes
        route through the Frame and the per-branch locals mappings."""
        return _Locals(self)

    def unwind_guard(self) -> _UnwindGuard[V]:
        """The unwind scope guard for a transfer-affected Construct.

        Generated code wraps the Construct's rows in ``with
        rt.unwind_guard():``; the guard closes the Construct at its exact
        lexical boundary on every non-exception exit (normal fallthrough,
        return, and native ``break``/``continue`` unwind), replacing the
        trailing ``exit_construct()`` that a native transfer would skip.
        """
        return _UnwindGuard(self)

    def _span(self, lineno: int, col: int) -> None:
        """Row-head event: the instrumented row's original source position.

        The rewriter emits one per logical statement; the Sema pins it so
        the op and builder layers attach the original location instead of
        walking the Python stack (the instrumented frame's line numbers are
        shifted emitted text, and the Sema's own frames are framework
        plumbing, not user code).
        """
        self._reject_finalized("span")
        if not self._abandoned_staging:
            with self._frame_callback():
                self._sema.note_span(self._source_file or "", lineno, col)

    def _leading_comments(self, comments: list[str]) -> None:
        """Forward a source-comment event to the active Frame.

        Deliberately exempt from the pending-result rejection: the
        pending-comment queue is Frame annotation state consumed by the
        next permitted operation (typically the result binding itself),
        not a mutation — a natural comment line between a result-producing
        close and its result binding must not reject.
        """
        self._reject_finalized("comments")
        with self._frame_callback():
            self._frame().add_leading_comments(comments)

    # Instrumented locals
    def _route_bind(self, name: str, value: object) -> object:
        """Store a value through the Frame and the instrumented locals.

        The Frame's typed result selects the stored representation and the
        host-binding bookkeeping; a result binding that reports
        ``FinalResultBinding`` also removes the exact pending result construct.

        The typed result is also the result-binding enforcement point: the
        trace interpreter cannot reject a binding before the Frame sees the
        value (only the Frame can distinguish a result-binding proxy from an
        ordinary value). It enforces the contract on the result — while a
        pending result construct is the exact top Construct, only result
        bindings addressing that exact Construct are accepted, and a result
        binding with no pending Construct is rejected. The check fires before
        the locals mutation.
        """
        self._reject_finalized("bind")
        self._note_statement()
        try:
            result = self._frame().bind(self, name, value)
        except BaseException:
            # A callback may have mutated its builder before rejecting the
            # binding, even outside staged control flow. A host manager can
            # suppress the error without crossing any staged construct, so
            # invalidate here; native cleanup still uses the host-only policy.
            self._abandoned_staging = True
            raise
        stored: object
        match result:
            case HostBinding():
                self._reject_pending_result("bind")
                stored = value
            case StagedBinding():
                self._reject_pending_result("bind")
                stored = result.value
            case PartialResultBinding() | FinalResultBinding():
                if self._pending_result is None:
                    raise InterpreterError(
                        "a result binding reported progress but no staged result "
                        "construct awaits result bindings"
                    )
                if result.construct is not self._pending_result:
                    raise InterpreterError("the result binding did not address the exact top Construct")
                stored = result.value
                if isinstance(result, FinalResultBinding):
                    self._finish_pending_result(result.construct)
            case _:  # pragma: no cover - the protocol is closed
                raise InterpreterError(f"unknown bind result {result!r}")
        self._write(name, _LocalBinding(stored, isinstance(result, HostBinding)))
        return stored

    def _write(self, name: str, value: _LocalBinding) -> None:
        target = self._branch_locals[-1] if self._branch_locals else self._current_frame().ns
        target[name] = value

    def _route_read(self, name: str) -> object:
        for mapping in reversed(self._branch_locals):
            if name in mapping:
                return self._join_visible(name, mapping[name].value)
        frame = self._current_frame()
        if name in frame.ns:
            return self._join_visible(name, frame.ns[name].value)
        raise UnboundLocalError(f"local variable '{name}' referenced before assignment")

    def _join_visible(self, name: str, value: object) -> object:
        """Reject the first read of a join-poisoned host literal.

        The merge deferred the control-dependence rejection to here: a
        per-branch host scratch name that is never read after the join stays
        legal, and this is the point where the wrong-literal inline would
        otherwise happen.
        """
        if isinstance(value, _JoinPoisonedHost):
            self._abandoned_staging = True
            raise TypeError(
                f"staged if join: {name!r} {value.detail} — every read after "
                "the join would silently inline one branch's literal. Bind a "
                f"typed constant instead: {name} = pl.const(..., dtype)"
            )
        return value

    def _current_frame(self) -> _InvocationFrame[V]:
        if not self._frames:
            raise RuntimeError(
                "the trace interpreter has no active frame: a nested function "
                "returned from the kernel cannot outlive the invocation "
                "(a nested function escaped its invocation)"
            )
        return self._frames[-1]

    def _frame(self) -> Frame[V]:
        if self._abandoned_staging and self._cleanup_depth:
            # Cleanup must execute Python side effects without adding events to
            # the invalid language Frame. NullFrame is the existing host policy.
            return cast(Frame[V], NullFrame())
        return self._current_frame().sema_frame

    # Rewritten event operations
    @contextmanager
    def _frame_callback(self) -> Iterator[None]:
        # A Frame may mutate its builder before failing. Even if host cleanup
        # suppresses the error, the partial trace must not be finalized.
        try:
            yield
        except BaseException:
            self._abandoned_staging = True
            raise

    def _is_staged(self, value: object) -> bool:
        """Classify a value through the Frame's failure-invalidating boundary.

        Classification can inspect or mutate language-owned state. A host
        context manager may suppress its exception, so the callback must mark
        this invocation abandoned before the exception can be handled by the
        generated host code.
        """
        with self._frame_callback():
            return self._frame().is_staged(value)

    def _emit(self, value: object) -> object:
        """Notify the Frame about a call whose host evaluation already occurred.

        This is a collection hook, not a second evaluation of the call. The
        returned value is preserved for expression-compatible rewriting.

        The result-binding check lives in the Frame's ``expression_statement``
        rather than here: the value is opaque to the interpreter, and an
        expression-statement marker (the yield) must reach its own precise
        rejection — only the Frame can distinguish it from an ordinary value.
        """
        self._reject_finalized("expression statement")
        with self._frame_callback():
            disposition = self._frame().expression_statement(self, value)
        # Only the Frame knows whether the accepted effect is annotation
        # state. Do not probe an arbitrary host value for language markers.
        # Legacy callbacks returning None still count an ordinary statement.
        if disposition is not StatementDisposition.ANNOTATION_ONLY:
            self._note_statement()
        return value

    def return_(self, *values: object) -> None:
        """Record a return value and forward it to the Frame.

        The host ``return`` runs only during host execution: the generated
        ``if rt.in_host_mode(): return`` guard suppresses it while a staged
        Construct is open. A staged return completes the current source path;
        generated suite guards skip its suffix while branch switches still
        collect alternatives. Return values belong to the Frame event and the
        native return temporary, never a synthetic local binding: user locals
        remain visible to alternate staged branches and native cleanup.
        """
        self._reject_finalized("return")
        self._reject_pending_result("return")
        self._check_return_lifetime(values)
        self._note_statement()
        if self.in_host_mode():
            # A direct host return has no cleanup that can replace it, so keep
            # the immediate Frame callback contract used by low-level callers.
            # Defer only while a native ``try/finally`` or host context manager
            # can still replace or cancel the return before the function ends.
            if self._protected_scopes or any(
                not construct.is_staged() for construct in self._construct_stack
            ):
                self._host_return_values = values
                self._host_return_constructs = tuple(self._construct_stack)
                self._host_return_boundary = (
                    self._protected_scopes[-1]
                    if self._protected_scopes
                    else next(
                        (
                            construct
                            for construct in reversed(self._construct_stack)
                            if not construct.is_staged()
                        ),
                        None,
                    )
                )
                return
            with self._frame_callback():
                self._frame().return_(self, list(values) if values else None)
            return
        self._complete(_CompletionKind.RETURN)
        with self._frame_callback():
            self._frame().return_(self, list(values) if values else None)

    def _check_return_lifetime(self, values: tuple[object, ...]) -> None:
        """Reject an actual returned generator retaining this invocation.

        Lexical rewrite checks cannot know what a loop carried or a Boolean
        expression selected. This return boundary sees those values before the
        frame closes. Visit only exact built-in containers and native generators;
        do not call user attributes or iterate arbitrary objects/generators.
        Identity memoization bounds work to the reachable built-in value graph.
        External calls and opaque objects retain the existing trust boundary.
        """
        pending: list[object] = list(values)
        seen: set[int] = set()
        while pending:
            value = pending.pop()
            if id(value) in seen:
                continue
            seen.add(id(value))
            if type(value) is GeneratorType:
                # Some stubs omit None, but CPython clears gi_frame on close.
                frame = cast(FrameType | None, value.gi_frame)
                if frame is None:
                    continue  # exhausted/closed generators retain no live frame
                # The globals mapping also contains an injected interpreter for
                # safe generators. Only names the lazy code actually references
                # constitute a dependency; closure cells live in f_locals.
                if any(frame.f_globals.get(name) is self for name in value.gi_code.co_names) or any(
                    captured is self for captured in frame.f_locals.values()
                ):
                    self._abandoned_staging = True
                    raise InterpreterError("a returned generator escapes the instrumented frame")
                pending.extend(frame.f_locals.values())
            elif type(value) in (tuple, list, set, frozenset):
                pending.extend(cast(Iterable[object], value))
            elif type(value) is dict:
                mapping = cast(dict[object, object], value)
                pending.extend(mapping.keys())
                pending.extend(mapping.values())

    def begin_for(self, iterable: object, *, has_else: bool = False) -> Iterable[object]:
        """Prepare a ``for`` iterable and install its Construct.

        Host execution receives the original iterable. Staged execution
        receives the Frame's one-element iteration surface. The Construct is
        installed before iteration so even a zero-iteration loop remains
        balanced when the generated exit operation runs. The parameter is
        ``object`` — a staged trace-iterable descriptor is not iterable — but
        the return is what the generated ``for`` iterates in both kinds.
        """
        self._reject_finalized("begin_for")
        self._reject_pending_result("begin_for")
        self._note_statement()
        with self._frame_callback():
            opened = self._frame().create_for_construct(self, iterable)
        if opened is not None:
            self._construct_stack.append(opened.construct)
            if (
                opened.construct.is_staged()
                and opened.construct.transfer_target_action() is TransferTargetAction.ACCEPT
            ):
                opened.construct._host_carry_entry = self.host_bound_names()
                body: dict[str, _LocalBinding] = {}
                self._loop_body_locals[opened.construct] = body
                self._branch_locals.append(body)
            self._reject_staged_loop_else(opened.construct, has_else)
            # Staged Frames expose the representative loop target through the
            # ForOpen binding proxy. Host extension Constructs may still
            # provide their own iteration surface, so preserve it on that
            # path.
            if opened.construct.is_staged() and opened.binding is not None:
                return [opened.binding]
            return opened.construct.iterations()
        # The Frame's decline is the proof the value is a host iterable (the
        # generated ``for`` iterates the original when nothing is staged).
        construct = ForConstruct[V](cast("Iterable[object]", iterable))
        self._construct_stack.append(construct)
        return construct.iterations()

    def eval_bool(self, thunk: Callable[[], object], *, has_else: bool = False) -> bool:
        """Resolve a ``while`` predicate through its lazy-staging Construct.

        The source rewriter hoists one stable thunk per source loop, so thunk
        identity names the site; the Construct's own ``test`` algorithm owns
        the host-to-staged transition and one-representative-iteration
        behavior.
        """
        self._reject_finalized("eval_bool")
        self._reject_pending_result("eval_bool")
        self._note_statement()
        construct = self._while_sites.get(thunk)
        if construct is None or not self._is_open(construct):
            with self._frame_callback():
                created = self._frame().create_while_construct(self, thunk)
            construct = created if created is not None else WhileConstruct[V]()
            self._construct_stack.append(construct)
            self._while_sites[thunk] = construct
        try:
            # The predicate is host code and may raise an exception that its
            # native context manager legitimately suppresses. Only the
            # language activation hook can partially mutate the builder.
            active = construct.test(thunk)
        except BaseException:
            if construct.activation_failed():
                self._abandoned_staging = True
            raise
        if (
            construct.is_staged()
            and construct.transfer_target_action() is TransferTargetAction.ACCEPT
            and construct not in self._loop_body_locals
        ):
            construct._host_carry_entry = self.host_bound_names()
            body: dict[str, _LocalBinding] = {}
            self._loop_body_locals[construct] = body
            self._branch_locals.append(body)
        self._reject_staged_loop_else(construct, has_else)
        return active

    def _reject_staged_loop_else(self, construct: Construct[V], has_else: bool) -> None:
        if has_else and construct.is_staged():
            self._abandoned_staging = True
            raise InterpreterError(
                f"a staged {construct.kind} loop cannot have an 'else' suite — "
                "the alternate break path is not collected; restructure "
                "the loop or keep the predicate a host value"
            )

    def _is_open(self, construct: Construct[V]) -> bool:
        return any(entry is construct for entry in self._construct_stack)

    def _forget_while_site(self, construct: Construct[V]) -> None:
        """Drop a removed while construct's site entry.

        The thunk→construct map tracks *open* sites only: a block re-entry
        re-hoists a fresh thunk, so a dead entry is unreachable state that
        would otherwise accumulate one entry per block execution.
        """
        for thunk, site in list(self._while_sites.items()):
            if site is construct:
                del self._while_sites[thunk]

    def eval_if(self, pred: object) -> None:
        """Evaluate an ``if`` predicate once and select its execution kind.

        Host execution stores truthiness in the Construct guard so generated
        guards skip the inactive branch. Staged execution installs the
        Frame's exact IfConstruct and records each branch in a separate
        per-branch locals mapping so branch-local writes do not overwrite the
        function locals.
        """
        self._reject_finalized("eval_if")
        self._reject_pending_result("eval_if")
        self._note_statement()
        with self._frame_callback():
            construct = self._frame().create_if_construct(self, pred)
        if construct is None:
            construct = IfConstruct[V](bool(pred))
        self._construct_stack.append(construct)
        if construct.is_staged():
            then: dict[str, _LocalBinding] = {}
            self._branch_locals.append(then)
            self._if_branch_locals[construct] = (then, None)

    def eval_then(self) -> bool:
        """The then-guard: host execution uses the Construct's truthiness;
        staged execution returns True for all paths."""
        self._reject_finalized("eval_then")
        self._reject_pending_result("eval_then")
        return self._top_if_construct().then_active()

    def eval_else(self) -> None:
        """Switch from the then branch to the else branch.

        The exact Construct's ``enter_else`` runs its staged branch switch;
        the trace interpreter swaps the then mapping for a fresh else mapping
        so the two staged paths stay independent until commit. The pending
        result guard must fire before ``enter_else``: the pending construct
        itself is an IfConstruct at the stack top, and without the guard the
        branch switch would mutate the staged Construct.
        """
        self._reject_finalized("eval_else")
        self._reject_pending_result("eval_else")
        top = self._top_if_construct()
        top.enter_else()
        if top.is_staged():
            self._then_completion[top] = self._completion
            self._completion = None
            pair = self._if_branch_locals.get(top)
            stashed = self._branch_locals[-1] if self._branch_locals else None
            if pair is None or pair[0] is not stashed:
                raise InterpreterError("the staged if's then mapping must be the top of the mapping chain")
            self._branch_locals.pop()
            else_mapping: dict[str, _LocalBinding] = {}
            self._branch_locals.append(else_mapping)
            self._if_branch_locals[top] = (pair[0], else_mapping)

    def eval_else_active(self) -> bool:
        """The else-guard: host execution uses the negated Construct guard;
        staged execution returns True for all paths."""
        self._reject_finalized("eval_else_active")
        self._reject_pending_result("eval_else_active")
        return self._top_if_construct().else_active()

    def _top_if_construct(self) -> IfConstruct[V]:
        """The top Construct, proven by its class to be the open ``if``."""
        if not self._construct_stack:
            raise InterpreterError("no open if construct")
        top = self._construct_stack[-1]
        if not isinstance(top, IfConstruct):
            raise InterpreterError(f"expected an open if construct, found {top.kind}")
        return top

    def _merge_branch_locals(
        self, then: dict[str, _LocalBinding], else_: dict[str, _LocalBinding] | None
    ) -> None:
        """Commit per-branch locals into the enclosing locals mapping.

        A nested staged if closes while an enclosing staged branch is still
        open: the merge must stay branch-local (the innermost active mapping
        — exactly where a plain binding at that point would land), or the
        outer else path would observe values bound only on the outer then
        path.

        The merge rejects a staged-ness disagreement between branches: a
        name staged on one path and host on the other has no sound value
        after the join (the host side would either inline a literal or
        become a use-before-def). Rule A catches the same flip when both
        binds are visible in one chain; this catches the cross-branch case
        where the then mapping was swapped out at ``enter_else``.

        The merge also poisons a host literal whose join value would be
        control-dependent: host values emit no IR, so a host value that
        differs between the branches (or is rebound on one branch against a
        different pre-if value) silently keeps one branch's literal at the
        join, and downstream host control flow then constant-folds on it —
        wrong numerics with no diagnostic. The rejection is deferred to the
        name's first instrumented read past the join (``_join_visible``):
        per-branch host scratch that is never read after the join is legal,
        and any unconditional rebind clears the poison. Host literals that
        agree on every path are path-independent and stay silent; the fix
        for a disagreement is a typed constant bound on every path
        (``pl.const(...)``, the carried-host-value spelling in the *Parameter
        worlds* section of ``docs/en/dev/language/03-functions.md``).

        Staged references bound on only some paths remain the IR verifier's
        responsibility. Host bindings must retain the missing-path information
        here because they emit no IR for that verifier to inspect.
        """
        union = self._joined_branch_locals(then, else_)
        target = self._branch_locals[-1] if self._branch_locals else self._current_frame().ns
        target.update(union)

    def _joined_branch_locals(
        self,
        then: dict[str, _LocalBinding],
        else_: dict[str, _LocalBinding] | None,
    ) -> dict[str, _LocalBinding]:
        """Validate and combine alternatives without publishing their bindings."""
        if else_ is not None:
            staged_query = self._is_staged
            for name, else_binding in else_.items():
                then_binding = then.get(name)
                if then_binding is not None and staged_query(then_binding.value) != staged_query(
                    else_binding.value
                ):
                    raise TypeError(
                        f"typed staged initialization: {name!r} is staged on one "
                        f"branch of this if and a host value on the other — a "
                        f"name read after the join must be staged on every path. "
                        f"Bind a typed constant instead: {name} = pl.const(..., dtype)"
                    )
        branch_locals = [then] if else_ is None else [then, else_]
        union: dict[str, _LocalBinding] = {}
        for mapping in branch_locals:
            union.update(mapping)
        self._poison_control_dependent_host_literals(union, then, else_)
        return union

    def _poison_control_dependent_host_literals(
        self,
        union: dict[str, _LocalBinding],
        then: dict[str, _LocalBinding],
        else_: dict[str, _LocalBinding] | None,
    ) -> None:
        """Replace control-dependent host literals in ``union`` with join poison.

        The union merge keeps one branch's binding (the else value when both
        branches bind, the single branch's value otherwise), which is exactly
        the wrong semantics for a *host* value: it emits no IR, so no pass
        can rebuild the join — every post-join host read constant-folds on
        the kept literal regardless of the staged predicate. The typed-
        staged-initialization guards catch the staged↔host flips at bind
        time; this is the host→host case, visible only here, at the join.

        Both branches binding the same clean host literal is path-independent.
        Poison from either incoming path, or an absent binding on one path,
        remains control-dependent until an unconditional rebind replaces it.
        """
        staged_query = self._is_staged
        for name, binding in union.items():
            bound = binding.value
            if isinstance(bound, _JoinPoisonedHost) or staged_query(bound):
                continue  # already poisoned by a nested join, or staged (P2 convergence)
            then_value = then[name].value if name in then else _UNBOUND
            else_value = else_[name].value if else_ is not None and name in else_ else _UNBOUND
            incoming_poison = next(
                (value for value in (then_value, else_value) if isinstance(value, _JoinPoisonedHost)), None
            )
            if incoming_poison is not None:
                union[name] = _LocalBinding(incoming_poison, binding.is_host)
                continue
            if then_value is not _UNBOUND and else_value is not _UNBOUND:
                if (
                    not staged_query(then_value)
                    and not staged_query(else_value)
                    and not _host_literals_agree(then_value, else_value)
                ):
                    union[name] = _LocalBinding(
                        _JoinPoisonedHost(
                            bound,
                            "is a host value that differs between this if's branches "
                            f"(then {then_value!r}, else {else_value!r})",
                        ),
                        binding.is_host,
                    )
                continue
            # One branch binds: a rebind of the pre-if value is equally
            # control-dependent. Both branch mappings are popped by now, so
            # the visible binding below is exactly the pre-if value (a bound
            # host ``None`` included — presence is explicit here).
            prior = self._visible_binding(name)
            if isinstance(prior, _JoinPoisonedHost):
                union[name] = _LocalBinding(prior, binding.is_host)
                continue
            if prior is _UNBOUND:
                union[name] = _LocalBinding(
                    _JoinPoisonedHost(bound, "is a host value not bound on every staged branch"),
                    binding.is_host,
                )
                continue
            if staged_query(prior):
                continue  # the bind-time guards own staged/host flips
            if not _host_literals_agree(bound, prior):
                union[name] = _LocalBinding(
                    _JoinPoisonedHost(
                        bound,
                        f"is a host value rebound on only one branch of this if "
                        f"({bound!r} there, {prior!r} before the if)",
                    ),
                    binding.is_host,
                )

    def eval_conditional_test(self, predicate: object) -> bool:
        """Truth-test a host ternary condition without selecting staged values.

        The Frame has no expression-selection contract. Rejection invalidates
        the invocation even if native cleanup suppresses the diagnostic.
        Returning a bool preserves one truth test and leaves both arms lazy.
        """
        self._reject_finalized("conditional expression")
        self._reject_pending_result("conditional expression")
        if self._is_staged(predicate):
            self._abandoned_staging = True
            raise InterpreterError(
                "a conditional expression requires a host predicate; staged predicates "
                "are unsupported here — use an if statement for staged control flow"
            )
        return bool(predicate)

    def eval_match_subject(self, subject: object) -> object:
        """Validate a ``match`` subject before native pattern dispatch.

        Pattern matching has no Frame-owned selection contract. Host subjects
        keep Python's native matching behavior, while staged subjects abandon
        the invocation instead of being silently consumed by CPython.
        """
        self._reject_finalized("match")
        self._reject_pending_result("match")
        if self._is_staged(subject):
            self._abandoned_staging = True
            raise InterpreterError(
                "a match statement requires a host subject; staged subjects are unsupported here"
            )
        return subject

    def eval_and(self, a: object, thunk: Callable[[], object], *, predicate: bool = False) -> object:
        """Evaluate ``and`` with a lazy right-hand thunk.

        In predicate context, a host short circuit returns its truth decision;
        value context returns the selected operand without another truth test.
        Rejected while a pending result construct is on top before the thunk
        runs: no legal result binding can consume the result, so evaluating
        the right-hand side during the result-binding phase is rejected up
        front.
        """
        self._reject_finalized("and")
        self._reject_pending_result("and")
        if self._is_staged(a):
            rhs = thunk()
            with self._frame_callback():
                return self._frame().logical_and(a, rhs)
        if not a:
            return False if predicate else a
        return thunk()

    def eval_or(self, a: object, thunk: Callable[[], object], *, predicate: bool = False) -> object:
        """Evaluate ``or`` with a lazy right-hand thunk (as ``eval_and``)."""
        self._reject_finalized("or")
        self._reject_pending_result("or")
        if self._is_staged(a):
            rhs = thunk()
            with self._frame_callback():
                return self._frame().logical_or(a, rhs)
        if a:
            return True if predicate else a
        return thunk()

    def eval_not(self, a: object) -> object:
        """Evaluate host negation or the Frame's staged negation."""
        self._reject_finalized("not")
        self._reject_pending_result("not")
        if self._is_staged(a):
            with self._frame_callback():
                return self._frame().logical_not(a)
        return not a

    def on_begin_with(
        self, ctxobj: object, name: str | None = None, single_call_body: bool = False
    ) -> _WithAdapter[V]:
        """Prepare a context manager for host or staged execution.

        Both execution kinds install one WithConstruct and return a generated
        context manager: host execution wraps the user's context manager
        (preserving its protocol exactly), and staged execution follows the
        same public host contract through staged hooks. ``name`` identifies a
        single ``as`` target. ``single_call_body`` is the rewriter's static
        fact that the with-body is exactly one call-valued statement (the
        parser's body-shape rule) — consumed by constructs whose IR shape
        depends on it (``pl.spmd``'s direct-dispatch vs InCore-wrapped form).
        """
        self._reject_finalized("on_begin_with")
        self._reject_pending_result("on_begin_with")
        self._note_statement()
        with self._frame_callback():
            opened = self._frame().create_with_construct(
                self, ctxobj, name, single_call_body=single_call_body
            )
        if opened is not None:
            self._construct_stack.append(opened.construct)
            return _WithAdapter(self, opened.construct, opened.binding)
        # The Frame declined. Native with owns host protocol validation and
        # special-method lookup; instance attributes are not that protocol.
        construct = WithConstruct[V](ctxobj)
        self._construct_stack.append(construct)
        return _WithAdapter(self, construct, None)

    def _discard_construct(self, construct: Construct[V]) -> None:
        """Remove an abandoned construct without success-path finalization.

        Native with adapters already own __exit__; no skipped close is replayed
        here. Discard staged branch maps and record that the language Frame
        cannot resume because its partially emitted state cannot be rolled back.
        """
        self._abandoned_staging |= construct.is_staged()
        self._completion = None
        if isinstance(construct, IfConstruct):
            self._then_completion.pop(construct, None)
        if self._construct_stack and self._construct_stack[-1] is construct:
            self._construct_stack.pop()
        else:
            self._construct_stack.remove(construct)
        self._forget_while_site(construct)
        if construct is self._pending_result:
            self._pending_result = None
        if isinstance(construct, IfConstruct) and construct.is_staged():
            self._settle_staged_if_branches(construct, Closed(BranchDisposition.DISCARD))
        self._settle_staged_loop_body(construct, Closed(BranchDisposition.DISCARD))

    def _exit_with_construct(self, construct: WithConstruct[V], exc: tuple[object, ...] | None) -> None:
        """Close a ``with`` Construct when its generated context manager exits.

        In LIFO order the Construct closes now and leaves the stack — a
        result-producing close instead stays as the exact top pending result
        construct (the same protocol as :meth:`exit_construct`), because the
        code following the ``with`` statement is where its result bindings
        land. When an inner Construct's generated exit was skipped (a raise
        or a host return), the Construct cannot close out of order: a host Construct
        still owes its context manager exactly one ``__exit__`` now
        (``out_of_order_exit``), while a staged Construct defers its builder
        close to :meth:`close` on the success path or is discarded with the
        one-shot Sema on the exception path.

        An exception unwinding *through* a staged with skips its staged close
        entirely (no staged finalization during exceptional exit): the
        Construct stays on the stack until an enclosing host manager discards
        it or the exception escapes with the one-shot Sema. Discarding partial
        staging invalidates resumption: the Frame exposes no rollback protocol.
        A host with still receives its exception triple and suppression exactly
        once, and host-only abandoned constructs are safely removed.

        A normal exit cannot cross an inner pending result construct: a
        result-producing region opened inside the with and not yet finished
        by its result bindings sits above this Construct, and closing the
        with now would collect everything after it inside the still-open
        region. The result bindings must finish inside the with; an
        unwinding exit takes the discard path instead — the pending result
        construct dies with the one-shot Sema.
        """
        self._reject_finalized("with exit", cleanup=True)
        unwinding = exc is not None and any(e is not None for e in exc)
        if unwinding and not construct.is_staged():
            # A suppressed exception cancels a return that was pending from
            # the protected body. Otherwise ``close`` would publish a return
            # that native Python discarded while unwinding the host manager.
            if not self._cleanup_depth:
                self._clear_host_return()
        if unwinding and not construct.is_staged():
            # An exception skips inner if/loop closing events. Restore the
            # enclosing host manager's boundary before its __exit__ callback,
            # which may suppress the exception and resume the generated body.
            while self._construct_stack and self._construct_stack[-1] is not construct:
                self._discard_construct(self._construct_stack[-1])
        if self._construct_stack and self._construct_stack[-1] is construct:
            if unwinding and construct.is_staged():
                return
            result = construct.close(exc)
            if isinstance(result, AwaitingResultBindings):
                # The same protocol as ``exit_construct``: a result-producing
                # close leaves the Construct on the stack as the exact top
                # pending result construct instead of a silently discarded
                # typed result.
                self._pending_result = construct
                return
            self._construct_stack.pop()
        else:
            unwinding = exc is not None and any(e is not None for e in exc)
            if not unwinding and self._pending_result is not None:
                construct.out_of_order_exit(exc)
                raise InterpreterError(
                    f"the with cannot close while the staged "
                    f"{self._pending_result.kind} awaits its result "
                    "bindings — finish the result bindings inside the with"
                )
            construct.out_of_order_exit(exc)

    # —— transfers ——
    def break_(self) -> bool:
        """Handle ``break``; return whether the native ``break`` should run.

        The nearest loop — host or staged — is the target; the trace
        interpreter never skips it for a more convenient outer loop. The one
        crossing is a Construct that declares itself no transfer target at all
        (:meth:`Construct.transfer_target_action`): a region that lowers to a
        scope has no loop for the keyword to bind to, so the walk looks
        outward. A staged target receives the exact callback and suppresses
        the native keyword; a host target permits the native keyword only when
        no staged Construct intervenes, because the alternate staged path was
        not collected.
        """
        self._reject_finalized("break")
        self._reject_pending_result("break")
        return self._transfer("break")

    def continue_(self) -> bool:
        """Handle ``continue``; as :meth:`break_` with the same contract."""
        self._reject_finalized("continue")
        self._reject_pending_result("continue")
        return self._transfer("continue")

    def _transfer(self, keyword: str) -> bool:
        target: Construct[V] | None = None
        crossed: Construct[V] | None = None
        staged_seen = False
        for construct in reversed(self._construct_stack):
            if construct.kind in _LOOP_KINDS:
                if construct.transfer_target_action() is TransferTargetAction.CROSS:
                    # A region that lowers to a scope, not a loop: the keyword
                    # binds to the nearest *enclosing* loop, or to nothing.
                    crossed = crossed if crossed is not None else construct
                    staged_seen = staged_seen or construct.is_staged()
                    continue
                target = construct
                break
            staged_seen = staged_seen or construct.is_staged()
        if target is None:
            if crossed is not None:
                # No enclosing loop: the crossed Construct owns the rejection
                # (its region shapes have no loop to bind to). A hook that
                # returns is a contract violation — never a silent native
                # keyword.
                if staged_seen:
                    self._abandoned_staging = True
                crossed.on_unbound_transfer(self, keyword)
                raise InterpreterError(
                    f"the crossed {crossed.kind} Construct did not reject a targetless '{keyword}'"
                )
            return True  # no loop construct: the host keyword is harmless
        if self._transfer_cancels_host_return(target):
            self._clear_host_return()
        if target.is_staged():
            if not isinstance(target, LoopTransfer):
                raise InterpreterError(
                    f"the staged {target.kind} Construct does not implement the "
                    "transfer callbacks (on_break/on_continue)"
                )
            self._complete(_CompletionKind.BREAK if keyword == "break" else _CompletionKind.CONTINUE, target)
            body = self._loop_body_locals.get(target)
            if body is not None:
                snapshot: dict[str, _LocalBinding] = {}
                in_body = False
                for mapping in self._branch_locals:
                    in_body |= mapping is body
                    if in_body:
                        snapshot.update(mapping)
                self._loop_transfer_locals.setdefault(target, []).append(snapshot)
            if keyword == "break":
                target.on_break(self)
            else:
                target.on_continue(self)
            return False
        if staged_seen:
            self._abandoned_staging = True
            raise InterpreterError(
                f"native {keyword} targets a host loop across an open staged "
                "Construct — the alternate staged path was not collected; "
                "restructure the loop or make the target staged"
            )
        return True

    def exit_construct(self, else_follows: bool = False) -> None:
        """Pop and close the top Construct, committing staged branches.

        A result-producing close leaves the exact Construct on the stack as
        a pending result construct instead of removing it; its per-branch
        mappings, if any, are dropped rather than committed — only result
        bindings may export an explicit region's results.

        ``else_follows`` is the source rewriter's static ``has_else`` fact:
        the close runs from inside the loop's ``else`` suite. A staged loop
        rejects the close there — its host loop exits through the predicate
        after one representative iteration, so the else would be collected
        unconditionally rather than skipped by ``break``; a host loop keeps
        its native else.

        A malformed close is a loud rejection, never a silent no-op: a close
        with no open Construct (the empty stack) and a double close that
        exhausted the stack both raise an :class:`InterpreterError` naming
        the construct kind — the previous silent acceptance let an
        unbalanced event stream pop and close an enclosing construct the
        caller never meant to close.
        """
        self._reject_finalized("exit_construct")
        if not self._construct_stack:
            if self._last_closed is not None:
                raise InterpreterError(
                    f"exit_construct: the {self._last_closed.kind} construct is "
                    "already closed — a double close"
                )
            raise InterpreterError("exit_construct: no construct is open — a close without an open")
        top = self._construct_stack[-1]
        if top is self._pending_result:
            raise InterpreterError(
                "exit_construct cannot close a pending result construct — "
                "result bindings must finish it first"
            )
        self._reject_staged_loop_else(top, else_follows)
        self._finalize_construct(top)

    def _finalize_construct(self, top: Construct[V]) -> CloseResult:
        """Close the exact top Construct and settle its staged branch/loop locals
        before removing it and pruning its while-site bookkeeping. The single
        close path: ``exit_construct`` and ``close`` both land here, so every
        close performs the same branch-local
        cleanup (``_if_branch_locals`` / ``_branch_locals``).

        A result-producing close re-pushes the exact Construct as the pending
        result construct instead of removing it; its per-branch mappings, if
        any, are dropped rather than committed.
        """
        try:
            result = top.close()
            # Settling can reject a staged/host join after close succeeds.
            # Keep the construct installed until both steps finish so a host
            # context manager cannot suppress the failure and publish a partial trace.
            if isinstance(top, IfConstruct) and top.is_staged():
                self._settle_staged_if_branches(top, result)
            self._settle_staged_loop_body(top, result)
        except BaseException:
            # Keep a failed staged construct installed so an enclosing host
            # context manager can discard it and invalidate this partial trace.
            # Popping first lets a suppressing manager resume and publish
            # events after a builder close has already failed.
            if top.is_staged():
                self._abandoned_staging = True
            raise
        self._construct_stack.pop()
        if isinstance(result, AwaitingResultBindings):
            self._construct_stack.append(top)
            self._pending_result = top
        else:
            self._last_closed = top
            self._forget_while_site(top)
        if (
            top.kind in _LOOP_KINDS
            and top.is_staged()
            and top.transfer_target_action() is TransferTargetAction.ACCEPT
        ):
            # A representative iteration may terminate, but the runtime loop
            # may execute zero iterations; its following source stays live.
            self._completion = None
        return result

    def _settle_staged_loop_body(self, top: Construct[V], result: CloseResult) -> None:
        """Join a real loop's representative body against its zero-iteration path."""
        body = self._loop_body_locals.pop(top, None)
        transfers = self._loop_transfer_locals.pop(top, ())
        if body is None:
            return
        if not self._branch_locals or self._branch_locals[-1] is not body:
            raise InterpreterError("the staged loop body mapping must be the top of the mapping chain")
        self._branch_locals.pop()
        # Ordinary loop closes use NOT_APPLICABLE (the disposition names if
        # branches). Pending results and explicit discard export no body locals.
        if isinstance(result, Closed) and result.branches is not BranchDisposition.DISCARD:
            # Keep transfers separate until the loop closes: poisoning the
            # body's live continuation earlier would reject valid reads on
            # paths that did not take the transfer. Return paths do not rejoin
            # the loop and are deliberately absent from these snapshots.
            if self._completion is not None:
                if not transfers:
                    return
                body, *transfers = transfers
            for transfer in transfers:
                body = self._joined_branch_locals(body, transfer)
            self._merge_branch_locals(body, None)

    def _settle_staged_if_branches(self, top: IfConstruct[V], result: CloseResult) -> None:
        """Drop or commit the staged if's per-branch locals mappings at its close."""
        pair = self._if_branch_locals.pop(top, None)
        active_completion = self._completion
        then_completion = self._then_completion.pop(top, None)
        if pair is not None:
            active = self._branch_locals.pop()
            if pair[1] is None:
                then, else_ = active, None
            else:
                then_mapping = pair[0]
                then, else_ = then_mapping, active
            if pair[1] is None:
                then_completion, active_completion = active_completion, None
            if isinstance(result, Closed) and result.branches is BranchDisposition.COMMIT:
                if then_completion is None and active_completion is None:
                    self._merge_branch_locals(then, else_)
                elif then_completion is None or active_completion is None:
                    # Only a reachable branch contributes bindings at the join.
                    live = then if then_completion is None else (else_ or {})
                    target = self._branch_locals[-1] if self._branch_locals else self._current_frame().ns
                    target.update(live)
        self._completion = (
            _CompletionKind.BRANCHES
            if then_completion is not None and active_completion is not None
            else None
        )

    def in_host_mode(self) -> bool:
        """Return whether no staged Construct is active."""
        return not any(construct.is_staged() for construct in self._construct_stack)

    def bind(self, name: str, value: object) -> object:
        """Bind a walrus target once and return the stored representation."""
        return self._route_bind(name, value)

    def _note_statement(self) -> None:
        """Flip the prologue fact: a statement-position event was collected."""
        self._collected_statement = True

    # —— result binding phase ——
    def _reject_pending_result(self, op: str) -> None:
        if self._pending_result is not None:
            raise InterpreterError(
                f"{op}: result bindings for the staged "
                f"{self._pending_result.kind} must complete before another "
                "operation is traced"
            )

    def _finish_pending_result(self, construct: Construct[V]) -> None:
        if self._pending_result is not construct:
            raise InterpreterError(
                "the final result binding must address the innermost pending result construct"
            )
        if not self._construct_stack or self._construct_stack[-1] is not construct:
            raise InterpreterError("the completed construct is not the innermost active construct")
        self._construct_stack.pop()
        self._pending_result = None
        self._forget_while_site(construct)

    # —— trusted queries ——
    # Frame and Construct receive the trace interpreter and may query active structure
    # (the contracts are on the methods below).

    def current_construct(self) -> Construct[V] | None:
        """The innermost open Construct (the exact object)."""
        return self._construct_stack[-1] if self._construct_stack else None

    def active_constructs(self, innermost_first: bool = True) -> tuple[Construct[V], ...]:
        """A snapshot of the open Constructs, innermost first by default.

        A copy, never a live view of the stack; callers must not cache the
        order across interpreter mutations.
        """
        constructs = tuple(self._construct_stack)
        return constructs[::-1] if innermost_first else constructs

    def nearest_kind(self, *kinds: str) -> Construct[V] | None:
        """The innermost open Construct of one of ``kinds``, or ``None``.

        Never skips a nearer construct of another kind to reach an outer one.
        """
        for construct in reversed(self._construct_stack):
            if construct.kind in kinds:
                return construct
        return None

    def nearest_supporting(self, interface_tag: str) -> Construct[V] | None:
        """The innermost open Construct advertising ``interface_tag``.

        Tags are opaque to the trace interpreter; language Construct
        subclasses declare the vocabulary (see
        :meth:`Construct.supports_interface`).
        """
        for construct in reversed(self._construct_stack):
            if construct.supports_interface(interface_tag):
                return construct
        return None

    def nearest_zero_operand_yield(self) -> ZeroOperandYieldSelection[V] | None:
        """The innermost Construct that answers a zero-operand yield (ACCEPT or BLOCK).

        The trace interpreter owns ordered target selection: the walk visits
        active Constructs innermost-first, may cross CROSS Constructs, and
        never skips a nearer eligible target. The Construct owns language
        eligibility through its typed ``zero_operand_yield`` answer; the caller
        dispatches on the selection's exact Construct and action.
        """
        for construct in reversed(self._construct_stack):
            action = construct.zero_operand_yield()
            if action is not ZeroOperandYieldAction.CROSS:
                return ZeroOperandYieldSelection(construct, action)
        return None

    def staged_control_flow_active(self) -> bool:
        """Whether staged control flow (if/for/while) is active — the
        typed-staged-initialization join fact."""
        return any(
            construct.is_staged() and construct.kind in _CF_KINDS for construct in self._construct_stack
        )

    def staged_control_flow_above(self, owner: object) -> bool:
        """Whether a staged if/for/while is active above the construct owning ``owner``.

        ``owner`` is matched by identity against each active construct's
        ``_descriptor`` (the trace-protocol object whose region the construct
        wraps) — a generic attribute read, so the collector stays frontend-
        agnostic. Answers "is this point inside a nested control-flow *body*
        of the region that owns ``owner``" — the scope-level declaration
        position question (a declaration is legal at the owner's body top
        level, where only the owning construct intervenes). Conservative when
        no active construct owns ``owner``: a position that cannot be located
        is rejected rather than guessed at."""
        found_owner = False
        for construct in reversed(self._construct_stack):
            if getattr(construct, "_descriptor", None) is owner:
                found_owner = True
                break
            if construct.is_staged() and construct.kind in _CF_KINDS:
                return True
        return not found_owner

    def pending_result(self) -> Construct[V] | None:
        """The exact top pending result Construct, if result bindings await it."""
        return self._pending_result

    def _visible_binding(self, name: str) -> object:
        """The currently visible instrumented value of ``name``, or ``_UNBOUND``.

        Presence-explicit unlike :meth:`current_binding`: a bound host
        ``None`` is a value, not absence, and the join checks must not
        confuse the two.
        """
        for mapping in reversed(self._branch_locals):
            if name in mapping:
                return mapping[name].value
        frame = self._current_frame()
        if name in frame.ns:
            return frame.ns[name].value
        return _UNBOUND

    def current_binding(self, name: str) -> tuple[bool, object | None]:
        """The current host-binding facts for ``name``.

        Returns ``(was_host_bind, value)``: whether the name's most recent
        instrumented binding stored a host value, and the currently visible
        value of the instrumented local (or ``None`` when unbound). Per-branch
        mappings take precedence, matching instrumented reads.
        """
        frame = self._current_frame()
        for mapping in reversed(self._branch_locals):
            if name in mapping:
                return (mapping[name].is_host, mapping[name].value)
        if name in frame.ns:
            return (frame.ns[name].is_host, frame.ns[name].value)
        return (False, None)

    def host_bound_names(self) -> frozenset[str]:
        """A snapshot of the current frame's host-bound names."""
        visible = dict(self._current_frame().ns)
        for mapping in self._branch_locals:
            visible.update(mapping)
        return frozenset(name for name, binding in visible.items() if binding.is_host)

    def host_carried(self, name: str) -> bool:
        """Whether a name was host-bound when the innermost staged loop activated.

        The snapshot precedes the representative body iteration, including for
        a while that first executes host iterations. Body-local scratch is not
        carried by that loop. Only real staged loops capture a snapshot: native
        host loops and loop-shaped CROSS scopes retain the enclosing loop's
        carry boundary. The language Frame owns rejection of carried host writes;
        this query does not replace the collector's post-loop join checks.
        """
        for construct in reversed(self._construct_stack):
            if construct._host_carry_entry is not None:
                return name in construct._host_carry_entry
        return False

    def restore_host_bound(self, names: Iterable[str]) -> None:
        """Restore a host-binding snapshot (explicit-if branch reset)."""
        # Compatibility for explicit-region adapters: restore facts on each
        # visible binding's owning namespace, never on a separate global set.
        host_names = frozenset(names)
        seen: set[str] = set()
        for mapping in [*reversed(self._branch_locals), self._current_frame().ns]:
            for name, binding in mapping.items():
                if name not in seen:
                    mapping[name] = _LocalBinding(binding.value, name in host_names)
                    seen.add(name)


__all__ = [
    "ForConstruct",
    "IfConstruct",
    "LoopTransfer",
    "Interpreter",
    "Construct",
    "InterpreterError",
    "ZeroOperandYieldAction",
    "ZeroOperandYieldSelection",
    "TransferTargetAction",
    "WhileConstruct",
    "WithConstruct",
]
