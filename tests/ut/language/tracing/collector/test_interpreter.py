# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Interpreter unit tests: the namespace chain, the frame lifecycle,
the event rows, and the Construct-stack contract — one ordered stack of Construct
objects, exact callback identity, the while's lazy staging decision, one
representative loop iteration, transfers, and pending result constructs."""

from contextlib import suppress

import pytest
from pypto.language.tracing.collector import StatementDisposition, instrument
from pypto.language.tracing.collector.interface import (
    AwaitingResultBindings,
    BindingResult,
    BranchDisposition,
    Closed,
    CloseResult,
    FinalResultBinding,
    ForOpen,
    HostBinding,
    NullFrame,
    NullSema,
    PartialResultBinding,
    StagedBinding,
    WithOpen,
)
from pypto.language.tracing.collector.interpreter import (
    ForConstruct,
    IfConstruct,
    Interpreter,
    InterpreterError,
    TransferTargetAction,
    WhileConstruct,
    WithConstruct,
    ZeroOperandYieldAction,
)


def make_interpreter():
    return Interpreter(NullSema())


def test_enter_exit_frame_binds_parameters():
    rt = make_interpreter()
    rt.enter_frame(a=1, b=2)
    assert rt.vars.a == 1
    assert rt.vars.b == 2
    rt.exit_frame()
    assert rt._frames == []


def test_vars_write_read_frame_ns():
    rt = make_interpreter()
    rt.enter_frame()
    rt.vars.x = 41
    assert rt.vars.x == 41
    rt.vars.x = rt.vars.x + 1
    assert rt.vars.x == 42


def test_unbound_read_raises():
    rt = make_interpreter()
    rt.enter_frame()
    with pytest.raises(UnboundLocalError):
        rt.vars.never_bound


def test_branch_local_chain_walk():
    """reads chain-walk the per-branch locals mappings innermost-first; the chain is
    empty in simulation mode but the walk is structural."""
    rt = make_interpreter()
    rt.enter_frame()
    rt.vars.x = "frame"
    rt._branch_locals.append({})
    rt.vars.x = "then"
    assert rt.vars.x == "then"
    rt._branch_locals.pop()
    assert rt.vars.x == "frame"


def test_emit_passthrough():
    rt = make_interpreter()
    rt.enter_frame()
    assert rt._emit(42) == 42
    assert rt._emit(None) is None


def test_legacy_frame_counts_host_results_as_statements():
    class UserValue:
        # A user object cannot exempt its call from ordinary statement
        # accounting merely by resembling a language-specific marker.
        annotation_state = True

    class Frame(NullFrame):
        def note_interpreter(self, interpreter):
            self.interpreter = interpreter

    frame = Frame()

    class Sema(NullSema):
        def begin_frame(self):
            return frame

    def kernel(producer):
        producer()

    assert instrument(kernel, Sema())(UserValue) is None
    assert frame.interpreter.collected_statement()


@pytest.mark.parametrize(
    "order, before, final",
    [
        (("annotation", "annotation"), [False, False], False),
        (("annotation", "statement"), [False, False], True),
        (("statement", "annotation"), [False, True], True),
    ],
)
def test_frame_disposition_owns_annotation_accounting(order, before, final):
    annotation, statement = object(), object()
    values = {"annotation": annotation, "statement": statement}
    effects = []
    states = []
    emitted = []

    class Frame(NullFrame):
        def note_interpreter(self, interpreter):
            self.interpreter = interpreter

        def expression_statement(self, interpreter, value, span=None) -> StatementDisposition | None:
            states.append(interpreter.collected_statement())
            if value is annotation:
                return StatementDisposition.ANNOTATION_ONLY
            emitted.append(value)
            return StatementDisposition.STATEMENT

    frame = Frame()

    class Sema(NullSema):
        def begin_frame(self):
            return frame

    def producer(value):
        effects.append(value)
        return value

    def kernel(first, second):
        producer(first)
        producer(second)

    expected = [values[name] for name in order]
    assert instrument(kernel, Sema())(*expected) is None
    assert effects == expected
    assert states == before
    assert emitted == [value for value in expected if value is statement]
    assert frame.interpreter.collected_statement() is final


@pytest.mark.parametrize("after_statement", [False, True])
def test_frame_rejection_precedes_statement_accounting(after_statement):
    error = ValueError("annotation rejected by Frame")
    annotation, statement = object(), object()
    effects = []

    class Frame(NullFrame):
        def note_interpreter(self, interpreter):
            self.interpreter = interpreter

        def expression_statement(self, interpreter, value, span=None) -> StatementDisposition | None:
            if value is annotation:
                # A real metadata handler (such as func_attr) owns its own
                # prologue validation; failed handling must not alter state.
                raise error
            return StatementDisposition.STATEMENT

    frame = Frame()

    class Sema(NullSema):
        def begin_frame(self):
            return frame

    def producer(value):
        effects.append(value)
        return value

    def first_event():
        producer(annotation)

    def later_event():
        producer(statement)
        producer(annotation)

    kernel = later_event if after_statement else first_event
    with pytest.raises(ValueError) as raised:
        instrument(kernel, Sema())()
    assert raised.value is error
    assert effects == ([statement, annotation] if after_statement else [annotation])
    assert frame.interpreter.collected_statement() is after_statement


def test_return_forwards_single_tuple_none():
    rt, frame = _staged_interpreter()
    rt.return_(7)
    rt.return_(1, 2)
    rt.return_()
    assert frame.rets == [[7], [1, 2], None]
    # Diagnostics belong to the Frame callback, not a reserved kernel local.
    with pytest.raises(UnboundLocalError):
        rt.vars.__return__


def test_bind_returns_value_and_routes():
    rt = make_interpreter()
    rt.enter_frame()
    assert rt.bind("n", 5) == 5
    assert rt.vars.n == 5


def test_in_host_mode_true_in_simulation():
    rt = make_interpreter()
    rt.enter_frame()
    assert rt.in_host_mode() is True
    # even with host constructs pushed
    rt._construct_stack.append(IfConstruct(True))
    assert rt.in_host_mode() is True


# ------------------------------------------------------------------------


def test_eval_if_then_else_truth_table():
    rt = make_interpreter()
    rt.enter_frame()
    for truthy, falsy in [(True, False), (1, 0), ("x", "")]:
        rt.eval_if(truthy)
        assert rt.eval_then() is True
        rt.eval_else()
        assert rt.eval_else_active() is False
        rt.exit_construct()
        rt.eval_if(falsy)
        assert rt.eval_then() is False
        rt.eval_else()
        assert rt.eval_else_active() is True
        rt.exit_construct()
    assert rt._construct_stack == []


def test_if_host_construct_balance():
    """eval_if installs a host IfConstruct, exit_construct removes it — balanced
    by construction; writes in the taken branch land in the frame ns."""
    rt = make_interpreter()
    rt.enter_frame()
    rt.eval_if(True)
    assert len(rt._construct_stack) == 1
    assert isinstance(rt._construct_stack[0], IfConstruct)
    assert rt._construct_stack[0].kind == "if"
    if rt.eval_then():
        rt.vars.x = 1
    rt.eval_else()
    if rt.eval_else_active():
        rt.vars.x = 2
    rt.exit_construct()
    assert rt._construct_stack == []
    assert rt.vars.x == 1


class _CloseCountingIf(IfConstruct):
    """A host if recording how many times its ``close`` ran — the probe for
    malformed-close rejection tests."""

    def __init__(self, guard: bool) -> None:
        super().__init__(guard)
        self.closes = 0

    def close(self):
        self.closes += 1
        return Closed()


def test_exit_construct_rejects_close_without_open():
    """A close with no open construct is a loud InterpreterError, never a
    silent no-op — the old behavior swallowed an unbalanced event stream."""
    rt = make_interpreter()
    rt.enter_frame()
    with pytest.raises(InterpreterError, match="exit_construct: no construct is open"):
        rt.exit_construct()
    assert rt._construct_stack == []


def test_exit_construct_rejects_double_close_naming_the_kind():
    """A double close that exhausts the stack is a loud rejection naming the
    already-closed construct's kind; the construct itself is closed exactly
    once (a close-counting probe) — the second close must not reach it."""
    rt = make_interpreter()
    rt.enter_frame()
    rt.eval_if(True)
    outer = rt._construct_stack[-1]
    rt.exit_construct()
    assert rt._construct_stack == []
    with pytest.raises(InterpreterError, match="exit_construct: the if construct is already closed"):
        rt.exit_construct()
    assert isinstance(outer, IfConstruct)

    # the same rejection with a recording construct: close ran exactly once
    rt2 = make_interpreter()
    rt2.enter_frame()
    counting = _CloseCountingIf(True)
    rt2._construct_stack.append(counting)
    rt2.exit_construct()
    with pytest.raises(InterpreterError, match="already closed"):
        rt2.exit_construct()
    assert counting.closes == 1  # the outer construct is NOT closed a second time


def test_predicate_single_eval():
    evals = []
    rt = make_interpreter()
    rt.enter_frame()
    rt.eval_if(evals.append(1) or True)
    assert evals == [1]  # the predicate expression itself evaluated once


# ------------------------------------------------------------------------


def test_begin_for_host_returns_iterable():
    rt = make_interpreter()
    rt.enter_frame()
    it = [1, 2, 3]
    assert rt.begin_for(it) is it
    assert len(rt._construct_stack) == 1
    assert isinstance(rt._construct_stack[0], ForConstruct)
    assert rt._construct_stack[0].kind == "for"
    rt.exit_construct()
    assert rt._construct_stack == []


def test_begin_for_zero_iteration_balanced():
    rt = make_interpreter()
    rt.enter_frame()
    for x in rt.begin_for([]):
        rt.vars.x = x
    rt.exit_construct()
    assert rt._construct_stack == []


def test_eval_bool_pushes_once_per_site():
    """eval_bool installs the site's WhileConstruct on the thunk's first call
    only (keyed by the thunk's identity) — repeated head evaluations do not
    grow the stack."""
    rt = make_interpreter()
    rt.enter_frame()
    thunk = lambda: False  # noqa: E731 - a fresh thunk per site is the subject
    for _ in range(3):
        assert rt.eval_bool(thunk) is False
    assert len(rt._construct_stack) == 1
    rt.exit_construct()
    assert rt._construct_stack == []


def test_two_while_sites_tracked_independently():
    rt = make_interpreter()
    rt.enter_frame()
    t1 = lambda: False  # noqa: E731 - distinct thunks for distinct sites
    t2 = lambda: False  # noqa: E731 - distinct thunks for distinct sites
    rt.eval_bool(t1)
    rt.eval_bool(t2)
    assert len(rt._construct_stack) == 2
    rt.exit_construct()
    rt.exit_construct()
    assert rt._construct_stack == []


def test_eval_bool_unstable_thunk_leaks_without_hoist():
    """``eval_bool`` dedups the construct install by the thunk's *object
    identity* — a stable (hoisted) thunk is O(1); a fresh thunk per call
    (the pre-hoist inline-lambda shape) is not. This pins the interpreter
    contract that motivates the source rewriter's while-thunk hoist."""
    rt = make_interpreter()
    rt.enter_frame()
    for _ in range(5):
        rt.eval_bool(lambda: False)  # a fresh thunk each call → distinct objects
    assert len(rt._construct_stack) == 5  # unstable → one install per call
    rt.close()
    # the hoisted shape (one thunk, re-driven by the host while) is O(1):
    rt2 = make_interpreter()
    rt2.enter_frame()
    thunk = lambda: False  # noqa: E731 - a stable thunk is the emitted shape
    for _ in range(5):
        rt2.eval_bool(thunk)
    assert len(rt2._construct_stack) == 1  # stable → one install
    rt2.close()


def test_host_while_site_redrive_stays_balanced():
    """A host loop re-driving a closed host while site installs a fresh
    construct for the site — the stack stays balanced across outer iterations."""
    rt = make_interpreter()
    rt.enter_frame()
    thunk = lambda: False  # noqa: E731 - the hoisted per-site thunk
    for _ in range(3):  # an outer host loop re-driving the site
        while rt.eval_bool(thunk):  # noqa: B023 - the thunk is stable
            pass
        rt.exit_construct()  # the generated trailing exit
    assert rt._construct_stack == []
    rt.close()


# ------------------------------------------------------------------------


def test_eval_and_or_short_circuit():
    rt = make_interpreter()
    rt.enter_frame()
    fired = []

    def probe():
        fired.append(1)
        return "rhs"

    assert rt.eval_and(0, probe) == 0
    assert fired == []
    assert rt.eval_and(1, probe) == "rhs"
    assert fired == [1]
    assert rt.eval_or(1, probe) == 1
    assert fired == [1]
    assert rt.eval_or(0, probe) == "rhs"
    assert fired == [1, 1]


def test_eval_not():
    rt = make_interpreter()
    rt.enter_frame()
    assert rt.eval_not(0) is True
    assert rt.eval_not(1) is False
    assert rt.eval_not("") is True


def test_break_continue_host_return_true():
    rt = make_interpreter()
    rt.enter_frame()
    assert rt.break_() is True
    assert rt.continue_() is True


def test_on_begin_with_host_preserves_cm_protocol():
    """A host ``with`` wraps the user's context manager: entry, exit,
    exception triple, and suppression fire exactly once through the adapter;
    the interpreter installs one host WithConstruct for it."""
    rt = make_interpreter()
    rt.enter_frame()
    log = []

    class Cm:
        def __enter__(self):
            log.append("enter")
            return "value"

        def __exit__(self, *exc):
            log.append(("exit", exc[0] is not None))
            return False

    adapter = rt.on_begin_with(Cm())
    assert isinstance(rt._construct_stack[-1], WithConstruct)
    assert rt._construct_stack[-1].kind == "with"
    with adapter as v:
        assert v == "value"
    assert log == ["enter", ("exit", False)]
    assert rt._construct_stack == []  # the adapter exit removed the construct


def test_on_begin_with_host_suppression_preserved():
    rt = make_interpreter()
    rt.enter_frame()

    class SuppressCm:
        def __enter__(self):
            return None

        def __exit__(self, *exc):
            return True  # suppress

    adapter = rt.on_begin_with(SuppressCm())
    with adapter:
        raise ValueError("suppressed")
    assert rt._construct_stack == []


# ------------------------------------------------------------------------
# The staged wiring against a recording Frame (the language-plugin
# extension pattern): every instrumented construct installs the exact Construct the
# Frame created; the trace interpreter drives callbacks to that exact object.


class _Marker:
    pass


class _StagedIf(IfConstruct):
    def __init__(self, frame):
        super().__init__(guard=True)
        self.frame = frame
        self.elsed = 0
        self.closed = 0
        self.snapshot_taken = False

    def is_staged(self):
        return True

    def then_active(self):
        return True

    def else_active(self):
        return True

    def enter_else(self):
        self.elsed += 1
        self.frame.if_else_swaps.append(self)

    def close(self):
        self.closed += 1
        return Closed(BranchDisposition.COMMIT)


class _StagedLoop(ForConstruct):
    def __init__(self, frame):
        super().__init__(())
        self.frame = frame
        self.breaks = 0
        self.continues = 0
        self.closed = 0
        self.activations = 0

    def is_staged(self):
        return True

    def iterations(self):
        return ["construct-iteration"]

    def activate_target(self, ctx, name):
        self.activations += 1
        return "loop-var"

    def on_break(self, rt):
        self.breaks += 1

    def on_continue(self, rt):
        self.continues += 1

    def close(self) -> CloseResult:
        self.closed += 1
        return Closed()


class _StagedWhile(WhileConstruct):
    """Makes a lazy staging decision: activates on a Marker predicate,
    records the thunk evaluations it observes."""

    def __init__(self, frame):
        super().__init__()
        self.frame = frame
        self.breaks = 0
        self.continues = 0
        self.closed = 0

    def _activate(self, pred):
        if isinstance(pred, _Marker):
            self.frame.while_activations.append(self)
            return True
        return False

    def on_break(self, rt):
        self.breaks += 1

    def on_continue(self, rt):
        self.continues += 1

    def close(self):
        if self.is_staged():
            self.closed += 1
        return Closed()


class _StagedWith(WithConstruct):
    def __init__(self, frame, target):
        super().__init__(cm=None)
        self.frame = frame
        self._target = target
        self.closed = 0

    def is_staged(self):
        return True

    def enter(self):
        return "construct-enter"

    def close(self, exception_triple=None) -> CloseResult:
        self.closed += 1
        return Closed()


class _StagedFrame(NullFrame):
    """Every ``_Marker`` is staged; binds record and echo the value."""

    def __init__(self):
        self.bound = []
        self.expression_statements = []
        self.rets = []
        self.ifs = []
        self.fors = []
        self.whiles = []
        self.withs = []
        self.if_else_swaps = []
        self.while_activations = []

    def bind(
        self,
        interpreter: Interpreter[object],
        /,
        name: str,
        value: object,
        span: object | None = None,
    ) -> BindingResult[object]:
        if isinstance(value, _Marker):
            self.bound.append((name, value))
            return StagedBinding(value)
        return HostBinding()

    def expression_statement(self, interpreter, value, span=None) -> StatementDisposition | None:
        self.expression_statements.append(value)

    def return_(self, interpreter, values, span=None):
        self.rets.append(values)

    def create_if_construct(self, interpreter, predicate, span=None):
        if isinstance(predicate, _Marker):
            construct = _StagedIf(self)
            self.ifs.append(construct)
            return construct
        return None

    def create_for_construct(self, interpreter, iterable, span=None):
        if isinstance(iterable, _Marker):
            construct = _StagedLoop(self)
            self.fors.append(construct)
            return ForOpen(construct, "target")
        return None

    def create_while_construct(self, interpreter, predicate_thunk, span=None):
        construct = _StagedWhile(self)
        self.whiles.append(construct)
        return construct

    def create_with_construct(self, interpreter, context, name=None, span=None, single_call_body=False):
        if isinstance(context, _Marker):
            construct = _StagedWith(self, "target")
            self.withs.append(construct)
            return WithOpen(construct, "target")
        return None


class _StagedSema(NullSema):
    def __init__(self):
        self.frames = []

    def begin_frame(self):
        frame = _StagedFrame()
        self.frames.append(frame)
        return frame


def _staged_interpreter() -> tuple[Interpreter[object], _StagedFrame]:
    sema = _StagedSema()
    rt = Interpreter(sema)
    rt.enter_frame()
    return rt, sema.frames[-1]


def test_staged_return_preserves_user_return_binding():
    # Return diagnostics must not overwrite a parameter visible to the
    # alternate staged branch, whose source path still needs collecting.
    def kernel(predicate, __return__):
        if predicate:
            return 1
        else:
            return __return__

    sema = _StagedSema()
    instrument(kernel, sema)(_Marker(), 99)
    assert sema.frames[0].rets == [[1], [99]]


def test_host_return_preserves_user_binding_during_finally():
    observed = []

    def kernel(__return__):
        try:
            return 1
        finally:
            observed.append(__return__)

    assert instrument(kernel)(99) == 1
    assert observed == [99]


def test_host_return_emits_effective_value_after_finally_override():
    events = []

    def kernel():
        try:
            return 1
        finally:
            events.append("cleanup")
            return 2

    sema = _StagedSema()
    assert instrument(kernel, sema)() == 2
    assert events == ["cleanup"]
    assert sema.frames[0].rets == [[2]]


def test_host_return_cancelled_by_finally_break_does_not_reach_frame():
    """A transfer in ``finally`` cancels the pending native return."""

    sema = _StagedSema()

    def kernel():
        for _ in range(1):
            try:
                return 1
            finally:
                break

    assert instrument(kernel, sema)() is None
    assert sema.frames[0].rets == []


def test_host_return_survives_inner_finally_transfer():
    """A transfer confined to a finally-local loop keeps the pending return."""

    sema = _StagedSema()

    def kernel():
        try:
            return 1
        finally:
            for _ in range(1):
                break

    assert instrument(kernel, sema)() == 1
    assert sema.frames[0].rets == [[1]]


def test_suppressed_finally_exception_cancels_pending_host_return():
    """A suppressing host manager must not publish a return it discarded."""

    sema = _StagedSema()

    def kernel():
        with suppress(ValueError):
            try:
                return 1
            finally:
                raise ValueError("cancel return")

    assert instrument(kernel, sema)() is None
    assert sema.frames[0].rets == []


def test_host_return_survives_suppressed_inner_finally_exception():
    """A suppressed exception confined to finally keeps the pending return."""

    sema = _StagedSema()

    def kernel():
        try:
            return 1
        finally:
            with suppress(ValueError):
                raise ValueError("inner cleanup")

    assert instrument(kernel, sema)() == 1
    assert sema.frames[0].rets == [[1]]


def test_staged_return_from_finally_runs_after_protected_try_body():
    """A transfer emitted by ``finally`` is already inside native cleanup."""

    def kernel(predicate):
        if predicate:
            try:
                pass
            finally:
                return 1
        return 0

    sema = _StagedSema()
    instrument(kernel, sema)(_Marker())
    assert sema.frames[0].rets == [[1], [0]]


def test_staged_bind_reaches_frame():
    """The bind filter: a staged value reaches the Frame's
    ``bind`` (which returns the representation to store); a host value is
    declined and stored in the namespace."""
    rt, frame = _staged_interpreter()
    marker = _Marker()
    rt.vars.sym = marker
    rt.vars.host = 3
    assert rt.vars.host == 3
    assert rt.vars.sym is marker  # the representation the Frame returned
    assert frame.bound == [("sym", marker)]
    # the host-binding fact (the typed staged initialization check's input):
    assert rt.current_binding("host") == (True, 3)
    assert rt.current_binding("sym") == (False, marker)


def test_staged_if_exact_construct_callbacks():
    """``eval_if`` installs the Frame's exact IfConstruct; ``eval_else`` drives
    that exact object; ``exit_construct`` closes it and commits the per-branch
    locals."""
    rt, frame = _staged_interpreter()
    rt.eval_if(_Marker())
    construct = rt._construct_stack[-1]
    assert isinstance(construct, _StagedIf)
    assert construct is frame.ifs[0]
    assert rt.eval_then() is True  # all-paths
    rt.vars.inside = _Marker()
    rt.eval_else()
    assert construct.elsed == 1
    assert rt.eval_else_active() is True  # all-paths
    rt.exit_construct()
    assert rt._construct_stack == []
    assert construct.closed == 1
    assert frame.bound == [("inside", frame.bound[0][1])] if frame.bound else True
    # the then-branch locals mapping was committed into the frame namespace
    assert "inside" in rt._frames[-1].ns


def test_staged_if_branch_locals_isolation():
    """Branch-local writes stay in their own per-branch locals mapping until
    the close commits the union."""
    rt, frame = _staged_interpreter()
    rt.eval_if(_Marker())
    rt.vars.x = "then"
    assert rt.vars.x == "then"
    rt.eval_else()
    # the then-branch mapping left the chain: ``x`` has no value on the else path
    # A host literal emits no IR; its missing-path diagnosis stays here.
    with pytest.raises(UnboundLocalError):
        rt._route_read("x")
    rt.exit_construct()
    with pytest.raises(TypeError, match="host value"):
        rt._route_read("x")


def test_nested_staged_if_merge_stays_in_enclosing_branch_locals():
    """A nested staged if closes while the enclosing staged branch is
    still open: the merge lands in the innermost active per-branch locals
    mapping (exactly
    where a plain bind at that point would land), never in the frame
    namespace — the outer else path must not observe values bound only on
    the outer then path."""
    rt, frame = _staged_interpreter()
    rt.eval_if(_Marker())  # outer staged if
    rt.eval_if(_Marker())  # nested inside the outer then branch
    rt.vars.y = "inner-then"
    rt.exit_construct()  # nested close: merge, but stay branch-local
    assert len(rt._branch_locals) == 1  # only the outer then-branch mapping remains
    assert "y" in rt._branch_locals[0]
    assert "y" not in rt._frames[-1].ns
    # the outer else path must not see the then-only value
    rt.eval_else()
    with pytest.raises(UnboundLocalError):
        rt._route_read("y")
    rt.exit_construct()  # outer close: both branch mappings commit into the namespace
    with pytest.raises(TypeError, match="host value"):
        rt._route_read("y")


def test_join_stagedness_check_treats_bound_host_none_as_a_value():
    """A branch mapping may hold a host ``None``: presence, not truthiness,
    decides the staged↔host join check — a ``None``-on-then / staged-on-else
    mix is the unsound flip and must reject at the join."""

    class _JoinFrame(_StagedFrame):
        # the join checks read ``is_staged``; the base test frame leaves it
        # NullFrame's always-False answer
        def is_staged(self, value):
            return isinstance(value, _Marker)

    class _JoinSema(NullSema):
        def begin_frame(self):
            return _JoinFrame()

    rt = Interpreter(_JoinSema())
    rt.enter_frame()
    rt.eval_if(_Marker())
    rt.eval_then()
    rt.vars.x = None  # a bound host None, not an absent binding
    rt.eval_else()
    rt.vars.x = _Marker()  # staged on the else path
    with pytest.raises(TypeError, match="staged on one branch"):
        rt.exit_construct()


def test_join_poison_sees_a_bound_host_none_prior():
    """The one-branch rebind check reads the pre-if value with explicit
    presence: a bound host ``None`` is a prior value, not absence — a rebind
    against it on one branch is control-dependent and poisons the join."""
    rt, frame = _staged_interpreter()
    rt.vars.x = None  # the pre-if value
    rt.eval_if(_Marker())
    rt.eval_then()
    rt.vars.x = 1  # rebound on the then branch only
    rt.exit_construct()  # no else suite: the then mapping merges
    with pytest.raises(TypeError, match="host value rebound on only one branch"):
        rt.vars.x
    with pytest.raises(InterpreterError, match="cannot resume a trace"):
        rt.close()


def test_staged_expression_statement_and_return_reach_frame():
    rt, frame = _staged_interpreter()
    marker = _Marker()
    rt._emit(marker)
    rt.return_(marker)
    assert frame.expression_statements == [marker]
    assert frame.rets == [[marker]]


def test_staged_begin_for_returns_binding_proxy_surface():
    rt, frame = _staged_interpreter()
    surface = rt.begin_for(_Marker())
    assert surface == ["target"]
    construct = rt._construct_stack[-1]
    assert isinstance(construct, _StagedLoop)
    assert construct is frame.fors[0]
    rt.exit_construct()
    assert construct.closed == 1


def test_staged_eval_bool_lazy_activation_and_stable_identity():
    """The while making a lazy staging decision: the site installs one PtoWhile-capable
    construct at lexical entry; the first staged predicate activates it in
    place (identity stable); the body traces one representative iteration;
    the thunk is never reevaluated after activation."""
    rt, frame = _staged_interpreter()
    pred = _Marker()
    evaluations = []

    def thunk():
        evaluations.append(1)
        return pred

    assert rt.eval_bool(thunk) is True  # activation → trace the body once
    construct = rt._construct_stack[-1]
    assert isinstance(construct, _StagedWhile)
    assert construct is frame.whiles[0]
    assert construct.is_staged() is True
    assert frame.while_activations == [construct]
    assert rt.eval_bool(thunk) is False  # the representative iteration ends the host loop
    assert rt.eval_bool(thunk) is False
    assert len(evaluations) == 1  # the thunk is not reevaluated after activation
    assert rt._construct_stack[-1] is construct  # identity never changed
    rt.exit_construct()
    assert construct.closed == 1
    assert rt._construct_stack == []


def test_suppressed_while_activation_failure_abandons_invocation():
    from contextlib import suppress  # noqa: PLC0415

    class FailingWhile(WhileConstruct):
        def _activate(self, pred):
            raise ValueError("activation failed after builder mutation")

    class Frame(NullFrame):
        def create_while_construct(self, interpreter, predicate_thunk, span=None):
            return FailingWhile()

    class Sema(NullSema):
        def begin_frame(self):
            return Frame()

    rt = Interpreter(Sema())
    rt.enter_frame()
    with suppress(ValueError):
        rt.eval_bool(lambda: True)

    with pytest.raises(InterpreterError, match="cannot resume a trace"):
        rt.close()


def test_host_while_never_activates_and_closes_clean():
    """A while whose predicates stay host: the site construct exists but
    never activates; the host close invokes no staged finalizer."""
    rt, frame = _staged_interpreter()
    count = [0]

    def thunk():
        count[0] += 1
        return count[0] < 3

    results = []
    while rt.eval_bool(thunk):
        results.append(1)
    assert results == [1, 1]  # two truthy evaluations, then the false one
    construct = rt._construct_stack[-1]
    assert isinstance(construct, _StagedWhile)
    assert construct is frame.whiles[0]
    assert construct.is_staged() is False
    assert frame.while_activations == []
    rt.exit_construct()
    assert construct.closed == 0  # no staged finalizer on a host close
    assert rt._construct_stack == []


@pytest.mark.parametrize("transfer", ["break", "continue"])
def test_staged_transfer_join_preserves_host_binding_until_loop_close(transfer):
    rt, frame = _staged_interpreter()
    rt.vars.value = 0
    rt.begin_for(_Marker())
    rt.eval_if(_Marker())
    rt.eval_then()
    rt.vars.value = 7
    assert (rt.break_() if transfer == "break" else rt.continue_()) is False
    rt.exit_construct()
    assert rt.vars.value == 0  # The live continuation did not take the transfer.
    rt.exit_construct()
    with pytest.raises(TypeError, match="host value"):
        rt.return_(rt.vars.value)
    assert frame.rets == []


def test_staged_while_records_break_on_exact_construct():
    rt, frame = _staged_interpreter()
    pred = _Marker()
    rt.eval_bool(lambda: pred)
    construct = rt._construct_stack[-1]
    assert isinstance(construct, _StagedWhile)
    assert rt.break_() is False  # record-and-continue, not a host break
    assert construct.breaks == 1
    rt.exit_construct()


@pytest.mark.parametrize("loop", ["for", "while"])
def test_staged_loop_host_body_bindings_do_not_escape_zero_iteration(loop):
    """A staged loop traces one body iteration, but the runtime may execute none.

    Body-local host values therefore join with the pre-loop namespace using the
    same deferred host-literal diagnostic as staged ``if`` joins.  Returning the
    value must reject the unsound inline instead of publishing the representative
    iteration's literal.
    """

    def kernel(values):
        value = 0
        if loop == "for":
            for _ in values:
                value = 7
        else:
            while values:
                value = 7
        return value

    sema = _StagedSema()
    with pytest.raises(TypeError, match="host value"):
        instrument(kernel, sema)(_Marker())
    assert sema.frames[0].rets == []
    empty = [] if loop == "for" else False
    assert kernel(empty) == instrument(kernel)(empty) == 0


@pytest.mark.parametrize("transfer", ["break", "continue"])
@pytest.mark.parametrize(
    "loop,branch",
    [("for", "then"), ("for", "else"), ("for", "both"), ("for", "nested"), ("while", "then")],
)
def test_staged_loop_transfer_host_bindings_rejoin_at_loop_exit(loop, transfer, branch):
    def kernel(values, predicate):
        value = 0
        if loop == "for":
            for _ in values:
                if predicate:
                    if branch != "else":
                        if branch == "nested":
                            if predicate:
                                value = 7
                                if transfer == "break":
                                    break
                                continue
                        value = 7
                        if transfer == "break":
                            break
                        continue
                elif branch in ("else", "both"):
                    value = 7
                    if transfer == "break":
                        break
                    continue
                assert value == 0
        else:
            while values():
                if predicate:
                    value = 7
                    if transfer == "break":
                        break
                    continue
                assert value == 0
        return value

    # The terminating branch must not poison the live in-loop continuation,
    # but its host binding must survive until the post-loop join diagnostic.
    native_predicate = branch != "else" or loop == "while"
    for invocation in (kernel, instrument(kernel)):
        native_values = [1] if loop == "for" else iter([True, False]).__next__
        assert invocation(native_values, native_predicate) == 7
    sema = _StagedSema()
    with pytest.raises(TypeError, match="host value"):
        staged_values = _Marker() if loop == "for" else lambda: _Marker()
        instrument(kernel, sema)(staged_values, _Marker())
    assert sema.frames[0].rets == []


@pytest.mark.parametrize("transfer", ["break", "continue"])
@pytest.mark.parametrize("host_transfer", [True, False])
def test_staged_loop_transfer_rejects_mixed_staged_host_join(transfer, host_transfer):
    class Frame(_StagedFrame):
        def is_staged(self, value):
            return isinstance(value, _Marker)

    class Sema(_StagedSema):
        def begin_frame(self):
            frame = Frame()
            self.frames.append(frame)
            return frame

    def kernel(values, predicate, staged_value):
        value = 7
        for _ in values:
            if predicate:
                if host_transfer:
                    value = 7
                else:
                    value = staged_value
                if transfer == "break":
                    break
                continue
            if host_transfer:
                value = staged_value
            else:
                value = 7
        return value

    for predicate in (True, False):
        expected = 7 if predicate == host_transfer else 11
        assert kernel([0], predicate, 11) == expected
        assert instrument(kernel)([0], predicate, 11) == expected
    sema = Sema()
    with pytest.raises(TypeError, match="staged on one.*host value on the other"):
        instrument(kernel, sema)(_Marker(), _Marker(), _Marker())
    assert sema.frames[0].rets == []


def test_staged_loop_unconditional_return_preserves_zero_iteration_bindings():
    def kernel(values):
        value = 0
        for _ in values:
            value = 7
            return value
        return value

    sema = _StagedSema()
    instrument(kernel, sema)(_Marker())
    assert sema.frames[0].rets == [[7], [0]]


def test_staged_loop_return_host_bindings_do_not_rejoin():
    def kernel(values, predicate):
        value = 0
        for _ in values:
            if predicate:
                value = 7
                return value
            assert value == 0
        return value

    sema = _StagedSema()
    instrument(kernel, sema)(_Marker(), _Marker())
    assert sema.frames[0].rets == [[7], [0]]


@pytest.mark.parametrize("transfer", ["break", "continue"])
@pytest.mark.parametrize("use", ["unchanged", "unused", "rebound"])
def test_staged_loop_transfer_host_binding_controls(transfer, use):
    def kernel(values, predicate):
        value = 0
        for _ in values:
            if predicate:
                value = 0 if use == "unchanged" else 7
                if transfer == "break":
                    break
                continue
        if use == "unused":
            return 42
        if use == "rebound":
            value = 9
        return value

    expected = {"unchanged": 0, "unused": 42, "rebound": 9}[use]
    assert instrument(kernel, _StagedSema())(_Marker(), _Marker()) == expected


def test_staged_loop_transfer_binding_belongs_to_nearest_loop():
    def kernel(values, predicate):
        value = 0
        for _ in values:
            for _ in values:
                if predicate:
                    value = 7
                    break
            # This overwrites the inner loop's poison on every outer path.
            # An inner transfer must not also be recorded on the outer loop.
            value = 0
        return value

    assert instrument(kernel, _StagedSema())(_Marker(), _Marker()) == 0


@pytest.mark.parametrize("loop", ["for", "while"])
def test_staged_loop_fresh_host_binding_is_unbound_after_zero_iteration(loop):
    def kernel(values):
        if loop == "for":
            for _ in values:
                fresh = 7
        else:
            while values:
                fresh = 7
        return fresh

    with pytest.raises(TypeError, match="host value"):
        instrument(kernel, _StagedSema())(_Marker())
    empty = [] if loop == "for" else False
    with pytest.raises(UnboundLocalError):
        kernel(empty)
    with pytest.raises(UnboundLocalError):
        instrument(kernel)(empty)


@pytest.mark.parametrize("loop", ["for", "while"])
def test_staged_loop_host_scratch_is_legal_when_unused_or_rebound(loop):
    def unused(values):
        if loop == "for":
            for _ in values:
                _scratch = 7
        else:
            while values:
                _scratch = 7
        return 42

    def rebound(values):
        value = 0
        if loop == "for":
            for _ in values:
                value = 7
        else:
            while values:
                value = 7
        value = 9
        return value

    sema = _StagedSema()
    assert instrument(unused, sema)(_Marker()) == 42
    assert instrument(rebound, _StagedSema())(_Marker()) == 9


@pytest.mark.parametrize("loop", ["for", "while"])
def test_staged_loop_keeps_unchanged_host_literal(loop):
    def kernel(values):
        value = 7
        if loop == "for":
            for _ in values:
                value = 7
        else:
            while values:
                value = 7
        return value

    assert instrument(kernel, _StagedSema())(_Marker()) == 7


@pytest.mark.parametrize("nesting", ["if_in_loop", "loop_in_if", "loop_in_loop"])
def test_staged_loop_host_join_remains_in_enclosing_mapping(nesting):
    def kernel(values):
        value = 0
        if nesting == "if_in_loop":
            for _ in values:
                if values:
                    value = 7
                else:
                    value = 7
        elif nesting == "loop_in_if":
            if values:
                for _ in values:
                    value = 7
            else:
                assert value == 0
        else:
            for _ in values:
                while values:
                    value = 7
        return value

    with pytest.raises(TypeError, match="host value"):
        instrument(kernel, _StagedSema())(_Marker())


def test_staged_while_host_join_uses_activation_namespace():
    predicates = iter([True, _Marker()])

    def kernel():
        value = 0
        while next(predicates):
            value = 7
        return value

    # The host iteration happens before activation; the staged body's literal
    # agrees with that entry value, not the function's original zero.
    assert instrument(kernel, _StagedSema())() == 7


def test_staged_loop_cross_scope_keeps_ordinary_host_bindings():
    class ScopeLoop(_StagedLoop):
        def transfer_target_action(self):
            return TransferTargetAction.CROSS

    class ScopeFrame(_StagedFrame):
        def create_for_construct(self, interpreter, iterable, span=None):
            return ForOpen(ScopeLoop(self), "target")

    class ScopeSema(_StagedSema):
        def begin_frame(self):
            return ScopeFrame()

    def kernel(values):
        value = 0
        for _ in values:
            value = 7
        return value

    assert instrument(kernel, ScopeSema())(_Marker()) == 7


def test_loop_else_rejects_staged_close_allows_host():
    """The ``has_else`` static fact: closing a staged
    loop into its else suite is a loud rejection (the alternate break path
    was not collected); a host loop keeps its native else."""
    rt, frame = _staged_interpreter()
    pred = _Marker()
    rt.eval_bool(lambda: pred)
    with pytest.raises(InterpreterError, match="cannot have an 'else' suite"):
        rt.exit_construct(else_follows=True)

    rt2, _ = _staged_interpreter()
    count = [0]

    def thunk():
        count[0] += 1
        return count[0] < 2

    while rt2.eval_bool(thunk):
        pass
    rt2.exit_construct(else_follows=True)  # host loop: the native else runs
    assert rt2._construct_stack == []


def test_staged_with_adapter_closes_exact_construct():
    rt, frame = _staged_interpreter()
    adapter = rt.on_begin_with(_Marker())
    construct = rt._construct_stack[-1]
    assert isinstance(construct, _StagedWith)
    assert construct is frame.withs[0]
    with adapter as target:
        assert target == "target"
    assert rt._construct_stack == []
    assert construct.closed == 1


def test_staged_with_out_of_order_exit_defers_close():
    """The default out-of-order exit of a staged with never finalizes: its
    builder close defers to the success-path close (or dies with the one-shot
    Sema), matching the staged-cleanup contract; a host with still receives
    its exactly-one ``__exit__`` on the same path."""
    rt, frame = _staged_interpreter()
    adapter = rt.on_begin_with(_Marker())
    construct = rt._construct_stack[-1]
    assert isinstance(construct, _StagedWith)
    inner = IfConstruct(True)
    rt._construct_stack.append(inner)  # an inner Construct is still open
    adapter.__exit__(None, None, None)
    assert construct.closed == 0  # deferred, not finalized during the out-of-order exit
    assert rt._construct_stack == [construct, inner]
    rt._construct_stack.pop()  # drop the inner stand-in
    rt.close()
    assert construct.closed == 1  # the success-path close finalizes it

    # the host case keeps the exactly-one __exit__ on the out-of-order path
    rt2 = make_interpreter()
    rt2.enter_frame()
    log = []

    class Cm:
        def __enter__(self):
            return None

        def __exit__(self, *exc):
            log.append(exc[0] is None)
            return False

    adapter2 = rt2.on_begin_with(Cm())
    adapter2.__enter__()  # Only a successfully entered host manager owes an exit.
    rt2._construct_stack.append(IfConstruct(True))
    adapter2.__exit__(None, None, None)
    assert log == [True]


def test_trusted_queries():
    rt, frame = _staged_interpreter()
    assert rt.current_construct() is None
    assert rt.active_constructs() == ()
    assert rt.nearest_kind("if", "for", "while") is None
    assert rt.nearest_supporting("yield") is None
    assert rt.staged_control_flow_active() is False
    assert rt.pending_result() is None

    rt.begin_for(_Marker())
    loop = rt._construct_stack[-1]
    assert rt.current_construct() is loop
    assert rt.nearest_kind("for") is loop
    assert rt.staged_control_flow_active() is True
    rt.eval_if(_Marker())
    top = rt._construct_stack[-1]
    assert rt.active_constructs() == (top, loop)
    assert rt.nearest_kind("for") is loop
    assert rt.in_host_mode() is False
    rt.exit_construct()
    rt.exit_construct()
    assert rt.in_host_mode() is True
    assert rt.staged_control_flow_active() is False


# ------------------------------------------------- pending result constructs ----


class _PendingResultLoop(_StagedLoop):
    """A result-producing loop: close leaves it as the pending result
    construct; a ``FinalResultBinding`` bind removes it."""

    def __init__(self, frame):
        super().__init__(frame)
        self.completed = False

    def iterations(self):
        return ["target"]

    def close(self):
        if not self.completed:
            return AwaitingResultBindings(BranchDisposition.NOT_APPLICABLE)
        return Closed()


class _FinalResultValue:
    """An operation-result binding-proxy stand-in: its bind completes the
    named pending result construct."""

    def __init__(self, construct):
        self._construct = construct

    def __trace_bind__(self, ctx, name):
        self._construct.completed = True
        return self._construct


class _PartialResultValue:
    """An operation-result binding-proxy stand-in that only advances the
    result binding (partial)."""

    def __init__(self, construct):
        self._construct = construct

    def __trace_bind__(self, ctx, name):
        return self._construct


class _PendingResultWith(_StagedWith):
    """A result-producing staged with: its adapter-driven close leaves it as
    the pending result construct; a ``FinalResultBinding`` bind removes it."""

    def __init__(self, frame):
        super().__init__(frame, "target")
        self.completed = False

    def close(self, exception_triple=None) -> CloseResult:
        if not self.completed:
            return AwaitingResultBindings(BranchDisposition.NOT_APPLICABLE)
        return Closed()


class _PendingResultFrame(_StagedFrame):
    """A frame whose for- and with-constructs produce results, and whose bind
    routes the result-binding stand-ins through the typed results."""

    def create_for_construct(self, interpreter, iterable, span=None):
        if isinstance(iterable, _Marker):
            construct = _PendingResultLoop(self)
            self.fors.append(construct)
            return ForOpen(construct, "target")
        return None

    def create_with_construct(self, interpreter, context, name=None, span=None, single_call_body=False):
        if isinstance(context, _Marker):
            construct = _PendingResultWith(self)
            self.withs.append(construct)
            return WithOpen(construct, "target")
        return None

    def bind(self, interpreter, name, value, span=None):
        if isinstance(value, (_FinalResultValue, _PartialResultValue)):
            construct = value._construct
            value.__trace_bind__(None, name)
            facade = _Marker()
            if construct.completed:
                return FinalResultBinding[object](construct, facade)
            return PartialResultBinding[object](construct, facade)
        return super().bind(interpreter, name, value, span)


class _PendingResultSema(NullSema):
    def __init__(self):
        self.frames = []

    def begin_frame(self):
        frame = _PendingResultFrame()
        self.frames.append(frame)
        return frame


def _pending_result_interpreter() -> tuple[Interpreter[object], _PendingResultFrame]:
    sema = _PendingResultSema()
    rt = Interpreter(sema)
    rt.enter_frame()
    return rt, sema.frames[-1]


def test_staged_loop_pending_results_discard_body_bindings():
    sema = _PendingResultSema()

    def result():
        return _FinalResultValue(sema.frames[0].fors[0])

    def kernel(values):
        value = 0
        for _ in values:
            value = 7
        _output = result()
        return value

    assert instrument(kernel, sema)(_Marker()) == 0
    assert sema.frames[0].fors[0].completed


def test_staged_loop_exception_discards_body_and_invalidates_trace():
    class Suppress:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return True

    def kernel(values):
        value = 0
        with Suppress():
            for _ in values:
                value = 7
                raise ValueError("body failed")
        return value

    sema = _StagedSema()
    with pytest.raises(InterpreterError, match="cannot resume a trace"):
        instrument(kernel, sema)(_Marker())
    assert sema.frames[0].rets == []


@pytest.mark.parametrize("kind", ["ordinary", "annotation", "yield"])
def test_pending_expression_validation_remains_frame_owned(kind):
    values = {name: object() for name in ("ordinary", "annotation", "yield")}
    calls = []
    effects = []
    error = ValueError("yield-specific rejection" if kind == "yield" else "pending-result rejection")

    class Frame(_PendingResultFrame):
        def expression_statement(self, interpreter, value, span=None) -> StatementDisposition | None:
            calls.append((value, interpreter.pending_result()))
            if interpreter.pending_result() is not None:
                # The collector must reach the language handler so yield
                # keeps its own diagnosis; annotation classification is not
                # permission to skip pending-result validation either.
                raise error
            return StatementDisposition.ANNOTATION_ONLY

    frame = Frame()

    class Sema(NullSema):
        def begin_frame(self):
            return frame

    def producer():
        effects.append("producer")
        return values[kind]

    def kernel(iterable):
        for _ in iterable:
            pass
        producer()

    with pytest.raises(ValueError) as raised:
        instrument(kernel, Sema())(_Marker())
    assert raised.value is error
    assert effects == ["producer"]
    assert calls == [(values[kind], frame.fors[0])]


def test_result_bearing_close_is_exact_top_pending_result():
    rt, frame = _pending_result_interpreter()
    rt.begin_for(_Marker())
    construct = rt._construct_stack[-1]
    rt.exit_construct()
    # the construct stayed as the exact top pending result construct
    assert rt._construct_stack == [construct]
    assert rt.pending_result() is construct

    # ordinary operations reject the pending result construct before mutation
    for op in (
        lambda: rt.eval_if(_Marker()),
        lambda: rt.begin_for(_Marker()),
        lambda: rt.eval_bool(lambda: _Marker()),
        lambda: rt.on_begin_with(_Marker()),
        lambda: rt.eval_then(),
        lambda: rt.eval_else(),
        lambda: rt.eval_else_active(),
        lambda: rt.exit_construct(),
        lambda: rt.break_(),
    ):
        with pytest.raises(InterpreterError):
            op()
    assert rt._construct_stack == [construct]  # unchanged

    # the final result binding removes the exact pending result construct
    rt._route_bind("out", _FinalResultValue(construct))
    assert rt._construct_stack == []
    assert rt.pending_result() is None


def test_result_bearing_with_close_is_exact_top_pending_result():
    """A staged with whose close is result-producing: the adapter exit routes
    it through the same protocol as ``exit_construct`` — the Construct stays
    as the exact top pending result construct for the code following the
    ``with`` statement instead of a silently discarded typed result."""
    rt, _frame = _pending_result_interpreter()
    adapter = rt.on_begin_with(_Marker())
    construct = rt._construct_stack[-1]
    adapter.__exit__(None, None, None)
    assert rt._construct_stack == [construct]
    assert rt.pending_result() is construct

    # ordinary operations reject the pending result construct before mutation
    with pytest.raises(InterpreterError, match="bind: result bindings for the staged with"):
        rt._route_bind("host", 3)
    assert rt._construct_stack == [construct]

    # the final result binding removes the exact pending result construct
    rt._route_bind("out", _FinalResultValue(construct))
    assert rt._construct_stack == []
    assert rt.pending_result() is None


def test_host_with_exits_before_rejecting_pending_result():
    """A host context manager still receives ``__exit__`` when an inner
    staged result prevents the host construct from closing in LIFO order."""
    rt = make_interpreter()
    rt.enter_frame()
    events = []

    class Cm:
        def __enter__(self):
            events.append("enter")

        def __exit__(self, *exc):
            events.append("exit")
            return False

    adapter = rt.on_begin_with(Cm())
    adapter.__enter__()
    pending = IfConstruct(True)
    rt._construct_stack.append(pending)
    rt._pending_result = pending

    with pytest.raises(InterpreterError, match="the with cannot close"):
        adapter.__exit__(None, None, None)

    assert events == ["enter", "exit"]


def test_partial_then_final_result_binds():
    """A partial result binding keeps the pending result construct; the
    final result binding removes it and stores the value."""
    rt, _frame = _pending_result_interpreter()
    rt.begin_for(_Marker())
    construct = rt._construct_stack[-1]
    rt.exit_construct()
    assert rt.pending_result() is construct

    # partial result binding: the pending result construct stays
    partial = _PartialResultValue(construct)
    stored = rt._route_bind("acc", partial)
    assert isinstance(stored, _Marker)
    assert rt.pending_result() is construct

    done = _FinalResultValue(construct)
    stored = rt._route_bind("out", done)
    assert rt._construct_stack == []
    assert rt.pending_result() is None
    assert rt.current_binding("out") == (False, stored)


def test_close_rejects_unfinished_pending_result():
    rt, _frame = _pending_result_interpreter()
    rt.begin_for(_Marker())
    rt.exit_construct()
    assert rt.pending_result() is not None
    with pytest.raises(InterpreterError, match="result bindings for the staged for"):
        rt.close()


def test_close_rejects_staged_control_flow_left_open():
    """An exhausted event stream with a staged if/for/while still open has no
    legal producer — the rewriter always emits its close (the trailing
    exit_construct or the unwind guard) — so close() rejects loudly instead
    of silently finalizing inside the region."""
    rt, _frame = _staged_interpreter()
    rt.begin_for(_Marker())
    with pytest.raises(InterpreterError, match="the staged for construct is still open"):
        rt.close()
    assert rt._construct_stack  # no silent finalize: the construct is untouched

    rt2, _frame2 = _staged_interpreter()
    rt2.eval_if(_Marker())
    with pytest.raises(InterpreterError, match="the staged if construct is still open at trace finalization"):
        rt2.close()


def test_close_auto_unwinds_legally_deferred_constructs():
    """The legally deferred kinds still close cleanly: host constructs of any
    kind (a host ``return`` skips trailing closes — the rewriter's
    ``in_host_mode`` guard) and a staged ``with`` whose out-of-order exit
    deferred its builder close. close() LIFO-closes them and the frames, then
    finalizes the trace."""
    rt, _frame = _staged_interpreter()
    rt.begin_for([1, 2, 3])  # the Frame declines: a host for
    rt.eval_if(True)  # a host if
    staged_with_adapter = rt.on_begin_with(_Marker())  # a staged with
    staged_with_construct = rt._construct_stack[-1]
    assert isinstance(staged_with_construct, _StagedWith)
    rt._construct_stack.append(IfConstruct(True))  # an inner Construct is still open
    staged_with_adapter.__exit__(None, None, None)  # the out-of-order exit defers the staged close
    rt._construct_stack.pop()  # drop the inner stand-in
    rt.close()
    assert rt._construct_stack == []
    assert rt._frames == []
    assert staged_with_construct.closed == 1  # the deferred staged with finalizes here


def test_close_is_one_shot_terminal_state():
    """After close(), the trace interpreter is finalized: further frames and
    events are rejected with a clear error — one trace, one close."""
    rt = make_interpreter()
    rt.enter_frame()
    rt.eval_if(True)
    rt.exit_construct()
    rt.close()
    with pytest.raises(InterpreterError, match="enter_frame: the trace interpreter is closed"):
        rt.enter_frame()
    with pytest.raises(InterpreterError, match="close: the trace interpreter is closed"):
        rt.close()
    for op in (
        lambda: rt.exit_construct(),
        lambda: rt.exit_frame(),
        lambda: rt.eval_if(True),
        lambda: rt.eval_then(),
        lambda: rt.eval_else(),
        lambda: rt.eval_else_active(),
        lambda: rt.begin_for([1]),
        lambda: rt.eval_bool(lambda: False),
        lambda: rt.on_begin_with(None),
        lambda: rt.break_(),
        lambda: rt.continue_(),
        lambda: rt.return_(1),
        lambda: rt._emit(1),
        lambda: rt._route_bind("x", 1),
        lambda: rt._span(1, 0),
        lambda: rt._leading_comments(["# c"]),
        lambda: rt.eval_and(1, lambda: 2),
        lambda: rt.eval_or(1, lambda: 2),
        lambda: rt.eval_not(1),
    ):
        with pytest.raises(InterpreterError, match="the trace interpreter is closed"):
            op()


def test_eval_else_rejects_pending_result_before_mutation():
    """The branch-switch operations are ordinary operations: the guard
    must fire before the kind dispatch — without it, an If-kind pending
    result construct would take a branch-switch mutation on the staged
    construct (and a
    loop-kind pending result construct would surface as a mismatched-kind
    error) instead
    of the pending-result rejection."""
    rt, _frame = _pending_result_interpreter()
    rt.begin_for(_Marker())
    rt.exit_construct()  # enters the result-binding phase
    with pytest.raises(InterpreterError, match="eval_else: result bindings for the staged for"):
        rt.eval_else()
    assert rt._construct_stack == [rt.pending_result()]  # no mutation


def test_while_sites_pruned_on_construct_removal():
    """The thunk→construct site map tracks open sites only: a closed while
    construct forgets its entry, so a re-driven site or an unstable thunk
    does not accumulate dead entries across block executions."""
    rt = make_interpreter()
    rt.enter_frame()
    thunk = lambda: False  # noqa: E731 - the hoisted per-site thunk
    rt.eval_bool(thunk)
    assert len(rt._while_sites) == 1
    rt.exit_construct()
    assert rt._while_sites == {}
    # a redrive of the same thunk installs a fresh site and prunes it again
    rt.eval_bool(thunk)
    assert len(rt._while_sites) == 1
    rt.close()
    assert rt._while_sites == {}

    # fresh thunks (one per block entry) each install a site; close forgets all
    rt2 = make_interpreter()
    rt2.enter_frame()
    for _ in range(5):
        rt2.eval_bool(lambda: False)  # noqa: B023 - distinct sites are the subject
    assert len(rt2._while_sites) == 5
    rt2.close()
    assert rt2._while_sites == {}


def test_ordinary_binds_rejected_while_pending_result_present():
    """The typed-result contract at the Interpreter boundary: while the
    exact top pending result construct is in its result-binding phase, only
    result bindings addressing
    that exact construct are accepted — a declined or ordinary bind result is
    rejected before the namespace mutation."""
    rt, _frame = _pending_result_interpreter()
    rt.begin_for(_Marker())
    construct = rt._construct_stack[-1]
    rt.exit_construct()
    with pytest.raises(InterpreterError, match="bind: result bindings for the staged for"):
        rt._route_bind("host", 3)  # HostBinding
    with pytest.raises(InterpreterError, match="bind: result bindings for the staged for"):
        rt._route_bind("sym", _Marker())  # StagedBinding
    assert rt._construct_stack == [construct]  # the pending result construct is untouched
    assert "host" not in rt._frames[-1].ns  # no mutation happened


def test_final_result_binding_without_pending_result_rejected():
    """A result-binding outcome (partial or final) with no pending result
    construct registered is
    a closed-protocol violation, not a silent store."""
    rt, _frame = _pending_result_interpreter()
    rt.begin_for(_Marker())
    construct = rt._construct_stack[-1]
    rt.exit_construct()
    rt._route_bind("out", _FinalResultValue(construct))  # final → construct removed
    with pytest.raises(InterpreterError, match="no staged result construct"):
        rt._route_bind("late", _PartialResultValue(construct))
    with pytest.raises(InterpreterError, match="no staged result construct"):
        rt._route_bind("late", _FinalResultValue(construct))


def test_partial_result_binding_must_name_the_exact_pending_result():
    rt, _frame = _pending_result_interpreter()
    rt.begin_for(_Marker())
    outer = rt._construct_stack[-1]
    rt.begin_for(_Marker())
    rt.exit_construct()  # the inner loop is the pending result construct
    with pytest.raises(InterpreterError, match="exact top Construct"):
        rt._route_bind("x", _PartialResultValue(outer))


def test_pending_result_rejects_return_and_logical_ops_but_permits_comments():
    """Return and the lazy logical operations are ordinary operations
    against the pending result construct — rejected before mutation, and
    the ``and``/``or``
    right-hand thunks are never evaluated. Comment attachment is the one
    deliberate exemption: the pending-comment queue is Frame annotation
    state consumed by the next permitted operation (a natural comment
    between a result-producing close and its result binding must not
    reject)."""
    rt, _frame = _pending_result_interpreter()
    rt.begin_for(_Marker())
    rt.exit_construct()
    with pytest.raises(InterpreterError, match="return"):
        rt.return_(_Marker())
    rt._leading_comments(["# collected after the region close"])
    thunk_evals: list[int] = []

    def thunk() -> object:
        thunk_evals.append(1)
        return _Marker()

    with pytest.raises(InterpreterError, match="and"):
        rt.eval_and(_Marker(), thunk)
    with pytest.raises(InterpreterError, match="or"):
        rt.eval_or(_Marker(), thunk)
    with pytest.raises(InterpreterError, match="not"):
        rt.eval_not(_Marker())
    assert thunk_evals == []  # the RHS thunk never ran
    assert rt._construct_stack == [rt.pending_result()]  # no mutation


def test_close_rejects_result_bearing_close_during_unwind():
    """A deferred staged with whose close is result-producing but was never
    finished by its result bindings: the finalization unwind fails loudly
    instead of silently discarding the typed result. (A staged
    if/for/while never reaches this branch — it is rejected as still-open
    before its close runs; test_close_rejects_staged_control_flow_left_open.)
    The registered case is the close head guard
    (test_close_rejects_unfinished_pending_result)."""
    rt, _frame = _pending_result_interpreter()
    adapter = rt.on_begin_with(_Marker())
    construct = rt._construct_stack[-1]
    rt._construct_stack.append(IfConstruct(True))  # an inner Construct is still open
    adapter.__exit__(None, None, None)  # the out-of-order exit defers the staged close
    rt._construct_stack.pop()  # drop the inner stand-in
    assert rt._construct_stack == [construct]  # the deferred staged with alone remains
    with pytest.raises(InterpreterError, match="produced results during trace finalization"):
        rt.close()


def test_staged_transfer_callbacks_are_a_checked_protocol():
    """A staged loop without the transfer callbacks is a loud contract
    error at selection time, not an AttributeError mid-dispatch."""

    class _TransferlessFor(ForConstruct):
        def is_staged(self):
            return True

    rt, _frame = _staged_interpreter()
    rt._construct_stack.append(_TransferlessFor(()))
    with pytest.raises(InterpreterError, match="transfer callbacks"):
        rt.break_()
    with pytest.raises(InterpreterError, match="transfer callbacks"):
        rt.continue_()


def test_nearest_zero_operand_yield_is_ordered_typed_selection():
    """The zero-operand yield selection is interpreter-owned and typed: the walk visits
    the active constructs innermost-first, crosses CROSS constructs, stops at the
    first ACCEPT/BLOCK answer, and never skips a nearer eligible target.
    The construct itself answers the eligibility question — the interpreter reads
    no language fact while selecting."""

    class _ZeroOperandYieldConstruct(IfConstruct):
        def __init__(self, action):
            super().__init__(guard=True)
            self._action = action

        def zero_operand_yield(self):
            return self._action

    rt, _frame = _staged_interpreter()
    assert rt.nearest_zero_operand_yield() is None  # no constructs: nothing to select

    outer = _ZeroOperandYieldConstruct(ZeroOperandYieldAction.ACCEPT)
    blocker = _ZeroOperandYieldConstruct(ZeroOperandYieldAction.BLOCK)
    inner = _ZeroOperandYieldConstruct(ZeroOperandYieldAction.ACCEPT)
    rt._construct_stack.extend([outer, blocker, inner])  # outermost → innermost
    sel = rt.nearest_zero_operand_yield()
    assert sel is not None and sel.construct is inner and sel.action is ZeroOperandYieldAction.ACCEPT

    rt._construct_stack.pop()  # the inner ACCEPT leaves
    sel = rt.nearest_zero_operand_yield()
    assert sel is not None and sel.construct is blocker  # BLOCK stops the walk
    assert sel.action is ZeroOperandYieldAction.BLOCK

    rt._construct_stack.pop()  # the BLOCK leaves
    sel = rt.nearest_zero_operand_yield()
    assert sel is not None and sel.construct is outer

    rt._construct_stack.pop()
    assert rt.nearest_zero_operand_yield() is None


@pytest.mark.parametrize("name", ["_rt", "__doc__"])
def test_instrumented_parameter_does_not_read_proxy_attributes(name):
    # These are legal local names, not reserved collector implementation state.
    def kernel_rt(_rt):
        return _rt

    def kernel_doc(__doc__):
        return __doc__

    kernel = kernel_rt if name == "_rt" else kernel_doc
    assert instrument(kernel)(7) == kernel(7) == 7


def test_nested_definition_default_walrus_obeys_staged_join():
    def kernel(predicate):
        if predicate:

            def helper(value=(branch := 1)):
                return value
        else:

            def helper(value=(branch := 2)):
                return value

        return branch

    # Both defaults execute during tracing, but the runtime predicate is
    # unknown. The second representative must not silently win as a native
    # local; the existing host-value join policy rejects reading this binding.
    assert kernel(True) == 1
    assert kernel(False) == 2
    sema = _StagedSema()
    with pytest.raises(TypeError, match="host value"):
        instrument(kernel, sema)(_Marker())
    assert sema.frames[0].rets == []


def test_lambda_default_walrus_obeys_staged_join():
    def kernel(predicate):
        if predicate:
            (lambda value=(branch := 1): value)  # noqa: E731 - staged default is the subject
        else:
            (lambda value=(branch := 2): value)  # noqa: E731 - staged default is the subject
        return branch

    assert kernel(True) == 1
    assert kernel(False) == 2
    sema = _StagedSema()
    with pytest.raises(TypeError, match="host value"):
        instrument(kernel, sema)(_Marker())
    assert sema.frames[0].rets == []


def test_suppressed_poisoned_join_read_aborts_invocation(monkeypatch):
    from contextlib import suppress  # noqa: PLC0415

    def kernel(predicate):
        value = 0
        if predicate:
            value = 7
        with suppress(TypeError):
            return value
        return 99

    sema = _StagedSema()
    lifecycle = []
    monkeypatch.setattr(_StagedFrame, "finish", lambda frame: lifecycle.append(("finish", frame.rets)))
    monkeypatch.setattr(sema, "abort", lambda: lifecycle.append(("abort", [])))

    assert kernel(True) == 7
    with pytest.raises(InterpreterError, match="cannot resume a trace"):
        instrument(kernel, sema)(_Marker())
    assert lifecycle == [("abort", [])]
    assert sema.frames[0].rets == []


def test_nested_staged_join_retains_incoming_host_poison():
    def kernel(p, q):
        x = 0
        if p:
            if q:
                x = 1
        else:
            x = 1
        return x

    # The p-true/q-false path still needs x=0 even though both materialized
    # branch representatives happen to carry 1 at the outer join.
    with pytest.raises(TypeError, match="host value"):
        instrument(kernel, _StagedSema())(_Marker(), _Marker())


@pytest.mark.parametrize("rebind", [False, True])
def test_staged_join_missing_host_binding_requires_rebind(rebind):
    def kernel(p, overwrite):
        if p:
            x = 1
        if overwrite:
            x = 2
        return x

    if rebind:
        assert instrument(kernel, _StagedSema())(_Marker(), True) == 2
    else:
        with pytest.raises(TypeError, match="host value"):
            instrument(kernel, _StagedSema())(_Marker(), False)


def test_suppressed_host_exception_restores_enclosing_construct():
    from contextlib import suppress  # noqa: PLC0415

    def kernel():
        result = []
        if True:
            with suppress(ValueError):
                for _ in [0]:
                    raise ValueError("abandon loop")
            result.append("then")
        else:
            result.append("else")
        return result

    assert instrument(kernel)() == kernel() == ["then"]


def test_failed_with_entry_never_calls_exit():
    from contextlib import suppress  # noqa: PLC0415

    class FailsToEnter:
        def __init__(self):
            self.exits = 0

        def __enter__(self):
            raise ValueError("entry failed")

        def __exit__(self, *exc):
            self.exits += 1

    def kernel(manager):
        with suppress(ValueError):
            with manager:
                pass
        return 5

    manager = FailsToEnter()
    assert instrument(kernel)(manager) == 5
    assert manager.exits == 0


def test_suppressed_staged_exception_cannot_resume_partial_trace():
    from contextlib import suppress  # noqa: PLC0415

    def kernel(p):
        with suppress(ValueError):
            if p:
                raise ValueError("partial staged region")
        return 5

    # No rollback protocol exists for a Frame's partially emitted staged body.
    # Reject resumption instead of making host and language stacks disagree.
    with pytest.raises(InterpreterError, match="staged.*exception|exception.*staged"):
        instrument(kernel, _StagedSema())(_Marker())


def test_failed_staged_close_aborts_when_host_suppresses():
    class FailingIf(_StagedIf):
        def close(self):
            raise RuntimeError("close failed")

    class Frame(_StagedFrame):
        def create_if_construct(self, interpreter, predicate, span=None):
            if isinstance(predicate, _Marker):
                construct = FailingIf(self)
                self.ifs.append(construct)
                return construct
            return None

    class Sema(_StagedSema):
        def __init__(self):
            super().__init__()
            self.aborted = 0

        def begin_frame(self):
            frame = Frame()
            self.frames.append(frame)
            return frame

        def abort(self):
            self.aborted += 1

    class Suppress:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return True

    def kernel(predicate, manager):
        with manager:
            if predicate:
                pass
        return 99

    sema = Sema()
    with pytest.raises(InterpreterError, match="exception abandoned a staged"):
        instrument(kernel, sema)(_Marker(), Suppress())
    assert sema.aborted == 1


@pytest.mark.parametrize("suppress_error", [False, True])
def test_failed_staged_branch_settle_aborts(suppress_error):
    from contextlib import nullcontext, suppress  # noqa: PLC0415

    class Frame(_StagedFrame):
        def __init__(self):
            super().__init__()
            self.finished = 0

        def is_staged(self, value):
            return isinstance(value, _Marker)

        def finish(self):
            self.finished += 1

    class Sema(_StagedSema):
        def __init__(self):
            super().__init__()
            self.aborted = 0

        def begin_frame(self):
            frame = Frame()
            self.frames.append(frame)
            return frame

        def abort(self):
            self.aborted += 1

    def kernel(predicate, manager):
        with manager:
            if predicate:
                _value = predicate
            else:
                _value = 1
        return 7

    # The staged/host join fails after the if's close succeeds. Suppressing
    # that error must still abort the invocation, never finish a partial trace.
    sema = Sema()
    manager = suppress(TypeError) if suppress_error else nullcontext()
    error = InterpreterError if suppress_error else TypeError
    message = "exception abandoned a staged" if suppress_error else "staged.*host|host.*staged"
    with pytest.raises(error, match=message):
        instrument(kernel, sema)(_Marker(), manager)
    assert sema.aborted == 1
    assert sema.frames[0].finished == 0
    assert sema.frames[0].rets == []


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("suppress_error", [False, True])
def test_failed_frame_bind_aborts_even_when_host_suppresses(staged, suppress_error):
    error = ValueError("binding rejected after a partial builder update")
    cleanup = []

    class Frame(_StagedFrame):
        def __init__(self):
            super().__init__()
            self.finished = 0

        def bind(self, interpreter, name, value, span=None):
            if name == "_value":
                raise error
            return super().bind(interpreter, name, value, span)

        def finish(self):
            self.finished += 1

    class Sema(_StagedSema):
        def __init__(self):
            super().__init__()
            self.aborted = 0

        def begin_frame(self):
            frame = Frame()
            self.frames.append(frame)
            return frame

        def abort(self):
            self.aborted += 1

    class Suppress:
        def __init__(self):
            self.errors = []

        def __enter__(self):
            return self

        def __exit__(self, _exc_type, exc, _tb):
            self.errors.append(exc)
            return suppress_error

    def kernel(predicate, manager):
        if predicate:
            with manager:
                try:
                    _value = 1
                finally:
                    cleanup.append("finally")
        return 99

    # The manager is inside the branch: suppressing the callback failure never
    # crosses a staged construct's boundary. The binding owner must invalidate
    # the Frame itself, while preserving native cleanup and the original error.
    sema, manager = Sema(), Suppress()
    expected = InterpreterError if suppress_error else ValueError
    with pytest.raises(expected) as caught:
        instrument(kernel, sema)(_Marker() if staged else True, manager)
    if not suppress_error:
        assert caught.value is error
    assert manager.errors == [error]
    assert cleanup == ["finally"]
    assert sema.aborted == 1
    assert sema.frames[0].finished == 0
    assert sema.frames[0].rets == []


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("suppress_error", [False, True])
@pytest.mark.parametrize("operation", ["statement", "and", "or", "not"])
def test_failed_expression_callback_aborts_even_when_host_suppresses(staged, suppress_error, operation):
    error = ValueError("expression callback rejected after a partial builder update")
    cleanup = []

    class Frame(_StagedFrame):
        def __init__(self):
            super().__init__()
            self.finished = 0

        def expression_statement(self, interpreter, value, span=None):
            if operation == "statement":
                raise error

        def is_staged(self, value):
            return isinstance(value, _Marker)

        def logical_and(self, a, b, span=None):
            raise error

        def logical_or(self, a, b, span=None):
            raise error

        def logical_not(self, a, span=None):
            raise error

        def finish(self):
            self.finished += 1

    class Sema(_StagedSema):
        def __init__(self):
            super().__init__()
            self.aborted = 0

        def begin_frame(self):
            frame = Frame()
            self.frames.append(frame)
            return frame

        def abort(self):
            self.aborted += 1

    class Suppress:
        def __init__(self):
            self.errors = []

        def __enter__(self):
            return self

        def __exit__(self, _exc_type, exc, _tb):
            self.errors.append(exc)
            return suppress_error

    def kernel(predicate, manager, operand):
        if predicate:
            with manager:
                try:
                    if operation == "and":
                        _value = operand and True
                    elif operation == "or":
                        _value = operand or False
                    elif operation == "not":
                        _value = not operand
                    else:
                        object()
                finally:
                    cleanup.append("finally")
        return 99

    sema, manager = Sema(), Suppress()
    expected = InterpreterError if suppress_error else ValueError
    with pytest.raises(expected) as caught:
        instrument(kernel, sema)(_Marker() if staged else True, manager, _Marker())
    if not suppress_error:
        assert caught.value is error
    assert manager.errors == [error]
    assert cleanup == ["finally"]
    assert sema.aborted == 1
    assert sema.frames[0].finished == 0
    assert sema.frames[0].rets == []


def test_failed_staged_value_classification_aborts_even_when_host_suppresses():
    error = ValueError("staged-value classification failed")

    class Frame(NullFrame):
        def __init__(self):
            self.finished = 0

        def is_staged(self, value):
            if value is predicate:
                raise error
            return False

        def finish(self):
            self.finished += 1

    class Sema(NullSema):
        def __init__(self):
            self.frames = []
            self.aborted = 0

        def begin_frame(self):
            frame = Frame()
            self.frames.append(frame)
            return frame

        def abort(self):
            self.aborted += 1

    class Suppress:
        def __init__(self):
            self.errors = []

        def __enter__(self):
            return self

        def __exit__(self, _exc_type, exc, _tb):
            self.errors.append(exc)
            return True

    def kernel(value, manager):
        with manager:
            _result = value and True
        return 99

    predicate = object()
    sema, manager = Sema(), Suppress()
    with pytest.raises(InterpreterError, match="cannot resume a trace"):
        instrument(kernel, sema)(predicate, manager)
    assert manager.errors == [error]
    assert sema.aborted == 1
    assert sema.frames[0].finished == 0


def test_suppressed_span_failure_aborts_before_fallback_return():
    error = ValueError("span callback failed")

    class Sema(NullSema):
        def __init__(self):
            self.aborted = 0
            self.spans = 0
            self.fail_spans = False

        def note_span(self, source_file, lineno, col):
            del source_file, lineno, col
            self.spans += 1
            if self.fail_spans:
                raise error

        def abort(self):
            self.aborted += 1

    class Suppress:
        def __init__(self, sema):
            self.sema = sema

        def __enter__(self):
            self.sema.fail_spans = True

        def __exit__(self, exc_type, exc, traceback):
            self.sema.fail_spans = False
            return True

    def kernel(manager):
        value = 0
        with manager:
            value = 7
        return value

    sema = Sema()
    manager = Suppress(sema)
    with pytest.raises(InterpreterError, match="cannot resume a trace"):
        instrument(kernel, sema)(manager)
    assert sema.spans >= 2
    assert sema.aborted == 1


def test_staged_join_definite_rebind_clears_nested_poison():
    def kernel(p, q):
        x = 0
        if p:
            if q:
                x = 1
            x = 2
        else:
            x = 2
        return x

    assert instrument(kernel, _StagedSema())(_Marker(), _Marker()) == 2


def test_staged_join_unread_host_scratch_is_allowed():
    def kernel(p):
        if p:
            _scratch = 4
        return 5

    assert instrument(kernel, _StagedSema())(_Marker()) == 5


def test_failed_entry_is_removed_before_enclosing_exit_callback():
    observed = []

    class Frame(NullFrame):
        def note_interpreter(self, interpreter):
            self.interpreter = interpreter

    frame = Frame()

    class Sema(NullSema):
        def begin_frame(self):
            return frame

    class Outer:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            observed.append(frame.interpreter.current_construct()._cm is self)
            return True

    class Inner:
        def __enter__(self):
            raise ValueError("entry failed")

        def __exit__(self, *exc):
            pytest.fail("exit after failed entry")

    def kernel():
        with Outer():
            with Inner():
                pass
        return 5

    assert instrument(kernel, Sema())() == 5
    assert observed == [True]


def test_exception_escaping_staged_region_preserves_original_error():
    from contextlib import nullcontext  # noqa: PLC0415

    error = ValueError("original")

    def kernel(p):
        with nullcontext():
            if p:
                raise error

    with pytest.raises(ValueError) as raised:
        instrument(kernel, _StagedSema())(_Marker())
    assert raised.value is error


@pytest.mark.parametrize("operation", ["return", "if", "for", "while", "with"])
def test_suppressed_frame_failure_cannot_publish_fallback_return(monkeypatch, operation):
    from contextlib import nullcontext, suppress  # noqa: PLC0415

    callback = "return_" if operation == "return" else f"create_{operation}_construct"
    original = getattr(_StagedFrame, callback)
    failed = False

    def fail_once(frame, *args, **kwargs):
        nonlocal failed
        if not failed and (operation != "with" or isinstance(args[1], nullcontext)):
            failed = True
            raise ValueError("partial builder update")
        return original(frame, *args, **kwargs)

    monkeypatch.setattr(_StagedFrame, callback, fail_once)

    def kernel():
        with suppress(ValueError):
            if operation == "return":
                return 1
            if operation == "for":
                for _ in range(1):
                    pass
            if operation == "while":
                while False:
                    pass
            if operation == "with":
                with nullcontext():
                    pass
        return 99

    with pytest.raises(InterpreterError, match="cannot resume a trace"):
        instrument(kernel, _StagedSema())()
    assert failed


def test_suppressed_while_activation_aborts_before_fallback_return(monkeypatch):
    from contextlib import suppress  # noqa: PLC0415

    def fail_activation(construct, pred):
        construct.frame.while_activations.append(pred)
        raise ValueError("partial while activation")

    def kernel(pred):
        with suppress(ValueError):
            while pred:
                pass
        return 99

    sema = _StagedSema()
    pred = _Marker()
    monkeypatch.setattr(_StagedWhile, "_activate", fail_activation)
    with pytest.raises(InterpreterError, match="cannot resume a trace"):
        instrument(kernel, sema)(pred)
    assert sema.frames[0].while_activations == [pred]
    assert sema.frames[0].rets == []


def test_suppressed_host_while_predicate_can_resume():
    from contextlib import suppress  # noqa: PLC0415

    def fail_predicate():
        raise ValueError("host predicate")

    def kernel():
        with suppress(ValueError):
            while fail_predicate():
                pass
        return 99

    assert instrument(kernel, _StagedSema())() == kernel() == 99


def test_suppressed_generator_escape_cannot_publish_fallback_return():
    from contextlib import suppress  # noqa: PLC0415

    def kernel(operand):
        with suppress(InterpreterError):
            result = (operand for _ in [0])
            return result
        return 99

    with pytest.raises(InterpreterError, match="cannot resume a trace"):
        instrument(kernel, _StagedSema())(_Marker())


def test_broad_suppression_cannot_finalize_abandoned_staging():
    from contextlib import suppress  # noqa: PLC0415

    def kernel(p):
        with suppress(Exception):
            with suppress(ValueError):
                if p:
                    raise ValueError("partial")
            return 5

    with pytest.raises(InterpreterError, match="exception abandoned a staged"):
        instrument(kernel, _StagedSema())(_Marker())


@pytest.mark.parametrize("left,right", [(True, 1), (1, 1.0), (0.0, -0.0)])
def test_staged_host_join_preserves_literal_type_and_representation(left, right):
    def kernel(p, a, b):
        if p:
            x = a
        else:
            x = b
        return type(x).__name__, repr(x)

    with pytest.raises(TypeError, match="host value"):
        instrument(kernel, _StagedSema())(_Marker(), left, right)


def test_host_join_does_not_invoke_opaque_equality():
    class Opaque:
        __hash__ = object.__hash__

        def __eq__(self, other):
            pytest.fail("host join must not execute user equality")

    def kernel(p, a, b):
        if p:
            x = a
        else:
            x = b
        return x

    value = Opaque()
    assert instrument(kernel, _StagedSema())(_Marker(), value, value) is value
    with pytest.raises(TypeError, match="host value"):
        instrument(kernel, _StagedSema())(_Marker(), Opaque(), Opaque())
    # Distinct tuples remain uncertain because identity comparisons can observe
    # which staged branch supplied the value.
    with pytest.raises(TypeError, match="host value"):
        instrument(kernel, _StagedSema())(_Marker(), (2, "x"), tuple([2, "x"]))


def test_binding_classification_follows_branch_owner():
    observed = []

    class DiscardIf(_StagedIf):
        def close(self):
            return Closed(BranchDisposition.DISCARD)

    class Frame(_StagedFrame):
        def note_interpreter(self, interpreter):
            self.interpreter = interpreter

        def create_if_construct(self, interpreter, predicate, span=None):
            return DiscardIf(self) if isinstance(predicate, _Marker) else None

    frame = Frame()

    class Sema(NullSema):
        def begin_frame(self):
            return frame

    def observe():
        observed.append((frame.interpreter.current_binding("x"), frame.interpreter.host_bound_names()))

    def kernel(p, staged):
        x = 1
        if p:
            x = staged
            assert x is staged
        else:
            observe()
        observe()
        return 0

    assert instrument(kernel, Sema())(_Marker(), _Marker()) == 0
    assert [binding for binding, _ in observed] == [(True, 1), (True, 1)]
    assert all("x" in names for _, names in observed)


@pytest.mark.parametrize("staged_result", [False, True])
def test_committed_binding_retains_its_value_classification(staged_result):
    observed = []

    class Frame(_StagedFrame):
        def note_interpreter(self, interpreter):
            self.interpreter = interpreter

    frame = Frame()

    class Sema(NullSema):
        def begin_frame(self):
            return frame

    def observe():
        observed.append(frame.interpreter.current_binding("x"))

    def kernel(p, value):
        if p:
            x = value
        else:
            x = value
        observe()
        return x

    value = _Marker() if staged_result else 2
    result = instrument(kernel, Sema())(_Marker(), value)
    assert result is value
    assert observed == [(not staged_result, value)]


def test_host_fact_snapshot_restore_does_not_reclassify_shadowed_binding():
    # The compatibility API updates the currently visible owner only; discarding
    # that branch must reveal the original fact alongside the original value.
    rt, _ = _staged_interpreter()
    rt.vars.x = 1
    before = rt.host_bound_names()
    rt.eval_if(_Marker())
    rt.vars.x = _Marker()
    rt.restore_host_bound(before)
    assert rt.current_binding("x")[0]
    rt.eval_else()
    assert rt.current_binding("x") == (True, 1)


@pytest.mark.parametrize("manager", [False, True])
def test_abandoned_staging_runs_native_finally_without_language_events(manager):
    from contextlib import nullcontext  # noqa: PLC0415

    events = []
    error = ValueError("original")

    def kernel(p):
        try:
            if manager:
                with nullcontext():
                    if p:
                        raise error
            elif p:
                raise error
        finally:
            cleaned = 0
            with nullcontext():
                for i in [1, 2]:
                    if i:
                        cleaned += i
            events.append(cleaned)

    sema = _StagedSema()
    with pytest.raises(ValueError) as caught:
        instrument(kernel, sema)(_Marker())
    assert caught.value is error
    assert events == [3]
    assert sema.frames[0].expression_statements == []


def test_abandoned_cleanup_exception_replaces_original_natively():
    events = []
    replacement = LookupError("cleanup")

    def kernel(p):
        try:
            if p:
                raise ValueError("original")
        finally:
            events.append("cleanup")
            raise replacement

    with pytest.raises(LookupError) as caught:
        instrument(kernel, _StagedSema())(_Marker())
    assert caught.value is replacement
    assert isinstance(caught.value.__context__, ValueError)
    assert events == ["cleanup"]


def test_finally_return_cannot_publish_abandoned_trace():
    events = []

    def kernel(p):
        try:
            if p:
                raise ValueError("original")
        finally:
            events.append("cleanup")
            return 7

    with pytest.raises(InterpreterError, match="exception abandoned a staged"):
        instrument(kernel, _StagedSema())(_Marker())
    assert events == ["cleanup"]


def test_staged_return_terminates_nested_host_suite_and_collects_alternative():
    events = []

    def kernel(p, value):
        if p:
            if True:
                return value
            events.append("dead")
        else:
            events.append("alternative")
        return 0

    sema = _StagedSema()
    value = _Marker()
    assert instrument(kernel, sema)(_Marker(), value) == 0
    assert events == ["alternative"]
    assert sema.frames[0].rets == [[value], [0]]


def test_all_staged_branches_complete_without_trailing_return_or_side_effects():
    events = []

    def kernel(p, q):
        if p:
            if q:
                return 1
            else:
                return 2
            events.append("dead nested")
        else:
            return 3
        events.append("dead function")
        return 4

    sema = _StagedSema()
    assert instrument(kernel, sema)(_Marker(), _Marker()) is None
    assert events == []
    assert sema.frames[0].rets == [[1], [2], [3]]


def test_only_live_branch_contributes_host_bindings():
    def kernel(p):
        if p:
            value = "dead value"
            return 1
        else:
            value = "live value"
        return value

    sema = _StagedSema()
    assert instrument(kernel, sema)(_Marker()) == "live value"
    assert sema.frames[0].rets == [[1], ["live value"]]


@pytest.mark.parametrize("keyword", ["break", "continue"])
@pytest.mark.parametrize("loop", ["for", "while"])
def test_staged_loop_transfer_completes_only_current_branch(keyword, loop):
    events = []

    def kernel(p, values):
        if loop == "for":
            for _ in values:
                if p:
                    if keyword == "break":
                        break
                    else:
                        continue
                    events.append("dead branch")
                else:
                    events.append("alternative")
                events.append("live suffix")
        else:
            while values:
                if p:
                    if keyword == "break":
                        break
                    else:
                        continue
                    events.append("dead branch")
                else:
                    events.append("alternative")
                events.append("live suffix")
        events.append("after loop")

    sema = _StagedSema()
    instrument(kernel, sema)(_Marker(), _Marker())
    assert events == ["alternative", "live suffix", "after loop"]
    target = (sema.frames[0].fors if loop == "for" else sema.frames[0].whiles)[0]
    assert (target.breaks, target.continues) == ((1, 0) if keyword == "break" else (0, 1))


def test_staged_return_stops_host_iterator_before_next_fetch():
    events = []

    def values():
        events.append("first")
        yield 1
        events.append("dead fetch")
        yield 2

    def kernel(p):
        if p:
            for i in values():
                if i < 0:
                    break
                return i
            else:
                events.append("dead loop else")
            events.append("dead suffix")
        else:
            events.append("alternative")

    sema = _StagedSema()
    instrument(kernel, sema)(_Marker())
    assert events == ["first", "alternative"]
    assert sema.frames[0].rets == [[1]]


@pytest.mark.parametrize("cleanup", ["with", "finally"])
@pytest.mark.parametrize("keyword", ["return", "break", "continue"])
def test_staged_transfer_rejects_pending_native_cleanup_before_emission(cleanup, keyword):
    from contextlib import contextmanager  # noqa: PLC0415

    events = []

    @contextmanager
    def manager():
        try:
            yield
        finally:
            events.append("cleanup")

    def kernel(values):
        for _ in values:
            if cleanup == "with":
                with manager():
                    if keyword == "return":
                        return 1
                    if keyword == "break":
                        break
                    continue
            else:
                try:
                    if keyword == "return":
                        return 1
                    if keyword == "break":
                        break
                    continue
                finally:
                    events.append("cleanup")

    sema = _StagedSema()
    with pytest.raises(InterpreterError, match=f"staged {keyword} across native cleanup"):
        instrument(kernel, sema)(_Marker())
    assert events == ["cleanup"]
    frame = sema.frames[0]
    assert frame.rets == []
    assert frame.fors[0].breaks == frame.fors[0].continues == 0


def test_staged_construct_close_is_not_native_cleanup():
    events = []

    def kernel(p):
        with p:
            return 1
            events.append("dead")
        events.append("dead suffix")

    sema = _StagedSema()
    instrument(kernel, sema)(_Marker())
    assert events == []
    assert sema.frames[0].rets == [[1]]
    assert sema.frames[0].withs[0].closed == 1


@pytest.mark.parametrize("keyword", ["break", "continue"])
def test_staged_transfer_inside_cleanup_owner_does_not_cross_it(keyword):
    from contextlib import nullcontext  # noqa: PLC0415

    events = []

    def kernel(values):
        try:
            with nullcontext():
                for _ in values:
                    if keyword == "break":
                        break
                    continue
                    events.append("dead")
                events.append("after loop")
        finally:
            events.append("cleanup")

    sema = _StagedSema()
    instrument(kernel, sema)(_Marker())
    assert events == ["after loop", "cleanup"]
    target = sema.frames[0].fors[0]
    assert (target.breaks, target.continues) == ((1, 0) if keyword == "break" else (0, 1))


@pytest.mark.parametrize("keyword", ["break", "continue"])
def test_unconditional_staged_transfer_skips_loop_body_suffix(keyword):
    events = []

    def kernel(values):
        for _ in values:
            if keyword == "break":
                break
            continue
            events.append("dead")
        events.append("after loop")

    sema = _StagedSema()
    instrument(kernel, sema)(_Marker())
    assert events == ["after loop"]


@pytest.mark.parametrize("operator", ["and", "or"])
def test_predicate_context_keeps_frame_logical_dispatch(operator):
    class Frame(_StagedFrame):
        def is_staged(self, value):
            return isinstance(value, _Marker)

        def logical_and(self, a, b, span=None):
            events.append(("and", a, b))
            return a

        def logical_or(self, a, b, span=None):
            events.append(("or", a, b))
            return a

    class Sema(NullSema):
        def begin_frame(self):
            return frame

    def kernel(p):
        if operator == "and":
            if p and True:
                return 1
            else:
                return 2
        elif p or False:
            return 3
        else:
            return 4

    events = []
    frame = Frame()
    p = _Marker()
    instrument(kernel, Sema())(p)
    assert events == [(operator, p, operator == "and")]
    assert frame.rets == ([[1], [2]] if operator == "and" else [[3], [4]])


@pytest.mark.parametrize("predicate_context", [False, True])
@pytest.mark.parametrize("host_prefix", [None, False, True])
def test_comparison_chain_uses_existing_frame_logical_dispatch(predicate_context, host_prefix):
    events = []

    class Predicate(_Marker):
        def __bool__(self):
            pytest.fail("staged comparison must not be truth-tested by Python")

    class Operand:
        def __init__(self, name):
            self.name = name

        def __lt__(self, other):
            events.append(("compare", self.name, other.name))
            if self.name == "a" and host_prefix is not None:
                return host_prefix
            return Predicate()

    class Frame(_StagedFrame):
        def is_staged(self, value):
            return isinstance(value, Predicate)

        def logical_and(self, a, b, span=None):
            events.append(("and",))
            assert isinstance(a, Predicate) and isinstance(b, Predicate)
            return Predicate()

    frame = Frame()

    class Sema(NullSema):
        def begin_frame(self):
            return frame

    def load(name):
        events.append(("load", name))
        return Operand(name)

    def kernel():
        if predicate_context:
            if load("a") < load("b") < load("c") < load("d"):
                return 1
            else:
                return 2
        return load("a") < load("b") < load("c") < load("d")

    result = instrument(kernel, Sema())()
    if host_prefix is False:
        assert result == (2 if predicate_context else False)
        assert events == [("load", "a"), ("load", "b"), ("compare", "a", "b")]
    else:
        assert [event for event in events if event[0] == "load"] == [("load", name) for name in "abcd"]
        assert [event for event in events if event[0] == "compare"] == [
            ("compare", "a", "b"),
            ("compare", "b", "c"),
            ("compare", "c", "d"),
        ]
        assert events.count(("and",)) == (2 if host_prefix is None else 1)
        if predicate_context:
            assert frame.rets == [[1], [2]]
        else:
            assert isinstance(result, Predicate)


def test_suppressed_unsupported_transfer_cannot_publish_fallthrough_trace():
    from contextlib import suppress  # noqa: PLC0415

    events = []

    def kernel(values):
        with suppress(InterpreterError):
            for _ in values:
                with suppress(InterpreterError):
                    break
                events.append("incorrect fallthrough")

    with pytest.raises(InterpreterError, match="exception abandoned a staged"):
        instrument(kernel, _StagedSema())(_Marker())
    assert events == []


@pytest.mark.parametrize("keyword", ["return", "break", "continue"])
def test_loop_shaped_scope_does_not_consume_outer_completion(keyword):
    class ScopeMarker(_Marker):
        pass

    class Scope(_StagedLoop):
        def transfer_target_action(self):
            return TransferTargetAction.CROSS

    class Frame(_StagedFrame):
        def create_for_construct(self, interpreter, iterable, span=None):
            if isinstance(iterable, ScopeMarker):
                scope = Scope(self)
                self.fors.append(scope)
                return ForOpen(scope, "target")
            return super().create_for_construct(interpreter, iterable, span)

    class Sema(NullSema):
        def begin_frame(self):
            return frame

    events = []

    def kernel(values, scope):
        for _ in values:
            for _ in scope:
                if keyword == "return":
                    return 1
                if keyword == "break":
                    break
                continue
            events.append("dead outer body")
        events.append("after loop")

    frame = Frame()
    instrument(kernel, Sema())(_Marker(), ScopeMarker())
    assert events == ["after loop"]
    outer, scope = frame.fors
    assert scope.breaks == scope.continues == 0
    assert outer.breaks == (keyword == "break")
    assert outer.continues == (keyword == "continue")
    assert frame.rets == ([[1]] if keyword == "return" else [])


@pytest.mark.parametrize("keyword", ["break", "continue"])
def test_suppressed_unbound_transfer_cannot_publish_fallthrough(keyword, monkeypatch):
    from contextlib import suppress  # noqa: PLC0415

    monkeypatch.setattr(_StagedLoop, "transfer_target_action", lambda self: TransferTargetAction.CROSS)

    def kernel(scope):
        for _ in scope:
            with suppress(InterpreterError):
                if keyword == "break":
                    break
                continue
        return 7

    sema = _StagedSema()
    with pytest.raises(InterpreterError, match="exception abandoned a staged"):
        instrument(kernel, sema)(_Marker())
    assert sema.frames[0].rets == []


@pytest.mark.parametrize("keyword", ["break", "continue"])
def test_suppressed_transfer_to_host_loop_cannot_publish_fallthrough(keyword):
    from contextlib import suppress  # noqa: PLC0415

    def kernel(predicate):
        for _ in range(1):
            if predicate:
                with suppress(InterpreterError):
                    if keyword == "break":
                        break
                    continue
        return 7

    sema = _StagedSema()
    with pytest.raises(InterpreterError, match="exception abandoned a staged"):
        instrument(kernel, sema)(_Marker())
    assert sema.frames[0].rets == []


@pytest.mark.parametrize("keyword", ["break", "continue"])
def test_staged_conditional_transfer_to_host_loop_is_explicitly_unsupported(keyword):
    events = []

    def kernel(p):
        for i in range(2):
            if p:
                events.append(("then", i))
                if keyword == "break":
                    break
                continue
            else:
                events.append(("else", i))
            events.append(("tail", i))
        events.append("after")

    # A native transfer would skip the unknown alternative, so it must not
    # silently escape the host loop when the predicate is staged.
    sema = _StagedSema()
    with pytest.raises(InterpreterError, match=f"native {keyword} targets a host loop"):
        instrument(kernel, sema)(_Marker())
    assert events == [("then", 0)]
    assert sema.frames[0].rets == []

    # Concrete host predicates still use Python's normal loop control.
    for predicate in [False, True]:
        events.clear()
        kernel(predicate)
        expected = list(events)
        events.clear()
        instrument(kernel, _StagedSema())(predicate)
        assert events == expected


@pytest.mark.parametrize("predicate_context", [False, True])
@pytest.mark.parametrize("suppress_error", [False, True])
def test_staged_conditional_expression_rejects_before_truth_test_or_arms(predicate_context, suppress_error):
    events = []

    class Predicate(_Marker):
        def __bool__(self):
            pytest.fail("staged conditional predicate must not be truth-tested")

    class Frame(_StagedFrame):
        def __init__(self):
            super().__init__()
            self.finished = 0

        def is_staged(self, value):
            return isinstance(value, Predicate)

        def finish(self):
            self.finished += 1

    class Sema(_StagedSema):
        def __init__(self):
            super().__init__()
            self.aborted = 0

        def begin_frame(self):
            frame = Frame()
            self.frames.append(frame)
            return frame

        def abort(self):
            self.aborted += 1

    class Manager:
        def __init__(self):
            self.errors = []

        def __enter__(self):
            return self

        def __exit__(self, _kind, error, _traceback):
            self.errors.append(error)
            return suppress_error

    def arm(value):
        events.append(value)
        return value

    def kernel(p, manager):
        with manager:
            try:
                if predicate_context:
                    if arm(1) if p else arm(2):
                        events.append("selected")
                else:
                    return arm(1) if p else arm(2)
            finally:
                events.append("finally")
        return 99

    sema, manager = Sema(), Manager()
    message = "cannot resume a trace" if suppress_error else "conditional expression requires a host"
    with pytest.raises(InterpreterError, match=message) as caught:
        instrument(kernel, sema)(Predicate(), manager)
    assert len(manager.errors) == 1
    assert isinstance(manager.errors[0], InterpreterError)
    assert "conditional expression requires a host" in str(manager.errors[0])
    if not suppress_error:
        assert caught.value is manager.errors[0]
    assert events == ["finally"]
    assert sema.aborted == 1
    assert sema.frames[0].finished == 0
    assert sema.frames[0].rets == []


@pytest.mark.parametrize("site", ["filter", "match"])
def test_staged_comprehension_filter_and_match_guard_reject_before_truth_test(site):
    class Predicate(_Marker):
        def __bool__(self):
            pytest.fail("staged predicate must not be truth-tested natively")

    class Frame(_StagedFrame):
        def is_staged(self, value):
            return isinstance(value, Predicate)

    class Sema(_StagedSema):
        def begin_frame(self):
            frame = Frame()
            self.frames.append(frame)
            return frame

    def kernel(p):
        if site == "filter":
            return [item for item in [1] if p]
        match 1:
            case 1 if p:
                return 1
            case _:
                return 0

    with pytest.raises(InterpreterError, match="conditional expression requires a host"):
        instrument(kernel, Sema())(Predicate())


@pytest.mark.parametrize("kind", ["list", "set", "dict", "lambda", "generator", "nested_generator"])
def test_native_comprehension_can_outlive_invocation(kind):
    # Native helpers and deferred generators must not retain an interpreter
    # merely because their bodies contain an eager filtered comprehension.
    def kernel():
        if kind == "nested_generator":
            return ([value for value in row if value] for row in [[0, 1, 2]])
        if kind == "list":

            def helper(values):
                return [value for value in values if value]

            return helper
        if kind == "set":

            def helper(values):
                return {value for value in values if value}

            return helper
        if kind == "dict":

            def helper(values):
                return {value: value for value in values if value}

            return helper
        if kind == "lambda":
            return lambda values: [value for value in values if value]

        def helper(values):
            return (value for value in values if value)

        return helper

    escaped = instrument(kernel)()
    if kind == "nested_generator":
        assert list(escaped) == [[1, 2]]
        return
    result = escaped([0, 1, 2])
    if kind in {"list", "lambda"}:
        assert result == [1, 2]
    elif kind == "set":
        assert result == {1, 2}
    elif kind == "dict":
        assert result == {1: 1, 2: 2}
    else:
        assert list(result) == [1, 2]


def test_nested_eager_kernel_comprehension_still_rejects_staged_filter():
    class Predicate(_Marker):
        def __bool__(self):
            pytest.fail("staged predicate must not be truth-tested natively")

    class Frame(_StagedFrame):
        def is_staged(self, value):
            return isinstance(value, Predicate)

    class Sema(_StagedSema):
        def begin_frame(self):
            frame = Frame()
            self.frames.append(frame)
            return frame

    def kernel(p):
        return [[item for item in [1] if p] for _ in [0]]

    with pytest.raises(InterpreterError, match="conditional expression requires a host"):
        instrument(kernel, Sema())(Predicate())


@pytest.mark.parametrize("truth", [False, True])
@pytest.mark.parametrize("predicate_context", [False, True])
def test_host_conditional_expression_preserves_short_circuit_walrus_and_lazy_arm(truth, predicate_context):
    events = []

    class Predicate:
        def __bool__(self):
            events.append("bool")
            return truth

    def arm(value):
        events.append(value)
        return value

    def kernel(p):
        bound = 0
        if predicate_context:
            if (bound := arm(1)) if p or False else (bound := arm(2)):
                return bound
        return (bound := arm(1)) if p or False else (bound := arm(2))

    assert instrument(kernel)(Predicate()) == (1 if truth else 2)
    assert events == ["bool", 1 if truth else 2]


@pytest.mark.parametrize("kind", ["helper", "lambda", "generator"])
def test_native_conditional_expression_can_outlive_invocation(kind):
    def kernel():
        if kind == "helper":

            def helper(value):
                return 1 if value else 2

            return helper
        if kind == "lambda":
            return lambda value: 1 if value else 2
        return (1 if value else 2 for value in [True, False])

    escaped = instrument(kernel)()
    if kind == "generator":
        assert list(escaped) == [1, 2]
    else:
        assert escaped(True) == 1
        assert escaped(False) == 2


@pytest.mark.parametrize("state", ["pending", "closed"])
def test_conditional_expression_checks_lifecycle_before_truth_test(state):
    class Predicate:
        def __bool__(self):
            pytest.fail("invalid trace must reject before truth-testing")

    rt, _frame = _pending_result_interpreter()
    if state == "pending":
        rt.begin_for(_Marker())
        rt.exit_construct()
        pending = rt.pending_result()
        message = "conditional expression.*result bindings"
    else:
        rt.close()
        pending = None
        message = "conditional expression.*closed"
    with pytest.raises(InterpreterError, match=message):
        rt.eval_conditional_test(Predicate())
    assert rt.pending_result() is pending


def test_match_subject_rejects_staged_values():
    rt, _frame = _staged_interpreter()
    with pytest.raises(InterpreterError, match="match statement requires a host subject"):
        rt.eval_match_subject(_Marker())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
