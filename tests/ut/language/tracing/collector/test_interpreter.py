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

import pytest
from pypto.language.tracing.collector import instrument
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


def test_return_records_single_tuple_none():
    rt = make_interpreter()
    rt.enter_frame()
    rt.return_(7)
    assert rt.current_binding("__return__") == (False, 7)
    rt.return_(1, 2)
    assert rt.current_binding("__return__") == (False, (1, 2))
    rt.return_()
    assert rt.current_binding("__return__") == (False, None)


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
        return ["target"]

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
        return self._target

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

    def expression_statement(self, interpreter, value, span=None):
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


def test_staged_while_records_break_on_exact_construct():
    rt, frame = _staged_interpreter()
    pred = _Marker()
    rt.eval_bool(lambda: pred)
    construct = rt._construct_stack[-1]
    assert isinstance(construct, _StagedWhile)
    assert rt.break_() is False  # record-and-continue, not a host break
    assert construct.breaks == 1
    rt.exit_construct()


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
    # Immutable literal tuples remain valid without delegating equality to
    # their elements' arbitrary protocols.
    assert instrument(kernel, _StagedSema())(_Marker(), (2, "x"), tuple([2, "x"])) == (2, "x")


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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
