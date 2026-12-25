# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: F722, F821

"""Tests for the AsyncSessionsMaterialized property verifier.

The property has two kinds of condition, and the tests are split accordingly:

* **Operand resolution** -- every session operand names a `make_session` result from this
  function. True of any IR after SSA conversion, so it is checked on the authored program.
* **Postconditions** -- every submission carries a completion mode that agrees with its
  event's consumer, and a `wait_event` names the session it was submitted on. These only
  become true once `MaterializeAsyncSessions` has run, which is why the property is **not** in
  `GetDefaultVerifyProperties()`: an explicit pre-lowering `run_verifier()` must keep accepting
  the authored one-operand `pld.system.wait_event(e)`.
"""

import textwrap

import pypto
import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import codegen
from pypto.backend import BackendType
from pypto.pypto_core import ir, passes


def _properties() -> passes.IRPropertySet:
    properties = passes.IRPropertySet()
    properties.insert(passes.IRProperty.AsyncSessionsMaterialized)
    return properties


def _authored(program: ir.Program) -> ir.Program:
    """SSA conversion and nothing else.

    Deliberately stops before `MaterializeAsyncSessions`: that pass runs
    `CollectDeferredEventTransfers`, which *raises* on an `AsyncHandleProvenance` defect, so
    the shapes several cases below are built to exercise would never reach this verifier.
    (`flatten_call_expr` would not hide these shapes either: `tests/ut/conftest.py`'s autouse
    `pass_verification_context` does install a `PassContext`, so a bare `Pass` call checks that
    pass's own required/produced and structural properties -- but not `AsyncSessionsMaterialized`,
    which only `MaterializeAsyncSessions` produces.) Operand resolution is checked on the
    authored IR precisely because it does not depend on any later pass.
    """
    return passes.convert_to_ssa()(program)


def _lowered(program: ir.Program) -> ir.Program:
    """The program as `MaterializeAsyncSessions` leaves it, in pipeline order."""
    program = passes.flatten_call_expr()(passes.convert_to_ssa()(program))
    program = passes.materialize_comm_domain_scopes()(program)
    return passes.materialize_async_sessions()(program)


def _verify(program: ir.Program) -> list[passes.Diagnostic]:
    """Verify the authored program, before the pass supplies its postconditions."""
    return passes.PropertyVerifierRegistry.verify(_properties(), _authored(program))


def _verify_lowered(program: ir.Program) -> list[passes.Diagnostic]:
    """Verify where the pipeline verifies: after the pass that produces the property."""
    return passes.PropertyVerifierRegistry.verify(_properties(), _lowered(program))


def _messages(diagnostics: list[passes.Diagnostic]) -> str:
    return "\n".join(d.message for d in diagnostics)


def test_accepts_a_lowered_tensor_transfer_and_its_wait():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16], pl.FP32],
            src: pl.Tensor[[16], pl.FP32],
        ):
            ctx = pld.system.get_comm_ctx(dst)
            session = pld.system.make_session(ctx)
            _after, event = pld.tensor.put_async_event(dst, 0, src, session)
            pld.system.wait_event(event)

    assert _verify_lowered(Before) == []


def test_accepts_a_session_reached_through_a_chain_of_aliases():
    """Inlining a helper that returns `make_session` splices an alias chain.

    This is the shape that reaches the verifier in practice -- `InlineFunctions`
    emits `session = <helper result>` -- so the chain must be followed, not just
    a single hop.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16], pl.FP32],
            src: pl.Tensor[[16], pl.FP32],
        ):
            ctx = pld.system.get_comm_ctx(dst)
            session = pld.system.make_session(ctx)
            first = session
            second = first
            _after, event = pld.tensor.put_async_event(dst, 0, src, second)
            pld.system.defer_wait_event(event, second)

    assert _verify_lowered(Before) == []


def test_accepts_a_wait_naming_the_submitting_session_through_an_alias():
    """`wait_event(e, alias)` where `alias` is the submitting session under another name.

    The two-operand wait is checked against the submission's session, and that comparison has
    to resolve aliases: `AsyncHandleProvenance` compares `Resolve(...).identity`, and inlining
    a helper that returns `make_session` splices exactly this chain. A raw operand comparison
    would reject a program every other layer compiles.

    The existing alias test completes with `defer_wait_event`, which this check does not
    inspect -- so without this case the strict-comparison bug it guards against is invisible.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16], pl.FP32],
            src: pl.Tensor[[16], pl.FP32],
        ):
            ctx = pld.system.get_comm_ctx(dst)
            session = pld.system.make_session(ctx)
            first = session
            second = first
            _after, event = pld.tensor.put_async_event(dst, 0, src, first)
            pld.system.wait_event(event, second)

    assert _verify_lowered(Before) == []


def test_accepts_a_nocqe_submission_with_no_consumer():
    """A `NoCqe` transfer publishes no completion, so it has no consumer to agree with.

    The pass classifies it as `"wait"` -- the same lookup it uses for every submission whose
    event no `defer_wait_event` claims -- and the verifier must accept that rather than demand
    a consumer that cannot exist.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pl.Tensor[[16], pl.FP32],
            src: pld.DistributedTensor[[16], pl.FP32],
        ):
            ctx = pld.system.get_comm_ctx(src)
            session = pld.system.make_session(ctx)
            session.set_config(cqe_policy=pld.UrmaCqePolicy.NoCqe)
            _a, _unconsumed = pld.tensor.get_async_event(dst, 1, src, session)

    assert _verify_lowered(Before) == []


def test_reports_the_postconditions_only_after_the_pass_has_run():
    """The authored form is legal input and becomes valid IR only through the pass.

    This is the case Codex raised against an earlier revision: a one-operand `wait_event` on a
    Tensor GET is what a user writes, and the session plus the completion mode are supplied by
    `MaterializeAsyncSessions`. Verifying before the pass must therefore report both, and
    verifying after it must report neither -- which is exactly why the property is kept out of
    `GetDefaultVerifyProperties()` and left in `GetVerifiedProperties()`.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pl.Tensor[[16], pl.FP32],
            src: pld.DistributedTensor[[16], pl.FP32],
        ):
            ctx = pld.system.get_comm_ctx(src)
            session = pld.system.make_session(ctx)
            _a, event = pld.tensor.get_async_event(dst, 1, src, session)
            pld.system.wait_event(event)

    authored = _verify(Before)
    text = _messages(authored)
    assert "carries no completion mode" in text
    assert "without naming the session it was submitted on" in text

    assert _verify_lowered(Before) == []


def test_reports_a_completion_mode_that_disagrees_with_the_consumer():
    """A deferred transfer stamped `"wait"` would take the native PTOAS route in codegen.

    Built by hand rather than by running the pass: the pass and this check share
    `CollectDeferredEventTransfers`, so the only way the two can disagree is if the attribute is
    wrong, which is what this pins.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pl.Tensor[[16], pl.FP32],
            src: pld.DistributedTensor[[16], pl.FP32],
        ):
            ctx = pld.system.get_comm_ctx(src)
            session = pld.system.make_session(ctx)
            _a, event = pld.tensor.get_async_event(dst, 1, src, session)
            pld.system.defer_wait_event(event, session)

    class _MisStamp(ir.IRMutator):
        def visit_call(self, op: ir.Call) -> ir.Expr:
            call = super().visit_call(op)
            if not isinstance(call, ir.Call) or "completion_mode" not in call.attrs:
                return call
            attrs = dict(call.attrs)
            attrs["completion_mode"] = "wait"
            return ir.Call(call.op, list(call.args), dict(call.kwargs), attrs, call.type, call.span)

    mis_stamped = _MisStamp().visit_program(_lowered(Before))
    diagnostics = passes.PropertyVerifierRegistry.verify(_properties(), mis_stamped)
    assert "is stamped completion mode 'wait'" in _messages(diagnostics)


def test_reports_a_wait_bound_to_the_wrong_session():
    """Guards against a defect in the pass's own binding, not against authored IR.

    `AsyncHandleProvenance` already rejects an authored two-operand wait that names another
    submission's session, and it runs one pass earlier -- before deduplication, which is where
    that distinction has to be drawn, since merging two same-key sessions would rewrite the
    wrong one onto the right one. This check repeats the comparison on the pass's *output*, so
    the program is verified directly rather than lowered: through the pipeline the earlier
    property catches it first.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pl.Tensor[[16], pl.FP32],
            src: pld.DistributedTensor[[16], pl.FP32],
            other: pld.DistributedTensor[[16], pl.FP32],
        ):
            ctx = pld.system.get_comm_ctx(src)
            session = pld.system.make_session(ctx)
            other_ctx = pld.system.get_comm_ctx(other)
            other_session = pld.system.make_session(other_ctx)
            _a, event = pld.tensor.get_async_event(dst, 1, src, session)
            pld.system.wait_event(event, other_session)

    diagnostics = _verify(Before)
    text = _messages(diagnostics)
    assert "names session" in text
    assert "but its transfer was submitted on" in text


def test_accepts_a_remote_endpoint_reached_through_a_view():
    """A view of a window is that window, so its session agrees.

    This is the "including views" half of the endpoint check. The alias walk resolves
    `pl.tensor.view(src, ...)` back to `src`, so a session built from `src` addresses it
    correctly. Without that, every sliced transfer in the ST suite would be reported.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pl.Tensor[[4, 4], pl.FP32],
            src: pld.DistributedTensor[[16], pl.FP32],
        ):
            ctx = pld.system.get_comm_ctx(src)
            session = pld.system.make_session(ctx)
            # A reshaping view: same storage, same window, different rank -- so the endpoint
            # check has to reach through `tensor.view` rather than compare the operand itself.
            window_view = pl.tensor.view(src, [4, 4])
            _a, event = pld.tensor.get_async_event(dst, 1, window_view, session)
            pld.system.wait_event(event)

    assert _verify_lowered(Before) == []


def test_reports_a_view_of_another_window_as_a_remote_source():
    """The negative counterpart that makes the accepting view case above provable.

    `CheckRemoteEndpointMatchesSession` opens with `if (!endpoint) return;` -- it declines
    silently when the alias walk cannot resolve the operand. So the accepting test's `== []`
    holds both when the walk resolved `pl.tensor.view(src, ...)` back to `src` *and* when it
    resolved nothing at all and the check never ran. Only a view that genuinely resolves can
    produce this diagnostic, so this case is what distinguishes the two.

    Lowered for the same reason as the plain-operand cases below: the pass's own
    post-verification is where the check is reached in the pipeline.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pl.Tensor[[4, 4], pl.FP32],
            src: pld.DistributedTensor[[16], pl.FP32],
            other: pld.DistributedTensor[[16], pl.FP32],
        ):
            ctx = pld.system.get_comm_ctx(other)
            session = pld.system.make_session(ctx)
            # Same view as the accepting case, but the session comes from `other`.
            window_view = pl.tensor.view(src, [4, 4])
            _a, event = pld.tensor.get_async_event(dst, 1, window_view, session)
            pld.system.wait_event(event)

    with pytest.raises(pypto.Error, match="reads a remote source"):
        _lowered(Before)


def test_accepts_a_nocqe_submission_written_as_a_bare_statement():
    """The `NoCqe` form with no bound result: `current_lhs_` is null.

    Both the pass's `Stamp` and the verifier's `CheckSubmission` carry comments about this
    exact case -- a submission that publishes no completion has no Var to bind, so the
    "which consumer owns this event" lookup is keyed on a null pointer and must classify as
    `"wait"`. Every other NoCqe test binds the tuple, so without this one the path those
    comments exist for is never executed.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pl.Tensor[[16], pl.FP32],
            src: pld.DistributedTensor[[16], pl.FP32],
        ):
            ctx = pld.system.get_comm_ctx(src)
            session = pld.system.make_session(ctx)
            session.set_config(cqe_policy=pld.UrmaCqePolicy.NoCqe)
            pld.tensor.get_async_event(dst, 1, src, session)

    assert _verify_lowered(Before) == []


def test_reports_a_get_whose_remote_source_is_another_window():
    """A session built from one window cannot address a transfer that reads another.

    The remote endpoint is reached through the window's communication domain, so a session from
    a different window names the wrong peers. This is the guard on the reuse key: the pass
    merges exactly when two sessions resolve to one window, so it cannot create this state --
    but if it ever did, the mismatch is reported here in window terms, at the boundary of the
    pass that owns session identity, rather than two passes later as a context-identity failure
    inside `MaterializeDistTensorCtx`.

    Asserted on the *lowered* program on purpose. `AsyncHandleProvenance` does not inspect the
    endpoint-versus-session window at all, so unlike the session-parameter cases further down
    this shape does survive lowering -- and verifying the pass's output is the only thing that
    separates "the check passed" from "the check never ran". The accepting tests above assert
    `== []`, which a dead check would satisfy just as well.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pl.Tensor[[16], pl.FP32],
            src: pld.DistributedTensor[[16], pl.FP32],
            other: pld.DistributedTensor[[16], pl.FP32],
        ):
            ctx = pld.system.get_comm_ctx(other)
            session = pld.system.make_session(ctx)
            _a, event = pld.tensor.get_async_event(dst, 1, src, session)
            pld.system.wait_event(event)

    # The pass's own post-verification rejects it, which is the point: the check is reached on
    # the pass's output in the pipeline, not only when the verifier is called by hand.
    with pytest.raises(pypto.Error, match="reads a remote source"):
        _lowered(Before)


def test_reports_a_put_whose_remote_destination_is_another_window():
    """The PUT direction reads its endpoint from arg 0, not arg 2.

    Lowered, for the same reason as the GET case above.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16], pl.FP32],
            other: pld.DistributedTensor[[16], pl.FP32],
            src: pl.Tensor[[16], pl.FP32],
        ):
            ctx = pld.system.get_comm_ctx(other)
            session = pld.system.make_session(ctx)
            _after, event = pld.tensor.put_async_event(dst, 0, src, session)
            pld.system.wait_event(event)

    with pytest.raises(pypto.Error, match="writes a remote destination"):
        _lowered(Before)


def test_rejects_async_transfer_using_a_session_parameter():
    """A session this function never constructed cannot be one it submits on.

    Verified on the authored program: `AsyncHandleProvenance` rejects the same shape, so a
    lowered form of this kernel does not exist. The operand-resolution check is independent of
    the pass and holds at any point after SSA conversion.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16], pl.FP32],
            src: pl.Tensor[[16], pl.FP32],
            session: pl.AsyncSession,
        ):
            _after, _event = pld.tensor.put_async_event(dst, 0, src, session)

    diagnostics = _verify(Before)
    assert any(d.rule_name == "AsyncSessionsMaterialized" for d in diagnostics)
    assert "pld.tensor.put_async_event" in _messages(diagnostics)
    assert "does not resolve to a pld.system.make_session result" in _messages(diagnostics)


def test_rejects_an_alias_of_a_session_parameter():
    """Aliasing must not launder a session the function never constructed."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16], pl.FP32],
            src: pl.Tensor[[16], pl.FP32],
            session: pl.AsyncSession,
        ):
            alias = session
            _after, _event = pld.tensor.put_async_event(dst, 0, src, alias)

    diagnostics = _verify(Before)
    assert "does not resolve to a pld.system.make_session result" in _messages(diagnostics)


def _workspace_program(
    calls: tuple[str, ...], submit: bool, shared: bool = False, *, transfers: str | None = None
) -> ir.Program:
    """a,b,i and c,d,h are two internal domains. e,f,g are bound at HOST entry."""
    host = []
    for name in sorted(set("".join(calls)) - {"e", "f", "g"}):
        source = "device" if name in "abi" else "host"
        host.append(f'buf_{name} = pld.alloc_window_buffer(128, memory_source="{source}")')
        host.append(f"{name} = pld.window(buf_{name}, [32], dtype=pl.FP32)")
    for args in calls:
        host.append(f"self.chip(src, {', '.join(args)}, worker=0)")
    dispatches = "\n        ".join(host)
    third = len(calls[0]) == 3
    extra_param = ", third: pld.DistributedTensor[[32], pl.FP32]" if third else ""
    extra_arg = ", third" if third else ""
    launch = (
        f"""with pl.manual_scope():
            returned, tid = pl.submit(self.forward, y)
            _done = pl.submit(self.kernel, x, returned, src{extra_arg}, deps=[tid])"""
        if submit
        else f"""returned = self.forward(y)
        self.kernel(x, returned, src{extra_arg})"""
    )
    if transfers is None:
        transfers = f"""
        s = pld.system.make_session(pld.get_comm_ctx(first))
        _a, sent_a = pld.tensor.put_async_event(left, 1, src, session=s)
        {"" if shared else "t = pld.system.make_session(pld.get_comm_ctx(second))"}
        _b, sent_b = pld.tensor.put_async_event(right, 1, src, session={"s" if shared else "t"})
        pld.system.wait_event(sent_a)
        pld.system.wait_event(sent_b)
        """
    return pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def forward(self, window: pl.InOut[pld.DistributedTensor[[32], pl.FP32]]
                ) -> pld.DistributedTensor[[32], pl.FP32]:
        return window

    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, first: pld.DistributedTensor[[32], pl.FP32],
               second: pld.DistributedTensor[[32], pl.FP32], src: pl.Tensor[[16], pl.FP32]{extra_param}):
        left = pl.tensor.view(first, [16], offsets=[0])
        right = pl.tensor.view(second, [16], offsets=[16])
{textwrap.indent(textwrap.dedent(transfers), "        ")}

    @pl.function(type=pl.FunctionType.Orchestration)
    def chip(self, src: pl.Tensor[[16], pl.FP32], x: pld.DistributedTensor[[32], pl.FP32],
             y: pl.InOut[pld.DistributedTensor[[32], pl.FP32]]{extra_param}):
        {launch}

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host_orch(self, src: pl.Tensor[[16], pl.FP32], e: pld.DistributedTensor[[32], pl.FP32],
                  f: pld.DistributedTensor[[32], pl.FP32], g: pld.DistributedTensor[[32], pl.FP32]):
        {dispatches}
""")


def _calls_in(program: ir.Program, name: str) -> list[ir.Call | ir.Submit]:
    calls: list[ir.Call | ir.Submit] = []

    class Collect(ir.IRVisitor):
        def visit_call(self, op: ir.Call) -> None:
            calls.append(op)
            super().visit_call(op)

        def visit_submit(self, op: ir.Submit) -> None:
            calls.append(op)
            super().visit_submit(op)

    func = program.get_function(name)
    assert func is not None
    Collect().visit_function(func)
    return calls


def _check_workspace_transfers(
    program: ir.Program, one_session: bool, name: str = "kernel", *, lowered: bool = False
) -> None:
    """Both posts must still precede both waits, with the right views and owners."""
    constructor = ir.get_op("pld.system.make_session").name
    post = ir.get_op("pld.tile.put_async" if lowered else "pld.tensor.put_async_event").name
    wait = ir.get_op("pld.system.wait_event").name
    calls = [call for call in _calls_in(program, name) if call.op.name in (constructor, post, wait)]
    assert sum(call.op.name == constructor for call in calls) == (1 if one_session else 2)
    transfers = [call for call in calls if call.op.name != constructor]
    assert [call.op.name for call in transfers] == [post, post, wait, wait]
    first, second, wait_a, wait_b = transfers
    assert not first.args[0].same_as(second.args[0])
    assert first.args[3].same_as(second.args[3]) == one_session
    assert not wait_a.args[0].same_as(wait_b.args[0])
    assert wait_a.args[1].same_as(first.args[3])
    assert wait_b.args[1].same_as(second.args[3])


@pytest.mark.parametrize("submit", [False, True], ids=["call", "submit"])
@pytest.mark.parametrize("shared", [True, False], ids=["explicit", "independent"])
@pytest.mark.parametrize(
    "calls, relation",
    [
        (("ab",), "same"),
        (("ab", "cd"), "same"),  # Each pair shares a domain, even when the domain varies by call.
        (("ee",), "same"),  # The second argument aliases the first through forward().
        (("ac",), "different"),
        (("ae",), "different"),  # Internal and external allocations are distinct.
        (("ea",), "different"),
        (("ab", "ac"), "different"),
        (("ac", "ab"), "different"),
        (("ab", "ae"), "different"),
        (("ef",), "unknown"),
        (("ab", "ef"), "unknown"),
        (("ef", "ac"), "different"),  # A proven mismatch takes precedence in either order.
        (("ac", "ef"), "different"),
    ],
)
def test_workspace_proof_across_callers(calls, relation, shared, submit, capfd):
    """All three consumers must agree, even through a returned window and a view."""
    previous = pypto.get_log_level()
    try:
        pypto.set_log_level(pypto.LogLevel.WARN)
        # Check materialization, verification and context binding independently.
        with passes.PassContext([], passes.VerificationLevel.NONE):
            program = _lowered(_workspace_program(calls, submit, shared))
        warnings = capfd.readouterr().err.count("cannot determine")
        diagnostics = passes.PropertyVerifierRegistry.verify(_properties(), program)
        if shared and relation == "different":
            (diagnostic,) = diagnostics
            assert "writes a remote destination" in diagnostic.message
            assert "created at" in diagnostic.message
            assert diagnostic.span.begin_line > 0
            assert "different URMA domains" in diagnostic.message
            with pytest.raises(ValueError, match="different URMA domains"):
                passes.materialize_dist_tensor_ctx()(program)
        else:
            assert not diagnostics
            passes.materialize_dist_tensor_ctx()(program)
            if len(calls) == 1 or relation == "same":
                _check_workspace_transfers(program, one_session=shared or relation == "same")
        assert warnings == (1 if relation == "unknown" else 0)
        assert "cannot determine" not in capfd.readouterr().err
    finally:
        pypto.set_log_level(previous)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("submit", [False, True], ids=["call", "submit"])
def test_workspace_layout_follows_dispatch(submit, ascend_backend, default_pass_manager):
    """The same CHIP dispatcher needs two kernel layouts. The third call reuses the second."""
    program = default_pass_manager.run_passes(_workspace_program(("ac", "bi", "dh"), submit))
    chips = [call.op.name for call in _calls_in(program, "host_orch") if isinstance(call.op, ir.GlobalVar)]
    assert len(chips) == 3 and chips[0] != chips[1] == chips[2]
    for chip, shared in zip(chips, (False, True, True), strict=True):
        forward, kernel = [call for call in _calls_in(program, chip) if isinstance(call.op, ir.GlobalVar)]
        assert forward.op.name == "forward"
        assert isinstance(kernel, ir.Submit) == submit
        if isinstance(kernel, ir.Submit):
            assert len(kernel.deps) == 1
        _check_workspace_transfers(program, shared, kernel.op.name, lowered=True)
        func = program.get_function(kernel.op.name)
        assert func is not None
        mlir = codegen.PTOCodegen().generate(ir.Program([func], func.name, program.span))
        assert mlir.count("pto.comm.build_urma_session") == (1 if shared else 2)
        assert mlir.count("func.call @pypto_urma_wait_event") == 2


@pytest.mark.parametrize("submit", [False, True], ids=["call", "submit"])
@pytest.mark.parametrize(
    "calls, reuse",
    [
        (("efe",), True),
        (("acb", "efe"), True),
        (("efe", "acb"), True),
        (("efg",), False),
    ],
    ids=["external-alias", "internal-first", "external-first", "unproven"],
)
def test_workspace_nonadjacent_sessions(calls, reuse, submit):
    """Reuse a proven alias across another constructor, including in a shared kernel body."""
    transfers = """
        tail = pl.tensor.view(third, [16], offsets=[16])
        s1 = pld.system.make_session(pld.get_comm_ctx(first))
        _, e1 = pld.tensor.put_async_event(left, 1, src, session=s1)
        s2 = pld.system.make_session(pld.get_comm_ctx(second))
        _, e2 = pld.tensor.put_async_event(right, 1, src, session=s2)
        s3 = pld.system.make_session(pld.get_comm_ctx(third))
        _, e3 = pld.tensor.put_async_event(tail, 1, src, session=s3)
        pld.system.wait_event(e1)
        pld.system.wait_event(e2)
        pld.system.wait_event(e3)
    """
    program = _lowered(_workspace_program(calls, submit, transfers=transfers))
    assert not passes.PropertyVerifierRegistry.verify(_properties(), program)
    assert [f.name for f in program.functions.values() if f.name.startswith("kernel")] == ["kernel"]
    ops = _calls_in(program, "kernel")
    sessions = [op for op in ops if op.op.name == ir.get_op("pld.system.make_session").name]
    posts = [op for op in ops if op.op.name == ir.get_op("pld.tensor.put_async_event").name]
    waits = [op for op in ops if op.op.name == ir.get_op("pld.system.wait_event").name]
    assert len(sessions) == (2 if reuse else 3)
    assert len(posts) == len(waits) == 3
    first, middle, last = (post.args[3] for post in posts)
    assert first.same_as(last) == reuse
    assert not middle.same_as(first) and not middle.same_as(last)
    for post, wait in zip(posts, waits, strict=True):
        assert wait.args[1].same_as(post.args[3])
    passes.materialize_dist_tensor_ctx()(program)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("submit", [False, True], ids=["call", "submit"])
@pytest.mark.parametrize("shared", [False, True], ids=["merged", "explicit"])
def test_workspace_preserves_shared_session_config(
    ascend_backend, default_pass_manager, submit, shared, capfd
):
    """Two windows share a deferred prefix and a covering Final. Only a merge warns."""
    transfers = f"""
        s = pld.system.make_session(pld.get_comm_ctx(left))
        {"" if shared else "t = pld.system.make_session(pld.get_comm_ctx(right))"}
        s.set_config(
            cqe_policy=pld.UrmaCqePolicy.NoCqe, submit_mode=pld.AsyncSubmitMode.Defer, batch_size=2
        )
        pld.tensor.put_async_event(left, 1, src, session=s)
        {"s" if shared else "t"}.set_config(
            cqe_policy=pld.UrmaCqePolicy.Final, submit_mode=pld.AsyncSubmitMode.DeferAndSubmit
        )
        _b, done = pld.tensor.put_async_event(right, 1, src, session={"s" if shared else "t"})
        pld.system.wait_event(done)
    """
    program = default_pass_manager.run_passes(_workspace_program(("ab",), submit, transfers=transfers))
    assert capfd.readouterr().err.count("merging configured URMA sessions") == (0 if shared else 1)
    calls = _calls_in(program, "kernel")
    assert sum(c.op.name == ir.get_op("pld.system.make_session").name for c in calls) == 1
    setter = ir.get_op("pld.system.set_session_config").name
    post = ir.get_op("pld.tile.put_async").name
    wait = ir.get_op("pld.system.wait_event").name
    ops = [c for c in calls if c.op.name in (setter, post, wait)]
    assert [c.op.name for c in ops] == [setter, post, setter, post, wait]
    first, prefix, last, final, done = ops
    views = [c for c in calls if c.op.name == ir.get_op("pld.system.session_view").name]
    assert len(views) == (0 if shared else 2)
    if views:
        assert views[0].args[0].same_as(views[1].args[0])
    assert prefix.args[3].same_as(final.args[3]) == shared
    assert first.args[0].same_as(prefix.args[3])
    assert last.args[0].same_as(final.args[3]) and done.args[1].same_as(final.args[3])
    assert first.kwargs["cqe_policy"] == int(pld.UrmaCqePolicy.NoCqe)
    assert first.kwargs["submit_mode"] == int(pld.AsyncSubmitMode.Defer)
    assert first.kwargs["batch_size"] == 2
    assert last.kwargs["cqe_policy"] == int(pld.UrmaCqePolicy.Final)
    assert last.kwargs["submit_mode"] == int(pld.AsyncSubmitMode.DeferAndSubmit)


@pytest.mark.parametrize("calls", [("ac",), ("ef",)], ids=["different", "unknown"])
def test_workspace_configured_sessions_still_need_proven_equivalence(calls, capfd):
    """A configuration warning is specific to a merge that actually happened."""
    transfers = """
        s = pld.system.make_session(pld.get_comm_ctx(left))
        t = pld.system.make_session(pld.get_comm_ctx(right))
        s.set_config()
        _, a = pld.tensor.put_async_event(left, 1, src, session=s)
        _, b = pld.tensor.put_async_event(right, 1, src, session=t)
        pld.system.wait_event(a)
        pld.system.wait_event(b)
    """
    program = _lowered(_workspace_program(calls, False, transfers=transfers))
    _check_workspace_transfers(program, one_session=False)
    assert "merging configured URMA sessions" not in capfd.readouterr().err


def test_workspace_configured_session_reuses_owner_across_iterations(capfd):
    """A reset through a loop-local alias keeps the pre-loop queue owner."""
    transfers = """
        outer = pld.system.make_session(pld.get_comm_ctx(left))
        _, a = pld.tensor.put_async_event(left, 1, src, session=outer)
        pld.system.wait_event(a)
        for i in pl.range(2):
            current = pld.system.make_session(pld.get_comm_ctx(right))
            _, b = pld.tensor.put_async_event(right, 1, src, session=current)
            pld.system.wait_event(b)
            configured = pld.system.make_session(pld.get_comm_ctx(left))
            alias = configured
            alias.set_config()
            _, c = pld.tensor.put_async_event(left, 1, src, session=configured)
            pld.system.wait_event(c)
        after = pld.system.make_session(pld.get_comm_ctx(right))
        _, d = pld.tensor.put_async_event(right, 1, src, session=after)
        pld.system.wait_event(d)
    """
    program = _lowered(_workspace_program(("ab",), False, transfers=transfers))
    calls = _calls_in(program, "kernel")
    assert sum(c.op.name == ir.get_op("pld.system.make_session").name for c in calls) == 1
    posts = [c for c in calls if c.op.name == ir.get_op("pld.tensor.put_async_event").name]
    views = [c for c in calls if c.op.name == ir.get_op("pld.system.session_view").name]
    assert len(views) == 2 and views[0].args[0].same_as(views[1].args[0])
    first, before_reset, configured, after_loop = posts
    assert first.args[3].same_as(before_reset.args[3]) and first.args[3].same_as(after_loop.args[3])
    assert not first.args[3].same_as(configured.args[3])
    assert capfd.readouterr().err.count("merging configured URMA sessions") == 1
    assert not passes.PropertyVerifierRegistry.verify(_properties(), program)
    ir.assert_structural_equal(program, passes.materialize_async_sessions()(program))
    assert "merging configured URMA sessions" not in capfd.readouterr().err


@pytest.mark.parametrize("calls", [("ab",), ("ef",)], ids=["internal", "external"])
def test_workspace_get_uses_remote_source(calls):
    transfers = """
        s = pld.system.make_session(pld.get_comm_ctx(first))
        dst, received = pld.tensor.get_async_event(src, 1, right, session=s)
        pld.system.wait_event(received)
    """
    program = _lowered(_workspace_program(calls, False, transfers=transfers))
    assert not passes.PropertyVerifierRegistry.verify(_properties(), program)
    passes.materialize_dist_tensor_ctx()(program)
    with pytest.raises(pypto.Error, match="different URMA domains"):
        _lowered(_workspace_program(("ae",), False, transfers=transfers))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
