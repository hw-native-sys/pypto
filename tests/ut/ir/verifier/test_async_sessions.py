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

import pypto
import pypto.language as pl
import pypto.language.distributed as pld
import pytest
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
            _a, _unconsumed = pld.tensor.get_async_event(
                dst, 1, src, session, cqe_policy=pld.UrmaCqePolicy.NoCqe
            )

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
            pld.tensor.get_async_event(dst, 1, src, session, cqe_policy=pld.UrmaCqePolicy.NoCqe)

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


def _workspace_program(calls: tuple[str, ...], submit: bool, shared: bool) -> ir.Program:
    """Two allocations per source. The external window has no local workspace binding."""
    host = []
    for name in sorted(set("".join(calls)) - {"e"}):
        source = "device" if name in "ab" else "host"
        host.append(f'buf_{name} = pld.alloc_window_buffer(128, memory_source="{source}")')
        host.append(f"{name} = pld.window(buf_{name}, [32], dtype=pl.FP32)")
    for first, second in calls:
        host.append(f"self.chip({first}, {second}, src, worker=0)")
    dispatches = "\n        ".join(host)
    launch = (
        """with pl.manual_scope():
            returned, tid = pl.submit(self.forward, y)
            _done = pl.submit(self.kernel, x, returned, src, deps=[tid])"""
        if submit
        else """returned = self.forward(y)
        self.kernel(x, returned, src)"""
    )
    return pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def forward(self, window: pl.InOut[pld.DistributedTensor[[32], pl.FP32]]
                ) -> pld.DistributedTensor[[32], pl.FP32]:
        return window

    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, first: pld.DistributedTensor[[32], pl.FP32],
               second: pld.DistributedTensor[[32], pl.FP32], src: pl.Tensor[[16], pl.FP32]):
        left = pl.tensor.view(first, [16], offsets=[0])
        right = pl.tensor.view(second, [16], offsets=[16])
        s = pld.system.make_session(pld.get_comm_ctx(first))
        _a, event = pld.tensor.put_async_event(left, 1, src, session=s)
        pld.system.wait_event(event)
        t = {"s" if shared else "pld.system.make_session(pld.get_comm_ctx(second))"}
        _b, event = pld.tensor.put_async_event(right, 1, src, session=t)
        pld.system.wait_event(event)

    @pl.function(type=pl.FunctionType.Orchestration)
    def chip(self, x: pld.DistributedTensor[[32], pl.FP32],
             y: pl.InOut[pld.DistributedTensor[[32], pl.FP32]], src: pl.Tensor[[16], pl.FP32]):
        {launch}

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host_orch(self, src: pl.Tensor[[16], pl.FP32], e: pld.DistributedTensor[[32], pl.FP32]):
        {dispatches}
""")


@pytest.mark.parametrize("submit", [False, True], ids=["call", "submit"])
@pytest.mark.parametrize(
    "calls, proven",
    [
        (("ab",), True),
        (("ac",), False),
        (("ab", "cd"), True),  # Different domains per call, one workspace within each pair.
        (("ab", "ac"), False),
        (("ac", "ab"), False),  # A later match cannot undo a split.
        (("ab", "ae"), False),  # A missing binding must participate in the intersection.
        (("ee",), False),  # Two unknowns cannot establish a workspace.
    ],
)
def test_workspace_proof_across_callers(calls, proven, submit, capfd):
    """All three consumers must agree, even through a returned window and a view."""
    previous = pypto.get_log_level()
    try:
        pypto.set_log_level(pypto.LogLevel.DEBUG)
        # Inspect both consumers independently, before post-verification can raise.
        with passes.PassContext([], passes.VerificationLevel.NONE):
            program = _lowered(_workspace_program(calls, submit, shared=True))
    finally:
        pypto.set_log_level(previous)
    trace = capfd.readouterr().err
    groups = [
        int(line.split()[-1])
        for line in trace.splitlines()
        if "MaterializeAsyncSessions: kernel." in line and "URMA workspace class" in line
    ]
    assert len(groups) == 2
    assert (groups[0] != 0 and groups[0] == groups[1]) == proven

    # Even a positive proof does not yet authorize sharing. Both checks
    # retain the construction site and the conflicting transfer's span.
    reason = "share a proven URMA workspace" if proven else "not proven across all callers"
    (diagnostic,) = passes.PropertyVerifierRegistry.verify(_properties(), program)
    assert "writes a remote destination" in diagnostic.message
    assert "created at" in diagnostic.message
    assert diagnostic.span.begin_line > 0
    assert reason in diagnostic.message
    with pytest.raises(ValueError, match=reason):
        passes.materialize_dist_tensor_ctx()(program)

    # A legal pair of independent sessions must survive the optimizer.
    independent = _lowered(_workspace_program(calls, submit, shared=False))
    assert not passes.PropertyVerifierRegistry.verify(_properties(), independent)
    passes.materialize_dist_tensor_ctx()(independent)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
