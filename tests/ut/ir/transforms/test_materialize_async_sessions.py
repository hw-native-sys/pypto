# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: F722, F821

"""Tests for safe, same-region ``make_session`` reuse."""

import pypto
import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto.pypto_core import ir, passes


class _StripCompletionMode(ir.IRMutator):
    """Drop the stamped completion mode, so a merge assertion can be structural.

    The pass does two orthogonal things to a body that issues transfers: it merges
    equal-keyed sessions, and it stamps each submission with the completion mode its
    backend emitter dispatches on. A reuse test is about the first. Removing the attribute
    lets the assertion stay ``ir.assert_structural_equal`` over whole programs, as
    ``testing-and-examples.md`` requires, instead of comparing printed spelling -- which
    would make these tests hostage to the printer's line-wrapping.

    Only the one attribute is dropped: ``kwargs`` carry the submission controls the
    carve-out keys on, and the other attrs and the result type are rebuilt unchanged.
    """

    def visit_call(self, op: ir.Call) -> ir.Expr:
        call = super().visit_call(op)
        if not isinstance(call, ir.Call) or "completion_mode" not in call.attrs:
            return call
        attrs = {key: value for key, value in call.attrs.items() if key != "completion_mode"}
        return ir.Call(call.op, list(call.args), dict(call.kwargs), attrs, call.type, call.span)


def _unstamped(program: ir.Program) -> ir.Program:
    """`program` with every stamped completion mode removed."""
    return _StripCompletionMode().visit_program(program)


def test_reuses_same_context_session_in_a_straight_line_region():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, window: pld.DistributedTensor[[16], pl.FP32]):
            ctx = pld.system.get_comm_ctx(window)
            _first = pld.system.make_session(ctx)
            _second = pld.system.make_session(ctx)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, window: pld.DistributedTensor[[16], pl.FP32]):
            ctx = pld.system.get_comm_ctx(window)
            _first = pld.system.make_session(ctx)

    after = passes.materialize_async_sessions()(passes.convert_to_ssa()(Before))
    ir.assert_structural_equal(after, Expected)
    # A second run is a no-op, including the pass's produced-property plumbing.
    ir.assert_structural_equal(passes.materialize_async_sessions()(after), after)


def test_explicit_rdma_sessions_keep_their_scratch_and_construction_sites():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, window: pld.DistributedTensor[[1, 64], pl.FP32]):
            ctx = pld.system.get_comm_ctx(window)
            first = pl.tile.create([1, 512], pl.UINT8, target_memory=pl.Mem.Vec)
            second = pl.tile.create([1, 512], pl.UINT8, target_memory=pl.Mem.Vec)
            _a = pld.system.make_session(ctx, first, engine=pld.CommEngine.RDMA)
            _b = pld.system.make_session(ctx, second, engine=pld.CommEngine.RDMA)
            _c = pld.system.make_session(ctx, first, engine=pld.CommEngine.RDMA)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, window: pld.DistributedTensor[[1, 64], pl.FP32]):
            ctx = pld.system.get_comm_ctx(window)
            first = pl.tile.create([1, 512], pl.UINT8, target_memory=pl.Mem.Vec)
            second = pl.tile.create([1, 512], pl.UINT8, target_memory=pl.Mem.Vec)
            _a = pld.system.make_session(ctx, first, engine=pld.CommEngine.RDMA)
            _b = pld.system.make_session(ctx, second, engine=pld.CommEngine.RDMA)
            _c = pld.system.make_session(ctx, first, engine=pld.CommEngine.RDMA)

    after = passes.materialize_async_sessions()(passes.convert_to_ssa()(Before))
    ir.assert_structural_equal(after, Expected)


@pytest.mark.parametrize(
    "scratch",
    [
        "alias",
        "pl.tile.slice(buf, [1, 512], [0, 0])",
        "pl.tile.extract(buf, 0, 0, [1, 512], target_memory=pl.Mem.Vec)",
    ],
)
def test_discarded_session_requires_direct_tile_create_scratch(scratch):
    program = pl.parse_program(f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, window: pld.DistributedTensor[[1, 64], pl.FP32]):
        ctx = pld.get_comm_ctx(window)
        buf = pl.tile.create([1, 512], pl.UINT8)
        alias = buf
        pld.system.make_session(ctx, {scratch}, engine=pld.CommEngine.RDMA)
""")
    with passes.PassContext([], passes.VerificationLevel.NONE):
        before = _lower_prefix(program)
        with pytest.raises(ValueError, match=r"make_session scratch.*directly.*tile\.create"):
            passes.materialize_async_sessions()(before)


def test_does_not_merge_sessions_from_different_context_vars():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            left: pld.DistributedTensor[[16], pl.FP32],
            right: pld.DistributedTensor[[16], pl.FP32],
        ):
            left_ctx = pld.system.get_comm_ctx(left)
            right_ctx = pld.system.get_comm_ctx(right)
            _first = pld.system.make_session(left_ctx)
            _second = pld.system.make_session(right_ctx)

    ssa = passes.convert_to_ssa()(Before)
    after = passes.materialize_async_sessions()(ssa)
    # Two windows are two communication domains, so each session keeps its own construction and
    # the pass is the exact identity -- a stricter claim than a count, which would also pass if
    # the pass rewrote the IR some other way. This is the mirror of
    # test_merges_sessions_queried_separately_from_one_window: the key resolves each session to
    # *its own* window, so a window-origin key is not a blunt instrument that merges everything.
    ir.assert_structural_equal(after, ssa)


def test_branch_local_session_does_not_escape_to_sibling_or_after_branch():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, window: pld.DistributedTensor[[16], pl.FP32], flag: pl.Scalar[pl.BOOL]):
            ctx = pld.system.get_comm_ctx(window)
            if flag:
                _first = pld.system.make_session(ctx)
            else:
                _second = pld.system.make_session(ctx)
            _third = pld.system.make_session(ctx)

    ssa = passes.convert_to_ssa()(Before)
    after = passes.materialize_async_sessions()(ssa)
    # All three survive. Neither arm's session dominates the other arm, and
    # neither dominates the statement after the `if` -- the branch may not run.
    # Reusing an arm-local session anywhere outside that arm would read a
    # session that was never constructed on the taken path.
    ir.assert_structural_equal(after, ssa)


def test_sessions_merge_on_a_comm_ctx_carried_through_a_loop():
    """A loop-carried `CommCtx` still resolves to the window it came from.

    This is the one shape where `AsVarLike` and `As<Var>` diverge in this pass.
    `SessionOrigins::Source` (`session_origin.h`) ends in `AsVarLike(ctx)`, and
    `VarValueCollector` records three incoming values for a carry: the `init_values` operand,
    the body's yield, and the `IterArg` itself. An `As<Var>` there would classify the `IterArg`
    push as "no origin", `CommonOrigins` would poison the carried value to undetermined, and
    every session carried through a loop would silently stop resolving -- an under-merge, which
    is safe, but it would also switch off `CheckRemoteEndpointMatchesSession` for those
    transfers, because that check declines on a null origin.

    Here every incoming value is `window`'s own context, so the carry is unambiguous and the
    two constructions inside the body merge. Asserting the merge rather than the decline is
    what makes the case discriminating: a regression to `As<Var>` keeps both sessions and this
    test fails.
    """

    before = pl.parse_program("""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, window: pld.DistributedTensor[[16], pl.FP32]):
        ctx = pld.system.get_comm_ctx(window)
        for _iteration, (carried,) in pl.range(0, 2, 1, init_values=(ctx,)):
            _first = pld.system.make_session(carried)
            _second = pld.system.make_session(carried)
            _r = pl.yield_(carried)
""")

    expected = pl.parse_program("""
@pl.program
class Expected:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, window: pld.DistributedTensor[[16], pl.FP32]):
        ctx = pld.system.get_comm_ctx(window)
        for _iteration, (carried,) in pl.range(0, 2, 1, init_values=(ctx,)):
            _first = pld.system.make_session(carried)
            _r = pl.yield_(carried)
""")

    after = passes.materialize_async_sessions()(passes.convert_to_ssa()(before))
    ir.assert_structural_equal(after, passes.convert_to_ssa()(expected))


def test_outer_session_is_reused_inside_branch_and_loop():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            window: pld.DistributedTensor[[16], pl.FP32],
            flag: pl.Scalar[pl.BOOL],
        ):
            ctx = pld.system.get_comm_ctx(window)
            _outer = pld.system.make_session(ctx)
            if flag:
                # The markers are not filler, but they do not select a different
                # visitor path: a ControlFlowBody's stmts_ is a SeqStmts even for
                # one statement. They keep a sibling in each body so the drop is
                # exercised where the body survives it, leaving the single-
                # statement case -- where the body is emptied -- to
                # test_single_statement_branch_duplicate_is_removed below.
                _branch_marker = flag
                _branch = pld.system.make_session(ctx)
            for _iteration in pl.range(2):
                _loop_marker = _iteration
                _loop = pld.system.make_session(ctx)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            window: pld.DistributedTensor[[16], pl.FP32],
            flag: pl.Scalar[pl.BOOL],
        ):
            ctx = pld.system.get_comm_ctx(window)
            _outer = pld.system.make_session(ctx)
            if flag:
                _branch_marker = flag
            for _iteration in pl.range(2):
                _loop_marker = _iteration

    after = passes.materialize_async_sessions()(passes.convert_to_ssa()(Before))
    # Only `_outer` survives. It dominates both nested bodies, so both reuse it.
    # Inheriting inward is the safe direction; it is escaping outward that the
    # branch-local test above forbids. The marker statements stay put, which a
    # bare count would not have checked.
    ir.assert_structural_equal(after, passes.convert_to_ssa()(Expected))


def test_sessions_are_not_reused_across_reg_scope_boundaries():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, window: pld.DistributedTensor[[16], pl.FP32]):
            ctx = pld.system.get_comm_ctx(window)
            _outer = pld.system.make_session(ctx)
            with pl.reg_scope():
                _inner_first = pld.system.make_session(ctx)
                _inner_second = pld.system.make_session(ctx)
            _after = pld.system.make_session(ctx)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, window: pld.DistributedTensor[[16], pl.FP32]):
            ctx = pld.system.get_comm_ctx(window)
            _outer = pld.system.make_session(ctx)
            with pl.reg_scope():
                _inner_first = pld.system.make_session(ctx)

    after = passes.materialize_async_sessions()(passes.convert_to_ssa()(Before))
    # Two survive, and *which* two is the point. The scope-local pair collapses
    # into `_inner_first`; `_after` merges back into `_outer`, because leaving
    # the scope restores the anchors that were visible before it. A count of 2
    # would also have accepted the wrong pair surviving.
    ir.assert_structural_equal(after, passes.convert_to_ssa()(Expected))


def test_single_statement_branch_duplicate_is_removed():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            window: pld.DistributedTensor[[16], pl.FP32],
            flag: pl.Scalar[pl.BOOL],
        ):
            ctx = pld.system.get_comm_ctx(window)
            _outer = pld.system.make_session(ctx)
            if flag:
                _branch = pld.system.make_session(ctx)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            window: pld.DistributedTensor[[16], pl.FP32],
            flag: pl.Scalar[pl.BOOL],
        ):
            ctx = pld.system.get_comm_ctx(window)
            _outer = pld.system.make_session(ctx)
            if flag:
                pass

    after = passes.materialize_async_sessions()(passes.convert_to_ssa()(Before))
    # A branch arm is a ControlFlowBody whose stmts_ is a SeqStmts even when it
    # holds a single statement, so the dominated duplicate is reachable from the
    # SeqStmts case and removed outright — the arm is left empty. Asserting the
    # whole shape pins down that the `if` itself survives with an empty body,
    # rather than the arm or the branch being dropped altogether.
    ir.assert_structural_equal(after, passes.convert_to_ssa()(Expected))


def test_bare_scope_body_session_is_kept():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, window: pld.DistributedTensor[[16], pl.FP32]):
            ctx = pld.system.get_comm_ctx(window)
            _outer = pld.system.make_session(ctx)
            with pl.reg_scope():
                _inner = pld.system.make_session(ctx)

    ssa = passes.convert_to_ssa()(Before)
    after = passes.materialize_async_sessions()(ssa)
    # ScopeStmt::body_ is a plain StmtPtr, so a one-statement scope body is a
    # bare AssignStmt — the only shape that still reaches the AssignStmt handler
    # now that branch and loop regions are ControlFlowBody. The scope resets the
    # visible anchors, so this session is registered as the scope's own anchor
    # rather than merged into `_outer`: the pass is the exact identity here.
    ir.assert_structural_equal(after, ssa)


def test_merges_sessions_queried_separately_from_one_window():
    """Two `get_comm_ctx` queries on one window build one session.

    This case changed with the move to a window-origin key, and the change is the point.
    `flatten_call_expr` mints a fresh temporary per extracted call and does no CSE, so the two
    context expressions below reach this pass as two distinct SSA `Var`s. Keying on those
    `Var`s kept both sessions; keying on the window they were queried from collapses them, and
    on Ascend950 that is the difference between one `pto.comm.build_urma_session` and two.

    A session is peer-independent and carries no per-query state, so two sessions on one window
    are interchangeable by construction -- the old behaviour was a missed merge, not a
    conservative one.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, window: pld.DistributedTensor[[16], pl.FP32]):
            _first = pld.system.make_session(pld.system.get_comm_ctx(window))
            _second = pld.system.make_session(pld.system.get_comm_ctx(window))

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, window: pld.DistributedTensor[[16], pl.FP32]):
            first_ctx = pld.system.get_comm_ctx(window)
            _first = pld.system.make_session(first_ctx)
            # The second query survives: this pass removes `make_session` calls and nothing
            # else, so the context temporary its dropped duplicate used is left where it was.
            # Removing a now-unused pure call is DCE's job, not this pass's.
            _second_ctx = pld.system.get_comm_ctx(window)

    flattened = passes.flatten_call_expr()(passes.convert_to_ssa()(Before))
    after = passes.materialize_async_sessions()(flattened)
    ir.assert_structural_equal(after, passes.convert_to_ssa()(Expected))


def test_does_not_merge_a_session_whose_window_origin_is_ambiguous():
    """A context reaching one `Var` from two windows has no single origin, so nothing merges.

    `CommonOrigins` returns no origin when two windows reach a value on different paths. The
    pass must read that as "decline", never as "they match": merging here would hand one
    session to transfers addressing two different communication domains.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            window: pld.DistributedTensor[[16], pl.FP32],
            other: pld.DistributedTensor[[16], pl.FP32],
            flag: pl.Scalar[pl.INT32],
        ):
            ctx = pld.system.get_comm_ctx(window)
            if flag > 0:
                ctx = pld.system.get_comm_ctx(other)
            _first = pld.system.make_session(ctx)
            _second = pld.system.make_session(ctx)

    flattened = passes.flatten_call_expr()(passes.convert_to_ssa()(Before))
    after = passes.materialize_async_sessions()(flattened)
    ir.assert_structural_equal(after, flattened)


def test_merges_sessions_whose_consumers_carry_no_submission_controls():
    """The ordinary case is unaffected by the controlled-session carve-out."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, dst: pl.Tensor[[32], pl.FP32], src: pld.DistributedTensor[[32], pl.FP32]):
            ctx = pld.system.get_comm_ctx(src)
            first = pld.system.make_session(ctx)
            second = pld.system.make_session(ctx)
            after, e1 = pld.tensor.get_async_event(dst, 1, src, first)
            pld.system.wait_event(e1)
            _later, e2 = pld.tensor.get_async_event(after, 1, src, second)
            pld.system.wait_event(e2)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, dst: pl.Tensor[[32], pl.FP32], src: pld.DistributedTensor[[32], pl.FP32]):
            ctx = pld.system.get_comm_ctx(src)
            first = pld.system.make_session(ctx)
            after, e1 = pld.tensor.get_async_event(dst, 1, src, first)
            pld.system.wait_event(e1)
            _later, e2 = pld.tensor.get_async_event(after, 1, src, first)
            pld.system.wait_event(e2)

    after = passes.materialize_async_sessions()(passes.convert_to_ssa()(Before))
    # Expected is already in the merged shape, so running the pass over it only adds the
    # same completion-mode stamp -- which keeps this an assertion about merging, not a
    # restatement of it.
    expected = passes.materialize_async_sessions()(passes.convert_to_ssa()(Expected))
    ir.assert_structural_equal(after, expected)


def test_does_not_merge_a_session_read_by_a_controlled_transfer():
    """A deferred-submission batch count accumulates in the mutable session object.

    PTO codegen binds the session to the adapter as ``pto::comm::AsyncSession&``, so
    collapsing two sessions would join their accumulators and could move a publication
    boundary. The controls are an attribute of the *consumer*, which this pass otherwise
    never inspects, so it declines to merge any session a controlled transfer reads
    rather than model their semantics. Declining is always correct.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, dst: pl.Tensor[[32], pl.FP32], src: pld.DistributedTensor[[32], pl.FP32]):
            ctx = pld.system.get_comm_ctx(src)
            first = pld.system.make_session(ctx)
            second = pld.system.make_session(ctx)
            after, e1 = pld.tensor.get_async_event(
                dst,
                1,
                src,
                first,
                submit_mode=pld.AsyncSubmitMode.Defer,
                batch_size=4,
            )
            # Controls force the native path, so the event must take wait_event.
            pld.system.wait_event(e1, first)
            _later, e2 = pld.tensor.get_async_event(after, 1, src, second)
            pld.system.wait_event(e2, second)

    ssa = passes.convert_to_ssa()(Before)
    after = passes.materialize_async_sessions()(ssa)
    # `first` is excluded from keying, so it never becomes an anchor; `second` has no
    # earlier anchor to merge into. Both constructions survive unmerged.
    ir.assert_structural_equal(_unstamped(after), _unstamped(ssa))


def test_does_not_merge_a_session_read_by_a_controlled_put_transfer():
    """The controlled-session carve-out covers PUT and GET identically."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, dst: pld.DistributedTensor[[32], pl.FP32], src: pl.Tensor[[32], pl.FP32]):
            ctx = pld.system.get_comm_ctx(dst)
            first = pld.system.make_session(ctx)
            second = pld.system.make_session(ctx)
            after, e1 = pld.tensor.put_async_event(
                dst,
                1,
                src,
                first,
                submit_mode=pld.AsyncSubmitMode.Defer,
                batch_size=4,
            )
            pld.system.wait_event(e1, first)
            _later, e2 = pld.tensor.put_async_event(after, 1, src, second)
            pld.system.wait_event(e2, second)

    ssa = passes.convert_to_ssa()(Before)
    after = passes.materialize_async_sessions()(ssa)
    ir.assert_structural_equal(_unstamped(after), _unstamped(ssa))


def test_does_not_merge_a_session_whose_transfer_sets_only_a_cqe_policy():
    """``cqe_policy`` alone marks a session controlled, so it is excluded from merging.

    This is a policy assertion on the IR, not a claim about run time. The exclusion is
    conservative: ``pypto_urma_gather_put`` calls ``pypto_urma_set_deferred_defaults``
    before every deferred submission, which resets ``cqePolicy``, ``submitMode`` and
    ``batchSize``, so merging this pair would in fact still run correctly -- measured on
    two cards. What that reset leaves alone is the pending-batch counter
    ``rt.urma.batchWqeCount``, which ``can_submit`` also requires to be zero, and that is
    the residue a merge could carry across.

    What this pins is the predicate: "carries any explicit control", read from the
    operator registry, which is the same test the async-handle verifier applies to force
    ``wait_event``. A hand-picked subset would drift from it and would miss this case.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, dst: pl.Tensor[[32], pl.FP32], src: pld.DistributedTensor[[32], pl.FP32]):
            ctx = pld.system.get_comm_ctx(src)
            first = pld.system.make_session(ctx)
            second = pld.system.make_session(ctx)
            # A NoCqe submission publishes no completion, so it is deliberately left
            # unconsumed and the verifier does not expect a wait for it.
            _a, _unconsumed = pld.tensor.get_async_event(
                dst, 1, src, first, cqe_policy=pld.UrmaCqePolicy.NoCqe
            )
            _b, e = pld.tensor.get_async_event(dst, 1, src, second)
            pld.system.wait_event(e, second)

    ssa = passes.convert_to_ssa()(Before)
    after = passes.materialize_async_sessions()(ssa)
    ir.assert_structural_equal(_unstamped(after), _unstamped(ssa))


def test_does_not_merge_a_controlled_session_reached_through_an_alias():
    """The exclusion must follow aliases, because the key it guards is the constructor.

    A session operand is often not the construction's own result: inlining a helper that
    returns `make_session` splices `s = s_inline`, and a plain `alias = s` survives
    ConvertToSSA and Simplify. Excluding only the operand would leave the constructor
    keyed, and the controlled session would be merged anyway.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, dst: pl.Tensor[[32], pl.FP32], src: pld.DistributedTensor[[32], pl.FP32]):
            ctx = pld.system.get_comm_ctx(src)
            first = pld.system.make_session(ctx)
            second = pld.system.make_session(ctx)
            alias = first
            after, e1 = pld.tensor.get_async_event(
                dst,
                1,
                src,
                alias,
                submit_mode=pld.AsyncSubmitMode.Defer,
                batch_size=4,
            )
            pld.system.wait_event(e1, alias)
            _later, e2 = pld.tensor.get_async_event(after, 1, src, second)
            pld.system.wait_event(e2, second)

    ssa = passes.convert_to_ssa()(Before)
    after = passes.materialize_async_sessions()(ssa)
    ir.assert_structural_equal(_unstamped(after), _unstamped(ssa))


def _lower(program: ir.Program) -> ir.Program:
    """Run the pass where the Ascend pipeline runs it, with the prefix it depends on.

    `flatten_call_expr` is the pass that owns argument extraction: it binds every nested
    call, including an inline `make_session(...)` operand, to a temporary. That is why
    MaterializeAsyncSessions declares `NoNestedCalls` as a prerequisite instead of binding
    such operands itself, and why a standalone test that starts from nested DSL text has to
    run it too. `materialize_comm_domain_scopes` then produces the two remaining required
    properties (CommDomainScopesMaterialized and AsyncHandleProvenance).

    The order matches production (`pass_manager.py`: convert_to_ssa ... flatten_call_expr,
    then the backend lowering passes).
    """
    return passes.materialize_async_sessions()(_lower_prefix(program))


def _lower_prefix(program: ir.Program) -> ir.Program:
    """Everything `_lower` runs *before* the pass under test.

    An oracle written in the post-pass shape goes through this rather than `_lower`: running
    the pass on the `Expected` side too would make any wrong-but-idempotent behaviour agree
    with itself and the comparison would hold regardless.
    """
    program = passes.convert_to_ssa()(program)
    program = passes.flatten_call_expr()(program)
    return passes.materialize_comm_domain_scopes()(program)


def test_inline_session_is_named_and_then_merged():
    """An inline construction is bound, and is then an ordinary merge candidate.

    This case moved here from MaterializeDistTensorCtx with the binding itself, and its
    expectation changed with the move: it used to assert that *two* sessions survive. That
    only held because the binding happened two passes after merging, so a session that was
    inline could never be a merge candidate. It is one session here, and that is what the
    Ascend pipeline already produces -- FlattenCallExpr binds the operand long before either
    pass runs, so both spellings reach the merge as named sessions and collapse.

    The binding still has to happen: a session is mutable state shared by reference, so a
    completion can only name the session its transfer was issued on if that session has a
    name. AsyncSessionsMaterialized, which this pass produces, rejects an operand that is not
    a Var for exactly that reason.
    """

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, dst: pl.Tensor[[32], pl.FP32], src: pld.DistributedTensor[[32], pl.FP32]):
            ctx = pld.system.get_comm_ctx(src)
            session = pld.system.make_session(ctx)
            first = pld.tensor.get_async_event(dst, 1, src, session)
            second = pld.tensor.get_async_event(dst, 1, src, pld.system.make_session(ctx))
            pair_alias = first
            event = pair_alias[1]
            alias = event
            pld.system.wait_event(second[1])
            pld.system.wait_event(alias)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, dst: pl.Tensor[[32], pl.FP32], src: pld.DistributedTensor[[32], pl.FP32]):
            ctx = pld.system.get_comm_ctx(src)
            # One construction serves both transfers: the inline one was named, keyed, and
            # found equal to this. Structural equality alpha-renames bound Vars
            # consistently, so a single `session` here cannot match two distinct sessions
            # in the output -- the sharing is asserted, not just the count.
            session = pld.system.make_session(ctx)
            first = pld.tensor.get_async_event(dst, 1, src, session)
            second = pld.tensor.get_async_event(dst, 1, src, session)
            pair_alias = first
            event = pair_alias[1]
            alias = event
            # Each wait now names the session its own transfer was submitted on.
            pld.system.wait_event(second[1], session)
            pld.system.wait_event(alias, session)

    # `Expected` is already written in the fully lowered shape -- two-operand waits included --
    # so it only needs the prefix. The pass runs on the left side alone, which is what keeps
    # this an assertion about the pass rather than a restatement of it.
    ir.assert_structural_equal(_unstamped(_lower(P)), _unstamped(_lower_prefix(Expected)))


def test_a_wait_on_the_wrong_same_key_session_is_reported_before_the_merge():
    """The reviewer's exact scenario: `s1` and `s2` share a reuse key.

    A GET submitted on `s1` followed by `wait_event(e, s2)` must still be reported even though
    the two sessions are interchangeable and would collapse. `AsyncHandleProvenance` owns that
    pairing check and is produced one pipeline slot earlier, by `MaterializeCommDomainScopes`,
    so it fires before this pass can rewrite `s2` to `s1` and erase the mismatch.

    Without this test the ordering argument rests on a comment: reordering the two passes, or
    moving the pairing check after deduplication, would silently delete the diagnostic and
    every other test here would still pass. Both sessions are built from the *same* window on
    purpose -- two different windows would give two different keys and prove nothing.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, dst: pl.Tensor[[32], pl.FP32], src: pld.DistributedTensor[[32], pl.FP32]):
            ctx = pld.system.get_comm_ctx(src)
            first = pld.system.make_session(ctx)
            second = pld.system.make_session(ctx)
            _a, event = pld.tensor.get_async_event(dst, 1, src, first)
            pld.system.wait_event(event, second)

    with pytest.raises(pypto.Error, match="same session that submitted the transfer"):
        _lower(Before)


@pytest.mark.parametrize("direction", ["put", "get"])
def test_tensor_wait_checks_ownership_before_deduplication(direction):
    # Distinct handles on the same window would otherwise collapse and hide the error.
    dst, src = ("window", "local") if direction == "put" else ("local", "window")
    program = pl.parse_program(f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, local: pl.Tensor[[32], pl.FP32], window: pld.DistributedTensor[[32], pl.FP32]):
        ctx = pld.get_comm_ctx(window)
        first = pld.system.make_session(ctx)
        second = pld.system.make_session(ctx)
        _, event = pld.tensor.{direction}_async_event({dst}, 1, {src}, session=first)
        pld.system.wait_event(event, second)
""")
    with pytest.raises(pypto.Error, match="same session that submitted the transfer"):
        _lower(program)


def test_tensor_wait_infers_submitting_session():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, dst: pl.Tensor[[32], pl.FP32], src: pld.DistributedTensor[[32], pl.FP32]):
            session = pld.system.make_session(pld.get_comm_ctx(src))
            _, event = pld.tensor.get_async_event(dst, 1, src, session=session)
            pld.system.wait_event(event)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, dst: pl.Tensor[[32], pl.FP32], src: pld.DistributedTensor[[32], pl.FP32]):
            session = pld.system.make_session(pld.get_comm_ctx(src))
            _, event = pld.tensor.get_async_event(dst, 1, src, session=session)
            pld.system.wait_event(event, session)

    ir.assert_structural_equal(_unstamped(_lower(Before)), _unstamped(_lower_prefix(Expected)))


@pytest.mark.parametrize("completion", ["wait_event", "defer_wait_event"])
def test_rejects_wrong_session_alias_without_optional_verification(completion):
    # With automatic property checks disabled, the materializer is the last
    # place that can still distinguish these two same-window constructors.
    program = pl.parse_program(f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, window: pld.DistributedTensor[[32], pl.FP32], src: pl.Tensor[[32], pl.FP32]):
        ctx = pld.get_comm_ctx(window)
        first = pld.system.make_session(ctx)
        second = pld.system.make_session(ctx)
        alias = second
        _, event = pld.tensor.put_async_event(window, 1, src, session=first)
        pending = event
        pld.system.{completion}(pending, alias)
""")
    with passes.PassContext([], passes.VerificationLevel.NONE):
        before = _lower_prefix(program)
        with pytest.raises(ValueError, match="same session that submitted the transfer") as exc:
            passes.materialize_async_sessions()(before)
    # The completion names an alias. Both original constructors should be identifiable.
    assert "first" in str(exc.value) and "second" in str(exc.value)
    assert str(exc.value).count("created at") == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
