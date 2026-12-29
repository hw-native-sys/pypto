# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: F722, F821

"""Parser tests for task-owned and explicit-event Tensor PUT and GET.

The task-owned URMA ops return ``dst`` (the result aliases argument 0) and carry a
compile-time ``engine`` kwarg. The printer restores the enum spelling
``pld.CommEngine.URMA`` so a printed program re-parses to the same IR without
losing the engine or the destination alias.
"""

from textwrap import indent

import pypto
import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import Error, passes
from pypto.language.diagnostics import InvalidOperationError
from pypto.pypto_core import ir


def _get_func(program: ir.Program, name: str) -> ir.Function:
    gvar = program.get_global_var(name)
    assert gvar is not None
    return program.functions[gvar]


def _iter_stmts(stmt: ir.Stmt):
    """Yield ``stmt`` and every nested statement (flattening ``SeqStmts``)."""
    yield stmt
    if isinstance(stmt, ir.SeqStmts):
        for s in stmt.stmts:
            yield from _iter_stmts(s)
    elif isinstance(stmt, ir.ForStmt):
        yield from _iter_stmts(stmt.body.stmts)


def _find_async_call(program: ir.Program, op_name: str) -> ir.Call:
    func = _get_func(program, "kernel")
    matches = [
        stmt.value
        for stmt in _iter_stmts(func.body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == ir.get_op(op_name).name
    ]
    assert len(matches) == 1, f"expected exactly one {op_name} call, got {len(matches)}"
    return matches[0]


def test_pld_exports_comm_engine():
    """The contract spelling ``pld.CommEngine.URMA`` resolves to the IR enum."""
    assert pld.CommEngine.URMA == ir.CommEngine.URMA
    assert not hasattr(pld.tile, "put_async")
    assert not hasattr(pld.tile, "get_async")
    assert {"put_async", "get_async", "put_async_event", "get_async_event"} <= set(pld.tensor.__all__)


def test_put_async_round_trips_engine_and_alias():
    """Printed ``put_async`` re-parses with its engine and dst alias intact."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16, 64], pl.FP16],
            src: pld.DistributedTensor[[16, 64], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            _out = pld.tensor.put_async(dst, peer=peer, src=src, engine=pld.CommEngine.URMA)

    call = _find_async_call(P, "pld.tensor.put_async")
    assert call.kwargs["engine"] == int(ir.CommEngine.URMA)
    # The result aliases dst: its type is the destination's type.
    func = _get_func(P, "kernel")
    ir.assert_structural_equal(call.type, func.params[0].type)

    printed = str(P)
    assert "pld.tensor.put_async" in printed
    assert "pld.CommEngine.URMA" in printed

    reparsed = pl.parse_program(printed)
    ir.assert_structural_equal(P, reparsed)


def test_get_async_round_trips_engine():
    """Printed ``get_async`` re-parses with its engine and dst alias intact."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16, 64], pl.FP16],
            src: pld.DistributedTensor[[16, 64], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            _out = pld.tensor.get_async(dst, peer=peer, src=src, engine=pld.CommEngine.URMA)

    call = _find_async_call(P, "pld.tensor.get_async")
    assert call.kwargs["engine"] == int(ir.CommEngine.URMA)
    func = _get_func(P, "kernel")
    ir.assert_structural_equal(call.type, func.params[0].type)

    printed = str(P)
    assert "pld.tensor.get_async" in printed
    assert "pld.CommEngine.URMA" in printed

    reparsed = pl.parse_program(printed)
    ir.assert_structural_equal(P, reparsed)


def _verify_async_handles(program: ir.Program) -> None:
    pipeline = passes.PassPipeline()
    pipeline.add_pass(passes.convert_to_ssa())
    pipeline.add_pass(passes.normalize_stmt_structure())
    pipeline.add_pass(passes.flatten_call_expr())
    pipeline.add_pass(passes.materialize_comm_domain_scopes())
    with passes.PassContext([], passes.VerificationLevel.BASIC):
        pipeline.run(program)


@pytest.mark.parametrize(
    ("op", "dst_type", "submit", "setup", "completion"),
    [
        ("pld.tensor.get_async_event", "pl.Tensor", "dst, 1, src, session=session", "src", "event"),
        (
            "pld.tensor.put_async_event",
            "pld.DistributedTensor",
            "dst, 1, src, session=session",
            "dst",
            "event",
        ),
        ("pld.tensor.get_async_event", "pl.Tensor", "dst, 1, src, session", "src", "event, session"),
        (
            "pld.tensor.put_async_event",
            "pld.DistributedTensor",
            "dst, 1, src, session",
            "dst",
            "event, session",
        ),
    ],
)
def test_async_transfer_unpacks_one_submission_and_aliases_dst(
    ascend_backend, default_pass_manager, op, dst_type, submit, setup, completion
):
    make_session = f"session = pld.system.make_session(pld.system.get_comm_ctx({setup}))"
    program = pl.parse_program(f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, src: pld.DistributedTensor[[32], pl.FP32], dst: pl.InOut[{dst_type}[[32], pl.FP32]]
    ) -> {dst_type}[[32], pl.FP32]:
        {make_session}
        out, event = {op}({submit})
        pld.system.defer_wait_event({completion})
        return out
""")
    call = _find_async_call(program, op)
    assert isinstance(call.type, ir.TupleType)
    ir.assert_structural_equal(call.type.types[0], _get_func(program, "kernel").params[1].type)
    assert isinstance(call.type.types[1], ir.AsyncEventType)
    assert ir.returned_param_indices(_get_func(program, "kernel"), program) == [1]
    assert str(program).count(f"{op}(") == 1
    _verify_async_handles(program)
    ir.assert_structural_equal(program, pl.parse_program(str(program)))
    ir.assert_structural_equal(program, ir.deserialize(ir.serialize(program)))

    kernel = _get_func(default_pass_manager.run_passes(program), "kernel")
    (out,) = [
        stmt.var
        for stmt in _iter_stmts(kernel.body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.TupleGetItemExpr)
        and stmt.value.index == 0
    ]
    dst_type = kernel.params[1].type
    assert isinstance(dst_type, ir.TensorType) and dst_type.memref is not None
    assert isinstance(out.type, ir.TensorType) and out.type.memref is dst_type.memref


@pytest.mark.parametrize(
    "op",
    ["pld.tensor.get_async_event", "pld.tensor.put_async_event"],
)
def test_async_window_result_keeps_destination_context(ascend_backend, default_pass_manager, op):
    window = "dst" if op == "pld.tensor.put_async_event" else "src"
    setup = f"session = pld.system.make_session(pld.system.get_comm_ctx({window}))"
    program = pl.parse_program(f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, dst: pld.DistributedTensor[[32], pl.FP32], src: pld.DistributedTensor[[32], pl.FP32]):
        {setup}
        out, event = {op}(dst, 1, src, session=session)
        pld.system.wait_event(event, session=session)
        result_ctx = pld.system.get_comm_ctx(out)
        next_session = pld.system.make_session(result_ctx)
        _out, sent = pld.tensor.put_async_event(out, 2, src, next_session)
        pld.system.defer_wait_event(sent)
""")
    kernel = _get_func(default_pass_manager.run_passes(program), "kernel")
    ctx = next(
        stmt
        for stmt in _iter_stmts(kernel.body)
        if isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint.startswith("result_ctx")
    )
    assert kernel.params[1].name_hint.startswith("dst")
    assert ctx.value is kernel.params[-1]  # src_ctx, followed by dst_ctx


@pytest.mark.parametrize(
    "op",
    ["pld.tensor.get_async_event", "pld.tensor.put_async_event"],
)
@pytest.mark.parametrize("stage", [1, 2])
def test_pipeline_keeps_memory_access_after_wait(ascend_backend, default_pass_manager, op, stage):
    put = op == "pld.tensor.put_async_event"
    dst, src = ("window", "local") if put else ("local", "window")
    setup = "session = pld.system.make_session(pld.system.get_comm_ctx(window))"
    # GET consumes the new destination. PUT can overwrite its source buffer after completion.
    read, write = ("sink", "local") if put else ("out", "sink")
    local_type = "pld.DistributedTensor" if put else "pl.Tensor"
    program = pl.parse_program(f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, local: {local_type}[[16, 64], pl.FP32],
               window: pld.DistributedTensor[[16, 64], pl.FP32],
               sink: pl.Tensor[[16, 64], pl.FP32]):
        {setup}
        for i in pl.pipeline(0, 4, 1, stage={stage}):
            out, event = {op}({dst}, i + 1, {src}, session=session)
            pld.system.wait_event(event, session=session)
            data = pl.tile.load({read}, [0, 0], [16, 64])
            {write} = pl.tile.store(data, [0, 0], {write})
""")
    kernel = _get_func(default_pass_manager.run_passes(program), "kernel")
    transfer = ir.get_op("pld.tile.put_async" if put else "pld.tile.get_async").name
    wait = ir.get_op("pld.system.wait_event").name
    access = ir.get_op("tile.store" if put else "tile.load").name
    ordered = []
    for stmt in _iter_stmts(kernel.body):
        if isinstance(stmt, ir.AssignStmt):
            expr = stmt.value
        elif isinstance(stmt, ir.EvalStmt):
            expr = stmt.expr
        else:
            continue
        if isinstance(expr, ir.Call) and expr.op.name in (transfer, wait, access):
            ordered.append(expr.op.name)
    assert ordered == [transfer, wait, access] * stage


# The remote window supplies the session. The local GM endpoint may be
# an ordinary device tensor or a locally readable window.
_TRANSFER_SIGNATURES = {
    "get": ("pl.Tensor[[32], pl.FP32]", "pld.DistributedTensor[[32], pl.FP32]", "src"),
    "put": ("pld.DistributedTensor[[32], pl.FP32]", "pld.DistributedTensor[[32], pl.FP32]", "dst"),
}


def _event_submission(direction: str, dst: str, peer: str, src: str) -> str:
    return f"pld.tensor.{direction}_async_event({dst}, {peer}, {src}, session=session)"


def _transfer_kernel(direction: str, body: str) -> str:
    """Render a kernel whose body is `body`, with SUBMIT bound to `direction`."""
    dst_type, src_type, window = _TRANSFER_SIGNATURES[direction]
    submit = _event_submission(direction, "dst", "peer", "src")
    body = body.replace("SUBMIT", f"_, event = {submit}")
    return f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, dst: {dst_type}, src: {src_type},
               peer: pl.Scalar[pl.INT32]):
        session = pld.system.make_session(pld.system.get_comm_ctx({window}))
{indent(body, " " * 8)}
"""


@pytest.mark.parametrize("direction", ["get", "put"])
@pytest.mark.parametrize("rows", [1, 2])
def test_event_view_ignores_only_singleton_strides(ascend_backend, default_pass_manager, direction, rows):
    dst, src = ("window", "view") if direction == "put" else ("view", "window")
    source = f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, window: pld.DistributedTensor[[{rows}, 32], pl.FP32],
               local: pl.Tensor[[{rows}, 64], pl.FP32]):
        session = pld.system.make_session(pld.get_comm_ctx(window))
        view = pl.tensor.view(local, [{rows}, 32], offsets=[0, 0])
        _, event = {_event_submission(direction, dst, "1", src)}
        pld.system.defer_wait_event(event)
"""
    if rows == 1:
        program = pl.parse_program(source)
        assert "stride=[64, 1]" in str(program)
        default_pass_manager.run_passes(program)
    else:
        with pytest.raises(InvalidOperationError, match="view is not dense"):
            pl.parse_program(source)


@pytest.mark.parametrize("direction", ["get", "put"])
@pytest.mark.parametrize("completion", ["wait_event", "defer_wait_event"])
@pytest.mark.parametrize(
    ("body", "diagnostic"),
    [
        ("SUBMIT", "exactly one"),
        ("SUBMIT\nDONE\nDONE", "unconsumed"),
        ("SUBMIT\nif peer > 0:\n    DONE", "same branch"),
        ("SUBMIT\nfor i in pl.range(peer):\n    DONE", "same branch"),
        (
            "for i in pl.range(peer):\n    SUBMIT\n    if peer > 1:\n        break\n    DONE",
            "can exit",
        ),
        (
            "for i in pl.range(peer):\n    SUBMIT\n    if peer > 1:\n        continue\n    DONE",
            "can exit",
        ),
        ("SUBMIT\nif peer > 0:\n    return\nDONE", "can exit"),
        ("for i in pl.range(peer):\n    if i > 0:\n        SUBMIT\n        DONE", None),
        (
            "SUBMIT\nfor i in pl.range(peer):\n    if i > 0:\n        break\nDONE",
            None,
        ),
    ],
)
def test_verifier_pairs_transfer_in_its_branch_and_iteration(
    ascend_backend, direction, completion, body, diagnostic
):
    """Both directions carry the event at tuple index 1, so the rule is shared.

    The pairing is a property of the submission, not of the data direction: an
    outstanding PUT owns its session slot exactly as an outstanding GET does.
    """
    body = body.replace("DONE", f"pld.system.{completion}(event)")
    program = pl.parse_program(_transfer_kernel(direction, body))
    if diagnostic is None:
        _verify_async_handles(program)
    else:
        with pytest.raises(Error, match=f"(?s)after 'MaterializeCommDomainScopes'.*{diagnostic}"):
            _verify_async_handles(program)


@pytest.mark.parametrize("direction", ["get", "put"])
@pytest.mark.parametrize(
    "policy,completion,error",
    [
        ("NoCqe", None, None),  # Final and its wait are the caller's responsibility.
        ("NoCqe", "wait_event", "NoCqe"),
        ("NoCqe", "defer_wait_event", "NoCqe"),
        ("OneCqe", "defer_wait_event", "requires wait_event"),
        ("Final", None, "exactly one"),
        ("Final", "wait_event", None),
    ],
)
def test_controlled_tensor_event_completion(ascend_backend, direction, policy, completion, error):
    dst_type, src_type, window = _TRANSFER_SIGNATURES[direction]
    done = f"pld.system.{completion}(event)" if completion else ""
    program = pl.parse_program(f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, dst: {dst_type}, src: {src_type}):
        session = pld.system.make_session(pld.system.get_comm_ctx({window}))
        session.set_config(cqe_policy=pld.UrmaCqePolicy.{policy},
                           submit_mode=pld.AsyncSubmitMode.DeferAndSubmit, batch_size=2147483647)
        _, event = pld.tensor.{direction}_async_event(dst, 1, src, session)
        {done}
""")
    ir.assert_structural_equal(program, pl.parse_program(str(program)))
    if error:
        with pytest.raises(Error, match=error):
            _verify_async_handles(program)
    else:
        _verify_async_handles(program)


@pytest.mark.parametrize("policy", ["OneCqe", "NoCqe", "Final"])
@pytest.mark.parametrize("mode", ["Immediate", "Defer", "DeferAndSubmit"])
def test_session_config_roundtrip(ascend_backend, policy, mode):
    controls = f"cqe_policy=pld.UrmaCqePolicy.{policy}, submit_mode=pld.AsyncSubmitMode.{mode}, batch_size=1"
    body = f"alias = session\nalias.set_config({controls})\nSUBMIT"
    if policy != "NoCqe":
        body += "\npld.system.wait_event(event, alias)"
    program = pl.parse_program(_transfer_kernel("get", body))
    canonical = body.replace("alias.set_config(", "pld.system.set_session_config(alias, ")
    ir.assert_structural_equal(program, pl.parse_program(_transfer_kernel("get", canonical)))
    ir.assert_structural_equal(program, pl.parse_program(str(program)))
    _verify_async_handles(program)


@pytest.mark.parametrize(
    "controls, error",
    [
        ("batch_size=-1", "batch_size"),
        ("batch_size=0", None),
        ("batch_size=2147483647", None),
        ("batch_size=2147483648", "batch_size"),
        ("batch_size=True", "batch_size"),
        ("submit_mode=pld.AsyncSubmitMode.Defer, batch_size=0", "batch_size"),
        ("submit_mode=pld.AsyncSubmitMode.DeferAndSubmit, batch_size=0", "batch_size"),
        ("cqe_policy=1", "cqe_policy"),
        ("submit_mode=1", "submit_mode"),
    ],
)
def test_session_config_controls(ascend_backend, controls, error):
    source = _transfer_kernel("put", f"session.set_config({controls})")
    if error:
        with pytest.raises((Error, ValueError, TypeError, InvalidOperationError), match=error):
            pl.parse_program(source)
    else:
        _verify_async_handles(pl.parse_program(source))


_NO_CQE = "session.set_config(cqe_policy=pld.UrmaCqePolicy.NoCqe)"
_FINAL = "session.set_config(cqe_policy=pld.UrmaCqePolicy.Final)"
_WAIT = "pld.system.wait_event(event)"
_POST = "pld.tensor.put_async_event(dst, peer, src, session=session)"


@pytest.mark.parametrize(
    "body, error",
    [
        (f"{_NO_CQE}\nSUBMIT\n{_FINAL}\n{_WAIT}", "NoCqe"),
        (f"SUBMIT\n{_NO_CQE}\n{_WAIT}", None),
        ("session.set_config()\nSUBMIT\npld.system.defer_wait_event(event)", "requires wait_event"),
        (f"{_NO_CQE}\n{_POST}\nsession.set_config()\nSUBMIT\n{_WAIT}", None),
        (f"if peer > 0:\n    {_NO_CQE}\nelse:\n    {_NO_CQE}\n{_POST}", None),
        (f"if peer > 0:\n    {_NO_CQE}\nSUBMIT\n{_WAIT}", "ambiguous URMA"),
        (f"if peer > 0:\n    session.set_config(batch_size=2)\nSUBMIT\n{_WAIT}", None),
        (
            "if peer > 0:\n    session.set_config(batch_size=2)\nSUBMIT\npld.system.defer_wait_event(event)",
            "requires wait_event",
        ),
        (f"if peer > 0:\n    {_NO_CQE}\nelse:\n    {_FINAL}\nSUBMIT\n{_WAIT}", "ambiguous URMA"),
        (f"if peer > 0:\n    {_FINAL}\nSUBMIT\n{_WAIT}", None),
        (
            "if peer > 0:\n    session.set_config(submit_mode=pld.AsyncSubmitMode.DeferAndSubmit)"
            f"\nSUBMIT\n{_WAIT}",
            None,
        ),
        (f"for i in pl.range(peer):\n    SUBMIT\n    {_WAIT}\n    {_FINAL}", None),
        (f"if peer > 0:\n    {_NO_CQE}\nsession.set_config()\nSUBMIT\n{_WAIT}", None),
        (f"for i in pl.range(peer):\n    {_NO_CQE}\nSUBMIT\n{_WAIT}", "ambiguous URMA"),
        (f"for i in pl.range(peer):\n    SUBMIT\n    {_WAIT}\n    {_NO_CQE}", "loop iterations"),
        (f"for i in pl.range(peer):\n    {_NO_CQE}\n    {_POST}", None),
        (f"{_NO_CQE}\nfor i in pl.range(peer):\n    {_POST}\n    {_NO_CQE}\n{_POST}", None),
        (f"for i in pl.range(peer):\n    SUBMIT\n    {_WAIT}\n    session.set_config()", None),
        (
            "for i in pl.range(peer):\n    SUBMIT\n    pld.system.defer_wait_event(event)"
            "\n    session.set_config()",
            "loop iterations",
        ),
        (f"SUBMIT\n{_NO_CQE}\npld.system.defer_wait_event(event)", None),
        (
            f"session.set_config(batch_size=8)\nSUBMIT\n{_WAIT}\nSUBMIT\npld.system.defer_wait_event(event)",
            "requires wait_event",
        ),
        (
            f"if peer > 0:\n    if peer > 1:\n        {_NO_CQE}\n    else:\n        {_NO_CQE}"
            f"\nSUBMIT\n{_WAIT}",
            "ambiguous URMA",
        ),
        (
            f"if peer > 0:\n    if peer > 1:\n        {_NO_CQE}\nelse:\n    SUBMIT\n    {_WAIT}",
            None,
        ),
        (
            f"for i in pl.range(peer):\n    if peer > 0:\n        SUBMIT\n        {_WAIT}\n        {_NO_CQE}",
            "loop iterations",
        ),
        (
            f"for i in pl.range(peer):\n    if peer > 0:\n        {_NO_CQE}"
            "\n        if i > 1:\n            continue\n        session.set_config()"
            f"\nSUBMIT\n{_WAIT}",
            "ambiguous URMA",
        ),
        ("unused = session.set_config()", "standalone statement"),
    ],
)
def test_session_config_provenance(ascend_backend, body, error):
    program = pl.parse_program(_transfer_kernel("put", body))
    if error:
        with pytest.raises(Error, match=error):
            _verify_async_handles(program)
    else:
        _verify_async_handles(program)


@pytest.mark.parametrize("direction", ["get", "put"])
@pytest.mark.parametrize("region", ["branch", "loop"])
@pytest.mark.parametrize("local", [True, False])
def test_wait_in_yield_belongs_to_its_region(ascend_backend, direction, region, local):
    # FlattenCallExpr normally moves a yielded call into the body. A standalone
    # provenance check must give the same answer on SSA before flattening.
    if region == "branch":
        header = "if peer > 0:"
        tail = "\nelse:\n    ok = pl.yield_(peer == 0)"
    else:
        header = "initial = peer == 0\nfor i, (prior,) in pl.range(0, peer, 1, init_values=(initial,)):"
        tail = ""
    submit = f"{header}\n    SUBMIT" if local else f"SUBMIT\n{header}"
    body = f"{submit}\n    ok = pl.yield_(pld.system.wait_event(event)){tail}"
    program = pl.parse_program(_transfer_kernel(direction, body))
    properties = passes.IRPropertySet()
    properties.insert(passes.IRProperty.AsyncHandleProvenance)
    diagnostics = passes.PropertyVerifierRegistry.verify(properties, passes.convert_to_ssa()(program))
    if local:
        assert not diagnostics
        _verify_async_handles(program)
    else:
        # Neither an untaken arm nor a zero-trip loop can retire an outer event.
        assert any("same branch" in d.message for d in diagnostics)
        with pytest.raises(Error, match="same branch"):
            _verify_async_handles(program)


@pytest.mark.parametrize("direction", ["get", "put"])
def test_verifier_rejects_completion_on_a_different_session(ascend_backend, direction):
    """RFC #3304's fourth V2 acceptance case, for the one combination the suite misses.

    test_wait_event_rejects_another_session_for_put covers PUT with wait_event and a
    distinct session; test_defer_wait_event_rejects_a_reassigned_session covers GET with
    defer_wait_event and a *reassigned* one. Neither covers defer_wait_event against a
    separately constructed session, and neither is parametrized over both directions.
    """
    dst_type, src_type, window = _TRANSFER_SIGNATURES[direction]
    program = pl.parse_program(f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, dst: {dst_type}, src: {src_type},
               peer: pl.Scalar[pl.INT32]):
        ctx = pld.system.get_comm_ctx({window})
        session = pld.system.make_session(ctx)
        other = pld.system.make_session(ctx)
        _, event = pld.tensor.{direction}_async_event(dst, peer, src, session)
        pld.system.defer_wait_event(event, other)
""")
    with pytest.raises(Error, match="(?s)after 'MaterializeCommDomainScopes'.*same session"):
        _verify_async_handles(program)


def test_tensor_get_event_reuses_session_for_dynamic_peers(ascend_backend):
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[32], pl.FP32],
            src: pld.DistributedTensor[[32], pl.FP32],
            first: pl.Scalar[pl.INT32],
            second: pl.Scalar[pl.INT32],
        ):
            ctx = pld.system.get_comm_ctx(src)
            session = pld.system.make_session(ctx, engine=pld.CommEngine.URMA)
            next_dst, e1 = pld.tensor.get_async_event(dst, first, src, session)
            _dst_after, e2 = pld.tensor.get_async_event(next_dst, second, src, session)
            pld.system.defer_wait_event(e1, session)
            pld.system.defer_wait_event(e2)

    printed = str(P)
    assert printed.count("pld.system.make_session(") == 1
    assert printed.count("pld.tensor.get_async_event(") == 2
    assert "pld.CommEngine.URMA" in printed
    _verify_async_handles(P)
    ir.assert_structural_equal(P, pl.parse_program(printed))


def test_put_and_get_share_session_across_peers_and_completion_paths(ascend_backend):
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            local: pld.DistributedTensor[[32], pl.FP32],
            window: pld.DistributedTensor[[32], pl.FP32],
            first: pl.Scalar[pl.INT32],
            second: pl.Scalar[pl.INT32],
        ):
            ctx = pld.system.get_comm_ctx(window)
            session = pld.system.make_session(ctx)
            local_after, fetched = pld.tensor.get_async_event(local, first, window, session)
            _ok = pld.system.wait_event(fetched)
            _dst_after, sent = pld.tensor.put_async_event(window, second, local_after, session)
            pld.system.defer_wait_event(sent, session)

    printed = str(P)
    assert printed.count("pld.system.make_session(") == 1
    assert ir.get_op_arg_effect("pld.tensor.put_async_event", 0) == ir.ArgEffect.ReadWrite
    assert ir.get_op_arg_effect("pld.tensor.put_async_event", 2) == ir.ArgEffect.Read
    assert ir.get_op_arg_effect("pld.tensor.put_async_event", 3) == ir.ArgEffect.ReadWrite
    _verify_async_handles(P)
    ir.assert_structural_equal(P, pl.parse_program(printed))
    ir.assert_structural_equal(P, ir.deserialize(ir.serialize(P)))


@pytest.mark.parametrize("direction", ["get", "put"])
@pytest.mark.parametrize("session_window", ["a", "b"])
def test_session_matches_remote_window_parameter(
    ascend_backend, default_pass_manager, direction, session_window
):
    # Both endpoints are windows. Only the remote one (a, through its GM view)
    # determines the session, regardless of the local endpoint b.
    dst, src = ("b", "view") if direction == "get" else ("view", "b")
    program = pl.parse_program(f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pld.DistributedTensor[[4, 8], pl.FP32], b: pld.DistributedTensor[[32], pl.FP32]):
        view = pl.tensor.view(a, [32])
        session = pld.system.make_session(pld.system.get_comm_ctx({session_window}))
        out, event = {_event_submission(direction, dst, "1", src)}
        pld.system.wait_event(event, session)
""")
    if session_window == "a":
        default_pass_manager.run_passes(program)
    else:
        # Reported by MaterializeAsyncSessions' AsyncSessionsMaterialized property, which now
        # resolves both the transfer's remote endpoint and its session back to the window they
        # came from. That is two passes earlier than the MaterializeDistTensorCtx check that
        # used to catch this ("session from the same DistributedTensor parameter"), and it is
        # phrased in windows rather than communication contexts. The program is rejected either
        # way; only the layer that reports it moved.
        expected = "remote (source|destination).*but its session was built from"
        with pytest.raises(pypto.Error, match=expected):
            default_pass_manager.run_passes(program)


def test_get_then_put_on_distinct_remote_parameters(ascend_backend, default_pass_manager):
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            a: pld.DistributedTensor[[32], pl.FP32],
            b: pld.DistributedTensor[[32], pl.FP32],
            local: pld.DistributedTensor[[32], pl.FP32],
        ):
            read_session = pld.system.make_session(pld.system.get_comm_ctx(a))
            write_session = pld.system.make_session(pld.system.get_comm_ctx(b))
            data, incoming = pld.tensor.get_async_event(local, 1, a, read_session)
            pld.system.wait_event(incoming, read_session)
            _dst, outgoing = pld.tensor.put_async_event(b, 1, data, write_session)
            pld.system.defer_wait_event(outgoing, write_session)

    lowered = default_pass_manager.run_passes(P)
    kernel = _get_func(lowered, "kernel")
    make_session = ir.get_op("pld.system.make_session").name
    scratch_by_session = {
        stmt.var: stmt.value.args[1]
        for stmt in _iter_stmts(kernel.body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == make_session
    }
    assert len(scratch_by_session) == 2
    get = _find_async_call(lowered, "pld.tile.get_async")
    put = _find_async_call(lowered, "pld.tile.put_async")
    assert get.args[4] is not put.args[4]
    for transfer in (get, put):
        session, scratch = transfer.args[3:]
        assert isinstance(session, ir.Var)
        assert scratch_by_session[session] is scratch


@pytest.mark.parametrize("backedge_window", ["a", "b"])
def test_session_context_through_loop_and_branch(ascend_backend, default_pass_manager, backedge_window):
    program = pl.parse_program(f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pld.DistributedTensor[[32], pl.FP32], b: pld.DistributedTensor[[32], pl.FP32],
               x: pld.DistributedTensor[[32], pl.FP32], count: pl.Scalar[pl.INDEX], cond: pl.Scalar[pl.BOOL]):
        ctx = pld.system.get_comm_ctx(a)
        for _ in pl.range(count):
            if cond:
                ctx = pld.system.get_comm_ctx({backedge_window})
        session = pld.system.make_session(ctx)
        out, event = pld.tensor.get_async_event(x, 1, a, session)
        pld.system.wait_event(event, session)
""")
    if backedge_window == "a":
        default_pass_manager.run_passes(program)
    else:
        with pytest.raises(ValueError, match="session from the same DistributedTensor parameter"):
            default_pass_manager.run_passes(program)


def test_reassigned_event_and_session_use_the_reaching_submission(ascend_backend):
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self, local: pld.DistributedTensor[[32], pl.FP32], window: pld.DistributedTensor[[32], pl.FP32]
        ):
            ctx = pld.system.get_comm_ctx(window)
            session = pld.system.make_session(ctx)
            local_after, event = pld.tensor.get_async_event(local, 1, window, session)
            pld.system.wait_event(event, session)
            session = pld.system.make_session(ctx)
            _dst_after, event = pld.tensor.put_async_event(window, 2, local_after, session)
            pld.system.defer_wait_event(event, session)

    # The parser reuses each Var on reassignment. Each wait has one reaching
    # definition once ConvertToSSA splits the two session/event pairs.
    _verify_async_handles(P)


@pytest.mark.parametrize("legacy", ["", ", engine=pld.CommEngine.URMA"])
def test_tensor_get_session_migration(legacy):
    # Both old forms should point users at the remote source when creating the session.
    with pytest.raises(InvalidOperationError, match="make_session.*get_comm_ctx.*session=s"):
        pl.parse_program(f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, dst: pl.Tensor[[32], pl.FP32], src: pld.DistributedTensor[[32], pl.FP32]):
        _, event = pld.tensor.get_async_event(dst, 1, src{legacy})
        pld.system.wait_event(event)
""")


def test_wait_event_on_a_tensor_get_infers_its_session(ascend_backend):
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, dst: pl.Tensor[[32], pl.FP32], src: pld.DistributedTensor[[32], pl.FP32]):
            session = pld.system.make_session(pld.get_comm_ctx(src))
            _out, fetched = pld.tensor.get_async_event(dst, 1, src, session=session)
            _ok = pld.system.wait_event(fetched)

    _verify_async_handles(P)
    ir.assert_structural_equal(P, pl.parse_program(str(P)))


def test_wait_event_rejects_another_session_for_put(ascend_backend):
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self, dst: pld.DistributedTensor[[32], pl.FP32], src: pld.DistributedTensor[[32], pl.FP32]
        ):
            ctx = pld.system.get_comm_ctx(dst)
            session = pld.system.make_session(ctx)
            other = pld.system.make_session(ctx)
            _dst_after, event = pld.tensor.put_async_event(dst, 1, src, session)
            pld.system.wait_event(event, other)

    with pytest.raises(Error, match="(?s)after 'MaterializeCommDomainScopes'.*same session"):
        _verify_async_handles(P)


def test_defer_wait_event_rejects_a_reassigned_session(ascend_backend):
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, dst: pl.Tensor[[32], pl.FP32], src: pld.DistributedTensor[[32], pl.FP32]):
            ctx = pld.system.get_comm_ctx(src)
            session = pld.system.make_session(ctx)
            _dst_after, event = pld.tensor.get_async_event(dst, 1, src, session)
            session = pld.system.make_session(ctx)
            pld.system.defer_wait_event(event, session)

    with pytest.raises(Error, match="(?s)after 'MaterializeCommDomainScopes'.*same session"):
        _verify_async_handles(P)


def test_prefetch_handles_cannot_be_used_for_urma_get_or_defer(ascend_backend):
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, dst: pl.Tensor[[32], pl.FP32], src: pld.DistributedTensor[[32], pl.FP32]):
            ctx = pl.prefetch.make_context()
            session = pl.prefetch.session(ctx)
            event = pl.prefetch.async_prefetch(dst, ctx)
            pld.tensor.get_async_event(dst, 1, src, session)
            pld.system.defer_wait_event(event)

    with pytest.raises(Error, match="after 'MaterializeCommDomainScopes'") as exc:
        _verify_async_handles(P)
    assert "session from pld.system.make_session" in str(exc.value)
    assert "distributed transfer event" in str(exc.value)


@pytest.mark.parametrize("completion", ["wait_event", "defer_wait_event"])
def test_tensor_get_event_rejects_wrong_session(ascend_backend, completion):
    program = pl.parse_program(f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, dst: pl.Tensor[[32], pl.FP32], src: pld.DistributedTensor[[32], pl.FP32]):
        ctx = pld.system.get_comm_ctx(src)
        session = pld.system.make_session(ctx)
        other = pld.system.make_session(ctx)
        out, event = pld.tensor.get_async_event(dst, 1, src, session=session)
        pld.system.{completion}(event, other)
""")
    with pytest.raises(Error, match=rf"{completion}.*same session that submitted"):
        _verify_async_handles(program)


@pytest.mark.parametrize("condition", ["cond", "pl.const(1, pl.INDEX) == pl.const(1, pl.INDEX)"])
def test_prefetch_wait_accepts_prefetch_events_from_either_branch(
    ascend_backend, default_pass_manager, condition
):
    program = pl.parse_program(f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[32], pl.FP32], y: pl.Tensor[[32], pl.FP32], cond: pl.Scalar[pl.BOOL]):
        ctx = pl.prefetch.make_context()
        session = pl.prefetch.session(ctx)
        if {condition}:
            event = pl.prefetch.async_prefetch(x, ctx)
        else:
            event = pl.prefetch.async_prefetch(y, ctx)
        pl.prefetch.wait(event, session)
""")
    assert "pl.prefetch.wait(" in str(default_pass_manager.run_passes(program))


def test_prefetch_wait_accepts_loop_carried_prefetch_event(ascend_backend):
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self, x: pl.Tensor[[32], pl.FP32], count: pl.Scalar[pl.INDEX], refresh: pl.Scalar[pl.BOOL]
        ):
            ctx = pl.prefetch.make_context()
            session = pl.prefetch.session(ctx)
            event = pl.prefetch.async_prefetch(x, ctx)
            for _ in pl.range(count):
                if refresh:
                    event = pl.prefetch.async_prefetch(x, ctx)
            pl.prefetch.wait(event, session)

    _verify_async_handles(P)


@pytest.mark.parametrize(
    ("first", "second"), [("prefetch", "prefetch"), ("prefetch", "urma"), ("urma", "urma")]
)
def test_prefetch_wait_checks_session_on_every_branch(ascend_backend, default_pass_manager, first, second):
    sessions = {"prefetch": "pl.prefetch.session(ctx)", "urma": "pld.system.make_session(comm)"}
    program = pl.parse_program(f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[32], pl.FP32], window: pld.DistributedTensor[[32], pl.FP32],
               cond: pl.Scalar[pl.BOOL]):
        ctx = pl.prefetch.make_context()
        comm = pld.system.get_comm_ctx(window)
        event = pl.prefetch.async_prefetch(x, ctx)
        if cond:
            session = {sessions[first]}
        else:
            session = {sessions[second]}
        pl.prefetch.wait(event, session)
""")
    if first == second == "prefetch":
        default_pass_manager.run_passes(program)
    else:
        with pytest.raises(Error, match="prefetch.wait requires a prefetch session"):
            default_pass_manager.run_passes(program)


@pytest.mark.parametrize("completion", ["wait_event", "defer_wait_event"])
def test_distributed_completion_rejects_mixed_session(ascend_backend, default_pass_manager, completion):
    program = pl.parse_program(f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pld.DistributedTensor[[32], pl.FP32], window: pld.DistributedTensor[[32], pl.FP32],
               cond: pl.Scalar[pl.BOOL]):
        submit_session = pld.system.make_session(pld.system.get_comm_ctx(window))
        out, event = pld.tensor.get_async_event(x, 1, window, submit_session)
        if cond:
            session = submit_session
        else:
            session = pl.prefetch.session(pl.prefetch.make_context())
        pld.system.{completion}(event, session)
""")
    with pytest.raises(Error, match="requires an explicit session from pld.system.make_session"):
        default_pass_manager.run_passes(program)


@pytest.mark.parametrize("use_prefetch", [True, False])
def test_prefetch_wait_checks_loop_carried_session(ascend_backend, default_pass_manager, use_prefetch):
    replacement = "pl.prefetch.session(ctx)" if use_prefetch else "pld.system.make_session(comm)"
    program = pl.parse_program(f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[32], pl.FP32], window: pld.DistributedTensor[[32], pl.FP32],
               count: pl.Scalar[pl.INDEX], cond: pl.Scalar[pl.BOOL]):
        ctx = pl.prefetch.make_context()
        comm = pld.system.get_comm_ctx(window)
        event = pl.prefetch.async_prefetch(x, ctx)
        session = pl.prefetch.session(ctx)
        for _ in pl.range(count):
            if cond:
                session = {replacement}
        pl.prefetch.wait(event, session)
""")
    if use_prefetch:
        default_pass_manager.run_passes(program)
    else:
        with pytest.raises(Error, match="prefetch.wait requires a prefetch session"):
            default_pass_manager.run_passes(program)


def test_prefetch_wait_rejects_unknown_event_after_branch(ascend_backend):
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[32], pl.FP32],
            src: pld.DistributedTensor[[32], pl.FP32],
            cond: pl.Scalar[pl.BOOL],
        ):
            pc = pl.prefetch.make_context()
            ps = pl.prefetch.session(pc)
            if cond:
                event = pl.prefetch.async_prefetch(dst, pc)
            else:
                ctx = pld.system.get_comm_ctx(src)
                session = pld.system.make_session(ctx)
                _dst_after, event = pld.tensor.get_async_event(dst, 1, src, session)
            pl.prefetch.wait(event, ps)

    with pytest.raises(Error, match="prefetch.wait requires an event traceable to prefetch.async_prefetch"):
        _verify_async_handles(P)


def _subregion_program(op_name: str):
    """Build a one-kernel program using the requested async op with a subregion."""

    if op_name == "put_async":

        @pl.program
        class PutProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                dst: pld.DistributedTensor[[16, 64], pl.FP16],
                src: pld.DistributedTensor[[16, 64], pl.FP16],
                peer: pl.Scalar[pl.INT32],
            ):
                _out = pld.tensor.put_async(
                    dst,
                    peer=peer,
                    src=src,
                    dst_offsets=[0, 0],
                    src_offsets=[0, 0],
                    shape=[1, 32],
                    engine=pld.CommEngine.URMA,
                )

        return PutProgram

    @pl.program
    class GetProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16, 64], pl.FP16],
            src: pld.DistributedTensor[[16, 64], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            _out = pld.tensor.get_async(
                dst,
                peer=peer,
                src=src,
                dst_offsets=[0, 0],
                src_offsets=[0, 0],
                shape=[1, 32],
                engine=pld.CommEngine.URMA,
            )

    return GetProgram


@pytest.mark.parametrize("op_name", ["put_async", "get_async"])
def test_async_subregion_round_trips(op_name):
    """The subregion form (offsets + shape) prints and reparses losslessly."""
    program = _subregion_program(op_name)
    call = _find_async_call(program, f"pld.tensor.{op_name}")
    assert call.kwargs["engine"] == int(ir.CommEngine.URMA)
    printed = str(program)
    assert "pld.CommEngine.URMA" in printed
    reparsed = pl.parse_program(printed)
    ir.assert_structural_equal(program, reparsed)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
