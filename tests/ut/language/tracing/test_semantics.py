# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Source19's direct collector-to-PTO contract, before decorator integration."""

from types import FunctionType

import pypto.language as pl
import pytest
from pypto import ir
from pypto.ir.builder import IRBuilder
from pypto.language.ambient import active_frame, reset_active_frame, set_active_frame
from pypto.language.tracing.collector.driver import instrument
from pypto.language.tracing.collector.interpreter import ForConstruct, IfConstruct, WhileConstruct
from pypto.language.tracing.pto_constructs import PtoForConstruct, PtoIfConstruct, PtoWhileConstruct
from pypto.language.tracing.semantics import PtoSema, _expr_reads_block_index


def trace_scalar(kernel: FunctionType) -> PtoSema:
    sema = PtoSema(kernel.__name__, return_type=ir.ScalarType(pl.INT32))
    arguments = sema.bind_typed_parameters([("value", ir.ScalarType(pl.INT32), ir.ParamDirection.In)])
    frame = sema.frame
    assert frame is not None
    token = set_active_frame(frame)
    try:
        instrument(kernel, sema)(*arguments)
    finally:
        reset_active_frame(token)
    return sema


def test_lower_mutable_scalar_and_return():
    def kernel(value):
        result = value + 1
        result = result + 2
        return result

    sema = trace_scalar(kernel)
    text = ir.python_print(sema.result())
    assert "result" in text
    assert "return result" in text
    assert len(sema.result().params) == 1
    body = sema.result().body
    assert isinstance(body, ir.SeqStmts)
    assert [type(statement) for statement in body.stmts] == [
        ir.AssignStmt,
        ir.AssignStmt,
        ir.ReturnStmt,
    ]
    assert active_frame() is None
    with pytest.raises(RuntimeError, match="one-shot"):
        sema.begin_frame()


def test_staged_if_and_while_lower_to_regions():
    def kernel(value):
        if value > 0:
            value = value + 1
        else:
            value = value - 1
        while value < 8:
            value = value + 1
        return value

    text = ir.python_print(trace_scalar(kernel).result())
    assert "if " in text
    assert "else:" in text
    assert "while " in text


def test_staged_if_shares_implicit_ssa_bindings_across_branches():
    def kernel(value):
        if value > 0:
            out = value + 1
        else:
            out = value - 1
        return out

    text = ir.python_print(trace_scalar(kernel).result())
    assert text.count("out: pl.Scalar[pl.INDEX]") == 2
    assert "return out" in text


def test_terminated_staged_if_rejects_type_changing_loop_carrier():
    def kernel(value):
        carried = value
        if value > 0:
            carried = value > 0
            return value
        while value < 8:
            carried = carried + 1
            value = value + carried
        return value

    with pytest.raises(TypeError, match="type-changing rebind of loop-carried staged variable"):
        trace_scalar(kernel)
    assert active_frame() is None


def test_staged_loop_rejects_carried_host_rebinding():
    def kernel(value):
        carried = 0
        while value < 8:
            carried = carried + 1
            value = value + carried
        return value

    with pytest.raises(TypeError, match="loop-carried host state"):
        trace_scalar(kernel)
    assert active_frame() is None


def test_staged_loop_rejects_type_changing_carried_rebind():
    def kernel(value):
        carried = value
        while value < 8:
            carried = value > 0
            assert carried is not None
            value = value + 1
        return value

    with pytest.raises(TypeError, match="type-changing rebind of loop-carried staged variable"):
        trace_scalar(kernel)
    assert active_frame() is None


def test_staged_loop_rejects_host_invocation_parameter_rebind():
    def kernel(value, increment):
        while value < 8:
            increment = increment + 1
            value = value + increment
        return value

    sema = PtoSema(kernel.__name__, return_type=ir.ScalarType(pl.INT32))
    arguments = sema.bind_typed_parameters([("value", ir.ScalarType(pl.INT32), ir.ParamDirection.In)])
    frame = sema.frame
    assert frame is not None
    token = set_active_frame(frame)
    try:
        with pytest.raises(TypeError, match="loop-carried host state"):
            instrument(kernel, sema)(arguments[0], 0)
    finally:
        reset_active_frame(token)
    assert active_frame() is None


def test_staged_loop_accepts_body_host_scratch_and_readonly_knobs():
    def kernel(value):
        increment = 2
        while value < 8:
            scratch = increment + 1
            value = value + pl.cast(pl.const(scratch, pl.INT32), pl.INT32)
        return value

    text = ir.python_print(trace_scalar(kernel).result())
    assert "while " in text
    assert "return value" in text


@pytest.mark.parametrize("op_name", ["tile.get_block_idx", "tensor.get_block_idx"])
def test_deferred_spmd_probe_recognizes_block_index_aliases(op_name):
    expr = ir.create_op_call(op_name, [], {}, ir.Span.unknown())

    assert _expr_reads_block_index(expr)


def test_pre_emit_hook_precedes_statement_and_suppresses_recursion():
    builder = IRBuilder()
    builder.begin_function("hook")
    calls = []

    def hook():
        calls.append("hook")
        builder.let("before", 1)

    builder.set_pre_emit_hook(hook)
    builder.let("after", 2)
    builder.set_pre_emit_hook(None)
    function = builder.end_function()
    text = ir.python_print(function)
    assert calls == ["hook"]
    assert text.index("before") < text.index("after")


def test_pre_emit_hook_recovers_after_exception():
    builder = IRBuilder()
    builder.begin_function("hook_failure")

    def fail():
        raise RuntimeError("hook failed")

    builder.set_pre_emit_hook(fail)
    with pytest.raises(RuntimeError, match="hook failed"):
        builder.let("rejected", 1)
    calls = []
    builder.set_pre_emit_hook(lambda: calls.append("recovered"))
    builder.let("accepted", 2)
    builder.set_pre_emit_hook(None)
    text = ir.python_print(builder.end_function())
    assert calls == ["recovered"]
    assert "rejected" not in text
    assert "accepted" in text


def test_pre_emit_hook_runs_before_control_flow_body_results():
    builder = IRBuilder()
    span = ir.Span.unknown()
    builder.begin_function("yield_hook")
    builder.begin_if(ir.ConstBool(True, span))
    calls = []

    def hook():
        calls.append("hook")
        builder.let("before_yield", 1)

    builder.set_pre_emit_hook(hook)
    builder.set_yield([], span)
    builder.set_pre_emit_hook(None)
    conditional = builder.end_if()
    builder.end_function()
    assert calls == ["hook"]
    assert len(conditional.then_body.stmts.stmts) == 1
    assert conditional.then_body.yield_values == []


def test_construct_imports_share_collector_contracts():
    assert issubclass(PtoForConstruct, ForConstruct)
    assert issubclass(PtoIfConstruct, IfConstruct)
    assert issubclass(PtoWhileConstruct, WhileConstruct)


def test_zero_operand_yield_uses_control_flow_body_results():
    def end_region():
        frame = active_frame()
        assert frame is not None
        frame.collect_yield([])

    def kernel(value):
        while value < 8:
            value = value + pl.cast(pl.const(1, pl.INT32), pl.INT32)
            end_region()
        return value

    text = ir.python_print(trace_scalar(kernel).result())
    assert "while " in text
    assert "return value" in text


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
