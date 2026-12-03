# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""IR + codegen coverage for ``system.assert`` — the side-effecting runtime
assertion op from RFC #2521 §12.3 / issue #3296.
"""

import pypto.language as pl
import pytest
from pypto import DataType, ir

SPAN = ir.Span.unknown()
_SYSTEM_ASSERT = ir.get_op("system.assert").name
_KWARGS = {"message": "x should hold", "code": "SIMPLER_ERROR_INVALID_ARGS"}


def _build_assert_program(message: str, code: str = "SIMPLER_ERROR_INVALID_ARGS") -> ir.Program:
    ok = ir.Var("ok", ir.ScalarType(DataType.BOOL), SPAN)
    call = ir.create_op_call(_SYSTEM_ASSERT, [ok], {"message": message, "code": code}, SPAN)
    body = ir.SeqStmts([ir.EvalStmt(call, SPAN), ir.ReturnStmt([], SPAN)], SPAN)
    func = ir.Function("orch_assert", [ok], [], body, SPAN, type=ir.FunctionType.Orchestration)
    return ir.Program([func], "AssertRoundTrip", SPAN)


def test_system_assert_op_is_registered():
    op = ir.get_op("system.assert")
    assert op.name == _SYSTEM_ASSERT


def test_system_assert_rejects_non_bool_predicate():
    pred = ir.Var("not_bool", ir.ScalarType(DataType.INT32), SPAN)
    with pytest.raises((ValueError, RuntimeError), match="BOOL"):
        ir.create_op_call(_SYSTEM_ASSERT, [pred], _KWARGS, SPAN)


def test_system_assert_rejects_wrong_arity():
    pred = ir.Var("ok", ir.ScalarType(DataType.BOOL), SPAN)
    second = ir.Var("extra", ir.ScalarType(DataType.BOOL), SPAN)
    with pytest.raises((ValueError, RuntimeError), match="exactly one predicate"):
        ir.create_op_call(_SYSTEM_ASSERT, [pred, second], _KWARGS, SPAN)


def test_system_assert_rejects_missing_message():
    pred = ir.Var("ok", ir.ScalarType(DataType.BOOL), SPAN)
    with pytest.raises((ValueError, RuntimeError), match="message"):
        ir.create_op_call(_SYSTEM_ASSERT, [pred], {"code": "SIMPLER_ERROR_INVALID_ARGS"}, SPAN)


def test_system_assert_rejects_missing_code():
    pred = ir.Var("ok", ir.ScalarType(DataType.BOOL), SPAN)
    with pytest.raises((ValueError, RuntimeError), match="code"):
        ir.create_op_call(_SYSTEM_ASSERT, [pred], {"message": "x should hold"}, SPAN)


def test_system_assert_rejects_non_identifier_code():
    pred = ir.Var("ok", ir.ScalarType(DataType.BOOL), SPAN)
    with pytest.raises((ValueError, RuntimeError), match="C identifier"):
        ir.create_op_call(
            _SYSTEM_ASSERT,
            [pred],
            {"message": "x should hold", "code": "not a valid; identifier"},
            SPAN,
        )


def test_system_assert_accepts_bool_predicate():
    pred = ir.Var("ok", ir.ScalarType(DataType.BOOL), SPAN)
    call = ir.create_op_call(_SYSTEM_ASSERT, [pred], _KWARGS, SPAN)
    assert call.op.name == _SYSTEM_ASSERT
    assert call.kwargs["message"] == "x should hold"
    assert call.kwargs["code"] == "SIMPLER_ERROR_INVALID_ARGS"
    # Deduces void (UnknownType) — side-effecting, no result binding.
    assert isinstance(call.type, ir.UnknownType)


def test_system_assert_serialize_round_trips():
    pred = ir.Var("ok", ir.ScalarType(DataType.BOOL), SPAN)
    call = ir.create_op_call(_SYSTEM_ASSERT, [pred], _KWARGS, SPAN)
    restored = ir.deserialize(ir.serialize(call))
    assert isinstance(restored, ir.Call)
    assert restored.op.name == _SYSTEM_ASSERT
    assert restored.kwargs["message"] == "x should hold"
    assert restored.kwargs["code"] == "SIMPLER_ERROR_INVALID_ARGS"


@pytest.mark.parametrize(
    "message",
    [
        "x should hold",
        'core_num "L" must be positive',
        r"path\\to\\kernel",
        "got %d blocks, expected positive",
        "line1\nline2",
    ],
    ids=["plain", "quote", "backslash", "percent", "newline"],
)
def test_system_assert_print_then_parse_round_trips(message):
    """Printed IR with a tricky ``message`` must reparse into a structurally
    equal program — the previous single-quote emit broke on ``'``, and the raw
    rt_report_fatal interpolation broke on ``"`` / ``\\`` / newlines / ``%``.
    """
    program = _build_assert_program(message)
    printed = ir.python_print(program)
    restored = pl.parse_program(printed)
    ir.assert_structural_equal(program, restored)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
