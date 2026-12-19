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
from pypto.ir.op import system
from pypto.language.parser.diagnostics import ParserSyntaxError

SPAN = ir.Span.unknown()
_SYSTEM_ASSERT = ir.get_op("system.assert").name
_KWARGS = {"message": "x should hold", "code": ir.AssertCode.INVALID_ARGS}


def _build_assert_program(message: str, code: ir.AssertCode = ir.AssertCode.INVALID_ARGS) -> ir.Program:
    ok = ir.Var("ok", ir.ScalarType(DataType.BOOL), SPAN)
    call = system.assert_(ok, message=message, code=code, span=SPAN)
    body = ir.SeqStmts([ir.EvalStmt(call, SPAN), ir.ReturnStmt([], SPAN)], SPAN)
    func = ir.Function("orch_assert", [ok], [], body, SPAN, type=ir.FunctionType.Orchestration)
    return ir.Program([func], "AssertRoundTrip", SPAN)


def test_system_assert_op_is_registered():
    op = ir.get_op("system.assert")
    assert op.name == _SYSTEM_ASSERT
    assert ir.get_op_output_arity(_SYSTEM_ASSERT) == 0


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
        ir.create_op_call(_SYSTEM_ASSERT, [pred], {"code": ir.AssertCode.INVALID_ARGS}, SPAN)


def test_system_assert_rejects_missing_code():
    pred = ir.Var("ok", ir.ScalarType(DataType.BOOL), SPAN)
    with pytest.raises((ValueError, RuntimeError), match="code"):
        ir.create_op_call(_SYSTEM_ASSERT, [pred], {"message": "x should hold"}, SPAN)


@pytest.mark.parametrize("code", [0, 6, 100, -1, 999])
def test_system_assert_rejects_unsupported_ir_code(code):
    """Success, a retired code and scheduler errors are outside the assertion domain."""
    pred = ir.Var("ok", ir.ScalarType(DataType.BOOL), SPAN)
    with pytest.raises(ValueError, match="AssertCode"):
        ir.create_op_call(_SYSTEM_ASSERT, [pred], {"message": "invalid", "code": code}, SPAN)


def test_system_assert_rejects_raw_identifier_in_ir():
    pred = ir.Var("ok", ir.ScalarType(DataType.BOOL), SPAN)
    with pytest.raises(TypeError, match="Kwarg 'code'"):
        ir.create_op_call(_SYSTEM_ASSERT, [pred], {"message": "invalid", "code": "INVALID_CODE"}, SPAN)


@pytest.mark.parametrize("code", ["INVALID_CODE", "SIMPLER_ERROR_INVALID_ARGS", 5])
def test_system_assert_requires_enum_in_dsl(code):
    pred = ir.Var("ok", ir.ScalarType(DataType.BOOL), SPAN)
    with pytest.raises(TypeError, match="AssertCode"):
        pl.system.assert_(pred, message="invalid", code=code)


def test_system_assert_accepts_bool_predicate():
    pred = ir.Var("ok", ir.ScalarType(DataType.BOOL), SPAN)
    call = pl.system.assert_(pred, message="x should hold")
    assert call.op.name == _SYSTEM_ASSERT
    assert call.kwargs["message"] == "x should hold"
    assert call.kwargs["code"] == pl.AssertCode.INVALID_ARGS
    assert isinstance(call.type, ir.VoidType)


def test_system_assert_cannot_bind_result():
    with pytest.raises(ParserSyntaxError, match="cannot use VoidType"):
        pl.parse_program("""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, ok: pl.Scalar[pl.BOOL]):
        result = pl.system.assert_(ok, message="invalid")
""")


def test_system_assert_serialize_round_trips():
    pred = ir.Var("ok", ir.ScalarType(DataType.BOOL), SPAN)
    call = system.assert_(pred, message="x should hold", code=ir.AssertCode.EXPLICIT_ORCH_FATAL)
    restored = ir.deserialize(ir.serialize(call))
    assert isinstance(restored, ir.Call)
    assert restored.op.name == _SYSTEM_ASSERT
    assert restored.kwargs["message"] == "x should hold"
    assert restored.kwargs["code"] == ir.AssertCode.EXPLICIT_ORCH_FATAL
    assert isinstance(restored.type, ir.VoidType)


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
    program = _build_assert_program(message, pl.AssertCode.EXPLICIT_ORCH_FATAL)
    printed = ir.python_print(program)
    assert "code=pl.AssertCode.EXPLICIT_ORCH_FATAL" in printed
    restored = pl.parse_program(printed)
    ir.assert_structural_equal(program, restored)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
