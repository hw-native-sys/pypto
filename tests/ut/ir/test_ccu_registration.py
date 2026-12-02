# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""IR schema and serialization coverage for HOST CCU registration handles."""

import pytest
from pypto import DataType, ir
from pypto.pypto_core import passes


def test_registration_type_and_attr_schema():
    span = ir.Span.unknown()
    registration = ir.Var("reg", ir.CcuRegistrationType.get(), span)
    restored = ir.deserialize(ir.serialize(registration))
    assert isinstance(restored, ir.Var)
    assert isinstance(restored.type, ir.CcuRegistrationType)
    call = ir.Call(ir.GlobalVar("chip"), [], {}, {"ccu_bindings": []}, ir.TupleType([]), span)
    assert call.attrs["ccu_bindings"] == []
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        ir.Call(
            ir.GlobalVar("chip"),
            [],
            {},
            {"ccu_bindings": [ir.Var("x", ir.PtrType.get(), span)]},
            ir.TupleType([]),
            span,
        )


def test_registration_op_is_internal_only():
    span = ir.Span.unknown()
    allocation = ir.Var("allocation", ir.PtrType.get(), span)
    assert ir.get_op("pld.system.register_ccu").name == "pld.system.register_ccu"
    with pytest.raises(ValueError, match="internal-only"):
        ir.create_op_call(
            "pld.system.register_ccu", [allocation], {"callee": "kernel", "chip_callee": "chip"}, span
        )


@pytest.mark.parametrize("nested", [False, True], ids=["handle", "nested-tuple"])
@pytest.mark.parametrize("position", ["parameter", "return", "unannotated-return", "call", "submit"])
def test_registration_is_rejected_at_function_boundaries(position, nested):
    span = ir.Span.unknown()
    handle = ir.CcuRegistrationType.get()
    ty = ir.TupleType([ir.ScalarType(DataType.INT32), ir.TupleType([handle])]) if nested else handle
    value = ir.Var("value", ty, span)
    params, returns = [], []
    body = ir.ReturnStmt([], span)
    if position == "parameter":
        params = [value]
    elif position in {"return", "unannotated-return"}:
        returns = [ty] if position == "return" else []
        body = ir.ReturnStmt([value], span)
    elif position == "call":
        body = ir.EvalStmt(ir.Call(ir.GlobalVar("callee"), [value], {}, ir.TupleType([]), span), span)
    else:
        task_id = ir.ScalarType(DataType.TASK_ID)
        body = ir.EvalStmt(ir.Submit(ir.GlobalVar("callee"), [value], [], task_id, span), span)
    program = ir.Program([ir.Function("host", params, returns, body, span)], "test", span)
    properties = passes.IRPropertySet()
    properties.insert(passes.IRProperty.TypeChecked)
    diagnostics = passes.PropertyVerifierRegistry.verify(properties, program)
    assert len(diagnostics) == 1
    assert "CCU registration" in diagnostics[0].message


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
