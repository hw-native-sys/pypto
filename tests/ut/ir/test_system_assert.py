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

import pytest
from pypto import DataType, ir

SPAN = ir.Span.unknown()


def test_system_assert_op_is_registered():
    op = ir.get_op("system.assert")
    assert op.name == "system.assert"


def test_system_assert_rejects_non_bool_predicate():
    pred = ir.Var("not_bool", ir.ScalarType(DataType.INT32), SPAN)
    with pytest.raises((ValueError, RuntimeError), match="BOOL"):
        ir.create_op_call(
            "system.assert",
            [pred],
            {"message": "x should hold", "code": "SIMPLER_ERROR_INVALID_ARGS"},
            SPAN,
        )


def test_system_assert_rejects_wrong_arity():
    pred = ir.Var("ok", ir.ScalarType(DataType.BOOL), SPAN)
    second = ir.Var("extra", ir.ScalarType(DataType.BOOL), SPAN)
    with pytest.raises((ValueError, RuntimeError), match="exactly one predicate"):
        ir.create_op_call(
            "system.assert",
            [pred, second],
            {"message": "x should hold", "code": "SIMPLER_ERROR_INVALID_ARGS"},
            SPAN,
        )


def test_system_assert_accepts_bool_predicate():
    pred = ir.Var("ok", ir.ScalarType(DataType.BOOL), SPAN)
    call = ir.create_op_call(
        "system.assert",
        [pred],
        {"message": "x should hold", "code": "SIMPLER_ERROR_INVALID_ARGS"},
        SPAN,
    )
    assert call.op.name == "system.assert"
    assert call.kwargs["message"] == "x should hold"
    assert call.kwargs["code"] == "SIMPLER_ERROR_INVALID_ARGS"
    # Deduces void (UnknownType) — side-effecting, no result binding.
    assert isinstance(call.type, ir.UnknownType)


def test_system_assert_serialize_round_trips():
    pred = ir.Var("ok", ir.ScalarType(DataType.BOOL), SPAN)
    call = ir.create_op_call(
        "system.assert",
        [pred],
        {"message": "x should hold", "code": "SIMPLER_ERROR_INVALID_ARGS"},
        SPAN,
    )
    restored = ir.deserialize(ir.serialize(call))
    assert isinstance(restored, ir.Call)
    assert restored.op.name == "system.assert"
    assert restored.kwargs["message"] == "x should hold"
    assert restored.kwargs["code"] == "SIMPLER_ERROR_INVALID_ARGS"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
