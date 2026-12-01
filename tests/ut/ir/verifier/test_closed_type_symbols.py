# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Closure of outlined function signatures, before valid-shape materialization."""

import pytest
from pypto import DataType, ir, passes

SPAN = ir.Span("signature.py", 5, 1, 5, 10)
INDEX = ir.ScalarType(DataType.INDEX)


def verify(params, returns, body=None):
    function = ir.Function("outlined", params, returns, body or ir.SeqStmts([], SPAN), SPAN)
    properties = passes.IRPropertySet()
    properties.insert(passes.IRProperty.ClosedTypeSymbols)
    return passes.PropertyVerifierRegistry.verify(properties, ir.Program([function], "Test", SPAN))


def test_physical_and_valid_dimensions_bind_return_symbols():
    height, width, valid = (ir.Var(name, INDEX, SPAN) for name in ("height", "width", "valid"))
    view = ir.TensorView(layout=ir.TensorLayout.ND, valid_shape=[valid])
    shape = ir.Add(height, width, DataType.INDEX, SPAN)
    param = ir.Var("x", ir.TensorType([shape], DataType.FP32, tensor_view=view), SPAN)
    result = ir.TensorType([height, width, valid], DataType.FP32)
    assert verify([param], [result]) == []


def test_local_return_extent_is_not_a_signature_symbol():
    height = ir.Var("height", INDEX, SPAN)
    size = ir.Var("size", INDEX, SPAN)
    body = ir.AssignStmt(
        size, ir.Mul(height, ir.ConstInt(32, DataType.INDEX, SPAN), DataType.INDEX, SPAN), SPAN
    )
    (error,) = verify([height], [ir.TensorType([size], DataType.FP32)], body)
    assert "Function 'outlined' return 0 type references unbound variable 'size'" in error.message


@pytest.mark.parametrize("position", ["parameter", "return"])
def test_tensor_in_dim_must_be_a_parameter_by_identity(position):
    x = ir.Var("x", ir.TensorType([64], DataType.FP32), SPAN)
    outer_x = ir.Var("x", x.type, SPAN)
    extent = ir.create_op_call("tensor.dim", [outer_x, ir.ConstInt(0, DataType.INDEX, SPAN)], {}, SPAN)
    dependent = ir.Var("dependent", ir.TensorType([extent], DataType.FP32), SPAN)
    params = [x, dependent] if position == "parameter" else [x]
    returns = [] if position == "parameter" else [ir.TupleType([dependent.type])]
    (error,) = verify(params, returns)
    assert f"Function 'outlined' {position} {1 if position == 'parameter' else 0}" in error.message
    assert "unbound variable 'x'" in error.message
    assert verify([outer_x, dependent], [dependent.type]) == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
