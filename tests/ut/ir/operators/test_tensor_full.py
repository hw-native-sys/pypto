# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""tensor.full accepts Python literals and the parser's already-folded constants."""

import pypto.language as pl
import pytest
from pypto import DataType, ir
from pypto.ir.op import tensor_ops

_SPAN = ir.Span.unknown()
_ASSEMBLE_OP = ir.get_op("tensor.assemble").name
_FULL_OP = ir.get_op("tensor.full").name


def test_folded_constant_is_passed_through():
    """A parser-folded constant (e.g. ``1.0 / 127``) is already an IR node.

    Regression: the builder used to wrap it again with ``ConstFloat(value, ...)``,
    which nanobind rejected with "incompatible function arguments".
    """
    value = ir.ConstFloat(1.0 / 127, DataType.FP32, _SPAN)
    call = tensor_ops.full([1, 8], DataType.FP32, value, _SPAN)

    assert call.args[1] is value
    assert isinstance(call.type, ir.TensorType)


def test_int_literal_with_float_dtype_becomes_const_float():
    """The node kind follows the destination dtype, as for ``tile.full``."""
    call = tensor_ops.full([1, 8], DataType.FP32, 2, _SPAN)

    assert isinstance(call.args[1], ir.ConstFloat)
    assert call.args[1].dtype == DataType.FP32 and call.args[1].value == 2.0


def test_explicitly_typed_constant_is_preserved():
    value = ir.ConstFloat(0.5, DataType.FP16, _SPAN)
    call = tensor_ops.full([1, 8], DataType.FP32, value, _SPAN)

    assert isinstance(call.args[1], ir.ConstFloat)
    assert call.args[1].dtype == DataType.FP16 and call.args[1].value == 0.5


def test_parsed_constant_arithmetic_compiles_to_ir():
    """The user-facing spelling from the report parses and builds IR."""
    program = pl.parse_program("""
@pl.program
class Folded:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, out: pl.Out[pl.Tensor[[1, 8], pl.FP32]]) -> pl.Tensor[[1, 8], pl.FP32]:
        for i in pl.spmd(1):
            out[i:i + 1, :] = pl.full([1, 8], dtype=pl.FP32, value=1.0 / 127)
        return out
""")

    class CollectCalls(ir.IRVisitor):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[ir.Call] = []

        def visit_call(self, op: ir.Call) -> None:
            self.calls.append(op)
            super().visit_call(op)

    collector = CollectCalls()
    collector.visit_program(program)
    fills = [call.args[1] for call in collector.calls if call.op.name == _ASSEMBLE_OP]
    assert len(fills) == 1
    full = fills[0]
    assert isinstance(full, ir.Call) and full.op.name == _FULL_OP
    assert isinstance(full.args[1], ir.ConstFloat)
    assert full.args[1].value == pytest.approx(1.0 / 127)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
