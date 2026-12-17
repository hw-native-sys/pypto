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
from pypto.language.diagnostics import ParserTypeError
from pypto.language.op import tensor_ops as dsl_tensor_ops

_SPAN = ir.Span.unknown()
_ASSEMBLE_OP = ir.get_op("tensor.assemble").name
_FULL_OP = ir.get_op("tensor.full").name


def _collect_calls(program: ir.Program) -> list[ir.Call]:
    class CollectCalls(ir.IRVisitor):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[ir.Call] = []

        def visit_call(self, op: ir.Call) -> None:
            self.calls.append(op)
            super().visit_call(op)

    collector = CollectCalls()
    collector.visit_program(program)
    return collector.calls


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


@pytest.mark.parametrize(
    ("dest_dtype", "fill_dtype", "value"),
    [
        ("FP32", "FP16", "0.5"),
        ("FP32", "BF16", "-0.5"),
        ("FP32", "INT32", "2"),
        ("FP16", "FP32", "0.5"),
        ("INT32", "FP32", "0.5"),
        ("FP16", "FP16", "0.5"),
        ("FP32", "FP32", "0.5"),
        ("INT32", "INT32", "2"),
    ],
)
def test_typed_fill_roundtrips(dest_dtype, fill_dtype, value):
    """An explicitly typed fill keeps its dtype through print/parse.

    A bare ``value=...`` is retyped to the destination dtype, so only a fill
    whose dtype differs from it needs the typed ``pl.const`` form.
    """
    fill = f"pl.const({value}, pl.{fill_dtype})"
    source = f"""
@pl.program
class TypedFill:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self) -> pl.Tensor[[8, 16], pl.{dest_dtype}]:
        return pl.tensor.full([8, 16], dtype=pl.{dest_dtype}, value={fill})
"""
    program = pl.parse_program(source)
    printed = program.as_python()
    if dest_dtype != fill_dtype:
        assert f"value={fill}" in printed
    else:
        assert f"value={value}" in printed

    reparsed = pl.parse_program(printed)
    ir.assert_structural_equal(program, reparsed)
    assert reparsed.as_python() == printed


def test_dsl_wrapper_accepts_scalar_wrapped_constant():
    """The public wrapper unwraps a typed scalar from ``pl.const(...)``."""
    value = pl.Scalar(expr=ir.ConstFloat(1.0 / 127, DataType.FP32, _SPAN))
    result = dsl_tensor_ops.full([1, 8], DataType.FP32, value)
    call = result.unwrap()

    assert isinstance(call, ir.Call) and call.op.name == _FULL_OP
    assert isinstance(call.args[1], ir.ConstFloat)
    assert call.args[1].value == pytest.approx(1.0 / 127)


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

    fills = [call.args[1] for call in _collect_calls(program) if call.op.name == _ASSEMBLE_OP]
    assert len(fills) == 1
    full = fills[0]
    assert isinstance(full, ir.Call) and full.op.name == _FULL_OP
    assert isinstance(full.args[1], ir.ConstFloat)
    assert full.args[1].value == pytest.approx(1.0 / 127)


def test_typed_constant_node_kind_follows_dtype():
    """``pl.const(2, pl.FP32)`` builds a ``ConstFloat``, not a float-dtyped ``ConstInt``."""
    program = pl.parse_program("""
@pl.program
class ConstKind:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self) -> pl.Tensor[[1, 8], pl.FP32]:
        return pl.tensor.full([1, 8], dtype=pl.FP32, value=pl.const(2, pl.FP32))
""")

    fulls = [call for call in _collect_calls(program) if call.op.name == _FULL_OP]
    assert len(fulls) == 1
    fill = fulls[0].args[1]
    assert isinstance(fill, ir.ConstFloat)
    assert fill.dtype == DataType.FP32 and fill.value == 2.0

    printed = program.as_python()
    ir.assert_structural_equal(program, pl.parse_program(printed))


def test_non_integral_constant_with_integer_dtype_is_rejected():
    """A fractional float cannot become an integer-dtyped constant."""
    with pytest.raises(ParserTypeError, match="non-integral"):
        pl.parse_program("""
@pl.program
class BadConst:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self) -> pl.Tensor[[1, 8], pl.INT32]:
        return pl.tensor.full([1, 8], dtype=pl.INT32, value=pl.const(0.5, pl.INT32))
""")


@pytest.mark.parametrize(
    ("dest_dtype", "value", "expected"),
    [
        (DataType.FP32, ir.ConstInt(2, DataType.FP32, _SPAN), "value=pl.const(2, pl.FP32)"),
        (DataType.INT32, ir.ConstFloat(0.5, DataType.INT32, _SPAN), "value=pl.const(0.5, pl.INT32)"),
    ],
)
def test_raw_cross_kind_fill_is_printed_typed(dest_dtype, value, expected):
    """A raw fill whose node kind disagrees with the destination keeps its type."""
    call = tensor_ops.full([1, 8], dest_dtype, value, _SPAN)

    assert expected in call.as_python()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
