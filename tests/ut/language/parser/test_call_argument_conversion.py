# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Scalar annotations agree across bindings, calls and declared returns."""

import re

import pypto.language as pl
import pytest
from pypto import passes
from pypto.backend import BackendType
from pypto.ir import compile as compile_program
from pypto.language.parser.diagnostics import ParserTypeError
from pypto.pypto_core import DataType, ir


@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def callee(
        self,
        x: pl.Tensor[[8, 8], pl.FP32],
        rank: pl.Scalar[pl.INT32],
        out: pl.Out[pl.Tensor[[8, 8], pl.FP32]],
    ):
        tile = pl.load(x, [0, 0], [8, 8])
        out = pl.store(pl.add(tile, rank), [0, 0], out)
        return out

    @pl.function
    def entry(
        self,
        x: pl.Tensor[[8, 8], pl.FP32],
        out: pl.Out[pl.Tensor[[8, 8], pl.FP32]],
    ):
        """``r`` is INDEX; the declaration is INT32."""
        for r in pl.range(2):
            out = self.callee(x, r, out)
        return out

    @pl.function
    def explicit(
        self,
        x: pl.Tensor[[8, 8], pl.FP32],
        out: pl.Out[pl.Tensor[[8, 8], pl.FP32]],
    ):
        """The conversion written out: legal, and not doubled."""
        for r in pl.range(2):
            out = self.callee(x, pl.cast(r, pl.INT32), out)
        return out


@pl.program
class IndexSlot:
    @pl.function(type=pl.FunctionType.InCore)
    def callee(
        self,
        x: pl.Tensor[[8, 8], pl.FP32],
        block: pl.Scalar[pl.INDEX],
        out: pl.Out[pl.Tensor[[8, 8], pl.FP32]],
    ):
        tile = pl.load(x, [0, 0], [8, 8])
        out = pl.store(pl.add(tile, pl.cast(block, pl.FP32)), [0, 0], out)
        return out

    @pl.function
    def entry(
        self,
        x: pl.Tensor[[8, 8], pl.FP32],
        count: pl.Scalar[pl.INT32],
        out: pl.Out[pl.Tensor[[8, 8], pl.FP32]],
    ):
        """The lattice is symmetric: a fixed-width argument converts to INDEX."""
        out = self.callee(x, count, out)
        return out


@pl.program
class Int64Slot:
    @pl.function(type=pl.FunctionType.InCore)
    def callee(
        self,
        x: pl.Tensor[[8, 8], pl.FP32],
        offset: pl.Scalar[pl.INDEX],
        out: pl.Out[pl.Tensor[[8, 8], pl.FP32]],
    ):
        tile = pl.load(x, [0, 0], [8, 8])
        out = pl.store(pl.add(tile, pl.cast(offset, pl.FP32)), [0, 0], out)
        return out

    @pl.function
    def entry(
        self,
        x: pl.Tensor[[8, 8], pl.FP32],
        offset: pl.Scalar[pl.INT64],
        out: pl.Out[pl.Tensor[[8, 8], pl.FP32]],
    ):
        """Equal width is still a type change: the conversion is recorded."""
        out = self.callee(x, offset, out)
        return out


def _printed(program) -> str:
    return program.as_python()


class TestTheParsingLaneConverts:
    def test_an_index_loop_variable_reaches_an_int32_parameter_as_int32(self):
        printed = _printed(Program)
        assert "_rank_int32: pl.Scalar[pl.INT32] = pl.cast(r, pl.INT32)" in printed, printed
        assert "self.callee(x, _rank_int32, out)" in printed, printed

    def test_the_temporary_binds_before_the_call(self):
        printed = _printed(Program).splitlines()
        cast_at = next(i for i, line in enumerate(printed) if "_rank_int32: pl.Scalar" in line)
        call_at = next(i for i, line in enumerate(printed) if "self.callee(x, _rank_int32, out)" in line)
        assert cast_at < call_at

    def test_an_author_written_conversion_is_not_doubled(self):
        printed = _printed(Program)
        explicit = printed.split("def explicit", 1)[1]
        assert explicit.count("pl.cast(r, pl.INT32)") == 1, explicit

    def test_a_fixed_width_argument_converts_to_an_index_slot(self):
        printed = _printed(IndexSlot)
        assert "_block_index: pl.Scalar[pl.INDEX] = pl.cast(count, pl.INDEX)" in printed, printed

    def test_an_int64_argument_records_the_type_change(self):
        """``INDEX`` and ``INT64`` share a width but are separate types."""
        printed = _printed(Int64Slot)
        assert "_offset_index: pl.Scalar[pl.INDEX] = pl.cast(offset, pl.INDEX)" in printed, printed

    def test_the_printed_conversion_round_trips_to_the_same_program(self):
        program = Program
        reparsed = pl.parse_program(program.as_python())
        ir.assert_structural_equal(program, reparsed, enable_auto_mapping=True)


class TestAdmissionStaysNarrow:
    def test_the_shared_rule_admits_only_the_index_integer_lattice(self):
        from pypto.language.scalar_conversion import conversion_target  # noqa: PLC0415 — the rule under test

        def scalar(dtype: DataType) -> ir.ScalarType:
            return ir.ScalarType(dtype)

        assert conversion_target(scalar(DataType.INT32), scalar(DataType.INDEX)) == DataType.INT32
        assert conversion_target(scalar(DataType.INDEX), scalar(DataType.UINT8)) == DataType.INDEX
        # The declared end is always the target: here the slot is INDEX.
        assert conversion_target(scalar(DataType.INDEX), scalar(DataType.INT64)) == DataType.INDEX
        # Two fixed-width dtypes: no signedness or width policy is stated.
        assert conversion_target(scalar(DataType.UINT32), scalar(DataType.INT32)) is None
        assert conversion_target(scalar(DataType.INT32), scalar(DataType.INT64)) is None
        # Equal dtypes are an identity, not a conversion.
        assert conversion_target(scalar(DataType.INT32), scalar(DataType.INT32)) is None
        # Not a scalar slot type: a logical value, an opaque handle, a 4-bit carrier.
        assert conversion_target(scalar(DataType.INT32), scalar(DataType.BOOL)) is None
        assert conversion_target(scalar(DataType.TASK_ID), scalar(DataType.INDEX)) is None
        assert conversion_target(scalar(DataType.INT4), scalar(DataType.INDEX)) is None
        # Kinds never convert into each other.
        assert conversion_target(ir.TensorType([8, 8], DataType.FP32), scalar(DataType.INDEX)) is None

    def test_the_temporary_name_is_derived_from_the_parameter_and_target(self):
        from pypto.language.scalar_conversion import conversion_temp_name  # noqa: PLC0415

        assert conversion_temp_name("rank", DataType.INT32) == "_rank_int32"
        assert conversion_temp_name("offset", DataType.INDEX) == "_offset_index"


def test_submit_omitted_output_preserves_scalar_parameter_binding():
    source = """
@pl.program
class OmittedOutput:
    @pl.function(type=pl.FunctionType.InCore)
    def callee(
        self,
        index: pl.Scalar[pl.INDEX],
        count: pl.Scalar[pl.INT32],
        offset: pl.Scalar[pl.INDEX],
        out: pl.Out[pl.Tensor[[8], pl.FP32]],
    ):
        return out

    @pl.function
    def caller(
        self,
        index: pl.Scalar[pl.INDEX],
        count: pl.Scalar[pl.INDEX],
        offset: pl.Scalar[pl.INT32],
        out: pl.Out[pl.Tensor[[8], pl.FP32]],
    ):
        with pl.manual_scope():
            result = pl.submit(self.callee, index, count, offset)
        return out
"""

    printed = pl.parse_program(source).as_python()
    assert "_count_int32: pl.Scalar[pl.INT32] = pl.cast(count, pl.INT32)" in printed
    assert "_offset_index: pl.Scalar[pl.INDEX] = pl.cast(offset, pl.INDEX)" in printed
    assert "pl.submit(self.callee, index, _count_int32, _offset_index)" in printed


def test_declared_return_scalar_uses_the_same_conversion_rule():
    source = """
@pl.program
class DeclaredReturn:
    @pl.function(type=pl.FunctionType.Orchestration)
    def kernel(self) -> pl.Scalar[pl.INT32]:
        return pl.tile.get_block_idx()
"""

    printed = pl.parse_program(source).as_python()
    assert "return_index: pl.Scalar[pl.INDEX] = pl.tile.get_block_idx()" in printed
    assert "return pl.cast(return_index, pl.INT32)" in printed


def test_forward_call_derives_annotationless_callee_return_type():
    source = """
@pl.program
class ForwardReturn:
    @pl.function
    def caller(self, value: pl.Scalar[pl.INDEX]):
        result: pl.Scalar[pl.INT32] = self.callee(value)
        return result

    @pl.function(type=pl.FunctionType.InCore)
    def callee(self, value: pl.Scalar[pl.INDEX]):
        return value
"""

    printed = pl.parse_program(source).as_python()
    assert "result_index: pl.Scalar[pl.INDEX] = self.callee(value)" in printed
    assert "result: pl.Scalar[pl.INT32] = pl.cast(result_index, pl.INT32)" in printed


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910], indirect=True)
@pytest.mark.parametrize("source_first", [False, True])
@pytest.mark.parametrize("site", ["binding", "annotation", "argument"])
def test_statement_inline_dependency_preserves_declared_narrowing(
    tmp_path, ascend_backend, source_first, site
):
    """A macro-hidden callee must be inferred before converting its caller's values."""
    bodies = {
        "binding": "intermediate = wrapper(value)\n        negative = self.consumer(intermediate)",
        "annotation": (
            "intermediate: pl.Scalar[pl.INT32] = wrapper(value)\n"
            "        negative = self.consumer(intermediate)"
        ),
        "argument": "negative = self.consumer(wrapper(value))",
    }
    source_method = """
    @pl.function(type=pl.FunctionType.Inline)
    def source(self, value: pl.Scalar[pl.INDEX]):
        return value
"""
    program_source = """import pypto.language as pl
@pl.inline
def wrapper(value: pl.Scalar[pl.INDEX]):
    return self.source(value)
@pl.program
class InlineDependency:
SOURCE_FIRST
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[1, 8], pl.INT32], out: pl.Out[pl.Tensor[[1, 8], pl.INT32]],
             value: pl.Scalar[pl.INDEX]):
        return self.kernel(x, out, value)

    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[1, 8], pl.INT32], out: pl.Out[pl.Tensor[[1, 8], pl.INT32]],
               value: pl.Scalar[pl.INDEX]):
        BODY
        tile = pl.load(x, [0, 0], [1, 8])
        return pl.store(pl.add(tile, pl.cast(negative, pl.INT32)), [0, 0], out)

    @pl.function(type=pl.FunctionType.Inline)
    def consumer(self, value: pl.Scalar[pl.INT32]) -> pl.Scalar[pl.BOOL]:
        return value < 0
SOURCE_LAST
"""
    program_source = program_source.replace("SOURCE_FIRST", source_method if source_first else "")
    program_source = program_source.replace("SOURCE_LAST", "" if source_first else source_method)
    # The source helper is an identity. Its explicit equivalent fixes the intended
    # narrowing before the sign comparison: INDEX(2**31) must become INT32(-2**31).
    # Compare actual default-pipeline codegen, not only a hand-selected IR pass.
    explicit = "intermediate = pl.cast(value, pl.INT32)\n        negative = self.consumer(intermediate)"
    kernels = []
    for name, body in (("implicit", bodies[site]), ("explicit", explicit)):
        program = pl.parse_program(program_source.replace("BODY", body))
        output_dir = tmp_path / name
        compile_program(program, output_dir=str(output_dir), skip_ptoas=True)
        kernel = next(output_dir.rglob("*.pto")).read_text()
        assert "arith.index_cast %arg2 : index to i32" in kernel
        assert "arith.cmpi slt, %arg2," not in kernel
        assert "pto.tadds" in kernel
        kernels.append(re.sub(r" loc\([^()\n]*\)", "", kernel))
    assert kernels[0] == kernels[1]


@pytest.mark.parametrize("caller_override", [False, True])
def test_nested_inline_dependencies_use_each_effective_closure(caller_override):
    # Both wrappers expand the same dispatch AST, but their captured `chosen`
    # bindings differ. A caller binding overrides both definition-site bindings.
    source = """import pypto.language as pl
@pl.inline
def first(value):
    return self.source_a(value)
@pl.inline
def second(value):
    return self.source_b(value)
@pl.inline
def dispatch(value):
    return chosen(value)
def make_wrapper(chosen):
    @pl.inline
    def wrapper(value):
        return dispatch(value)
    return wrapper
wrapper_a = make_wrapper(first)
wrapper_b = make_wrapper(second)
OVERRIDE
@pl.program
class NestedDependencies:
    @pl.function(type=pl.FunctionType.Inline)
    def caller(self, value: pl.Scalar[pl.INDEX]):
        a = wrapper_a(value)
        b = wrapper_b(value)
        return self.consumer(a), self.consumer(b)
    @pl.function(type=pl.FunctionType.Inline)
    def consumer(self, value: pl.Scalar[pl.INT32]):
        return value
    @pl.function(type=pl.FunctionType.Inline)
    def source_a(self, value: pl.Scalar[pl.INDEX]):
        return value
    @pl.function(type=pl.FunctionType.Inline)
    def source_b(self, value: pl.Scalar[pl.INDEX]):
        return value + 1
"""
    program = pl.parse_program(source.replace("OVERRIDE", "chosen = second" if caller_override else ""))
    caller = program.get_function("caller")
    assert caller is not None
    calls = []

    class Calls(ir.IRVisitor):
        def visit_call(self, op):
            if isinstance(op.op, ir.GlobalVar):
                calls.append(op)
            super().visit_call(op)

    Calls().visit_stmt(caller.body)
    source_calls = [call for call in calls if call.op.name.startswith("source_")]
    assert [call.op.name for call in source_calls] == (
        ["source_b", "source_b"] if caller_override else ["source_a", "source_b"]
    )
    assert all(
        isinstance(call.type, ir.ScalarType) and call.type.dtype == DataType.INDEX for call in source_calls
    )
    consumer_calls = [call for call in calls if call.op.name == "consumer"]
    assert len(consumer_calls) == 2
    assert all(call.args[0].type.dtype == DataType.INT32 for call in consumer_calls)


def test_recursive_inline_dependency_keeps_unknown_result_diagnostic():
    source = """import pypto.language as pl
@pl.inline
def wrapper(value):
    return self.source(value)
@pl.program
class RecursiveDependency:
    @pl.function(type=pl.FunctionType.Inline)
    def caller(self, value: pl.Scalar[pl.INDEX]):
        return self.consumer(wrapper(value))
    @pl.function(type=pl.FunctionType.Inline)
    def consumer(self, value: pl.Scalar[pl.INT32]):
        return value
    @pl.function(type=pl.FunctionType.Inline)
    def source(self, value: pl.Scalar[pl.INDEX]):
        return wrapper(value)
"""
    with pytest.raises(ParserTypeError, match="Cannot determine the return type of 'source'"):
        pl.parse_program(source)


def test_unknown_call_result_rejects_scalar_argument_conversion():
    source = """
@pl.program
class UnknownCallResult:
    @pl.function
    def caller(self, value: pl.Scalar[pl.INDEX]):
        return self.consumer(self.source(value))

    @pl.function(type=pl.FunctionType.Inline)
    def consumer(self, value: pl.Scalar[pl.INT32]):
        return value

    @pl.function(type=pl.FunctionType.Inline)
    def source(self, value: pl.Scalar[pl.INDEX]):
        return self.source(value)
"""

    with pytest.raises(ParserTypeError, match="Cannot determine the return type of 'source'"):
        pl.parse_program(source)


@pytest.mark.parametrize("site", ["binding", "argument", "return"])
@pytest.mark.parametrize(
    ("source_dtype", "target_dtype", "accepted"),
    [
        ("INDEX", "INT32", True),
        ("INT32", "INDEX", True),
        ("UINT8", "INDEX", True),
        ("FP32", "FP32", True),
        ("INT64", "INT32", False),
        ("UINT32", "INT32", False),
        ("FP32", "INT32", False),
        ("BOOL", "INT32", False),
    ],
)
def test_scalar_annotation_contract_is_shared(site, source_dtype, target_dtype, accepted):
    declaration = ""
    if site == "binding":
        body = f"result: pl.Scalar[pl.{target_dtype}] = value\n        return result"
    elif site == "argument":
        body = "return self.callee(value)"
    else:
        declaration = f" -> pl.Scalar[pl.{target_dtype}]"
        body = "return value"
    # Keep caller first to exercise both signature collection and the shared
    # converter through the normal program parser entry point.
    source = f"""@pl.program
class Contract:
    @pl.function(type=pl.FunctionType.Inline)
    def caller(self, value: pl.Scalar[pl.{source_dtype}]){declaration}:
        {body}

    @pl.function(type=pl.FunctionType.Inline)
    def callee(self, value: pl.Scalar[pl.{target_dtype}]):
        return value
"""
    if not accepted:
        with pytest.raises(ParserTypeError, match="dtype"):
            pl.parse_program(source)
        return
    program = pl.parse_program(source)
    caller = program.get_function("caller")
    assert caller is not None
    results = []

    class Returns(ir.IRVisitor):
        def visit_return_stmt(self, op):
            results.extend(op.value)

    Returns().visit_stmt(caller.body)
    assert len(results) == 1
    assert results[0].type.dtype == getattr(DataType, target_dtype)
    ir.assert_structural_equal(program, pl.parse_program(program.as_python()), enable_auto_mapping=True)


def test_statement_inline_uses_its_own_argument_and_return_annotations():
    @pl.inline
    def narrow(value: pl.Scalar[pl.UINT8]) -> pl.Scalar[pl.INDEX]:
        return value

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.Inline)
        def main(self, value: pl.Scalar[pl.INDEX]) -> pl.Scalar[pl.INT32]:
            intermediate = narrow(value)
            return intermediate

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.Inline)
        def main(self, value: pl.Scalar[pl.INDEX]) -> pl.Scalar[pl.INT32]:
            intermediate = pl.cast(pl.cast(value, pl.UINT8), pl.INDEX)
            return pl.cast(intermediate, pl.INT32)

    ir.assert_structural_equal(Program, Expected, enable_auto_mapping=True)


def test_recursive_unannotated_result_is_not_relabelled_from_binding():
    source = """@pl.program
class Recursive:
    @pl.function(type=pl.FunctionType.Inline)
    def call(self, value: pl.Scalar[pl.INDEX]):
        result: pl.Scalar[pl.INT32] = self.call(value)
        return result
"""
    with pytest.raises(ParserTypeError, match="Cannot determine the return type"):
        pl.parse_program(source)


@pytest.mark.parametrize("form", ["pair", "(value, value)", "self.pair(value)"])
def test_tuple_return_converts_scalar_leaves_without_changing_tuple_structure(form):
    source = f"""@pl.program
class TupleReturns:
    @pl.function(type=pl.FunctionType.Inline)
    def caller(self, value: pl.Scalar[pl.INDEX]) -> tuple[pl.Scalar[pl.INT32], pl.Scalar[pl.INT32]]:
        pair = (value, value)
        return {form}

    @pl.function(type=pl.FunctionType.Inline)
    def pair(self, value: pl.Scalar[pl.INDEX]):
        return value, value
"""
    program = pl.parse_program(source)
    caller = program.get_function("caller")
    assert caller is not None
    casts = []

    class Casts(ir.IRVisitor):
        def visit_cast(self, op):
            scalar_type = op.type
            assert isinstance(scalar_type, ir.ScalarType)
            casts.append(scalar_type.dtype)

    Casts().visit_stmt(caller.body)
    assert casts == [DataType.INT32, DataType.INT32]
    ir.assert_structural_equal(program, pl.parse_program(program.as_python()), enable_auto_mapping=True)


@pytest.mark.parametrize("site", ["binding", "argument", "return"])
def test_narrowing_constant_retains_cast_when_the_value_does_not_fit(site):
    statements = {
        "binding": "value: pl.Scalar[pl.UINT8] = pl.const(256, pl.INDEX)\n        return value",
        "argument": "return self.callee(pl.const(256, pl.INDEX))",
        "return": "return pl.const(256, pl.INDEX)",
    }
    declaration = " -> pl.Scalar[pl.UINT8]" if site == "return" else ""
    program = pl.parse_program(f"""@pl.program
class Narrow:
    @pl.function(type=pl.FunctionType.Inline)
    def main(self){declaration}:
        {statements[site]}

    @pl.function(type=pl.FunctionType.Inline)
    def callee(self, value: pl.Scalar[pl.UINT8]):
        return value
""")
    # A UINT8-typed ConstInt(256) would lie about its value. Keep the actual
    # INDEX constant as the operand of a cast for downstream folding/codegen.
    casts = []

    class Casts(ir.IRVisitor):
        def visit_cast(self, op):
            casts.append(op)

    Casts().visit_program(program)
    assert len(casts) == 1
    assert isinstance(casts[0].operand, ir.ConstInt)
    assert casts[0].operand.value == 256
    assert casts[0].operand.dtype == DataType.INDEX


def test_out_of_range_source_constant_keeps_conversion_semantics():
    source = """@pl.program
class SourceConstant:
    @pl.function(type=pl.FunctionType.Inline)
    def callee(self, value: pl.Scalar[pl.INDEX]):
        return value

    @pl.function
    def caller(self):
        return self.callee(pl.const(255, pl.INT8))
"""
    program = pl.parse_program(source)
    printed = program.as_python()
    assert "pl.cast(pl.const(255, pl.INT8), pl.INDEX)" in printed
    assert "pl.const(255, pl.INDEX)" not in printed


def test_tuple_call_argument_converts_declared_scalar_elements():
    source = """@pl.program
class TupleArgument:
    @pl.function(type=pl.FunctionType.Inline)
    def callee(self, pair: pl.Tuple[pl.Scalar[pl.INT32]]):
        return pair[0]

    @pl.function
    def caller(self):
        return self.callee((pl.const(2**31, pl.INDEX),))
"""
    printed = pl.parse_program(source).as_python()
    assert "pl.cast(2147483648, pl.INT32)" in printed


@pytest.mark.parametrize("dtype", ["INDEX", "INT32"])
def test_scalar_output_conversion_preserves_caller_writeback(dtype):
    source = f"""@pl.program
class ScalarOutput:
    @pl.function
    def main(self) -> pl.Scalar[pl.{dtype}]:
        count = pl.const(0, pl.{dtype})
        self.set_count(count)
        return count

    @pl.function(type=pl.FunctionType.Inline)
    def set_count(self, count: pl.Out[pl.Scalar[pl.INDEX]]):
        count = 7
"""
    if dtype != "INDEX":
        with pytest.raises(ParserTypeError, match="Output scalar.*requires dtype index"):
            pl.parse_program(source)
        return
    program = pl.parse_program(source)
    program = passes.inline_functions()(program)
    program = passes.convert_to_ssa()(program)
    program = passes.simplify()(program)
    main = program.get_function("main")
    assert main is not None
    returns = []

    class Returns(ir.IRVisitor):
        def visit_return_stmt(self, op):
            returns.extend(op.value)

    Returns().visit_stmt(main.body)
    assert len(returns) == 1
    assert isinstance(returns[0], ir.ConstInt)
    assert returns[0].value == 7


def test_converted_constant_keeps_inline_tile_dimension_known():
    n = pl.dynamic("n")

    @pl.program
    class Dimensions:
        @pl.function
        def main(self, tile: pl.Tile[[4, 64], pl.FP32]):
            self.consume(pl.const(4, pl.INT32), tile)

        @pl.function(type=pl.FunctionType.Inline)
        def consume(self, n: pl.Scalar[pl.INDEX], tile: pl.Tile[[n, 64], pl.FP32]):
            _result = pl.add(tile, tile)

    # Inline argument validation runs before constant propagation. Its dimension
    # binding must see the converted 4 directly, without chasing a temporary.
    passes.inline_functions()(Dimensions)
