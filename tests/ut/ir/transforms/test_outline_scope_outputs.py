# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Scope outputs follow external uses, including when that set is empty."""

import pypto.language as pl
import pytest
from pypto import ir, passes
from pypto.ir.printer import python_print
from pypto.language.parser.text_parser import parse as text_parse


def test_nested_scope_propagates_external_use():
    """A wrapper must pass the outer return's requirement to its direct child."""

    @pl.program
    class Before:
        @pl.function
        def main(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
            with pl.cluster():
                with pl.at(level=pl.Level.CORE_GROUP, name_hint="kernel"):
                    y = pl.add(x, x)
            return y

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
            y = pl.add(x, x)
            return y

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
            with pl.cluster():
                y = self.kernel(x)
            return y

    after = passes.outline_incore_scopes()(passes.convert_to_ssa()(Before))
    ir.assert_structural_equal(after, passes.convert_to_ssa()(Expected))


@pytest.mark.parametrize("nested", [False, True], ids=["function-body", "spmd-body"])
def test_terminal_scope_does_not_export_local_tile_alias(nested):
    """A local in-place result is not an output just because it aliases a write.

    Both a terminal function-body scope and a direct child of an SPMD wrapper
    have known-empty external value uses. The caller-owned store target still
    escapes through the independent store-output path.
    """

    @pl.program
    class Before:
        @pl.function
        def main(
            self,
            x: pl.Tensor[[16, 32], pl.FP32],
            out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
        ):
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="kernel"):
                tile = pl.load(x, [0, 0], [16, 32])
                padded = pl.tile.fillpad_inplace(tile)
                pl.store(padded, [0, 0], out)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            x: pl.Tensor[[16, 32], pl.FP32],
            out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
        ) -> pl.Tensor[[16, 32], pl.FP32]:
            tile = pl.load(x, [0, 0], [16, 32])
            padded = pl.tile.fillpad_inplace(tile)
            _stored = pl.store(padded, [0, 0], out)
            return out

    class WrapScope(ir.IRMutator):
        def visit_in_core_scope_stmt(self, op):
            return ir.SpmdScopeStmt(1, body=op, span=op.span)

    before = passes.convert_to_ssa()(Before)
    if nested:
        before = WrapScope().visit_program(before)
    after = passes.outline_incore_scopes()(before)
    actual_kernel = after.get_function("kernel")
    expected_kernel = passes.convert_to_ssa()(Expected).get_function("kernel")
    assert actual_kernel is not None
    assert expected_kernel is not None
    ir.assert_structural_equal(actual_kernel, expected_kernel)
    # A Tile declared as an InCore return would fail here, even if unused.
    passes.convert_tensor_to_tile_ops()(passes.outline_cluster_scopes()(after))


def test_terminal_scope_does_not_export_loop_local_write_alias():
    """A post-write binding defined inside a loop stays inside that loop."""

    @pl.program
    class Before:
        @pl.function
        def main(self, x: pl.Tensor[[16, 32], pl.FP32]):
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="kernel"):
                work = pl.create_tensor([16, 32], dtype=pl.FP32)
                for _i in pl.range(2):
                    _updated = pl.assemble(work, x, [0, 0])

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, x: pl.Tensor[[16, 32], pl.FP32]):
            work = pl.create_tensor([16, 32], dtype=pl.FP32)
            for _i in pl.range(2):
                _updated = pl.assemble(work, x, [0, 0])

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, x: pl.Tensor[[16, 32], pl.FP32]):
            self.kernel(x)

    after = passes.outline_incore_scopes()(passes.convert_to_ssa()(Before))
    ir.assert_structural_equal(after, passes.convert_to_ssa()(Expected))


def test_live_write_alias_remains_an_output():
    """A real outer use selects an SSA writer's result without any fallback."""

    @pl.program
    class Before:
        @pl.function
        def main(
            self, x: pl.Tensor[[16, 32], pl.FP32], dst: pl.Tensor[[16, 32], pl.FP32]
        ) -> pl.Tensor[[16, 32], pl.FP32]:
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="kernel"):
                updated = pl.assemble(dst, x, [0, 0])
            return updated

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self, dst: pl.Out[pl.Tensor[[16, 32], pl.FP32]], x: pl.Tensor[[16, 32], pl.FP32]
        ) -> pl.Tensor[[16, 32], pl.FP32]:
            _updated = pl.assemble(dst, x, [0, 0])
            return dst

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self, x: pl.Tensor[[16, 32], pl.FP32], dst: pl.Tensor[[16, 32], pl.FP32]
        ) -> pl.Tensor[[16, 32], pl.FP32]:
            updated = self.kernel(dst, x)
            return updated

    after = passes.outline_incore_scopes()(passes.convert_to_ssa()(Before))
    ir.assert_structural_equal(after, passes.convert_to_ssa()(Expected))


def _outline_layout_output(before, expected, use_submit):
    after = passes.outline_incore_scopes()(passes.convert_to_ssa()(before))
    # Expected already declares distinct SSA bindings, including the symbols in
    # parameter and return descriptors. Keep that contract independent of passes.
    ir.assert_structural_equal(after, expected)
    kernel = after.get_function("layout_kernel")
    main = after.get_function("main")
    assert kernel is not None and main is not None
    calls = [
        stmt.value
        for stmt in ir.flatten_to_stmts(main.body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, (ir.Call, ir.Submit))
        and stmt.value.op.name == kernel.name
    ]
    assert len(calls) == 1
    assert isinstance(calls[0], ir.Submit) == use_submit
    assert "__FREE_VAR" not in python_print(after, format=False)
    return kernel, main, calls[0]


def _layout_symbols(ty):
    assert isinstance(ty, ir.TensorType)
    view = ty.tensor_view
    assert view is not None
    variables: set[int] = set()

    class CollectLayoutVars(ir.IRVisitor):
        def visit_var(self, op):
            variables.add(op.unique_id)

        def visit_iter_arg(self, op):
            variables.add(op.unique_id)

    collector = CollectLayoutVars()
    for expr in [*view.stride, *view.valid_shape]:
        collector.visit_expr(expr)
    return variables


@pytest.mark.parametrize("scope_suffix", ["", " as tid"], ids=["call", "submit"])
@pytest.mark.parametrize(
    "metadata",
    ["stride=[W, 1]", "valid_shape=[8, W]"],
    ids=["stride-only", "valid-shape-only"],
)
def test_outlined_output_captures_layout_only_symbol(scope_suffix, metadata):
    """A fixed logical shape cannot bind a symbol that appears only in its layout."""
    # An alias preserves the partial valid region. A fixed-size store could
    # grow an unknown valid width, obscuring the type-only capture contract.
    before = text_parse(f"""
W = pl.dynamic("W")
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        source: pl.Tensor[[8, W], pl.FP32],
        work: pl.Tensor[[8, 256], pl.FP32, pl.TensorView({metadata})],
    ):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="layout_kernel"){scope_suffix}:
            result = work
        return result
""")
    assert isinstance(before, ir.Program)
    dispatch = (
        "result, tid = pl.submit(self.layout_kernel, W, work)"
        if scope_suffix
        else "result = self.layout_kernel(W, work)"
    )
    expected = pl.parse_program(f"""
W = pl.dynamic("W")
@pl.program(strict_ssa=True)
class Expected:
    @pl.function(type=pl.FunctionType.InCore)
    def layout_kernel(
        self, W: pl.Scalar[pl.INDEX],
        work: pl.Tensor[[8, 256], pl.FP32, pl.TensorView({metadata})],
    ) -> pl.Tensor[[8, 256], pl.FP32, pl.TensorView({metadata})]:
        result = work
        return work

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        source: pl.Tensor[[8, W], pl.FP32],
        work: pl.Tensor[[8, 256], pl.FP32, pl.TensorView({metadata})],
    ):
        {dispatch}
        return result
""")

    kernel, main, call = _outline_layout_output(before, expected, bool(scope_suffix))
    # The unused source supplies W at the caller; it need not become a tensor
    # argument to the outlined kernel. Its extent travels as an ordinary scalar.
    assert len(kernel.params) == 2
    assert isinstance(kernel.params[0].type, ir.ScalarType)
    source_type = main.params[0].type
    assert isinstance(source_type, ir.TensorType)
    source_width = source_type.shape[1]
    assert isinstance(source_width, ir.Var)
    assert call.args[0].same_as(source_width)
    callee_symbols = {kernel.params[0].unique_id}
    assert _layout_symbols(kernel.params[1].type) == callee_symbols
    assert _layout_symbols(kernel.return_types[0]) == callee_symbols
    result_type = call.type.types[0] if isinstance(call.type, ir.TupleType) else call.type
    assert _layout_symbols(result_type) == {source_width.unique_id}


@pytest.mark.parametrize("scope_suffix", ["", " as tid"], ids=["call", "submit"])
def test_outlined_slice_output_keeps_parent_pitch_binding(scope_suffix):
    """A real slice keeps W in its pitch after its logical width becomes 256."""
    before = text_parse(f"""
W = pl.dynamic("W")
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, source: pl.Tensor[[8, W], pl.FP32]):
        view = pl.tensor.slice(source, [8, 256], [0, 0])
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="layout_kernel"){scope_suffix}:
            value = pl.tile.full([1, 16], dtype=pl.FP32, value=0.0)
            view = pl.store(value, [1, 0], view)
        return view
""")
    assert isinstance(before, ir.Program)
    dispatch = (
        "result, tid = pl.submit(self.layout_kernel, W, view)"
        if scope_suffix
        else "result = self.layout_kernel(W, view)"
    )
    expected = pl.parse_program(f"""
W = pl.dynamic("W")
@pl.program(strict_ssa=True)
class Expected:
    @pl.function(type=pl.FunctionType.InCore)
    def layout_kernel(
        self, W: pl.Scalar[pl.INDEX],
        view: pl.Out[pl.Tensor[[8, 256], pl.FP32, pl.TensorView(stride=[W, 1])]],
    ) -> pl.Tensor[[8, 256], pl.FP32, pl.TensorView(stride=[W, 1])]:
        value = pl.tile.full([1, 16], dtype=pl.FP32, value=0.0)
        updated = pl.store(value, [1, 0], view)
        stored = updated
        return view

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, source: pl.Tensor[[8, W], pl.FP32]):
        view = pl.tensor.slice(source, [8, 256], [0, 0])
        {dispatch}
        return result
""")

    kernel, main, call = _outline_layout_output(before, expected, bool(scope_suffix))
    assert len(kernel.params) == 2
    assert isinstance(kernel.params[0].type, ir.ScalarType)
    tensor_type = kernel.params[1].type
    assert isinstance(tensor_type, ir.TensorType)
    assert [dim.value for dim in tensor_type.shape if isinstance(dim, ir.ConstInt)] == [8, 256]
    assert _layout_symbols(tensor_type) == {kernel.params[0].unique_id}
    source_type = main.params[0].type
    assert isinstance(source_type, ir.TensorType)
    source_width = source_type.shape[1]
    assert isinstance(source_width, ir.Var)
    assert call.args[0].same_as(source_width)
    result_type = call.type.types[0] if isinstance(call.type, ir.TupleType) else call.type
    assert _layout_symbols(result_type) == {source_width.unique_id}


@pytest.mark.parametrize("scope_suffix", ["", " as tid"], ids=["call", "submit"])
def test_outlined_layout_output_closes_tensor_dim_dependency(scope_suffix):
    """A tensor used only by a stride must precede the parameter that names it."""
    before = text_parse(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        state: pl.Tensor[[512], pl.INT32],
        work: pl.Tensor[
            [8, 256], pl.FP32,
            pl.TensorView(stride=[pl.tensor.dim(state, 0), 1])
        ],
    ):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="layout_kernel"){scope_suffix}:
            value = pl.tile.full([1, 16], dtype=pl.FP32, value=0.0)
            work = pl.store(value, [1, 0], work)
        return work
""")
    assert isinstance(before, ir.Program)
    dispatch = (
        "result, tid = pl.submit(self.layout_kernel, state, work)"
        if scope_suffix
        else "result = self.layout_kernel(state, work)"
    )
    expected = pl.parse_program(f"""
@pl.program(strict_ssa=True)
class Expected:
    @pl.function(type=pl.FunctionType.InCore)
    def layout_kernel(
        self,
        state: pl.Tensor[[512], pl.INT32],
        work: pl.Out[pl.Tensor[
            [8, 256], pl.FP32,
            pl.TensorView(stride=[pl.tensor.dim(state, 0), 1])
        ]],
    ) -> pl.Tensor[
        [8, 256], pl.FP32,
        pl.TensorView(stride=[pl.tensor.dim(state, 0), 1])
    ]:
        value = pl.tile.full([1, 16], dtype=pl.FP32, value=0.0)
        updated = pl.store(value, [1, 0], work)
        stored = updated
        return work

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        state: pl.Tensor[[512], pl.INT32],
        work: pl.Tensor[
            [8, 256], pl.FP32,
            pl.TensorView(stride=[pl.tensor.dim(state, 0), 1])
        ],
    ):
        {dispatch}
        return result
""")

    kernel, main, call = _outline_layout_output(before, expected, bool(scope_suffix))
    assert len(kernel.params) == 2
    assert kernel.params[0].name_hint.startswith("state")
    assert call.args[0].same_as(main.params[0])
    callee_symbols = {kernel.params[0].unique_id}
    assert _layout_symbols(kernel.params[1].type) == callee_symbols
    assert _layout_symbols(kernel.return_types[0]) == callee_symbols
    result_type = call.type.types[0] if isinstance(call.type, ir.TupleType) else call.type
    assert _layout_symbols(result_type) == {main.params[0].unique_id}


@pytest.mark.parametrize("scope_suffix", ["", " as tid"], ids=["call", "submit"])
def test_outlined_layout_symbol_requires_caller_binding(scope_suffix):
    """A stride is not an extra descriptor channel for an unbound symbol."""
    before = text_parse(f"""
W = pl.dynamic("W")
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, work: pl.Tensor[[8, 256], pl.FP32, pl.TensorView(stride=[W, 1])]
    ):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="layout_kernel"){scope_suffix}:
            value = pl.load(work, [1, 0], [1, 16])
""")
    assert isinstance(before, ir.Program)
    with pytest.raises(ValueError, match="no caller-side runtime binding"):
        passes.outline_incore_scopes()(passes.convert_to_ssa()(before))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
