# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Inline substitution propagates actual layouts into cached operation types."""

import pypto.language as pl
import pytest
from pypto import ir, passes

_SLICE = ir.get_op("tensor.slice").name


def _slice_pitches(program):
    class Roots(ir.IRVisitor):
        def __init__(self):
            super().__init__()
            self.calls = []

        def visit_call(self, op):
            self.calls.append(op)

    roots = Roots()
    roots.visit_function(program.get_function("main"))
    # Traverse operands after the Python callback has returned. Re-entering the
    # C++ visitor from an active visit_call override suppresses that same
    # callback for nested calls, including slice inside tensor.adds.
    pending = list(reversed(roots.calls))
    pitches = []
    while pending:
        expression = pending.pop()
        if isinstance(expression, ir.Call):
            if expression.op.name == _SLICE:
                assert isinstance(expression.type, ir.TensorType)
                view = expression.type.tensor_view
                assert view is not None
                pitch = view.stride[0]
                assert isinstance(pitch, ir.ConstInt)
                pitches.append(pitch.value)
            pending.extend(reversed(expression.args))
        elif isinstance(expression, ir.MakeTuple):
            pending.extend(reversed(expression.elements))
    assert pitches, ir.python_print(program)
    return pitches


def test_inline_view_type_flows_through_local_aliases_and_returns():
    before = pl.parse_program("""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.Inline)
    def helper(self, x: pl.Tensor[[8, 256], pl.FP32]) -> pl.Tensor[[2, 8], pl.FP32]:
        first = pl.tensor.slice(x, [4, 16], [1, 2])
        alias = first
        return pl.tensor.slice(alias, [2, 8], [1, 2])

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, x: pl.Tensor[[8, 256], pl.FP32, pl.TensorView(stride=[320, 1])],
    ) -> pl.Tensor[[2, 8], pl.FP32]:
        result = self.helper(x)
        return result
""")

    expected = pl.parse_program("""
@pl.program
class Expected:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, x: pl.Tensor[[8, 256], pl.FP32, pl.TensorView(stride=[320, 1])],
    ) -> pl.Tensor[[2, 8], pl.FP32]:
        first = pl.tensor.slice(x, [4, 16], [1, 2])
        alias = first
        result = pl.tensor.slice(alias, [2, 8], [1, 2])
        return result
""")

    after = passes.inline_functions()(before)
    ir.assert_structural_equal(after, expected)
    assert _slice_pitches(after) == [320, 320]


def test_nested_inline_restores_the_outer_call_reinference_mode():
    before = pl.parse_program("""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.Inline)
    def inner(self, x: pl.Tensor[[8, 256], pl.FP32]) -> pl.Tensor[[4, 16], pl.FP32]:
        return pl.tensor.slice(x, [4, 16], [1, 2])

    @pl.function(type=pl.FunctionType.Inline)
    def outer(
        self, x: pl.Tensor[[8, 256], pl.FP32],
    ) -> tuple[pl.Tensor[[4, 16], pl.FP32], pl.Tensor[[2, 8], pl.FP32]]:
        first = self.inner(x)
        second = pl.tensor.slice(x, [2, 8], [2, 3])
        return first, second

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, x: pl.Tensor[[8, 256], pl.FP32, pl.TensorView(stride=[320, 1])],
    ) -> tuple[pl.Tensor[[4, 16], pl.FP32], pl.Tensor[[2, 8], pl.FP32]]:
        first, second = self.outer(x)
        return first, second
""")

    expected = pl.parse_program("""
@pl.program
class Expected:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, x: pl.Tensor[[8, 256], pl.FP32, pl.TensorView(stride=[320, 1])],
    ) -> tuple[pl.Tensor[[4, 16], pl.FP32], pl.Tensor[[2, 8], pl.FP32]]:
        inner_result = pl.tensor.slice(x, [4, 16], [1, 2])
        outer_second = pl.tensor.slice(x, [2, 8], [2, 3])
        first = inner_result
        second = outer_second
        return first, second
""")

    # The second slice is visited after the nested clone returns. Restoring
    # unconditionally to false would leave its formal-derived pitch at 256.
    after = passes.inline_functions()(before)
    ir.assert_structural_equal(after, expected)
    assert _slice_pitches(after) == [320, 320]


@pytest.mark.parametrize("reverse", [False, True], ids=["packed_first", "pitched_first"])
def test_inline_call_sites_keep_their_own_input_layouts(reverse):
    first, second = ("pitched", "packed") if reverse else ("packed", "pitched")
    before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.Inline)
    def helper(self, x: pl.Tensor[[8, 256], pl.FP32]) -> pl.Tensor[[4, 16], pl.FP32]:
        return pl.tensor.adds(pl.tensor.slice(x, [4, 16], [1, 2]), 1.0)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, packed: pl.Tensor[[8, 256], pl.FP32],
        pitched: pl.Tensor[[8, 256], pl.FP32, pl.TensorView(stride=[640, 1])],
    ) -> tuple[pl.Tensor[[4, 16], pl.FP32], pl.Tensor[[4, 16], pl.FP32]]:
        first = self.helper({first})
        second = self.helper({second})
        return first, second
""")

    expected = pl.parse_program(f"""
@pl.program
class Expected:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, packed: pl.Tensor[[8, 256], pl.FP32],
        pitched: pl.Tensor[[8, 256], pl.FP32, pl.TensorView(stride=[640, 1])],
    ) -> tuple[pl.Tensor[[4, 16], pl.FP32], pl.Tensor[[4, 16], pl.FP32]]:
        first = pl.tensor.adds(pl.tensor.slice({first}, [4, 16], [1, 2]), 1.0)
        second = pl.tensor.adds(pl.tensor.slice({second}, [4, 16], [1, 2]), 1.0)
        return first, second
""")

    # DeepClone already replaces x before the type-propagation visitor runs.
    # An unchanged Call pointer in that visit does not mean its type is current.
    after = passes.inline_functions()(before)
    ir.assert_structural_equal(after, expected)
    assert _slice_pitches(after) == ([640, 256] if reverse else [256, 640])


def _tile_load_types(program):
    loads = []

    class Loads(ir.IRVisitor):
        def visit_call(self, op):
            if op.op.name == ir.get_op("tile.load").name:
                assert isinstance(op.type, ir.TileType)
                loads.append(op.type)

    for function in program.functions.values():
        Loads().visit_function(function)
    return loads


def test_nested_slice_keeps_an_unchanged_explicit_tile_descriptor_for_reg_load():
    before = pl.parse_program("""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.Inline, auto_scope=False)
    def helper(self, x: pl.Tensor[[1, 64], pl.FP32]):
        tile: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec, pl.TileView(stride=[64, 1])] = (
            pl.tile.load(pl.tensor.slice(x, [1, 64], [0, 0]), [0, 0], [1, 64], [1, 64],
                         target_memory=pl.Mem.Vec)
        )
        with pl.reg_scope():
            lanes = pl.reg.load(tile, lanes=64)
            result = pl.reg.store(tile, value=pl.reg.add(lanes, lanes))
        return pl.tile.store(result, [0, 0], x)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, x: pl.InOut[pl.Tensor[[1, 64], pl.FP32, pl.TensorView(stride=[80, 1])]],
    ) -> pl.Tensor[[1, 64], pl.FP32]:
        with pl.spmd(1):
            updated = self.helper(x)
        return updated
""")

    expected = pl.parse_program("""
@pl.program
class Expected:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, x: pl.InOut[pl.Tensor[[1, 64], pl.FP32, pl.TensorView(stride=[80, 1])]],
    ) -> pl.Tensor[[1, 64], pl.FP32]:
        with pl.spmd(1):
            with pl.at(level=pl.Level.CORE_GROUP):
                tile: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec, pl.TileView(stride=[64, 1])] = (
                    pl.tile.load(pl.tensor.slice(x, [1, 64], [0, 0]), [0, 0], [1, 64], [1, 64],
                                 target_memory=pl.Mem.Vec)
                )
                with pl.reg_scope():
                    lanes = pl.reg.load(tile, lanes=64)
                    result = pl.reg.store(tile, value=pl.reg.add(lanes, lanes))
                updated = pl.tile.store(result, [0, 0], x)
        return updated
""")

    after = passes.inline_functions()(before)
    ir.assert_structural_equal(after, expected)
    # The nested tensor slice changes pitch, but loading fresh Vec storage
    # still infers the same Tile descriptor. Its explicit register contract stays.
    assert _slice_pitches(after) == [80]
    (tile_type,) = _tile_load_types(after)
    view = tile_type.tile_view
    assert view is not None
    assert all(
        isinstance(stride, ir.ConstInt) and stride.value == expected
        for stride, expected in zip(view.stride, [64, 1], strict=True)
    )


def test_nested_slice_updates_a_tile_descriptor_when_inferred_validity_changes():
    before = pl.parse_program("""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.Inline)
    def helper(self, x: pl.Tensor[[8, 64], pl.FP32]) -> pl.Tile[[4, 16], pl.FP32, pl.Mem.Vec]:
        tile: pl.Tile[[4, 16], pl.FP32, pl.Mem.Vec, pl.TileView(stride=[16, 1])] = (
            pl.tile.load(pl.tensor.slice(x, [4, 16], [0, 0], clamp=True),
                         [0, 0], [4, 16], [4, 16], target_memory=pl.Mem.Vec, clamp=True)
        )
        return tile

    @pl.function(type=pl.FunctionType.AIV)
    def main(
        self, x: pl.Tensor[[8, 64], pl.FP32, pl.TensorView(valid_shape=[2, 64])],
    ) -> pl.Tile[[4, 16], pl.FP32, pl.Mem.Vec]:
        return self.helper(x)
""")

    expected = pl.parse_program("""
@pl.program
class Expected:
    @pl.function(type=pl.FunctionType.AIV)
    def main(
        self, x: pl.Tensor[[8, 64], pl.FP32, pl.TensorView(valid_shape=[2, 64])],
    ) -> pl.Tile[[4, 16], pl.FP32, pl.Mem.Vec]:
        tile = pl.tile.load(pl.tensor.slice(x, [4, 16], [0, 0], clamp=True),
                            [0, 0], [4, 16], [4, 16], target_memory=pl.Mem.Vec, clamp=True)
        return tile
""")

    after = passes.inline_functions()(before)
    ir.assert_structural_equal(after, expected)
    # The actual source initializes only two rows. This changes load inference,
    # so retaining the helper's old full-valid descriptor would be incorrect.
    (tile_type,) = _tile_load_types(after)
    view = tile_type.tile_view
    assert view is not None
    assert all(
        isinstance(dim, ir.ConstInt) and dim.value == expected
        for dim, expected in zip(view.valid_shape, [2, 16], strict=True)
    )
    assert list(view.stride) == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
