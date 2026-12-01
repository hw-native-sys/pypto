# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for ExpandMixedKernel pass.

Tests use Before/Expected style with ir.assert_structural_equal. Cases that
produce ``MemorySpace.Bias``-typed tiles are still fully expressible in the DSL
via ``pl.move(target_memory=pl.MemorySpace.Bias)`` and explicit
``pl.Tile[..., pl.MemorySpace.Bias]`` annotations, so they too are verified
structurally.

Backend setup (Ascend950) is handled by the directory-level ``conftest.py``.
"""

import re

import pypto
import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import codegen, ir, passes
from pypto.ir.pass_manager import OptimizationStrategy, PassManager

# ---------------------------------------------------------------------------
# Shared helpers: program builders and pass invocation
# ---------------------------------------------------------------------------


_AUTO_PIPE_SETUP_OPS = {
    ir.get_op("system.reserve_buffer").name,
    ir.get_op("system.import_peer_buffer").name,
    ir.get_op("system.aic_initialize_pipe").name,
    ir.get_op("system.aiv_initialize_pipe").name,
}

_AUTO_TFREE_OPS = {
    ir.get_op("system.tfree_to_aic").name,
    ir.get_op("system.tfree_to_aiv").name,
}

_TILE_MOVE = ir.get_op("tile.move").name
_TILE_RESHAPE = ir.get_op("tile.reshape").name
_TILE_SET_VALIDSHAPE = ir.get_op("tile.set_validshape").name
_TILE_TRANSPOSE_VIEW = ir.get_op("tile.transpose_view").name
_TILE_TPOP_FROM_AIV = ir.get_op("tile.tpop_from_aiv").name
_TILE_TPUSH_TO_AIC = ir.get_op("tile.tpush_to_aic").name


def _expand_raw(program):
    """Run convert_to_ssa, infer_tile_memory_space then expand_mixed_kernel."""
    return passes.expand_mixed_kernel()(passes.infer_tile_memory_space()(passes.convert_to_ssa()(program)))


@pytest.mark.parametrize("column", [32, 16])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("distributed", [False, True])
def test_cube_store_seeds_vector_output_loop(column, nested, distributed):
    """A loop carries the output handle across the split, not the Cube computation (#3511)."""

    @pl.inline
    def write_half(data, half, y):
        chunk = pl.tile.slice(data, [16, 32], [half * 16, 0])
        y = pl.store(chunk, [half * 16, column], y)
        return y

    @pl.inline
    def write_quarters(data, half, y):
        for quarter in pl.range(2):
            row = half * 16 + quarter * 8
            chunk = pl.tile.slice(data, [8, 32], [row, 0])
            y = pl.store(chunk, [row, column], y)
        return y

    write = write_quarters if nested else write_half

    @pl.inline
    def compute(x, w, y):
        lhs_mat = pl.load(x, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        rhs_mat = pl.load(w, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        lhs = pl.move(lhs_mat, target_memory=pl.Mem.Left)
        rhs = pl.move(rhs_mat, target_memory=pl.Mem.Right)
        acc = pl.matmul(lhs, rhs)
        # The 64-column accumulator stores only columns [0, 32). Even with a
        # dynamic row, column 32 separates the writes and column 16 overlaps.
        prefix = pl.set_validshape(acc, 32, 32)
        y = pl.store(prefix, [0, 0], y)
        tail = pl.tile.slice(acc, [32, 32], [0, 32])
        data = pl.move(tail, target_memory=pl.Mem.Vec)
        for half in pl.range(2):
            y = write(data, half, y)
        return y

    if distributed:

        @pl.program
        class Distributed:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                x: pl.Tensor[[32, 64], pl.BF16],
                w: pl.Tensor[[64, 64], pl.BF16],
                y: pl.Out[pld.DistributedTensor[[32, 64], pl.BF16]],
            ) -> pld.DistributedTensor[[32, 64], pl.BF16]:
                return compute(x, w, y)

        before = Distributed
    else:

        @pl.program
        class Local:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                x: pl.Tensor[[32, 64], pl.BF16],
                w: pl.Tensor[[64, 64], pl.BF16],
                y: pl.Out[pl.Tensor[[32, 64], pl.BF16]],
            ) -> pl.Tensor[[32, 64], pl.BF16]:
                return compute(x, w, y)

        before = Local

    set_ready = "pl.system.set_intra_block(10, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)"
    wait_ready = "pl.system.wait_intra_block(10, pipe=pl.PipeType.MTE3, core_type=pl.KernelType.AIV)"
    output = "pld.DistributedTensor[[32, 64], pl.BF16]" if distributed else "pl.Tensor[[32, 64], pl.BF16]"
    params = f"x: pl.Tensor[[32, 64], pl.BF16], w: pl.Tensor[[64, 64], pl.BF16], y: pl.Out[{output}]"
    if nested:
        writes = f"""
            for quarter, (inner,) in pl.range(2, init_values=(outer,)):
                row = half * 16 + quarter * 8
                chunk = pl.tile.slice(data, [8, 32], [row, 0])
                stored = pl.store(chunk, [row, {column}], inner)
                block = pl.yield_(stored)
            updated = block"""
    else:
        writes = f"""
            chunk = pl.tile.slice(data, [16, 32], [half * 16, 0])
            stored = pl.store(chunk, [half * 16, {column}], outer)
            updated = stored"""

    expected = pl.parse_program(f"""
import pypto.language.distributed as pld
@pl.program
class Expected:
    @pl.function(type=pl.FunctionType.AIC)
    def main_aic(self, {params}):
        buf = pl.system.import_peer_buffer(name="main_c2v_slot_buffer", peer_func="main_aiv")
        pl.system.aic_initialize_pipe(buf, pl.const(0, pl.INT32), dir_mask=1, slot_size=4096, slot_num=2)
        lm = pl.load(x, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        rm = pl.load(w, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        lhs = pl.move(lm, target_memory=pl.Mem.Left)
        rhs = pl.move(rm, target_memory=pl.Mem.Right)
        acc = pl.matmul(lhs, rhs)
        prefix = pl.set_validshape(acc, 32, 32)
        written = pl.store(prefix, [0, 0], y)
        {set_ready if column < 32 else ""}
        tail = pl.tile.slice(acc, [32, 32], [0, 32])
        pl.tpush_to_aiv(tail, split=0)

    @pl.function(type=pl.FunctionType.AIV)
    def main_aiv(self, {params}) -> {output}:
        buf = pl.system.reserve_buffer(name="main_c2v_slot_buffer", size=8192, base=-1)
        pl.system.aiv_initialize_pipe(buf, pl.const(0, pl.INT32), dir_mask=1, slot_size=4096, slot_num=2)
        {wait_ready if column < 32 else ""}
        data: pl.Tile[[32, 32], pl.FP32, pl.Mem.Vec,
                      pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major)] = (
            pl.tpop_from_aic(split=0)
        )
        for half, (outer,) in pl.range(2, init_values=(y,)):{writes}
            result = pl.yield_(updated)
        pl.system.tfree_to_aic(data)
        return result

    @pl.function(type=pl.FunctionType.Group)
    def main(self, {params}) -> {output}:
        self.main_aic(x, w, y)
        self.main_aiv(x, w, y)
        return y
""")
    ir.assert_structural_equal(_expand_raw(before), expected)


@pytest.mark.parametrize(
    ("earlier_tile", "earlier_column", "cube_dest", "loop_seed"),
    [
        ("vec", 32, "y", "written"),
        ("vec", 0, "y", "written"),
        # Two tensor copies preserve the handle returned by the Cube store.
        ("vec", 32, "y", "alias"),
        ("vec", 0, "y", "alias"),
        ("vec", 32, "prior", "written"),
        ("cube", 32, "y", "written"),
        # Same allocation, different SSA seed. The loop already uses the parameter.
        ("cube", 32, "y", "y"),
        ("cube", 32, "y", "original_copy"),
    ],
)
def test_output_loop_seed_after_an_earlier_store(earlier_tile, earlier_column, cube_dest, loop_seed):
    """An earlier write must neither hide the Cube seed nor be replayed on the other core."""
    before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, x: pl.Tensor[[32, 32], pl.BF16],
             y: pl.Out[pl.Tensor[[32, 96], pl.BF16]]) -> pl.Tensor[[32, 96], pl.BF16]:
        mat = pl.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        lhs = pl.move(mat, target_memory=pl.Mem.Left)
        rhs = pl.move(mat, target_memory=pl.Mem.Right)
        cube = pl.matmul(lhs, rhs)
        vec = pl.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
        prior = pl.store({earlier_tile}, [0, {earlier_column}], y)
        written = pl.store(cube, [0, 0], {cube_dest})
        original_copy = y
        copied = written
        alias = copied
        for half in pl.range(2):
            chunk = pl.tile.slice(vec, [16, 32], [half * 16, 0])
            {loop_seed} = pl.store(chunk, [half * 16, 64], {loop_seed})
        return {loop_seed}
""")
    output = "pl.Tensor[[32, 96], pl.BF16]"
    params = f"x: pl.Tensor[[32, 32], pl.BF16], y: pl.Out[{output}]"
    prior_cube = "prior = pl.store(cube, [0, 32], y)" if earlier_tile == "cube" else ""
    prior_vec = f"prior = pl.store(vec, [0, {earlier_column}], y)" if earlier_tile == "vec" else ""
    overlaps = earlier_tile == "vec" and earlier_column == 0
    wait_done = "pl.system.wait_intra_block(11, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)"
    set_done = "pl.system.set_intra_block(11, pipe=pl.PipeType.MTE3, core_type=pl.KernelType.AIV)"
    set_ready = "pl.system.set_intra_block(10, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)"
    wait_ready = "pl.system.wait_intra_block(10, pipe=pl.PipeType.MTE3, core_type=pl.KernelType.AIV)"
    aliases = {"alias": "copied = y\n        alias = copied", "original_copy": "original_copy = y"}
    seed = loop_seed if loop_seed in aliases else "y"
    expected = pl.parse_program(f"""
@pl.program
class Expected:
    @pl.function(type=pl.FunctionType.AIC)
    def main_aic(self, {params}):
        mat = pl.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        lhs = pl.move(mat, target_memory=pl.Mem.Left)
        rhs = pl.move(mat, target_memory=pl.Mem.Right)
        cube = pl.matmul(lhs, rhs)
        {prior_cube}
        {wait_done if overlaps else ""}
        written = pl.store(cube, [0, 0], y)
        {set_ready if overlaps else ""}

    @pl.function(type=pl.FunctionType.AIV)
    def main_aiv(self, {params}) -> {output}:
        vec = pl.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
        {prior_vec}
        {set_done if overlaps else ""}
        {wait_ready if overlaps else ""}
        {aliases.get(loop_seed, "")}
        for half, (carry,) in pl.range(2, init_values=({seed},)):
            chunk = pl.tile.slice(vec, [16, 32], [half * 16, 0])
            stored = pl.store(chunk, [half * 16, 64], carry)
            result = pl.yield_(stored)
        return result

    @pl.function(type=pl.FunctionType.Group)
    def main(self, {params}) -> {output}:
        self.main_aic(x, y)
        self.main_aiv(x, y)
        return y
""")
    ir.assert_structural_equal(_expand_raw(before), expected)


@pytest.mark.parametrize("column", [32, 16])
def test_cube_store_seed_passes_through_loop_result(column):
    """A dynamic loop can return the same output handle after zero or more iterations."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            x: pl.Tensor[[32, 32], pl.BF16],
            y: pl.Out[pl.Tensor[[32, 64], pl.BF16]],
            count: pl.Scalar[pl.INDEX],
        ) -> pl.Tensor[[32, 64], pl.BF16]:
            mat = pl.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            lhs = pl.move(mat, target_memory=pl.Mem.Left)
            rhs = pl.move(mat, target_memory=pl.Mem.Right)
            product = pl.matmul(lhs, rhs)
            written = pl.store(product, [0, 0], y)
            vec = pl.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
            for i, (handle,) in pl.range(count, init_values=(written,)):
                if i < 2:
                    selected = pl.yield_(handle)
                else:
                    alias = handle
                    selected = pl.yield_(alias)
                passed = pl.yield_(selected)
            for half in pl.range(2):
                chunk = pl.tile.slice(vec, [16, 32], [half * 16, 0])
                passed = pl.store(chunk, [half * 16, column], passed)
            return passed

    if column < 32:
        after = _expand_raw(Before)
        text = ir.python_print(after)
        assert text.count("pl.system.set_intra_block(") == text.count("pl.system.wait_intra_block(") == 1
        assert text.count("pl.tile.store(") == 2
        return

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIC)
        def main_aic(
            self,
            x: pl.Tensor[[32, 32], pl.BF16],
            y: pl.Out[pl.Tensor[[32, 64], pl.BF16]],
            count: pl.Scalar[pl.INDEX],
        ):
            mat = pl.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            lhs = pl.move(mat, target_memory=pl.Mem.Left)
            rhs = pl.move(mat, target_memory=pl.Mem.Right)
            product = pl.matmul(lhs, rhs)
            written = pl.store(product, [0, 0], y)
            for i, (handle,) in pl.range(count, init_values=(written,)):
                if i < 2:
                    selected = pl.yield_(handle)
                else:
                    alias = handle
                    selected = pl.yield_(alias)
                _passed = pl.yield_(selected)

        @pl.function(type=pl.FunctionType.AIV)
        def main_aiv(
            self,
            x: pl.Tensor[[32, 32], pl.BF16],
            y: pl.Out[pl.Tensor[[32, 64], pl.BF16]],
            count: pl.Scalar[pl.INDEX],
        ) -> pl.Tensor[[32, 64], pl.BF16]:
            vec = pl.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
            for i, (handle,) in pl.range(count, init_values=(y,)):
                if i < 2:
                    selected = pl.yield_(handle)
                else:
                    alias = handle
                    selected = pl.yield_(alias)
                passed = pl.yield_(selected)
            for half, (dest,) in pl.range(2, init_values=(passed,)):
                chunk = pl.tile.slice(vec, [16, 32], [half * 16, 0])
                stored = pl.store(chunk, [half * 16, 32], dest)
                result = pl.yield_(stored)
            return result

        @pl.function(type=pl.FunctionType.Group)
        def main(
            self,
            x: pl.Tensor[[32, 32], pl.BF16],
            y: pl.Out[pl.Tensor[[32, 64], pl.BF16]],
            count: pl.Scalar[pl.INDEX],
        ) -> pl.Tensor[[32, 64], pl.BF16]:
            self.main_aic(x, y, count)
            self.main_aiv(x, y, count)
            return y

    ir.assert_structural_equal(_expand_raw(Before), Expected)


def test_cube_read_of_inout_before_vector_output_loop():
    """The Cube read touches the vector write region, so write disjointness alone is insufficient."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(self, y: pl.InOut[pl.Tensor[[32, 64], pl.BF16]]) -> pl.Tensor[[32, 64], pl.BF16]:
            mat = pl.load(y, [0, 32], [32, 32], target_memory=pl.Mem.Mat)
            lhs = pl.move(mat, target_memory=pl.Mem.Left)
            rhs = pl.move(mat, target_memory=pl.Mem.Right)
            product = pl.matmul(lhs, rhs)
            y = pl.store(product, [0, 0], y)
            data = pl.move(product, target_memory=pl.Mem.Vec)
            for half in pl.range(2):
                chunk = pl.tile.slice(data, [16, 32], [half * 16, 0])
                y = pl.store(chunk, [half * 16, 32], y)
            return y

    with pytest.raises(ValueError, match="Cube read.*AIV output write"):
        _expand_raw(Before)


@pytest.mark.parametrize("column", [32, 16])
def test_cube_store_in_tuple_loop_initializer(column):
    """Both tuple entries name y, so the loop may carry the shared output on AIV."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self, x: pl.Tensor[[32, 32], pl.BF16], y: pl.Out[pl.Tensor[[32, 64], pl.FP32]]
        ) -> pl.Tensor[[32, 64], pl.FP32]:
            mat = pl.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            lhs = pl.move(mat, target_memory=pl.Mem.Left)
            rhs = pl.move(mat, target_memory=pl.Mem.Right)
            product = pl.matmul(lhs, rhs)
            written = pl.store(product, [0, 0], y)
            vec = pl.move(product, target_memory=pl.Mem.Vec)
            for half, (dest,) in pl.range(2, init_values=((written, y)[0],)):
                chunk = pl.tile.slice(vec, [16, 32], [half * 16, 0])
                stored = pl.store(chunk, [half * 16, column], (dest, y)[0])
                result = pl.yield_(stored)
            return result

    after = _expand_raw(Before)
    aic = after.get_function("main_aic")
    aiv = after.get_function("main_aiv")
    assert aic is not None and aiv is not None
    cube = ir.python_print(aic)
    vec = ir.python_print(aiv)
    assert cube.count("pl.tile.store(") == vec.count("pl.tile.store(") == 1
    assert "pl.tile.matmul(" not in vec
    assert "pl.tile.tpush_to_aiv(" in cube and "pl.tile.tpop_from_aic(" in vec
    assert ("set_intra_block(pipe=pl.PipeType.FIX, event_id=10," in cube) == (column == 16)
    assert ("wait_intra_block(pipe=pl.PipeType.MTE3, event_id=10," in vec) == (column == 16)


@pytest.mark.parametrize("dual", [False, True])
def test_loop_gm_slot_orders_each_generation(dual):
    marker = 'pl.func_attr({"split_aiv": True, "split": pl.SplitMode.NONE})' if dual else ""
    before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, x: pl.Tensor[[16, 16], pl.FP16], slot: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
             out: pl.Out[pl.Tensor[[16, 16], pl.FP32]], count: pl.Scalar[pl.INDEX]
             ) -> pl.Tensor[[16, 16], pl.FP32]:
        {marker}
        mat = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        left = pl.move(mat, target_memory=pl.Mem.Left)
        right = pl.move(mat, target_memory=pl.Mem.Right)
        acc = pl.matmul(left, right)
        for i in pl.range(count):
            if i < 3:
                slot = pl.store(acc, [0, 0], slot)
                value = pl.load(slot, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
                out = pl.store(value, [0, 0], out)
        return out
""")
    after = _expand_raw(before)
    aic_func = after.get_function("main_aic")
    aiv_func = after.get_function("main_aiv")
    assert aic_func is not None and aiv_func is not None
    aic = ir.python_print(aic_func)
    aiv = ir.python_print(aiv_func)
    # Both ends must execute under the same loop and predicate. AIC waits for
    # credit before reusing the slot; AIV grants it after the previous MTE2 read.
    assert aic.index("for ") < aic.index("if ") < aic.index("pl.system.wait_intra_block(")
    assert aic.rindex("pl.system.wait_intra_block(") < aic.index("pl.tile.store(")
    assert aic.index("pl.tile.store(") < aic.index("pl.system.set_intra_block(")
    assert aiv.index("for ") < aiv.index("if ") < aiv.index("pl.system.set_intra_block(")
    assert (
        aiv.index("pl.system.set_intra_block(")
        < aiv.index("pl.system.wait_intra_block(")
        < aiv.index("pl.tile.load(")
    )
    assert aic.count("pl.system.set_intra_block(") == aic.count("pl.system.wait_intra_block(") == 1 + dual
    assert aiv.count("pl.system.set_intra_block(") == aiv.count("pl.system.wait_intra_block(") == 1
    assert "wait_intra_block(pipe=pl.PipeType.FIX, event_id=9," in aic
    assert "set_intra_block(pipe=pl.PipeType.FIX, event_id=8," in aic
    assert "set_intra_block(pipe=pl.PipeType.MTE2, event_id=9," in aiv
    assert "wait_intra_block(pipe=pl.PipeType.MTE2, event_id=8," in aiv
    if dual:
        assert "wait_intra_block(pipe=pl.PipeType.FIX, event_id=25," in aic
        assert "set_intra_block(pipe=pl.PipeType.FIX, event_id=24," in aic


def test_gm_fence_rejects_lane_dependent_producer():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            x: pl.Tensor[[16, 16], pl.FP16],
            slot: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            mat = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            left = pl.move(mat, target_memory=pl.Mem.Left)
            right = pl.move(mat, target_memory=pl.Mem.Right)
            acc = pl.matmul(left, right)
            if pl.tile.get_subblock_idx() == 0:
                slot = pl.store(acc, [0, 0], slot)
            value = pl.load(slot, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
            return pl.store(value, [0, 0], out)

    with pytest.raises(ValueError, match="common control"):
        _expand_raw(Before)


def test_two_gm_outputs_reusing_one_ready_flag_consume_each_signal():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            x: pl.Tensor[[16, 16], pl.FP16],
            a: pl.InOut[pl.Tensor[[16, 32], pl.FP32]],
            b: pl.InOut[pl.Tensor[[16, 32], pl.FP32]],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            mat = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            left = pl.move(mat, target_memory=pl.Mem.Left)
            right = pl.move(mat, target_memory=pl.Mem.Right)
            acc = pl.matmul(left, right)
            a = pl.store(acc, [0, 0], a)
            b = pl.store(acc, [0, 16], b)
            va = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
            vb = pl.load(b, [0, 16], [16, 16], target_memory=pl.Mem.Vec)
            return pl.store(pl.add(va, vb), [0, 0], out)

    after = _expand_raw(Before)
    for core, endpoints in (("aic", ["wait", "set"]), ("aiv", ["set", "wait"])):
        func = after.get_function(f"main_{core}")
        assert func is not None
        ops = [_get_stmt_op_name(stmt) for stmt in _flatten_top_level_stmts(func.body)]
        assert [op for op in ops if op and op.endswith("_intra_block")] == [
            f"system.{endpoint}_intra_block" for endpoint in endpoints * 2
        ]


def test_gm_dependency_through_simt_launch_result():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.SIMT)
        def touch(self, dst: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]):
            pl.simt.store(dst, (0, 0), pl.const(3.0, pl.FP32))

        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            x: pl.Tensor[[16, 16], pl.FP16],
            slot: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            mat = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            left = pl.move(mat, target_memory=pl.Mem.Left)
            right = pl.move(mat, target_memory=pl.Mem.Right)
            acc = pl.matmul(left, right)
            pl.store(acc, [0, 0], slot)
            updated = pl.simt.launch(self.touch, slot, block_dims=(32, 1, 1), result_param_indices=(0,))
            value = pl.load(updated, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
            result = pl.store(value, [0, 0], out)
            return result

    with pytest.raises(ValueError, match="Cannot establish a shared GM parameter"):
        _expand_raw(Before)


@pytest.mark.parametrize("peer_needs_handle", [False, True])
def test_gm_store_refines_valid_shape_on_producing_lane(peer_needs_handle):
    destination = "written" if peer_needs_handle else "y"
    before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, x: pl.Tensor[[16, 16], pl.FP16],
             y: pl.Out[pl.Tensor[[16, 32], pl.FP32, pl.TensorView(valid_shape=[16, 16])]]
             ) -> pl.Tensor[[16, 32], pl.FP32]:
        mat = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        left = pl.move(mat, target_memory=pl.Mem.Left)
        right = pl.move(mat, target_memory=pl.Mem.Right)
        acc = pl.matmul(left, right)
        vec = pl.move(acc, target_memory=pl.Mem.Vec)
        written = pl.store(acc, [0, 16], y)
        result = pl.store(vec, [0, 0], {destination})
        return result
""")
    if peer_needs_handle:
        with pytest.raises(ValueError, match="Cannot bind GM store result to a different view"):
            _expand_raw(before)
    else:
        text = ir.python_print(_expand_raw(before))
        assert text.count("pl.tile.store(") == 2
        assert "_intra_block(" not in text


@pytest.mark.parametrize(
    ("cube_column", "vector_column", "last_column", "overlap"),
    [(16, 32, 48, False), (32, 16, 48, False), (16, 32, 0, True), (32, 16, 40, True)],
    ids=["contiguous", "interleaved", "overlap", "interleaved_partial_overlap"],
)
def test_multiple_store_sites_after_a_fifo(cube_column, vector_column, last_column, overlap):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self, x: pl.Tensor[[16, 16], pl.FP16], y: pl.Out[pl.Tensor[[16, 64], pl.FP32]]
        ) -> pl.Tensor[[16, 64], pl.FP32]:
            mat = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            left = pl.move(mat, target_memory=pl.Mem.Left)
            right = pl.move(mat, target_memory=pl.Mem.Right)
            acc = pl.matmul(left, right)
            vec = pl.move(acc, target_memory=pl.Mem.Vec)
            pl.store(acc, [0, 0], y)
            pl.store(acc, [0, cube_column], y)
            pl.store(vec, [0, vector_column], y)
            result = pl.store(vec, [0, last_column], y)
            return result

    if overlap:
        with pytest.raises(ValueError, match="existing cross-core protocol"):
            _expand_raw(Before)
        return
    text = ir.python_print(_expand_raw(Before))
    assert text.count("pl.tile.store(") == 4
    assert "pl.tile.tpop_from_aic(" in text
    assert "_intra_block(" not in text


def test_gm_read_when_the_full_vec_snapshot_exceeds_capacity():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            x: pl.Tensor[[128, 16], pl.FP16],
            w: pl.Tensor[[16, 128], pl.FP16],
            scratch: pl.InOut[pl.Tensor[[512, 128], pl.FP32]],
            out: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
        ) -> pl.Tensor[[16, 128], pl.FP32]:
            xm = pl.load(x, [0, 0], [128, 16], target_memory=pl.Mem.Mat)
            wm = pl.load(w, [0, 0], [16, 128], target_memory=pl.Mem.Mat)
            left = pl.move(xm, target_memory=pl.Mem.Left)
            right = pl.move(wm, target_memory=pl.Mem.Right)
            acc = pl.matmul(left, right)
            scratch = pl.store(acc, [0, 0], scratch)
            scratch = pl.store(acc, [128, 0], scratch)
            scratch = pl.store(acc, [256, 0], scratch)
            scratch = pl.store(acc, [384, 0], scratch)
            value = pl.load(scratch, [384, 0], [16, 128], target_memory=pl.Mem.Vec)
            return pl.store(value, [0, 0], out)

    _assert_gm_publication(_expand_raw(Before), 4)


def _gm_handle_program(binding, operand="slot", columns=16):
    return pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, x: pl.Tensor[[16, 16], pl.FP16], slot: pl.InOut[pl.Tensor[[16, {columns}], pl.FP32]],
             other: pl.Tensor[[16, {columns}], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
             choose: pl.Scalar[pl.BOOL]) -> pl.Tensor[[16, 16], pl.FP32]:
        mat = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        left = pl.move(mat, target_memory=pl.Mem.Left)
        right = pl.move(mat, target_memory=pl.Mem.Right)
        acc = pl.matmul(left, right)
        written = pl.store(acc, [0, 0], slot)
        {binding}
        value = pl.load({operand}, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
        result = pl.store(value, [0, 0], out)
        return result
""")


@pytest.mark.parametrize(
    ("binding", "operand"),
    [
        ("if choose:\n            source = written\n        else:\n            source = other", "source"),
        ("", "(written, other)[0]"),
        ("pair = (written, other)", "pair[0]"),
        ("_pair = (written, other)", "other"),
        ("pair = (written, other)\n        alias = pair\n        source = alias[0]", "source"),
        ("pair = (written, pl.create_tensor([16, 16], pl.FP32))", "pair[1]"),
        ("", "(written, pl.tensor.read(other, [0, 0]))[0]"),
        (
            "if choose:\n            source = pl.yield_((written, other)[0])"
            "\n        else:\n            source = pl.yield_(other)",
            "source",
        ),
        (
            "for i, (carry,) in pl.range(1, init_values=((written, other)[0],)):"
            "\n            source = pl.yield_(carry)",
            "source",
        ),
        (
            "for i, (carry,) in pl.range(1, init_values=(other,)):"
            "\n            source = pl.yield_((written, other)[0])",
            "source",
        ),
        (
            "for i, (carry,) in pl.range(2, init_values=(slot,)):"
            "\n            _read = pl.load((carry, carry)[0], [0, 0], [16, 16], target_memory=pl.Mem.Vec)"
            "\n            source = pl.yield_(other)",
            "source",
        ),
    ],
    ids=[
        "conditional",
        "inline_projection",
        "bound_tuple",
        "independent_parameter",
        "tuple_alias",
        "fresh_tuple_element",
        "inline_scalar_call",
        "branch_yield",
        "loop_init",
        "loop_yield",
        "changing_carry",
    ],
)
def test_gm_fence_tracks_consumer_address(binding, operand):
    before = _gm_handle_program(binding, operand)
    if operand == "other":
        assert "_intra_block(" not in ir.python_print(_expand_raw(before))
        return
    with pytest.raises(ValueError, match="shared GM parameter"):
        _expand_raw(before)


@pytest.mark.parametrize(
    ("binding", "operand"),
    [
        ("_pair = (written, other)", "slot"),
        ("pair = (written, other)\n        _projected = pair[0]", "slot"),
        ("_pair = (written, pl.tensor.read(other, [0, 0]))", "slot"),
        (
            "if choose:\n            _pair = pl.yield_((written, other))"
            "\n        else:\n            _pair = pl.yield_((other, written))",
            "slot",
        ),
        ("pair = (written, slot)", "pair[0]"),
        ("", "(written, slot)[1]"),
        ("pair = (written, slot)\n        nested = (choose, pair)\n        alias = nested[1][0]", "alias"),
        (
            "if choose:\n            pair = pl.yield_((written, slot))"
            "\n        else:\n            pair = pl.yield_((slot, written))",
            "pair[0]",
        ),
    ],
    ids=[
        "unused_pack",
        "unused_projection",
        "other_operand_read",
        "unused_branch_result",
        "same_buffer",
        "same_buffer_inline",
        "same_buffer_nested",
        "same_buffer_branch",
    ],
)
@pytest.mark.parametrize("columns", [16, 32], ids=["direct", "gm"])
def test_gm_packing_preserves_parameter_load(binding, operand, columns):
    after = _expand_raw(_gm_handle_program(binding, operand, columns))
    if columns == 32:
        _assert_gm_publication(after, 1)
        aiv = after.get_function("main_aiv")
        assert aiv is not None
        assert "pl.tile.load(slot" in ir.python_print(aiv)
    else:
        text = ir.python_print(after)
        assert text.count("pl.tile.tpush_to_aiv(") == text.count("pl.tile.tpop_from_aic(") == 1
        assert "_intra_block(" not in text


@pytest.mark.parametrize(
    "binding",
    [
        "_pair = (other, pl.tensor.read(written, [0, 0]))",
        "pair = (written, other)\n        nested = (pair, other)\n        contained = nested[0]"
        "\n        pl.system.cacheinvalid(contained[0], [1, 1], [0, 0])",
        "pair = (written, slot)\n        pl.system.cacheinvalid(pair[0], [1, 1], [0, 0])",
        "pair = (written, other)\n        if choose:"
        "\n            _scalar = pl.yield_(pl.tensor.read(pair[0], [0, 0]))"
        "\n        else:\n            _scalar = pl.yield_(pl.const(0.0, pl.FP32))",
    ],
    ids=["nested_call_operand", "opaque_use_of_packed_handle", "opaque_use_of_same_buffer", "scalar_yield"],
)
def test_gm_packed_operand_escapes_at_call(binding):
    with pytest.raises(ValueError, match="shared GM parameter"):
        _expand_raw(_gm_handle_program(binding))


@pytest.mark.parametrize(
    "consumer",
    [
        """for i, (carry,) in pl.range(count, init_values=(pair[0],)):
            value = pl.load(carry, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
            pl.store(value, [0, 0], out)
            result = pl.yield_(carry)
        return result""",
        """for carry, i in pl.while_(init_values=(pair[1], 0)):
            pl.cond(i < count)
            value = pl.load(carry, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
            pl.store(value, [0, 0], out)
            result, _step = pl.yield_(carry, i + 1)
        return result""",
        """value = pl.load(slot, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
        pl.store(value, [0, 0], out)
        return pair[0]""",
    ],
    ids=["for_initializer", "while_initializer", "return_projection"],
)
def test_same_gm_projection_in_live_control_flow_reaches_pto_codegen(consumer):
    before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, x: pl.Tensor[[16, 16], pl.FP16], slot: pl.InOut[pl.Tensor[[16, 32], pl.FP32]],
             out: pl.Out[pl.Tensor[[16, 16], pl.FP32]], choose: pl.Scalar[pl.BOOL],
             count: pl.Scalar[pl.INDEX]) -> pl.Tensor[[16, 32], pl.FP32]:
        mat = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        left = pl.move(mat, target_memory=pl.Mem.Left)
        right = pl.move(mat, target_memory=pl.Mem.Right)
        written = pl.store(pl.matmul(left, right), [0, 0], slot)
        if choose:
            pair = pl.yield_((written, slot))
        else:
            pair = pl.yield_((slot, written))
        {consumer}
""")
    after = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(before)
    text = ir.python_print(after)
    assert "set_intra_block(pipe=pl.PipeType.FIX, event_id=8," in text
    assert "wait_intra_block(pipe=pl.PipeType.MTE2, event_id=8," in text
    kernels = [
        func
        for func in after.functions.values()
        if func.func_type in (ir.FunctionType.AIC, ir.FunctionType.AIV)
    ]
    pto = codegen.PTOCodegen().generate(ir.Program(kernels, after.name, after.span))
    assert "pto.tload" in pto and "pto.tstore" in pto


def test_explicit_nz_gather_keeps_the_producer_tile():
    """Fused NZ producers cross into ordinary Mat slots without a second TMOV."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            weight: pl.Tensor[[256, 128], pl.UINT8],
        ):
            # Model the InCore region provenance stamped by OutlineIncoreScopes.
            pl.func_attr({"split_aiv": True})
            for aiv_id in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                packed = pl.reinterpret_view(pl.load(weight, [aiv_id * 128, 0], [128, 128]), pl.FP4E2M1X2)
                weight_nz = pl.cast(packed, pl.FP8E4M3FN, layout=pl.NZ)
                gathered = pl.tile.aic_gather(weight_nz)
            _placed = pl.tile.move(gathered, target_memory=pl.Mem.Right)

    after = _expand_raw(Before)
    aiv = after.get_function("main_aiv")
    aic = after.get_function("main_aic")
    assert aiv is not None and aic is not None
    aiv_stmts = _flatten_top_level_stmts(aiv.body)
    pushes = [
        stmt.expr
        for stmt in aiv_stmts
        if isinstance(stmt, ir.EvalStmt)
        and isinstance(stmt.expr, ir.Call)
        and _get_stmt_op_name(stmt) == _TILE_TPUSH_TO_AIC
    ]
    assert len(pushes) == 1
    source = pushes[0].args[0]
    assert isinstance(source, ir.Var)
    assert isinstance(source.type, ir.TileType)
    assert source.name_hint.startswith("weight_nz")
    assert source.type.get_effective_tile_view().compact == pl.CompactMode.null
    assert not any(_get_stmt_op_name(stmt) == _TILE_MOVE for stmt in aiv_stmts)
    pops = [
        stmt.value
        for stmt in _flatten_top_level_stmts(aic.body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and _get_stmt_op_name(stmt) == _TILE_TPOP_FROM_AIV
    ]
    assert len(pops) == 1
    assert isinstance(pops[0].type, ir.TileType)
    assert pops[0].type.get_effective_tile_view().compact == pl.CompactMode.null
    # Two logical [128,256] FP8 lane payloads fill one L1 [256,256] slot.
    for function in (aiv, aic):
        initializers = [
            stmt.expr
            for stmt in _flatten_top_level_stmts(function.body)
            if isinstance(stmt, ir.EvalStmt)
            and isinstance(stmt.expr, ir.Call)
            and _get_stmt_op_name(stmt)
            in {ir.get_op("system.aic_initialize_pipe").name, ir.get_op("system.aiv_initialize_pipe").name}
        ]
        assert len(initializers) == 1
        assert initializers[0].kwargs["slot_size"] == 65536
    ir.assert_structural_equal(after, passes.expand_mixed_kernel()(after))


def test_mixed_pipe_propagates_ptoas_planning_and_buffer_sync_options():
    """Both initializers in an InCore mixed kernel opt in; outlined peers keep both options."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(self, x: pl.Tensor[[16, 128], pl.BF16], y: pl.Tensor[[128, 128], pl.BF16]):
            c2v_import = pl.import_peer_buffer(name="c2v", peer_func="")
            pl.aic_initialize_pipe(
                c2v_import,
                pl.const(0, pl.INT32),
                dir_mask=1,
                slot_size=512,
                slot_num=2,
                ptoas_plan_memory=True,
                ptoas_buffer_id_sync=True,
            )
            c2v_local = pl.reserve_buffer(name="c2v", size=1024, base=pl.AUTO)
            pl.aiv_initialize_pipe(
                c2v_local,
                pl.const(0, pl.INT32),
                dir_mask=1,
                slot_size=512,
                slot_num=2,
                ptoas_plan_memory=True,
                ptoas_buffer_id_sync=True,
            )
            x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.Mem.Mat)
            x_left = pl.move(x_mat, target_memory=pl.Mem.Left)
            y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.Mem.Mat)
            y_right = pl.move(y_mat, target_memory=pl.Mem.Right)
            _acc = pl.matmul(x_left, y_right)

    after = _expand_raw(Before)
    for name, buffer_op in (
        ("main_aic", "system.import_peer_buffer"),
        ("main_aiv", "system.reserve_buffer"),
    ):
        function = after.get_function(name)
        assert function is not None
        attrs = dict(function.attrs)
        assert attrs.get("ptoas_plan_memory") is True
        assert attrs.get("ptoas_buffer_id_sync") is True
        buffers = [
            stmt.value
            for stmt in _flatten_top_level_stmts(function.body)
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and _get_stmt_op_name(stmt) in _AUTO_PIPE_SETUP_OPS
        ]
        assert len(buffers) == 1
        assert buffers[0].op.name == buffer_op
        assert buffers[0].kwargs["name"] == "c2v"
        if name == "main_aic":
            assert buffers[0].kwargs["peer_func"] == "main_aiv"


def test_nested_mixed_pipe_options_override_existing_false_attributes():
    """Nested pipe requests are module-wide even when the input function has false attributes."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            x: pl.Tensor[[16, 128], pl.BF16],
            y: pl.Tensor[[128, 128], pl.BF16],
            enabled: pl.Scalar[pl.BOOL],
        ):
            pl.func_attr({"ptoas_plan_memory": False, "ptoas_buffer_id_sync": False})
            c2v_import = pl.import_peer_buffer(name="c2v", peer_func="")
            c2v_local = pl.reserve_buffer(name="c2v", size=1024, base=pl.AUTO)
            pl.aic_initialize_pipe(c2v_import, dir_mask=1, slot_size=512)
            pl.aiv_initialize_pipe(c2v_local, dir_mask=1, slot_size=512)
            if enabled:
                extra_import = pl.import_peer_buffer(name="extra")
                extra_local = pl.reserve_buffer(name="extra", size=1024, base=pl.AUTO)
                pl.aic_initialize_pipe(
                    extra_import,
                    dir_mask=1,
                    slot_size=512,
                    id=1,
                    ptoas_plan_memory=True,
                    ptoas_buffer_id_sync=True,
                )
                pl.aiv_initialize_pipe(
                    extra_local,
                    dir_mask=1,
                    slot_size=512,
                    id=1,
                    ptoas_plan_memory=True,
                    ptoas_buffer_id_sync=True,
                )
            x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.Mem.Mat)
            x_left = pl.move(x_mat, target_memory=pl.Mem.Left)
            y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.Mem.Mat)
            y_right = pl.move(y_mat, target_memory=pl.Mem.Right)
            _acc = pl.matmul(x_left, y_right)

    after = _expand_raw(Before)
    for name, buffer_op in (
        ("main_aic", "system.import_peer_buffer"),
        ("main_aiv", "system.reserve_buffer"),
    ):
        function = after.get_function(name)
        assert function is not None
        attrs = dict(function.attrs)
        assert attrs["ptoas_plan_memory"] is True
        assert attrs["ptoas_buffer_id_sync"] is True
        (branch,) = (stmt for stmt in _flatten_top_level_stmts(function.body) if isinstance(stmt, ir.IfStmt))
        (buffer,) = (
            stmt.value
            for stmt in _flatten_top_level_stmts(branch.then_body)
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and _get_stmt_op_name(stmt) in _AUTO_PIPE_SETUP_OPS
        )
        assert buffer.op.name == buffer_op
        assert buffer.kwargs["name"] == "extra"
        if name == "main_aic":
            assert buffer.kwargs["peer_func"] == "main_aiv"


@pytest.mark.parametrize("option", ["ptoas_plan_memory", "ptoas_buffer_id_sync"])
def test_mixed_pipe_rejects_disagreeing_ptoas_options(option):
    """PTOAS options are group-wide and must agree across AIC and AIV."""

    plan_memory_aic = option == "ptoas_plan_memory"
    buffer_sync_aic = option == "ptoas_buffer_id_sync"

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(self, x: pl.Tensor[[16, 128], pl.BF16], y: pl.Tensor[[128, 128], pl.BF16]):
            c2v_import = pl.import_peer_buffer(name="c2v", peer_func="")
            pl.aic_initialize_pipe(
                c2v_import,
                pl.const(0, pl.INT32),
                dir_mask=1,
                slot_size=512,
                ptoas_plan_memory=plan_memory_aic,
                ptoas_buffer_id_sync=buffer_sync_aic,
            )
            c2v_local = pl.reserve_buffer(name="c2v", size=4096, base=pl.AUTO)
            pl.aiv_initialize_pipe(c2v_local, pl.const(0, pl.INT32), dir_mask=1, slot_size=512)
            x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.Mem.Mat)
            x_left = pl.move(x_mat, target_memory=pl.Mem.Left)
            y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.Mem.Mat)
            y_right = pl.move(y_mat, target_memory=pl.Mem.Right)
            _acc = pl.matmul(x_left, y_right)

    with pytest.raises(ValueError, match=f"Mixed kernel initializers must agree on {option}"):
        _expand_raw(Before)


@pytest.mark.parametrize(
    ("layout", "out_rows", "out_cols"),
    [(pl.TileLayout.row_major, 64, 4), (pl.TileLayout.col_major, 4, 64)],
)
def test_explicit_mx_scale_gather_carrier(layout, out_rows, out_cols):
    """Logical A rows and B columns both travel as contiguous row/row bands."""
    if layout == pl.TileLayout.row_major:

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                scale: pl.Tile[
                    [32, 4],
                    pl.FP8E8M0,
                    pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32),
                ],
            ):
                pl.func_attr({"split": pl.SplitMode.UP_DOWN, "split_aiv": True})
                gathered = pl.tile.aic_gather(scale, split=1)
                _placed = pl.tile.move(gathered, target_memory=pl.Mem.LeftScale)
    else:

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                scale: pl.Tile[
                    [4, 32],
                    pl.FP8E8M0,
                    pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32),
                ],
            ):
                pl.func_attr({"split": pl.SplitMode.LEFT_RIGHT, "split_aiv": True})
                gathered = pl.tile.aic_gather(scale, split=2)
                _placed = pl.tile.move(gathered, target_memory=pl.Mem.RightScale)

    ir.assert_structural_equal(Before, pl.parse_program(ir.python_print(Before)))
    after = passes.expand_mixed_kernel()(Before)
    ir.assert_structural_equal(after, passes.expand_mixed_kernel()(after))
    ir.assert_structural_equal(after, pl.parse_program(ir.python_print(after)))
    pushes, pops = [], []
    for function in after.functions.values():
        for stmt in _flatten_top_level_stmts(function.body):
            if _get_stmt_op_name(stmt) == _TILE_TPUSH_TO_AIC:
                assert isinstance(stmt, ir.EvalStmt)
                pushes.append(stmt.expr)
            elif _get_stmt_op_name(stmt) == _TILE_TPOP_FROM_AIV:
                assert isinstance(stmt, ir.AssignStmt)
                pops.append(stmt.value)
    assert len(pushes) == len(pops) == 1
    assert pushes[0].kwargs["split"] == pops[0].kwargs["split"] == 1
    assert _const_tile_shape(pushes[0].args[0].type) == [32, 4]
    assert _const_tile_shape(pops[0].type) == [out_rows, out_cols]
    assert pushes[0].args[0].type.get_effective_tile_view().blayout == pl.TileLayout.row_major
    assert pops[0].type.get_effective_tile_view().blayout == layout


@pytest.mark.parametrize(
    ("rows", "valid_rows", "message"),
    [
        (32, 16, "fully valid per-lane scale boxes"),
        (17, 17, "requires complete 16x2"),
    ],
)
def test_explicit_mx_scale_gather_rejects_unsupported_boxes(rows, valid_rows, message):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            scale: pl.Tile[
                [rows, 4],
                pl.FP8E8M0,
                pl.Mem.Vec,
                pl.TileView(
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.row_major,
                    fractal=32,
                    valid_shape=[valid_rows, 4],
                ),
            ],
        ):
            pl.func_attr({"split_aiv": True})
            gathered = pl.tile.aic_gather(scale, split=1)
            _placed = pl.tile.move(gathered, target_memory=pl.Mem.LeftScale)

    with pytest.raises(ValueError, match=message):
        passes.expand_mixed_kernel()(Before)


def test_explicit_mx_scale_gather_rejects_group_axis():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            scale: pl.Tile[
                [32, 4],
                pl.FP8E8M0,
                pl.Mem.Vec,
                pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32),
            ],
        ):
            pl.func_attr({"split_aiv": True})
            gathered = pl.tile.aic_gather(scale, split=2)
            _placed = pl.tile.move(gathered, target_memory=pl.Mem.LeftScale)

    with pytest.raises(ValueError, match="splitting the scale-group axis"):
        passes.expand_mixed_kernel()(Before)


def _get_stmt_op_name(stmt):
    """Return the op name for AssignStmt/EvalStmt calls, or empty string."""
    if (
        isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and isinstance(stmt.value.op, ir.Op)
    ):
        return stmt.value.op.name
    if isinstance(stmt, ir.EvalStmt) and isinstance(stmt.expr, ir.Call) and isinstance(stmt.expr.op, ir.Op):
        return stmt.expr.op.name
    return ""


def _flatten_top_level_stmts(body):
    """Return top-level statements as a Python list."""
    if isinstance(body, ir.SeqStmts):
        return list(body.stmts)
    return [body]


def _const_tile_shape(tile_type):
    """Return a statically shaped tile's dimensions as integers."""
    shape = []
    for dim in tile_type.shape:
        assert isinstance(dim, ir.ConstInt)
        shape.append(dim.value)
    return shape


def _make_stmt_body(stmts, span):
    """Rebuild a body from a top-level statement list."""
    if not stmts:
        return ir.SeqStmts([], span)
    if len(stmts) == 1:
        return stmts[0]
    return ir.SeqStmts(stmts, span)


def _strip_auto_tfree_from_stmt(stmt):
    """Strip auto-generated tfree statements recursively."""
    if _get_stmt_op_name(stmt) in _AUTO_TFREE_OPS:
        return None
    if isinstance(stmt, ir.ForStmt):
        new_body = _strip_auto_tfree_from_body(stmt.body)
        return ir.ForStmt(
            stmt.loop_var,
            stmt.start,
            stmt.stop,
            stmt.step,
            stmt.iter_args,
            new_body,
            stmt.return_vars,
            stmt.span,
            stmt.kind,
            stmt.attrs,
        )
    if isinstance(stmt, ir.IfStmt):
        new_then = _strip_auto_tfree_from_body(stmt.then_body)
        new_else = _strip_auto_tfree_from_body(stmt.else_body) if stmt.else_body is not None else None
        return ir.IfStmt(stmt.condition, new_then, new_else, stmt.return_vars, stmt.span)
    if isinstance(stmt, ir.WhileStmt):
        new_body = _strip_auto_tfree_from_body(stmt.body)
        return ir.WhileStmt(stmt.condition, stmt.iter_args, new_body, stmt.return_vars, stmt.span)
    return stmt


def _strip_auto_tfree_from_body(body):
    """Strip auto-generated tfree statements from a statement body."""
    rebuilt = []
    for stmt in _flatten_top_level_stmts(body):
        new_stmt = _strip_auto_tfree_from_stmt(stmt)
        if new_stmt is not None:
            rebuilt.append(new_stmt)
    return _make_stmt_body(rebuilt, body.span)


def _strip_auto_pipe_setup_function(func):
    """Strip auto-generated pipe setup prologue from AIC/AIV functions for legacy comparisons."""
    if func.func_type not in (pl.FunctionType.AIC, pl.FunctionType.AIV):
        return func
    stmts = _flatten_top_level_stmts(func.body)
    index = 0
    while index < len(stmts) and _get_stmt_op_name(stmts[index]) in _AUTO_PIPE_SETUP_OPS:
        index += 1
    if index == 0:
        body = _strip_auto_tfree_from_body(func.body)
    else:
        body = _strip_auto_tfree_from_body(_make_stmt_body(stmts[index:], func.body.span))
    params = list(zip(func.params, func.param_directions))
    return ir.Function(
        func.name, params, func.return_types, body, func.span, func.func_type, func.level, func.role
    )


def _strip_auto_pipe_setup(program):
    """Strip auto-generated pipe setup from all functions in a program."""
    rebuilt_funcs = [_strip_auto_pipe_setup_function(func) for func in program.functions.values()]
    return ir.Program(rebuilt_funcs, program.name, program.span)


def _expand(program):
    """Expand mixed kernels, then strip auto-generated pipe setup for structural tests."""
    return _strip_auto_pipe_setup(_expand_raw(program))


def _assert_function_equal(actual_program, expected_program, func_name):
    """Assert that a named function matches between two programs."""
    actual = actual_program.get_function(func_name)
    expected_program_ssa = passes.convert_to_ssa()(expected_program)
    expected = expected_program_ssa.get_function(func_name)
    assert actual is not None, f"Function '{func_name}' not found in actual program"
    assert expected is not None, f"Function '{func_name}' not found in expected program"
    ir.assert_structural_equal(actual, expected)


def _make_matmul_program():
    """Standard mixed kernel: load->Mat->Left/Right, matmul, move->Vec, store."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def main_incore_0(
            self,
            x: pl.Tensor[[16, 128], pl.BF16],
            y: pl.Tensor[[128, 128], pl.BF16],
            out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
        ) -> pl.Tensor[[16, 128], pl.FP32]:
            x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
            x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
            y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
            y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
            z_tile = pl.matmul(x_left, y_right)
            z_vec = pl.move(
                z_tile,
                target_memory=pl.MemorySpace.Vec,
                blayout=pl.TileLayout.row_major,
                slayout=pl.TileLayout.none_box,
            )
            out_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(z_vec, [0, 0], out_0)
            return out_0

    return P


def _make_cube_bias_before(cube_op: str):
    """Build a Before program that calls a cube_bias variant (matmul_bias / gemv_bias).

    The DSL parser requires literal op references in the function body, so we cannot
    pass the op as a closure variable; we dispatch on the op name instead. The shapes
    and surrounding load/move/store are identical across variants.
    """
    if cube_op == "matmul_bias":

        @pl.program
        class BeforeMatmulBias:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[1, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                bias: pl.Tensor[[1, 128], pl.FP32],
                out_0: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
            ) -> pl.Tensor[[1, 128], pl.FP32]:
                a_mat = pl.load(a, [0, 0], [1, 128], target_memory=pl.MemorySpace.Mat)
                a_left = pl.move(a_mat, target_memory=pl.MemorySpace.Left)
                b_mat = pl.load(b, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                b_right = pl.move(b_mat, target_memory=pl.MemorySpace.Right)
                bias_tile = pl.load(bias, [0, 0], [1, 128])
                bias_mat = pl.move(
                    bias_tile,
                    target_memory=pl.MemorySpace.Mat,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.row_major,
                )
                c_tile = pl.matmul_bias(a_left, b_right, bias_mat)
                c_vec = pl.move(
                    c_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                out_0: pl.Tensor[[1, 128], pl.FP32] = pl.store(c_vec, [0, 0], out_0)
                return out_0

        return BeforeMatmulBias
    if cube_op == "gemv_bias":

        @pl.program
        class BeforeGemvBias:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[1, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                bias: pl.Tensor[[1, 128], pl.FP32],
                out_0: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
            ) -> pl.Tensor[[1, 128], pl.FP32]:
                a_mat = pl.load(a, [0, 0], [1, 128], target_memory=pl.MemorySpace.Mat)
                a_left = pl.move(a_mat, target_memory=pl.MemorySpace.Left)
                b_mat = pl.load(b, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                b_right = pl.move(b_mat, target_memory=pl.MemorySpace.Right)
                bias_tile = pl.load(bias, [0, 0], [1, 128])
                bias_mat = pl.move(
                    bias_tile,
                    target_memory=pl.MemorySpace.Mat,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.row_major,
                )
                c_tile = pl.gemv_bias(a_left, b_right, bias_mat)
                c_vec = pl.move(
                    c_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                out_0: pl.Tensor[[1, 128], pl.FP32] = pl.store(c_vec, [0, 0], out_0)
                return out_0

        return BeforeGemvBias
    raise ValueError(f"unknown cube_bias op: {cube_op}")


def _make_cube_bias_expected(cube_op: str):
    """Expected full split program after expand for a cube_bias variant.

    The bias op stays in AIC; the AIV side (load bias -> move to Vec NZ -> tpush ->
    tpop -> store) is identical for matmul_bias and gemv_bias. The AIC side moves the
    bias tile into ``MemorySpace.Bias`` and runs the bias cube op; only the cube op
    call differs between variants. As in ``_make_cube_bias_before``, the DSL parser
    requires literal op references, so we dispatch on the op name.
    """
    if cube_op == "matmul_bias":

        @pl.program
        class ExpectedMatmulBias:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                a: pl.Tensor[[1, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                bias: pl.Tensor[[1, 128], pl.FP32],
                out_0: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
            ):
                a_mat = pl.load(a, [0, 0], [1, 128], target_memory=pl.MemorySpace.Mat)
                a_left = pl.move(a_mat, target_memory=pl.MemorySpace.Left)
                b_mat = pl.load(b, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                b_right = pl.move(b_mat, target_memory=pl.MemorySpace.Right)
                bias_mat: pl.Tile[[1, 128], pl.FP32, pl.MemorySpace.Mat] = pl.tpop_from_aiv(split=0)
                bias_mat_bias = pl.move(bias_mat, target_memory=pl.MemorySpace.Bias)
                c_tile = pl.matmul_bias(a_left, b_right, bias_mat_bias)
                pl.tpush_to_aiv(c_tile, split=0)

            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                a: pl.Tensor[[1, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                bias: pl.Tensor[[1, 128], pl.FP32],
                out_0: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
            ) -> pl.Tensor[[1, 128], pl.FP32]:
                bias_tile = pl.load(bias, [0, 0], [1, 128], target_memory=pl.Mem.Vec)
                bias_tile_nz = pl.move(
                    bias_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.row_major,
                )
                pl.tpush_to_aic(bias_tile_nz, split=0)
                c_vec: pl.Tile[[1, 128], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                    split=0
                )
                out_0_store = pl.store(c_vec, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.Group)
            def main_incore_0(
                self,
                a: pl.Tensor[[1, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                bias: pl.Tensor[[1, 128], pl.FP32],
                out_0: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
            ) -> pl.Tensor[[1, 128], pl.FP32]:
                self.main_incore_0_aic(a, b, bias, out_0)
                self.main_incore_0_aiv(a, b, bias, out_0)
                return out_0

        return ExpectedMatmulBias

    if cube_op == "gemv_bias":

        @pl.program
        class ExpectedGemvBias:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                a: pl.Tensor[[1, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                bias: pl.Tensor[[1, 128], pl.FP32],
                out_0: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
            ):
                a_mat = pl.load(a, [0, 0], [1, 128], target_memory=pl.MemorySpace.Mat)
                a_left = pl.move(a_mat, target_memory=pl.MemorySpace.Left)
                b_mat = pl.load(b, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                b_right = pl.move(b_mat, target_memory=pl.MemorySpace.Right)
                bias_mat: pl.Tile[[1, 128], pl.FP32, pl.MemorySpace.Mat] = pl.tpop_from_aiv(split=0)
                bias_mat_bias = pl.move(bias_mat, target_memory=pl.MemorySpace.Bias)
                c_tile = pl.gemv_bias(a_left, b_right, bias_mat_bias)
                pl.tpush_to_aiv(c_tile, split=0)

            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                a: pl.Tensor[[1, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                bias: pl.Tensor[[1, 128], pl.FP32],
                out_0: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
            ) -> pl.Tensor[[1, 128], pl.FP32]:
                bias_tile = pl.load(bias, [0, 0], [1, 128], target_memory=pl.Mem.Vec)
                bias_tile_nz = pl.move(
                    bias_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.row_major,
                )
                pl.tpush_to_aic(bias_tile_nz, split=0)
                c_vec: pl.Tile[
                    [16, 128],
                    pl.FP32,
                    pl.MemorySpace.Vec,
                    pl.TileView(valid_shape=[1, 128]),
                ] = pl.tpop_from_aic(split=0)
                out_0_store = pl.store(c_vec, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.Group)
            def main_incore_0(
                self,
                a: pl.Tensor[[1, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                bias: pl.Tensor[[1, 128], pl.FP32],
                out_0: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
            ) -> pl.Tensor[[1, 128], pl.FP32]:
                self.main_incore_0_aic(a, b, bias, out_0)
                self.main_incore_0_aiv(a, b, bias, out_0)
                return out_0

        return ExpectedGemvBias

    raise ValueError(f"unknown cube_bias op: {cube_op}")


def _make_cube_acc_before(cube_op: str):
    """Build a Before program that chains a cube op with its _acc variant.

    matmul_acc reuses (a_left, b_right); gemv_acc requires fresh moves a_left2/b_right2.
    """
    if cube_op == "matmul_acc":

        @pl.program
        class BeforeMatmulAcc:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[16, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                a_mat = pl.load(a, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                a_left = pl.move(a_mat, target_memory=pl.MemorySpace.Left)
                b_mat = pl.load(b, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                b_right = pl.move(b_mat, target_memory=pl.MemorySpace.Right)
                c_tile = pl.matmul(a_left, b_right)
                d_tile = pl.matmul_acc(c_tile, a_left, b_right)
                d_vec = pl.move(
                    d_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                out_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(d_vec, [0, 0], out_0)
                return out_0

        return BeforeMatmulAcc

    if cube_op == "gemv_acc":

        @pl.program
        class BeforeGemvAcc:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[1, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
            ) -> pl.Tensor[[1, 128], pl.FP32]:
                a_mat = pl.load(a, [0, 0], [1, 128], target_memory=pl.MemorySpace.Mat)
                a_left = pl.move(a_mat, target_memory=pl.MemorySpace.Left)
                b_mat = pl.load(b, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                b_right = pl.move(b_mat, target_memory=pl.MemorySpace.Right)
                c_tile = pl.gemv(a_left, b_right)
                a_left2 = pl.move(a_mat, target_memory=pl.MemorySpace.Left)
                b_right2 = pl.move(b_mat, target_memory=pl.MemorySpace.Right)
                d_tile = pl.gemv_acc(c_tile, a_left2, b_right2)
                d_vec = pl.move(
                    d_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                out_0: pl.Tensor[[1, 128], pl.FP32] = pl.store(d_vec, [0, 0], out_0)
                return out_0

        return BeforeGemvAcc

    raise ValueError(f"unknown cube_acc op: {cube_op}")


def _make_cube_acc_expected(cube_op: str):
    """Expected full split program after expand for a cube_acc variant.

    Both matmul_acc and gemv_acc keep all CUBE compute in AIC and produce an identical
    AIV (receive the accumulated result via tpop, store, return) and Group; only the
    AIC-side cube op calls differ. ``gemv_acc`` additionally re-moves a_left/b_right.
    """
    if cube_op == "matmul_acc":

        @pl.program
        class ExpectedMatmulAcc:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                a: pl.Tensor[[16, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ):
                a_mat = pl.load(a, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                a_left = pl.move(a_mat, target_memory=pl.MemorySpace.Left)
                b_mat = pl.load(b, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                b_right = pl.move(b_mat, target_memory=pl.MemorySpace.Right)
                c_tile = pl.matmul(a_left, b_right)
                d_tile = pl.matmul_acc(c_tile, a_left, b_right)
                pl.tpush_to_aiv(d_tile, split=0)

            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                a: pl.Tensor[[16, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                d_vec: pl.Tile[[16, 128], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                    split=0
                )
                out_0_store = pl.store(d_vec, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.Group)
            def main_incore_0(
                self,
                a: pl.Tensor[[16, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                self.main_incore_0_aic(a, b, out_0)
                self.main_incore_0_aiv(a, b, out_0)
                return out_0

        return ExpectedMatmulAcc

    if cube_op == "gemv_acc":

        @pl.program
        class ExpectedGemvAcc:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                a: pl.Tensor[[1, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
            ):
                a_mat = pl.load(a, [0, 0], [1, 128], target_memory=pl.MemorySpace.Mat)
                a_left = pl.move(a_mat, target_memory=pl.MemorySpace.Left)
                b_mat = pl.load(b, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                b_right = pl.move(b_mat, target_memory=pl.MemorySpace.Right)
                c_tile = pl.gemv(a_left, b_right)
                a_left2 = pl.move(a_mat, target_memory=pl.MemorySpace.Left)
                b_right2 = pl.move(b_mat, target_memory=pl.MemorySpace.Right)
                d_tile = pl.gemv_acc(c_tile, a_left2, b_right2)
                pl.tpush_to_aiv(d_tile, split=0)

            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                a: pl.Tensor[[1, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
            ) -> pl.Tensor[[1, 128], pl.FP32]:
                d_vec: pl.Tile[
                    [16, 128],
                    pl.FP32,
                    pl.MemorySpace.Vec,
                    pl.TileView(valid_shape=[1, 128]),
                ] = pl.tpop_from_aic(split=0)
                out_0_store = pl.store(d_vec, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.Group)
            def main_incore_0(
                self,
                a: pl.Tensor[[1, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
            ) -> pl.Tensor[[1, 128], pl.FP32]:
                self.main_incore_0_aic(a, b, out_0)
                self.main_incore_0_aiv(a, b, out_0)
                return out_0

        return ExpectedGemvAcc

    raise ValueError(f"unknown cube_acc op: {cube_op}")


def _make_gemv_expected():
    """Expected full split program after expand for the plain ``tile.gemv`` test.

    Plain gemv has no V->C boundary input; AIC does load/move/gemv/tpush, AIV pops
    and stores.
    """

    @pl.program
    class ExpectedGemv:
        @pl.function(type=pl.FunctionType.AIC)
        def main_incore_0_aic(
            self,
            a: pl.Tensor[[1, 128], pl.BF16],
            b: pl.Tensor[[128, 128], pl.BF16],
            out_0: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
        ):
            a_mat = pl.load(a, [0, 0], [1, 128], target_memory=pl.MemorySpace.Mat)
            a_left = pl.move(a_mat, target_memory=pl.MemorySpace.Left)
            b_mat = pl.load(b, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
            b_right = pl.move(b_mat, target_memory=pl.MemorySpace.Right)
            c_tile = pl.gemv(a_left, b_right)
            pl.tpush_to_aiv(c_tile, split=0)

        @pl.function(type=pl.FunctionType.AIV)
        def main_incore_0_aiv(
            self,
            a: pl.Tensor[[1, 128], pl.BF16],
            b: pl.Tensor[[128, 128], pl.BF16],
            out_0: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
        ) -> pl.Tensor[[1, 128], pl.FP32]:
            c_vec: pl.Tile[
                [16, 128],
                pl.FP32,
                pl.MemorySpace.Vec,
                pl.TileView(valid_shape=[1, 128]),
            ] = pl.tpop_from_aic(split=0)
            out_0_store: pl.Tensor[[1, 128], pl.FP32] = pl.store(c_vec, [0, 0], out_0)
            return out_0_store

        @pl.function(type=pl.FunctionType.Group)
        def main_incore_0(
            self,
            a: pl.Tensor[[1, 128], pl.BF16],
            b: pl.Tensor[[128, 128], pl.BF16],
            out_0: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
        ) -> pl.Tensor[[1, 128], pl.FP32]:
            self.main_incore_0_aic(a, b, out_0)
            self.main_incore_0_aiv(a, b, out_0)
            return out_0

    return ExpectedGemv


def _make_post_chain_program(post_op: str):
    """Build (Before, Expected) for matmul followed by an exp -> {add,mul} chain.

    The AIC side is identical across variants (load/move/matmul/tpush); the AIV chain
    differs only in the second op call. As the DSL parser requires literal op
    references, the post op is dispatched on its name.
    """
    if post_op == "add":

        @pl.program
        class BeforeAdd:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                z_vec = pl.move(
                    z_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                exp_tile = pl.exp(z_vec)
                sum_tile = pl.add(exp_tile, exp_tile)
                out_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(sum_tile, [0, 0], out_0)
                return out_0

        @pl.program
        class ExpectedAdd:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ):
                x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                pl.tpush_to_aiv(z_tile, split=0)

            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                z_vec: pl.Tile[[16, 128], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                    split=0
                )
                exp_tile = pl.exp(z_vec)
                sum_tile = pl.add(exp_tile, exp_tile)
                out_0_store = pl.store(sum_tile, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.Group)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                self.main_incore_0_aic(x, y, out_0)
                self.main_incore_0_aiv(x, y, out_0)
                return out_0

        return BeforeAdd, ExpectedAdd

    if post_op == "mul":

        @pl.program
        class BeforeMul:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                z_vec = pl.move(
                    z_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                z_exp = pl.exp(z_vec)
                z_mul = pl.mul(z_exp, z_exp)
                out_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(z_mul, [0, 0], out_0)
                return out_0

        @pl.program
        class ExpectedMul:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ):
                x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                pl.tpush_to_aiv(z_tile, split=0)

            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                z_vec: pl.Tile[[16, 128], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                    split=0
                )
                z_exp = pl.exp(z_vec)
                z_mul = pl.mul(z_exp, z_exp)
                out_0_store = pl.store(z_mul, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.Group)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                self.main_incore_0_aic(x, y, out_0)
                self.main_incore_0_aiv(x, y, out_0)
                return out_0

        return BeforeMul, ExpectedMul

    raise ValueError(f"unknown post_op: {post_op}")


def _make_v2c_boundary_program(vec_op: str):
    """Build (Before, Expected) for the V->C boundary test where a vector op precedes
    matmul. The IR shape is identical across vec_op variants; only the literal call
    name and the SSA variable suffix (sum / sub) differ.
    """
    if vec_op == "add":

        @pl.program
        class BeforeAdd:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                x_tile = pl.load(x, [0, 0], [16, 128])
                x_sum = pl.add(x_tile, x_tile)
                x_sum_mat = pl.move(
                    x_sum,
                    target_memory=pl.MemorySpace.Mat,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.row_major,
                )
                x_sum_left = pl.move(x_sum_mat, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [128, 64], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_sum_left, y_right)
                z_vec = pl.move(
                    z_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                out_0: pl.Tensor[[16, 64], pl.FP32] = pl.store(z_vec, [0, 0], out_0)
                return out_0

        @pl.program
        class ExpectedAdd:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ):
                x_sum_mat: pl.Tile[
                    [16, 128],
                    pl.BF16,
                    pl.MemorySpace.Mat,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
                ] = pl.tpop_from_aiv(split=0)
                x_sum_left = pl.move(x_sum_mat, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [128, 64], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_sum_left, y_right)
                pl.tpush_to_aiv(z_tile, split=0)

            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                x_tile = pl.load(x, [0, 0], [16, 128], target_memory=pl.Mem.Vec)
                x_sum = pl.add(x_tile, x_tile)
                x_sum_nz = pl.move(
                    x_sum,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.row_major,
                )
                pl.tpush_to_aic(x_sum_nz, split=0)
                z_vec: pl.Tile[[16, 64], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                    split=0
                )
                out_0_store = pl.store(z_vec, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.Group)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                self.main_incore_0_aic(x, y, out_0)
                self.main_incore_0_aiv(x, y, out_0)
                return out_0

        return BeforeAdd, ExpectedAdd

    if vec_op == "sub":

        @pl.program
        class BeforeSub:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                x_tile = pl.load(x, [0, 0], [16, 128])
                x_sub = pl.sub(x_tile, x_tile)
                x_sub_mat = pl.move(
                    x_sub,
                    target_memory=pl.MemorySpace.Mat,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.row_major,
                )
                x_sub_left = pl.move(x_sub_mat, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [128, 64], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_sub_left, y_right)
                z_vec = pl.move(
                    z_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                out_0: pl.Tensor[[16, 64], pl.FP32] = pl.store(z_vec, [0, 0], out_0)
                return out_0

        @pl.program
        class ExpectedSub:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ):
                x_sub_mat: pl.Tile[
                    [16, 128],
                    pl.BF16,
                    pl.MemorySpace.Mat,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
                ] = pl.tpop_from_aiv(split=0)
                x_sub_left = pl.move(x_sub_mat, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [128, 64], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_sub_left, y_right)
                pl.tpush_to_aiv(z_tile, split=0)

            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                x_tile = pl.load(x, [0, 0], [16, 128], target_memory=pl.Mem.Vec)
                x_sub = pl.sub(x_tile, x_tile)
                x_sub_nz = pl.move(
                    x_sub,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.row_major,
                )
                pl.tpush_to_aic(x_sub_nz, split=0)
                z_vec: pl.Tile[[16, 64], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                    split=0
                )
                out_0_store = pl.store(z_vec, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.Group)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                self.main_incore_0_aic(x, y, out_0)
                self.main_incore_0_aiv(x, y, out_0)
                return out_0

        return BeforeSub, ExpectedSub

    raise ValueError(f"unknown v2c vector op: {vec_op}")


# ---------------------------------------------------------------------------
# Pass-through: programs that should NOT be split
# ---------------------------------------------------------------------------


class TestPassthrough:
    """Tests where the program is not split (pure vector, orchestration, pure cube).

    Non-mixed InCore functions get their FunctionType converted to AIC or AIV.
    """

    def test_pure_vector_becomes_aiv(self):
        """InCore with only vector ops -> no split, FunctionType becomes AIV."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out_0: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                x_tile = pl.load(x, [0], [64])
                y_tile = pl.add(x_tile, x_tile)
                out_0: pl.Tensor[[64], pl.FP32] = pl.store(y_tile, [0], out_0)
                return out_0

        After = _expand(Before)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out_0: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                x_tile = pl.load(x, [0], [64], target_memory=pl.Mem.Vec)
                y_tile = pl.add(x_tile, x_tile)
                out_0_store = pl.store(y_tile, [0], out_0)
                return out_0_store

        ir.assert_structural_equal(After, Expected)

    def test_orchestration_unchanged(self):
        """Non-InCore functions pass through unchanged."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                return x

        Inferred = passes.infer_tile_memory_space()(Before)
        After = passes.expand_mixed_kernel()(Inferred)
        ir.assert_structural_equal(After, Inferred)

    def test_pure_cube_becomes_aic(self):
        """InCore with only cube ops (no Acc->Vec boundary) -> no split, FunctionType becomes AIC."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                out_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(z_tile, [0, 0], out_0)
                return out_0

        After = _expand(Before)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                out_0_store = pl.store(z_tile, [0, 0], out_0)
                return out_0_store

        ir.assert_structural_equal(After, Expected)

    def test_pure_vector_inside_loop_becomes_aiv(self):
        """InCore with only vector ops inside a loop -> no split, FunctionType becomes AIV."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out_0: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                for i in pl.range(4):
                    x_tile = pl.load(x, [0], [64])
                    y_tile = pl.add(x_tile, x_tile)
                    out_0: pl.Tensor[[64], pl.FP32] = pl.store(y_tile, [0], out_0)
                return out_0

        After = _expand(Before)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out_0: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                for i in pl.range(4):
                    x_tile = pl.load(x, [0], [64], target_memory=pl.Mem.Vec)
                    y_tile = pl.add(x_tile, x_tile)
                    out_0 = pl.store(y_tile, [0], out_0)
                return out_0

        ir.assert_structural_equal(After, passes.convert_to_ssa()(Expected))

    def test_pure_vector_with_split_attr_clears_split(self):
        """InCore with split=UP_DOWN but only vector ops -> AIV with split cleared (Fixes #841)."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore, attrs={"split": pl.SplitMode.UP_DOWN})
            def main_incore_0(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out_0: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                x_tile = pl.load(x, [0], [64])
                y_tile = pl.add(x_tile, x_tile)
                out_0: pl.Tensor[[64], pl.FP32] = pl.store(y_tile, [0], out_0)
                return out_0

        After = _expand_raw(Before)

        func = After.get_function("main_incore_0")
        assert func is not None
        assert func.func_type == pl.FunctionType.AIV
        assert func.split is None, f"Expected split=None for pure AIV, got {func.split}"

    def test_pure_cube_with_split_attr_clears_split(self):
        """InCore with split=UP_DOWN but only cube ops -> AIC with split cleared (Fixes #841)."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore, attrs={"split": pl.SplitMode.UP_DOWN})
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                out_0_store: pl.Tensor[[16, 128], pl.FP32] = pl.store(z_tile, [0, 0], out_0)
                return out_0_store

        After = _expand_raw(Before)

        func = After.get_function("main_incore_0")
        assert func is not None
        assert func.func_type == pl.FunctionType.AIC
        assert func.split is None, f"Expected split=None for pure AIC, got {func.split}"


# ---------------------------------------------------------------------------
# Split structure: AIC / AIV / Group function properties
# ---------------------------------------------------------------------------


class TestSplitStructure:
    """Test the structure of generated AIC, AIV, and Group functions using Before/After."""

    def test_matmul_split_before_after(self):
        """Standard matmul split: Before/After with ir.assert_structural_equal."""
        Before = _make_matmul_program()
        After = _expand(Before)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ):
                x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                pl.tpush_to_aiv(z_tile, split=0)

            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                z_vec: pl.Tile[[16, 128], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                    split=0
                )
                out_0_store = pl.store(z_vec, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.Group)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                self.main_incore_0_aic(x, y, out_0)
                self.main_incore_0_aiv(x, y, out_0)
                return out_0

        ir.assert_structural_equal(After, Expected)

    def test_function_count_after_split(self):
        """After splitting 1 mixed InCore: original 1 func -> 3 (AIC + AIV + Group)."""
        Before = _make_matmul_program()
        assert len(Before.functions) == 1

        After = _expand(Before)
        assert len(After.functions) == 3


# ---------------------------------------------------------------------------
# Cross-core boundary detection and TPUSH/TPOP insertion
# ---------------------------------------------------------------------------


class TestCrossCoreBoundaries:
    """Test C<->V boundary detection and cross-core communication ops."""

    def test_matmul_exp_split_before_after(self):
        """matmul + exp: C->V boundary produces tpush/tpop, exp stays in AIV."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                z_vec = pl.move(
                    z_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                w_tile = pl.exp(z_vec)
                out_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(w_tile, [0, 0], out_0)
                return out_0

        After = _expand(Before)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ):
                x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                pl.tpush_to_aiv(z_tile, split=0)

            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                z_vec: pl.Tile[[16, 128], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                    split=0
                )
                w_tile = pl.exp(z_vec)
                out_0_store = pl.store(w_tile, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.Group)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                self.main_incore_0_aic(x, y, out_0)
                self.main_incore_0_aiv(x, y, out_0)
                return out_0

        ir.assert_structural_equal(After, Expected)

    @pytest.mark.parametrize("vec_op", ["add", "sub"])
    def test_v2c_boundary_pre_matmul_vector_op(self, vec_op):
        """Pre-matmul vector op (add/sub) produces V->C boundary to matmul.

        Both ops produce identical IR shapes; only the call op and SSA naming differ.
        """
        Before, Expected = _make_v2c_boundary_program(vec_op)
        After = _expand(Before)
        ir.assert_structural_equal(After, Expected)

    def test_v2c_boundary_direct_to_left_keeps_mat_tpop(self):
        """Direct V->C move to Left must become Mat tpop followed by move."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                x_tile = pl.load(x, [0, 0], [16, 128])
                x_left = pl.move(x_tile, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [128, 64], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                z_vec = pl.move(
                    z_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                out_0: pl.Tensor[[16, 64], pl.FP32] = pl.store(z_vec, [0, 0], out_0)
                return out_0

        After = _expand(Before)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ):
                x_left_mat: pl.Tile[
                    [16, 128],
                    pl.BF16,
                    pl.MemorySpace.Mat,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
                ] = pl.tpop_from_aiv(split=0)
                x_left = pl.move(
                    x_left_mat,
                    target_memory=pl.MemorySpace.Left,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.row_major,
                )
                y_mat = pl.load(y, [0, 0], [128, 64], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                pl.tpush_to_aiv(z_tile, split=0)

            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                x_tile = pl.load(x, [0, 0], [16, 128], target_memory=pl.Mem.Vec)
                x_tile_nz = pl.move(
                    x_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.row_major,
                )
                pl.tpush_to_aic(x_tile_nz, split=0)
                z_vec: pl.Tile[[16, 64], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                    split=0
                )
                out_0_store = pl.store(z_vec, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.Group)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                self.main_incore_0_aic(x, y, out_0)
                self.main_incore_0_aiv(x, y, out_0)
                return out_0

        ir.assert_structural_equal(After, Expected)

    def test_v2c_boundary_direct_to_right_uses_nz_transfer_view(self):
        """Direct V->C move to Right must use an NZ bridge tile on Ascend950."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                y_tile = pl.load(y, [0, 0], [128, 64])
                y_right = pl.move(y_tile, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                z_vec = pl.move(
                    z_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                out_0: pl.Tensor[[16, 64], pl.FP32] = pl.store(z_vec, [0, 0], out_0)
                return out_0

        After = _expand(Before)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ):
                x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                y_right_mat: pl.Tile[
                    [128, 64],
                    pl.BF16,
                    pl.MemorySpace.Mat,
                    pl.TileView(
                        blayout=pl.TileLayout.col_major,
                        slayout=pl.TileLayout.row_major,
                    ),
                ] = pl.tpop_from_aiv(split=0)
                y_right = pl.move(
                    y_right_mat,
                    target_memory=pl.MemorySpace.Right,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.col_major,
                )
                z_tile = pl.matmul(x_left, y_right)
                pl.tpush_to_aiv(z_tile, split=0)

            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                y_tile = pl.load(y, [0, 0], [128, 64], target_memory=pl.Mem.Vec)
                y_tile_nz = pl.move(
                    y_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.row_major,
                )
                pl.tpush_to_aic(y_tile_nz, split=0)
                z_vec: pl.Tile[[16, 64], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                    split=0
                )
                out_0_store = pl.store(z_vec, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.Group)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                self.main_incore_0_aic(x, y, out_0)
                self.main_incore_0_aiv(x, y, out_0)
                return out_0

        ir.assert_structural_equal(After, Expected)

    def test_mx_a_scale_uses_direct_row_major_v2c_carrier(self):
        """A matching MX_A scale crosses V2C directly as row/row bytes."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                src: pl.Tensor[[16, 64], pl.FP32],
                rhs_data: pl.Tensor[[64, 32], pl.FP8E4M3FN],
                rhs_scale_data: pl.Tensor[[2, 32], pl.FP8E8M0, pl.MX_B_NN],
                out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
            ) -> pl.Tensor[[16, 32], pl.FP32]:
                quant, scale = pl.quant_mx(pl.load(src, [0, 0], [16, 64]), group_axis=1)
                quant_mat = pl.move(
                    quant,
                    target_memory=pl.Mem.Mat,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.row_major,
                )
                lhs = pl.move(quant_mat, target_memory=pl.Mem.Left)
                scale_mat = pl.move(
                    scale,
                    target_memory=pl.Mem.Mat,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.row_major,
                )
                lhs_scale = pl.move(scale_mat, target_memory=pl.Mem.LeftScale)
                rhs_mat = pl.load(rhs_data, [0, 0], [64, 32], target_memory=pl.Mem.Mat)
                rhs = pl.move(rhs_mat, target_memory=pl.Mem.Right)
                rhs_scale_mat = pl.load(
                    rhs_scale_data,
                    [0, 0],
                    [2, 32],
                    target_memory=pl.Mem.Mat,
                )
                rhs_scale = pl.move(rhs_scale_mat, target_memory=pl.Mem.RightScale)
                result = pl.matmul_mx(lhs, lhs_scale, rhs, rhs_scale)
                out = pl.store(result, [0, 0], out)
                return out

        After = _expand(Before)
        aiv = After.get_function("main_incore_0_aiv")
        aic = After.get_function("main_incore_0_aic")
        assert aiv is not None
        assert aic is not None

        forbidden_aliases = [
            stmt
            for stmt in _flatten_top_level_stmts(aiv.body)
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == _TILE_RESHAPE
            and isinstance(stmt.var.type, ir.TileType)
            and stmt.var.type.dtype == pl.FP8E8M0
        ]
        assert not forbidden_aliases
        generated_pushes: list[ir.Call] = []
        for stmt in _flatten_top_level_stmts(aiv.body):
            if not isinstance(stmt, ir.EvalStmt):
                continue
            call = stmt.expr
            if isinstance(call, ir.Call) and call.op.name == _TILE_TPUSH_TO_AIC:
                generated_pushes.append(call)
        assert len(generated_pushes) == 2
        assert all("__mx_scale_v2c_push" not in push.attrs for push in generated_pushes)
        scale_pushes = [
            push
            for push in generated_pushes
            if isinstance(push.args[0].type, ir.TileType) and push.args[0].type.dtype == pl.FP8E8M0
        ]
        assert len(scale_pushes) == 1
        carrier_type = scale_pushes[0].args[0].type
        assert isinstance(carrier_type, ir.TileType)
        assert _const_tile_shape(carrier_type) == [16, 2]
        carrier_view = carrier_type.get_effective_tile_view()
        assert (carrier_view.blayout, carrier_view.slayout, carrier_view.fractal) == (
            pl.TileLayout.row_major,
            pl.TileLayout.row_major,
            32,
        )

        scale_tpops = [
            stmt
            for stmt in _flatten_top_level_stmts(aic.body)
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == _TILE_TPOP_FROM_AIV
            and isinstance(stmt.var.type, ir.TileType)
            and stmt.var.type.dtype == pl.FP8E8M0
        ]
        assert len(scale_tpops) == 1
        tpop_type = scale_tpops[0].var.type
        assert isinstance(tpop_type, ir.TileType)
        assert _const_tile_shape(tpop_type) == [16, 2]
        tpop_view = tpop_type.get_effective_tile_view()
        assert (tpop_view.blayout, tpop_view.slayout, tpop_view.fractal) == (
            pl.TileLayout.row_major,
            pl.TileLayout.row_major,
            32,
        )
        assert not any(
            isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == _TILE_MOVE
            and isinstance(stmt.var.type, ir.TileType)
            and stmt.var.type.dtype == pl.FP8E8M0
            and stmt.var.type.memory_space == pl.Mem.Mat
            for stmt in _flatten_top_level_stmts(aic.body)
        )

    def test_mx_b_scale_uses_transposed_row_major_v2c_carrier(self):
        """MX_B keeps its logical col/col tpop through a zero-copy row/row transpose view."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                lhs_data: pl.Tensor[[16, 64], pl.FP8E4M3FN],
                lhs_scale_data: pl.Tensor[[16, 2], pl.FP8E8M0, pl.MX_A_ZZ],
                src: pl.Tensor[[32, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
            ) -> pl.Tensor[[16, 32], pl.FP32]:
                quant, scale = pl.quant_mx(pl.load(src, [0, 0], [32, 64]), group_axis=0)
                quant_mat = pl.move(
                    quant,
                    target_memory=pl.Mem.Mat,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.row_major,
                )
                rhs = pl.move(quant_mat, target_memory=pl.Mem.Right)
                scale_mat = pl.move(
                    scale,
                    target_memory=pl.Mem.Mat,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.col_major,
                )
                rhs_scale = pl.move(scale_mat, target_memory=pl.Mem.RightScale)
                lhs_mat = pl.load(lhs_data, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
                lhs = pl.move(lhs_mat, target_memory=pl.Mem.Left)
                lhs_scale_mat = pl.load(
                    lhs_scale_data,
                    [0, 0],
                    [16, 2],
                    target_memory=pl.Mem.Mat,
                )
                lhs_scale = pl.move(lhs_scale_mat, target_memory=pl.Mem.LeftScale)
                result = pl.matmul_mx(lhs, lhs_scale, rhs, rhs_scale)
                out = pl.store(result, [0, 0], out)
                return out

        After = _expand(Before)
        aiv = After.get_function("main_incore_0_aiv")
        aic = After.get_function("main_incore_0_aic")
        assert aiv is not None
        assert aic is not None

        producer_adapters = [
            stmt
            for stmt in _flatten_top_level_stmts(aiv.body)
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name in {_TILE_MOVE, _TILE_RESHAPE, _TILE_TRANSPOSE_VIEW}
            and isinstance(stmt.var.type, ir.TileType)
            and stmt.var.type.dtype == pl.FP8E8M0
        ]
        assert len(producer_adapters) == 1
        adapter = producer_adapters[0]
        assert isinstance(adapter.value, ir.Call)
        assert adapter.value.op.name == _TILE_TRANSPOSE_VIEW
        push_type = adapter.var.type
        assert isinstance(push_type, ir.TileType)
        assert _const_tile_shape(push_type) == [32, 2]
        scale_tpops = [
            stmt
            for stmt in _flatten_top_level_stmts(aic.body)
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == _TILE_TPOP_FROM_AIV
            and isinstance(stmt.var.type, ir.TileType)
            and stmt.var.type.dtype == pl.FP8E8M0
        ]
        assert len(scale_tpops) == 1
        tpop_type = scale_tpops[0].var.type
        assert isinstance(tpop_type, ir.TileType)
        assert _const_tile_shape(tpop_type) == [2, 32]
        tpop_view = tpop_type.get_effective_tile_view()
        assert (tpop_view.blayout, tpop_view.slayout, tpop_view.fractal) == (
            pl.TileLayout.col_major,
            pl.TileLayout.col_major,
            32,
        )
        assert not any(
            isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == _TILE_MOVE
            and isinstance(stmt.var.type, ir.TileType)
            and stmt.var.type.dtype == pl.FP8E8M0
            and stmt.var.type.memory_space == pl.Mem.Mat
            for stmt in _flatten_top_level_stmts(aic.body)
        )

    def test_mx_scale_v2c_partial_valid_uses_full_physical_carrier(self):
        """A partial logical scale transports its full physical box while tpop stays partial."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                src: pl.Tensor[[16, 64], pl.FP32],
            ):
                quant, scale = pl.quant_mx(pl.load(src, [0, 0], [16, 64]), group_axis=1)
                partial_scale = pl.slice(scale, [16, 2], [0, 0], valid_shape=[16, 1])
                _scale_mat = pl.move(
                    partial_scale,
                    target_memory=pl.Mem.Mat,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.row_major,
                )

        After = _expand_raw(Before)
        aiv = After.get_function("main_incore_0_aiv")
        assert aiv is not None
        aiv_stmts = _flatten_top_level_stmts(aiv.body)
        adapters = [
            stmt
            for stmt in aiv_stmts
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == _TILE_SET_VALIDSHAPE
            and isinstance(stmt.var.type, ir.TileType)
            and stmt.var.type.dtype == pl.FP8E8M0
        ]
        assert len(adapters) == 1
        adapter_type = adapters[0].var.type
        assert isinstance(adapter_type, ir.TileType)
        assert list(adapter_type.get_effective_tile_view().valid_shape) == [16, 2]
        adapter_value = adapters[0].value
        assert isinstance(adapter_value, ir.Call)
        materialized = next(
            stmt
            for stmt in aiv_stmts
            if isinstance(stmt, ir.AssignStmt) and stmt.var.same_as(adapter_value.args[0])
        )
        assert isinstance(materialized.value, ir.Call)
        assert materialized.value.op.name == _TILE_MOVE
        materialized_type = materialized.var.type
        assert isinstance(materialized_type, ir.TileType)
        assert list(materialized_type.get_effective_tile_view().valid_shape) == [16, 1]
        aic = After.get_function("main_incore_0_aic")
        assert aic is not None
        scale_tpops = [
            stmt
            for stmt in _flatten_top_level_stmts(aic.body)
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == _TILE_TPOP_FROM_AIV
            and isinstance(stmt.var.type, ir.TileType)
            and stmt.var.type.dtype == pl.FP8E8M0
        ]
        assert len(scale_tpops) == 1
        tpop_type = scale_tpops[0].var.type
        assert isinstance(tpop_type, ir.TileType)
        assert list(tpop_type.get_effective_tile_view().valid_shape) == [16, 1]
        ir.assert_structural_equal(passes.expand_mixed_kernel()(After), After)

    def test_col_major_partial_mx_scale_widens_before_transpose_view(self):
        """A partial col/col scale widens a private carrier before taking its row/row view."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                src: pl.Tensor[[32, 64], pl.FP32],
            ):
                quant, scale = pl.quant_mx(pl.load(src, [0, 0], [32, 64]), group_axis=0)
                partial_scale = pl.slice(scale, [2, 32], [0, 0], valid_shape=[1, 32])
                _scale_mat = pl.move(
                    partial_scale,
                    target_memory=pl.Mem.Mat,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.col_major,
                )

        After = _expand_raw(Before)
        aiv = After.get_function("main_incore_0_aiv")
        assert aiv is not None
        aiv_stmts = _flatten_top_level_stmts(aiv.body)
        full = next(
            stmt
            for stmt in aiv_stmts
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == _TILE_SET_VALIDSHAPE
            and isinstance(stmt.var.type, ir.TileType)
            and stmt.var.type.dtype == pl.FP8E8M0
        )
        full_value = full.value
        assert isinstance(full_value, ir.Call)
        materialized = next(
            stmt
            for stmt in aiv_stmts
            if isinstance(stmt, ir.AssignStmt) and stmt.var.same_as(full_value.args[0])
        )
        assert isinstance(materialized.value, ir.Call)
        assert materialized.value.op.name == _TILE_MOVE
        transpose = next(
            stmt
            for stmt in aiv_stmts
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == _TILE_TRANSPOSE_VIEW
            and stmt.value.args[0].same_as(full.var)
        )
        transpose_type = transpose.var.type
        assert isinstance(transpose_type, ir.TileType)
        assert _const_tile_shape(transpose_type) == [32, 2]
        assert list(transpose_type.get_effective_tile_view().valid_shape) == [32, 2]

        aic = After.get_function("main_incore_0_aic")
        assert aic is not None
        tpop = next(
            stmt
            for stmt in _flatten_top_level_stmts(aic.body)
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == _TILE_TPOP_FROM_AIV
            and isinstance(stmt.var.type, ir.TileType)
            and stmt.var.type.dtype == pl.FP8E8M0
        )
        tpop_type = tpop.var.type
        assert isinstance(tpop_type, ir.TileType)
        assert list(tpop_type.get_effective_tile_view().valid_shape) == [1, 32]
        ir.assert_structural_equal(passes.expand_mixed_kernel()(After), After)


# ---------------------------------------------------------------------------
# Cube op variant classification
# ---------------------------------------------------------------------------


class TestCubeOpVariants:
    """Test that all cube op variants are correctly classified and placed in AIC."""

    @pytest.mark.parametrize("cube_op", ["matmul_acc", "gemv_acc"])
    def test_cube_acc_in_aic(self, cube_op):
        """Cube_acc variants (matmul_acc / gemv_acc) keep accumulator chain entirely in AIC.

        Both variants produce an identical AIV (single tpop -> store -> return); the AIC
        contents differ only in the literal op calls. The full split program (AIC keeps
        the accumulator chain, AIV pops/stores) is verified structurally.
        """
        Before = _make_cube_acc_before(cube_op)
        Expected = _make_cube_acc_expected(cube_op)
        After = _expand(Before)
        ir.assert_structural_equal(After, Expected)

    @pytest.mark.parametrize("cube_op", ["matmul_bias", "gemv_bias"])
    def test_cube_bias_in_aic(self, cube_op):
        """Cube bias variants (matmul_bias / gemv_bias) trigger split with bias V->C boundary.

        Both ops share the same I/O shapes [1, 128]x[128, 128] -> [1, 128] and produce
        an identical AIV side; only the AIC-side op call differs. The AIC moves the bias
        tile into ``MemorySpace.Bias`` (expressible in the DSL via
        ``pl.move(target_memory=pl.MemorySpace.Bias)``), so the full split program is
        verified structurally.
        """
        Before = _make_cube_bias_before(cube_op)
        Expected = _make_cube_bias_expected(cube_op)
        After = _expand(Before)
        ir.assert_structural_equal(After, Expected)

    def test_gemv_in_aic(self):
        """tile.gemv is a CUBE op -> triggers split.

        The split mechanism for plain CUBE ops is exercised in detail by
        ``TestSplitStructure.test_matmul_split_before_after``; here we only verify
        that gemv is correctly placed in AIC and produces the standard tpop AIV.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[1, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
            ) -> pl.Tensor[[1, 128], pl.FP32]:
                a_mat = pl.load(a, [0, 0], [1, 128], target_memory=pl.MemorySpace.Mat)
                a_left = pl.move(a_mat, target_memory=pl.MemorySpace.Left)
                b_mat = pl.load(b, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                b_right = pl.move(b_mat, target_memory=pl.MemorySpace.Right)
                c_tile = pl.gemv(a_left, b_right)
                c_vec = pl.move(
                    c_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                out_0: pl.Tensor[[1, 128], pl.FP32] = pl.store(c_vec, [0, 0], out_0)
                return out_0

        Expected = _make_gemv_expected()
        After = _expand(Before)
        ir.assert_structural_equal(After, Expected)


# ---------------------------------------------------------------------------
# Vector op classification
# ---------------------------------------------------------------------------


class TestVectorOpClassification:
    """Test that vector ops are correctly classified and placed in AIV."""

    def test_dn_transpose_moves_in_aic(self):
        """Cube moves (Mat->Left/Right) with DN layout and transpose stay in AIC."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                x_l1 = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_l1, target_memory=pl.MemorySpace.Left)
                y_nat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                y_l1 = pl.tile.transpose_view(y_nat)
                y_right = pl.move(y_l1, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                z_vec = pl.move(
                    z_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                z_exp = pl.exp(z_vec)
                out_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(z_exp, [0, 0], out_0)
                return out_0

        After = _expand(Before)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ):
                x_l1 = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_l1, target_memory=pl.MemorySpace.Left)
                y_nat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                y_l1 = pl.tile.transpose_view(y_nat)
                y_right = pl.move(y_l1, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                pl.tpush_to_aiv(z_tile, split=0)

            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                z_vec: pl.Tile[[16, 128], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                    split=0
                )
                z_exp = pl.exp(z_vec)
                out_0_store = pl.store(z_exp, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.Group)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                self.main_incore_0_aic(x, y, out_0)
                self.main_incore_0_aiv(x, y, out_0)
                return out_0

        ir.assert_structural_equal(After, Expected)


# ---------------------------------------------------------------------------
# Realistic computation patterns
# ---------------------------------------------------------------------------


class TestRealisticPatterns:
    """Test realistic computation patterns (attention, post-processing chains)."""

    @pytest.mark.parametrize("post_op", ["add", "mul"])
    def test_post_chain_after_matmul_lands_in_aiv(self, post_op):
        """matmul -> exp -> {add,mul} -> store: matmul stays in AIC, vector chain in AIV.

        Both the attention pattern (exp + add) and a generic vector-postprocessing
        chain (exp + mul) split the same way: AIC keeps load/move/matmul/tpush,
        AIV pops, runs the vector chain, and stores. Only the literal post op
        differs.
        """
        Before, Expected = _make_post_chain_program(post_op)
        After = _expand(Before)
        ir.assert_structural_equal(After, Expected)


# ---------------------------------------------------------------------------
# Multiple InCore functions
# ---------------------------------------------------------------------------


class TestMultipleInCore:
    """Test behavior with multiple InCore functions in a program."""

    def test_multiple_mixed_functions(self):
        """Two mixed InCore functions -> both are split independently."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def compute_a_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                z_vec = pl.move(
                    z_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                out_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(z_vec, [0, 0], out_0)
                return out_0

            @pl.function(type=pl.FunctionType.InCore)
            def compute_b_incore_0(
                self,
                a: pl.Tensor[[1, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
            ) -> pl.Tensor[[1, 128], pl.FP32]:
                a_mat = pl.load(a, [0, 0], [1, 128], target_memory=pl.MemorySpace.Mat)
                a_left = pl.move(a_mat, target_memory=pl.MemorySpace.Left)
                b_mat = pl.load(b, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                b_right = pl.move(b_mat, target_memory=pl.MemorySpace.Right)
                c_tile = pl.gemv(a_left, b_right)
                c_vec = pl.move(
                    c_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                out_0: pl.Tensor[[1, 128], pl.FP32] = pl.store(c_vec, [0, 0], out_0)
                return out_0

        After = _expand(Before)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIC)
            def compute_a_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ):
                x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                pl.tpush_to_aiv(z_tile, split=0)

            @pl.function(type=pl.FunctionType.AIV)
            def compute_a_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                z_vec: pl.Tile[[16, 128], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                    split=0
                )
                out_0_store = pl.store(z_vec, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.Group)
            def compute_a_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                self.compute_a_incore_0_aic(x, y, out_0)
                self.compute_a_incore_0_aiv(x, y, out_0)
                return out_0

            @pl.function(type=pl.FunctionType.AIC)
            def compute_b_incore_0_aic(
                self,
                a: pl.Tensor[[1, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
            ):
                a_mat = pl.load(a, [0, 0], [1, 128], target_memory=pl.MemorySpace.Mat)
                a_left = pl.move(a_mat, target_memory=pl.MemorySpace.Left)
                b_mat = pl.load(b, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                b_right = pl.move(b_mat, target_memory=pl.MemorySpace.Right)
                c_tile = pl.gemv(a_left, b_right)
                pl.tpush_to_aiv(c_tile, split=0)

            @pl.function(type=pl.FunctionType.AIV)
            def compute_b_incore_0_aiv(
                self,
                a: pl.Tensor[[1, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
            ) -> pl.Tensor[[1, 128], pl.FP32]:
                c_vec: pl.Tile[
                    [16, 128],
                    pl.FP32,
                    pl.MemorySpace.Vec,
                    pl.TileView(valid_shape=[1, 128]),
                ] = pl.tpop_from_aic(split=0)
                out_0_store = pl.store(c_vec, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.Group)
            def compute_b_incore_0(
                self,
                a: pl.Tensor[[1, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
            ) -> pl.Tensor[[1, 128], pl.FP32]:
                self.compute_b_incore_0_aic(a, b, out_0)
                self.compute_b_incore_0_aiv(a, b, out_0)
                return out_0

        ir.assert_structural_equal(After, Expected)

    def test_mixed_plus_pure_incore(self):
        """One mixed + one pure vector InCore -> only mixed is split."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def pure_incore_0(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out_0: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                x_tile = pl.load(x, [0], [64])
                y_tile = pl.add(x_tile, x_tile)
                out_0: pl.Tensor[[64], pl.FP32] = pl.store(y_tile, [0], out_0)
                return out_0

            @pl.function(type=pl.FunctionType.InCore)
            def mixed_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                z_vec = pl.move(
                    z_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                out_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(z_vec, [0, 0], out_0)
                return out_0

        After = _expand(Before)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIV)
            def pure_incore_0(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out_0: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                x_tile = pl.load(x, [0], [64], target_memory=pl.Mem.Vec)
                y_tile = pl.add(x_tile, x_tile)
                out_0_store = pl.store(y_tile, [0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.AIC)
            def mixed_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ):
                x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                pl.tpush_to_aiv(z_tile, split=0)

            @pl.function(type=pl.FunctionType.AIV)
            def mixed_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                z_vec: pl.Tile[[16, 128], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                    split=0
                )
                out_0_store = pl.store(z_vec, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.Group)
            def mixed_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                self.mixed_incore_0_aic(x, y, out_0)
                self.mixed_incore_0_aiv(x, y, out_0)
                return out_0

        ir.assert_structural_equal(After, Expected)


# ---------------------------------------------------------------------------
# Property verification
# ---------------------------------------------------------------------------


class TestPropertyVerification:
    """Test property verification behavior with ExpandMixedKernel."""

    def test_produces_mixed_kernel_expanded_property(self):
        """After pass runs, MixedKernelExpanded property should be verifiable."""
        After = _expand_raw(_make_matmul_program())

        prop_set = passes.IRPropertySet()
        prop_set.insert(passes.IRProperty.MixedKernelExpanded)
        passes.verify_properties(prop_set, After, "test")

    def test_verification_with_after_mode_instrument(self):
        """Property verification instrument works after expand."""
        Before = _make_matmul_program()

        instrument = passes.VerificationInstrument(passes.VerificationMode.AFTER)
        with passes.PassContext([instrument]):
            After = _expand_raw(Before)

        assert After.get_function("main_incore_0_aic") is not None

    def test_verifier_rejects_aic_tpop_from_aiv_into_left(self):
        """AIC tpop_from_aiv must land in Mat, not Left."""

        @pl.program
        class BadProgram:
            @pl.function(type=pl.FunctionType.AIC)
            def bad_aic(self):
                _: pl.Tile[
                    [16, 128],
                    pl.BF16,
                    pl.MemorySpace.Left,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
                ] = pl.tpop_from_aiv(split=0)

        prop_set = passes.IRPropertySet()
        prop_set.insert(passes.IRProperty.MixedKernelExpanded)

        with pytest.raises(pypto.Error, match=re.escape("tile.tpop_from_aiv result in MemorySpace::Mat")):
            passes.verify_properties(prop_set, BadProgram, "test")

    def test_verifier_rejects_aiv_tpop_from_aic_into_mat(self):
        """AIV tpop_from_aic must land in Vec, not Mat."""

        @pl.program
        class BadProgram:
            @pl.function(type=pl.FunctionType.AIV)
            def bad_aiv(self):
                _: pl.Tile[[16, 128], pl.BF16, pl.MemorySpace.Mat, pl.TileView()] = pl.tpop_from_aic(split=0)

        prop_set = passes.IRPropertySet()
        prop_set.insert(passes.IRProperty.MixedKernelExpanded)

        with pytest.raises(pypto.Error, match=re.escape("tile.tpop_from_aic result in MemorySpace::Vec")):
            passes.verify_properties(prop_set, BadProgram, "test")

    def test_verifier_rejects_cross_core_missing_pipe_setup(self):
        """AIC/AIV kernels with tpush/tpop must provide pipe setup."""

        @pl.program
        class BadProgram:
            @pl.function(type=pl.FunctionType.AIC)
            def bad_aic(self):
                _: pl.Tile[
                    [16, 128],
                    pl.BF16,
                    pl.MemorySpace.Mat,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
                ] = pl.tpop_from_aiv(split=0)

            @pl.function(type=pl.FunctionType.AIV)
            def bad_aiv(self):
                x: pl.Tile[[16, 128], pl.FP32, pl.TileView()] = pl.tpop_from_aic(split=0)
                _ = pl.exp(x)

        prop_set = passes.IRPropertySet()
        prop_set.insert(passes.IRProperty.MixedKernelExpanded)

        with pytest.raises(
            pypto.Error,
            match=re.escape("uses cross-core tile ops but has no 'system.aic_initialize_pipe' call"),
        ):
            passes.verify_properties(prop_set, BadProgram, "test")

    def test_verifier_rejects_missing_tfree_for_tpop(self):
        """Cross-core tpop chains must release their slot with a matching tfree."""

        @pl.program
        class BadProgram:
            @pl.function(type=pl.FunctionType.AIV)
            def bad_aiv(self):
                pipe_buf = pl.reserve_buffer(name="c2v_slot_buffer", size=4096, base=0x1000)
                pl.aiv_initialize_pipe(dir_mask=1, slot_size=512, c2v_consumer_buf=pipe_buf)
                _: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(split=0)

        prop_set = passes.IRPropertySet()
        prop_set.insert(passes.IRProperty.MixedKernelExpanded)

        with pytest.raises(
            pypto.Error,
            match=re.escape("uses tile.tpop_from_aic but has no matching 'system.tfree_to_aic' call"),
        ):
            passes.verify_properties(prop_set, BadProgram, "test")

    def test_verifier_allows_grouped_tpop_use_tfree(self):
        """Multiple live tpops are allowed as long as each one is eventually freed."""

        @pl.program
        class GroupedTpopProgram:
            @pl.function(type=pl.FunctionType.AIC)
            def bad_aic(self):
                pipe_buf = pl.reserve_buffer(name="v2c_slot_buffer", size=4096, base=0x1000)
                pl.aic_initialize_pipe(dir_mask=2, slot_size=512, v2c_consumer_buf=pipe_buf)
                first: pl.Tile[
                    [16, 16],
                    pl.FP16,
                    pl.MemorySpace.Mat,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
                ] = pl.tpop_from_aiv(split=0)
                second: pl.Tile[
                    [16, 16],
                    pl.FP16,
                    pl.MemorySpace.Mat,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
                ] = pl.tpop_from_aiv(split=0)
                first_left = pl.move(first, target_memory=pl.MemorySpace.Left)
                second_right = pl.move(second, target_memory=pl.MemorySpace.Right)
                pl.tfree_to_aiv(first)
                pl.tfree_to_aiv(second)
                _ = pl.matmul(first_left, second_right)

        prop_set = passes.IRPropertySet()
        prop_set.insert(passes.IRProperty.MixedKernelExpanded)

        passes.verify_properties(prop_set, GroupedTpopProgram, "test")

    def test_verifier_allows_multiple_explicit_pipe_buffers(self):
        """Multiple explicit pipe ids may have separate reserve/import buffers."""

        @pl.program
        class MultiPipeSetupProgram:
            @pl.function(type=pl.FunctionType.AIC)
            def cube_consumer(self):
                v2c_0 = pl.reserve_buffer(name="v2c_slot_buffer_0", size=4096, base=0x1000)
                v2c_1 = pl.reserve_buffer(name="v2c_slot_buffer_1", size=4096, base=0x2000)
                pl.aic_initialize_pipe(pl.const(0, pl.INT32), v2c_0, dir_mask=2, slot_size=512, id=0)
                pl.aic_initialize_pipe(pl.const(0, pl.INT32), v2c_1, dir_mask=2, slot_size=512, id=1)
                first: pl.Tile[
                    [16, 16],
                    pl.FP16,
                    pl.MemorySpace.Mat,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
                ] = pl.tpop_from_aiv(split=0, id=0)
                second: pl.Tile[
                    [16, 16],
                    pl.FP16,
                    pl.MemorySpace.Mat,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
                ] = pl.tpop_from_aiv(split=0, id=1)
                pl.tfree_to_aiv(first, id=0)
                pl.tfree_to_aiv(second, id=1)

            @pl.function(type=pl.FunctionType.AIV)
            def vector_producer(self):
                v2c_0 = pl.import_peer_buffer(name="v2c_slot_buffer_0", peer_func="cube_consumer")
                v2c_1 = pl.import_peer_buffer(name="v2c_slot_buffer_1", peer_func="cube_consumer")
                pl.aiv_initialize_pipe(pl.const(0, pl.INT32), v2c_0, dir_mask=2, slot_size=512, id=0)
                pl.aiv_initialize_pipe(pl.const(0, pl.INT32), v2c_1, dir_mask=2, slot_size=512, id=1)

        prop_set = passes.IRPropertySet()
        prop_set.insert(passes.IRProperty.MixedKernelExpanded)

        passes.verify_properties(prop_set, MultiPipeSetupProgram, "test")

    def test_verifier_rejects_underprovisioned_multiple_explicit_pipe_buffers(self):
        """Every initialized pipe direction must have its own reserve/import buffer."""

        @pl.program
        class BadProgram:
            @pl.function(type=pl.FunctionType.AIC)
            def cube_consumer(self):
                v2c_0 = pl.reserve_buffer(name="v2c_slot_buffer_0", size=4096, base=0x1000)
                pl.aic_initialize_pipe(pl.const(0, pl.INT32), v2c_0, dir_mask=2, slot_size=512, id=0)
                pl.aic_initialize_pipe(pl.const(0, pl.INT32), v2c_0, dir_mask=2, slot_size=512, id=1)
                first: pl.Tile[
                    [16, 16],
                    pl.FP16,
                    pl.MemorySpace.Mat,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
                ] = pl.tpop_from_aiv(split=0, id=0)
                second: pl.Tile[
                    [16, 16],
                    pl.FP16,
                    pl.MemorySpace.Mat,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
                ] = pl.tpop_from_aiv(split=0, id=1)
                pl.tfree_to_aiv(first, id=0)
                pl.tfree_to_aiv(second, id=1)

        prop_set = passes.IRPropertySet()
        prop_set.insert(passes.IRProperty.MixedKernelExpanded)

        with pytest.raises(
            pypto.Error,
            match=re.escape(
                "Function 'cube_consumer' has fewer 'system.reserve_buffer' calls than initialized pipe "
                "directions require"
            ),
        ):
            passes.verify_properties(prop_set, BadProgram, "test")

    def test_verifier_rejects_unmatched_tfree(self):
        """A stray or duplicate tfree must be rejected explicitly."""

        @pl.program
        class BadProgram:
            @pl.function(type=pl.FunctionType.AIV)
            def bad_aiv(self):
                pipe_buf = pl.reserve_buffer(name="c2v_slot_buffer", size=4096, base=0x1000)
                pl.aiv_initialize_pipe(dir_mask=1, slot_size=512, c2v_consumer_buf=pipe_buf)
                popped: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                    split=0
                )
                pl.tfree_to_aic(popped)
                pl.tfree_to_aic(popped)

        prop_set = passes.IRPropertySet()
        prop_set.insert(passes.IRProperty.MixedKernelExpanded)

        with pytest.raises(
            pypto.Error,
            match=re.escape(
                "has 'system.tfree_to_aic' without a matching outstanding tpop on the same tile value"
            ),
        ):
            passes.verify_properties(prop_set, BadProgram, "test")

    def test_verifier_rejects_late_pipe_setup(self):
        """Pipe setup must appear before the first cross-core op."""

        @pl.program
        class BadProgram:
            @pl.function(type=pl.FunctionType.AIV)
            def bad_aiv(self):
                popped: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                    split=0
                )
                processed = pl.exp(popped)
                pl.tfree_to_aic(popped)
                pipe_buf = pl.reserve_buffer(name="c2v_slot_buffer", size=4096, base=0x1000)
                pl.aiv_initialize_pipe(dir_mask=1, slot_size=512, c2v_consumer_buf=pipe_buf)
                _ = processed

        prop_set = passes.IRPropertySet()
        prop_set.insert(passes.IRProperty.MixedKernelExpanded)

        with pytest.raises(
            pypto.Error,
            match=re.escape("uses cross-core tile ops but has no 'system.aiv_initialize_pipe' call"),
        ):
            passes.verify_properties(prop_set, BadProgram, "test")


class TestAutoPipeSetup:
    """Test auto-generated reserve/import/initialize_pipe setup."""

    def test_register_writeback_alias_keeps_tfree_after_scope_consumers(self):
        """A second scope and a final Tile store still borrow the original slot."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                x: pl.Tensor[[16, 16], pl.BF16],
                y: pl.Tensor[[16, 16], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                lhs = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
                rhs = pl.load(y, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
                left = pl.move(lhs, target_memory=pl.Mem.Left)
                right = pl.move(rhs, target_memory=pl.Mem.Right)
                product = pl.matmul(left, right)
                received = pl.move(
                    product,
                    target_memory=pl.Mem.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                flat = pl.reshape(received, [256])
                with pl.reg_scope():
                    value = pl.reg.load(flat, lanes=64)
                    mask = pl.reg.active_mask(32, lanes=64)
                    updated = pl.reg.store(flat, value=value, mask=mask)
                pl.tfree_to_aic(updated, id=0)
                with pl.reg_scope():
                    value2 = pl.reg.load(updated, lanes=64)
                    offsets = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
                    mask2 = pl.reg.full_mask(lanes=64)
                    scattered = pl.reg.scatter(updated, offsets, value2, mask2)
                view = pl.reshape(scattered, [16, 16])
                out = pl.store(view, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIV)
            def main_aiv(
                self,
                x: pl.Tensor[[16, 16], pl.BF16],
                y: pl.Tensor[[16, 16], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                buffer = pl.reserve_buffer(name="main_c2v_slot_buffer", size=2048)
                pl.aiv_initialize_pipe(buffer, pl.const(0, pl.INT32), dir_mask=1, slot_size=1024, slot_num=2)
                received: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec, pl.TileView()] = pl.tpop_from_aic(split=0)
                flat = pl.reshape(received, [256])
                with pl.reg_scope():
                    value = pl.reg.load(flat, lanes=64)
                    mask = pl.reg.active_mask(32, lanes=64)
                    updated = pl.reg.store(flat, value=value, mask=mask)
                with pl.reg_scope():
                    value2 = pl.reg.load(updated, lanes=64)
                    offsets = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
                    mask2 = pl.reg.full_mask(lanes=64)
                    scattered = pl.reg.scatter(updated, offsets, value2, mask2)
                view = pl.reshape(scattered, [16, 16])
                out = pl.store(view, [0, 0], out)
                # Retiming keeps the authored pipe id, but frees the canonical pop.
                pl.tfree_to_aic(received, id=0)
                return out

        _assert_function_equal(_expand_raw(Before), Expected, "main_aiv")

    def test_register_writeback_preserves_fifo_prefix_release_order(self):
        """The second pop cannot release the first slot while its alias is live."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                x: pl.Tensor[[16, 16], pl.BF16],
                y: pl.Tensor[[16, 16], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                lhs = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
                rhs = pl.load(y, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
                left = pl.move(lhs, target_memory=pl.Mem.Left)
                right = pl.move(rhs, target_memory=pl.Mem.Right)
                product = pl.matmul(left, right)
                first = pl.move(
                    product,
                    target_memory=pl.Mem.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                second = pl.move(
                    product,
                    target_memory=pl.Mem.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                flat = pl.reshape(first, [256])
                with pl.reg_scope():
                    value = pl.reg.load(flat, lanes=64)
                    updated = pl.reg.store(flat, value=value)
                out = pl.store(second, [0, 0], out)
                view = pl.reshape(updated, [16, 16])
                out = pl.store(view, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIV)
            def main_aiv(
                self,
                x: pl.Tensor[[16, 16], pl.BF16],
                y: pl.Tensor[[16, 16], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                buffer = pl.reserve_buffer(name="main_c2v_slot_buffer", size=2048)
                pl.aiv_initialize_pipe(buffer, pl.const(0, pl.INT32), dir_mask=1, slot_size=1024, slot_num=2)
                first: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec, pl.TileView()] = pl.tpop_from_aic(split=0)
                second: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec, pl.TileView()] = pl.tpop_from_aic(split=0)
                flat = pl.reshape(first, [256])
                with pl.reg_scope():
                    value = pl.reg.load(flat, lanes=64)
                    updated = pl.reg.store(flat, value=value)
                out = pl.store(second, [0, 0], out)
                view = pl.reshape(updated, [16, 16])
                out = pl.store(view, [0, 0], out)
                pl.tfree_to_aic(first)
                pl.tfree_to_aic(second)
                return out

        _assert_function_equal(_expand_raw(Before), Expected, "main_aiv")

    def test_register_writeback_lifetime_is_local_to_each_loop_iteration(self):
        """A nonescaping receive is freed after the store on every iteration."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                x: pl.Tensor[[16, 16], pl.BF16],
                y: pl.Tensor[[16, 16], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                lhs = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
                rhs = pl.load(y, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
                left = pl.move(lhs, target_memory=pl.Mem.Left)
                right = pl.move(rhs, target_memory=pl.Mem.Right)
                product = pl.matmul(left, right)
                for _ in pl.range(4):
                    received = pl.move(
                        product,
                        target_memory=pl.Mem.Vec,
                        blayout=pl.TileLayout.row_major,
                        slayout=pl.TileLayout.none_box,
                    )
                    flat = pl.reshape(received, [256])
                    with pl.reg_scope():
                        value = pl.reg.load(flat, lanes=64)
                        updated = pl.reg.store(flat, value=value)
                    view = pl.reshape(updated, [16, 16])
                    out = pl.store(view, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIV)
            def main_aiv(
                self,
                x: pl.Tensor[[16, 16], pl.BF16],
                y: pl.Tensor[[16, 16], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                buffer = pl.reserve_buffer(name="main_c2v_slot_buffer", size=2048)
                pl.aiv_initialize_pipe(buffer, pl.const(0, pl.INT32), dir_mask=1, slot_size=1024, slot_num=2)
                for _ in pl.range(4):
                    received: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec, pl.TileView()] = pl.tpop_from_aic(
                        split=0
                    )
                    flat = pl.reshape(received, [256])
                    with pl.reg_scope():
                        value = pl.reg.load(flat, lanes=64)
                        updated = pl.reg.store(flat, value=value)
                    view = pl.reshape(updated, [16, 16])
                    out = pl.store(view, [0, 0], out)
                    pl.tfree_to_aic(received)
                return out

        _assert_function_equal(_expand_raw(Before), Expected, "main_aiv")

    def test_register_writeback_loop_result_retains_outer_receive(self):
        """An outer receive stays live through an invariant loop-carried alias."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                x: pl.Tensor[[16, 16], pl.BF16],
                y: pl.Tensor[[16, 16], pl.BF16],
                count: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                lhs = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
                rhs = pl.load(y, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
                left = pl.move(lhs, target_memory=pl.Mem.Left)
                right = pl.move(rhs, target_memory=pl.Mem.Right)
                product = pl.matmul(left, right)
                received = pl.move(
                    product,
                    target_memory=pl.Mem.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                flat = pl.reshape(received, [256])
                for _, (carried,) in pl.range(count, init_values=(flat,)):
                    with pl.reg_scope():
                        value = pl.reg.load(carried, lanes=64)
                        updated = pl.reg.store(carried, value=value)
                    result = pl.yield_(updated)
                view = pl.reshape(result, [16, 16])
                out = pl.store(view, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIV)
            def main_aiv(
                self,
                x: pl.Tensor[[16, 16], pl.BF16],
                y: pl.Tensor[[16, 16], pl.BF16],
                count: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                buffer = pl.reserve_buffer(name="main_c2v_slot_buffer", size=2048)
                pl.aiv_initialize_pipe(buffer, pl.const(0, pl.INT32), dir_mask=1, slot_size=1024, slot_num=2)
                received: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec, pl.TileView()] = pl.tpop_from_aic(split=0)
                flat = pl.reshape(received, [256])
                for _, (carried,) in pl.range(count, init_values=(flat,)):
                    with pl.reg_scope():
                        value = pl.reg.load(carried, lanes=64)
                        updated = pl.reg.store(carried, value=value)
                    result = pl.yield_(updated)
                view = pl.reshape(result, [16, 16])
                out = pl.store(view, [0, 0], out)
                pl.tfree_to_aic(received)
                return out

        _assert_function_equal(_expand_raw(Before), Expected, "main_aiv")

    def test_register_writeback_cannot_return_borrowed_slot(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self, x: pl.Tensor[[16, 16], pl.BF16], y: pl.Tensor[[16, 16], pl.BF16]
            ) -> pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec]:
                lhs = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
                rhs = pl.load(y, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
                left = pl.move(lhs, target_memory=pl.Mem.Left)
                right = pl.move(rhs, target_memory=pl.Mem.Right)
                product = pl.matmul(left, right)
                received = pl.move(
                    product,
                    target_memory=pl.Mem.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                flat = pl.reshape(received, [256])
                with pl.reg_scope():
                    value = pl.reg.load(flat, lanes=64)
                    updated = pl.reg.store(flat, value=value)
                return pl.reshape(updated, [16, 16])

        with pytest.raises(ValueError, match="FIFO-backed Tile cannot escape"):
            _expand_raw(Before)

    def test_register_writeback_cannot_yield_branch_local_slot(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                condition: pl.Scalar[pl.BOOL],
                x: pl.Tensor[[16, 16], pl.BF16],
                y: pl.Tensor[[16, 16], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                lhs = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
                rhs = pl.load(y, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
                left = pl.move(lhs, target_memory=pl.Mem.Left)
                right = pl.move(rhs, target_memory=pl.Mem.Right)
                product = pl.matmul(left, right)
                if condition:
                    received = pl.move(
                        product,
                        target_memory=pl.Mem.Vec,
                        blayout=pl.TileLayout.row_major,
                        slayout=pl.TileLayout.none_box,
                    )
                    flat = pl.reshape(received, [256])
                    with pl.reg_scope():
                        value = pl.reg.load(flat, lanes=64)
                        updated = pl.reg.store(flat, value=value)
                    selected = pl.reshape(updated, [16, 16])
                else:
                    selected = pl.tile.full([16, 16], pl.FP32, 1.0)
                out = pl.store(selected, [0, 0], out)
                return out

        with pytest.raises(ValueError, match="FIFO-backed Tile cannot escape"):
            _expand_raw(Before)

    def test_register_writeback_rejects_nested_if_return(self):
        """The branch must inherit provenance from a writeback in the outer scope."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(self, condition: pl.Scalar[pl.BOOL]) -> pl.Tile[[256], pl.FP32, pl.Mem.Vec]:
                cube: pl.Tile[[16, 16], pl.FP16, pl.Mem.Mat] = pl.tpop_from_aiv(split=0)
                pl.tfree_to_aiv(cube)
                received: pl.Tile[[256], pl.FP32, pl.Mem.Vec] = pl.tpop_from_aic(split=0)
                with pl.reg_scope():
                    value = pl.reg.load(received, lanes=64)
                    updated = pl.reg.store(received, value=value)
                if condition:
                    return updated
                return pl.tile.full([256], pl.FP32, 1.0)

        with pytest.raises(ValueError, match="FIFO-backed Tile cannot escape"):
            _expand_raw(Before)

    def test_register_writeback_rejects_nested_loop_return(self):
        """A direct outer receive cannot escape through a doubly nested return."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(self, condition: pl.Scalar[pl.BOOL]) -> pl.Tile[[256], pl.FP32, pl.Mem.Vec]:
                cube: pl.Tile[[16, 16], pl.FP16, pl.Mem.Mat] = pl.tpop_from_aiv(split=0)
                pl.tfree_to_aiv(cube)
                received: pl.Tile[[256], pl.FP32, pl.Mem.Vec] = pl.tpop_from_aic(split=0)
                with pl.reg_scope():
                    value = pl.reg.load(received, lanes=64)
                    _updated = pl.reg.store(received, value=value)
                for _ in pl.range(4):
                    if condition:
                        return received
                return pl.tile.full([256], pl.FP32, 1.0)

        with pytest.raises(ValueError, match="FIFO-backed Tile cannot escape"):
            _expand_raw(Before)

    def test_register_writeback_rejects_nested_while_return(self):
        """An outer writeback cannot escape through a while-body return."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(self, condition: pl.Scalar[pl.BOOL]) -> pl.Tile[[256], pl.FP32, pl.Mem.Vec]:
                cube: pl.Tile[[16, 16], pl.FP16, pl.Mem.Mat] = pl.tpop_from_aiv(split=0)
                pl.tfree_to_aiv(cube)
                received: pl.Tile[[256], pl.FP32, pl.Mem.Vec] = pl.tpop_from_aic(split=0)
                with pl.reg_scope():
                    value = pl.reg.load(received, lanes=64)
                    updated = pl.reg.store(received, value=value)
                while condition:
                    return updated
                return pl.tile.full([256], pl.FP32, 1.0)

        with pytest.raises(ValueError, match="FIFO-backed Tile cannot escape"):
            _expand_raw(Before)

    def test_register_writeback_nested_loop_pipe_overlap(self):
        """A nested loop cannot release the still-live outer FIFO prefix."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
                cube: pl.Tile[[16, 16], pl.FP16, pl.Mem.Mat] = pl.tpop_from_aiv(split=0)
                pl.tfree_to_aiv(cube)
                received: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tpop_from_aic(split=0)
                flat = pl.reshape(received, [256])
                with pl.reg_scope():
                    value = pl.reg.load(flat, lanes=64)
                    updated = pl.reg.store(flat, value=value)
                for _ in pl.range(4):
                    inner: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tpop_from_aic(split=0)
                    out = pl.store(inner, [0, 0], out)
                    pl.tfree_to_aic(inner)
                out = pl.store(pl.reshape(updated, [16, 16]), [0, 0], out)
                return out

        with pytest.raises(ValueError, match="nested body cannot reuse a pipe with an outstanding"):
            _expand_raw(Before)

    def test_register_writeback_nested_branch_pipe_overlap(self):
        """A conditional receive cannot release the still-live outer FIFO prefix."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self, condition: pl.Scalar[pl.BOOL], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                cube: pl.Tile[[16, 16], pl.FP16, pl.Mem.Mat] = pl.tpop_from_aiv(split=0)
                pl.tfree_to_aiv(cube)
                received: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tpop_from_aic(split=0)
                flat = pl.reshape(received, [256])
                with pl.reg_scope():
                    value = pl.reg.load(flat, lanes=64)
                    updated = pl.reg.store(flat, value=value)
                if condition:
                    inner: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tpop_from_aic(split=0)
                    out = pl.store(inner, [0, 0], out)
                    pl.tfree_to_aic(inner)
                out = pl.store(pl.reshape(updated, [16, 16]), [0, 0], out)
                return out

        with pytest.raises(ValueError, match="nested body cannot reuse a pipe with an outstanding"):
            _expand_raw(Before)

    def test_register_writeback_releases_outer_slot_before_nested_loop(self):
        """Finishing the outer consumers before the loop makes same-pipe reuse safe."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
                cube: pl.Tile[[16, 16], pl.FP16, pl.Mem.Mat] = pl.tpop_from_aiv(split=0)
                pl.tfree_to_aiv(cube)
                received: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tpop_from_aic(split=0)
                flat = pl.reshape(received, [256])
                with pl.reg_scope():
                    value = pl.reg.load(flat, lanes=64)
                    updated = pl.reg.store(flat, value=value)
                out = pl.store(pl.reshape(updated, [16, 16]), [0, 0], out)
                pl.tfree_to_aic(received)
                for _ in pl.range(4):
                    inner: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tpop_from_aic(split=0)
                    out = pl.store(inner, [0, 0], out)
                    pl.tfree_to_aic(inner)
                return out

        after = _expand_raw(Before)
        aiv = after.get_function("main_aiv")
        assert aiv is not None
        statements = _flatten_top_level_stmts(aiv.body)
        free_index = next(
            i for i, stmt in enumerate(statements) if _get_stmt_op_name(stmt) in _AUTO_TFREE_OPS
        )
        loop_index = next(i for i, stmt in enumerate(statements) if isinstance(stmt, ir.ForStmt))
        assert free_index < loop_index
        ir.assert_structural_equal(passes.expand_mixed_kernel()(after), after)

    def test_register_writeback_rejects_changing_loop_storage(self):
        """A zero-trip loop still returns its initial FIFO slot."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                x: pl.Tensor[[16, 16], pl.BF16],
                y: pl.Tensor[[16, 16], pl.BF16],
                count: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                lhs = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
                rhs = pl.load(y, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
                left = pl.move(lhs, target_memory=pl.Mem.Left)
                right = pl.move(rhs, target_memory=pl.Mem.Right)
                product = pl.matmul(left, right)
                received = pl.move(product, target_memory=pl.Mem.Vec)
                flat = pl.reshape(received, [256])
                for _, (carried,) in pl.range(count, init_values=(flat,)):
                    local = pl.tile.full([256], pl.FP32, 1.0)
                    with pl.reg_scope():
                        value = pl.reg.load(carried, lanes=64)
                        updated = pl.reg.store(local, value=value)
                    result = pl.yield_(updated)
                view = pl.reshape(result, [16, 16])
                out = pl.store(view, [0, 0], out)
                return out

        with pytest.raises(ValueError, match="loop carry must preserve the same received slot"):
            _expand_raw(Before)

    def test_register_writeback_rejects_ambiguous_branch_storage(self):
        """A branch result must not lose the borrowed alternative's lifetime."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                x: pl.Tensor[[16, 16], pl.BF16],
                y: pl.Tensor[[16, 16], pl.BF16],
                condition: pl.Scalar[pl.BOOL],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                lhs = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
                rhs = pl.load(y, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
                left = pl.move(lhs, target_memory=pl.Mem.Left)
                right = pl.move(rhs, target_memory=pl.Mem.Right)
                product = pl.matmul(left, right)
                received = pl.move(product, target_memory=pl.Mem.Vec)
                flat = pl.reshape(received, [256])
                if condition:
                    with pl.reg_scope():
                        value = pl.reg.load(flat, lanes=64)
                        updated = pl.reg.store(flat, value=value)
                    selected = updated
                else:
                    selected = pl.tile.full([256], pl.FP32, 1.0)
                view = pl.reshape(selected, [16, 16])
                out = pl.store(view, [0, 0], out)
                return out

        with pytest.raises(ValueError, match="control-flow result must preserve the same received slot"):
            _expand_raw(Before)

    def test_bidirectional_different_slot_sizes_uses_max(self):
        """Bidirectional kernels with different per-direction tile sizes use max as slot_size."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                x_tile = pl.load(x, [0, 0], [16, 128])
                x_sum = pl.add(x_tile, x_tile)
                x_sum_mat = pl.move(x_sum, target_memory=pl.MemorySpace.Mat)
                x_sum_left = pl.move(x_sum_mat, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_sum_left, y_right)
                z_vec = pl.move(
                    z_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                out_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(z_vec, [0, 0], out_0)
                return out_0

        # V2C: BF16 [16,128] = 4096 bytes; C2V: FP32 [16,128] = 8192 bytes; max = 8192
        # default slot_num=2, buffer_size = 8192 * 2 = 16384
        After = _expand_raw(Before)

        @pl.program
        class ExpAIC:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ):
                v2c = pl.reserve_buffer(name="main_incore_0_v2c_slot_buffer", size=16384)
                c2v = pl.import_peer_buffer(
                    name="main_incore_0_c2v_slot_buffer", peer_func="main_incore_0_aiv"
                )
                pl.aic_initialize_pipe(c2v, v2c, dir_mask=3, slot_size=8192, slot_num=2)
                x_sum_mat: pl.Tile[[16, 128], pl.BF16, pl.Mem.Mat] = pl.tpop_from_aiv(
                    shape=[16, 128], dtype=pl.BF16, split=0
                )
                x_sum_left = pl.move(x_sum_mat, target_memory=pl.MemorySpace.Left)
                pl.tfree_to_aiv(x_sum_mat)
                y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_sum_left, y_right)
                pl.tpush_to_aiv(z_tile, split=0)

        @pl.program
        class ExpAIV:
            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                v2c = pl.import_peer_buffer(
                    name="main_incore_0_v2c_slot_buffer", peer_func="main_incore_0_aic"
                )
                c2v = pl.reserve_buffer(name="main_incore_0_c2v_slot_buffer", size=16384)
                pl.aiv_initialize_pipe(c2v, v2c, dir_mask=3, slot_size=8192, slot_num=2)
                x_tile = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Vec)
                x_sum = pl.add(x_tile, x_tile)
                x_sum_nz: pl.Tile[
                    [16, 128],
                    pl.BF16,
                    pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
                ] = pl.move(
                    x_sum,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.row_major,
                )
                pl.tpush_to_aic(x_sum_nz, split=0)
                z_vec: pl.Tile[[16, 128], pl.FP32, pl.Mem.Vec, pl.TileView()] = pl.tpop_from_aic(
                    shape=[16, 128], dtype=pl.FP32, split=0
                )
                out_0_store: pl.Tensor[[16, 128], pl.FP32] = pl.store(z_vec, [0, 0], out_0)
                pl.tfree_to_aic(z_vec)
                return out_0_store

        _assert_function_equal(After, ExpAIC, "main_incore_0_aic")
        _assert_function_equal(After, ExpAIV, "main_incore_0_aiv")

    def test_auto_pipe_setup_inserted_for_c2v_kernel(self):
        """C2V-only kernels should auto-insert import on AIC and reserve on AIV."""
        After = _expand_raw(_make_matmul_program())

        @pl.program
        class ExpAIC:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ):
                c2v = pl.import_peer_buffer(
                    name="main_incore_0_c2v_slot_buffer", peer_func="main_incore_0_aiv"
                )
                pl.aic_initialize_pipe(c2v, pl.const(0, pl.INT32), dir_mask=1, slot_size=8192, slot_num=2)
                x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z = pl.matmul(x_left, y_right)
                pl.tpush_to_aiv(z, split=0)

        @pl.program
        class ExpAIV:
            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                c2v = pl.reserve_buffer(name="main_incore_0_c2v_slot_buffer", size=16384)
                pl.aiv_initialize_pipe(c2v, pl.const(0, pl.INT32), dir_mask=1, slot_size=8192, slot_num=2)
                z_vec: pl.Tile[[16, 128], pl.FP32, pl.Mem.Vec, pl.TileView()] = pl.tpop_from_aic(
                    shape=[16, 128], dtype=pl.FP32, split=0
                )
                out_0_store: pl.Tensor[[16, 128], pl.FP32] = pl.store(z_vec, [0, 0], out_0)
                pl.tfree_to_aic(z_vec)
                return out_0_store

        _assert_function_equal(After, ExpAIC, "main_incore_0_aic")
        _assert_function_equal(After, ExpAIV, "main_incore_0_aiv")

    def test_auto_tfree_inserted_after_post_tpop_move(self):
        """Auto-generated tfree should appear after the post-tpop move on the consumer side."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                x_tile = pl.load(x, [0, 0], [16, 128])
                x_left = pl.move(x_tile, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [128, 64], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                z_vec = pl.move(
                    z_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                out_0: pl.Tensor[[16, 64], pl.FP32] = pl.store(z_vec, [0, 0], out_0)
                return out_0

        After = _expand_raw(Before)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ):
                main_incore_0_v2c_slot_buffer = pl.reserve_buffer(
                    name="main_incore_0_v2c_slot_buffer", size=8192
                )
                main_incore_0_c2v_slot_buffer_import = pl.import_peer_buffer(
                    name="main_incore_0_c2v_slot_buffer",
                    peer_func="main_incore_0_aiv",
                )
                pl.aic_initialize_pipe(
                    main_incore_0_c2v_slot_buffer_import,
                    main_incore_0_v2c_slot_buffer,
                    dir_mask=3,
                    slot_size=4096,
                    slot_num=2,
                )
                x_left_mat: pl.Tile[
                    [16, 128],
                    pl.BF16,
                    pl.MemorySpace.Mat,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
                ] = pl.tpop_from_aiv(split=0)
                x_left = pl.move(
                    x_left_mat,
                    target_memory=pl.MemorySpace.Left,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.row_major,
                )
                pl.tfree_to_aiv(x_left_mat)
                y_mat = pl.load(y, [0, 0], [128, 64], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                pl.tpush_to_aiv(z_tile, split=0)

        _assert_function_equal(After, Expected, "main_incore_0_aic")

    def test_auto_tfree_stays_after_last_use_with_intermediate_dependency(self):
        """Auto tfree should stay after the true last use of the popped tile."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 16], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                y_tile = pl.load(y, [0, 0], [128, 16], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_tile, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                z_vec = pl.move(
                    z_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                z_exp = pl.exp(z_vec)
                z_sum = pl.add(z_vec, z_exp)
                out_0: pl.Tensor[[16, 16], pl.FP32] = pl.store(z_sum, [0, 0], out_0)
                return out_0

        After = _expand_raw(Before)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 16], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                main_incore_0_c2v_slot_buffer = pl.reserve_buffer(
                    name="main_incore_0_c2v_slot_buffer", size=2048
                )
                pl.aiv_initialize_pipe(
                    main_incore_0_c2v_slot_buffer,
                    pl.const(0, pl.INT32),
                    dir_mask=1,
                    slot_size=1024,
                    slot_num=2,
                )
                z_vec: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                    split=0
                )
                z_exp = pl.exp(z_vec)
                z_sum = pl.add(z_vec, z_exp)
                pl.tfree_to_aic(z_vec)
                out_0_store: pl.Tensor[[16, 16], pl.FP32] = pl.store(z_sum, [0, 0], out_0)
                return out_0_store

        _assert_function_equal(After, Expected, "main_incore_0_aiv")

    def test_alias_tfree_preserves_explicit_pipe_id(self):
        """Canonicalizing a tfree alias must keep its original pipe id kwarg.

        ``pl.tfree_to_aiv(alias, id=0)`` is canonicalized onto the tpop result
        the alias names; ``Expected`` pins that the rewrite retargets the
        argument *without* rewriting the explicit ``id=0`` to the tpop's own
        ``id=1``.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(self):
                received: pl.Tile[[16, 16], pl.FP16, pl.MemorySpace.Mat] = pl.tpop_from_aiv(
                    split=0,
                    id=1,
                )
                alias: pl.Tile[[16, 16], pl.FP16, pl.MemorySpace.Mat] = received
                pl.tfree_to_aiv(alias, id=0)
                vector_tile: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tpop_from_aic(split=0)
                pl.tfree_to_aic(vector_tile)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(self):
                main_incore_0_v2c_slot_buffer: pl.Scalar[pl.INT32] = pl.reserve_buffer(
                    name="main_incore_0_v2c_slot_buffer", size=2048, base=pl.AUTO
                )
                main_incore_0_c2v_slot_buffer_import: pl.Scalar[pl.INT32] = pl.import_peer_buffer(
                    name="main_incore_0_c2v_slot_buffer", peer_func="main_incore_0_aiv"
                )
                pl.aic_initialize_pipe(
                    main_incore_0_c2v_slot_buffer_import,
                    main_incore_0_v2c_slot_buffer,
                    dir_mask=3,
                    slot_size=1024,
                    slot_num=2,
                )
                received: pl.Tile[[16, 16], pl.FP16, pl.Mem.Mat] = pl.tpop_from_aiv(split=0, id=1)
                # The alias binding survives the split; only its tfree use is retargeted.
                alias: pl.Tile[[16, 16], pl.FP16, pl.Mem.Mat] = received  # noqa: F841
                # Retargeted onto `received`, and still `id=0`, not the tpop's `id=1`.
                pl.tfree_to_aiv(received, id=0)

            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(self):
                main_incore_0_v2c_slot_buffer_import: pl.Scalar[pl.INT32] = pl.import_peer_buffer(
                    name="main_incore_0_v2c_slot_buffer", peer_func="main_incore_0_aic"
                )
                main_incore_0_c2v_slot_buffer: pl.Scalar[pl.INT32] = pl.reserve_buffer(
                    name="main_incore_0_c2v_slot_buffer", size=2048, base=pl.AUTO
                )
                pl.aiv_initialize_pipe(
                    main_incore_0_c2v_slot_buffer,
                    main_incore_0_v2c_slot_buffer_import,
                    dir_mask=3,
                    slot_size=1024,
                    slot_num=2,
                )
                vector_tile: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tpop_from_aic(split=0)
                pl.tfree_to_aic(vector_tile)

            @pl.function(type=pl.FunctionType.Group)
            def main_incore_0(self):
                self.main_incore_0_aic()
                self.main_incore_0_aiv()

        ir.assert_structural_equal(_expand_raw(Before), Expected)

    def test_auto_tfree_does_not_hoist_user_before_if_defined_tile(self):
        """A later tpop user must stay after an if-defined tile result."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                flag: pl.Scalar[pl.INDEX],
                x: pl.Tensor[[4, 32], pl.BF16],
                y: pl.Tensor[[32, 32], pl.BF16],
                out_0: pl.Out[pl.Tensor[[4, 32], pl.FP32]],
            ) -> pl.Tensor[[4, 32], pl.FP32]:
                x_mat = pl.load(x, [0, 0], [4, 32], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [32, 32], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                z_vec = pl.move(
                    z_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                if flag == 0:
                    branch_tile = pl.exp(z_vec)
                else:
                    branch_tile = z_vec
                mixed = pl.add(z_vec, branch_tile)
                out_0: pl.Tensor[[4, 32], pl.FP32] = pl.store(mixed, [0, 0], out_0)
                return out_0

        After = _expand_raw(Before)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                flag: pl.Scalar[pl.INDEX],
                x: pl.Tensor[[4, 32], pl.BF16],
                y: pl.Tensor[[32, 32], pl.BF16],
                out_0: pl.Out[pl.Tensor[[4, 32], pl.FP32]],
            ) -> pl.Tensor[[4, 32], pl.FP32]:
                c2v = pl.reserve_buffer(name="main_incore_0_c2v_slot_buffer", size=1024)
                pl.aiv_initialize_pipe(c2v, pl.const(0, pl.INT32), dir_mask=1, slot_size=512, slot_num=2)
                z_vec: pl.Tile[[4, 32], pl.FP32, pl.Mem.Vec, pl.TileView()] = pl.tpop_from_aic(
                    shape=[4, 32], dtype=pl.FP32, split=0
                )
                if flag == 0:
                    branch_tile = pl.exp(z_vec)
                else:
                    branch_tile = z_vec
                mixed = pl.add(z_vec, branch_tile)
                pl.tfree_to_aic(z_vec)
                out_0_store: pl.Tensor[[4, 32], pl.FP32] = pl.store(mixed, [0, 0], out_0)
                return out_0_store

        _assert_function_equal(After, Expected, "main_incore_0_aiv")

    def test_auto_tfree_stays_after_if_return_var_alias(self):
        """A returned if-carried alias must keep tfree after its downstream use."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                flag: pl.Scalar[pl.INDEX],
                x: pl.Tensor[[4, 32], pl.BF16],
                y: pl.Tensor[[32, 32], pl.BF16],
                out_0: pl.Out[pl.Tensor[[4, 32], pl.FP32]],
            ) -> pl.Tensor[[4, 32], pl.FP32]:
                x_mat = pl.load(x, [0, 0], [4, 32], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [32, 32], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                z_vec = pl.move(
                    z_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                if flag == 0:
                    _then_probe = pl.exp(z_vec)
                    carried = z_vec
                else:
                    _else_probe = pl.exp(z_vec)
                    carried = z_vec
                mixed = pl.add(carried, carried)
                out_0: pl.Tensor[[4, 32], pl.FP32] = pl.store(mixed, [0, 0], out_0)
                return out_0

        After = _expand_raw(Before)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                flag: pl.Scalar[pl.INDEX],
                x: pl.Tensor[[4, 32], pl.BF16],
                y: pl.Tensor[[32, 32], pl.BF16],
                out_0: pl.Out[pl.Tensor[[4, 32], pl.FP32]],
            ) -> pl.Tensor[[4, 32], pl.FP32]:
                c2v = pl.reserve_buffer(name="main_incore_0_c2v_slot_buffer", size=1024)
                pl.aiv_initialize_pipe(c2v, pl.const(0, pl.INT32), dir_mask=1, slot_size=512, slot_num=2)
                z_vec: pl.Tile[[4, 32], pl.FP32, pl.Mem.Vec, pl.TileView()] = pl.tpop_from_aic(
                    shape=[4, 32], dtype=pl.FP32, split=0
                )
                if flag == 0:
                    carried = z_vec
                else:
                    carried = z_vec
                mixed = pl.add(carried, carried)
                pl.tfree_to_aic(z_vec)
                out_0_store: pl.Tensor[[4, 32], pl.FP32] = pl.store(mixed, [0, 0], out_0)
                return out_0_store

        _assert_function_equal(After, Expected, "main_incore_0_aiv")


# ---------------------------------------------------------------------------
# Nested structures (for loops)
# ---------------------------------------------------------------------------


class TestNestedStructures:
    """Test that mixed ops inside ForStmt are handled recursively."""

    def test_for_loop_split_and_boundaries(self):
        """Mixed ops inside a for loop -> AIC/AIV each get the loop; TPUSH/TPOP inside."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                for i in pl.range(4):
                    x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                    x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                    y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                    y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                    z_tile = pl.matmul(x_left, y_right)
                    z_vec = pl.move(
                        z_tile,
                        target_memory=pl.MemorySpace.Vec,
                        blayout=pl.TileLayout.row_major,
                        slayout=pl.TileLayout.none_box,
                    )
                    out_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(z_vec, [0, 0], out_0)
                return out_0

        After = _expand(Before)

        # Per-function comparison avoids loop-variable clash in structural equality
        @pl.program
        class ExpAIC:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ):
                for i in pl.range(4):
                    x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                    x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                    y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                    y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                    z_tile = pl.matmul(x_left, y_right)
                    pl.tpush_to_aiv(z_tile, split=0)

        @pl.program
        class ExpAIV:
            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                for i in pl.range(4):
                    z_vec: pl.Tile[[16, 128], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                        split=0
                    )
                    out_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(z_vec, [0, 0], out_0)
                return out_0

        _assert_function_equal(After, ExpAIC, "main_incore_0_aic")
        _assert_function_equal(After, ExpAIV, "main_incore_0_aiv")

        group_func = After.get_function("main_incore_0")
        assert group_func is not None
        assert group_func.func_type == pl.FunctionType.Group

    def test_bidirectional_inside_for_loop(self):
        """V->C and C->V boundaries inside same loop body.

        Pattern: load(Vec) -> add (V) -> move(Vec->Mat->Left) -> matmul (C)
                 -> move(Acc->Vec) -> exp (V) -> store
        V->C: add result flows to matmul via tpush_to_aic / tpop_from_aiv
        C->V: matmul result flows to exp via tpush_to_aiv / tpop_from_aic
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                for i in pl.range(4):
                    x_tile = pl.load(x, [0, 0], [16, 128])
                    x_sum = pl.add(x_tile, x_tile)
                    x_sum_mat = pl.move(
                        x_sum,
                        target_memory=pl.MemorySpace.Mat,
                        blayout=pl.TileLayout.col_major,
                        slayout=pl.TileLayout.row_major,
                    )
                    x_sum_left = pl.move(x_sum_mat, target_memory=pl.MemorySpace.Left)
                    y_mat = pl.load(y, [0, 0], [128, 64], target_memory=pl.MemorySpace.Mat)
                    y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                    z_tile = pl.matmul(x_sum_left, y_right)
                    z_vec = pl.move(
                        z_tile,
                        target_memory=pl.MemorySpace.Vec,
                        blayout=pl.TileLayout.row_major,
                        slayout=pl.TileLayout.none_box,
                    )
                    w_tile = pl.exp(z_vec)
                    out_0: pl.Tensor[[16, 64], pl.FP32] = pl.store(w_tile, [0, 0], out_0)
                return out_0

        After = _expand(Before)

        # Per-function comparison avoids loop-variable clash in structural equality
        @pl.program
        class ExpAIC:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ):
                for i in pl.range(4):
                    x_sum_mat: pl.Tile[
                        [16, 128],
                        pl.BF16,
                        pl.MemorySpace.Mat,
                        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
                    ] = pl.tpop_from_aiv(split=0)
                    x_sum_left = pl.move(x_sum_mat, target_memory=pl.MemorySpace.Left)
                    y_mat = pl.load(y, [0, 0], [128, 64], target_memory=pl.MemorySpace.Mat)
                    y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                    z_tile = pl.matmul(x_sum_left, y_right)
                    pl.tpush_to_aiv(z_tile, split=0)

        @pl.program
        class ExpAIV:
            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                for i in pl.range(4):
                    x_tile = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Vec)
                    x_sum = pl.add(x_tile, x_tile)
                    x_sum_nz = pl.move(
                        x_sum,
                        target_memory=pl.MemorySpace.Vec,
                        blayout=pl.TileLayout.col_major,
                        slayout=pl.TileLayout.row_major,
                    )
                    pl.tpush_to_aic(x_sum_nz, split=0)
                    z_vec: pl.Tile[[16, 64], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                        split=0
                    )
                    w_tile = pl.exp(z_vec)
                    out_0: pl.Tensor[[16, 64], pl.FP32] = pl.store(w_tile, [0, 0], out_0)
                return out_0

        _assert_function_equal(After, ExpAIC, "main_incore_0_aic")
        _assert_function_equal(After, ExpAIV, "main_incore_0_aiv")

        group_func = After.get_function("main_incore_0")
        assert group_func is not None
        assert group_func.func_type == pl.FunctionType.Group

    def test_mixed_loop_plus_flat_ops(self):
        """load(Mat) outside loop + mixed ops inside loop."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                for i in pl.range(2):
                    x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                    y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                    y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                    z_tile = pl.matmul(x_left, y_right)
                    z_vec = pl.move(
                        z_tile,
                        target_memory=pl.MemorySpace.Vec,
                        blayout=pl.TileLayout.row_major,
                        slayout=pl.TileLayout.none_box,
                    )
                    out_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(z_vec, [0, 0], out_0)
                return out_0

        After = _expand(Before)

        # Per-function comparison avoids loop-variable clash in structural equality
        @pl.program
        class ExpAIC:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ):
                x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                for i in pl.range(2):
                    x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                    y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                    y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                    z_tile = pl.matmul(x_left, y_right)
                    pl.tpush_to_aiv(z_tile, split=0)

        @pl.program
        class ExpAIV:
            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                for i in pl.range(2):
                    z_vec: pl.Tile[[16, 128], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                        split=0
                    )
                    out_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(z_vec, [0, 0], out_0)
                return out_0

        _assert_function_equal(After, ExpAIC, "main_incore_0_aic")
        _assert_function_equal(After, ExpAIV, "main_incore_0_aiv")

        group_func = After.get_function("main_incore_0")
        assert group_func is not None
        assert group_func.func_type == pl.FunctionType.Group


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_existing_group_from_cluster_outline(self):
        """Existing Group caller is rewritten to call AIC+AIV; no redundant Group wrapper."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def compute_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                z_vec = pl.move(
                    z_tile,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                out_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(z_vec, [0, 0], out_0)
                return out_0

            @pl.function(type=pl.FunctionType.Group)
            def compute_group(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                result: pl.Tensor[[16, 128], pl.FP32] = self.compute_incore_0(x, y, out_0)
                return result

        After = _expand(Before)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIC)
            def compute_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ):
                x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                pl.tpush_to_aiv(z_tile, split=0)

            @pl.function(type=pl.FunctionType.AIV)
            def compute_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                z_vec: pl.Tile[[16, 128], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                    split=0
                )
                out_0_store = pl.store(z_vec, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.Group)
            def compute_group(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                self.compute_incore_0_aic(x, y, out_0)
                result = self.compute_incore_0_aiv(x, y, out_0)
                return result

        ir.assert_structural_equal(After, Expected)


# ---------------------------------------------------------------------------
# Regression: DCE must preserve loop iter_args, yield values, and tpop ops
# ---------------------------------------------------------------------------


class TestDCERegression:
    """Regression tests for DCE and loop-state cleanup in mixed loops."""

    def test_nested_loop_store_result_remapped_to_param(self):
        """Regression for nested AIC-side stores not seen by top-level remap logic.

        The loop-local cube store stays on AIC, while the trailing cast+store stays on
        AIV. The AIV body must treat the loop store result as the updated output tensor
        parameter rather than leaving a dangling Var reference from inside the loop.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                for i in pl.range(2):
                    x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                    x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                    y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                    y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                    z_tile = pl.matmul(x_left, y_right)
                    out_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(z_tile, [0, 0], out_0)
                x_tile = pl.load(x, [0, 0], [16, 128])
                x_fp32 = pl.tile.cast(x_tile, target_type=pl.FP32, mode="round")
                out_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(x_fp32, [0, 0], out_0)
                return out_0

        After = _expand_raw(Before)

        prop_set = passes.IRPropertySet()
        prop_set.insert(passes.IRProperty.MixedKernelExpanded)
        passes.verify_properties(prop_set, After, "test")
        passes.run_verifier()(After)

        @pl.program
        class ExpAIC:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ):
                for i, (out_0_iter,) in pl.range(2, init_values=(out_0,)):
                    x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                    x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                    y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                    y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                    z_tile = pl.matmul(x_left, y_right)
                    out_0_new = pl.store(z_tile, [0, 0], out_0_iter)
                    _ = pl.yield_(out_0_new)
                pl.system.set_intra_block(10, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)

        @pl.program
        class ExpAIV:
            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                pl.system.wait_intra_block(10, pipe=pl.PipeType.MTE3, core_type=pl.KernelType.AIV)
                x_tile = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Vec)
                x_fp32 = pl.tile.cast(x_tile, target_type=pl.FP32, mode="round")
                out_0_store = pl.store(x_fp32, [0, 0], out_0)
                return out_0_store

        _assert_function_equal(After, ExpAIC, "main_incore_0_aic")
        _assert_function_equal(After, ExpAIV, "main_incore_0_aiv")

    def test_loop_accumulation_preserves_yield_and_init_values(self):
        """Regression for bugs 1+2: mixed loop with iter_args.

        Pattern: acc=0; for i { acc += matmul(x, w) }; store(acc)
        Before fix: DCE removed tile.create, tile.muls, tpop, tile.add.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                acc_0 = pl.tile.create([16, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                acc_1 = pl.tile.muls(acc_0, 0.0)
                for i, (acc_iter,) in pl.range(4, init_values=(acc_1,)):
                    x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                    x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                    w_mat = pl.load(w, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                    w_right = pl.move(w_mat, target_memory=pl.MemorySpace.Right)
                    z = pl.matmul(x_left, w_right)
                    z_vec = pl.move(
                        z,
                        target_memory=pl.MemorySpace.Vec,
                        blayout=pl.TileLayout.row_major,
                        slayout=pl.TileLayout.none_box,
                    )
                    acc_new = pl.tile.add(acc_iter, z_vec)
                    acc_out = pl.yield_(acc_new)
                out_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(acc_out, [0, 0], out_0)
                return out_0

        After = _expand(Before)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ):
                for i in pl.range(4):
                    x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                    x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                    w_mat = pl.load(w, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                    w_right = pl.move(w_mat, target_memory=pl.MemorySpace.Right)
                    z = pl.matmul(x_left, w_right)
                    pl.tpush_to_aiv(z, split=0)

            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                acc_0 = pl.tile.create([16, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                acc_1 = pl.tile.muls(acc_0, 0.0)
                for i, (acc_iter,) in pl.range(4, init_values=(acc_1,)):
                    z_vec: pl.Tile[[16, 128], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                        split=0
                    )
                    acc_new = pl.tile.add(acc_iter, z_vec)
                    acc_out = pl.yield_(acc_new)
                out_0_store = pl.store(acc_out, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.Group)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                self.main_incore_0_aic(x, w, out_0)
                self.main_incore_0_aiv(x, w, out_0)
                return out_0

        ir.assert_structural_equal(After, Expected)

    def test_bidirectional_loop_accumulation(self):
        """Regression for bugs 1+2: V->C and C->V boundaries inside accumulation loop.

        Pattern: for i { normed = add(x,x); matmul(normed, w); acc += result }
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                acc_0 = pl.tile.create([16, 64], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                acc_1 = pl.tile.muls(acc_0, 0.0)
                for i, (acc_iter,) in pl.range(4, init_values=(acc_1,)):
                    x_tile = pl.load(x, [0, 0], [16, 128])
                    x_sum = pl.add(x_tile, x_tile)
                    x_mat = pl.move(
                        x_sum,
                        target_memory=pl.MemorySpace.Mat,
                        blayout=pl.TileLayout.col_major,
                        slayout=pl.TileLayout.row_major,
                    )
                    x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                    w_mat = pl.load(w, [0, 0], [128, 64], target_memory=pl.MemorySpace.Mat)
                    w_right = pl.move(w_mat, target_memory=pl.MemorySpace.Right)
                    z = pl.matmul(x_left, w_right)
                    z_vec = pl.move(
                        z,
                        target_memory=pl.MemorySpace.Vec,
                        blayout=pl.TileLayout.row_major,
                        slayout=pl.TileLayout.none_box,
                    )
                    acc_new = pl.tile.add(acc_iter, z_vec)
                    acc_out = pl.yield_(acc_new)
                out_0: pl.Tensor[[16, 64], pl.FP32] = pl.store(acc_out, [0, 0], out_0)
                return out_0

        After = _expand(Before)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ):
                for i in pl.range(4):
                    x_sum_mat: pl.Tile[
                        [16, 128],
                        pl.BF16,
                        pl.MemorySpace.Mat,
                        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
                    ] = pl.tpop_from_aiv(split=0)
                    x_left = pl.move(x_sum_mat, target_memory=pl.MemorySpace.Left)
                    w_mat = pl.load(w, [0, 0], [128, 64], target_memory=pl.MemorySpace.Mat)
                    w_right = pl.move(w_mat, target_memory=pl.MemorySpace.Right)
                    z = pl.matmul(x_left, w_right)
                    pl.tpush_to_aiv(z, split=0)

            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                acc_0 = pl.tile.create([16, 64], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                acc_1 = pl.tile.muls(acc_0, 0.0)
                for i, (acc_iter,) in pl.range(4, init_values=(acc_1,)):
                    x_tile = pl.load(x, [0, 0], [16, 128], target_memory=pl.Mem.Vec)
                    x_sum = pl.add(x_tile, x_tile)
                    x_sum_nz = pl.move(
                        x_sum,
                        target_memory=pl.MemorySpace.Vec,
                        blayout=pl.TileLayout.col_major,
                        slayout=pl.TileLayout.row_major,
                    )
                    pl.tpush_to_aic(x_sum_nz, split=0)
                    z_vec: pl.Tile[[16, 64], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                        split=0
                    )
                    acc_new = pl.tile.add(acc_iter, z_vec)
                    acc_out = pl.yield_(acc_new)
                out_0_store = pl.store(acc_out, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.Group)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                self.main_incore_0_aic(x, w, out_0)
                self.main_incore_0_aiv(x, w, out_0)
                return out_0

        ir.assert_structural_equal(After, Expected)

    def test_tpop_preserved_when_result_unused(self):
        """Regression for bug 4: tpop must be preserved even when its result is unused.

        If AIC pushes a value (tpush is a side effect, always kept) but AIV's
        tpop result is dead, removing the tpop desynchronizes the communication
        queues, causing deadlock at runtime.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                w_mat = pl.load(w, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                w_right = pl.move(w_mat, target_memory=pl.MemorySpace.Right)
                z = pl.matmul(x_left, w_right)
                _z_vec = pl.move(
                    z,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                # z_vec is dead — only a separate load+cast+store returns a value
                x_tile = pl.load(x, [0, 0], [16, 128])
                x_fp32 = pl.tile.cast(x_tile, target_type=pl.FP32, mode="round")
                out_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(x_fp32, [0, 0], out_0)
                return out_0

        After = _expand(Before)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ):
                x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                w_mat = pl.load(w, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                w_right = pl.move(w_mat, target_memory=pl.MemorySpace.Right)
                z = pl.matmul(x_left, w_right)
                pl.tpush_to_aiv(z, split=0)

            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                _z_vec: pl.Tile[[16, 128], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                    split=0
                )
                x_tile = pl.load(x, [0, 0], [16, 128], target_memory=pl.Mem.Vec)
                x_fp32 = pl.tile.cast(x_tile, target_type=pl.FP32, mode="round")
                out_0_store = pl.store(x_fp32, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.Group)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                self.main_incore_0_aic(x, w, out_0)
                self.main_incore_0_aiv(x, w, out_0)
                return out_0

        ir.assert_structural_equal(After, Expected)

    def test_multiple_iter_args_preserved(self):
        """Regression for bugs 1+2: multiple iter_args (gate+up accumulators).

        Models the MLP gate/up accumulation pattern from Qwen3.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[4, 256], pl.BF16],
                wg: pl.Tensor[[256, 32], pl.BF16],
                wu: pl.Tensor[[256, 32], pl.BF16],
                out_0: pl.Out[pl.Tensor[[4, 32], pl.FP32]],
            ) -> pl.Tensor[[4, 32], pl.FP32]:
                gate_0 = pl.tile.create([4, 32], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                up_0 = pl.tile.create([4, 32], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                gate_1 = pl.tile.muls(gate_0, 0.0)
                up_1 = pl.tile.muls(up_0, 0.0)
                for i, (gate_iter, up_iter) in pl.range(2, init_values=(gate_1, up_1)):
                    x_mat = pl.load(x, [0, 0], [4, 256], target_memory=pl.MemorySpace.Mat)
                    x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                    wg_mat = pl.load(wg, [0, 0], [256, 32], target_memory=pl.MemorySpace.Mat)
                    wg_right = pl.move(wg_mat, target_memory=pl.MemorySpace.Right)
                    g_tile = pl.matmul(x_left, wg_right)
                    g_vec = pl.move(g_tile, target_memory=pl.MemorySpace.Vec)
                    wu_mat = pl.load(wu, [0, 0], [256, 32], target_memory=pl.MemorySpace.Mat)
                    wu_right = pl.move(wu_mat, target_memory=pl.MemorySpace.Right)
                    u_tile = pl.matmul(x_left, wu_right)
                    u_vec = pl.move(u_tile, target_memory=pl.MemorySpace.Vec)
                    gate_new = pl.tile.add(gate_iter, g_vec)
                    up_new = pl.tile.add(up_iter, u_vec)
                    gate_out, up_out = pl.yield_(gate_new, up_new)
                result = pl.tile.add(gate_out, up_out)
                out_0: pl.Tensor[[4, 32], pl.FP32] = pl.store(result, [0, 0], out_0)
                return out_0

        After = _expand(Before)

        # AIV Expected — both accumulators fully preserved
        @pl.program
        class ExpAIV:
            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                x: pl.Tensor[[4, 256], pl.BF16],
                wg: pl.Tensor[[256, 32], pl.BF16],
                wu: pl.Tensor[[256, 32], pl.BF16],
                out_0: pl.Out[pl.Tensor[[4, 32], pl.FP32]],
            ) -> pl.Tensor[[4, 32], pl.FP32]:
                gate_0 = pl.tile.create([4, 32], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                up_0 = pl.tile.create([4, 32], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                gate_1 = pl.tile.muls(gate_0, 0.0)
                up_1 = pl.tile.muls(up_0, 0.0)
                for i, (gate_iter, up_iter) in pl.range(2, init_values=(gate_1, up_1)):
                    g_vec: pl.Tile[
                        [4, 32],
                        pl.FP32,
                        pl.Mem.Vec,
                        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
                    ] = pl.tpop_from_aic(shape=[4, 32], dtype=pl.FP32, split=0)
                    u_vec: pl.Tile[
                        [4, 32],
                        pl.FP32,
                        pl.Mem.Vec,
                        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
                    ] = pl.tpop_from_aic(shape=[4, 32], dtype=pl.FP32, split=0)
                    gate_new = pl.tile.add(gate_iter, g_vec)
                    up_new = pl.tile.add(up_iter, u_vec)
                    gate_out, up_out = pl.yield_(gate_new, up_new)
                result = pl.tile.add(gate_out, up_out)
                out_0_store = pl.store(result, [0, 0], out_0)
                return out_0_store

        # AIC — dead iter_args stripped, clean counted loop
        @pl.program
        class ExpAIC:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[4, 256], pl.BF16],
                wg: pl.Tensor[[256, 32], pl.BF16],
                wu: pl.Tensor[[256, 32], pl.BF16],
                out_0: pl.Out[pl.Tensor[[4, 32], pl.FP32]],
            ):
                for i in pl.range(2):
                    x_mat = pl.load(x, [0, 0], [4, 256], target_memory=pl.MemorySpace.Mat)
                    x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                    wg_mat = pl.load(wg, [0, 0], [256, 32], target_memory=pl.MemorySpace.Mat)
                    wg_right = pl.move(wg_mat, target_memory=pl.MemorySpace.Right)
                    g_tile = pl.matmul(x_left, wg_right)
                    pl.tpush_to_aiv(g_tile, split=0)
                    wu_mat = pl.load(wu, [0, 0], [256, 32], target_memory=pl.MemorySpace.Mat)
                    wu_right = pl.move(wu_mat, target_memory=pl.MemorySpace.Right)
                    u_tile = pl.matmul(x_left, wu_right)
                    pl.tpush_to_aiv(u_tile, split=0)

        _assert_function_equal(After, ExpAIC, "main_incore_0_aic")
        _assert_function_equal(After, ExpAIV, "main_incore_0_aiv")

    def test_alive_cube_iter_arg_keeps_init_value_defs(self):
        """Regression for issue #533: alive AIC iter_arg keeps its init-value defs.

        Pattern: matmul_acc accumulates into a CUBE iter_arg across iterations.
        The return_var feeds a C→V boundary move after the loop.
        Dead VECTOR iter_arg is stripped; alive CUBE iter_arg is kept with
        init value definitions pulled from the original body and proper yield.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[16, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                # First matmul to create Acc-typed init value for CUBE iter_arg
                a_mat_0 = pl.load(a, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                a_left_0 = pl.move(a_mat_0, target_memory=pl.MemorySpace.Left)
                b_mat_0 = pl.load(b, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                b_right_0 = pl.move(b_mat_0, target_memory=pl.MemorySpace.Right)
                cube_init = pl.matmul(a_left_0, b_right_0)
                # Vec init for VECTOR iter_arg
                vec_init = pl.tile.create([16, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                vec_zero = pl.tile.muls(vec_init, 0.0)
                for i, (vec_acc, cube_carry) in pl.range(
                    4,
                    init_values=(vec_zero, cube_init),
                ):
                    a_mat = pl.load(a, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                    a_left = pl.move(a_mat, target_memory=pl.MemorySpace.Left)
                    b_mat = pl.load(b, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                    b_right = pl.move(b_mat, target_memory=pl.MemorySpace.Right)
                    # CUBE: matmul_acc accumulates into cube_carry
                    z = pl.matmul_acc(cube_carry, a_left, b_right)
                    z_vec = pl.move(z, target_memory=pl.MemorySpace.Vec)
                    # VECTOR: accumulate in Vec
                    vec_new = pl.tile.add(vec_acc, z_vec)
                    vec_out, cube_out = pl.yield_(vec_new, z)
                # After loop: BOUNDARY move uses cube return_var
                final_vec = pl.move(cube_out, target_memory=pl.MemorySpace.Vec)
                result = pl.tile.add(vec_out, final_vec)
                out_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(result, [0, 0], out_0)
                return out_0

        After = _expand(Before)

        # AIC: cube_carry alive (matmul_acc uses it + boundary move after loop)
        # vec_acc dead (only VECTOR consumers) → stripped
        @pl.program
        class ExpAIC:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                a: pl.Tensor[[16, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ):
                a_mat_0 = pl.load(a, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                a_left_0 = pl.move(a_mat_0, target_memory=pl.MemorySpace.Left)
                b_mat_0 = pl.load(b, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                b_right_0 = pl.move(b_mat_0, target_memory=pl.MemorySpace.Right)
                cube_init = pl.matmul(a_left_0, b_right_0)
                for i, (cube_carry,) in pl.range(4, init_values=(cube_init,)):
                    a_mat = pl.load(a, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                    a_left = pl.move(a_mat, target_memory=pl.MemorySpace.Left)
                    b_mat = pl.load(b, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                    b_right = pl.move(b_mat, target_memory=pl.MemorySpace.Right)
                    z = pl.matmul_acc(cube_carry, a_left, b_right)
                    pl.tpush_to_aiv(z, split=0)
                    cube_out = pl.yield_(z)
                pl.tpush_to_aiv(cube_out, split=0)

        # AIV: vec_acc alive, cube_carry dead → stripped. The pass-emitted
        # tpop_from_aic results carry an explicit col_major/row_major TileView,
        # so the DSL Expected must annotate the LHS with the same view.
        @pl.program
        class ExpAIV:
            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                a: pl.Tensor[[16, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                vec_init = pl.tile.create([16, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                vec_zero = pl.tile.muls(vec_init, 0.0)
                for i, (vec_acc,) in pl.range(4, init_values=(vec_zero,)):
                    z_vec: pl.Tile[
                        [16, 128],
                        pl.FP32,
                        pl.Mem.Vec,
                        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
                    ] = pl.tpop_from_aic(shape=[16, 128], dtype=pl.FP32, split=0)
                    vec_new = pl.tile.add(vec_acc, z_vec)
                    vec_out = pl.yield_(vec_new)
                final_vec: pl.Tile[
                    [16, 128],
                    pl.FP32,
                    pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
                ] = pl.tpop_from_aic(shape=[16, 128], dtype=pl.FP32, split=0)
                result = pl.tile.add(vec_out, final_vec)
                out_0 = pl.store(result, [0, 0], out_0)
                return out_0

        _assert_function_equal(After, ExpAIC, "main_incore_0_aic")
        _assert_function_equal(After, ExpAIV, "main_incore_0_aiv")

    def test_conditional_branch_yield_falls_back_to_iter_arg(self):
        """Regression for issue #534: branch-local dangling yields become identity yields.

        The AIC side prunes the VECTOR accumulation in the `if` branch, so the
        branch yield must fall back to `acc_iter` instead of referencing the
        stripped `acc_then` value.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                acc_0 = pl.tile.create([16, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                acc_1 = pl.tile.muls(acc_0, 0.0)
                for i, (acc_iter,) in pl.range(4, init_values=(acc_1,)):
                    if i == 0:
                        x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                        x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                        w_mat = pl.load(w, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                        w_right = pl.move(w_mat, target_memory=pl.MemorySpace.Right)
                        z = pl.matmul(x_left, w_right)
                        z_vec = pl.move(
                            z,
                            target_memory=pl.MemorySpace.Vec,
                            blayout=pl.TileLayout.row_major,
                            slayout=pl.TileLayout.none_box,
                        )
                        acc_then = pl.tile.add(acc_iter, z_vec)
                        branch_out = pl.yield_(acc_then)
                    else:
                        branch_out = pl.yield_(acc_iter)
                    acc_out = pl.yield_(branch_out)
                out_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(acc_out, [0, 0], out_0)
                return out_0

        After = _expand(Before)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ):
                acc_0 = pl.tile.create([16, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                acc_1 = pl.tile.muls(acc_0, 0.0)
                for i, (acc_iter,) in pl.range(4, init_values=(acc_1,)):
                    if i == 0:
                        x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                        x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                        w_mat = pl.load(w, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                        w_right = pl.move(w_mat, target_memory=pl.MemorySpace.Right)
                        z = pl.matmul(x_left, w_right)
                        pl.tpush_to_aiv(z, split=0)
                        branch_out = pl.yield_(acc_iter)
                    else:
                        branch_out = pl.yield_(acc_iter)
                    acc_out = pl.yield_(  # noqa: F841
                        branch_out
                    )

            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                acc_0 = pl.tile.create([16, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                acc_1 = pl.tile.muls(acc_0, 0.0)
                for i, (acc_iter,) in pl.range(4, init_values=(acc_1,)):
                    if i == 0:
                        z_vec: pl.Tile[[16, 128], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = (
                            pl.tpop_from_aic(split=0)
                        )
                        acc_then = pl.tile.add(acc_iter, z_vec)
                        branch_out = pl.yield_(acc_then)
                    else:
                        branch_out = pl.yield_(acc_iter)
                    acc_out = pl.yield_(branch_out)
                out_0_store = pl.store(acc_out, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.Group)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                self.main_incore_0_aic(x, w, out_0)
                self.main_incore_0_aiv(x, w, out_0)
                return out_0

        ir.assert_structural_equal(After, Expected)

    def test_two_divergent_branch_yields_keep_their_own_carriers(self):
        """Regression for issue #2443: one loop, two divergent guards, two carries.

        A software-pipelined kernel runs the producer and the consumer in one
        body, so its guards are necessarily divergent and write different
        tensors::

            for i, (p_iter, q_iter) in pl.range(...):
                if i == 0: p_iter = ...   # produce
                if i == 1: q_iter = ...   # consume

        Both stores here are Vec-sourced, so AIC prunes them and both branch
        yields go dangling on that lane. The fallback must resolve each phi
        through its OWN loop slot -- ``p_phi`` to ``p_iter``, ``q_phi`` to
        ``q_iter``. Indexing the loop's iter_args by the branch yield's own
        position instead collapsed every single-value branch yield onto
        ``iter_args[0]``, unifying two distinct tensors: the ``else`` arms then
        disagreed with the ``then`` arms on the backing SSA and PTO codegen
        aborted on the merged in-place return_var.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 128], pl.BF16],
                p_out: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
                q_out: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                for i, (p_iter, q_iter) in pl.range(4, init_values=(p_out, q_out)):
                    if i == 0:
                        x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                        x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                        w_mat = pl.load(w, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                        w_right = pl.move(w_mat, target_memory=pl.MemorySpace.Right)
                        z = pl.matmul(x_left, w_right)
                        z_vec = pl.move(
                            z,
                            target_memory=pl.MemorySpace.Vec,
                            blayout=pl.TileLayout.row_major,
                            slayout=pl.TileLayout.none_box,
                        )
                        p_then = pl.store(z_vec, [0, 0], p_iter)
                        p_phi = pl.yield_(p_then)
                    else:
                        p_phi = pl.yield_(p_iter)
                    if i == 1:
                        x_mat_1 = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                        x_left_1 = pl.move(x_mat_1, target_memory=pl.MemorySpace.Left)
                        w_mat_1 = pl.load(w, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                        w_right_1 = pl.move(w_mat_1, target_memory=pl.MemorySpace.Right)
                        z_1 = pl.matmul(x_left_1, w_right_1)
                        z_vec_1 = pl.move(
                            z_1,
                            target_memory=pl.MemorySpace.Vec,
                            blayout=pl.TileLayout.row_major,
                            slayout=pl.TileLayout.none_box,
                        )
                        q_then = pl.store(z_vec_1, [0, 0], q_iter)
                        q_phi = pl.yield_(q_then)
                    else:
                        q_phi = pl.yield_(q_iter)
                    p_rv, q_rv = pl.yield_(p_phi, q_phi)
                return p_rv

        After = _expand(Before)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 128], pl.BF16],
                p_out: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
                q_out: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ):
                for i, (p_iter, q_iter) in pl.range(4, init_values=(p_out, q_out)):
                    if i == 0:
                        x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                        x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                        w_mat = pl.load(w, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                        w_right = pl.move(w_mat, target_memory=pl.MemorySpace.Right)
                        z = pl.matmul(x_left, w_right)
                        pl.tpush_to_aiv(z, split=0)
                        p_phi = pl.yield_(p_iter)
                    else:
                        p_phi = pl.yield_(p_iter)
                    if i == 1:
                        x_mat_1 = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                        x_left_1 = pl.move(x_mat_1, target_memory=pl.MemorySpace.Left)
                        w_mat_1 = pl.load(w, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                        w_right_1 = pl.move(w_mat_1, target_memory=pl.MemorySpace.Right)
                        z_1 = pl.matmul(x_left_1, w_right_1)
                        pl.tpush_to_aiv(z_1, split=0)
                        # The fix: q_phi falls back to q_iter, not to iter_args[0].
                        q_phi = pl.yield_(q_iter)
                    else:
                        q_phi = pl.yield_(q_iter)
                    p_rv, q_rv = pl.yield_(p_phi, q_phi)

            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 128], pl.BF16],
                p_out: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
                q_out: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                for i, (p_iter, q_iter) in pl.range(4, init_values=(p_out, q_out)):
                    if i == 0:
                        z_vec: pl.Tile[[16, 128], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = (
                            pl.tpop_from_aic(split=0)
                        )
                        p_then = pl.store(z_vec, [0, 0], p_iter)
                        p_phi = pl.yield_(p_then)
                    else:
                        p_phi = pl.yield_(p_iter)
                    if i == 1:
                        z_vec_1: pl.Tile[[16, 128], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = (
                            pl.tpop_from_aic(split=0)
                        )
                        q_then = pl.store(z_vec_1, [0, 0], q_iter)
                        q_phi = pl.yield_(q_then)
                    else:
                        # Pre-fix this arm yielded p_iter, so q_phi merged two
                        # different tensors and PTO codegen aborted.
                        q_phi = pl.yield_(q_iter)
                    p_rv, q_rv = pl.yield_(p_phi, q_phi)
                return p_rv

            @pl.function(type=pl.FunctionType.Group)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 128], pl.BF16],
                p_out: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
                q_out: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                self.main_incore_0_aic(x, w, p_out, q_out)
                self.main_incore_0_aiv(x, w, p_out, q_out)
                return p_out

        ir.assert_structural_equal(After, Expected)

    def test_transient_shared_alias_does_not_keep_dead_iter_arg_alive(self):
        """Dead iter_args should be re-stripped after DCE removes shared-only aliases.

        Pattern:
        1. loop carries a Vec value that is only meaningful on AIV
        2. a shared alias assignment after the loop temporarily references the loop return_var
        3. that alias is dead on AIC and disappears in DCE

        AIC must not keep the Vec init-value chain or the loop iter_arg after the
        shared alias is eliminated.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                vec_init = pl.tile.create([16, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                acc_init = pl.tile.muls(vec_init, 0.0)
                for i, (acc_iter,) in pl.range(4, init_values=(acc_init,)):
                    x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                    x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                    w_mat = pl.load(w, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                    w_right = pl.move(w_mat, target_memory=pl.MemorySpace.Right)
                    z = pl.matmul(x_left, w_right)
                    tmp = pl.move(
                        z,
                        target_memory=pl.MemorySpace.Vec,
                        blayout=pl.TileLayout.row_major,
                        slayout=pl.TileLayout.none_box,
                    )
                    carried_next = pl.tile.add(tmp, tmp)
                    acc_out = pl.yield_(carried_next)
                carried = acc_out
                out_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(carried, [0, 0], out_0)
                return out_0

        After = _expand(Before)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ):
                for i in pl.range(4):
                    x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                    x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                    w_mat = pl.load(w, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                    w_right = pl.move(w_mat, target_memory=pl.MemorySpace.Right)
                    z = pl.matmul(x_left, w_right)
                    pl.tpush_to_aiv(z, split=0)

            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                vec_init = pl.tile.create([16, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                acc_init = pl.tile.muls(vec_init, 0.0)
                for i, (acc_iter,) in pl.range(4, init_values=(acc_init,)):
                    tmp: pl.Tile[[16, 128], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                        split=0
                    )
                    carried_next = pl.tile.add(tmp, tmp)
                    acc_out = pl.yield_(carried_next)
                carried = acc_out
                out_0_store = pl.store(carried, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.Group)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                self.main_incore_0_aic(x, w, out_0)
                self.main_incore_0_aiv(x, w, out_0)
                return out_0

        ir.assert_structural_equal(After, Expected)

    def test_conditional_branch_references_source_tile_of_boundary_move(self):
        """Regression for issue #584: source tile of boundary move becomes dangling.

        When a conditional branch on the AIV (pop) side references the source tile
        of a C→V boundary move (the pre-move variable), that reference must be
        remapped to the tpop result. Without the fix, only dest_var was mapped in
        tpop_var_remap, leaving the source_tile reference dangling after the split.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                acc_0 = pl.tile.create([16, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                acc_1 = pl.tile.muls(acc_0, 0.0)
                for i, (acc_iter,) in pl.range(4, init_values=(acc_1,)):
                    x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                    x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                    w_mat = pl.load(w, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                    w_right = pl.move(w_mat, target_memory=pl.MemorySpace.Right)
                    z = pl.matmul(x_left, w_right)
                    # Conditional branch references z (source tile), not z_vec (dest)
                    if i == 0:
                        acc_then = pl.tile.add(acc_iter, z)
                        branch_out = pl.yield_(acc_then)
                    else:
                        branch_out = pl.yield_(acc_iter)
                    acc_out = pl.yield_(branch_out)
                out_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(acc_out, [0, 0], out_0)
                return out_0

        After = _expand(Before)

        @pl.program
        class ExpAIC:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ):
                acc_0 = pl.tile.create([16, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                acc_1 = pl.tile.muls(acc_0, 0.0)
                for i, (acc_iter,) in pl.range(4, init_values=(acc_1,)):
                    x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                    x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                    w_mat = pl.load(w, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                    w_right = pl.move(w_mat, target_memory=pl.MemorySpace.Right)
                    z = pl.matmul(x_left, w_right)
                    if i == 0:
                        pl.tpush_to_aiv(z, split=0)
                        branch_out = pl.yield_(acc_iter)
                    else:
                        branch_out = pl.yield_(acc_iter)
                    _ = pl.yield_(branch_out)

        @pl.program
        class ExpAIV:
            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                acc_0 = pl.tile.create([16, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                acc_1 = pl.tile.muls(acc_0, 0.0)
                for i, (acc_iter,) in pl.range(4, init_values=(acc_1,)):
                    if i == 0:
                        z_vec: pl.Tile[[16, 128], pl.FP32, pl.Mem.Vec, pl.TileView()] = pl.tpop_from_aic(
                            shape=[16, 128], dtype=pl.FP32, split=0
                        )
                        acc_then = pl.tile.add(acc_iter, z_vec)
                        branch_out = pl.yield_(acc_then)
                    else:
                        branch_out = pl.yield_(acc_iter)
                    acc_out = pl.yield_(branch_out)

                out_0_store = pl.store(acc_out, [0, 0], out_0)
                return out_0_store

        _assert_function_equal(After, ExpAIC, "main_incore_0_aic")
        _assert_function_equal(After, ExpAIV, "main_incore_0_aiv")

    def test_nested_loop_init_value_defs_pulled_into_split_body(self):
        """Regression for issue #977: nested loop-local init-value defs must be
        available in the split AIC body after ExpandMixedKernel.

        Pattern: outer loop contains a CUBE seed matmul followed by an inner
        loop with init_values referencing it.  All loads target Mat so the AIC
        body keeps them directly (no boundary tpop indirection), making the
        expected AIC straightforward to express in DSL form.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                for ob in pl.range(2):
                    seed_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                    seed_left = pl.move(seed_mat, target_memory=pl.MemorySpace.Left)
                    w_seed_mat = pl.load(w, [0, 0], [128, 64], target_memory=pl.MemorySpace.Mat)
                    w_seed_right = pl.move(w_seed_mat, target_memory=pl.MemorySpace.Right)
                    acc_init = pl.matmul(seed_left, w_seed_right)
                    for kb, (acc_iter,) in pl.range(2, init_values=(acc_init,)):
                        x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                        x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                        w_mat = pl.load(w, [0, 0], [128, 64], target_memory=pl.MemorySpace.Mat)
                        w_right = pl.move(w_mat, target_memory=pl.MemorySpace.Right)
                        acc_next = pl.matmul_acc(acc_iter, x_left, w_right)
                        acc_out = pl.yield_(acc_next)
                    acc_vec = pl.move(
                        acc_out,
                        target_memory=pl.MemorySpace.Vec,
                        blayout=pl.TileLayout.row_major,
                        slayout=pl.TileLayout.none_box,
                    )
                    out_0 = pl.store(acc_vec, [0, 0], out_0)
                return out_0

        After = _expand(Before)

        @pl.program
        class ExpectedAIC:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ):
                for ob in pl.range(2):
                    seed_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                    seed_left = pl.move(seed_mat, target_memory=pl.MemorySpace.Left)
                    w_seed_mat = pl.load(w, [0, 0], [128, 64], target_memory=pl.MemorySpace.Mat)
                    w_seed_right = pl.move(w_seed_mat, target_memory=pl.MemorySpace.Right)
                    acc_init = pl.matmul(seed_left, w_seed_right)
                    for kb, (acc_iter,) in pl.range(2, init_values=(acc_init,)):
                        x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                        x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                        w_mat = pl.load(w, [0, 0], [128, 64], target_memory=pl.MemorySpace.Mat)
                        w_right = pl.move(w_mat, target_memory=pl.MemorySpace.Right)
                        acc_next = pl.matmul_acc(acc_iter, x_left, w_right)
                        acc_out = pl.yield_(acc_next)
                    pl.tpush_to_aiv(acc_out, split=0)

        _assert_function_equal(After, ExpectedAIC, "main_incore_0_aic")

    def test_nested_loop_acc_init_value_reaches_aic_body(self):
        """Regression for issue #977: an init-value defined inside an outer loop must
        reach the split AIC body ahead of the inner loop that carries it.

        This is the Qwen3Scope1 shape: an outer loop allocates an accumulator,
        an inner loop takes it through ``init_values`` and accumulates with
        ``matmul_acc``. If the allocation does not land in the AIC body before the
        inner loop, the split function references an undefined init value.

        The accumulator was originally a ``pl.tile.full``, i.e. VECTOR-classified:
        BuildCoreBody dropped it from AIC and ``FixupIterArgInitValues`` pulled its
        definition chain back out of ``original_def_map`` -- the reason BuildDefMap
        recurses into nested loop bodies. That shape is no longer constructible:
        ``tile.full`` has a fixed Vec output space, and no target has a data path
        into Acc, so a Vec tile can never be a ``matmul_acc`` accumulator. The
        accumulator is therefore allocated unset and placed in Acc by
        InferTileMemorySpace. ``tile.create`` is SHARED, so the cube filter now keeps
        the definition in place instead of dropping it; the nested-loop init-value
        structure is still verified end to end, but the pull path itself is no longer
        reachable from the DSL.

        Note this fixture is structural only. ``tile.create`` allocates without
        initializing, so the accumulator is not zeroed the way the old ``tile.full``
        one was; a kernel that needs a defined starting value passes
        ``init_cond=(kb == 0)`` to overwrite on the first step. Nothing here executes
        the arithmetic -- the assertion compares IR structure.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                for ob in pl.range(2):
                    acc_init = pl.tile.create([16, 64], dtype=pl.FP32)
                    for kb, (acc_iter,) in pl.range(2, init_values=(acc_init,)):
                        x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                        x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                        w_mat = pl.load(w, [0, 0], [128, 64], target_memory=pl.MemorySpace.Mat)
                        w_right = pl.move(w_mat, target_memory=pl.MemorySpace.Right)
                        acc_next = pl.matmul_acc(acc_iter, x_left, w_right)
                        acc_out = pl.yield_(acc_next)
                    acc_vec = pl.move(
                        acc_out,
                        target_memory=pl.MemorySpace.Vec,
                        blayout=pl.TileLayout.row_major,
                        slayout=pl.TileLayout.none_box,
                    )
                    out_0 = pl.store(acc_vec, [0, 0], out_0)
                return out_0

        After = _expand(Before)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIC)
            def main_incore_0_aic(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ):
                for ob in pl.range(2):
                    acc_init: pl.Tile[[16, 64], pl.FP32, pl.MemorySpace.Acc] = pl.tile.create(
                        [16, 64], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc
                    )
                    for kb, (acc_iter,) in pl.range(2, init_values=(acc_init,)):
                        x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                        x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                        w_mat = pl.load(w, [0, 0], [128, 64], target_memory=pl.MemorySpace.Mat)
                        w_right = pl.move(w_mat, target_memory=pl.MemorySpace.Right)
                        acc_next = pl.matmul_acc(acc_iter, x_left, w_right)
                        acc_out = pl.yield_(acc_next)
                    pl.tpush_to_aiv(acc_out, split=0)

            @pl.function(type=pl.FunctionType.AIV)
            def main_incore_0_aiv(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                for ob, (out_0_iter,) in pl.range(2, init_values=(out_0,)):
                    acc_vec: pl.Tile[[16, 64], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                        split=0
                    )
                    out_0_store = pl.store(acc_vec, [0, 0], out_0_iter)
                    out_0_rv = pl.yield_(out_0_store)
                return out_0_rv

            @pl.function(type=pl.FunctionType.Group)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                self.main_incore_0_aic(x, w, out_0)
                self.main_incore_0_aiv(x, w, out_0)
                return out_0

        ir.assert_structural_equal(After, passes.convert_to_ssa()(Expected))

    def test_orphan_if_yields_after_split_dont_leak_acc_memref(self):
        """Regression for issue #1501.

        When a kernel mixes a VECTOR cast (forcing an AIC/AIV split) with an
        ``if`` whose branches yield AIC-only matmul results, ExpandMixedKernel
        prunes the matmul AssignStmts on the AIV side but used to leave the
        IfStmt's ``return_vars`` and the trailing branch yields in place. Those
        yields then referenced free (undefined) Vars; InitMemRef later fabricated
        a fresh ``mem_acc_<N>`` base for them, and PTO codegen crashed with
        ``no MLIR mapping for MemRef base 'mem_acc_<N>'``.

        Assert the AIV side carries no leftover Acc-typed IfStmt return_vars or
        yields after the split.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                w: pl.Tensor[[128, 128], pl.FP32],
                flag: pl.Scalar[pl.INT32],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                # AIV-side cast forces the kernel to be mixed.
                x_load = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_fp32 = pl.tile.cast(x_load, target_type=pl.FP32, mode="round")
                if flag == 0:
                    x_left = pl.move(x_fp32, target_memory=pl.MemorySpace.Left)
                    w_mat = pl.load(w, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                    w_right = pl.move(w_mat, target_memory=pl.MemorySpace.Right)
                    acc = pl.matmul(x_left, w_right)
                else:
                    x_left2 = pl.move(x_fp32, target_memory=pl.MemorySpace.Left)
                    w_mat2 = pl.load(w, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                    w_right2 = pl.move(w_mat2, target_memory=pl.MemorySpace.Right)
                    acc = pl.matmul(x_left2, w_right2)
                out_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(acc, [0, 0], out_0)
                return out_0

        After = _expand_raw(Before)
        aiv = After.get_function("main_incore_0_aiv")
        assert aiv is not None

        def _walk_if_stmts(body):
            for stmt in ir.flatten_to_stmts(body):
                if isinstance(stmt, ir.IfStmt):
                    yield stmt
                    yield from _walk_if_stmts(stmt.then_body)
                    if stmt.else_body is not None:
                        yield from _walk_if_stmts(stmt.else_body)

        for if_stmt in _walk_if_stmts(aiv.body):
            # Every surviving IfStmt return_var on the AIV side must have a
            # backing definition; the bug fingerprint was Acc-memory return_vars
            # left dangling after the matmul producer was pruned.
            for rv in if_stmt.return_vars:
                ty = rv.type
                space = getattr(ty, "memory_space", None)
                assert space != ir.MemorySpace.Acc, (
                    f"AIV IfStmt retained an Acc-memory return_var {rv.name_hint!r} — "
                    "the matmul producer was pruned but the IfStmt yield slot survived"
                )

        # End-to-end safety net: the property verifier rejects free-var refs.
        passes.run_verifier()(After)


class TestManualPipeVtoCFractalAdapt:
    """A hand-written pl.tpush_to_aic gets the V->C fractal adapter.

    MX pushes use a byte-safe row/row carrier selected from the paired AIC
    consumer contract, and the original call's kwargs
    ride along -- an `id` reset to the CreateTpush default would collapse a
    multi-pipe program onto one FIFO, and the Expected programs below pin it.

    The other half of the contract -- that no adapter appears on a backend
    where RequiresVtoCFractalAdapt() is false -- is held by
    test_expand_mixed_kernel_a2a3.py::test_v2c_boundary_uses_nz_layout_on_a2a3,
    which fails as soon as the gate stops being consulted.
    """

    def test_fp8e8m0_mx_scale_push_is_adapted(self):
        """Manual row/row is direct; col/col uses a zero-copy transpose view."""

        @pl.program
        class RowMajorBefore:
            @pl.function(type=pl.FunctionType.AIC)
            def manual_aic(self, scale_data: pl.Tensor[[32, 2], pl.FP8E8M0, pl.MX_A_ZZ]):
                v2c = pl.reserve_buffer(name="v2c_slot_buffer", size=4096, base=pl.AUTO)
                pl.aic_initialize_pipe(pl.const(0, pl.INT32), v2c, dir_mask=2, slot_size=512)
                scale_mat: pl.Tile[
                    [32, 2],
                    pl.FP8E8M0,
                    pl.Mem.Mat,
                    pl.TileView(
                        blayout=pl.TileLayout.row_major,
                        slayout=pl.TileLayout.row_major,
                        fractal=32,
                    ),
                ] = pl.tpop_from_aiv(split=0)
                pl.tfree_to_aiv(scale_mat)

            @pl.function(type=pl.FunctionType.AIV)
            def manual_aiv(self, scale_data: pl.Tensor[[32, 2], pl.FP8E8M0, pl.MX_A_ZZ]):
                v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="manual_aic")
                pl.aiv_initialize_pipe(pl.const(0, pl.INT32), v2c_peer, dir_mask=2, slot_size=512)
                scale_mat = pl.load(scale_data, [0, 0], [32, 2], target_memory=pl.Mem.Mat)
                scale = pl.move(
                    scale_mat,
                    target_memory=pl.Mem.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.row_major,
                )
                pl.tpush_to_aic(scale, split=0)

            @pl.function(type=pl.FunctionType.Group)
            def manual_group(self, scale_data: pl.Tensor[[32, 2], pl.FP8E8M0, pl.MX_A_ZZ]):
                self.manual_aic(scale_data)
                self.manual_aiv(scale_data)

        @pl.program
        class ColMajorBefore:
            @pl.function(type=pl.FunctionType.AIC)
            def manual_aic(self, scale_data: pl.Tensor[[2, 32], pl.FP8E8M0, pl.MX_B_NN]):
                v2c = pl.reserve_buffer(name="v2c_slot_buffer", size=4096, base=pl.AUTO)
                pl.aic_initialize_pipe(pl.const(0, pl.INT32), v2c, dir_mask=2, slot_size=512)
                scale_mat: pl.Tile[
                    [2, 32],
                    pl.FP8E8M0,
                    pl.Mem.Mat,
                    pl.TileView(
                        blayout=pl.TileLayout.col_major,
                        slayout=pl.TileLayout.col_major,
                        fractal=32,
                    ),
                ] = pl.tpop_from_aiv(split=0)
                pl.tfree_to_aiv(scale_mat)

            @pl.function(type=pl.FunctionType.AIV)
            def manual_aiv(self, scale_data: pl.Tensor[[2, 32], pl.FP8E8M0, pl.MX_B_NN]):
                v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="manual_aic")
                pl.aiv_initialize_pipe(pl.const(0, pl.INT32), v2c_peer, dir_mask=2, slot_size=512)
                scale_mat = pl.load(scale_data, [0, 0], [2, 32], target_memory=pl.Mem.Mat)
                scale = pl.move(
                    scale_mat,
                    target_memory=pl.Mem.Vec,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.col_major,
                )
                pl.tpush_to_aic(scale, split=0)

            @pl.function(type=pl.FunctionType.Group)
            def manual_group(self, scale_data: pl.Tensor[[2, 32], pl.FP8E8M0, pl.MX_B_NN]):
                self.manual_aic(scale_data)
                self.manual_aiv(scale_data)

        for program, expected_adapter_count in (
            (RowMajorBefore, 0),
            (ColMajorBefore, 1),
        ):
            After = _expand_raw(program)
            aiv = After.get_function("manual_aiv")
            assert aiv is not None
            adapters = [
                stmt
                for stmt in _flatten_top_level_stmts(aiv.body)
                if isinstance(stmt, ir.AssignStmt)
                and isinstance(stmt.value, ir.Call)
                and stmt.value.op.name == _TILE_TRANSPOSE_VIEW
                and isinstance(stmt.var.type, ir.TileType)
                and stmt.var.type.dtype == pl.FP8E8M0
            ]
            assert len(adapters) == expected_adapter_count
            pushes: list[ir.Call] = []
            for stmt in _flatten_top_level_stmts(aiv.body):
                if not isinstance(stmt, ir.EvalStmt):
                    continue
                call = stmt.expr
                if isinstance(call, ir.Call) and call.op.name == _TILE_TPUSH_TO_AIC:
                    pushes.append(call)
            assert len(pushes) == 1
            carrier_type = pushes[0].args[0].type
            assert isinstance(carrier_type, ir.TileType)
            assert _const_tile_shape(carrier_type) == [32, 2]
            carrier_view = carrier_type.get_effective_tile_view()
            assert (carrier_view.blayout, carrier_view.slayout, carrier_view.fractal) == (
                pl.TileLayout.row_major,
                pl.TileLayout.row_major,
                32,
            )
            assert "__mx_scale_v2c_push" not in pushes[0].attrs

    @pytest.mark.parametrize("lane_kind", ["constant", "dynamic"])
    def test_mx_contract_prescan_includes_only_explicit_lane_pushes(self, lane_kind):
        """No lane-less MX push may mask the two-operand pre-scan regression."""
        lane = "1" if lane_kind == "constant" else "lane"
        before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIC)
    def manual_aic(self, data: pl.Tensor[[16, 2], pl.FP8E8M0, pl.MX_A_ZZ], lane: pl.Scalar[pl.INT64]):
        buf = pl.reserve_buffer(name="mx", size=4096, base=pl.AUTO)
        pl.aic_initialize_pipe(pl.const(0, pl.INT32), buf, id=3, dir_mask=2, slot_size=512)
        scale: pl.Tile[
            [32, 2], pl.FP8E8M0, pl.Mem.Mat,
            pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)
        ] = pl.tpop_from_aiv(split=1, id=3)
        pl.tfree_to_aiv(scale, id=3)

    @pl.function(type=pl.FunctionType.AIV)
    def manual_aiv(self, data: pl.Tensor[[16, 2], pl.FP8E8M0, pl.MX_A_ZZ], lane: pl.Scalar[pl.INT64]):
        peer = pl.import_peer_buffer(name="mx", peer_func="manual_aic")
        pl.aiv_initialize_pipe(pl.const(0, pl.INT32), peer, id=3, dir_mask=2, slot_size=512)
        mat = pl.load(data, [0, 0], [16, 2], target_memory=pl.Mem.Mat)
        vec = pl.move(mat, target_memory=pl.Mem.Vec,
                      blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major)
        pl.tpush_to_aic(vec, split=1, id=3, aiv_subblockid={lane})

    @pl.function(type=pl.FunctionType.Group)
    def group(self, data: pl.Tensor[[16, 2], pl.FP8E8M0, pl.MX_A_ZZ], lane: pl.Scalar[pl.INT64]):
        self.manual_aic(data, lane)
        self.manual_aiv(data, lane)
""")
        after = _expand_raw(before)
        vector = after.get_function("manual_aiv")
        assert vector is not None
        pushes = [
            stmt.expr
            for stmt in _flatten_top_level_stmts(vector.body)
            if isinstance(stmt, ir.EvalStmt)
            and isinstance(stmt.expr, ir.Call)
            and stmt.expr.op.name == _TILE_TPUSH_TO_AIC
        ]
        assert len(pushes) == 1
        push = pushes[0]
        assert push.kwargs["id"] == 3 and push.kwargs["split"] == 1
        assert len(push.args) == 2
        lane_arg = push.args[1]
        assert isinstance(lane_arg.type, ir.ScalarType) and lane_arg.type.dtype == pl.INT64
        carrier = push.args[0].type
        assert isinstance(carrier, ir.TileType) and _const_tile_shape(carrier) == [16, 2]
        view = carrier.get_effective_tile_view()
        assert (view.blayout, view.slayout, view.fractal) == (
            pl.TileLayout.row_major,
            pl.TileLayout.row_major,
            32,
        )
        if lane_kind == "constant":
            assert isinstance(lane_arg, ir.ConstInt) and lane_arg.value == 1
        else:
            assert isinstance(lane_arg, ir.Var) and lane_arg.name_hint == vector.params[1].name_hint

    def test_mx_pairing_uses_pipe_id_and_consumer_layout(self):
        """Each MX push follows the consumer contract of its own V2C pipe id."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.AIC)
            def manual_aic(
                self,
                scale_a: pl.Tensor[[32, 2], pl.FP8E8M0, pl.MX_A_ZZ],
                scale_b: pl.Tensor[[2, 32], pl.FP8E8M0, pl.MX_B_NN],
            ):
                v2c_0 = pl.reserve_buffer(name="v2c_0", size=4096, base=pl.AUTO)
                pl.aic_initialize_pipe(pl.const(0, pl.INT32), v2c_0, dir_mask=2, slot_size=512, id=0)
                v2c_1 = pl.reserve_buffer(name="v2c_1", size=4096, base=pl.AUTO)
                pl.aic_initialize_pipe(pl.const(0, pl.INT32), v2c_1, dir_mask=2, slot_size=512, id=1)
                popped_0: pl.Tile[
                    [32, 2],
                    pl.FP8E8M0,
                    pl.Mem.Mat,
                    pl.TileView(
                        blayout=pl.TileLayout.col_major,
                        slayout=pl.TileLayout.col_major,
                        fractal=32,
                    ),
                ] = pl.tpop_from_aiv(split=0, id=0)
                pl.tfree_to_aiv(popped_0, id=0)
                popped_1: pl.Tile[
                    [2, 32],
                    pl.FP8E8M0,
                    pl.Mem.Mat,
                    pl.TileView(
                        blayout=pl.TileLayout.row_major,
                        slayout=pl.TileLayout.row_major,
                        fractal=32,
                    ),
                ] = pl.tpop_from_aiv(split=0, id=1)
                pl.tfree_to_aiv(popped_1, id=1)

            @pl.function(type=pl.FunctionType.AIV)
            def manual_aiv(
                self,
                scale_a: pl.Tensor[[32, 2], pl.FP8E8M0, pl.MX_A_ZZ],
                scale_b: pl.Tensor[[2, 32], pl.FP8E8M0, pl.MX_B_NN],
            ):
                peer_0 = pl.import_peer_buffer(name="v2c_0", peer_func="manual_aic")
                pl.aiv_initialize_pipe(pl.const(0, pl.INT32), peer_0, dir_mask=2, slot_size=512, id=0)
                peer_1 = pl.import_peer_buffer(name="v2c_1", peer_func="manual_aic")
                pl.aiv_initialize_pipe(pl.const(0, pl.INT32), peer_1, dir_mask=2, slot_size=512, id=1)
                mat_0 = pl.load(scale_a, [0, 0], [32, 2], target_memory=pl.Mem.Mat)
                producer_0 = pl.move(
                    mat_0,
                    target_memory=pl.Mem.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.row_major,
                )
                pl.tpush_to_aic(producer_0, split=0, id=0)
                mat_1 = pl.load(scale_b, [0, 0], [2, 32], target_memory=pl.Mem.Mat)
                producer_1 = pl.move(
                    mat_1,
                    target_memory=pl.Mem.Vec,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.col_major,
                )
                pl.tpush_to_aic(producer_1, split=0, id=1)

            @pl.function(type=pl.FunctionType.Group)
            def manual_group(
                self,
                scale_a: pl.Tensor[[32, 2], pl.FP8E8M0, pl.MX_A_ZZ],
                scale_b: pl.Tensor[[2, 32], pl.FP8E8M0, pl.MX_B_NN],
            ):
                self.manual_aic(scale_a, scale_b)
                self.manual_aiv(scale_a, scale_b)

        Once = _expand_raw(Before)
        aiv = Once.get_function("manual_aiv")
        assert aiv is not None
        pushes = [
            stmt.expr
            for stmt in _flatten_top_level_stmts(aiv.body)
            if isinstance(stmt, ir.EvalStmt)
            and isinstance(stmt.expr, ir.Call)
            and stmt.expr.op.name == _TILE_TPUSH_TO_AIC
        ]
        assert {push.kwargs["id"] for push in pushes} == {0, 1}
        for push in pushes:
            carrier_type = push.args[0].type
            assert isinstance(carrier_type, ir.TileType)
            assert _const_tile_shape(carrier_type) == [2, 32]
            carrier_view = carrier_type.get_effective_tile_view()
            assert (carrier_view.blayout, carrier_view.slayout) == (
                pl.TileLayout.row_major,
                pl.TileLayout.row_major,
            )
        transpose_count = sum(
            isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == _TILE_TRANSPOSE_VIEW
            for stmt in _flatten_top_level_stmts(aiv.body)
        )
        assert transpose_count == 1
        ir.assert_structural_equal(passes.expand_mixed_kernel()(Once), Once)

    def test_mx_pipe_rejects_undersized_slot(self):
        """The MX carrier must fit the slot selected by the paired initializer."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.AIC)
            def manual_aic(self, scale_data: pl.Tensor[[32, 2], pl.FP8E8M0, pl.MX_A_ZZ]):
                v2c = pl.reserve_buffer(name="v2c", size=256, base=pl.AUTO)
                pl.aic_initialize_pipe(pl.const(0, pl.INT32), v2c, dir_mask=2, slot_size=32)
                scale: pl.Tile[
                    [32, 2],
                    pl.FP8E8M0,
                    pl.Mem.Mat,
                    pl.TileView(
                        blayout=pl.TileLayout.row_major,
                        slayout=pl.TileLayout.row_major,
                        fractal=32,
                    ),
                ] = pl.tpop_from_aiv(split=0)
                pl.tfree_to_aiv(scale)

            @pl.function(type=pl.FunctionType.AIV)
            def manual_aiv(self, scale_data: pl.Tensor[[32, 2], pl.FP8E8M0, pl.MX_A_ZZ]):
                peer = pl.import_peer_buffer(name="v2c", peer_func="manual_aic")
                pl.aiv_initialize_pipe(pl.const(0, pl.INT32), peer, dir_mask=2, slot_size=32)
                scale_mat = pl.load(scale_data, [0, 0], [32, 2], target_memory=pl.Mem.Mat)
                scale = pl.move(
                    scale_mat,
                    target_memory=pl.Mem.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.row_major,
                )
                pl.tpush_to_aic(scale, split=0)

            @pl.function(type=pl.FunctionType.Group)
            def manual_group(self, scale_data: pl.Tensor[[32, 2], pl.FP8E8M0, pl.MX_A_ZZ]):
                self.manual_aic(scale_data)
                self.manual_aiv(scale_data)

        with pytest.raises(ValueError, match=r"carrier needs 64 bytes but slot_size is 32"):
            _expand_raw(Before)

    def test_push_in_a_hand_written_aiv_function_is_adapted(self):
        """The author already typed the function AIV, so the pass only adapts."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.AIC)
            def manual_aic(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                v2c = pl.reserve_buffer(name="v2c_slot_buffer", size=8192, base=pl.AUTO)
                pl.aic_initialize_pipe(pl.const(0, pl.INT32), v2c, dir_mask=2, slot_size=1024, id=1)
                lhs_mat: pl.Tile[[16, 16], pl.FP32, pl.Mem.Mat] = pl.tpop_from_aiv(split=0, id=1)
                lhs_left = pl.move(lhs_mat, target_memory=pl.MemorySpace.Left)
                rhs_mat = pl.load(a, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat)
                rhs_right = pl.move(rhs_mat, target_memory=pl.MemorySpace.Right)
                acc = pl.matmul(lhs_left, rhs_right)
                pl.tfree_to_aiv(lhs_mat, id=1)
                out_0_store = pl.store(acc, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.AIV)
            def manual_aiv(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ):
                v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="manual_aic")
                pl.aiv_initialize_pipe(pl.const(0, pl.INT32), v2c_peer, dir_mask=2, slot_size=1024, id=1)
                a_tile = pl.load(a, [0, 0], [16, 16])
                doubled = pl.add(a_tile, a_tile)
                pl.tpush_to_aic(doubled, split=0, id=1)

            @pl.function(type=pl.FunctionType.Group)
            def manual_group(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                result = self.manual_aic(a, out_0)
                self.manual_aiv(a, out_0)
                return result

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIC)
            def manual_aic(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                v2c = pl.reserve_buffer(name="v2c_slot_buffer", size=8192, base=pl.AUTO)
                pl.aic_initialize_pipe(pl.const(0, pl.INT32), v2c, dir_mask=2, slot_size=1024, id=1)
                lhs_mat: pl.Tile[[16, 16], pl.FP32, pl.Mem.Mat] = pl.tpop_from_aiv(split=0, id=1)
                lhs_left = pl.move(lhs_mat, target_memory=pl.MemorySpace.Left)
                rhs_mat = pl.load(a, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat)
                rhs_right = pl.move(rhs_mat, target_memory=pl.MemorySpace.Right)
                acc = pl.matmul(lhs_left, rhs_right)
                pl.tfree_to_aiv(lhs_mat, id=1)
                out_0_store = pl.store(acc, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.AIV)
            def manual_aiv(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ):
                v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="manual_aic")
                pl.aiv_initialize_pipe(pl.const(0, pl.INT32), v2c_peer, dir_mask=2, slot_size=1024, id=1)
                a_tile = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
                doubled = pl.add(a_tile, a_tile)
                doubled_nz = pl.move(
                    doubled,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.row_major,
                )
                pl.tpush_to_aic(doubled_nz, split=0, id=1)

            @pl.function(type=pl.FunctionType.Group)
            def manual_group(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                result = self.manual_aic(a, out_0)
                self.manual_aiv(a, out_0)
                return result

        ir.assert_structural_equal(_expand_raw(Before), Expected)

    def test_push_authored_in_an_incore_body_is_adapted(self):
        """`tile.tpush_to_aic` is VECTOR-affine, so authoring one in an InCore body is legal.

        Such a body only becomes an AIV function inside this pass, after the
        per-function loop, so the adapter has to sweep what the pass emits
        rather than what it was handed.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.AIC)
            def manual_aic(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                v2c = pl.reserve_buffer(name="v2c_slot_buffer", size=8192, base=pl.AUTO)
                pl.aic_initialize_pipe(pl.const(0, pl.INT32), v2c, dir_mask=2, slot_size=1024, id=1)
                lhs_mat: pl.Tile[[16, 16], pl.FP32, pl.Mem.Mat] = pl.tpop_from_aiv(split=0, id=1)
                lhs_left = pl.move(lhs_mat, target_memory=pl.MemorySpace.Left)
                rhs_mat = pl.load(a, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat)
                rhs_right = pl.move(rhs_mat, target_memory=pl.MemorySpace.Right)
                acc = pl.matmul(lhs_left, rhs_right)
                pl.tfree_to_aiv(lhs_mat, id=1)
                out_0_store = pl.store(acc, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.InCore)
            def manual_incore(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ):
                v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="manual_aic")
                pl.aiv_initialize_pipe(pl.const(0, pl.INT32), v2c_peer, dir_mask=2, slot_size=1024, id=1)
                a_tile = pl.load(a, [0, 0], [16, 16])
                doubled = pl.add(a_tile, a_tile)
                pl.tpush_to_aic(doubled, split=0, id=1)

            @pl.function(type=pl.FunctionType.Group)
            def manual_group(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                result = self.manual_aic(a, out_0)
                self.manual_incore(a, out_0)
                return result

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIC)
            def manual_aic(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                v2c = pl.reserve_buffer(name="v2c_slot_buffer", size=8192, base=pl.AUTO)
                pl.aic_initialize_pipe(pl.const(0, pl.INT32), v2c, dir_mask=2, slot_size=1024, id=1)
                lhs_mat: pl.Tile[[16, 16], pl.FP32, pl.Mem.Mat] = pl.tpop_from_aiv(split=0, id=1)
                lhs_left = pl.move(lhs_mat, target_memory=pl.MemorySpace.Left)
                rhs_mat = pl.load(a, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat)
                rhs_right = pl.move(rhs_mat, target_memory=pl.MemorySpace.Right)
                acc = pl.matmul(lhs_left, rhs_right)
                pl.tfree_to_aiv(lhs_mat, id=1)
                out_0_store = pl.store(acc, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.AIV)
            def manual_incore(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ):
                v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="manual_aic")
                pl.aiv_initialize_pipe(pl.const(0, pl.INT32), v2c_peer, dir_mask=2, slot_size=1024, id=1)
                a_tile = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
                doubled = pl.add(a_tile, a_tile)
                doubled_nz = pl.move(
                    doubled,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.row_major,
                )
                pl.tpush_to_aic(doubled_nz, split=0, id=1)

            @pl.function(type=pl.FunctionType.Group)
            def manual_group(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                result = self.manual_aic(a, out_0)
                self.manual_incore(a, out_0)
                return result

        ir.assert_structural_equal(_expand_raw(Before), Expected)

    def test_push_keeps_its_attrs(self):
        """The rewrite replaces the pushed tile and nothing else.

        ``Call.attrs`` carries compiler metadata an earlier pass or a caller may
        have attached to the op. Rebuilding the push must not quietly drop it,
        the same way rebuilding through CreateTpush would drop the kwargs.
        ``Expected`` pins the marker riding through onto the adapted push, and
        — being a whole-program comparison — that the fractal ``tile.move`` the
        adapter inserts is the only other change.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.AIC)
            def manual_aic(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                v2c = pl.reserve_buffer(name="v2c_slot_buffer", size=8192, base=pl.AUTO)
                pl.aic_initialize_pipe(pl.const(0, pl.INT32), v2c, dir_mask=2, slot_size=1024, id=1)
                lhs_mat: pl.Tile[[16, 16], pl.FP32, pl.Mem.Mat] = pl.tpop_from_aiv(split=0, id=1)
                lhs_left = pl.move(lhs_mat, target_memory=pl.MemorySpace.Left)
                rhs_mat = pl.load(a, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat)
                rhs_right = pl.move(rhs_mat, target_memory=pl.MemorySpace.Right)
                acc = pl.matmul(lhs_left, rhs_right)
                pl.tfree_to_aiv(lhs_mat, id=1)
                out_0_store = pl.store(acc, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.AIV)
            def manual_aiv(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ):
                v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="manual_aic")
                pl.aiv_initialize_pipe(pl.const(0, pl.INT32), v2c_peer, dir_mask=2, slot_size=1024, id=1)
                a_tile = pl.load(a, [0, 0], [16, 16])
                doubled = pl.add(a_tile, a_tile)
                pl.tpush_to_aic(doubled, split=0, id=1, attrs={"test_push_marker": 4471})

            @pl.function(type=pl.FunctionType.Group)
            def manual_group(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                result = self.manual_aic(a, out_0)
                self.manual_aiv(a, out_0)
                return result

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIC)
            def manual_aic(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                v2c: pl.Scalar[pl.INT32] = pl.reserve_buffer(name="v2c_slot_buffer", size=8192, base=pl.AUTO)
                pl.aic_initialize_pipe(pl.const(0, pl.INT32), v2c, dir_mask=2, slot_size=1024, id=1)
                lhs_mat: pl.Tile[[16, 16], pl.FP32, pl.Mem.Mat] = pl.tpop_from_aiv(split=0, id=1)
                lhs_left: pl.Tile[[16, 16], pl.FP32, pl.Mem.Left] = pl.tile.move(
                    lhs_mat, target_memory=pl.Mem.Left
                )
                rhs_mat: pl.Tile[[16, 16], pl.FP32, pl.Mem.Mat] = pl.tile.load(
                    a, [0, 0], [16, 16], [16, 16], target_memory=pl.Mem.Mat
                )
                rhs_right: pl.Tile[[16, 16], pl.FP32, pl.Mem.Right] = pl.tile.move(
                    rhs_mat, target_memory=pl.Mem.Right
                )
                acc: pl.Tile[[16, 16], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lhs_left, rhs_right)
                pl.tfree_to_aiv(lhs_mat, id=1)
                out_0_store: pl.Tensor[[16, 16], pl.FP32] = pl.tile.store(acc, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.AIV)
            def manual_aiv(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ):
                v2c_peer: pl.Scalar[pl.INT32] = pl.import_peer_buffer(
                    name="v2c_slot_buffer", peer_func="manual_aic"
                )
                pl.aiv_initialize_pipe(pl.const(0, pl.INT32), v2c_peer, dir_mask=2, slot_size=1024, id=1)
                a_tile: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    a, [0, 0], [16, 16], [16, 16], target_memory=pl.Mem.Vec
                )
                doubled: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tile.add(a_tile, a_tile)
                # The fractal adapter's inserted NZ move — the only change the
                # rewrite makes besides re-pointing the push at its result.
                doubled_nz: pl.Tile[
                    [16, 16],
                    pl.FP32,
                    pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
                ] = pl.tile.move(
                    doubled,
                    target_memory=pl.Mem.Vec,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.row_major,
                )
                pl.tpush_to_aic(doubled_nz, split=0, id=1, attrs={"test_push_marker": 4471})

            @pl.function(type=pl.FunctionType.Group)
            def manual_group(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                result = self.manual_aic(a, out_0)
                self.manual_aiv(a, out_0)
                return result

        ir.assert_structural_equal(_expand_raw(Before), Expected)

    def test_adapting_is_idempotent(self):
        """A push already carrying the boundary view is left alone on a second run."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.AIC)
            def manual_aic(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                v2c = pl.reserve_buffer(name="v2c_slot_buffer", size=8192, base=pl.AUTO)
                pl.aic_initialize_pipe(pl.const(0, pl.INT32), v2c, dir_mask=2, slot_size=1024, id=1)
                lhs_mat: pl.Tile[[16, 16], pl.FP32, pl.Mem.Mat] = pl.tpop_from_aiv(split=0, id=1)
                lhs_left = pl.move(lhs_mat, target_memory=pl.MemorySpace.Left)
                rhs_mat = pl.load(a, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat)
                rhs_right = pl.move(rhs_mat, target_memory=pl.MemorySpace.Right)
                acc = pl.matmul(lhs_left, rhs_right)
                pl.tfree_to_aiv(lhs_mat, id=1)
                out_0_store = pl.store(acc, [0, 0], out_0)
                return out_0_store

            @pl.function(type=pl.FunctionType.AIV)
            def manual_aiv(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ):
                v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="manual_aic")
                pl.aiv_initialize_pipe(pl.const(0, pl.INT32), v2c_peer, dir_mask=2, slot_size=1024, id=1)
                a_tile = pl.load(a, [0, 0], [16, 16])
                doubled = pl.add(a_tile, a_tile)
                pl.tpush_to_aic(doubled, split=0, id=1)

            @pl.function(type=pl.FunctionType.Group)
            def manual_group(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                result = self.manual_aic(a, out_0)
                self.manual_aiv(a, out_0)
                return result

        Once = _expand_raw(Before)
        ir.assert_structural_equal(passes.expand_mixed_kernel()(Once), Once)


def _assert_gm_publication(after, store_count, aiv_lanes=1):
    cube = ir.python_print(after.get_function("main_aic"))
    vec = ir.python_print(after.get_function("main_aiv"))
    assert cube.count("pl.tile.store(") == store_count
    assert cube.rindex("pl.tile.store(") < cube.index("pl.system.set_intra_block(")
    assert cube.count("pl.system.set_intra_block(") == aiv_lanes
    for lane in range(aiv_lanes):
        assert f"set_intra_block(pipe=pl.PipeType.FIX, event_id={8 + 16 * lane}," in cube
    assert vec.count("pl.system.wait_intra_block(") == 1
    assert "wait_intra_block(pipe=pl.PipeType.MTE2, event_id=8," in vec
    assert vec.index("pl.system.wait_intra_block(") < vec.index("pl.tile.load(")
    assert "pl.tile.tpop_from_aic(" not in vec


def _check_unpromoted_partition(before, invalid, events_at, store_count):
    if events_at or invalid in (
        "events",
        "named_set",
        "named_wait",
        "named_events",
        "shared_events",
        "reg_event",
    ):
        with pytest.raises(ValueError, match="authored cross-core events"):
            _expand_raw(before)
        return
    if invalid in ("reverse_pipe", "boundary_alias", "boundary_yield"):
        with pytest.raises(ValueError, match="existing cross-core protocol"):
            _expand_raw(before)
        return
    # An incomplete or value-changing store must go through GM. Publish
    # once after the final FIX store, even when the consumer load is in a loop.
    _assert_gm_publication(_expand_raw(before), store_count, 2 if invalid == "split_marker" else 1)


@pytest.mark.parametrize(
    ("partitions", "invalid"),
    [
        (1, None),
        (4, None),
        (4, "gap"),
        (4, "overlap"),
        (4, "relu"),
        (4, "clamp"),
        (4, "events"),
        (4, "named_set"),
        (4, "named_wait"),
        (4, "named_events"),
        (4, "reg_event"),
        (4, "shared_events"),
        (4, "reverse_pipe"),
        (4, "boundary_alias"),
        (4, "boundary_yield"),
        (4, "for_carry"),
        (4, "while_carry"),
        (4, "split_marker"),
        (4, "bare_store"),
    ],
)
@pytest.mark.parametrize("events_at", [None, "before", "after"])
def test_direct_c2v_partition_snapshot(partitions, invalid, events_at):
    """Each payload is consumed before freeing; loop loads copy from Vec storage."""
    rows = partitions * 16
    offsets = [i * 16 for i in range(partitions)]
    if invalid == "gap":
        offsets.pop()
    elif invalid == "overlap":
        offsets[-1] = 0
    store_kwargs = ", pre_relu=True" if invalid == "relu" else ""
    # Ignored results produce EvalStmt stores whose GM writeback still needs ordering.
    store_binding = "" if invalid == "bare_store" else "scratch = "
    stores = "\n".join(
        f"        {store_binding}pl.store(acc, [{offset}, 0], scratch{store_kwargs})" for offset in offsets
    )
    direct = "\n".join(
        f"""        scratch = pl.store(acc, [{i * 16}, 0], scratch)
        payload{i} = pl.move(acc, target_memory=pl.Mem.Vec,
                            blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.none_box)
        snapshot = pl.tile.assemble(snapshot, payload{i}, [{i * 16}, 0])"""
        for i in range(partitions)
    )
    prefix = f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, a: pl.Tensor[[16, 16], pl.FP32], b: pl.Tensor[[16, 16], pl.FP32],
             scratch: pl.InOut[pl.Tensor[[{rows}, 16], pl.FP32]],
             out: pl.Out[pl.Tensor[[{rows}, 16], pl.FP32]]) -> pl.Tensor[[{rows}, 16], pl.FP32]:
        lhs_mat = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        lhs = pl.move(lhs_mat, target_memory=pl.Mem.Left)
        rhs_mat = pl.load(b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        rhs = pl.move(rhs_mat, target_memory=pl.Mem.Right)
        acc = pl.matmul(lhs, rhs)
"""
    suffix = f"""
        for i in pl.range(0, {rows}, 8):
            value = pl.load(scratch, [i, 0], [8, 16])
            result = pl.add(value, 1.0)
            out = pl.store(result, [i, 0], out)
        return out
"""
    if invalid == "clamp":
        suffix = suffix.replace(
            "pl.load(scratch, [i, 0], [8, 16])", "pl.load(scratch, [i, 0], [8, 16], clamp=True)"
        )
    if invalid in ("events", "shared_events"):
        stores += """
        pl.system.sync_set(4, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)
        pl.system.sync_wait(4, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
"""
    named_set = "\n        pl.system.set_intra_block(4, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)\n"
    named_wait = (
        "\n        pl.system.wait_intra_block(4, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)\n"
    )
    stores += {
        "named_set": named_set,
        "named_wait": named_wait,
        "named_events": named_set + named_wait,
        "reg_event": "\n        with pl.reg_scope():\n            "
        "pl.system.wait_intra_block(8, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)\n",
    }.get(invalid, "")
    if invalid == "shared_events":
        # The pre-store shared set may satisfy the later typed wait; matching
        # IDs are not evidence that the consumer sees the completed GM writes.
        prefix += "        pl.system.sync_set(4, pipe=pl.PipeType.MTE2, ffts_mode=2)\n"
        suffix = suffix.replace(
            "        return out",
            "        pl.system.sync_wait(4, pipe=pl.PipeType.MTE2)\n        return out",
        )
    if invalid == "reverse_pipe":
        # This early AIC pop and late AIV push would form a cycle with a new
        # C2V pop inserted at the intervening producer stores.
        prefix += "        feedback_mat: pl.Tile[[16, 16], pl.FP32, pl.Mem.Mat] = pl.tpop_from_aiv(split=0)\n"
        suffix = suffix.replace(
            "        return out",
            "        feedback = pl.load(a, [0, 0], [16, 16])\n"
            "        pl.tpush_to_aic(feedback, split=0)\n        return out",
        )
    if invalid in ("boundary_alias", "boundary_yield"):
        if invalid == "boundary_alias":
            prefix += """
        live = pl.move(acc, target_memory=pl.Mem.Vec)
        live_alias = pl.tile.fillpad_inplace(live)
"""
        else:
            prefix += """
        if pl.const(True, pl.BOOL):
            live_alias = pl.move(acc, target_memory=pl.Mem.Vec)
        else:
            live_alias = pl.move(acc, target_memory=pl.Mem.Vec)
"""
        suffix = suffix.replace(
            "        return out",
            "        extra = pl.add(live_alias, 1.0)\n"
            "        out = pl.store(extra, [0, 0], out)\n        return out",
        )
    if invalid in ("for_carry", "while_carry"):
        # The if-phi and loop return preserve the original allocation. Losing
        # their origin would split the store/load into two unmatched phases.
        header = (
            "        for step, (carry,) in pl.range(2, init_values=(scratch,)):\n"
            if invalid == "for_carry"
            else "        for carry, step in pl.while_(init_values=(scratch, 0)):\n"
            "            pl.cond(step < 2)\n"
        )
        stores += (
            "\n"
            + header
            + """            if step == 0:
                merged = carry
            else:
                merged = carry
"""
        )
        stores += (
            "            scratch = pl.yield_(merged)\n"
            if invalid == "for_carry"
            else "            scratch, final_step = pl.yield_(merged, step + 1)\n"
        )
    if invalid == "split_marker":
        # Custom pipelines can present a flattened split function with no
        # SplitAivScopeStmt; the function attribute still marks two lanes.
        prefix = prefix.replace(
            "        lhs_mat =",
            '        pl.func_attr({"split_aiv": True, "split": pl.SplitMode.UP_DOWN})\n        lhs_mat =',
        )
    if events_at:
        # A completed pair outside the exchange does not order its GM reads.
        # It must not exempt incomplete, activated, or clamped phases either.
        events = """
        pl.system.sync_set(5, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)
        pl.system.sync_wait(5, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
"""
        if events_at == "before":
            prefix += events
        else:
            suffix = suffix.replace("        return out", events + "        return out")
    before = pl.parse_program(prefix + stores + suffix)
    if invalid or events_at:
        _check_unpromoted_partition(before, invalid, events_at, len(offsets))
        return
    expected_prefix = prefix.replace("class Before:", "class Expected:")
    expected_suffix = suffix.replace(
        "value = pl.load(scratch, [i, 0], [8, 16])",
        "view = pl.tile.slice(snapshot, [8, 16], [i, 0], [8, 16])\n"
        "            value = pl.move(view, target_memory=pl.Mem.Vec)",
    )
    expected = pl.parse_program(
        expected_prefix
        + f"        snapshot = pl.create_tile([{rows}, 16], dtype=pl.FP32, target_memory=pl.Mem.Vec)\n"
        + direct
        + expected_suffix
    )
    after = _expand_raw(before)
    ir.assert_structural_equal(after, _expand_raw(expected), enable_auto_mapping=True)
    text = ir.python_print(after)
    assert "_gm_sync" not in text
    assert "system.bar" not in text
    assert text.count("pl.tile.tpush_to_aiv(") == partitions
    assert text.count("pl.tile.tpop_from_aic(") == partitions


@pytest.mark.parametrize(
    ("offset", "shape", "valid"),
    [
        ([24, 0], [16, 32], [8, 32]),
        ([0, 24], [32, 16], [32, 8]),
        ([24, 24], [16, 16], [8, 8]),
        ([0, 0], [48, 48], [32, 32]),
        ([24, 7], [16, 1], [8, 1]),
    ],
)
def test_direct_c2v_padded_tail(offset, shape, valid):
    """A padded GM load needs independent storage, not an overhanging tile view."""
    valid_rows, valid_cols = valid

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            a: pl.Tensor[[32, 32], pl.FP32],
            b: pl.Tensor[[32, 32], pl.FP32],
            scratch: pl.InOut[pl.Tensor[[32, 32], pl.FP32]],
            out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
        ) -> pl.Tensor[[32, 32], pl.FP32]:
            lhs_mat = pl.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            lhs = pl.move(lhs_mat, target_memory=pl.Mem.Left)
            rhs_mat = pl.load(b, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            rhs = pl.move(rhs_mat, target_memory=pl.Mem.Right)
            acc = pl.matmul(lhs, rhs)
            scratch = pl.store(acc, [0, 0], scratch)
            value = pl.load(scratch, offset, shape, valid_shape=valid)
            result = pl.add(value, 1.0)
            out = pl.store(result, [0, 0], out)
            return out

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            a: pl.Tensor[[32, 32], pl.FP32],
            b: pl.Tensor[[32, 32], pl.FP32],
            scratch: pl.InOut[pl.Tensor[[32, 32], pl.FP32]],
            out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
        ) -> pl.Tensor[[32, 32], pl.FP32]:
            lhs_mat = pl.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            lhs = pl.move(lhs_mat, target_memory=pl.Mem.Left)
            rhs_mat = pl.load(b, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            rhs = pl.move(rhs_mat, target_memory=pl.Mem.Right)
            acc = pl.matmul(lhs, rhs)
            scratch = pl.store(acc, [0, 0], scratch)
            snapshot = pl.create_tile([32, 32], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            payload = pl.move(
                acc,
                target_memory=pl.Mem.Vec,
                blayout=pl.TileLayout.row_major,
                slayout=pl.TileLayout.none_box,
            )
            snapshot = pl.tile.assemble(snapshot, payload, [0, 0])
            view = pl.tile.slice(snapshot, valid, offset, valid)
            storage = pl.create_tile(shape, dtype=pl.FP32, target_memory=pl.Mem.Vec)
            copied = pl.tile.assemble(storage, view, [0, 0])
            value = pl.set_validshape(copied, valid_rows, valid_cols)
            result = pl.add(value, 1.0)
            out = pl.store(result, [0, 0], out)
            return out

    after = _expand_raw(Before)
    ir.assert_structural_equal(after, _expand_raw(Expected), enable_auto_mapping=True)


@pytest.mark.parametrize("dtype", ["INT32", "UINT32", "INT64", "INDEX"])
def test_direct_c2v_integer_offsets(dtype):
    """Load integer widths are widened for the stricter on-chip slice contract."""
    prefix = f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, a: pl.Tensor[[16, 16], pl.FP32], b: pl.Tensor[[16, 16], pl.FP32],
             scratch: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
             out: pl.Out[pl.Tensor[[8, 16], pl.FP32]],
             row: pl.Scalar[pl.{dtype}]) -> pl.Tensor[[8, 16], pl.FP32]:
        lhs_mat = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        lhs = pl.move(lhs_mat, target_memory=pl.Mem.Left)
        rhs_mat = pl.load(b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        rhs = pl.move(rhs_mat, target_memory=pl.Mem.Right)
        acc = pl.matmul(lhs, rhs)
        scratch = pl.store(acc, [pl.const(0, pl.{dtype}), 0], scratch)
"""
    before = pl.parse_program(
        prefix + f"        value = pl.load(scratch, [row, pl.const(0, pl.{dtype})], [8, 16], "
        f"valid_shape=[pl.const(8, pl.{dtype}), pl.const(16, pl.{dtype})])\n"
        + "        out = pl.store(value, [0, 0], out)\n        return out\n"
    )
    row_expr = "pl.cast(row, pl.INDEX)" if dtype in ("INT32", "UINT32") else "row"
    # Preserve already-supported scalar widths, including constant zero, just
    # as promotion does. Narrow coordinates become INDEX constants/casts.
    zero_expr = "0" if dtype in ("INT32", "UINT32") else f"pl.const(0, pl.{dtype})"
    expected = pl.parse_program(
        prefix.replace("class Before:", "class Expected:")
        + "        snapshot = pl.create_tile([16, 16], dtype=pl.FP32, target_memory=pl.Mem.Vec)\n"
        + "        payload = pl.move(acc, target_memory=pl.Mem.Vec, "
        "blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.none_box)\n"
        + f"        snapshot = pl.tile.assemble(snapshot, payload, [{zero_expr}, 0])\n"
        + f"        view = pl.tile.slice(snapshot, [8, 16], [{row_expr}, {zero_expr}], [8, 16])\n"
        + "        value = pl.move(view, target_memory=pl.Mem.Vec)\n"
        + "        out = pl.store(value, [0, 0], out)\n        return out\n"
    )
    ir.assert_structural_equal(_expand_raw(before), _expand_raw(expected), enable_auto_mapping=True)


def test_direct_c2v_column_copy():
    """An unpadded column load must keep its column-major consumer layout."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            a: pl.Tensor[[32, 32], pl.FP32],
            b: pl.Tensor[[32, 32], pl.FP32],
            scratch: pl.InOut[pl.Tensor[[32, 32], pl.FP32]],
            out: pl.Out[pl.Tensor[[32, 1], pl.FP32]],
        ) -> pl.Tensor[[32, 1], pl.FP32]:
            lhs_mat = pl.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            lhs = pl.move(lhs_mat, target_memory=pl.Mem.Left)
            rhs_mat = pl.load(b, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            rhs = pl.move(rhs_mat, target_memory=pl.Mem.Right)
            acc = pl.matmul(lhs, rhs)
            scratch = pl.store(acc, [0, 0], scratch)
            value = pl.load(scratch, [0, 7], [32, 1])
            result = pl.add(value, 1.0)
            out = pl.store(result, [0, 0], out)
            return out

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            a: pl.Tensor[[32, 32], pl.FP32],
            b: pl.Tensor[[32, 32], pl.FP32],
            scratch: pl.InOut[pl.Tensor[[32, 32], pl.FP32]],
            out: pl.Out[pl.Tensor[[32, 1], pl.FP32]],
        ) -> pl.Tensor[[32, 1], pl.FP32]:
            lhs_mat = pl.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            lhs = pl.move(lhs_mat, target_memory=pl.Mem.Left)
            rhs_mat = pl.load(b, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            rhs = pl.move(rhs_mat, target_memory=pl.Mem.Right)
            acc = pl.matmul(lhs, rhs)
            scratch = pl.store(acc, [0, 0], scratch)
            snapshot = pl.create_tile([32, 32], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            payload = pl.move(
                acc,
                target_memory=pl.Mem.Vec,
                blayout=pl.TileLayout.row_major,
                slayout=pl.TileLayout.none_box,
            )
            snapshot = pl.tile.assemble(snapshot, payload, [0, 0])
            view = pl.tile.slice(snapshot, [32, 1], [0, 7], [32, 1])
            value = pl.move(
                view,
                target_memory=pl.Mem.Vec,
                blayout=pl.TileLayout.col_major,
                slayout=pl.TileLayout.none_box,
            )
            result = pl.add(value, 1.0)
            out = pl.store(result, [0, 0], out)
            return out

    ir.assert_structural_equal(_expand_raw(Before), _expand_raw(Expected), enable_auto_mapping=True)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
