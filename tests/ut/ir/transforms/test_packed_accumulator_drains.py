# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""FIXPIPE scalar controls on page-wise stores of column-packed Acc tiles."""

import pypto.language as pl
import pytest
from pypto import ir, passes


def _drain_program(layout, dtype, *, control="scale", partition=False):
    if layout == "row":
        dims = "32, 32"
        offsets = "0, 0"
        params = "a: pl.Tile[[16, 64], pl.FP16, pl.Mem.Mat], b: pl.Tile[[64, 32], pl.FP16, pl.Mem.Mat]"
        compute = """        init = pl.tile.create([32, 32], pl.FP32)
        win = pl.tile.slice(init, [16, 32], [16, 0])
        updated = pl.tile.matmul_acc(win, a, b, init_cond=True)
        result = pl.tile.assemble(init, updated, [16, 0])"""
    else:
        dims = "2, 16, 32"
        offsets = "0, 0, 0"
        params = "a: pl.Tensor[[2, 16, 64], pl.FP16], b: pl.Tensor[[2, 64, 32], pl.FP16]"
        compute = """        init = pl.tile.create([2, 16, 32], pl.FP32)
        lhs = pl.tile.load(a, [0, 0, 0], [2, 16, 64], target_memory=pl.Mem.Mat)
        rhs = pl.tile.load(b, [0, 0, 0], [2, 64, 32], target_memory=pl.Mem.Mat)
        result = pl.tile.batch_matmul_acc(init, lhs, rhs)"""
    scale_type = (
        "pl.Tile[[1, 32], pl.UINT64, pl.Mem.Scaling]" if dtype == "vector" else f"pl.Scalar[pl.{dtype}]"
    )
    shape = f", shapes=[{dims}]" if partition else ""
    return pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, {params}, scale: {scale_type}, out: pl.Out[pl.Tensor[[{dims}], pl.FP16]]):
{compute}
        stored = pl.tile.store(result, [{offsets}], out{shape}, pre_quant={control}, pre_relu=True)
        return stored
""")


def test_row_drain_page_selection():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            a: pl.Tile[[16, 64], pl.FP16, pl.Mem.Mat],
            b: pl.Tile[[64, 32], pl.FP16, pl.Mem.Mat],
            scale: pl.Scalar[pl.FP32],
            out: pl.Out[pl.Tensor[[32, 32], pl.FP16]],
        ):
            init = pl.tile.create([32, 32], dtype=pl.FP32)
            win = pl.tile.slice(init, [16, 32], [16, 0])
            updated = pl.tile.matmul_acc(win, a, b, True)
            result = pl.tile.assemble(init, updated, [16, 0])
            stored = pl.tile.store(result, [0, 0], out, pre_quant=scale, pre_relu=True)
            return stored

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            a: pl.Tile[[16, 64], pl.FP16, pl.Mem.Mat],
            b: pl.Tile[[64, 32], pl.FP16, pl.Mem.Mat],
            scale: pl.Scalar[pl.FP32],
            out: pl.Out[pl.Tensor[[32, 32], pl.FP16]],
        ):
            init = pl.tile.create([16, 64], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            win = pl.tile.slice(init, [16, 32], [0, 32])
            updated = pl.tile.matmul_acc(win, a, b, True)
            result = pl.tile.assemble(init, updated, [0, 32])
            acc_drain_0 = pl.tile.slice(result, [16, 32], [0, 0])
            stored_0 = pl.tile.store(acc_drain_0, [0, 0], out, pre_quant=scale, pre_relu=True)
            acc_drain_1 = pl.tile.slice(result, [16, 32], [0, 32])
            stored_1 = pl.tile.store(acc_drain_1, [16, 0], stored_0, pre_quant=scale, pre_relu=True)
            return stored_1

    ir.assert_structural_equal(passes.flatten_tile_nd_to_2d()(Before), Expected)


def test_batch_drain_page_selection():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            a: pl.Tensor[[2, 16, 64], pl.FP16],
            b: pl.Tensor[[2, 64, 32], pl.FP16],
            scale: pl.Scalar[pl.FP32],
            out: pl.Out[pl.Tensor[[2, 16, 32], pl.FP16]],
        ):
            init = pl.tile.create([2, 16, 32], dtype=pl.FP32)
            lhs = pl.tile.load(a, [0, 0, 0], [2, 16, 64], [2, 16, 64], target_memory=pl.Mem.Mat)
            rhs = pl.tile.load(b, [0, 0, 0], [2, 64, 32], [2, 64, 32], target_memory=pl.Mem.Mat)
            result = pl.tile.batch_matmul_acc(init, lhs, rhs)
            stored = pl.tile.store(result, [0, 0, 0], out, pre_quant=scale, pre_relu=True)
            return stored

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            a: pl.Tensor[[2, 16, 64], pl.FP16],
            b: pl.Tensor[[2, 64, 32], pl.FP16],
            scale: pl.Scalar[pl.FP32],
            out: pl.Out[pl.Tensor[[2, 16, 32], pl.FP16]],
        ):
            init = pl.tile.create([16, 64], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            lhs_view2d = pl.tensor.view(a, [32, 64])
            lhs = pl.tile.load(lhs_view2d, [0, 0], [32, 64], [32, 64], target_memory=pl.Mem.Mat)
            rhs_view2d = pl.tensor.view(b, [128, 32])
            rhs = pl.tile.load(rhs_view2d, [0, 0], [128, 32], [128, 32], target_memory=pl.Mem.Mat)
            lhs_slice_0 = pl.tile.slice(lhs, [16, 64], [0, 0])
            rhs_slice_0 = pl.tile.slice(rhs, [64, 32], [0, 0])
            acc_page_0 = pl.tile.slice(init, [16, 32], [0, 0])
            matmul_acc_0 = pl.tile.matmul_acc(acc_page_0, lhs_slice_0, rhs_slice_0)
            init_1 = pl.tile.assemble(init, matmul_acc_0, [0, 0])
            lhs_slice_1 = pl.tile.slice(lhs, [16, 64], [16, 0])
            rhs_slice_1 = pl.tile.slice(rhs, [64, 32], [64, 0])
            acc_page_1 = pl.tile.slice(init_1, [16, 32], [0, 32])
            matmul_acc_1 = pl.tile.matmul_acc(acc_page_1, lhs_slice_1, rhs_slice_1)
            init_2 = pl.tile.assemble(init_1, matmul_acc_1, [0, 32])
            acc_drain_0 = pl.tile.slice(init_2, [16, 32], [0, 0])
            stored_0 = pl.tile.store(acc_drain_0, [0, 0, 0], out, [1, 16, 32], pre_quant=scale, pre_relu=True)
            acc_drain_1 = pl.tile.slice(init_2, [16, 32], [0, 32])
            stored_1 = pl.tile.store(
                acc_drain_1, [1, 0, 0], stored_0, [1, 16, 32], pre_quant=scale, pre_relu=True
            )
            return stored_1

    ir.assert_structural_equal(passes.flatten_tile_nd_to_2d()(Before), Expected)


@pytest.mark.parametrize("layout", ["row", "batch"])
@pytest.mark.parametrize(
    "dtype,control", [("FP32", "scale"), ("INT64", "scale"), ("UINT64", "scale"), ("FP32", "0.5")]
)
def test_packed_accumulator_forwards_scalar_scale_to_each_page(layout, dtype, control):
    program = passes.flatten_tile_nd_to_2d()(_drain_program(layout, dtype, control=control))
    fn = next(iter(program.functions.values()))
    assert isinstance(fn.body, ir.SeqStmts)
    store_op = ir.get_op("tile.store").name
    stores = [
        (stmt.var, stmt.value)
        for stmt in fn.body.stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == store_op
    ]
    assert len(stores) == 2
    assert stores[1][1].args[2] is stores[0][0]
    for page, (_, call) in enumerate(stores):
        offset_tuple = call.args[1]
        assert isinstance(offset_tuple, ir.MakeTuple)
        offsets = [v.value for v in offset_tuple.elements if isinstance(v, ir.ConstInt)]
        assert offsets == ([16 * page, 0] if layout == "row" else [page, 0, 0])
        kwargs = dict(call.kwargs)
        assert kwargs["pre_relu"] is True
        if layout == "batch":
            partition = call.args[3]
            assert isinstance(partition, ir.MakeTuple)
            assert [v.value for v in partition.elements if isinstance(v, ir.ConstInt)] == [1, 16, 32]
        num_window_args = 3 if layout == "row" else 4
        if control == "scale":
            assert len(call.args) == num_window_args + 1
            assert call.args[-1] is fn.params[2]
            assert "pre_quant" not in kwargs
        else:
            assert len(call.args) == num_window_args
            assert kwargs["pre_quant"] == 0.5


@pytest.mark.parametrize("layout", ["row", "batch"])
def test_packed_accumulator_does_not_discard_explicit_store_partition(layout):
    with pytest.raises(ValueError, match="window this pass cannot split"):
        passes.flatten_tile_nd_to_2d()(_drain_program(layout, "FP32", partition=True))


def test_packed_accumulator_does_not_reuse_an_unsplit_channel_scale():
    with pytest.raises(ValueError, match="window this pass cannot split"):
        passes.flatten_tile_nd_to_2d()(_drain_program("row", "vector"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
