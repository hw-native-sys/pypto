# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Caller-owned typed storage passed to inline device helpers on A5."""

import re

import pypto.language as pl
import pytest
from pypto import backend, codegen, ir, passes
from pypto.backend import BackendType, pto_backend
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.ir.pass_manager import OptimizationStrategy, PassManager


@pl.program
class VecStages:
    @pl.function(type=pl.FunctionType.Inline)
    def consume(self, source: pl.Tile[[8, 16], pl.INT32, pl.Mem.Vec]) -> pl.Tile[[8, 16], pl.INT32]:
        return pl.add(source, 1)

    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, a: pl.Tensor[[8, 32], pl.FP32], out: pl.Out[pl.Tensor[[8, 16], pl.INT32]]):
        root: pl.Tile[[8, 32], pl.FP32, pl.MemRef("stages"), pl.Mem.Vec] = pl.load(a, [0, 0], [8, 32])
        window = pl.tile.storage_view(root, [8, 16], 512, dtype=pl.INT32)
        result = self.consume(window)
        pl.store(result, [0, 0], out)


@pl.program
class CubeStages:
    @pl.function(type=pl.FunctionType.Inline)
    def multiply(
        self, a: pl.Tile[[32, 16], pl.FP16, pl.Mem.Mat], b: pl.Tile[[16, 32], pl.FP16, pl.Mem.Mat]
    ) -> pl.Tile[[32, 32], pl.FP32]:
        return pl.tile.matmul(a, b)

    @pl.function(type=pl.FunctionType.Inline)
    def drain(self, value: pl.Tile[[32, 16], pl.FP32, pl.Mem.Acc], out: pl.Tensor[[32, 16], pl.FP32]):
        pl.store(value, [0, 0], out)

    @pl.function(type=pl.FunctionType.AIC)
    def kernel(
        self,
        a: pl.Tensor[[32, 32], pl.FP16],
        b: pl.Tensor[[16, 32], pl.FP16],
        out: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
    ):
        a_l1 = pl.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        b_l1 = pl.load(b, [0, 0], [16, 32], target_memory=pl.Mem.Mat)
        tail = pl.tile.storage_view(a_l1, [32, 16], 1024, dtype=pl.FP16)
        acc: pl.Tile[[32, 32], pl.FP32, pl.MemRef("acc", slots=2)[1], pl.Mem.Acc] = self.multiply(tail, b_l1)
        acc_tail = pl.tile.storage_view(acc, [32, 16], 2048, dtype=pl.FP32)
        self.drain(acc_tail, out)


def _lower(program, planner=passes.MemoryPlanner.PYPTO):
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    with passes.PassContext([], memory_planner=planner):
        return PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize(
    "program, windows, load_count, pipes",
    [
        (VecStages, [(512, 512, pl.INT32)], 1, (("MTE2", "V"),)),
        (
            CubeStages,
            [(1024, 1024, pl.FP16), (2048, 2048, pl.FP32)],
            2,
            (("MTE2", "MTE1"), ("M", "FIX")),
        ),
    ],
)
def test_inline_onchip_windows(program, windows, load_count, pipes, planner, tmp_path):
    assert ir.structural_equal(program, pl.parse_program(ir.python_print(program)))
    lowered = _lower(program, planner)
    kernel = lowered.get_function("kernel")
    assert kernel is not None and isinstance(kernel.body, ir.SeqStmts)
    storage_view_op = ir.get_op("tile.storage_view").name
    bindings = [
        (stmt.var.type, stmt.value.args[0].type)
        for stmt in kernel.body.stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == storage_view_op
    ]
    assert len(bindings) == len(windows)
    for (view, source), (expected_offset, expected_size, dtype) in zip(bindings, windows, strict=True):
        assert isinstance(source, ir.TileType) and source.memref is not None
        assert isinstance(view, ir.TileType) and view.memref is not None
        assert source.memref.base_ is view.memref.base_
        assert isinstance(source.memref.byte_offset_, ir.ConstInt)
        assert isinstance(view.memref.byte_offset_, ir.ConstInt)
        assert view.memref.byte_offset_.value == source.memref.byte_offset_.value + expected_offset
        assert view.memref.size_ == expected_size and view.dtype == dtype
        assert view.memory_space == source.memory_space

    pto = codegen.PTOCodegen().generate(ir.Program([kernel], "Kernel", lowered.span))
    assert "func.call" not in pto
    assert pto.count("pto.tload ") == load_count
    assert pto.count("pto.tstore ") == 1
    assert pto.count("pto.alloc_tile addr") >= len(windows) + 1
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS required to verify generated C++ synchronization")
    cpp = pto_backend._compile_pto_module(pto, "kernel", str(tmp_path))
    assert len(re.findall(r"\bTLOAD(?:<[^;]+?>)?\(", cpp)) == load_count
    assert len(re.findall(r"\bTSTORE(?:<[^;]+?>)?\(", cpp)) == 1
    for producer, consumer in pipes:
        assert re.search(rf"set_flag\(PIPE_{producer}, PIPE_{consumer},", cpp)
        assert re.search(rf"wait_flag\(PIPE_{producer}, PIPE_{consumer},", cpp)


def test_storage_view_write_orders_other_aliases(tmp_path):
    @pl.program
    class Aliases:
        @pl.function(type=pl.FunctionType.Inline)
        def overwrite(self, value: pl.Tile[[8, 16], pl.FP32, pl.Mem.Vec]):
            pl.tile.write(value, [0, 0], pl.const(1.0, pl.FP32))

        @pl.function(type=pl.FunctionType.AIV)
        def kernel(
            self,
            a: pl.Tensor[[8, 32], pl.FP32],
            before: pl.Out[pl.Tensor[[4, 32], pl.INT32]],
            after: pl.Out[pl.Tensor[[4, 32], pl.INT32]],
        ):
            root: pl.Tile[[8, 32], pl.FP32, pl.MemRef("shared"), pl.Mem.Vec] = pl.load(a, [0, 0], [8, 32])
            writer = pl.tile.storage_view(root, [8, 16], 512, dtype=pl.FP32)
            reader = pl.tile.storage_view(root, [4, 32], 512, dtype=pl.INT32)
            pl.store(reader, [0, 0], before)
            self.overwrite(writer)
            pl.store(reader, [0, 0], after)

    lowered = _lower(Aliases)
    pto = codegen.PTOCodegen().generate(lowered)
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS required to verify generated C++ synchronization")
    cpp = pto_backend._compile_pto_module(pto, "kernel", str(tmp_path))
    # The stores and scalar write use different Tile descriptors. The earlier
    # store must read the old bits, and the later store must read the new bits.
    assert re.search(r"wait_flag\(PIPE_MTE3, PIPE_S,", cpp)
    assert re.search(r"wait_flag\(PIPE_S, PIPE_MTE3,", cpp)


def test_storage_view_captured_by_outlined_vf():
    @pl.program
    class RegisterStage:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(self, x: pl.Tensor[[4, 64], pl.FP32], out: pl.Out[pl.Tensor[[1, 64], pl.FP32]]):
            root = pl.load(x, [0, 0], [4, 64], target_memory=pl.Mem.Vec)
            tail = pl.tile.storage_view(root, [1, 64], 768, dtype=pl.FP32)
            source = pl.reshape(tail, [64])
            dest = pl.tile.create([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            with pl.reg_scope():
                value = pl.reg.load(source, lanes=64)
                written = pl.reg.store(dest, value=value)
            pl.store(pl.reshape(written, [1, 64]), [0, 0], out)

    lowered = _lower(RegisterStage)
    bundle = codegen.PTOCodegen().generate_bundle(lowered, emit_source_loc=False)
    (helper,) = bundle.helpers
    pto = bundle.caller_source
    assert pto.count("pto.tload ") == pto.count("pto.tstore ") == 1
    assert "arith.constant 768 : i64" in pto
    # The outlined VF receives UB addresses for its captured descriptors.
    assert "pto.tile_buf_addr" in pto and "func.call @" in pto
    assert "!pto.ptr<f32, ub>" in helper.source


@pytest.mark.parametrize(
    "offset, space, error",
    [
        ("960", "Vec", "exceeds its backing MemRef"),
        ("-32", "Vec", "non-negative static byte offset"),
        ("position", "Vec", "non-negative static byte offset"),
        ("1", "Vec", "byte offset must be aligned"),
        ("0", "Mat", "memory space mismatch"),
    ],
)
def test_invalid_storage_views(offset, space, error):
    program = pl.parse_program(f"""
@pl.program
class InvalidView:
    @pl.function(type=pl.FunctionType.Inline)
    def consume(self, value: pl.Tile[[8, 16], pl.INT32, pl.Mem.Vec]) -> pl.Tile[[8, 16], pl.INT32]:
        return value

    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, a: pl.Tensor[[8, 32], pl.FP32], out: pl.Out[pl.Tensor[[8, 16], pl.INT32]],
               position: pl.Scalar[pl.INDEX]):
        tile = pl.load(a, [0, 0], [8, 32], target_memory=pl.Mem.{space})
        view = pl.tile.storage_view(tile, [8, 16], {offset}, dtype=pl.INT32)
        value = self.consume(view)
        pl.store(value, [0, 0], out)
""")
    with pytest.raises(ValueError, match=error):
        _lower(program)


@pytest.mark.parametrize("destination", ["view", "selected"])
def test_reject_write_to_l1_view_with_vec_only_op(destination):
    program = pl.parse_program(f"""
@pl.program
class InvalidWrite:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel(self, a: pl.Tensor[[32, 32], pl.FP16], choose: pl.Scalar[pl.BOOL]):
        root = pl.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        view = pl.tile.storage_view(root, [32, 16], 1024, dtype=pl.FP16)
        other = pl.load(a, [0, 0], [32, 16], target_memory=pl.Mem.Mat)
        if choose:
            selected = view
        else:
            selected = other
        pl.tile.write({destination}, [0, 0], pl.const(0.0, pl.FP16))
""")

    with pytest.raises(ValueError, match=r"tile.write memory space mismatch for writable Tile"):
        _lower(program)
