# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import re

import pypto
import pypto.language as pl
import pytest
from pypto import DataType, ir, passes
from pypto.arith import Analyzer
from pypto.backend import (
    BackendType,
    get_backend_type,
    is_backend_configured,
    reset_for_testing,
    set_backend_type,
)
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.language.parser.text_parser import parse_program

from .storage_test_utils import without_call_memrefs


def test_allocate_memory_addr_simple():
    """Simple function: Vec tiles get 32-byte aligned addresses at offsets 0 and 16384."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            tile_a: pl.Tile[[64, 64], pl.FP32] = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            tile_b: pl.Tile[[64, 64], pl.FP32] = pl.add(tile_a, tile_a)
            result: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_b, [0, 0], output)
            return result

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
            mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
            tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                input_a, [0, 0], [64, 64], [64, 64], target_memory=pl.Mem.Vec
            )
            tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 16384, 16384), pl.Mem.Vec] = pl.tile.add(
                tile_a, tile_a
            )
            result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                tile_b, [0, 0], output
            )
            return result

    After = passes.init_mem_ref()(Before)
    After = passes.allocate_memory_addr()(After)
    ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_writeback_remaps_call_attributes(planner):
    """A debug reference must follow the same rewritten tile as both operands."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self, x: pl.Tensor[[8, 16], pl.FP32], out: pl.Out[pl.Tensor[[8, 16], pl.FP32]]
        ) -> pl.Tensor[[8, 16], pl.FP32]:
            _prefix = pl.system.reserve_buffer(name="prefix", size=4096, attrs={"marker": 3})
            a = pl.load(x, [0, 0], [8, 16], target_memory=pl.Mem.Vec)
            b = pl.tile.add(a, a, attrs={"dump_vars": [a], "marker": 7})
            y = pl.store(b, [0, 0], out)
            return y

    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
        prepared = passes.materialize_semantic_aliases()(passes.init_mem_ref()(Before))
        after = passes.allocate_memory_addr()(prepared)

    body = next(iter(after.functions.values())).body
    assert isinstance(body, ir.SeqStmts)
    definitions = {s.var.name_hint: s for s in body.stmts if isinstance(s, ir.AssignStmt)}
    reservation = definitions["_prefix"].value
    assert isinstance(reservation, ir.Call)
    assert reservation.op.name == ir.get_op("tile.alloc").name
    assert reservation.kwargs["addr"] == 0
    assert reservation.attrs["marker"] == 3
    tile = definitions["a"].var.type
    assert isinstance(tile, ir.TileType) and tile.memref is not None
    address = tile.memref.byte_offset_
    assert isinstance(address, ir.ConstInt) and address.value == 4096
    call = definitions["b"].value
    assert isinstance(call, ir.Call)
    assert call.attrs["marker"] == 7
    assert call.attrs["dump_vars"][0] is call.args[0] is call.args[1] is definitions["a"].var


def test_allocate_memory_addr_multiple_tiles():
    """Three tiles each get their own MemRef at 32-byte aligned offsets 0, 16384, 32768."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            tile_a: pl.Tile[[64, 64], pl.FP32] = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            tile_b: pl.Tile[[64, 64], pl.FP32] = pl.add(tile_a, tile_a)
            tile_c: pl.Tile[[64, 64], pl.FP32] = pl.add(tile_b, tile_b)
            result: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_c, [0, 0], output)
            return result

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
            mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
            mem_vec_4: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
            tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                input_a, [0, 0], [64, 64], [64, 64], target_memory=pl.Mem.Vec
            )
            tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 16384, 16384), pl.Mem.Vec] = pl.tile.add(
                tile_a, tile_a
            )
            tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_4, 32768, 16384), pl.Mem.Vec] = pl.tile.add(
                tile_b, tile_b
            )
            result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                tile_c, [0, 0], output
            )
            return result

    After = passes.init_mem_ref()(Before)
    After = passes.allocate_memory_addr()(After)
    ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))


def test_allocate_memory_addr_resolves_auto_reserve_buffer_before_tiles():
    """AUTO reserve_buffer should consume the low address range before tile allocation."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            _ = pl.reserve_buffer(name="c2v_slot_buffer", size=4096)
            tile_a: pl.Tile[[64, 64], pl.FP32] = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            tile_b: pl.Tile[[64, 64], pl.FP32] = pl.add(tile_a, tile_a)
            result: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_b, [0, 0], output)
            return result

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
            mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
            _: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 4096, pinned=True, shared_id="c2v_slot_buffer", addr=0)
            tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 4096, 16384), pl.Mem.Vec] = pl.tile.load(
                input_a, [0, 0], [64, 64], [64, 64], target_memory=pl.Mem.Vec
            )
            tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 20480, 16384), pl.Mem.Vec] = pl.tile.add(
                tile_a, tile_a
            )
            result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                tile_b, [0, 0], output
            )
            return result

    After = passes.init_mem_ref()(Before)
    After = passes.allocate_memory_addr()(After)
    ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))


def test_allocate_memory_addr_rejects_overlapping_reserve_buffer_ranges():
    """Explicit fixed_base ranges must not overlap; movable reserves pack around fixed_base."""

    @pl.program
    class MovablePlusFixed:
        @pl.function(type=pl.FunctionType.AIV)
        def main(self):
            _first_buf = pl.reserve_buffer(name="first_slot_buffer", size=4096)
            _fixed_buf = pl.reserve_buffer(name="fixed_slot_buffer", size=1024, base=2048)

    # Movable reserve packs cleanly after [2048, 3072) without overlap.
    planned = passes.allocate_memory_addr()(passes.init_mem_ref()(MovablePlusFixed))
    assert planned is not None

    @pl.program
    class OverlappingFixed:
        @pl.function(type=pl.FunctionType.AIV)
        def main(self):
            _first_buf = pl.reserve_buffer(name="first_slot_buffer", size=4096, base=0)
            _overlap_buf = pl.reserve_buffer(name="overlap_slot_buffer", size=1024, base=2048)

    for planner in (passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP):
        with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
            with pytest.raises(ValueError, match="(?i)overlap"):
                program = passes.init_mem_ref()(OverlappingFixed)
                passes.allocate_memory_addr()(program)


def test_allocate_memory_addr_reuses_right_buffer_when_moves_sink_to_consumer():
    """Right buffers should share one address window when matmul moves do not overlap."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            lhs: pl.Tensor[[4, 128], pl.BF16],
            rhs0: pl.Tensor[[128, 64], pl.BF16],
            rhs1: pl.Tensor[[128, 64], pl.BF16],
            out_0: pl.Out[pl.Tensor[[4, 64], pl.FP32]],
        ) -> pl.Tensor[[4, 64], pl.FP32]:
            lhs_tile: pl.Tile[[4, 128], pl.BF16] = pl.load(
                lhs, [0, 0], [4, 128], target_memory=pl.MemorySpace.Mat
            )
            rhs0_tile: pl.Tile[[128, 64], pl.BF16] = pl.load(
                rhs0, [0, 0], [128, 64], target_memory=pl.MemorySpace.Mat
            )
            rhs1_tile: pl.Tile[[128, 64], pl.BF16] = pl.load(
                rhs1, [0, 0], [128, 64], target_memory=pl.MemorySpace.Mat
            )
            _acc0: pl.Tile[[4, 64], pl.FP32] = pl.matmul(lhs_tile, rhs0_tile)
            acc1: pl.Tile[[4, 64], pl.FP32] = pl.matmul(lhs_tile, rhs1_tile)
            result: pl.Tensor[[4, 64], pl.FP32] = pl.store(acc1, [0, 0], out_0)
            return result

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            lhs: pl.Tensor[[4, 128], pl.BF16, pl.MemRef("mem_ddr_0", 0, 1024)],
            rhs0: pl.Tensor[[128, 64], pl.BF16, pl.MemRef("mem_ddr_1", 0, 16384)],
            rhs1: pl.Tensor[[128, 64], pl.BF16, pl.MemRef("mem_ddr_2", 0, 16384)],
            out_0: pl.Out[pl.Tensor[[4, 64], pl.FP32, pl.MemRef("mem_ddr_3", 0, 1024)]],
        ) -> pl.Tensor[[4, 64], pl.FP32]:
            mem_mat_4: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 1024)
            mem_mat_5: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 16384)
            mem_mat_6: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 16384)
            mem_left_7: pl.Ptr = pl.tile.alloc(pl.Mem.Left, 1024)
            mem_right_8: pl.Ptr = pl.tile.alloc(pl.Mem.Right, 16384)
            # Logical M=4 still occupies one 16-row physical L0C block.
            mem_acc_9: pl.Ptr = pl.tile.alloc(pl.Mem.Acc, 4096)
            lhs_tile: pl.Tile[[4, 128], pl.BF16, pl.MemRef(mem_mat_4, 0, 1024), pl.Mem.Mat] = pl.tile.load(
                lhs, [0, 0], [4, 128], [4, 128], target_memory=pl.Mem.Mat
            )
            rhs0_tile: pl.Tile[[128, 64], pl.BF16, pl.MemRef(mem_mat_5, 1024, 16384), pl.Mem.Mat] = (
                pl.tile.load(rhs0, [0, 0], [128, 64], [128, 64], target_memory=pl.Mem.Mat)
            )
            rhs1_tile: pl.Tile[[128, 64], pl.BF16, pl.MemRef(mem_mat_6, 17408, 16384), pl.Mem.Mat] = (
                pl.tile.load(rhs1, [0, 0], [128, 64], [128, 64], target_memory=pl.Mem.Mat)
            )
            lhs_tile_Left: pl.Tile[[4, 128], pl.BF16, pl.MemRef(mem_left_7, 0, 1024), pl.Mem.Left] = (
                pl.tile.move(lhs_tile, target_memory=pl.Mem.Left)
            )
            # Both rhs*_tile_Right share mem_right_8 at offset 0 (memory reuse).
            rhs0_tile_Right: pl.Tile[[128, 64], pl.BF16, pl.MemRef(mem_right_8, 0, 16384), pl.Mem.Right] = (
                pl.tile.move(rhs0_tile, target_memory=pl.Mem.Right)
            )
            _acc0: pl.Tile[[4, 64], pl.FP32, pl.MemRef(mem_acc_9, 0, 4096), pl.Mem.Acc] = pl.tile.matmul(
                lhs_tile_Left, rhs0_tile_Right
            )
            rhs1_tile_Right: pl.Tile[[128, 64], pl.BF16, pl.MemRef(mem_right_8, 0, 16384), pl.Mem.Right] = (
                pl.tile.move(rhs1_tile, target_memory=pl.Mem.Right)
            )
            acc1: pl.Tile[[4, 64], pl.FP32, pl.MemRef(mem_acc_9, 0, 4096), pl.Mem.Acc] = pl.tile.matmul(
                lhs_tile_Left, rhs1_tile_Right
            )
            result: pl.Tensor[[4, 64], pl.FP32, pl.MemRef("mem_ddr_3", 0, 1024)] = pl.tile.store(
                acc1, [0, 0], out_0
            )
            return result

    After = passes.infer_tile_memory_space()(Before)
    After = passes.init_mem_ref()(After)
    After = passes.memory_reuse()(After)
    After = passes.allocate_memory_addr()(After)
    ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))


def test_allocate_memory_addr_empty_function():
    """Functions with no TileType variables: pass is a no-op."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(self, output: pl.Out[pl.Tensor[[64, 64], pl.FP32]]) -> pl.Tensor[[64, 64], pl.FP32]:
            return output

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def main(self, output: pl.Out[pl.Tensor[[64, 64], pl.FP32]]) -> pl.Tensor[[64, 64], pl.FP32]:
            return output

    After = passes.allocate_memory_addr()(Before)
    ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))


def test_allocate_memory_addr_dsa_rp_accepts_singleton_return_body():
    """DSA-RP accepts an InitMemRef output with no top-level statement sequence."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(self, output: pl.Out[pl.Tensor[[64, 64], pl.FP32]]) -> pl.Tensor[[64, 64], pl.FP32]:
            return output

    initialized = passes.init_mem_ref()(Before)
    func = next(iter(initialized.functions.values()))
    assert isinstance(func.body, ir.ReturnStmt)

    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP):
        after = passes.allocate_memory_addr()(initialized)

    ir.assert_structural_equal(after, initialized)


def test_allocate_memory_addr_allocs_are_prepended_to_body():
    """Alloc statements are prepended as direct children of the top-level SeqStmts before tile ops."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            tile_a: pl.Tile[[64, 64], pl.FP32] = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            tile_b: pl.Tile[[64, 64], pl.FP32] = pl.add(tile_a, tile_a)
            result: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_b, [0, 0], output)
            return result

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            # Allocs are prepended before all tile ops.
            mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
            mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
            tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                input_a, [0, 0], [64, 64], [64, 64], target_memory=pl.Mem.Vec
            )
            tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 16384, 16384), pl.Mem.Vec] = pl.tile.add(
                tile_a, tile_a
            )
            result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                tile_b, [0, 0], output
            )
            return result

    After = passes.init_mem_ref()(Before)
    After = passes.allocate_memory_addr()(After)
    ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))


def test_allocate_memory_addr_raw_pointer_uniqueness():
    """Each unique MemRef gets its own alloc with distinct addresses (no reuse)."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            tile_a: pl.Tile[[64, 64], pl.FP32] = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            tile_b: pl.Tile[[64, 64], pl.FP32] = pl.add(tile_a, tile_a)
            tile_c: pl.Tile[[64, 64], pl.FP32] = pl.add(tile_b, tile_b)
            result: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_c, [0, 0], output)
            return result

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            # Three distinct allocs for three distinct MemRefs, at three distinct offsets.
            mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
            mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
            mem_vec_4: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
            tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                input_a, [0, 0], [64, 64], [64, 64], target_memory=pl.Mem.Vec
            )
            tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 16384, 16384), pl.Mem.Vec] = pl.tile.add(
                tile_a, tile_a
            )
            tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_4, 32768, 16384), pl.Mem.Vec] = pl.tile.add(
                tile_b, tile_b
            )
            result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                tile_c, [0, 0], output
            )
            return result

    After = passes.init_mem_ref()(Before)
    After = passes.allocate_memory_addr()(After)
    ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))


def test_allocated_memory_addr_verifier_passes_after_add_alloc():
    """After init_mem_ref + allocate_memory_addr, non-DDR memrefs have valid (non-negative) addresses."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            tile_a: pl.Tile[[64, 64], pl.FP32] = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            tile_b: pl.Tile[[64, 64], pl.FP32] = pl.add(tile_a, tile_a)
            result: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_b, [0, 0], output)
            return result

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            # Non-DDR memrefs are allocated at non-negative byte offsets (0, 16384).
            mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
            mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
            tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                input_a, [0, 0], [64, 64], [64, 64], target_memory=pl.Mem.Vec
            )
            tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 16384, 16384), pl.Mem.Vec] = pl.tile.add(
                tile_a, tile_a
            )
            result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                tile_b, [0, 0], output
            )
            return result

    After = passes.init_mem_ref()(Before)
    After = passes.allocate_memory_addr()(After)
    ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))


def test_memrefs_before_allocate_have_unallocated_addr():
    """Before AllocateMemoryAddr (only init_mem_ref), MemRef byte_offsets are 0 (uninitialized).

    This is a precondition check on init_mem_ref — not a test of allocate_memory_addr.
    It's kept here (rather than in test_init_memref.py) to document the contract this
    pass depends on. Kept in non-declarative form because it asserts a specific field
    value after a different pass.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            tile_a: pl.Tile[[64, 64], pl.FP32] = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            tile_b: pl.Tile[[64, 64], pl.FP32] = pl.add(tile_a, tile_a)
            result: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_b, [0, 0], output)
            return result

    program = passes.init_mem_ref()(Before)
    func = next(iter(program.functions.values()))

    memref_addrs = {}
    assert isinstance(func.body, ir.SeqStmts)
    for stmt in func.body.stmts:
        if isinstance(stmt, ir.AssignStmt):
            var_type = stmt.var.type
            if isinstance(var_type, ir.TileType) and var_type.memref is not None:
                memref = var_type.memref
                if isinstance(memref.byte_offset_, ir.ConstInt):
                    memref_addrs[stmt.var.name_hint] = memref.byte_offset_.value

    assert len(memref_addrs) > 0, "Should have MemRef addresses after init_mem_ref"
    for var_name, addr in memref_addrs.items():
        assert addr == 0, (
            f"MemRef byte_offset for '{var_name}' should be 0 before AllocateMemoryAddr, got {addr}"
        )


def test_allocated_memory_addr_verifier_via_pipeline():
    """Test that the AllocatedMemoryAddr property is verified through the PassPipeline.

    Uses VerificationInstrument in AFTER mode to confirm that add_alloc
    correctly produces the AllocatedMemoryAddr property.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            tile_a: pl.Tile[[64, 64], pl.FP32] = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            tile_b: pl.Tile[[64, 64], pl.FP32] = pl.add(tile_a, tile_a)
            result: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_b, [0, 0], output)
            return result

    pipeline = passes.PassPipeline()
    pipeline.add_pass(passes.init_mem_ref())
    pipeline.add_pass(passes.allocate_memory_addr())

    with passes.PassContext([passes.VerificationInstrument(passes.VerificationMode.AFTER)]):
        result = pipeline.run(Before)
        assert result is not None


def test_allocated_memory_addr_verifier_errors_when_vec_exceeds_safe_cap():
    """A Vec footprint above the safe UB cap must be rejected (pto-isa#170).

    The 910 Vec UB physical size is 192KB, but only ~184KB is usable: PTO-ISA
    reserves the top ~8KB and silently corrupts any tile placed there (pto-isa#170).
    soc.cpp therefore caps the *safe* Vec UB at 184KB (188416 bytes), so the
    AllocatedMemoryAddr verifier (which compares the Vec high-water against
    backend.get_mem_size(Vec)) raises when usage exceeds the safe cap.

    A single 64x752 FP32 tile is 192512 bytes: above the 184KB safe cap but below
    the 192KB physical size. Under the old 192KB limit it passed; it must now error.
    Regression guard so the cap is not silently raised back to 192KB without also
    restoring the physical size in soc.cpp.
    """
    # 64 * 752 * 4 = 192512 bytes; 184KB = 188416, 192KB = 196608.
    assert 184 * 1024 < 64 * 752 * 4 < 192 * 1024

    was_configured = is_backend_configured()
    prior_type = get_backend_type() if was_configured else None
    if was_configured:
        reset_for_testing()
    try:
        set_backend_type(BackendType.Ascend910)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                input_a: pl.Tensor[[64, 752], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 752], pl.FP32]],
            ) -> pl.Tensor[[64, 752], pl.FP32]:
                # One live Vec tile of 192512 bytes -> Vec high-water exceeds the
                # 184KB safe cap (but not the 192KB physical size).
                tile_a: pl.Tile[[64, 752], pl.FP32] = pl.load(
                    input_a, [0, 0], [64, 752], target_memory=pl.Mem.Vec
                )
                result: pl.Tensor[[64, 752], pl.FP32] = pl.store(tile_a, [0, 0], output)
                return result

        program = passes.init_mem_ref()(Before)
        pipeline = passes.PassPipeline()
        pipeline.add_pass(passes.allocate_memory_addr())
        with passes.PassContext([passes.VerificationInstrument(passes.VerificationMode.AFTER)]):
            with pytest.raises(
                (pypto.Error, ValueError), match=r"Vec buffer usage .* exceeds platform limit"
            ):
                pipeline.run(program)
    finally:
        reset_for_testing()
        if prior_type is not None:
            set_backend_type(prior_type)


def _ring_program(depth: int, with_exp: bool) -> ir.Program:
    # One full C2V slot and the optional exp result each occupy 128 * 128 * 4 bytes.
    result = "pl.exp(z_vec)" if with_exp else "z_vec"
    return parse_program(
        "@pl.program\nclass Ring:\n"
        "    @pl.function(type=pl.FunctionType.InCore)\n"
        "    def main(self, a: pl.Tensor[[128, 128], pl.BF16], b: pl.Tensor[[128, 128], pl.BF16], "
        "out: pl.Out[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:\n"
        f"        pl.func_attr({{'slot_num': 16, 'local_slot_num': {depth}}})\n"
        "        a_mat = pl.load(a, [0, 0], [128, 128], target_memory=pl.Mem.Mat)\n"
        "        b_mat = pl.load(b, [0, 0], [128, 128], target_memory=pl.Mem.Mat)\n"
        "        lhs = pl.move(a_mat, target_memory=pl.Mem.Left)\n"
        "        rhs = pl.move(b_mat, target_memory=pl.Mem.Right)\n"
        "        z = pl.matmul(lhs, rhs)\n"
        "        z_vec = pl.move(z, target_memory=pl.Mem.Vec, "
        "blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.none_box)\n"
        f"        result = {result}\n"
        "        out = pl.store(result, [0, 0], out)\n"
        "        return out\n"
    )


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("buffer_ir", [False, True])
@pytest.mark.parametrize(("depth", "with_exp"), [(1, True), (2, False), (2, True), (4, False), (4, True)])
def test_ring_capacity_default_pipeline(ascend_backend, planner, buffer_ir, depth, with_exp):
    """Reserve-only and reserve-plus-tile paths must agree on the local depth."""
    program = _ring_program(depth, with_exp)
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=buffer_ir):
        manager = PassManager.get_strategy(OptimizationStrategy.Default)
        if depth + with_exp <= 2:
            assert manager.run_passes(program) is not None
            return
        if planner == passes.MemoryPlanner.DSA_RP:
            with pytest.raises(ValueError, match="within the Vec capacity") as exc:
                manager.run_passes(program)
            if depth == 4:
                assert f"{depth * 65536} bytes of that space are reserved" in str(exc.value)
                assert "local_slot_num" in str(exc.value)
            return
        used = (depth + int(with_exp)) * 65536
        with pytest.raises(ValueError, match=rf"Vec buffer usage \({used} bytes\).*188416 bytes") as exc:
            manager.run_passes(program)
        assert f"{depth * 65536} bytes of that space are reserved" in str(exc.value)
        assert "local_slot_num" in str(exc.value)


def _reserve_only(core: str, base: int, size: int) -> ir.Program:
    return parse_program(
        "@pl.program\nclass Scratch:\n"
        f"    @pl.function(type=pl.FunctionType.{core})\n"
        "    def main(self):\n"
        "        first = pl.reserve_buffer(name='first', size=1, base=0)\n"
        f"        last = pl.reserve_buffer(name='last', size={size}, base={base})\n"
    )


def _addressed_reserve_only(core: str, space: str, base: int, size: int) -> ir.Program:
    return parse_program(
        "@pl.program\nclass Scratch:\n"
        f"    @pl.function(type=pl.FunctionType.{core})\n"
        "    def main(self):\n"
        f"        first: pl.Ptr = pl.tile.alloc(\n"
        f"            pl.Mem.{space}, 1, pinned=True, shared_id='first', fixed_base=0, addr=0\n"
        "        )\n"
        f"        last: pl.Ptr = pl.tile.alloc(\n"
        f"            pl.Mem.{space}, {size}, pinned=True, shared_id='last',\n"
        f"            fixed_base={base}, addr={base},\n"
        "        )\n"
    )


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize(("core", "space", "limit"), [("AIC", "Mat", 524288), ("AIV", "Vec", 188416)])
def test_reserve_only_capacity(ascend_backend, planner, core, space, limit):
    """The aligned maximum end includes the gap and can equal the space limit."""
    fits = passes.init_mem_ref()(_reserve_only(core, limit - 32, 1))
    overflow = passes.init_mem_ref()(_reserve_only(core, limit, 1))
    with passes.PassContext([], memory_planner=planner):
        allocated_fits = passes.allocate_memory_addr()(fits)
        assert allocated_fits is not None
        with pytest.raises(ValueError, match=rf"{space} buffer usage \({limit + 32} bytes\)") as exc:
            passes.allocate_memory_addr()(overflow)
        assert "cross_core_slot" not in str(exc.value)

    properties = passes.IRPropertySet()
    properties.insert(passes.IRProperty.AllocatedMemoryAddr)
    assert not passes.PropertyVerifierRegistry.verify(properties, allocated_fits)
    addressed_overflow = _addressed_reserve_only(core, space, limit, 1)
    diagnostics = passes.PropertyVerifierRegistry.verify(properties, addressed_overflow)
    assert len(diagnostics) == 1
    assert f"{space} buffer usage ({limit + 32} bytes)" in diagnostics[0].message
    assert "bytes of that space are reserved" in diagnostics[0].message


def test_reserve_only_capacity_without_backend():
    """An unknown capacity must not impose the Ascend910 limit."""
    prior = get_backend_type() if is_backend_configured() else None
    reset_for_testing()
    try:
        program = passes.init_mem_ref()(_reserve_only("AIV", 262144, 32))
        allocated = passes.allocate_memory_addr()(program)
        assert allocated is not None
        properties = passes.IRPropertySet()
        properties.insert(passes.IRProperty.AllocatedMemoryAddr)
        assert not passes.PropertyVerifierRegistry.verify(properties, allocated)
    finally:
        if prior is not None:
            set_backend_type(prior)


@pytest.mark.parametrize(("reserved", "tile_addr", "used"), [(188416, 188416, 192512), (258048, 0, 262144)])
def test_verifier_combines_reserved_and_addressed_high_water(ascend_backend, reserved, tile_addr, used):
    """The verifier reports the larger end once, even if both ends overflow."""
    reserve_base = 0 if tile_addr > 0 else 4096
    Addressed = parse_program(f"""
@pl.program
class Addressed:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, a: pl.Tensor[[32, 32], pl.FP32]):
        _prefix: pl.Ptr = pl.tile.alloc(
            pl.Mem.Vec, {reserved}, pinned=True, shared_id="scratch",
            fixed_base={reserve_base}, addr={reserve_base},
        )
        buf: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 4096)
        _tile: pl.Tile[[32, 32], pl.FP32, pl.MemRef(buf, {tile_addr}, 4096), pl.Mem.Vec] = pl.tile.load(
            a, [0, 0], [32, 32], [32, 32], target_memory=pl.Mem.Vec
        )
""")

    properties = passes.IRPropertySet()
    properties.insert(passes.IRProperty.AllocatedMemoryAddr)
    diagnostics = passes.PropertyVerifierRegistry.verify(properties, Addressed)
    assert len(diagnostics) == 1
    assert f"Vec buffer usage ({used} bytes)" in diagnostics[0].message
    assert f"{reserved} bytes of that space are reserved" in diagnostics[0].message


def _overflowing_mat_program(buffer_name, size=524288):
    """AIC function reserving at least 512 KiB plus one 8192-byte Mat tile above it.

    Named ``kernel_aic`` on purpose: ExpandMixedKernel names the cube half
    ``<mixed kernel>_aic`` and BuildAutomaticPipeSetup names its ring
    ``<mixed kernel>::pipe_0_v2c``, so only that pairing is the real pipe ring.

    The single L1 tile is consumed the only way L1 can be drained — moved into
    L0A/L0B and multiplied, then stored out of L0C. (``tile.store`` reads Vec or
    Acc; there is no L1 -> GM path, so the older "store the Mat tile" spelling
    described a kernel with no hardware form.) L0A/L0B/L0C are separate spaces,
    so the Mat high-water is still exactly reserve + one tile.
    """
    return parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel_aic(
        self,
        input_a: pl.Tensor[[64, 64], pl.BF16],
        out_0: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
    ) -> pl.Tensor[[64, 64], pl.FP32]:
        _: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, {size}, pinned=True, shared_id={buffer_name!r})
        tile_a: pl.Tile[[64, 64], pl.BF16] = pl.load(
            input_a, [0, 0], [64, 64], target_memory=pl.MemorySpace.Mat
        )
        lhs: pl.Tile[[64, 64], pl.BF16, pl.Mem.Left] = pl.tile.move(
            tile_a, target_memory=pl.MemorySpace.Left
        )
        rhs: pl.Tile[[64, 64], pl.BF16, pl.Mem.Right] = pl.tile.move(
            tile_a, target_memory=pl.MemorySpace.Right
        )
        acc: pl.Tile[[64, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lhs, rhs)
        result: pl.Tensor[[64, 64], pl.FP32] = pl.store(acc, [0, 0], out_0)
        return result
""")


def _overflow_message(program):
    """Run init_mem_ref + allocate_memory_addr and return the capacity diagnostic.

    A reserve-buffer overflow is caught by the PyPTO planner's in-pass
    ``CHECK`` (it owns the only exact footprint), which raises ``pypto::ValueError``
    -> a builtin ``ValueError``. That is a different exception type from the
    ``AllocatedMemoryAddr`` verifier's ``pypto.Error`` used by the tile-only
    overflow test above — the two checks report the same condition through
    different mechanisms, so each test asserts the type its own path raises.
    """
    program = passes.init_mem_ref()(program)
    pipeline = passes.PassPipeline()
    pipeline.add_pass(passes.allocate_memory_addr())
    with passes.PassContext([passes.VerificationInstrument(passes.VerificationMode.AFTER)]):
        with pytest.raises(ValueError) as exc:
            pipeline.run(program)
    return str(exc.value)


@pytest.mark.parametrize("reserved", [524288, 1048576])
def test_overflow_diagnostic_attributes_the_cross_core_pipe_ring(ascend_backend, reserved):
    """An overflow dominated by a cross-core pipe ring tile.alloc must SAY so.

    For the automatic cross-core pipe ring (named by BuildPipeBufferName) the
    diagnostic must also name pl.cross_core_slot, the knob that actually shrinks
    those bytes.
    """
    message = _overflow_message(_overflowing_mat_program("kernel::pipe_0_v2c", reserved))
    # Even a reservation that overflows on its own must include the private tile in the total.
    assert f"Mat buffer usage ({reserved + 8192} bytes) exceeds platform limit (524288 bytes)" in message
    assert f"{reserved} bytes of that space are reserved" in message
    assert "cross-core pipe ring" in message
    assert "pl.cross_core_slot(slot_num=N)" in message


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_reservation_without_tiles_checks_vec_capacity(ascend_backend, planner):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel_aiv(self):
            _ = pl.reserve_buffer(name="scratch", size=4096, base=188416)

    with passes.PassContext([], memory_planner=planner):
        with pytest.raises(ValueError, match=r"Vec buffer usage \(192512 bytes\) exceeds platform limit"):
            passes.allocate_memory_addr()(passes.init_mem_ref()(Before))


def test_overflow_diagnostic_omits_ring_knob_for_a_hand_authored_buffer(ascend_backend):
    """A reserve_buffer that is NOT the automatic pipe ring still gets its bytes
    attributed, but must not be pointed at pl.cross_core_slot — that knob cannot
    shrink a buffer the author sized themselves.
    """
    message = _overflow_message(_overflowing_mat_program("my_scratch_buffer"))
    assert "524288 bytes of that space are reserved" in message
    assert "cross-core pipe ring" not in message
    assert "cross_core_slot" not in message


def test_overflow_diagnostic_omits_ring_knob_on_a_pipe_name_collision(ascend_backend):
    """A hand-authored buffer whose suffix resembles the pipe ring must not trigger
    the cross_core_slot knob when the kernel prefix does not match BuildPipeBufferName.
    """
    message = _overflow_message(_overflowing_mat_program("scratch::pipe_0_v2c"))
    assert "524288 bytes of that space are reserved" in message
    assert "cross-core pipe ring" not in message
    assert "cross_core_slot" not in message


def test_overflow_diagnostic_omits_ring_note_for_an_unrelated_space(ascend_backend):
    """The attribution is scoped to the space that actually pays for the buffer.

    An AIC reserve_buffer reserves Mat only, so a Vec overflow in the same
    function must NOT be blamed on it — otherwise the hint would send an author
    to a knob that cannot move the number they were shown.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def kernel_aic(
            self,
            input_a: pl.Tensor[[64, 752], pl.FP32],
            out_0: pl.Out[pl.Tensor[[64, 752], pl.FP32]],
        ) -> pl.Tensor[[64, 752], pl.FP32]:
            # Small Mat ring; the overflow is in Vec (192512 > 188416).
            _: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 4096, pinned=True, shared_id="kernel::pipe_0_v2c")
            tile_a: pl.Tile[[64, 752], pl.FP32] = pl.load(
                input_a, [0, 0], [64, 752], target_memory=pl.Mem.Vec
            )
            result: pl.Tensor[[64, 752], pl.FP32] = pl.store(tile_a, [0, 0], out_0)
            return result

    message = _overflow_message(Before)
    assert re.search(r"Vec buffer usage .* exceeds platform limit", message)
    assert "bytes of that space are reserved" not in message


def test_dsa_rp_fallback_capacity_includes_mx_alignment_after_reservation():
    """Both MX operands must fit after rounding the 512-byte prefix up to 1024 bytes."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            lhs: pl.Tensor[[16, 64], pl.FP8E4M3FN],
            rhs: pl.Tensor[[64, 32], pl.FP8E4M3FN],
            sa: pl.Tile[[16, 2], pl.FP8E8M0, pl.Mem.LeftScale],
            sb: pl.Tile[[2, 32], pl.FP8E8M0, pl.Mem.RightScale],
        ):
            _prefix = pl.reserve_buffer(name="prefix", size=512, base=0)
            a = pl.load(lhs, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
            b = pl.load(rhs, [0, 0], [64, 32], target_memory=pl.Mem.Mat)
            _result = pl.tile.matmul_mx(a, sa, b, sb)

    prior_type = get_backend_type() if is_backend_configured() else None
    reset_for_testing()
    try:
        with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP):
            after = passes.allocate_memory_addr()(passes.init_mem_ref()(Before))
    finally:
        reset_for_testing()
        if prior_type is not None:
            set_backend_type(prior_type)

    memrefs = _tile_memrefs_by_name(after)
    a, b = memrefs["a"], memrefs["b"]
    assert isinstance(a.byte_offset_, ir.ConstInt)
    assert isinstance(b.byte_offset_, ir.ConstInt)
    start_a, start_b = a.byte_offset_.value, b.byte_offset_.value
    assert all(offset >= 512 and offset % 1024 == 0 for offset in (start_a, start_b))
    assert start_a + a.size_ <= start_b or start_b + b.size_ <= start_a


def test_allocate_memory_addr_uses_default_policy_without_backend():
    """Test that AllocateMemoryAddr falls back to DefaultMemoryAllocatorPolicy when no backend is configured.

    Without a backend, the pass should still produce correct 32-byte aligned
    addresses using the default policy (skip DDR, sort by id, 32-byte alignment).
    """
    was_configured = is_backend_configured()
    if was_configured:
        reset_for_testing()
    try:
        assert not is_backend_configured(), "Backend must not be configured for this test"

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                tile_a: pl.Tile[[64, 64], pl.FP32] = pl.load(
                    input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                tile_b: pl.Tile[[64, 64], pl.FP32] = pl.add(tile_a, tile_a)
                tile_c: pl.Tile[[64, 64], pl.FP32] = pl.add(tile_b, tile_b)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_c, [0, 0], output)
                return result

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_4: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_a,
                    [0, 0],
                    [64, 64],
                    [64, 64],
                    target_memory=pl.Mem.Vec,
                )
                tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 16384, 16384), pl.Mem.Vec] = (
                    pl.tile.add(tile_a, tile_a)
                )
                tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_4, 32768, 16384), pl.Mem.Vec] = (
                    pl.tile.add(tile_b, tile_b)
                )
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    tile_c, [0, 0], output
                )
                return result

        After = passes.init_mem_ref()(Before)
        After = passes.allocate_memory_addr()(After)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))
    finally:
        if was_configured:
            reset_for_testing()


def test_allocate_memory_addr_preserves_sibling_slice_offsets():
    """Sibling slice/reshape views keep distinct per-view addresses (base + slice offset).

    Regression for issue #1510. All views share one ``base_`` Ptr (the root
    ``mem_vec_3`` alloc), so they form a single base_ group co-located in one slot
    (pass src lines 300-307). The slot base is ``current_addr = 0`` (no reserve),
    and each member keeps its own relative offset: ``new_addr = slot_base + member
    offset`` (pass src lines 339-365, doc line 58-60). InitMemRef already recorded
    each view's relative offset (root/row-0 at 0, row-1 at 1*16*4 = 64 bytes), so:

      tile_a, s0, c0 -> 0   (root and row-0 views sit at the slot base)
      s1, c1         -> 64  (row-1 views carry the slice offset; must NOT collapse
                             onto base 0 — the #1510 bug a reshape-of-slice chain
                             would otherwise alias to row 0)

    Because slot_base is 0, the post-pass offsets equal the pre-pass relative
    offsets: the pass is a no-op on offsets here, which is exactly the invariant.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            input_a: pl.Tensor[[8, 16], pl.FP32],
            out0: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            out1: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
        ) -> tuple[pl.Tensor[[16, 1], pl.FP32], pl.Tensor[[16, 1], pl.FP32]]:
            tile_a: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                input_a, [0, 0], [8, 16], target_memory=pl.Mem.Vec
            )
            # Two sibling slices at rows 0 and 1, each reshaped to a column vector.
            s0: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.slice(tile_a, [1, 16], [0, 0])
            s1: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.slice(tile_a, [1, 16], [1, 0])
            c0: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(s0, [16, 1])
            c1: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(s1, [16, 1])
            r0: pl.Tensor[[16, 1], pl.FP32] = pl.store(c0, [0, 0], out0)
            _r1: pl.Tensor[[16, 1], pl.FP32] = pl.store(c1, [0, 0], out1)
            return r0, _r1

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            input_a: pl.Tensor[[8, 16], pl.FP32, pl.MemRef("mem_ddr_0", 0, 512)],
            out0: pl.Out[pl.Tensor[[16, 1], pl.FP32, pl.MemRef("mem_ddr_1", 0, 64)]],
            out1: pl.Out[pl.Tensor[[16, 1], pl.FP32, pl.MemRef("mem_ddr_2", 0, 64)]],
        ) -> tuple[pl.Tensor[[16, 1], pl.FP32], pl.Tensor[[16, 1], pl.FP32]]:
            mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 512)
            # Root sits at the slot base 0, sized to the full 512-byte alloc.
            tile_a: pl.Tile[[8, 16], pl.FP32, pl.MemRef(mem_vec_3, 0, 512), pl.Mem.Vec] = pl.tile.load(
                input_a, [0, 0], [8, 16], [8, 16], target_memory=pl.Mem.Vec
            )
            # Row-0 slice + its reshape land on the slot base (offset 0).
            s0: pl.Tile[[1, 16], pl.FP32, pl.MemRef(mem_vec_3, 0, 64), pl.Mem.Vec] = pl.tile.slice(
                tile_a, [1, 16], [0, 0]
            )
            # Row-1 slice + its reshape carry the +64 byte slice offset.
            s1: pl.Tile[[1, 16], pl.FP32, pl.MemRef(mem_vec_3, 64, 64), pl.Mem.Vec] = pl.tile.slice(
                tile_a, [1, 16], [1, 0]
            )
            c0: pl.Tile[[16, 1], pl.FP32, pl.MemRef(mem_vec_3, 0, 64), pl.Mem.Vec] = pl.tile.reshape(
                s0, [16, 1]
            )
            c1: pl.Tile[[16, 1], pl.FP32, pl.MemRef(mem_vec_3, 64, 64), pl.Mem.Vec] = pl.tile.reshape(
                s1, [16, 1]
            )
            r0: pl.Tensor[[16, 1], pl.FP32, pl.MemRef("mem_ddr_1", 0, 64)] = pl.tile.store(c0, [0, 0], out0)
            _r1: pl.Tensor[[16, 1], pl.FP32, pl.MemRef("mem_ddr_2", 0, 64)] = pl.tile.store(c1, [0, 0], out1)
            return r0, _r1

    After = passes.init_mem_ref()(Before)
    After = passes.allocate_memory_addr()(After)
    ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))


def _tile_memrefs_by_name(program: ir.Program) -> dict[str, ir.MemRef]:
    """Map each tile definition in the program's first function to its MemRef."""
    result: dict[str, ir.MemRef] = {}

    class _Collector(ir.IRVisitor):
        def visit_assign_stmt(self, stmt):  # type: ignore[override]
            if isinstance(stmt.var.type, ir.TileType) and stmt.var.type.memref is not None:
                result[stmt.var.name_hint] = stmt.var.type.memref
            super().visit_assign_stmt(stmt)

    _Collector().visit_stmt(next(iter(program.functions.values())).body)
    return result


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize(
    ("forward_seed", "read_carry"),
    [
        pytest.param(False, True, id="branch_local_live_carry"),
        pytest.param(True, True, id="forwarded_seed_live_carry"),
        pytest.param(True, False, id="forwarded_seed_dead_carry"),
    ],
)
def test_allocate_memory_addr_keeps_phi_storage_live_through_loop_chain(planner, forward_seed, read_carry):
    """A post-loop read keeps the branch result's physical allocation live."""
    first = "seed" if forward_seed else "then_tile"
    second = "seed" if forward_seed else "else_tile"
    seed = "        seed = pl.tile.full([8, 16], dtype=pl.FP32, value=1.0)\n" if forward_seed else ""
    then_def = (
        "" if forward_seed else "            then_tile = pl.tile.full([8, 16], dtype=pl.FP32, value=1.0)\n"
    )
    else_def = (
        "" if forward_seed else "            else_tile = pl.tile.full([8, 16], dtype=pl.FP32, value=2.0)\n"
    )
    operand = "carried" if read_carry else "scratch"
    before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(
        self, trips: pl.Scalar[pl.INDEX], out: pl.Out[pl.Tensor[[8, 16], pl.FP32]],
    ) -> pl.Tensor[[8, 16], pl.FP32]:
{seed}        if trips < 2:
{then_def}            selected = pl.yield_({first})
        else:
{else_def}            selected = pl.yield_({second})
        for _i, (outer,) in pl.range(trips, init_values=(selected,)):
            for _j, (inner,) in pl.range(trips, init_values=(outer,)):
                nested = pl.yield_(inner)
            first_result = pl.yield_(nested)
        for carry, step in pl.while_(init_values=(first_result, 0)):
            pl.cond(step < trips)
            carried, _steps = pl.yield_(carry, step + 1)
        scratch = pl.tile.full([8, 16], dtype=pl.FP32, value=9.0)
        result = pl.tile.add({operand}, scratch)
        return pl.tile.store(result, [0, 0], out)
""")

    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
        prepared = passes.materialize_semantic_aliases()(passes.init_mem_ref()(before))
        if planner == passes.MemoryPlanner.PYPTO:
            prepared = passes.memory_reuse()(prepared)
        after = passes.allocate_memory_addr()(prepared)

    memrefs = _tile_memrefs_by_name(after)
    owner, scratch = memrefs[first], memrefs["scratch"]
    assert isinstance(owner.byte_offset_, ir.ConstInt)
    assert isinstance(scratch.byte_offset_, ir.ConstInt)
    owner_start, scratch_start = owner.byte_offset_.value, scratch.byte_offset_.value
    overlaps = owner_start < scratch_start + scratch.size_ and scratch_start < owner_start + owner.size_
    # The dead control's single owner remains available for ordinary reuse.
    assert overlaps == (not read_carry), after.as_python()


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_allocate_memory_addr_keeps_carried_phi_live_across_consumer_loop_backedge(planner):
    """Scratch after the current row read must preserve the next iteration's source."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            trips: pl.Scalar[pl.INDEX],
            out: pl.Out[pl.Tensor[[8, 16], pl.FP32]],
        ) -> pl.Tensor[[8, 16], pl.FP32]:
            if trips < 2:
                then_tile = pl.tile.full([8, 16], dtype=pl.FP32, value=1.0)
                selected = pl.yield_(then_tile)
            else:
                else_tile = pl.tile.full([8, 16], dtype=pl.FP32, value=2.0)
                selected = pl.yield_(else_tile)
            for _i, (first,) in pl.range(trips, init_values=(selected,)):
                first_result = pl.yield_(first)
            for _j, (second,) in pl.range(trips, init_values=(first_result,)):
                carried = pl.yield_(second)
            for _k in pl.range(trips):
                row = pl.tile.slice(carried, [1, 16], [0, 0])
                observed = pl.tile.recip(row)
                _row_out = pl.tile.store(observed, [0, 0], out)
                scratch = pl.tile.full([8, 16], dtype=pl.FP32, value=9.0)
                _scratch_out = pl.tile.store(scratch, [0, 0], out)
            return out

    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
        prepared = passes.materialize_semantic_aliases()(passes.init_mem_ref()(Before))
        if planner == passes.MemoryPlanner.PYPTO:
            prepared = passes.memory_reuse()(prepared)
        after = passes.allocate_memory_addr()(prepared)

    memrefs = _tile_memrefs_by_name(after)
    owner, scratch = memrefs["then_tile"], memrefs["scratch"]
    assert isinstance(owner.byte_offset_, ir.ConstInt)
    assert isinstance(scratch.byte_offset_, ir.ConstInt)
    assert (
        owner.byte_offset_.value + owner.size_ <= scratch.byte_offset_.value
        or scratch.byte_offset_.value + scratch.size_ <= owner.byte_offset_.value
    ), after.as_python()


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_while_condition_keeps_forwarded_tile_live_across_scratch_write(planner):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self, trips: pl.Scalar[pl.INDEX], out: pl.Out[pl.Tensor[[8, 16], pl.INT32]]
        ) -> pl.Tensor[[8, 16], pl.INT32]:
            if trips < 2:
                first = pl.tile.full([8, 16], dtype=pl.INT32, value=1)
                selected = pl.yield_(first)
            else:
                second = pl.tile.full([8, 16], dtype=pl.INT32, value=2)
                selected = pl.yield_(second)
            for _i, (carry,) in pl.range(trips, init_values=(selected,)):
                forwarded = pl.yield_(carry)
            for (step,) in pl.while_(init_values=(0,)):
                pl.cond(step < pl.tile.read(forwarded, [0, 0]))
                scratch = pl.tile.full([8, 16], dtype=pl.INT32, value=9)
                _out = pl.tile.store(scratch, [0, 0], out)
                _steps = pl.yield_(step + 1)
            return out

    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
        prepared = passes.materialize_semantic_aliases()(passes.init_mem_ref()(Before))
        if planner == passes.MemoryPlanner.PYPTO:
            prepared = passes.memory_reuse()(prepared)
        after = passes.allocate_memory_addr()(prepared)

    memrefs = _tile_memrefs_by_name(after)
    owner, scratch = memrefs["first"], memrefs["scratch"]
    assert isinstance(owner.byte_offset_, ir.ConstInt) and isinstance(scratch.byte_offset_, ir.ConstInt)
    assert (
        owner.byte_offset_.value + owner.size_ <= scratch.byte_offset_.value
        or scratch.byte_offset_.value + scratch.size_ <= owner.byte_offset_.value
    ), after.as_python()


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_allocate_memory_addr_keeps_symbolic_view_offset(planner):
    """A slice view at a runtime row is placed at ``base + offset``, on every planner.

    The view's offset ``row * 16 * 4`` cannot fold, so the address stays an
    expression. It must not collapse onto the buffer base: ``c`` reshapes the slice,
    and codegen addresses a reshape only through its own ``pto.alloc_tile addr``, so a
    dropped offset makes ``c`` read row 0 whatever ``row`` is.

    Checked on the MemRefs directly: ``assert_structural_equal`` binds a MemRef as a
    Var and does not compare its offset.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            input_a: pl.Tensor[[8, 16], pl.FP32],
            row: pl.Scalar[pl.INDEX],
            out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
        ) -> pl.Tensor[[16, 1], pl.FP32]:
            tile_a: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                input_a, [0, 0], [8, 16], target_memory=pl.Mem.Vec
            )
            s: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.slice(tile_a, [1, 16], [row, 0])
            c: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(s, [16, 1])
            r: pl.Tensor[[16, 1], pl.FP32] = pl.store(c, [0, 0], out)
            return r

    initialized = passes.init_mem_ref()(Before)
    relative = _tile_memrefs_by_name(initialized)
    with passes.PassContext([], memory_planner=planner):
        placed = _tile_memrefs_by_name(
            passes.allocate_memory_addr()(passes.materialize_semantic_aliases()(initialized))
        )

    base = placed["tile_a"].byte_offset_
    assert isinstance(base, ir.ConstInt)
    for view in ("s", "c"):
        assert not isinstance(relative[view].byte_offset_, ir.ConstInt)
        displacement = Analyzer().simplify(
            ir.Sub(placed[view].byte_offset_, relative[view].byte_offset_, DataType.INDEX, ir.Span.unknown())
        )
        assert isinstance(displacement, ir.ConstInt), (
            f"'{view}' lost its row offset: placed at {placed[view].byte_offset_}"
        )
        assert displacement.value == base.value


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_allocate_memory_addr_folds_constant_scalar_view_offset(planner):
    """A slice view whose row is a scalar bound to a constant gets a constant address.

    InitMemRef normalizes ``r0 = 1`` before creating the slice's MemRef, so both
    the slice and its reshape already carry relative offset 64. Address assignment
    must retain that displacement when adding the allocation base on either planner.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            input_a: pl.Tensor[[8, 16], pl.FP32],
            out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
        ) -> pl.Tensor[[16, 1], pl.FP32]:
            tile_a: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                input_a, [0, 0], [8, 16], target_memory=pl.Mem.Vec
            )
            r0: pl.Scalar[pl.INDEX] = 1
            s: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.slice(tile_a, [1, 16], [r0, 0])
            c: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(s, [16, 1])
            r: pl.Tensor[[16, 1], pl.FP32] = pl.store(c, [0, 0], out)
            return r

    initialized = passes.init_mem_ref()(Before)
    relative = _tile_memrefs_by_name(initialized)
    for view in ("s", "c"):
        offset = relative[view].byte_offset_
        assert isinstance(offset, ir.ConstInt)
        assert offset.value == 16 * 4
    with passes.PassContext([], memory_planner=planner):
        placed = _tile_memrefs_by_name(
            passes.allocate_memory_addr()(passes.materialize_semantic_aliases()(initialized))
        )

    base = placed["tile_a"].byte_offset_
    assert isinstance(base, ir.ConstInt)
    for view in ("s", "c"):
        address = placed[view].byte_offset_
        assert isinstance(address, ir.ConstInt), f"'{view}' kept a symbolic address: {address}"
        assert address.value == base.value + 16 * 4


def test_allocate_memory_addr_resolves_aic_reserve_buffer_in_mat_space():
    """AIC reserve_buffer reserves the Mat space (not Vec) before Mat tile allocation.

    GetReserveBufferMemorySpace maps AIC -> MemorySpace::Mat (pass src lines 62-64),
    whereas AIV/InCore map to Vec. So an AUTO reserve_buffer of 4096 bytes consumes
    the low Mat window: reserved_end[Mat] = align32(0 + 4096) = 4096 (pass src
    lines 133-155). The Mat tile then starts at current_addr = reserved_end = 4096
    (pass src lines 309-313), and the buffer's base kwarg is rewritten 0 (lines
    230-247). This is the Mat-space dual of the AIV/Vec reserve test above.

    The L1 tile is drained through the cube (L1 -> L0A/L0B -> MAD -> L0C -> GM),
    which is the only way off L1: ``tile.store`` reads Vec or Acc, so storing the
    Mat tile directly described a kernel with no hardware form. Those extra
    buffers live in other spaces and so leave the Mat window untouched.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.BF16],
            out_0: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            _ = pl.reserve_buffer(name="aic_slot_buffer", size=4096)
            tile_a: pl.Tile[[64, 64], pl.BF16] = pl.load(
                input_a, [0, 0], [64, 64], target_memory=pl.MemorySpace.Mat
            )
            lhs: pl.Tile[[64, 64], pl.BF16, pl.Mem.Left] = pl.tile.move(
                tile_a, target_memory=pl.MemorySpace.Left
            )
            rhs: pl.Tile[[64, 64], pl.BF16, pl.Mem.Right] = pl.tile.move(
                tile_a, target_memory=pl.MemorySpace.Right
            )
            acc: pl.Tile[[64, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lhs, rhs)
            result: pl.Tensor[[64, 64], pl.FP32] = pl.store(acc, [0, 0], out_0)
            return result

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.BF16, pl.MemRef("mem_ddr_0", 0, 8192)],
            out_0: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            mem_mat_2: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 8192)
            mem_left_3: pl.Ptr = pl.tile.alloc(pl.Mem.Left, 8192)
            mem_right_4: pl.Ptr = pl.tile.alloc(pl.Mem.Right, 8192)
            mem_acc_5: pl.Ptr = pl.tile.alloc(pl.Mem.Acc, 16384)
            _: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 4096, pinned=True, shared_id="aic_slot_buffer", addr=0)
            # Mat tile is pushed past the 4096-byte reserved Mat window.
            tile_a: pl.Tile[[64, 64], pl.BF16, pl.MemRef(mem_mat_2, 4096, 8192), pl.Mem.Mat] = pl.tile.load(
                input_a, [0, 0], [64, 64], [64, 64], target_memory=pl.Mem.Mat
            )
            # The other spaces have no reserved window, so these all start at 0.
            lhs: pl.Tile[[64, 64], pl.BF16, pl.MemRef(mem_left_3, 0, 8192), pl.Mem.Left] = pl.tile.move(
                tile_a, target_memory=pl.Mem.Left
            )
            rhs: pl.Tile[[64, 64], pl.BF16, pl.MemRef(mem_right_4, 0, 8192), pl.Mem.Right] = pl.tile.move(
                tile_a, target_memory=pl.Mem.Right
            )
            acc: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_acc_5, 0, 16384), pl.Mem.Acc] = pl.tile.matmul(
                lhs, rhs
            )
            result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                acc, [0, 0], out_0
            )
            return result

    After = passes.init_mem_ref()(Before)
    After = passes.allocate_memory_addr()(After)
    ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))


def test_allocate_memory_addr_honors_explicit_reserve_buffer_base():
    """Explicit reserve_buffer base= maps to fixed_base/addr; tiles exceeding [0, base) pack above."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            _ = pl.reserve_buffer(name="explicit_slot_buffer", size=4096, base=8192)
            tile_a: pl.Tile[[64, 64], pl.FP32] = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            tile_b: pl.Tile[[64, 64], pl.FP32] = pl.add(tile_a, tile_a)
            result: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_b, [0, 0], output)
            return result

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
            mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
            _: pl.Ptr = pl.tile.alloc(
                pl.Mem.Vec,
                4096,
                pinned=True,
                shared_id="explicit_slot_buffer",
                fixed_base=8192,
                addr=8192,
            )
            # Reserved [8192, 12288); 16384-byte tiles exceed [0, 8192) and pack at 12288 / 28672.
            tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 12288, 16384), pl.Mem.Vec] = pl.tile.load(
                input_a, [0, 0], [64, 64], [64, 64], target_memory=pl.Mem.Vec
            )
            tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 28672, 16384), pl.Mem.Vec] = pl.tile.add(
                tile_a, tile_a
            )
            result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                tile_b, [0, 0], output
            )
            return result

    After = passes.init_mem_ref()(Before)
    After = passes.allocate_memory_addr()(After)
    ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))


def test_allocate_memory_addr_skips_non_incore_function():
    """Non-InCore functions (Spmd/Group/Orchestration/Opaque) are returned unchanged.

    TransformAllocateMemoryAddr early-returns for any function where
    !IsInCoreType(func_type_) (pass src lines 396-398) — only InCore/AIC/AIV use
    on-chip tile buffers. An Opaque function whose tile allocs still sit at the
    InitMemRef placeholder offset (0, unallocated) must therefore come out
    byte-for-byte identical: the pass does NOT bump them to 0 / 16384 the way it
    would for an InCore function (cf. test_allocate_memory_addr_simple).

    Expected is the InitMemRef output itself: asserting the pass is a no-op
    directly encodes the skip semantics without hand-snapshotting InitMemRef.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.Opaque)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            tile_a: pl.Tile[[64, 64], pl.FP32] = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            tile_b: pl.Tile[[64, 64], pl.FP32] = pl.add(tile_a, tile_a)
            result: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_b, [0, 0], output)
            return result

    Initialized = passes.init_mem_ref()(Before)
    After = passes.allocate_memory_addr()(Initialized)
    # Pass is a no-op for the Opaque (non-InCore) function: addresses untouched.
    ir.assert_structural_equal(After, Initialized)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
