# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tests for MemoryReusePass.

Hand-written expectations normalize inferred Call result MemRefs explicitly.
Exact comparison still checks all variable storage fields and allocation alias
patterns. Roundtrip instruments compare the original IR without normalization.
DefFields always alpha-map; open references retain their identity by default.
"""

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pypto.language as pl
import pytest
from pypto import DataType, InternalError, backend, codegen, ir, passes, testing
from pypto.arith import Analyzer
from pypto.backend import BackendType, pto_backend
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.ir.op import tile
from pypto.ir.pass_manager import OptimizationStrategy, PassManager

from .storage_test_utils import without_call_memrefs

# Tile-producing reads from GM. Built through the getter so a renamed operator fails at import
# rather than silently dropping out of the membership test below.
_LOAD_LIKE_OPS = frozenset({ir.get_op("tile.load").name, ir.get_op("tile.read").name})


@pytest.fixture(autouse=True)
def legacy_storage_context(pass_verification_instruments):
    """These tests exercise the legacy Tile storage algorithm directly."""
    with passes.PassContext(pass_verification_instruments, enable_buffer_ir=False):
        yield


def _run_pipeline(program: ir.Program) -> ir.Program:
    """Run init_mem_ref + materialize_semantic_aliases + memory_reuse pipeline.

    The loop-carry / in-place must-alias retarget (formerly MemoryReuse "Step 0")
    lives in materialize_semantic_aliases, which runs between init_mem_ref and
    memory_reuse in the real pipeline — compose all three here so these unit
    tests exercise the same combined transformation.
    """
    return passes.memory_reuse()(passes.materialize_semantic_aliases()(passes.init_mem_ref()(program)))


def _collect_allocated_tile_ranges(program: ir.Program) -> dict[str, tuple[int, int]]:
    """Collect constant addressed Tile MemRefs from a transformed program."""
    ranges: dict[str, tuple[int, int]] = {}
    function = next(iter(program.functions.values()))

    class _RangeCollector(ir.IRVisitor):
        def visit_assign_stmt(self, stmt):  # type: ignore[override]
            tile_type = stmt.var.type
            if isinstance(tile_type, ir.TileType) and tile_type.memref is not None:
                offset = tile_type.memref.byte_offset_
                assert isinstance(offset, ir.ConstInt)
                ranges[stmt.var.name_hint] = (offset.value, tile_type.memref.size_)
            super().visit_assign_stmt(stmt)

    _RangeCollector().visit_stmt(function.body)
    return ranges


def _collect_named_tile_memrefs(program: ir.Program, names: set[str]) -> dict[str, ir.MemRef]:
    """Collect MemRefs for named tile definitions anywhere in a function body."""
    result: dict[str, ir.MemRef] = {}
    function = next(iter(program.functions.values()))

    class _MemRefCollector(ir.IRVisitor):
        # Visit both assignment targets and control-flow results, including nested joins.
        def visit_var(self, op: ir.Var) -> None:
            tile_type = op.type
            if op.name_hint in names and isinstance(tile_type, ir.TileType):
                assert tile_type.memref is not None
                result[op.name_hint] = tile_type.memref

    _MemRefCollector().visit_stmt(function.body)
    missing = names - result.keys()
    assert not missing, f"tile definitions not found: {sorted(missing)}"
    return result


def _assert_if_phi_arms_write_the_phi_buffer(program: ir.Program) -> None:
    """Assert every arm of every tile-typed if-phi yields into the phi's own buffer.

    An arm whose yield value lives on a different buffer leaves the phi buffer
    unwritten whenever that arm runs, so whatever consumes the phi -- typically
    the loop-carry writeback -- reads whatever the buffer happened to hold.
    """

    checked = 0

    class _ArmChecker(ir.IRVisitor):
        def visit_if_stmt(self, op):  # type: ignore[override]
            nonlocal checked
            bodies = [op.then_body, op.else_body]
            for body in bodies:
                for i, phi in enumerate(op.return_vars):
                    if i >= len(body.yield_values):
                        continue
                    arm_value = body.yield_values[i]
                    phi_type, arm_type = phi.type, arm_value.type
                    if not isinstance(phi_type, ir.TileType) or phi_type.memref is None:
                        continue
                    assert isinstance(arm_type, ir.TileType) and arm_type.memref is not None
                    arm_name = arm_value.name_hint if isinstance(arm_value, ir.Var) else str(arm_value)
                    assert ir.MemRef.same_allocation(arm_type.memref, phi_type.memref), (
                        f"if-phi '{phi.name_hint}' has an arm yielding '{arm_name}' from a different buffer"
                    )
                    checked += 1
            super().visit_if_stmt(op)

    for function in program.functions.values():
        _ArmChecker().visit_stmt(function.body)
    assert checked, "no tile-typed if-phi arm was checked -- the assertion is vacuous"


_TILE_MOVE_OP = ir.get_op("tile.move").name


def _carry_memref(expr):
    t = getattr(expr, "type", None)
    return t.memref if isinstance(t, ir.TileType) and t.memref is not None else None


def _same_base_address(a: ir.MemRef, b: ir.MemRef) -> bool:
    """Do two MemRefs start at the same address in the same allocation?

    Mirrors the C++ `CompareBaseAddress`. Comparing only `base_` would call two
    slots of one ``pl.MemRef(slots=N)`` the same storage; size is deliberately
    not compared, since a padded accumulator views one buffer at two extents.
    Offsets compare structurally, so a runtime slot subscript spelled the same
    way at two sites still counts as one address.
    """
    if a.base_.unique_id != b.base_.unique_id:
        return False
    return ir.structural_equal(a.byte_offset_, b.byte_offset_)


def _assert_carry_yield_lands_in_its_buffer(program: ir.Program) -> None:
    """Assert each loop carry's yielded value occupies that carry's own byte range.

    The value a `pl.range` carry yields becomes the next iteration's `iter_arg`,
    which codegen reads out of the carry's buffer. Yielding something that lives
    somewhere else means the next iteration reads whatever the buffer still held.
    """
    checked = 0

    class _YieldChecker(ir.IRVisitor):
        def visit_for_stmt(self, op):  # type: ignore[override]
            nonlocal checked
            body = op.body
            if body.yield_values:
                for i, iter_arg in enumerate(op.iter_args):
                    if i >= len(body.yield_values):
                        continue
                    carry, yielded = (
                        _carry_memref(iter_arg.initValue),
                        _carry_memref(body.yield_values[i]),
                    )
                    if carry is None or yielded is None:
                        continue
                    assert _same_base_address(carry, yielded), (
                        f"carry '{iter_arg.name_hint}' yields a value outside its own buffer"
                    )
                    checked += 1
            super().visit_for_stmt(op)

    for function in program.functions.values():
        _YieldChecker().visit_stmt(function.body)
    assert checked, "no tile-typed loop carry was checked -- the assertion is vacuous"


def _count_carry_spill_buffers(program: ir.Program) -> int:
    """How many distinct cycle-spill scratch allocations the pass created."""
    names = set()

    class _Counter(ir.IRVisitor):
        def visit_assign_stmt(self, stmt):  # type: ignore[override]
            t = stmt.var.type
            if isinstance(t, ir.TileType) and t.memref is not None:
                name = t.memref.base_.name_hint
                if "carry_spill" in name:
                    names.add(name)
            super().visit_assign_stmt(stmt)

    for function in program.functions.values():
        _Counter().visit_stmt(function.body)
    return len(names)


def _count_tile_moves_in_loops(program: ir.Program) -> int:
    """How many `tile.move` statements sit directly in a loop body."""
    total = 0

    class _Counter(ir.IRVisitor):
        def visit_for_stmt(self, op):  # type: ignore[override]
            nonlocal total
            stmts = op.body.stmts.stmts
            for stmt in stmts:
                if (
                    isinstance(stmt, ir.AssignStmt)
                    and isinstance(stmt.value, ir.Call)
                    and stmt.value.op.name == _TILE_MOVE_OP
                ):
                    total += 1
            super().visit_for_stmt(op)

    for function in program.functions.values():
        _Counter().visit_stmt(function.body)
    return total


def _assert_carry_writebacks_do_not_clobber(program: ir.Program) -> None:
    """Assert no loop-carry writeback reads a carry buffer an earlier one overwrote.

    ``pl.yield_`` rebinds every carry at once, but the ``tile.move`` copies that
    realize it run in sequence. A copy reading a carry buffer some earlier copy
    already wrote observes that iteration's *new* value instead of the old one it
    was written for, which is how a shift register collapses. Copies through a
    cycle spill buffer are exempt by construction: a spill destination is a fresh
    allocation, never one of the loop's carry buffers.
    """

    def memref_of(expr):
        t = getattr(expr, "type", None)
        return t.memref if isinstance(t, ir.TileType) and t.memref is not None else None

    checked = 0

    class _OrderChecker(ir.IRVisitor):
        def visit_for_stmt(self, op):  # type: ignore[override]
            nonlocal checked
            carry_buffers = [m for m in (memref_of(a.initValue) for a in op.iter_args) if m is not None]
            stmts = op.body.stmts.stmts
            overwritten: list[tuple[str, ir.MemRef]] = []
            for stmt in stmts:
                if not isinstance(stmt, ir.AssignStmt) or not isinstance(stmt.value, ir.Call):
                    continue
                if stmt.value.op.name != _TILE_MOVE_OP or not stmt.value.args:
                    continue
                src, dst = memref_of(stmt.value.args[0]), memref_of(stmt.var)
                if src is None or dst is None:
                    continue
                if any(ir.MemRef.may_alias(src, carry) for carry in carry_buffers):
                    for earlier_name, earlier_dst in overwritten:
                        assert not ir.MemRef.may_alias(src, earlier_dst), (
                            f"carry writeback '{stmt.var.name_hint}' reads a buffer "
                            f"'{earlier_name}' already overwrote"
                        )
                    checked += 1
                if any(ir.MemRef.may_alias(dst, carry) for carry in carry_buffers):
                    overwritten.append((stmt.var.name_hint, dst))
            super().visit_for_stmt(op)

    for function in program.functions.values():
        _OrderChecker().visit_stmt(function.body)
    assert checked, "no carry writeback read a carry buffer -- the assertion is vacuous"


class TestBasic:
    """Core reuse logic: chain reuse, producer-consumer, size/shape, transitive conflicts."""

    def test_simple(self):
        """tile_c, tile_d, tile_e all chain-reuse tile_a; tile_b remains independent."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32],
                input_b: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [64, 64])
                tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_b, [0, 0], [64, 64])
                tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_a, tile_b)
                tile_d: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.mul(tile_c, tile_c)
                tile_e: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_d, tile_d)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_e, [0, 0], output)
                return result

        # tile_a/c/d/e all share mem_vec_3; tile_b uses mem_vec_4 (independent).
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                input_b: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_2", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_4: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_a, [0, 0], [64, 64], [64, 64]
                )
                tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_4, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_b, [0, 0], [64, 64], [64, 64]
                )
                tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = pl.tile.add(
                    tile_a, tile_b
                )
                tile_d: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = pl.tile.mul(
                    tile_c, tile_c
                )
                tile_e: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = pl.tile.add(
                    tile_d, tile_d
                )
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_2", 0, 16384)] = pl.tile.store(
                    tile_e, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_sequential(self):
        """Sequential chain: tile_a/c/e share one buffer, tile_b/d share another."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [64, 64])
                tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_a, tile_a)
                tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_b, tile_b)
                tile_d: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_c, tile_c)
                tile_e: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_d, tile_d)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_e, [0, 0], output)
                return result

        # All five tiles end up in mem_vec_2 — full producer-consumer reuse chain
        # collapses everything into a single buffer.
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_a, [0, 0], [64, 64], [64, 64]
                )
                tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.add(
                    tile_a, tile_a
                )
                tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.add(
                    tile_b, tile_b
                )
                tile_d: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.add(
                    tile_c, tile_c
                )
                tile_e: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.add(
                    tile_d, tile_d
                )
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    tile_e, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_different_sizes(self):
        """Smaller tiles can reuse a dead larger allocation when lifetimes permit."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32],
                input_b: pl.Tensor[[32, 32], pl.FP32],
                output_a: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
                output_b: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> tuple[pl.Tensor[[64, 64], pl.FP32], pl.Tensor[[32, 32], pl.FP32]]:
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [64, 64])
                _result_a: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_a, [0, 0], output_a)
                tile_b: pl.Tile[[32, 32], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_b, [0, 0], [32, 32])
                _result_b: pl.Tensor[[32, 32], pl.FP32] = pl.store(tile_b, [0, 0], output_b)
                tile_e: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [64, 64])
                tile_f: pl.Tile[[32, 32], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_b, [0, 0], [32, 32])
                _result_e: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_e, [0, 0], output_a)
                result_f: pl.Tensor[[32, 32], pl.FP32] = pl.store(tile_f, [0, 0], output_b)
                return _result_e, result_f

        # tile_b fits in the dead tile_a allocation; tile_f overlaps tile_e
        # and needs its own smaller allocation.
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                input_b: pl.Tensor[[32, 32], pl.FP32, pl.MemRef("mem_ddr_1", 0, 4096)],
                output_a: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_2", 0, 16384)]],
                output_b: pl.Out[pl.Tensor[[32, 32], pl.FP32, pl.MemRef("mem_ddr_3", 0, 4096)]],
            ) -> tuple[pl.Tensor[[64, 64], pl.FP32], pl.Tensor[[32, 32], pl.FP32]]:
                mem_vec_4: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_5: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 4096)
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_4, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_a, [0, 0], [64, 64], [64, 64]
                )
                _result_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_2", 0, 16384)] = pl.tile.store(
                    tile_a, [0, 0], output_a
                )
                tile_b: pl.Tile[
                    [32, 32], pl.FP32, pl.MemRef(mem_vec_4, pl.const(0, pl.INDEX), 4096), pl.Mem.Vec
                ] = pl.tile.load(input_b, [0, 0], [32, 32], [32, 32])
                _result_b: pl.Tensor[[32, 32], pl.FP32, pl.MemRef("mem_ddr_3", 0, 4096)] = pl.tile.store(
                    tile_b, [0, 0], output_b
                )
                tile_e: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_4, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_a, [0, 0], [64, 64], [64, 64]
                )
                tile_f: pl.Tile[[32, 32], pl.FP32, pl.MemRef(mem_vec_5, 0, 4096), pl.Mem.Vec] = pl.tile.load(
                    input_b, [0, 0], [32, 32], [32, 32]
                )
                _result_e: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_2", 0, 16384)] = pl.tile.store(
                    tile_e, [0, 0], output_a
                )
                result_f: pl.Tensor[[32, 32], pl.FP32, pl.MemRef("mem_ddr_3", 0, 4096)] = pl.tile.store(
                    tile_f, [0, 0], output_b
                )
                return _result_e, result_f

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_empty_function(self):
        """Empty function (no TileType) should pass through unchanged."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                return output

        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                return output

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_transitive_conflict(self):
        """Transitive conflict: tile_c and tile_d cannot share."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [64, 64])
                tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_a, tile_a)
                tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_b, tile_b)
                tile_d: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_c, tile_c)
                tile_e: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_c, tile_d)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_e, [0, 0], output)
                return result

        # tile_a/b/c/e share mem_vec_2; tile_d gets its own mem_vec_5 because
        # tile_c is still live when tile_d is defined (tile_e reads tile_c).
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_5: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_a, [0, 0], [64, 64], [64, 64]
                )
                tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.add(
                    tile_a, tile_a
                )
                tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.add(
                    tile_b, tile_b
                )
                tile_d: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_5, 0, 16384), pl.Mem.Vec] = pl.tile.add(
                    tile_c, tile_c
                )
                tile_e: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.add(
                    tile_c, tile_d
                )
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    tile_e, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))


class TestAllocCleanup:
    """Tests for redundant tile.alloc removal after memory reuse."""

    def test_unused_alloc_removed_after_reuse(self):
        """Alloc stmts for MemRefs replaced by reuse should be removed.

        Before reuse there are 3 allocs (tile_a/b/c each have one).
        After chain reuse, all three tiles share mem_vec_2 — only one alloc remains.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [64, 64])
                tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_a, tile_a)
                tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_b, tile_b)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_c, [0, 0], output)
                return result

        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_a, [0, 0], [64, 64], [64, 64]
                )
                tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.add(
                    tile_a, tile_a
                )
                tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.add(
                    tile_b, tile_b
                )
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    tile_c, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_partial_reuse_with_overlapping_lifetimes(self):
        """When some lifetimes truly overlap, only partial reuse happens.

        tile_a and tile_b are both live at tile_c's def, so tile_b cannot
        reuse tile_a. tile_c reuses tile_a (greedy first-fit). 2 allocs remain.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [64, 64])
                tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [64, 64])
                tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_a, tile_b)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_c, [0, 0], output)
                return result

        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_a, [0, 0], [64, 64], [64, 64]
                )
                tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_a, [0, 0], [64, 64], [64, 64]
                )
                tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.add(
                    tile_a, tile_b
                )
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    tile_c, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))


class TestDtype:
    """Tiles with different dtypes CAN reuse each other's memory.

    PTO codegen binds a per-var alloc_tile to each tile, so a BF16 tile may
    alias the buffer of a now-dead FP32 tile (each alloc_tile carries its own
    dtype/shape at the shared base). The former dtype-match reuse gate has
    been removed; in-place read-while-write hazards are handled by
    not_inplace_safe()/forbid_output_alias() instead.
    """

    def test_cross_dtype_can_reuse(self):
        """A5 retains safe cross-dtype cast reuse; A2/A3 requires separation."""
        backend.set_backend_type(BackendType.Ascend950)

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [64, 64])
                tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_a, tile_a)
                tile_cast: pl.Tile[[64, 64], pl.BF16, pl.MemorySpace.Vec] = pl.cast(
                    tile_b, target_type=pl.BF16
                )
                tile_d: pl.Tile[[64, 64], pl.BF16, pl.MemorySpace.Vec] = pl.add(tile_cast, tile_cast)
                tile_e: pl.Tile[[64, 64], pl.BF16, pl.MemorySpace.Vec] = pl.add(tile_d, tile_d)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_e, [0, 0], output)
                return result

        # With the dtype gate removed, all tiles chain-reuse one buffer:
        # tile_a/tile_b (FP32) and tile_cast/tile_d/tile_e (BF16) all share
        # mem_vec_2 (16384 bytes — sized for the largest, FP32, occupant).
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_a, [0, 0], [64, 64], [64, 64]
                )
                tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.add(
                    tile_a, tile_a
                )
                tile_cast: pl.Tile[
                    [64, 64], pl.BF16, pl.MemRef(mem_vec_2, pl.const(0, pl.INDEX), 8192), pl.Mem.Vec
                ] = pl.tile.cast(tile_b, target_type=pl.BF16, mode="round")
                tile_d: pl.Tile[
                    [64, 64], pl.BF16, pl.MemRef(mem_vec_2, pl.const(0, pl.INDEX), 8192), pl.Mem.Vec
                ] = pl.tile.add(tile_cast, tile_cast)
                tile_e: pl.Tile[
                    [64, 64], pl.BF16, pl.MemRef(mem_vec_2, pl.const(0, pl.INDEX), 8192), pl.Mem.Vec
                ] = pl.tile.add(tile_d, tile_d)
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    tile_e, [0, 0], output
                )
                return result

        with passes.PassContext([], enable_buffer_ir=False):
            After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))


class TestFillpad:
    """fillpad outputs CAN reuse memory across differing TileView attributes.

    fillpad is a view/in-place-safe op (tile.fillpad aliases its input MemRef),
    so its padded output may share the input tile's buffer, and two padded
    tiles with different pad values may share one buffer too — differing
    TileView fields no longer block reuse now that the storage-attribute gate
    is gone. Each tile keeps its own view on its own alloc_tile at the shared
    base.
    """

    def test_fillpad_output_can_reuse_input(self):
        """fillpad output (pad view) reuses the input tile's buffer."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_a, [0, 0], [64, 64], valid_shape=[48, 64]
                )
                padded: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.fillpad(
                    tile_a, pad_value=pl.PadValue.max
                )
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(padded, [0, 0], output)
                return result

        # tile_a (valid_shape=[48, 64]) and padded (pad view) both bind to
        # mem_vec_2: the differing TileView no longer blocks reuse, and fillpad
        # is in-place-safe so the output may alias its consumed input's buffer.
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                tile_a: pl.Tile[
                    [64, 64],
                    pl.FP32,
                    pl.MemRef(mem_vec_2, 0, 16384),
                    pl.Mem.Vec,
                    pl.TileView(valid_shape=[48, 64]),
                ] = pl.tile.load(input_a, [0, 0], [64, 64], [48, 64])
                padded: pl.Tile[
                    [64, 64],
                    pl.FP32,
                    pl.MemRef(mem_vec_2, 0, 16384),
                    pl.Mem.Vec,
                    pl.TileView(pad=pl.PadValue.max),
                ] = pl.tile.fillpad(tile_a, pad_value=pl.PadValue.max)
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    padded, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_fillpad_different_pad_can_reuse(self):
        """Two fillpad outputs with different pad values share one buffer."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32],
                output_a: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
                output_b: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> tuple[pl.Tensor[[64, 64], pl.FP32], pl.Tensor[[64, 64], pl.FP32]]:
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_a, [0, 0], [64, 64], valid_shape=[48, 64]
                )
                padded_max: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.fillpad(
                    tile_a, pad_value=pl.PadValue.max
                )
                _res_a: pl.Tensor[[64, 64], pl.FP32] = pl.store(padded_max, [0, 0], output_a)
                tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_a, [0, 0], [64, 64], valid_shape=[48, 64]
                )
                padded_min: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.fillpad(
                    tile_b, pad_value=pl.PadValue.min
                )
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(padded_min, [0, 0], output_b)
                return _res_a, result

        # All four tiles chain-reuse mem_vec_3: tile_a/tile_b (valid_shape view)
        # and padded_max/padded_min (different pad views) have non-overlapping
        # lifetimes, and the differing TileView no longer blocks sharing.
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                output_a: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
                output_b: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_2", 0, 16384)]],
            ) -> tuple[pl.Tensor[[64, 64], pl.FP32], pl.Tensor[[64, 64], pl.FP32]]:
                mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                tile_a: pl.Tile[
                    [64, 64],
                    pl.FP32,
                    pl.MemRef(mem_vec_3, 0, 16384),
                    pl.Mem.Vec,
                    pl.TileView(valid_shape=[48, 64]),
                ] = pl.tile.load(input_a, [0, 0], [64, 64], [48, 64])
                padded_max: pl.Tile[
                    [64, 64],
                    pl.FP32,
                    pl.MemRef(mem_vec_3, 0, 16384),
                    pl.Mem.Vec,
                    pl.TileView(pad=pl.PadValue.max),
                ] = pl.tile.fillpad(tile_a, pad_value=pl.PadValue.max)
                _res_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    padded_max, [0, 0], output_a
                )
                tile_b: pl.Tile[
                    [64, 64],
                    pl.FP32,
                    pl.MemRef(mem_vec_3, 0, 16384),
                    pl.Mem.Vec,
                    pl.TileView(valid_shape=[48, 64]),
                ] = pl.tile.load(input_a, [0, 0], [64, 64], [48, 64])
                padded_min: pl.Tile[
                    [64, 64],
                    pl.FP32,
                    pl.MemRef(mem_vec_3, 0, 16384),
                    pl.Mem.Vec,
                    pl.TileView(pad=pl.PadValue.min),
                ] = pl.tile.fillpad(tile_b, pad_value=pl.PadValue.min)
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_2", 0, 16384)] = pl.tile.store(
                    padded_min, [0, 0], output_b
                )
                return _res_a, result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_fillpad_same_pad_can_reuse(self):
        """Two fillpad outputs with identical TileView attributes CAN reuse."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32],
                output_a: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
                output_b: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> tuple[pl.Tensor[[64, 64], pl.FP32], pl.Tensor[[64, 64], pl.FP32]]:
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_a, [0, 0], [64, 64], valid_shape=[48, 64]
                )
                padded_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.fillpad(
                    tile_a, pad_value=pl.PadValue.max
                )
                _res_a: pl.Tensor[[64, 64], pl.FP32] = pl.store(padded_a, [0, 0], output_a)
                tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_a, [0, 0], [64, 64], valid_shape=[48, 64]
                )
                padded_b: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.fillpad(
                    tile_b, pad_value=pl.PadValue.max
                )
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(padded_b, [0, 0], output_b)
                return _res_a, result

        # All four tiles share mem_vec_3: tile_a/tile_b (valid_shape view) and
        # padded_a/padded_b (identical PadValue.max view) chain-reuse one buffer.
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                output_a: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
                output_b: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_2", 0, 16384)]],
            ) -> tuple[pl.Tensor[[64, 64], pl.FP32], pl.Tensor[[64, 64], pl.FP32]]:
                mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                tile_a: pl.Tile[
                    [64, 64],
                    pl.FP32,
                    pl.MemRef(mem_vec_3, 0, 16384),
                    pl.Mem.Vec,
                    pl.TileView(valid_shape=[48, 64]),
                ] = pl.tile.load(input_a, [0, 0], [64, 64], [48, 64])
                padded_a: pl.Tile[
                    [64, 64],
                    pl.FP32,
                    pl.MemRef(mem_vec_3, 0, 16384),
                    pl.Mem.Vec,
                    pl.TileView(pad=pl.PadValue.max),
                ] = pl.tile.fillpad(tile_a, pad_value=pl.PadValue.max)
                _res_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    padded_a, [0, 0], output_a
                )
                tile_b: pl.Tile[
                    [64, 64],
                    pl.FP32,
                    pl.MemRef(mem_vec_3, 0, 16384),
                    pl.Mem.Vec,
                    pl.TileView(valid_shape=[48, 64]),
                ] = pl.tile.load(input_a, [0, 0], [64, 64], [48, 64])
                padded_b: pl.Tile[
                    [64, 64],
                    pl.FP32,
                    pl.MemRef(mem_vec_3, 0, 16384),
                    pl.Mem.Vec,
                    pl.TileView(pad=pl.PadValue.max),
                ] = pl.tile.fillpad(tile_b, pad_value=pl.PadValue.max)
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_2", 0, 16384)] = pl.tile.store(
                    padded_b, [0, 0], output_b
                )
                return _res_a, result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))


class TestValidShapeDivergence:
    """Tiles with identical storage but divergent ``valid_shape`` can share a MemRef.

    Reproduces the scenario from issue #1094: unrolled / partially-unrolled
    kernels produce sibling branches whose tiles differ only in ``valid_shape``
    (driven by per-branch boundary guards). Those tiles should share a backing
    allocation; each variable keeps its own ``valid_shape`` at every use site.
    """

    def test_different_valid_shape_can_reuse(self):
        """Two sequential loads with different static ``valid_shape`` share one MemRef."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32],
                output_a: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
                output_b: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> tuple[pl.Tensor[[64, 64], pl.FP32], pl.Tensor[[64, 64], pl.FP32]]:
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_a, [0, 0], [64, 64], valid_shape=[48, 64]
                )
                _res_a: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_a, [0, 0], output_a)
                tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_a, [0, 0], [64, 64], valid_shape=[32, 64]
                )
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_b, [0, 0], output_b)
                return _res_a, result

        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                output_a: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
                output_b: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_2", 0, 16384)]],
            ) -> tuple[pl.Tensor[[64, 64], pl.FP32], pl.Tensor[[64, 64], pl.FP32]]:
                mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                tile_a: pl.Tile[
                    [64, 64],
                    pl.FP32,
                    pl.MemRef(mem_vec_3, 0, 16384),
                    pl.Mem.Vec,
                    pl.TileView(valid_shape=[48, 64]),
                ] = pl.tile.load(input_a, [0, 0], [64, 64], [48, 64])
                _res_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    tile_a, [0, 0], output_a
                )
                tile_b: pl.Tile[
                    [64, 64],
                    pl.FP32,
                    pl.MemRef(mem_vec_3, 0, 16384),
                    pl.Mem.Vec,
                    pl.TileView(valid_shape=[32, 64]),
                ] = pl.tile.load(input_a, [0, 0], [64, 64], [32, 64])
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_2", 0, 16384)] = pl.tile.store(
                    tile_b, [0, 0], output_b
                )
                return _res_a, result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(
            without_call_memrefs(After), without_call_memrefs(Expected), enable_auto_mapping=True
        )

    def test_non_2d_divergent_valid_shape_can_reuse(self):
        """3D tiles with divergent ``valid_shape`` share a MemRef (gate removed)."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[4, 64, 64], pl.FP32],
                output_a: pl.Out[pl.Tensor[[4, 64, 64], pl.FP32]],
                output_b: pl.Out[pl.Tensor[[4, 64, 64], pl.FP32]],
            ) -> tuple[pl.Tensor[[4, 64, 64], pl.FP32], pl.Tensor[[4, 64, 64], pl.FP32]]:
                tile_a: pl.Tile[[4, 64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_a, [0, 0, 0], [4, 64, 64], valid_shape=[4, 48, 64]
                )
                _res_a: pl.Tensor[[4, 64, 64], pl.FP32] = pl.store(tile_a, [0, 0, 0], output_a)
                tile_b: pl.Tile[[4, 64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_a, [0, 0, 0], [4, 64, 64], valid_shape=[4, 32, 64]
                )
                result: pl.Tensor[[4, 64, 64], pl.FP32] = pl.store(tile_b, [0, 0, 0], output_b)
                return _res_a, result

        After = _run_pipeline(Before)
        # Collect base_ptr names from every tile AssignStmt in the After IR.
        # With the reuse-compatibility gate removed, 3D tiles with divergent
        # valid_shape share a MemRef: each keeps its own valid_shape on its own
        # alloc_tile at the shared base (per-use metadata, not storage identity).
        bases = _collect_tile_memref_bases(After)
        tile_a_base = bases.get("tile_a")
        tile_b_base = bases.get("tile_b")
        assert tile_a_base is not None and tile_b_base is not None, (
            f"Expected tile_a and tile_b in After IR; got bases: {bases}"
        )
        assert tile_a_base == tile_b_base, (
            f"3D divergent-valid_shape tiles should share a MemRef, but bind to "
            f"{tile_a_base} and {tile_b_base}"
        )

    def test_view_present_vs_absent_can_reuse(self):
        """A tile carrying a storage-trivial view and a no-view tile share a MemRef.

        Reproduces the scenario from issue #1547: after SplitVectorKernel the
        two mutually-exclusive arms of a dual-AIV ``if`` are structural clones,
        but one arm's tiles carry a trivial ``valid_shape`` view while the
        other's carry none. A tile with no TileView has default physical
        storage; a tile whose view sets only ``valid_shape`` (default stride /
        offset / layout / fractal / pad) is physically identical, so the two
        must be allowed to share a backing allocation. Here ``tile_a`` (view)
        and the later ``tile_b`` (no view) have non-overlapping lifetimes and
        reuse one MemRef -- before the fix the ``has_view`` mismatch blocked it.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32],
                output_a: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
                output_b: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> tuple[pl.Tensor[[64, 64], pl.FP32], pl.Tensor[[64, 64], pl.FP32]]:
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_a, [0, 0], [64, 64], valid_shape=[48, 64]
                )
                _res_a: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_a, [0, 0], output_a)
                tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [64, 64])
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_b, [0, 0], output_b)
                return _res_a, result

        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                output_a: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
                output_b: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_2", 0, 16384)]],
            ) -> tuple[pl.Tensor[[64, 64], pl.FP32], pl.Tensor[[64, 64], pl.FP32]]:
                mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                tile_a: pl.Tile[
                    [64, 64],
                    pl.FP32,
                    pl.MemRef(mem_vec_3, 0, 16384),
                    pl.Mem.Vec,
                    pl.TileView(valid_shape=[48, 64]),
                ] = pl.tile.load(input_a, [0, 0], [64, 64], [48, 64])
                _res_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    tile_a, [0, 0], output_a
                )
                tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_a, [0, 0], [64, 64], [64, 64]
                )
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_2", 0, 16384)] = pl.tile.store(
                    tile_b, [0, 0], output_b
                )
                return _res_a, result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(
            without_call_memrefs(After), without_call_memrefs(Expected), enable_auto_mapping=True
        )


def _collect_tile_memref_bases(program: ir.Program) -> dict[str, str]:
    """Return ``{tile_var_name: memref_base_name}`` for every AssignStmt in the program.

    Walks the first function's body using a small IRVisitor subclass that
    records the MemRef base name when a tile-typed variable is assigned.
    """
    result: dict[str, str] = {}
    main_func = next(iter(program.functions.values()))

    class _Collector(ir.IRVisitor):
        def visit_assign_stmt(self, stmt):  # type: ignore[override]
            var_type = stmt.var.type
            if isinstance(var_type, ir.TileType) and var_type.memref is not None:
                result[stmt.var.name_hint] = var_type.memref.base_.name_hint
            super().visit_assign_stmt(stmt)

    visitor = _Collector()
    visitor.visit_stmt(main_func.body)
    return result


def _divergent_acc_phi_program() -> ir.Program:
    """A divergent Acc if-phi: ``then`` yields the pre-if seed ``pre``, ``else``
    accumulates in place into ``prev``.

    The accumulator coalescer must decline this shape (``pre`` runs
    unconditionally, so retargeting it onto ``prev`` would clobber the
    accumulator), leaving a divergent Acc carry that YieldFixup must reject.
    Shared by the tests that assert each half of that contract.
    """

    @pl.program
    class Before:
        @pl.function
        def main(
            self,
            lhs: pl.Tensor[[16, 64], pl.BF16],
            rhs: pl.Tensor[[64, 64], pl.BF16],
            cond: pl.Scalar[pl.INDEX],
            out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
        ) -> pl.Tensor[[16, 64], pl.FP32]:
            sa: pl.Tile[[16, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                lhs, [0, 0], [16, 64], target_memory=pl.Mem.Mat
            )
            sb: pl.Tile[[64, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                rhs, [0, 0], [64, 64], target_memory=pl.Mem.Mat
            )
            prev: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(sa, sb)  # the accumulator
            pre: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(sa, sb)  # pre-if seed
            if cond < 1:
                phi: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.yield_(pre)
            else:
                acc: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul_acc(prev, sa, sb)
                phi: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.yield_(acc)
            result: pl.Tensor[[16, 64], pl.FP32] = pl.store(phi, [0, 0], out)
            return result

    return Before


class TestViewOps:
    """Tests for view operations (reshape) with memory reuse."""

    def test_reinterpret_view_chain_shares_exact_byte_memref(self):
        """Cross-dtype reinterpret views keep one exact-byte MemRef alias chain."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[8, 16], pl.FP32],
                output: pl.Out[pl.Tensor[[8, 16], pl.FP32]],
            ) -> pl.Tensor[[8, 16], pl.FP32]:
                source: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [8, 16])
                as_int16: pl.Tile[[8, 32], pl.INT16, pl.MemorySpace.Vec] = pl.tile.reinterpret_view(
                    source, pl.INT16
                )
                round_trip: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reinterpret_view(
                    as_int16, pl.FP32
                )
                result: pl.Tensor[[8, 16], pl.FP32] = pl.store(round_trip, [0, 0], output)
                return result

        After = _run_pipeline(Before)
        func = After.get_function("main")
        assert func is not None
        body = func.body
        assert isinstance(body, ir.SeqStmts)

        memrefs = {}
        for stmt in body.stmts:
            if isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint in {
                "source",
                "as_int16",
                "round_trip",
            }:
                tile_type = stmt.var.type
                assert isinstance(tile_type, ir.TileType)
                assert tile_type.memref is not None
                memrefs[stmt.var.name_hint] = tile_type.memref

        assert set(memrefs) == {"source", "as_int16", "round_trip"}
        source_memref = memrefs["source"]
        for name in ("as_int16", "round_trip"):
            view_memref = memrefs[name]
            assert view_memref.base_.name_hint == source_memref.base_.name_hint
            assert isinstance(view_memref.byte_offset_, ir.ConstInt)
            assert isinstance(source_memref.byte_offset_, ir.ConstInt)
            assert view_memref.byte_offset_.value == source_memref.byte_offset_.value == 0
            assert view_memref.size_ == source_memref.size_ == 8 * 16 * 4

    def test_subview_group_keeps_offsets_on_reuse(self):
        """Retargeting a sharing group must preserve per-member subview offsets (issue #1723).

        ``dead`` dies before ``src``, so ``src`` retargets onto ``dead``'s buffer.
        ``srcT`` transposes ``src``; tile.transpose is not in-place safe, so it
        gets a buffer distinct from ``src``, and its slice/reshape view group
        shares that fresh base. The two per-row slices sit at byte offsets 0 and
        64 within the group; they must keep those distinct offsets, not collapse
        onto the base offset.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                inp: pl.Tensor[[16, 8], pl.FP32],
                dead_in: pl.Tensor[[16, 8], pl.FP32],
                out_dead: pl.Out[pl.Tensor[[16, 8], pl.FP32]],
                out0: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
                out1: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> tuple[pl.Tensor[[16, 8], pl.FP32], pl.Tensor[[16, 1], pl.FP32], pl.Tensor[[16, 1], pl.FP32]]:
                dead: pl.Tile[[16, 8], pl.FP32, pl.MemorySpace.Vec] = pl.load(dead_in, [0, 0], [16, 8])
                _sd: pl.Tensor[[16, 8], pl.FP32] = pl.store(dead, [0, 0], out_dead)
                src: pl.Tile[[16, 8], pl.FP32, pl.MemorySpace.Vec] = pl.load(inp, [0, 0], [16, 8])
                srcT: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.transpose(src, axis1=0, axis2=1)
                # Slices authored as separate stmts: the isolated pipeline skips
                # FlattenCallExpr, so an inline slice would not join the group.
                s0: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.slice(srcT, [1, 16], [0, 0])
                r0: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.reshape(s0, [16, 1])
                s1: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.slice(srcT, [1, 16], [1, 0])
                r1: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.reshape(s1, [16, 1])
                _o0: pl.Tensor[[16, 1], pl.FP32] = pl.store(r0, [0, 0], out0)
                result: pl.Tensor[[16, 1], pl.FP32] = pl.store(r1, [0, 0], out1)
                return _sd, _o0, result

        After = _run_pipeline(Before)
        func = After.get_function("main")
        assert func is not None
        body = func.body
        assert isinstance(body, ir.SeqStmts)
        members = {}
        for stmt in body.stmts:
            if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.var.type, ir.TileType):
                mr = stmt.var.type.memref
                assert mr is not None
                off = mr.byte_offset_
                assert isinstance(off, ir.ConstInt)
                members[stmt.var.name_hint] = (mr.base_.name_hint, off.value, mr.size_)

        # src retargets onto dead's buffer (reuse actually happened).
        assert members["src"][0] == members["dead"][0]
        # tile.transpose is not in-place safe, so srcT gets a buffer distinct
        # from src; the whole view group (srcT + its slices/reshapes) shares
        # that one fresh base.
        base = members["srcT"][0]
        assert base != members["src"][0], (
            "srcT must not reuse the src buffer (transpose is not in-place safe)"
        )
        for name in ("srcT", "s0", "r0", "s1", "r1"):
            assert members[name][0] == base, f"{name} not on shared base {base}"
        # Row 0 slice/reshape at offset 0; row 1 slice/reshape at offset 64 — the
        # offsets must NOT collapse (pre-fix bug put all four at 0).
        assert members["s0"][1] == 0 and members["r0"][1] == 0
        assert members["s1"][1] == 64 and members["r1"][1] == 64
        # Each member keeps its own 64-byte size, not the target's 512.
        assert members["r0"][2] == 64 and members["r1"][2] == 64

    def test_smaller_view_group_rebased_to_larger_buffer_keeps_member_windows(self):
        """A smaller representative keeps its own extent when packed into a larger buffer."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                inp: pl.Tensor[[8, 16], pl.FP32],
                dead_in: pl.Tensor[[16, 16], pl.FP32],
                out_dead: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
                out: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
            ) -> tuple[pl.Tensor[[16, 16], pl.FP32], pl.Tensor[[1, 16], pl.FP32]]:
                dead: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    dead_in, [0, 0], [16, 16], target_memory=pl.Mem.Vec
                )
                _dead_out = pl.tile.store(dead, [0, 0], out_dead)
                src: pl.Tile[[8, 16], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    inp, [0, 0], [8, 16], target_memory=pl.Mem.Vec
                )
                row: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.slice(src, [1, 16], [3, 0])
                result = pl.tile.store(row, [0, 0], out)
                return _dead_out, result

        After = _run_pipeline(Before)
        ranges = _collect_named_tile_memrefs(After, {"dead", "src", "row"})
        dead = ranges["dead"]
        src = ranges["src"]
        row = ranges["row"]
        assert src.base_ is dead.base_, "the smaller group did not reuse the larger dead buffer"
        assert src.size_ == 8 * 16 * 4
        assert row.base_ is dead.base_
        assert row.size_ == 16 * 4
        assert isinstance(row.byte_offset_, ir.ConstInt)
        assert row.byte_offset_.value == 3 * 16 * 4

    def test_dynamic_view_offset_is_preserved_when_group_is_rebased(self):
        """Rebasing changes the allocation base, not a dynamic member's relative offset."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                inp: pl.Tensor[[8, 16], pl.FP32],
                dead_in: pl.Tensor[[16, 16], pl.FP32],
                row_index: pl.Scalar[pl.INDEX],
                out_dead: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
                out: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
            ) -> tuple[pl.Tensor[[16, 16], pl.FP32], pl.Tensor[[1, 16], pl.FP32]]:
                dead: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    dead_in, [0, 0], [16, 16], target_memory=pl.Mem.Vec
                )
                _dead_out = pl.tile.store(dead, [0, 0], out_dead)
                src: pl.Tile[[8, 16], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    inp, [0, 0], [8, 16], target_memory=pl.Mem.Vec
                )
                row: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.slice(src, [1, 16], [row_index, 0])
                result = pl.tile.store(row, [0, 0], out)
                return _dead_out, result

        Initialized = passes.init_mem_ref()(Before)
        before = _collect_named_tile_memrefs(Initialized, {"row"})["row"]
        After = passes.memory_reuse()(passes.materialize_semantic_aliases()(Initialized))
        ranges = _collect_named_tile_memrefs(After, {"dead", "src", "row"})
        assert ranges["src"].base_ is ranges["dead"].base_
        assert ranges["row"].base_ is ranges["dead"].base_
        assert ranges["row"].size_ == before.size_
        assert ir.structural_equal(ranges["row"].byte_offset_, before.byte_offset_)

    def test_loop_carry_retarget_keeps_slice_view_aliased(self):
        """A sub-region view must follow its input when the input is loop-carry
        retargeted (issue #1776 follow-up).

        ``ti`` is reloaded each iteration and yielded back, so the loop-carry
        retargeter (``PropagateFromForStmt``) aligns it onto the iter_arg buffer
        (``t0``'s). The ``si = slice(ti)`` sub-region view is an off-chain
        consumer: without forward propagation its declared MemRef stays on
        ``ti``'s original (now-orphaned) buffer, so the view would read a buffer
        the reload never wrote. After the fix ``si`` re-anchors onto ``ti``'s
        retargeted buffer.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                inp: pl.Tensor[[16, 16], pl.FP32],
                out_acc: pl.Out[pl.Tensor[[16, 8], pl.FP32]],
            ) -> pl.Tensor[[16, 8], pl.FP32]:
                t0: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(inp, [0, 0], [16, 16])
                s0: pl.Tile[[16, 8], pl.FP32, pl.MemorySpace.Vec] = pl.slice(t0, [16, 8], [0, 0])
                # Independent accumulator so t0's buffer is free for the reload to reuse.
                acc0: pl.Tile[[16, 8], pl.FP32, pl.MemorySpace.Vec] = pl.add(s0, s0)
                for _i, (t_c, acc_c) in pl.range(0, 4, init_values=(t0, acc0)):
                    ti: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(inp, [0, 0], [16, 16])
                    si: pl.Tile[[16, 8], pl.FP32, pl.MemorySpace.Vec] = pl.slice(ti, [16, 8], [0, 0])
                    acc_n: pl.Tile[[16, 8], pl.FP32, pl.MemorySpace.Vec] = pl.add(acc_c, si)
                    _t_y, acc_y = pl.yield_(ti, acc_n)
                result: pl.Tensor[[16, 8], pl.FP32] = pl.store(acc_y, [0, 0], out_acc)
                return result

        bases = _collect_tile_memref_bases(_run_pipeline(Before))
        # The scenario is real: the reload retargeted onto the carried buffer.
        assert bases["ti"] == bases["t0"], "expected loop-carry retarget of the reload"
        # The fix: the sub-region view follows its retargeted input (not orphaned).
        assert bases["si"] == bases["ti"], (
            f"slice view orphaned: si on {bases['si']} but its input ti on {bases['ti']}"
        )

    def test_loop_carry_retarget_keeps_reshape_view_aliased(self):
        """Full-alias view (reshape) variant of the loop-carry orphan guard.

        Same shape as the slice test but the off-chain view is a whole-buffer
        ``reshape`` (the pure-alias path shared with ``tile.transpose_view``,
        the original #1776 regression). It must also follow the retargeted input.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                inp: pl.Tensor[[16, 16], pl.FP32],
                out_acc: pl.Out[pl.Tensor[[256, 1], pl.FP32]],
            ) -> pl.Tensor[[256, 1], pl.FP32]:
                t0: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(inp, [0, 0], [16, 16])
                r0: pl.Tile[[256, 1], pl.FP32, pl.MemorySpace.Vec] = pl.reshape(t0, [256, 1])
                acc0: pl.Tile[[256, 1], pl.FP32, pl.MemorySpace.Vec] = pl.add(r0, r0)
                for _i, (t_c, acc_c) in pl.range(0, 4, init_values=(t0, acc0)):
                    ti: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(inp, [0, 0], [16, 16])
                    ri: pl.Tile[[256, 1], pl.FP32, pl.MemorySpace.Vec] = pl.reshape(ti, [256, 1])
                    acc_n: pl.Tile[[256, 1], pl.FP32, pl.MemorySpace.Vec] = pl.add(acc_c, ri)
                    _t_y, acc_y = pl.yield_(ti, acc_n)
                result: pl.Tensor[[256, 1], pl.FP32] = pl.store(acc_y, [0, 0], out_acc)
                return result

        bases = _collect_tile_memref_bases(_run_pipeline(Before))
        assert bases["ti"] == bases["t0"], "expected loop-carry retarget of the reload"
        assert bases["ri"] == bases["ti"], (
            f"reshape view orphaned: ri on {bases['ri']} but its input ti on {bases['ti']}"
        )

    def test_reshape_chain_shares_memref(self):
        """Chained reshapes should all share the same MemRef."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [64, 64])
                tile_b: pl.Tile[[4096, 1], pl.FP32, pl.MemorySpace.Vec] = pl.reshape(tile_a, [4096, 1])
                tile_c: pl.Tile[[1, 4096], pl.FP32, pl.MemorySpace.Vec] = pl.reshape(tile_b, [1, 4096])
                tile_d: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.reshape(tile_c, [64, 64])
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_d, [0, 0], output)
                return result

        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_a, [0, 0], [64, 64], [64, 64]
                )
                tile_b: pl.Tile[[4096, 1], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = (
                    pl.tile.reshape(tile_a, [4096, 1])
                )
                tile_c: pl.Tile[[1, 4096], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = (
                    pl.tile.reshape(tile_b, [1, 4096])
                )
                tile_d: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = (
                    pl.tile.reshape(tile_c, [64, 64])
                )
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    tile_d, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_reshape_not_broken_by_memory_reuse(self):
        """MemoryReuse should propagate reuse to ALL variables sharing MemRef.

        tile_a and _tile_b share MemRef (reshape = view alias). When tile_a
        is reused with tile_c, _tile_b must also pick up tile_c's MemRef.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [64, 64])
                _tile_d: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_c, tile_c)
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [64, 64])
                _tile_b: pl.Tile[[4096, 1], pl.FP32, pl.MemorySpace.Vec] = pl.reshape(tile_a, [4096, 1])
                tile_e: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_a, tile_a)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_e, [0, 0], output)
                return result

        # All five tiles end up sharing mem_vec_2 — chain reuse plus view alias propagation.
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_a, [0, 0], [64, 64], [64, 64]
                )
                _tile_d: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.add(
                    tile_c, tile_c
                )
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_a, [0, 0], [64, 64], [64, 64]
                )
                _tile_b: pl.Tile[[4096, 1], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = (
                    pl.tile.reshape(tile_a, [4096, 1])
                )
                tile_e: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.add(
                    tile_a, tile_a
                )
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    tile_e, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_reshape_shared_buffer_can_be_reused_after_all_dead(self):
        """After all aliases are dead, shared buffer can be reused."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [64, 64])
                _tile_b: pl.Tile[[4096, 1], pl.FP32, pl.MemorySpace.Vec] = pl.reshape(tile_a, [4096, 1])
                _tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_a, tile_a)
                tile_d: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [64, 64])
                tile_e: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_d, tile_d)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_e, [0, 0], output)
                return result

        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_a, [0, 0], [64, 64], [64, 64]
                )
                _tile_b: pl.Tile[[4096, 1], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = (
                    pl.tile.reshape(tile_a, [4096, 1])
                )
                _tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.add(
                    tile_a, tile_a
                )
                tile_d: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_a, [0, 0], [64, 64], [64, 64]
                )
                tile_e: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.add(
                    tile_d, tile_d
                )
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    tile_e, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))


class TestInplaceOps:
    """Tests verifying that ops marked not_inplace_safe block producer-consumer reuse."""

    def test_remainder_outputs_do_not_alias_inputs_or_scratch(self):
        """TREM/TREMS keep result buffers distinct from every live operand."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                lhs: pl.Tensor[[16, 16], pl.FP32],
                rhs: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                lhs_tile: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(lhs, [0, 0], [16, 16])
                rhs_tile: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(rhs, [0, 0], [16, 16])
                tmp2: pl.Tile[[2, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
                    [2, 16], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                rem: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.rem(lhs_tile, rhs_tile, tmp2)
                tmp1: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
                    [1, 16], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                rems: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.rems(rem, 3.0, tmp1)
                return pl.store(rems, [0, 0], out)

        after = _run_pipeline(Before)
        bases = _collect_tile_memref_bases(after)
        assert bases["rem"] not in {
            bases["lhs_tile"],
            bases["rhs_tile"],
            bases["tmp2"],
        }
        assert bases["rems"] not in {
            bases["rem"],
            bases["tmp1"],
        }

    def test_concat_output_must_not_alias_either_source(self):
        """tile.concat's output must get a buffer distinct from both sources.

        pto.tconcat copies row by row, and dst's row stride (cols0 + cols1)
        differs from each source's. A dst sharing a source's base therefore
        overwrites source rows before they are read — the concat silently
        returns rows of the wrong data on both the simulator and the device.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[32, 16], pl.FP32],
                b: pl.Tensor[[32, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                tile_a: pl.Tile[[32, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(a, [0, 0], [32, 16])
                tile_b: pl.Tile[[32, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(b, [0, 0], [32, 16])
                tile_c: pl.Tile[[32, 32], pl.FP32, pl.MemorySpace.Vec] = pl.concat(tile_a, tile_b)
                result: pl.Tensor[[32, 32], pl.FP32] = pl.store(tile_c, [0, 0], out)
                return result

        After = _run_pipeline(Before)
        bases = _collect_tile_memref_bases(After)

        assert bases["tile_c"] != bases["tile_a"], (
            "concat output must not reuse src0's buffer (tile.concat is not in-place safe)"
        )
        assert bases["tile_c"] != bases["tile_b"], (
            "concat output must not reuse src1's buffer (tile.concat is not in-place safe)"
        )

    def test_inplace_unsafe_op_no_producer_consumer_reuse(self):
        """tile.recip must NOT reuse its input's buffer."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[32, 32], pl.FP32],
                output: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                tile_a: pl.Tile[[32, 32], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [32, 32])
                tile_b: pl.Tile[[32, 32], pl.FP32, pl.MemorySpace.Vec] = pl.recip(tile_a)
                result: pl.Tensor[[32, 32], pl.FP32] = pl.store(tile_b, [0, 0], output)
                return result

        # tile_a uses mem_vec_2; tile_b uses mem_vec_3 (recip is inplace-unsafe).
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[32, 32], pl.FP32, pl.MemRef("mem_ddr_0", 0, 4096)],
                output: pl.Out[pl.Tensor[[32, 32], pl.FP32, pl.MemRef("mem_ddr_1", 0, 4096)]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 4096)
                mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 4096)
                tile_a: pl.Tile[[32, 32], pl.FP32, pl.MemRef(mem_vec_2, 0, 4096), pl.Mem.Vec] = pl.tile.load(
                    input_a, [0, 0], [32, 32], [32, 32]
                )
                tile_b: pl.Tile[[32, 32], pl.FP32, pl.MemRef(mem_vec_3, 0, 4096), pl.Mem.Vec] = pl.tile.recip(
                    tile_a
                )
                result: pl.Tensor[[32, 32], pl.FP32, pl.MemRef("mem_ddr_1", 0, 4096)] = pl.tile.store(
                    tile_b, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_move_output_must_not_alias_input(self):
        """tile.move's output must get a buffer distinct from its input.

        The TMOV intrinsic cannot execute with src == dst. ``tile.move`` is
        registered ``.not_inplace_safe()`` so MemoryReuse cannot colocate its
        output with the input; baked-address codegen rejects any explicit alias
        that bypasses memory planning.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[32, 32], pl.FP32],
                output: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                tile_a: pl.Tile[[32, 32], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [32, 32])
                tile_b: pl.Tile[[32, 32], pl.FP32, pl.MemorySpace.Vec] = pl.move(
                    tile_a, target_memory=pl.MemorySpace.Vec
                )
                result: pl.Tensor[[32, 32], pl.FP32] = pl.store(tile_b, [0, 0], output)
                return result

        After = _run_pipeline(Before)
        bases = _collect_tile_memref_bases(After)
        assert bases["tile_b"] != bases["tile_a"], (
            "move output must not reuse its input's buffer (tile.move is not in-place safe); "
            f"both bound to {bases['tile_a']}"
        )

    def test_inplace_unsafe_op_allows_non_producer_consumer_reuse(self):
        """tile.recip output must never share a buffer with its input.

        tile_a/tile_c/tile_x share mem_vec_4 (chain reuse — they're not
        consumed by tile_b's recip). tile_b uses mem_vec_7 (separate buffer
        because recip is inplace-unsafe w.r.t. tile_x).
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[32, 32], pl.FP32],
                input_c: pl.Tensor[[32, 32], pl.FP32],
                input_x: pl.Tensor[[32, 32], pl.FP32],
                output: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                tile_a: pl.Tile[[32, 32], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [32, 32])
                _s1: pl.Tensor[[32, 32], pl.FP32] = pl.store(tile_a, [0, 0], output)
                tile_c: pl.Tile[[32, 32], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_c, [0, 0], [32, 32])
                _s2: pl.Tensor[[32, 32], pl.FP32] = pl.store(tile_c, [0, 0], output)
                tile_x: pl.Tile[[32, 32], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_x, [0, 0], [32, 32])
                tile_b: pl.Tile[[32, 32], pl.FP32, pl.MemorySpace.Vec] = pl.recip(tile_x)
                result: pl.Tensor[[32, 32], pl.FP32] = pl.store(tile_b, [0, 0], output)
                return result

        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[32, 32], pl.FP32, pl.MemRef("mem_ddr_0", 0, 4096)],
                input_c: pl.Tensor[[32, 32], pl.FP32, pl.MemRef("mem_ddr_1", 0, 4096)],
                input_x: pl.Tensor[[32, 32], pl.FP32, pl.MemRef("mem_ddr_2", 0, 4096)],
                output: pl.Out[pl.Tensor[[32, 32], pl.FP32, pl.MemRef("mem_ddr_3", 0, 4096)]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                mem_vec_4: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 4096)
                mem_vec_7: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 4096)
                tile_a: pl.Tile[[32, 32], pl.FP32, pl.MemRef(mem_vec_4, 0, 4096), pl.Mem.Vec] = pl.tile.load(
                    input_a, [0, 0], [32, 32], [32, 32]
                )
                _s1: pl.Tensor[[32, 32], pl.FP32, pl.MemRef("mem_ddr_3", 0, 4096)] = pl.tile.store(
                    tile_a, [0, 0], output
                )
                tile_c: pl.Tile[[32, 32], pl.FP32, pl.MemRef(mem_vec_4, 0, 4096), pl.Mem.Vec] = pl.tile.load(
                    input_c, [0, 0], [32, 32], [32, 32]
                )
                _s2: pl.Tensor[[32, 32], pl.FP32, pl.MemRef("mem_ddr_3", 0, 4096)] = pl.tile.store(
                    tile_c, [0, 0], output
                )
                tile_x: pl.Tile[[32, 32], pl.FP32, pl.MemRef(mem_vec_4, 0, 4096), pl.Mem.Vec] = pl.tile.load(
                    input_x, [0, 0], [32, 32], [32, 32]
                )
                tile_b: pl.Tile[[32, 32], pl.FP32, pl.MemRef(mem_vec_7, 0, 4096), pl.Mem.Vec] = pl.tile.recip(
                    tile_x
                )
                result: pl.Tensor[[32, 32], pl.FP32, pl.MemRef("mem_ddr_3", 0, 4096)] = pl.tile.store(
                    tile_b, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_inplace_safe_op_allows_producer_consumer_reuse(self):
        """tile.add (inplace-safe) CAN reuse its input's buffer."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[32, 32], pl.FP32],
                output: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                tile_a: pl.Tile[[32, 32], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [32, 32])
                tile_b: pl.Tile[[32, 32], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_a, tile_a)
                result: pl.Tensor[[32, 32], pl.FP32] = pl.store(tile_b, [0, 0], output)
                return result

        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[32, 32], pl.FP32, pl.MemRef("mem_ddr_0", 0, 4096)],
                output: pl.Out[pl.Tensor[[32, 32], pl.FP32, pl.MemRef("mem_ddr_1", 0, 4096)]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 4096)
                tile_a: pl.Tile[[32, 32], pl.FP32, pl.MemRef(mem_vec_2, 0, 4096), pl.Mem.Vec] = pl.tile.load(
                    input_a, [0, 0], [32, 32], [32, 32]
                )
                tile_b: pl.Tile[[32, 32], pl.FP32, pl.MemRef(mem_vec_2, 0, 4096), pl.Mem.Vec] = pl.tile.add(
                    tile_a, tile_a
                )
                result: pl.Tensor[[32, 32], pl.FP32, pl.MemRef("mem_ddr_1", 0, 4096)] = pl.tile.store(
                    tile_b, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_ands_no_producer_consumer_reuse(self):
        """tile.ands must NOT reuse its input's buffer."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[32, 32], pl.INT32],
                output: pl.Out[pl.Tensor[[32, 32], pl.INT32]],
            ) -> pl.Tensor[[32, 32], pl.INT32]:
                tile_a: pl.Tile[[32, 32], pl.INT32, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [32, 32])
                tile_b: pl.Tile[[32, 32], pl.INT32, pl.MemorySpace.Vec] = pl.ands(tile_a, 255)
                result: pl.Tensor[[32, 32], pl.INT32] = pl.store(tile_b, [0, 0], output)
                return result

        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[32, 32], pl.INT32, pl.MemRef("mem_ddr_0", 0, 4096)],
                output: pl.Out[pl.Tensor[[32, 32], pl.INT32, pl.MemRef("mem_ddr_1", 0, 4096)]],
            ) -> pl.Tensor[[32, 32], pl.INT32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 4096)
                mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 4096)
                tile_a: pl.Tile[[32, 32], pl.INT32, pl.MemRef(mem_vec_2, 0, 4096), pl.Mem.Vec] = pl.tile.load(
                    input_a, [0, 0], [32, 32], [32, 32]
                )
                tile_b: pl.Tile[[32, 32], pl.INT32, pl.MemRef(mem_vec_3, 0, 4096), pl.Mem.Vec] = pl.tile.ands(
                    tile_a, 255
                )
                result: pl.Tensor[[32, 32], pl.INT32, pl.MemRef("mem_ddr_1", 0, 4096)] = pl.tile.store(
                    tile_b, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_xors_no_producer_consumer_reuse(self):
        """tile.xors must NOT reuse its input's buffer."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[32, 32], pl.INT32],
                input_b: pl.Tensor[[32, 32], pl.INT32],
                output: pl.Out[pl.Tensor[[32, 32], pl.INT32]],
            ) -> pl.Tensor[[32, 32], pl.INT32]:
                tile_a: pl.Tile[[32, 32], pl.INT32, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [32, 32])
                tile_tmp: pl.Tile[[32, 32], pl.INT32, pl.MemorySpace.Vec] = pl.load(input_b, [0, 0], [32, 32])
                tile_b: pl.Tile[[32, 32], pl.INT32, pl.MemorySpace.Vec] = pl.xors(tile_a, 255, tile_tmp)
                result: pl.Tensor[[32, 32], pl.INT32] = pl.store(tile_b, [0, 0], output)
                return result

        # tile_a, tile_tmp, tile_b each get their own buffer — xors is inplace-unsafe.
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[32, 32], pl.INT32, pl.MemRef("mem_ddr_0", 0, 4096)],
                input_b: pl.Tensor[[32, 32], pl.INT32, pl.MemRef("mem_ddr_1", 0, 4096)],
                output: pl.Out[pl.Tensor[[32, 32], pl.INT32, pl.MemRef("mem_ddr_2", 0, 4096)]],
            ) -> pl.Tensor[[32, 32], pl.INT32]:
                mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 4096)
                mem_vec_4: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 4096)
                mem_vec_5: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 4096)
                tile_a: pl.Tile[[32, 32], pl.INT32, pl.MemRef(mem_vec_3, 0, 4096), pl.Mem.Vec] = pl.tile.load(
                    input_a, [0, 0], [32, 32], [32, 32]
                )
                tile_tmp: pl.Tile[[32, 32], pl.INT32, pl.MemRef(mem_vec_4, 0, 4096), pl.Mem.Vec] = (
                    pl.tile.load(input_b, [0, 0], [32, 32], [32, 32])
                )
                tile_b: pl.Tile[[32, 32], pl.INT32, pl.MemRef(mem_vec_5, 0, 4096), pl.Mem.Vec] = pl.tile.xors(
                    tile_a, 255, tile_tmp
                )
                result: pl.Tensor[[32, 32], pl.INT32, pl.MemRef("mem_ddr_2", 0, 4096)] = pl.tile.store(
                    tile_b, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_xor_output_does_not_alias_sources_or_tmp(self):
        """TXOR decomposition requires four distinct live buffers."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[16, 16], pl.INT16],
                input_b: pl.Tensor[[16, 16], pl.INT16],
                input_tmp: pl.Tensor[[16, 16], pl.INT16],
                output: pl.Out[pl.Tensor[[16, 16], pl.INT16]],
            ) -> pl.Tensor[[16, 16], pl.INT16]:
                lhs: pl.Tile[[16, 16], pl.INT16, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [16, 16])
                rhs: pl.Tile[[16, 16], pl.INT16, pl.MemorySpace.Vec] = pl.load(input_b, [0, 0], [16, 16])
                tmp: pl.Tile[[16, 16], pl.INT16, pl.MemorySpace.Vec] = pl.load(input_tmp, [0, 0], [16, 16])
                dst: pl.Tile[[16, 16], pl.INT16, pl.MemorySpace.Vec] = pl.xor(lhs, rhs, tmp)
                return pl.store(dst, [0, 0], output)

        after = _run_pipeline(Before)
        bases = _collect_tile_memref_bases(after)
        for name in ("lhs", "rhs", "tmp", "dst"):
            assert name in bases, f"missing {name}; got {bases}"
        assert len({bases["lhs"], bases["rhs"], bases["tmp"], bases["dst"]}) == 4

    def test_inplace_unsafe_two_level_transitive_chain(self):
        """tile.recip must not reuse a buffer occupied by its input via a two-level chain.

        tile_a/tile_b/tile_x/tile_c all share mem_vec_3 (chain reuse).
        tile_d uses mem_vec_6 — recip(tile_d) cannot reuse tile_d's buffer.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[32, 32], pl.FP32],
                input_u: pl.Tensor[[32, 32], pl.FP32],
                output: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                tile_a: pl.Tile[[32, 32], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [32, 32])
                tile_b: pl.Tile[[32, 32], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_a, tile_a)
                _s1: pl.Tensor[[32, 32], pl.FP32] = pl.store(tile_b, [0, 0], output)
                tile_u: pl.Tile[[32, 32], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_u, [0, 0], [32, 32])
                tile_d: pl.Tile[[32, 32], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_u, tile_u)
                _s2: pl.Tensor[[32, 32], pl.FP32] = pl.store(tile_u, [0, 0], output)
                tile_c: pl.Tile[[32, 32], pl.FP32, pl.MemorySpace.Vec] = pl.recip(tile_d)
                result: pl.Tensor[[32, 32], pl.FP32] = pl.store(tile_c, [0, 0], output)
                return result

        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[32, 32], pl.FP32, pl.MemRef("mem_ddr_0", 0, 4096)],
                input_u: pl.Tensor[[32, 32], pl.FP32, pl.MemRef("mem_ddr_1", 0, 4096)],
                output: pl.Out[pl.Tensor[[32, 32], pl.FP32, pl.MemRef("mem_ddr_2", 0, 4096)]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 4096)
                mem_vec_6: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 4096)
                tile_a: pl.Tile[[32, 32], pl.FP32, pl.MemRef(mem_vec_3, 0, 4096), pl.Mem.Vec] = pl.tile.load(
                    input_a, [0, 0], [32, 32], [32, 32]
                )
                tile_b: pl.Tile[[32, 32], pl.FP32, pl.MemRef(mem_vec_3, 0, 4096), pl.Mem.Vec] = pl.tile.add(
                    tile_a, tile_a
                )
                _s1: pl.Tensor[[32, 32], pl.FP32, pl.MemRef("mem_ddr_2", 0, 4096)] = pl.tile.store(
                    tile_b, [0, 0], output
                )
                tile_u: pl.Tile[[32, 32], pl.FP32, pl.MemRef(mem_vec_3, 0, 4096), pl.Mem.Vec] = pl.tile.load(
                    input_u, [0, 0], [32, 32], [32, 32]
                )
                tile_d: pl.Tile[[32, 32], pl.FP32, pl.MemRef(mem_vec_6, 0, 4096), pl.Mem.Vec] = pl.tile.add(
                    tile_u, tile_u
                )
                _s2: pl.Tensor[[32, 32], pl.FP32, pl.MemRef("mem_ddr_2", 0, 4096)] = pl.tile.store(
                    tile_u, [0, 0], output
                )
                tile_c: pl.Tile[[32, 32], pl.FP32, pl.MemRef(mem_vec_3, 0, 4096), pl.Mem.Vec] = pl.tile.recip(
                    tile_d
                )
                result: pl.Tensor[[32, 32], pl.FP32, pl.MemRef("mem_ddr_2", 0, 4096)] = pl.tile.store(
                    tile_c, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))


class TestYieldFixup:
    """Yield fixup for ForStmt and IfStmt -- ensuring loop-carry and return variables share correct MemRef."""

    def test_producer_retyped_to_iter_arg_buffer(self):
        """The yield producer is retyped directly to the iter_arg's MemRef
        (no tile.move inserted). Intermediate 'extra_0' keeps its own buffer.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                init_0: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_tensor, [0, 0], [64, 64]
                )
                for _i, (acc_0,) in pl.range(0, 4, init_values=(init_0,)):
                    extra_0: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(acc_0, acc_0)
                    next_0: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(extra_0, acc_0)
                    out_0 = pl.yield_(next_0)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(out_0, [0, 0], output)
                return result

        # init_0/acc_0/next_0/out_0 all share mem_vec_2 (the iter_arg buffer).
        # The retargeter places next_0 directly on mem_vec_2; extra_0 (not the
        # yield value) keeps its own buffer mem_vec_3. No tile.move is needed.
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                init_0: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_tensor, [0, 0], [64, 64], [64, 64]
                )
                for _i, (acc_0,) in pl.range(4, init_values=(init_0,)):
                    extra_0: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.add(acc_0, acc_0)
                    )
                    next_0: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.add(extra_0, acc_0)
                    )
                    out_0: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.yield_(
                        next_0
                    )
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    out_0, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_simple_loop_memrefs_unified(self):
        """Simple loop: iter_arg/initValue/return_var/next_0 all land in a
        single MemRef. The retargeter retypes next_0 directly, so no
        intermediate buffer or tile.move is needed.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                init_0: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_tensor, [0, 0], [64, 64]
                )
                for _i, (acc_0,) in pl.range(0, 4, init_values=(init_0,)):
                    next_0: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(acc_0, acc_0)
                    out_0 = pl.yield_(next_0)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(out_0, [0, 0], output)
                return result

        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                init_0: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_tensor, [0, 0], [64, 64], [64, 64]
                )
                for _i, (acc_0,) in pl.range(4, init_values=(init_0,)):
                    next_0: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.add(acc_0, acc_0)
                    )
                    out_0: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.yield_(
                        next_0
                    )
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    out_0, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_multiple_iter_args_producers_retyped_independently(self):
        """With 2 iter_args, the retargeter retypes each yield producer
        directly to its own iter_arg buffer. Intermediate chains share a
        single scratch buffer.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                init_0: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_tensor, [0, 0], [64, 64]
                )
                init_1: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_tensor, [0, 0], [64, 64]
                )
                for _i, (acc_0, acc_1) in pl.range(0, 4, init_values=(init_0, init_1)):
                    extra_0: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(acc_0, acc_0)
                    next_0: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(extra_0, acc_0)
                    extra_1: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(acc_1, acc_1)
                    next_1: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(extra_1, acc_1)
                    out_0, _out_1 = pl.yield_(next_0, next_1)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(out_0, [0, 0], output)
                return result

        # init_0 -> mem_vec_2 and init_1 -> mem_vec_3 (loop-carry buffers).
        # next_0/next_1 retyped directly to mem_vec_2/mem_vec_3; extra_0 and
        # extra_1 share a single scratch buffer mem_vec_4. No tile.move ops.
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_4: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                init_0: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_tensor, [0, 0], [64, 64], [64, 64]
                )
                init_1: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_tensor, [0, 0], [64, 64], [64, 64]
                )
                for _i, (acc_0, acc_1) in pl.range(4, init_values=(init_0, init_1)):
                    extra_0: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_4, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.add(acc_0, acc_0)
                    )
                    next_0: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.add(extra_0, acc_0)
                    )
                    extra_1: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_4, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.add(acc_1, acc_1)
                    )
                    next_1: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.add(extra_1, acc_1)
                    )
                    out_0, _out_1 = pl.yield_(next_0, next_1)
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    out_0, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_if_stmt_return_var_memref_patched(self):
        """tile_b/tile_c reuse tile_a's MemRef; if_result picks up the patched MemRef."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32],
                cond_param: pl.Scalar[pl.INDEX],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_tensor, [0, 0], [64, 64]
                )
                _: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_a, [0, 0], output)
                if cond_param < 2:
                    tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                        input_tensor, [0, 0], [64, 64]
                    )
                    if_result = pl.yield_(tile_b)
                else:
                    tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                        input_tensor, [0, 0], [64, 64]
                    )
                    if_result = pl.yield_(tile_c)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(if_result, [0, 0], output)
                return result

        # tile_a is dead before the IfStmt, so tile_b/tile_c both reuse mem_vec_2.
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                cond_param: pl.Scalar[pl.INDEX],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_tensor, [0, 0], [64, 64], [64, 64]
                )
                _: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    tile_a, [0, 0], output
                )
                if cond_param < 2:
                    tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.load(
                            input_tensor,
                            [0, 0],
                            [64, 64],
                            [64, 64],
                        )
                    )
                    if_result: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = (
                        pl.yield_(tile_b)
                    )
                else:
                    tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.load(
                            input_tensor,
                            [0, 0],
                            [64, 64],
                            [64, 64],
                        )
                    )
                    if_result: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = (
                        pl.yield_(tile_c)
                    )
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    if_result, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_if_phi_arm_yielding_iter_arg_still_copies_into_the_phi_buffer(self):
        """Every arm of an if-phi must write the phi's buffer, IterArg arms included.

        ``tile.mrgsort_format1`` is ``.not_inplace_safe()`` and reads
        ``tile_iter``, so the retargeter declines to place ``merged`` on the
        carry buffer (see ``test_retargeter_declines_for_not_inplace_safe_op``)
        and the phi lands on its own ``mem_vec_6``.  The ``else`` arm yields the
        loop's ``tile_iter`` unchanged -- an ``IterArg``, which has its own
        ObjectKind and is *not* matched by ``As<Var>``.  Skipping it left
        ``mem_vec_6`` unwritten whenever the ``else`` arm ran, and the carry
        writeback below then copied that stale buffer back onto the carry,
        silently destroying the loop-carried value.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                src_tensor: pl.Tensor[[1, 2048], pl.FP32],
                idx_tensor: pl.Tensor[[1, 2048], pl.UINT32],
                val_output: pl.Out[pl.Tensor[[1, 2048], pl.FP32]],
            ) -> pl.Tensor[[1, 2048], pl.FP32]:
                # This pipeline stops before InferTileMemorySpace, so an unset space --
                # which since #2475 means "the compiler places it" -- is never resolved,
                # and an Opaque function has no on-chip memory to place it in. Name it on
                # the loads; the tiles derived from them take their space from their inputs.
                src_tile: pl.Tile[[1, 2048], pl.FP32] = pl.load(
                    src_tensor, [0, 0], [1, 2048], target_memory=pl.Mem.Vec
                )
                idx_tile: pl.Tile[[1, 2048], pl.UINT32] = pl.load(
                    idx_tensor, [0, 0], [1, 2048], target_memory=pl.Mem.Vec
                )
                sorted_tile: pl.Tile[[1, 4096], pl.FP32] = pl.tile.sort32(src_tile, idx_tile)
                for i, (tile_iter,) in pl.range(3, init_values=(sorted_tile,)):
                    if i >= 1:
                        merged: pl.Tile[[1, 4096], pl.FP32] = pl.tile.mrgsort(tile_iter, block_len=64)
                        phi = pl.yield_(merged)
                    else:
                        phi = pl.yield_(tile_iter)
                    result = pl.yield_(phi)
                vals: pl.Tile[[1, 2048], pl.FP32] = pl.tile.gather_mask(
                    result, mask_pattern=pl.tile.MaskPattern.P0101
                )
                out_val: pl.Tensor[[1, 2048], pl.FP32] = pl.store(vals, [0, 0], val_output)
                return out_val

        # sorted_tile/tile_iter/result live on the carry buffer mem_vec_5; the
        # phi lives on mem_vec_6.  Both arms write mem_vec_6 -- the then arm
        # through mrgsort, the else arm through tile_iter_mv -- before phi_mv
        # copies it back onto the carry.
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                src_tensor: pl.Tensor[[1, 2048], pl.FP32, pl.MemRef("mem_ddr_0", 0, 8192)],
                idx_tensor: pl.Tensor[[1, 2048], pl.UINT32, pl.MemRef("mem_ddr_1", 0, 8192)],
                val_output: pl.Out[pl.Tensor[[1, 2048], pl.FP32, pl.MemRef("mem_ddr_2", 0, 8192)]],
            ) -> pl.Tensor[[1, 2048], pl.FP32]:
                mem_vec_4: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 8192)
                mem_vec_5: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_6: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                src_tile: pl.Tile[
                    [1, 2048], pl.FP32, pl.MemRef(mem_vec_6, pl.const(0, pl.INDEX), 8192), pl.Mem.Vec
                ] = pl.tile.load(src_tensor, [0, 0], [1, 2048], [1, 2048], target_memory=pl.Mem.Vec)
                idx_tile: pl.Tile[[1, 2048], pl.UINT32, pl.MemRef(mem_vec_4, 0, 8192), pl.Mem.Vec] = (
                    pl.tile.load(idx_tensor, [0, 0], [1, 2048], [1, 2048], target_memory=pl.Mem.Vec)
                )
                sorted_tile: pl.Tile[[1, 4096], pl.FP32, pl.MemRef(mem_vec_5, 0, 16384), pl.Mem.Vec] = (
                    pl.tile.sort32(src_tile, idx_tile)
                )
                for i, (tile_iter,) in pl.range(3, init_values=(sorted_tile,)):
                    if i >= 1:
                        merged: pl.Tile[[1, 4096], pl.FP32, pl.MemRef(mem_vec_6, 0, 16384), pl.Mem.Vec] = (
                            pl.tile.mrgsort(tile_iter, block_len=64)
                        )
                        phi: pl.Tile[[1, 4096], pl.FP32, pl.MemRef(mem_vec_6, 0, 16384), pl.Mem.Vec] = (
                            pl.yield_(merged)
                        )
                    else:
                        tile_iter_mv: pl.Tile[
                            [1, 4096], pl.FP32, pl.MemRef(mem_vec_6, 0, 16384), pl.Mem.Vec
                        ] = pl.tile.move(tile_iter, target_memory=pl.Mem.Vec)
                        phi: pl.Tile[[1, 4096], pl.FP32, pl.MemRef(mem_vec_6, 0, 16384), pl.Mem.Vec] = (
                            pl.yield_(tile_iter_mv)
                        )
                    phi_mv: pl.Tile[[1, 4096], pl.FP32, pl.MemRef(mem_vec_5, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.move(phi, target_memory=pl.Mem.Vec)
                    )
                    result: pl.Tile[[1, 4096], pl.FP32, pl.MemRef(mem_vec_5, 0, 16384), pl.Mem.Vec] = (
                        pl.yield_(phi_mv)
                    )
                vals: pl.Tile[
                    [1, 2048], pl.FP32, pl.MemRef(mem_vec_6, pl.const(0, pl.INDEX), 8192), pl.Mem.Vec
                ] = pl.tile.gather_mask(result, mask_pattern=pl.tile.MaskPattern.P0101)
                out_val: pl.Tensor[[1, 2048], pl.FP32, pl.MemRef("mem_ddr_2", 0, 8192)] = pl.tile.store(
                    vals, [0, 0], val_output
                )
                return out_val

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))
        _assert_if_phi_arms_write_the_phi_buffer(After)

    def test_if_phi_arm_yielding_iter_arg_makes_the_carry_buffer_canonical(self):
        """Mirror of the test above: the *then* arm is the one yielding the IterArg.

        YieldFixup only ever inserts its reconciling move into the ``else`` arm,
        so the then arm's buffer is the canonical one.  When that arm yields the
        carry unchanged the phi lands on the carry buffer itself, the ``else``
        arm's producer is copied into it, and the loop-carry writeback drops out
        because the phi already is the carry.  Skipping the IterArg arm instead
        put the phi on the else arm's buffer and left it unwritten whenever the
        then arm ran.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                src_tensor: pl.Tensor[[1, 2048], pl.FP32],
                idx_tensor: pl.Tensor[[1, 2048], pl.UINT32],
                val_output: pl.Out[pl.Tensor[[1, 2048], pl.FP32]],
            ) -> pl.Tensor[[1, 2048], pl.FP32]:
                # This pipeline stops before InferTileMemorySpace, so an unset space --
                # which since #2475 means "the compiler places it" -- is never resolved,
                # and an Opaque function has no on-chip memory to place it in. Name it on
                # the loads; the tiles derived from them take their space from their inputs.
                src_tile: pl.Tile[[1, 2048], pl.FP32] = pl.load(
                    src_tensor, [0, 0], [1, 2048], target_memory=pl.Mem.Vec
                )
                idx_tile: pl.Tile[[1, 2048], pl.UINT32] = pl.load(
                    idx_tensor, [0, 0], [1, 2048], target_memory=pl.Mem.Vec
                )
                sorted_tile: pl.Tile[[1, 4096], pl.FP32] = pl.tile.sort32(src_tile, idx_tile)
                for i, (tile_iter,) in pl.range(3, init_values=(sorted_tile,)):
                    if i < 1:
                        phi = pl.yield_(tile_iter)
                    else:
                        merged: pl.Tile[[1, 4096], pl.FP32] = pl.tile.mrgsort(tile_iter, block_len=64)
                        phi = pl.yield_(merged)
                    result = pl.yield_(phi)
                vals: pl.Tile[[1, 2048], pl.FP32] = pl.tile.gather_mask(
                    result, mask_pattern=pl.tile.MaskPattern.P0101
                )
                out_val: pl.Tensor[[1, 2048], pl.FP32] = pl.store(vals, [0, 0], val_output)
                return out_val

        # The phi shares the carry buffer mem_vec_5, so `merged` is copied into
        # it and no separate carry writeback is emitted before the loop yield.
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                src_tensor: pl.Tensor[[1, 2048], pl.FP32, pl.MemRef("mem_ddr_0", 0, 8192)],
                idx_tensor: pl.Tensor[[1, 2048], pl.UINT32, pl.MemRef("mem_ddr_1", 0, 8192)],
                val_output: pl.Out[pl.Tensor[[1, 2048], pl.FP32, pl.MemRef("mem_ddr_2", 0, 8192)]],
            ) -> pl.Tensor[[1, 2048], pl.FP32]:
                mem_vec_4: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 8192)
                mem_vec_5: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_6: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                src_tile: pl.Tile[
                    [1, 2048], pl.FP32, pl.MemRef(mem_vec_6, pl.const(0, pl.INDEX), 8192), pl.Mem.Vec
                ] = pl.tile.load(src_tensor, [0, 0], [1, 2048], [1, 2048], target_memory=pl.Mem.Vec)
                idx_tile: pl.Tile[[1, 2048], pl.UINT32, pl.MemRef(mem_vec_4, 0, 8192), pl.Mem.Vec] = (
                    pl.tile.load(idx_tensor, [0, 0], [1, 2048], [1, 2048], target_memory=pl.Mem.Vec)
                )
                sorted_tile: pl.Tile[[1, 4096], pl.FP32, pl.MemRef(mem_vec_5, 0, 16384), pl.Mem.Vec] = (
                    pl.tile.sort32(src_tile, idx_tile)
                )
                for i, (tile_iter,) in pl.range(3, init_values=(sorted_tile,)):
                    if i < 1:
                        phi: pl.Tile[[1, 4096], pl.FP32, pl.MemRef(mem_vec_5, 0, 16384), pl.Mem.Vec] = (
                            pl.yield_(tile_iter)
                        )
                    else:
                        merged: pl.Tile[[1, 4096], pl.FP32, pl.MemRef(mem_vec_6, 0, 16384), pl.Mem.Vec] = (
                            pl.tile.mrgsort(tile_iter, block_len=64)
                        )
                        merged_mv: pl.Tile[[1, 4096], pl.FP32, pl.MemRef(mem_vec_5, 0, 16384), pl.Mem.Vec] = (
                            pl.tile.move(merged, target_memory=pl.Mem.Vec)
                        )
                        phi: pl.Tile[[1, 4096], pl.FP32, pl.MemRef(mem_vec_5, 0, 16384), pl.Mem.Vec] = (
                            pl.yield_(merged_mv)
                        )
                    result: pl.Tile[[1, 4096], pl.FP32, pl.MemRef(mem_vec_5, 0, 16384), pl.Mem.Vec] = (
                        pl.yield_(phi)
                    )
                vals: pl.Tile[
                    [1, 2048], pl.FP32, pl.MemRef(mem_vec_6, pl.const(0, pl.INDEX), 8192), pl.Mem.Vec
                ] = pl.tile.gather_mask(result, mask_pattern=pl.tile.MaskPattern.P0101)
                out_val: pl.Tensor[[1, 2048], pl.FP32, pl.MemRef("mem_ddr_2", 0, 8192)] = pl.tile.store(
                    vals, [0, 0], val_output
                )
                return out_val

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))
        _assert_if_phi_arms_write_the_phi_buffer(After)

    def test_carry_writebacks_run_before_they_are_overwritten(self):
        """A carry rename must be read before a sibling carry overwrites its buffer.

        ``prev = cur`` renames the first carry, so after identity-copy
        normalization it *is* ``cur``'s buffer. Emitting the writebacks in
        iter_arg order would store ``grown`` into that buffer first and leave the
        second writeback reading the value it just replaced -- the shift register
        would carry ``prev == cur`` ([#2481]). Ordering the copies against each
        other puts ``shifted_mv`` first; no scratch buffer is needed because the
        conflict is one-directional.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                head_0: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_tensor, [0, 0], [64, 64]
                )
                tail_0: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_tensor, [0, 0], [64, 64]
                )
                for _i, (cur, prev) in pl.range(0, 4, init_values=(head_0, tail_0)):
                    shifted: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = cur
                    grown: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(cur, prev)
                    _keep: pl.Tensor[[64, 64], pl.FP32] = pl.store(cur, [0, 0], output)
                    r_cur, r_prev = pl.yield_(grown, shifted)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(r_prev, [0, 0], output)
                return result

        # shifted (on cur's buffer mem_vec_2) is copied into prev's buffer before
        # grown overwrites mem_vec_2 -- the reverse of iter_arg order.
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_5: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                head_0: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_tensor, [0, 0], [64, 64], [64, 64]
                )
                tail_0: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_tensor, [0, 0], [64, 64], [64, 64]
                )
                for _i, (cur, prev) in pl.range(4, init_values=(head_0, tail_0)):
                    shifted: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = cur
                    grown: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_5, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.add(cur, prev)
                    )
                    _keep: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                        cur, [0, 0], output
                    )
                    shifted_mv: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.move(shifted, target_memory=pl.Mem.Vec)
                    )
                    grown_mv: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.move(grown, target_memory=pl.Mem.Vec)
                    )
                    r_cur, r_prev = pl.yield_(grown_mv, shifted_mv)
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    r_prev, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))
        _assert_carry_writebacks_do_not_clobber(After)

    def test_carry_writeback_cycle_is_broken_with_a_spill_buffer(self):
        """A carry swap has no valid copy order, so one side is spilled first.

        ``cur, prev = prev, cur`` makes each carry's value live in the other's
        buffer, so whichever writeback runs first destroys the other's source. One
        member is copied into a scratch buffer ahead of both writebacks and its
        own writeback then reads the scratch -- the standard parallel-copy cycle
        break. Without it both carries ended up holding the old ``prev``.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                head_0: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_tensor, [0, 0], [64, 64]
                )
                tail_0: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_tensor, [0, 0], [64, 64]
                )
                for _i, (cur, prev) in pl.range(0, 4, init_values=(head_0, tail_0)):
                    swap_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = prev
                    swap_b: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = cur
                    _keep: pl.Tensor[[64, 64], pl.FP32] = pl.store(cur, [0, 0], output)
                    r_cur, r_prev = pl.yield_(swap_a, swap_b)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(r_prev, [0, 0], output)
                return result

        # swap_a (old prev) is parked in the spill buffer, prev's buffer then takes
        # the old cur, and the spill finally lands in cur's buffer.
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_carry_spill_0: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                head_0: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_tensor, [0, 0], [64, 64], [64, 64]
                )
                tail_0: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_tensor, [0, 0], [64, 64], [64, 64]
                )
                for _i, (cur, prev) in pl.range(4, init_values=(head_0, tail_0)):
                    swap_a: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = prev
                    swap_b: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = cur
                    _keep: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                        cur, [0, 0], output
                    )
                    swap_a_mv: pl.Tile[
                        [64, 64], pl.FP32, pl.MemRef(mem_vec_carry_spill_0, 0, 16384), pl.Mem.Vec
                    ] = pl.tile.move(swap_a, target_memory=pl.Mem.Vec)
                    swap_b_mv: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.move(swap_b, target_memory=pl.Mem.Vec)
                    )
                    swap_a_mv_mv: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.move(swap_a_mv, target_memory=pl.Mem.Vec)
                    )
                    r_cur, r_prev = pl.yield_(swap_a_mv_mv, swap_b_mv)
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    r_prev, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))
        _assert_carry_writebacks_do_not_clobber(After)

    def test_carry_writeback_distinguishes_slots_of_one_allocation(self):
        """Two slots of one ``pl.MemRef(slots=2)`` are distinct carry buffers.

        Comparing carries by allocation makes slot 0 and slot 1 look like the same
        storage, so the swap's copies were dropped as unnecessary and both carries
        kept their initial values for the whole loop. They share a base Ptr but
        occupy disjoint byte ranges, so the swap needs the same spill-and-copy
        treatment it gets on separate allocations.
        """
        slots = pl.MemRef(slots=2)

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                head_0: pl.Tile[[64, 64], pl.FP32, slots[0], pl.Mem.Vec] = pl.load(
                    input_tensor, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                tail_0: pl.Tile[[64, 64], pl.FP32, slots[1], pl.Mem.Vec] = pl.load(
                    input_tensor, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                for _i, (cur, prev) in pl.range(0, 4, init_values=(head_0, tail_0)):
                    swap_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = prev
                    swap_b: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = cur
                    _keep: pl.Tensor[[64, 64], pl.FP32] = pl.store(cur, [0, 0], output)
                    r_cur, r_prev = pl.yield_(swap_a, swap_b)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(r_prev, [0, 0], output)
                return result

        After = _run_pipeline(Before)
        _assert_carry_yield_lands_in_its_buffer(After)
        _assert_carry_writebacks_do_not_clobber(After)
        # The swap is a cycle, so one side parks in a scratch buffer first. Without
        # it the two slots would just overwrite each other in whichever order ran.
        assert _count_tile_moves_in_loops(After) == 3, "expected a spill plus both carry writebacks"

    def test_while_column_swap_writes_back_distinct_slots(self):
        """Each FP32 column has a fixed slot. Swapping the carries needs one spill."""
        slots = pl.MemRef(slots=2)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[8, 2], pl.FP32],
                n: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[8, 1], pl.FP32]],
            ):
                left: pl.Tile[[8, 1], pl.FP32, slots[0], pl.Mem.Vec] = pl.load(src, [0, 0], [8, 1])
                right: pl.Tile[[8, 1], pl.FP32, slots[1], pl.Mem.Vec] = pl.load(src, [0, 1], [8, 1])
                for i, cur, prev in pl.while_(init_values=(0, left, right)):
                    pl.cond(i < n)
                    _last, final, _other = pl.yield_(i + 1, prev, cur)
                return pl.store(final, [0, 0], out)

        after = _run_pipeline(Before)
        assert _count_carry_spill_buffers(after) == 1

    def test_nested_loop_carry_seeded_from_an_outer_iter_arg_is_written_back(self):
        """An inner loop seeded from the enclosing loop's carry still needs its copy.

        ``inner``'s initValue is the outer loop's ``IterArg``, whose own ObjectKind
        ``As<Var>`` does not match, so the inner carry was skipped entirely and its
        result never reached the buffer the outer loop reads. ``mrgsort`` is
        ``.not_inplace_safe()``, so the retargeter cannot place ``grown`` on that
        buffer either and a real ``tile.move`` is required.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                src_tensor: pl.Tensor[[1, 2048], pl.FP32],
                idx_tensor: pl.Tensor[[1, 2048], pl.UINT32],
                val_output: pl.Out[pl.Tensor[[1, 2048], pl.FP32]],
            ) -> pl.Tensor[[1, 2048], pl.FP32]:
                src_tile: pl.Tile[[1, 2048], pl.FP32] = pl.load(
                    src_tensor, [0, 0], [1, 2048], target_memory=pl.Mem.Vec
                )
                idx_tile: pl.Tile[[1, 2048], pl.UINT32] = pl.load(
                    idx_tensor, [0, 0], [1, 2048], target_memory=pl.Mem.Vec
                )
                seed: pl.Tile[[1, 4096], pl.FP32] = pl.tile.sort32(src_tile, idx_tile)
                for _o, (outer,) in pl.range(0, 2, init_values=(seed,)):
                    for _i, (inner,) in pl.range(0, 3, init_values=(outer,)):
                        grown: pl.Tile[[1, 4096], pl.FP32] = pl.tile.mrgsort(inner, block_len=64)
                        r_inner = pl.yield_(grown)
                    r_outer = pl.yield_(r_inner)
                vals: pl.Tile[[1, 2048], pl.FP32] = pl.tile.gather_mask(
                    r_outer, mask_pattern=pl.tile.MaskPattern.P0101
                )
                out_val: pl.Tensor[[1, 2048], pl.FP32] = pl.store(vals, [0, 0], val_output)
                return out_val

        # `grown` lands on its own mem_vec_6; grown_mv copies it into the carry
        # buffer mem_vec_5 that both loops read.
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                src_tensor: pl.Tensor[[1, 2048], pl.FP32, pl.MemRef("mem_ddr_0", 0, 8192)],
                idx_tensor: pl.Tensor[[1, 2048], pl.UINT32, pl.MemRef("mem_ddr_1", 0, 8192)],
                val_output: pl.Out[pl.Tensor[[1, 2048], pl.FP32, pl.MemRef("mem_ddr_2", 0, 8192)]],
            ) -> pl.Tensor[[1, 2048], pl.FP32]:
                mem_vec_4: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 8192)
                mem_vec_5: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_6: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                src_tile: pl.Tile[
                    [1, 2048], pl.FP32, pl.MemRef(mem_vec_6, pl.const(0, pl.INDEX), 8192), pl.Mem.Vec
                ] = pl.tile.load(src_tensor, [0, 0], [1, 2048], [1, 2048], target_memory=pl.Mem.Vec)
                idx_tile: pl.Tile[[1, 2048], pl.UINT32, pl.MemRef(mem_vec_4, 0, 8192), pl.Mem.Vec] = (
                    pl.tile.load(idx_tensor, [0, 0], [1, 2048], [1, 2048], target_memory=pl.Mem.Vec)
                )
                seed: pl.Tile[[1, 4096], pl.FP32, pl.MemRef(mem_vec_5, 0, 16384), pl.Mem.Vec] = (
                    pl.tile.sort32(src_tile, idx_tile)
                )
                for _o, (outer,) in pl.range(2, init_values=(seed,)):
                    for _i, (inner,) in pl.range(3, init_values=(outer,)):
                        grown: pl.Tile[[1, 4096], pl.FP32, pl.MemRef(mem_vec_6, 0, 16384), pl.Mem.Vec] = (
                            pl.tile.mrgsort(inner, block_len=64)
                        )
                        grown_mv: pl.Tile[[1, 4096], pl.FP32, pl.MemRef(mem_vec_5, 0, 16384), pl.Mem.Vec] = (
                            pl.tile.move(grown, target_memory=pl.Mem.Vec)
                        )
                        r_inner: pl.Tile[[1, 4096], pl.FP32, pl.MemRef(mem_vec_5, 0, 16384), pl.Mem.Vec] = (
                            pl.yield_(grown_mv)
                        )
                    r_outer: pl.Tile[[1, 4096], pl.FP32, pl.MemRef(mem_vec_5, 0, 16384), pl.Mem.Vec] = (
                        pl.yield_(r_inner)
                    )
                vals: pl.Tile[
                    [1, 2048], pl.FP32, pl.MemRef(mem_vec_6, pl.const(0, pl.INDEX), 8192), pl.Mem.Vec
                ] = pl.tile.gather_mask(r_outer, mask_pattern=pl.tile.MaskPattern.P0101)
                out_val: pl.Tensor[[1, 2048], pl.FP32, pl.MemRef("mem_ddr_2", 0, 8192)] = pl.tile.store(
                    vals, [0, 0], val_output
                )
                return out_val

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))
        _assert_carry_yield_lands_in_its_buffer(After)

    def test_carry_held_in_one_dynamic_slot_needs_no_copy(self):
        """A carry that never leaves its runtime slot must not be copied onto itself.

        `buf[k % 2]` is written at two sites, so the two byte offsets are
        structurally identical trees but distinct objects. Comparing them by
        pointer identity called them different addresses and produced a
        `tile.move` whose source and destination are the same bytes -- rejected
        outright in Acc, an overlapping copy anywhere else.
        """
        buf = pl.MemRef(slots=2)

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
                k: pl.Scalar[pl.INT32],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                seed: pl.Tile[[64, 64], pl.FP32, buf[k % 2], pl.Mem.Vec] = pl.load(
                    input_tensor, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                for _i, (acc,) in pl.range(0, 4, init_values=(seed,)):
                    nxt: pl.Tile[[64, 64], pl.FP32, buf[k % 2], pl.Mem.Vec] = pl.add(acc, acc)
                    r = pl.yield_(nxt)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(r, [0, 0], output)
                return result

        After = _run_pipeline(Before)
        assert _count_tile_moves_in_loops(After) == 0, "a carry that stays in its slot needs no copy"
        _assert_carry_yield_lands_in_its_buffer(After)

    def test_independent_carry_cycles_each_cost_one_spill(self):
        """Two disjoint swaps break with one scratch buffer each, in a single pass.

        Each swap is its own cycle, so exactly one member of each has to be
        parked. Victims come from the residual graph's strongly connected
        components, which both names real cycle members and finds every cycle in
        one traversal -- scanning for "any node that still has an outgoing edge"
        instead would rescan the whole set once per cycle.

        This covers several single-cycle components. Several cycles sharing a node
        inside *one* component is handled too (CycleVictims re-decomposes what is
        left of a component after each spill), but is not exercised here: a copy
        reads one source, so it takes a source spanning two carry slots at once to
        give any node a second outgoing edge, and that has no spelling in the DSL
        that survives to this pass.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                a0: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_tensor, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                b0: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_tensor, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                c0: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_tensor, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                d0: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_tensor, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                for _i, (pa, pb, pc, pd) in pl.range(0, 4, init_values=(a0, b0, c0, d0)):
                    sa: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pb
                    sb: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pa
                    sc: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pd
                    sd: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pc
                    _keep: pl.Tensor[[64, 64], pl.FP32] = pl.store(pa, [0, 0], output)
                    _keep2: pl.Tensor[[64, 64], pl.FP32] = pl.store(pc, [0, 0], output)
                    ra, rb, rc, rd = pl.yield_(sa, sb, sc, sd)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(rd, [0, 0], output)
                return result

        After = _run_pipeline(Before)
        # One scratch buffer per swap, and no more: four writebacks plus two spills.
        assert _count_carry_spill_buffers(After) == 2, "expected exactly one spill per cycle"
        assert _count_tile_moves_in_loops(After) == 6, "expected four writebacks plus two spills"
        _assert_carry_yield_lands_in_its_buffer(After)
        _assert_carry_writebacks_do_not_clobber(After)

    def test_carries_sharing_one_buffer_are_rejected(self):
        """Two carries seeded from one tile share a buffer, which no order can save.

        ``prev`` and ``cur`` are both initialised from ``seed``, so both carries
        *are* ``seed``'s buffer and one iteration cannot preserve both. Report it
        against the loop, where the carries still have names, rather than leaving
        codegen to reject the degenerate self-copy it eventually produces.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                seed: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_tensor, [0, 0], [64, 64])
                for _i, (cur, prev) in pl.range(0, 4, init_values=(seed, seed)):
                    shifted: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = cur
                    grown: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(cur, prev)
                    _keep: pl.Tensor[[64, 64], pl.FP32] = pl.store(cur, [0, 0], output)
                    r_cur, r_prev = pl.yield_(grown, shifted)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(r_prev, [0, 0], output)
                return result

        with pytest.raises(ValueError, match="share the same on-chip buffer"):
            _run_pipeline(Before)

    def test_divergent_acc_phi_rejects_acc_to_acc_move(self):
        """YieldFixup must not manufacture an unsupported Acc-to-Acc copy.

        The divergent phi cannot be safely coalesced because one seed is
        produced before the branch. Reject it before codegen rather than emit a
        type-correct ``tile.move`` that PTOAS cannot lower for distinct L0C
        buffers.
        """
        with pytest.raises(InternalError, match="cannot reconcile divergent L0C accumulator buffers"):
            _run_pipeline(_divergent_acc_phi_program())


class TestNestedCarryLifetimeCarrier:
    """A nested loop's carry init is the *enclosing* loop's IterArg.

    `RegisterReturnVars` maps each return_var onto the variable that owns the
    carried buffer, so that a use of the return_var keeps that buffer alive.
    An IterArg owns no buffer of its own -- like return_vars, iter-args are
    deliberately absent from `ordered_defs_` / `var_def_order_` -- so the chain
    has to be walked to the `AssignStmt`-defined tile underneath it.
    """

    def test_nested_carry_resolves_to_the_defining_tile(self):
        """The whole carry nest shares the outermost init's buffer.

        `r_inner` is the inner loop's return var, read after the inner loop but
        inside the outer body. Its lifetime carrier is `init_0` -- two carry hops
        up -- and every tile in the nest must land on that one buffer.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                x: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                init_0: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(x, [0, 0], [64, 64])
                for _i, (outer,) in pl.range(0, 4, init_values=(init_0,)):
                    for _j, (inner,) in pl.range(0, 4, init_values=(outer,)):
                        n: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(inner, inner)
                        r_inner = pl.yield_(n)
                    # Post-inner-loop use of the inner return var.
                    tail: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(r_inner, r_inner)
                    r_outer = pl.yield_(tail)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(r_outer, [0, 0], output)
                return result

        printed = ir.python_print(_run_pipeline(Before))

        # One Vec buffer for the whole nest -- nothing is allocated alongside it.
        allocs = [line for line in printed.splitlines() if "pl.tile.alloc(pl.Mem.Vec" in line]
        assert len(allocs) == 1, f"expected a single Vec allocation, got {len(allocs)}: {allocs}"
        buffer_name = allocs[0].split(":")[0].strip()

        # Every tile in the carry nest lands on it -- including the return vars,
        # which are control-flow results rather than AssignStmt definitions.
        for name in ["init_0", "n", "r_inner", "tail", "r_outer"]:
            decl = next((line for line in printed.splitlines() if line.strip().startswith(f"{name}:")), None)
            assert decl is not None, f"{name} missing from the transformed program"
            assert f"pl.MemRef({buffer_name}," in decl, (
                f"the nested carry chain must share {buffer_name}; {name} did not: {decl.strip()}"
            )


class TestControlFlow:
    """Tests for correct lifetime analysis across control flow boundaries."""

    def test_var_used_in_nested_if_shares_iter_arg_buffer(self):
        """The original seed stays fixed while the private carry advances.

        For input X the first two iterations compute 2X, then 3X. Sharing the
        seed with acc would compute 4X, so preserve the full expected IR with
        an entry copy and a distinct carry allocation.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_tensor, [0, 0], [64, 64]
                )
                for i, (acc,) in pl.range(0, 4, init_values=(tile_a,)):
                    if i < 2:
                        tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(acc, tile_a)
                        if_result = pl.yield_(tile_c)
                    else:
                        if_result = pl.yield_(acc)
                    loop_out = pl.yield_(if_result)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(loop_out, [0, 0], output)
                return result

        # Keep tile_a on mem_vec_2 and the complete loop result chain on the
        # private carry buffer. Only the loop-entry copy reads the old seed into
        # that buffer; there is no copy back into tile_a after either branch.
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_carry_input_0: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_tensor, [0, 0], [64, 64], [64, 64]
                )
                carry_input_1: pl.Tile[
                    [64, 64], pl.FP32, pl.MemRef(mem_carry_input_0, 0, 16384), pl.Mem.Vec
                ] = pl.tile.move(tile_a, target_memory=pl.Mem.Vec)
                for i, (acc,) in pl.range(4, init_values=(carry_input_1,)):
                    if i < 2:
                        tile_c: pl.Tile[
                            [64, 64], pl.FP32, pl.MemRef(mem_carry_input_0, 0, 16384), pl.Mem.Vec
                        ] = pl.tile.add(acc, tile_a)
                        if_result: pl.Tile[
                            [64, 64], pl.FP32, pl.MemRef(mem_carry_input_0, 0, 16384), pl.Mem.Vec
                        ] = pl.yield_(tile_c)
                    else:
                        if_result: pl.Tile[
                            [64, 64], pl.FP32, pl.MemRef(mem_carry_input_0, 0, 16384), pl.Mem.Vec
                        ] = pl.yield_(acc)
                    loop_out: pl.Tile[
                        [64, 64], pl.FP32, pl.MemRef(mem_carry_input_0, 0, 16384), pl.Mem.Vec
                    ] = pl.yield_(if_result)
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    loop_out, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))
        refs = _collect_named_tile_memrefs(After, {"tile_a", "carry_input_1", "tile_c"})
        assert not ir.MemRef.may_alias(refs["tile_a"], refs["carry_input_1"])
        assert _same_base_address(refs["carry_input_1"], refs["tile_c"])

    def test_different_if_branches_can_share(self):
        """Variables in different IfStmt branches CAN share MemRef (non-overlapping lifetimes)."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32],
                cond_param: pl.Scalar[pl.INDEX],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                if cond_param < 2:
                    tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                        input_tensor, [0, 0], [64, 64]
                    )
                    if_result = pl.yield_(tile_b)
                else:
                    tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                        input_tensor, [0, 0], [64, 64]
                    )
                    if_result = pl.yield_(tile_c)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(if_result, [0, 0], output)
                return result

        # tile_b/tile_c/if_result all share mem_vec_2.
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                cond_param: pl.Scalar[pl.INDEX],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                if cond_param < 2:
                    tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.load(
                            input_tensor,
                            [0, 0],
                            [64, 64],
                            [64, 64],
                        )
                    )
                    if_result: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = (
                        pl.yield_(tile_b)
                    )
                else:
                    tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.load(
                            input_tensor,
                            [0, 0],
                            [64, 64],
                            [64, 64],
                        )
                    )
                    if_result: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = (
                        pl.yield_(tile_c)
                    )
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    if_result, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_loop_local_var_can_be_reused(self):
        """Loop-local vars share a scratch buffer; the yield producer is
        retyped directly to the iter_arg buffer. tile_x/tile_y share a
        scratch, tile_z (the yield value) lands on init_tile's buffer.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                init_tile: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
                    [64, 64], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                for _i, (acc,) in pl.range(0, 4, init_values=(init_tile,)):
                    tile_x: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                        input_tensor, [0, 0], [64, 64]
                    )
                    tile_y: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_x, tile_x)
                    tile_z: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_y, tile_y)
                    loop_out = pl.yield_(tile_z)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(loop_out, [0, 0], output)
                return result

        # init_tile/acc/tile_z/loop_out on mem_vec_2; tile_x/tile_y share
        # scratch mem_vec_3. The retargeter retypes tile_z directly to
        # mem_vec_2, so no tile.move is needed at yield.
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                init_tile: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = (
                    pl.tile.create([64, 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                )
                for _i, (acc,) in pl.range(4, init_values=(init_tile,)):
                    tile_x: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.load(
                            input_tensor,
                            [0, 0],
                            [64, 64],
                            [64, 64],
                        )
                    )
                    tile_y: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.add(tile_x, tile_x)
                    )
                    tile_z: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.add(tile_y, tile_y)
                    )
                    loop_out: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = (
                        pl.yield_(tile_z)
                    )
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    loop_out, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_nested_for_loops_outer_var_extends_to_outer_end(self):
        """Variable defined before nested loops, used in inner loop body --
        lifetime extends to the END of the OUTER loop. With the retargeter,
        each level's yield producer is retyped directly onto that level's
        iter_arg buffer; no tile.move ops are inserted.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_tensor, [0, 0], [64, 64]
                )
                init_outer: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
                    [64, 64], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                for _i, (acc_outer,) in pl.range(0, 4, init_values=(init_outer,)):
                    init_inner: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
                        [64, 64], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                    )
                    for _j, (acc_inner,) in pl.range(0, 4, init_values=(init_inner,)):
                        tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(acc_inner, tile_a)
                        inner_out = pl.yield_(tile_b)
                    tile_d: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(acc_outer, inner_out)
                    outer_out = pl.yield_(tile_d)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(outer_out, [0, 0], output)
                return result

        # tile_a is live across both loops on mem_vec_2. init_outer/acc_outer
        # share mem_vec_3; init_inner/acc_inner share mem_vec_4. tile_b
        # (inner yield) is retyped to mem_vec_4, tile_d (outer yield) to
        # mem_vec_3. No scratch buffer for tile_b is allocated.
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_4: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_tensor, [0, 0], [64, 64], [64, 64]
                )
                init_outer: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = (
                    pl.tile.create([64, 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                )
                for _i, (acc_outer,) in pl.range(4, init_values=(init_outer,)):
                    init_inner: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_4, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.create([64, 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                    )
                    for _j, (acc_inner,) in pl.range(4, init_values=(init_inner,)):
                        tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_4, 0, 16384), pl.Mem.Vec] = (
                            pl.tile.add(acc_inner, tile_a)
                        )
                        inner_out: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_4, 0, 16384), pl.Mem.Vec] = (
                            pl.yield_(tile_b)
                        )
                    tile_d: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.add(acc_outer, inner_out)
                    )
                    outer_out: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = (
                        pl.yield_(tile_d)
                    )
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    outer_out, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_if_without_else_branch(self):
        """IfStmt with only then branch (no else): tile_a is alive through the
        IfStmt and reused only by tile_c (after the IfStmt, when tile_a is at
        last use). tile_b inside the then branch needs its own buffer.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32],
                cond_param: pl.Scalar[pl.INDEX],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_tensor, [0, 0], [64, 64]
                )
                if cond_param < 2:
                    tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_a, tile_a)
                    _: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_b, [0, 0], output)
                    pl.yield_()
                tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_a, tile_a)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(tile_c, [0, 0], output)
                return result

        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                cond_param: pl.Scalar[pl.INDEX],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_tensor, [0, 0], [64, 64], [64, 64]
                )
                if cond_param < 2:
                    tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.add(tile_a, tile_a)
                    )
                    _: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                        tile_b, [0, 0], output
                    )
                    pl.yield_()
                tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.add(
                    tile_a, tile_a
                )
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    tile_c, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_for_with_if_multiple_vars_competing(self):
        """ForStmt with IfStmt inside: `tile_a` and `tile_b` are live across
        the loop on distinct buffers. The retargeter propagates the
        iter_arg buffer through the IfStmt's return_var and both branches'
        yield producers (both unconstrained adds with liveness OK).
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_tensor, [0, 0], [64, 64]
                )
                tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_tensor, [0, 0], [64, 64]
                )
                init_tile: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
                    [64, 64], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                for i, (acc,) in pl.range(0, 4, init_values=(init_tile,)):
                    if i < 2:
                        tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_a, tile_b)
                        if_result = pl.yield_(tile_c)
                    else:
                        tile_d: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(tile_b, tile_a)
                        if_result = pl.yield_(tile_d)
                    loop_out = pl.yield_(if_result)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(loop_out, [0, 0], output)
                return result

        # tile_a -> mem_vec_2, tile_b -> mem_vec_3 (both live across loop).
        # init_tile/acc/tile_c/tile_d/if_result/loop_out all share mem_vec_4
        # via the retargeter.
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_4: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                tile_a: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_tensor, [0, 0], [64, 64], [64, 64]
                )
                tile_b: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_tensor, [0, 0], [64, 64], [64, 64]
                )
                init_tile: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_4, 0, 16384), pl.Mem.Vec] = (
                    pl.tile.create([64, 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                )
                for i, (acc,) in pl.range(4, init_values=(init_tile,)):
                    if i < 2:
                        tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_4, 0, 16384), pl.Mem.Vec] = (
                            pl.tile.add(tile_a, tile_b)
                        )
                        if_result: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_4, 0, 16384), pl.Mem.Vec] = (
                            pl.yield_(tile_c)
                        )
                    else:
                        tile_d: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_4, 0, 16384), pl.Mem.Vec] = (
                            pl.tile.add(tile_b, tile_a)
                        )
                        if_result: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_4, 0, 16384), pl.Mem.Vec] = (
                            pl.yield_(tile_d)
                        )
                    loop_out: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_4, 0, 16384), pl.Mem.Vec] = (
                        pl.yield_(if_result)
                    )
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    loop_out, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_if_phi_read_after_branch_blocks_reuse(self):
        """An scf.if return_var (phi) read *after* the branch keeps its buffer
        live; a later temporary must not be packed onto it.

        Regression test for issue #1821: the lifetime analyzer did not track
        IfStmt return_vars, so reads of a phi after the if were dropped and its
        buffer's live range collapsed at the yield.  A later temporary (`e`) was
        then packed onto the still-live phi buffer, corrupting the value `f`
        reads (manifested as ~17.5% wrong output in the dsv4 prefill_sparse_attn
        merge_norm kernel).

        Here `a` stays live across the whole body (used by `e` and `g`), so its
        buffer is occupied and `e` would otherwise fall back onto the phi's
        buffer.  Pre-fix, `e` took the phi buffer `mem_vec_3` (clobbering `r`
        before `f = r + e` read it); post-fix, `e` gets its own `mem_vec_6`.  The
        branch-local sources `b`/`c` still share one buffer (`mem_vec_3`),
        proving the fix keeps legitimate mutually-exclusive branch sharing.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32],
                cond_param: pl.Scalar[pl.INDEX],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [64, 64])
                if cond_param < 2:
                    b: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(a, a)
                    r = pl.yield_(b)
                else:
                    c: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.mul(a, a)
                    r = pl.yield_(c)
                e: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(a, a)
                f: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(r, e)
                g: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(a, f)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(g, [0, 0], output)
                return result

        # a → mem_vec_2 (live to the end). b/c/r (phi) share mem_vec_3. e must
        # NOT take mem_vec_3 (the phi is live until f reads it) → e gets mem_vec_6.
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                cond_param: pl.Scalar[pl.INDEX],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_6: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                a: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_a, [0, 0], [64, 64], [64, 64]
                )
                if cond_param < 2:
                    b: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = pl.tile.add(
                        a, a
                    )
                    r: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = pl.yield_(b)
                else:
                    c: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = pl.tile.mul(
                        a, a
                    )
                    r: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = pl.yield_(c)
                e: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_6, 0, 16384), pl.Mem.Vec] = pl.tile.add(a, a)
                f: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = pl.tile.add(r, e)
                g: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.add(a, f)
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    g, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_loop_return_var_blocks_init_memref_reuse(self):
        """Return_var used after loop must block reuse of initValue's MemRef.

        Regression test for issue #768: MemoryReuse allowed a post-loop
        variable to reuse the initValue's MemRef, causing the accumulated
        result to be overwritten before the final add consumed it. The
        critical invariant — `resid` must NOT take the loop-carry buffer
        `mem_vec_3` — is still enforced. The retargeter additionally
        retypes `acc_next` directly to `mem_vec_3`, eliminating the
        tile.move the old pipeline emitted, but the #768 guard is
        unchanged.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32],
                input_b: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                o_acc: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
                    [64, 64], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                o_acc_z: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.tile.muls(o_acc, 0.0)
                for _kb, (acc,) in pl.range(0, 4, init_values=(o_acc_z,)):
                    chunk: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_a, [0, 0], [64, 64])
                    acc_next: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(acc, chunk)
                    loop_out = pl.yield_(acc_next)
                resid: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(input_b, [0, 0], [64, 64])
                final: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(loop_out, resid)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(final, [0, 0], output)
                return result

        # o_acc/o_acc_z/loop_out/final all share mem_vec_3 (loop-carry buffer).
        # acc_next is retyped directly to mem_vec_3 by the retargeter.
        # chunk lives on mem_vec_5 inside the loop; resid reuses mem_vec_5
        # because chunk is dead by then. Crucially, resid does NOT take
        # mem_vec_3 -- that would clobber the loop result (#768 regression).
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                input_b: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_2", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_5: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                o_acc: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = (
                    pl.tile.create([64, 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                )
                o_acc_z: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = (
                    pl.tile.muls(o_acc, 0.0)
                )
                for _kb, (acc,) in pl.range(4, init_values=(o_acc_z,)):
                    chunk: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_5, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.load(input_a, [0, 0], [64, 64], [64, 64])
                    )
                    acc_next: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.add(acc, chunk)
                    )
                    loop_out: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = (
                        pl.yield_(acc_next)
                    )
                resid: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_5, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_b, [0, 0], [64, 64], [64, 64]
                )
                final: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = pl.tile.add(
                    loop_out, resid
                )
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_2", 0, 16384)] = pl.tile.store(
                    final, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))


def _assert_single_acc_buffer_no_move(after: ir.Program, label: str) -> None:
    """Assert an accumulator chain landed on ONE Acc allocation with no copy.

    Two Acc bases, or a surviving ``tile.move``, both mean the same thing: one
    logical accumulator ended up on two L0C buffers, which the hardware cannot
    realize (nothing reads L0C except the FIXPIPE drain).
    """
    printed = ir.python_print(after)
    acc_bases = {b for b in _collect_tile_memref_bases(after).values() if "acc" in b}
    assert len(acc_bases) == 1, (
        f"{label}: expected ONE Acc allocation, got {len(acc_bases)}: {sorted(acc_bases)}\n{printed}"
    )
    assert "tile.move" not in printed, f"{label}: an in-place accumulator chain needs no move:\n{printed}"


class TestTopDownRetargeter:
    """Tests for the Step-0 top-down retargeter inside MemoryReuse.

    The retargeter walks each ForStmt's iter_arg -> yield chain and
    rewrites the producer's MemRef to the iter_arg's MemRef when the
    source tile is dead at the producer's write. These tests exercise
    its happy path (pinned accumulator chain) and its safety check
    (must decline when target is still live).
    """

    def test_acc_chain_pinned_producer_shares_iter_arg_buffer(self):
        """A matmul_acc chain over Acc memory: the retargeter follows the
        pinned `acc` input up to the iter_arg (already on target) and
        retypes `acc_next` onto the same single Acc allocation. No
        tile.move ops are inserted.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[32, 32], pl.FP16],
                input_b: pl.Tensor[[32, 32], pl.FP16],
                output: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                tile_a_l1: pl.Tile[[32, 32], pl.FP16, pl.MemorySpace.Mat] = pl.load(
                    input_a, [0, 0], [32, 32], target_memory=pl.MemorySpace.Mat
                )
                tile_b_l1: pl.Tile[[32, 32], pl.FP16, pl.MemorySpace.Mat] = pl.load(
                    input_b, [0, 0], [32, 32], target_memory=pl.MemorySpace.Mat
                )
                tile_a_l0a: pl.Tile[[32, 32], pl.FP16, pl.MemorySpace.Left] = pl.move(
                    tile_a_l1, target_memory=pl.MemorySpace.Left
                )
                tile_b_l0b: pl.Tile[[32, 32], pl.FP16, pl.MemorySpace.Right] = pl.move(
                    tile_b_l1, target_memory=pl.MemorySpace.Right
                )
                # Use matmul (not tile.create) so init_acc's TileView
                # matches matmul_acc's — keeps the pre-verified IR well-formed.
                init_acc: pl.Tile[[32, 32], pl.FP32, pl.MemorySpace.Acc] = pl.matmul(tile_a_l0a, tile_b_l0b)
                for _k, (acc,) in pl.range(0, 4, init_values=(init_acc,)):
                    acc_next: pl.Tile[[32, 32], pl.FP32, pl.MemorySpace.Acc] = pl.matmul_acc(
                        acc, tile_a_l0a, tile_b_l0b
                    )
                    loop_out = pl.yield_(acc_next)
                result: pl.Tensor[[32, 32], pl.FP32] = pl.store(loop_out, [0, 0], output)
                return result

        # init_acc, acc, acc_next, loop_out all share the single Acc
        # allocation mem_acc_7. No tile.move op appears anywhere in the
        # loop body — the retargeter collapses the chain. (matmul_acc is
        # already pinned to its acc input by set_output_reuses_input(0), so
        # the retargeter recurses through the pin to the iter_arg, which
        # is already on the target MemRef, then retypes acc_next.)
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[32, 32], pl.FP16, pl.MemRef("mem_ddr_0", 0, 2048)],
                input_b: pl.Tensor[[32, 32], pl.FP16, pl.MemRef("mem_ddr_1", 0, 2048)],
                output: pl.Out[pl.Tensor[[32, 32], pl.FP32, pl.MemRef("mem_ddr_2", 0, 4096)]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                mem_mat_3: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 2048)
                mem_mat_4: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 2048)
                mem_left_5: pl.Ptr = pl.tile.alloc(pl.Mem.Left, 2048)
                mem_right_6: pl.Ptr = pl.tile.alloc(pl.Mem.Right, 2048)
                mem_acc_7: pl.Ptr = pl.tile.alloc(pl.Mem.Acc, 4096)
                tile_a_l1: pl.Tile[[32, 32], pl.FP16, pl.MemRef(mem_mat_3, 0, 2048), pl.Mem.Mat] = (
                    pl.tile.load(input_a, [0, 0], [32, 32], [32, 32], target_memory=pl.Mem.Mat)
                )
                tile_b_l1: pl.Tile[[32, 32], pl.FP16, pl.MemRef(mem_mat_4, 0, 2048), pl.Mem.Mat] = (
                    pl.tile.load(input_b, [0, 0], [32, 32], [32, 32], target_memory=pl.Mem.Mat)
                )
                tile_a_l0a: pl.Tile[[32, 32], pl.FP16, pl.MemRef(mem_left_5, 0, 2048), pl.Mem.Left] = (
                    pl.tile.move(tile_a_l1, target_memory=pl.Mem.Left)
                )
                tile_b_l0b: pl.Tile[[32, 32], pl.FP16, pl.MemRef(mem_right_6, 0, 2048), pl.Mem.Right] = (
                    pl.tile.move(tile_b_l1, target_memory=pl.Mem.Right)
                )
                init_acc: pl.Tile[[32, 32], pl.FP32, pl.MemRef(mem_acc_7, 0, 4096), pl.Mem.Acc] = (
                    pl.tile.matmul(tile_a_l0a, tile_b_l0b)
                )
                for _k, (acc,) in pl.range(4, init_values=(init_acc,)):
                    acc_next: pl.Tile[[32, 32], pl.FP32, pl.MemRef(mem_acc_7, 0, 4096), pl.Mem.Acc] = (
                        pl.tile.matmul_acc(acc, tile_a_l0a, tile_b_l0b)
                    )
                    loop_out: pl.Tile[[32, 32], pl.FP32, pl.MemRef(mem_acc_7, 0, 4096), pl.Mem.Acc] = (
                        pl.yield_(acc_next)
                    )
                result: pl.Tensor[[32, 32], pl.FP32, pl.MemRef("mem_ddr_2", 0, 4096)] = pl.tile.store(
                    loop_out, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_padded_acc_initializer_preserves_valid_shape_and_coalesces(self):
        """A ``set_validshape`` Acc initializer stays on the loop accumulator allocation.

        AutoTile uses this form for box-padded M/N boundary tiles. MemoryReuse
        must retarget the underlying physical initializer along with its view;
        otherwise YieldFixup needs a second Acc buffer or an unsupported
        Acc-to-Acc move. The logical 16x16 valid region must survive that
        storage rewrite inside the physical 32x32 tile.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                lhs: pl.Tensor[[16, 32], pl.BF16],
                rhs: pl.Tensor[[32, 16], pl.BF16],
                output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                lhs_mat = pl.tile.load(lhs, [0, 0], [32, 32], [16, 32], target_memory=pl.Mem.Mat)
                rhs_mat = pl.tile.load(rhs, [0, 0], [32, 32], [32, 16], target_memory=pl.Mem.Mat)
                lhs_left = pl.tile.move(lhs_mat, target_memory=pl.Mem.Left)
                rhs_right = pl.tile.move(rhs_mat, target_memory=pl.Mem.Right)
                init_storage = pl.tile.create([32, 32], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                init = pl.tile.set_validshape(init_storage, 16, 16)
                for _k, (acc,) in pl.range(0, 2, init_values=(init,)):
                    acc_next = pl.tile.matmul_acc(acc, lhs_left, rhs_right)
                    loop_out = pl.yield_(acc_next)
                return pl.tile.store(loop_out, [0, 0], output)

        after = _run_pipeline(Before)
        bases = _collect_tile_memref_bases(after)
        acc_names = ("init_storage", "init", "acc_next")
        assert all(name in bases for name in acc_names), f"missing accumulator definitions: {bases}"
        assert len({bases[name] for name in acc_names}) == 1, (
            f"padded initializer and accumulator must share one allocation: {bases}"
        )

        tile_types: dict[str, ir.TileType] = {}

        class _TypeCollector(ir.IRVisitor):
            def visit_assign_stmt(self, stmt):  # type: ignore[override]
                if isinstance(stmt.var.type, ir.TileType):
                    tile_types[stmt.var.name_hint] = stmt.var.type
                super().visit_assign_stmt(stmt)

            def visit_for_stmt(self, stmt):  # type: ignore[override]
                for var in stmt.return_vars:
                    if isinstance(var.type, ir.TileType):
                        tile_types[var.name_hint] = var.type
                super().visit_for_stmt(stmt)

        collector = _TypeCollector()
        main = after.get_function("main")
        assert main is not None
        collector.visit_stmt(main.body)
        loop_out_type = tile_types["loop_out"]
        assert loop_out_type.memref is not None
        assert loop_out_type.memref.base_.name_hint == bases["init"]
        for name in ("init", "acc_next", "loop_out"):
            tile_type = tile_types[name]
            assert tile_type.shape == [32, 32]
            valid_shape = tile_type.get_effective_tile_view().valid_shape
            assert [dim.value for dim in valid_shape if isinstance(dim, ir.ConstInt)] == [16, 16]

    @pytest.mark.parametrize(
        "planner",
        [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP, passes.MemoryPlanner.PTOAS],
    )
    def test_nested_tensor_matmul_acc_join_needs_no_acc_repair_move(self, planner, ascend_backend):
        """Nested outer/inner K loops use one L0C handle under every planner."""

        @pl.program
        class NestedAccumulator:
            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                value: pl.Tensor[[128, 64], pl.BF16],
                gate_weight: pl.Tensor[[64, 128], pl.BF16],
                up_weight: pl.Tensor[[64, 128], pl.BF16],
                down_weight: pl.Tensor[[128, 64], pl.BF16],
                output: pl.Out[pl.Tensor[[128, 64], pl.FP32]],
            ) -> pl.Tensor[[128, 64], pl.FP32]:
                for region_index in pl.spmd(
                    8,
                    optimizations=[
                        pl.cross_core_slot(slot_num=4),
                    ],
                ):
                    acc_init = pl.tensor.create([16, 64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                    for feature, (acc,) in pl.pipeline(0, 128, 64, stage=3, init_values=(acc_init,)):
                        a_tile = pl.tensor.slice(value, [16, 64], [region_index * 16, 0])
                        g_tile = pl.tensor.slice(gate_weight, [64, 64], [0, feature])
                        u_tile = pl.tensor.slice(up_weight, [64, 64], [0, feature])
                        gate = pl.tensor.matmul(a_tile, g_tile, out_dtype=pl.FP32)
                        up = pl.tensor.matmul(a_tile, u_tile, out_dtype=pl.FP32)
                        for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                            gate_half = pl.aiv_shard(gate)
                            up_half = pl.aiv_shard(up)
                            sigmoid = pl.tensor.recip(
                                pl.tensor.adds(pl.tensor.exp(pl.tensor.neg(gate_half)), 1.0)
                            )
                            activation = pl.tensor.cast(
                                pl.tensor.mul(pl.tensor.mul(gate_half, sigmoid), up_half),
                                target_type=pl.BF16,
                                mode="round",
                            )
                            gathered_activation = pl.aic_gather(activation)
                        d_tile = pl.tensor.slice(down_weight, [64, 64], [feature, 0])
                        if feature == 0:
                            first = pl.tensor.matmul(gathered_activation, d_tile, out_dtype=pl.FP32)
                            next_acc = pl.yield_(first)
                        else:
                            later = pl.tensor.matmul_acc(acc, gathered_activation, d_tile)
                            next_acc = pl.yield_(later)
                        tile = pl.yield_(next_acc)
                    output = pl.tensor.assemble(output, tile, [region_index * 16, 0])
                return output

        with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
            lowered = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(NestedAccumulator)
        aic_functions = [
            function for function in lowered.functions.values() if function.func_type == ir.FunctionType.AIC
        ]
        assert len(aic_functions) == 1

        calls = []

        class CollectCalls(ir.IRVisitor):
            def visit_call(self, op):
                calls.append(op)
                super().visit_call(op)

        CollectCalls().visit_function(aic_functions[0])
        assert any(call.op.name == ir.get_op("tile.matmul_acc").name for call in calls)
        assert not any(
            call.op.name == ir.get_op("tile.move").name
            and call.kwargs.get("target_memory") == ir.MemorySpace.Acc
            for call in calls
        )

        aic = aic_functions[0]
        pto = codegen.PTOCodegen().generate(
            ir.Program([aic], aic.name, lowered.span),
            emit_tile_addr=planner != passes.MemoryPlanner.PTOAS,
        )
        acc_lines = [line for line in pto.splitlines() if "pto.tmatmul.acc" in line]
        assert acc_lines, f"{planner}: expected at least one accumulating matmul:\n{pto}"
        acc_handles = {
            match.group(1)
            for line in acc_lines
            if (match := re.search(r"pto\.tmatmul\.acc ins\((%[A-Za-z0-9_]+)", line))
        }
        assert len(acc_handles) == 1, (
            f"{planner}: expected one persistent L0C handle, got {acc_handles}:\n{pto}"
        )
        acc_handle = next(iter(acc_handles))
        first_partials = [line for line in pto.splitlines() if "pto.tmatmul " in line]
        first_handles = {
            match.group(1) for line in first_partials if (match := re.search(r"outs\((%[A-Za-z0-9_]+)", line))
        }
        # Address-planned IR may retain distinct views of the same Acc storage
        # across the first-iteration branch. PTOAS-planned IR has no addresses
        # yet, so it must use the persistent handle itself.
        if planner == passes.MemoryPlanner.PTOAS:
            assert acc_handle in first_handles
        else:
            allocations = dict(re.findall(r"(%[A-Za-z0-9_]+) = pto\.alloc_tile addr = (%[A-Za-z0-9_]+)", pto))
            assert acc_handle in allocations
            assert any(allocations.get(handle) == allocations[acc_handle] for handle in first_handles), (
                f"{planner}: the first partial must initialize the accumulator storage:\n{pto}"
            )

    def test_pipelined_kloop_accumulator_coalesces_to_one_acc_buffer(self):
        """A stage-2 pipelined K-loop matmul (as AutoTileMatmulL0 emits) whose
        L0C accumulator is large (176x176x4 = 121KB, fp32). After
        LowerPipelineLoops peels it into the multi-if-block shape, MemoryReuse
        must coalesce the whole accumulator chain (tile.create init + first-block
        matmul seed + the per-block matmul_acc + the if phis + the loop yield)
        onto ONE Acc allocation.

        Regression (fixed by TopDownRetargeter::CoalesceAccumulatorIfPhis): the
        peeled epilogue if-phi has a live in-place ``matmul_acc`` branch (on the
        accumulator buffer) and a dead ``if k==0`` fresh-``matmul`` seed branch on
        a different buffer. YieldFixupMutator used to reconcile them by copying the
        accumulator onto the seed buffer via an acc->acc ``tile.move`` -- a 2nd
        co-live 121KB L0C buffer that overflows the 128KB L0C, and an Acc->Acc tmov
        that ptoas rejects on every target. This reproduced the 512x512x192 bf16
        compile failure. The fix retargets the seed onto the accumulator buffer so
        both branches share it and no move is emitted (mad_acc's shared-%dst
        semantics). Runs the real ``lower_pipeline_loops`` so the peeled SSA shape
        matches production (hand-authored post-peel IR coalesces fine, so the real
        pass is required to trigger the gap). Runs with BASIC verification: the
        coalescing makes the peeled IR round-trip-clean, so the check is on legal
        IR, not just buffer count.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[176, 192], pl.BF16],
                rhs: pl.Tensor[[192, 176], pl.BF16],
                out: pl.Out[pl.Tensor[[176, 176], pl.FP32]],
            ) -> pl.Tensor[[176, 176], pl.FP32]:
                lhs_mat: pl.Tile[[176, 192], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [176, 192], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[192, 176], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [192, 176], target_memory=pl.Mem.Mat
                )
                c_init: pl.Tile[[176, 176], pl.FP32, pl.Mem.Acc] = pl.tile.create(
                    [176, 176], dtype=pl.FP32, target_memory=pl.Mem.Acc
                )
                for ko, (c_iter,) in pl.pipeline(0, 192, 64, init_values=(c_init,), stage=2):
                    sa: pl.Tile[[176, 64], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                        lhs_mat, 0, ko, shape=[176, 64], target_memory=pl.Mem.Left
                    )
                    sb: pl.Tile[[64, 176], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                        rhs_mat, ko, 0, shape=[64, 176], target_memory=pl.Mem.Right
                    )
                    if ko == 0:
                        c_first: pl.Tile[[176, 176], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(sa, sb)
                        c_phi: pl.Tile[[176, 176], pl.FP32, pl.Mem.Acc] = pl.yield_(c_first)
                    else:
                        c_acc: pl.Tile[[176, 176], pl.FP32, pl.Mem.Acc] = pl.tile.matmul_acc(c_iter, sa, sb)
                        c_phi: pl.Tile[[176, 176], pl.FP32, pl.Mem.Acc] = pl.yield_(c_acc)
                    c: pl.Tile[[176, 176], pl.FP32, pl.Mem.Acc] = pl.yield_(c_phi)
                result: pl.Tensor[[176, 176], pl.FP32] = pl.store(c, [0, 0], out)
                return result

        def assert_coalesced(after: ir.Program, planner: str) -> None:
            # The whole accumulator chain must coalesce onto ONE Acc allocation. A
            # phantom acc->acc tile.move (failed coalescing) leaves a 2nd Acc base.
            acc_bases = {b for b in _collect_tile_memref_bases(after).values() if "acc" in b}
            assert len(acc_bases) == 1, (
                f"{planner}: expected ONE Acc allocation (accumulator coalesced), "
                f"got {len(acc_bases)}: {sorted(acc_bases)}\n{ir.python_print(after)}"
            )
            # Self-documenting: an in-place accumulator kernel needs no tile.move; a
            # surviving one here would be the illegal Acc->Acc copy.
            assert "tile.move" not in ir.python_print(after), (
                f"{planner}: expected no tile.move in a coalesced accumulator chain:\n"
                f"{ir.python_print(after)}"
            )

        # BASIC verification: the coalescing fix makes the peeled IR round-trip
        # clean, so this exercises the legality check, not just the buffer count.
        with passes.PassContext([], passes.VerificationLevel.BASIC, enable_buffer_ir=False):
            legacy_after = passes.memory_reuse()(
                passes.materialize_semantic_aliases()(
                    passes.init_mem_ref()(passes.lower_pipeline_loops()(Before))
                )
            )
        assert_coalesced(legacy_after, "PYPTO")

        # DSA-RP skips MemoryReuse, so MaterializeSemanticAliases itself must run
        # the same accumulator coalescing -> yield fixup -> identity-copy
        # normalization sequence before lifetime analysis.
        with passes.PassContext(
            [],
            passes.VerificationLevel.BASIC,
            memory_planner=passes.MemoryPlanner.DSA_RP,
            enable_buffer_ir=False,
        ):
            dsa_after = passes.materialize_semantic_aliases()(
                passes.init_mem_ref()(passes.lower_pipeline_loops()(Before))
            )
        assert_coalesced(dsa_after, "DSA_RP")

    def test_accumulator_if_phi_seed_retargets_to_accumulator_buffer(self):
        """Structural before/after for CoalesceAccumulatorIfPhis on a minimal
        accumulator if-phi (no loop/peel needed to reproduce).

        ``then`` is a fresh ``matmul`` seed on its own Acc buffer; ``else`` is an
        in-place ``matmul_acc`` on the accumulator buffer (aliasing ``prev``).
        Pre-fix, MemoryReuse reconciled them with a phantom Acc->Acc ``tile.move``
        onto a 2nd Acc buffer. The fix retargets the seed onto the accumulator
        buffer, so both branches and the phi share ONE Acc allocation and no move
        is emitted. Pinned structurally.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                lhs: pl.Tensor[[16, 64], pl.BF16],
                rhs: pl.Tensor[[64, 64], pl.BF16],
                cond: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                sa: pl.Tile[[16, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 64], target_memory=pl.Mem.Mat
                )
                sb: pl.Tile[[64, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [64, 64], target_memory=pl.Mem.Mat
                )
                prev: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(sa, sb)
                if cond < 1:
                    seed: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(sa, sb)
                    phi: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.yield_(seed)
                else:
                    acc: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul_acc(prev, sa, sb)
                    phi: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.yield_(acc)
                result: pl.Tensor[[16, 64], pl.FP32] = pl.store(phi, [0, 0], out)
                return result

        # Both branches' matmul/matmul_acc AND the phi land on mem_acc_5; the seed's
        # own buffer (mem_acc_6) is retargeted away and its alloc dropped; no tile.move.
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                lhs: pl.Tensor[[16, 64], pl.BF16, pl.MemRef("mem_ddr_0", 0, 2048)],
                rhs: pl.Tensor[[64, 64], pl.BF16, pl.MemRef("mem_ddr_1", 0, 8192)],
                cond: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32, pl.MemRef("mem_ddr_2", 0, 4096)]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                mem_mat_3: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 2048)
                mem_mat_4: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 8192)
                mem_acc_5: pl.Ptr = pl.tile.alloc(pl.Mem.Acc, 4096)
                sa: pl.Tile[[16, 64], pl.BF16, pl.MemRef(mem_mat_3, 0, 2048), pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 64], [16, 64], target_memory=pl.Mem.Mat
                )
                sb: pl.Tile[[64, 64], pl.BF16, pl.MemRef(mem_mat_4, 0, 8192), pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [64, 64], [64, 64], target_memory=pl.Mem.Mat
                )
                prev: pl.Tile[[16, 64], pl.FP32, pl.MemRef(mem_acc_5, 0, 4096), pl.Mem.Acc] = pl.tile.matmul(
                    sa, sb
                )
                if cond < 1:
                    seed: pl.Tile[[16, 64], pl.FP32, pl.MemRef(mem_acc_5, 0, 4096), pl.Mem.Acc] = (
                        pl.tile.matmul(sa, sb)
                    )
                    phi: pl.Tile[[16, 64], pl.FP32, pl.MemRef(mem_acc_5, 0, 4096), pl.Mem.Acc] = pl.yield_(
                        seed
                    )
                else:
                    acc: pl.Tile[[16, 64], pl.FP32, pl.MemRef(mem_acc_5, 0, 4096), pl.Mem.Acc] = (
                        pl.tile.matmul_acc(prev, sa, sb)
                    )
                    phi: pl.Tile[[16, 64], pl.FP32, pl.MemRef(mem_acc_5, 0, 4096), pl.Mem.Acc] = pl.yield_(
                        acc
                    )
                result: pl.Tensor[[16, 64], pl.FP32, pl.MemRef("mem_ddr_2", 0, 4096)] = pl.tile.store(
                    phi, [0, 0], out
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_failed_if_retarget_rolls_back_successful_sibling_arm(self):
        """A declined branch must not leak rewrites planned for its sibling.

        The ``then`` add can write directly into the loop-carry buffer. The
        ``else`` reshape is an inherit-input view and deliberately refuses
        direct retargeting. The enclosing if-retarget therefore fails as a
        unit, and the add must retain its original allocation.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                inp: pl.Tensor[[16, 16], pl.FP32],
                cond: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                source = pl.tile.load(inp, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
                initial = pl.tile.add(source, source)
                for _i, (carried,) in pl.range(1, init_values=(initial,)):
                    if cond < 1:
                        retargetable = pl.tile.add(source, source)
                        merged = pl.yield_(retargetable)
                    else:
                        blocked = pl.tile.reshape(source, [16, 16])
                        merged = pl.yield_(blocked)
                    loop_result = pl.yield_(merged)
                return pl.tile.store(loop_result, [0, 0], out)

        after = passes.materialize_semantic_aliases()(passes.init_mem_ref()(Before))
        bases = _collect_tile_memref_bases(after)
        assert bases["retargetable"] != bases["initial"], (
            "the successful then-arm rewrite leaked after the else-arm declined"
        )

    def test_many_loop_carries_use_the_indexed_liveness_path(self):
        """A wide carry set exercises many liveness queries without subtree rescans."""
        carry_count = 128
        initializers = "\n".join(
            f"        init_{i} = pl.tile.load(inp, [0, 0], [1, 16], target_memory=pl.Mem.Vec)"
            for i in range(carry_count)
        )
        carry_names = ", ".join(f"carry_{i}" for i in range(carry_count))
        init_names = ", ".join(f"init_{i}" for i in range(carry_count))
        updates = "\n".join(
            f"            next_{i} = pl.tile.add(carry_{i}, carry_{i})" for i in range(carry_count)
        )
        next_names = ", ".join(f"next_{i}" for i in range(carry_count))
        result_names = ", ".join(f"result_{i}" for i in range(carry_count))
        source = f"""
@pl.program
class WideCarry:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        inp: pl.Tensor[[1, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
    ) -> pl.Tensor[[1, 16], pl.FP32]:
{initializers}
        for _i, ({carry_names}) in pl.range(1, init_values=({init_names})):
{updates}
            {result_names} = pl.yield_({next_names})
        return pl.tile.store(result_0, [0, 0], out)
"""

        After = passes.materialize_semantic_aliases()(passes.init_mem_ref()(pl.parse_program(source)))
        ranges = _collect_named_tile_memrefs(After, {"init_0", "next_0", "init_127", "next_127"})
        assert ranges["next_0"].base_ is ranges["init_0"].base_
        assert ranges["next_127"].base_ is ranges["init_127"].base_

    def test_shared_alias_suffix_memoizes_accumulator_provenance(self):
        """Many phis sharing progressively longer producer suffixes stay linear."""
        chain_length = 128
        aliases = "\n".join(
            f"        alias_{i} = {'accumulated' if i == 0 else f'alias_{i - 1}'}"
            for i in range(chain_length)
        )
        phis = "\n".join(
            f"""        if cond < {i + 1}:
            seed_{i} = pl.tile.matmul(sa, sb)
            merged_{i} = pl.yield_(seed_{i})
        else:
            merged_{i} = pl.yield_(alias_{i})"""
            for i in range(chain_length)
        )
        source = f"""
@pl.program
class SharedSuffix:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        lhs: pl.Tensor[[16, 64], pl.BF16],
        rhs: pl.Tensor[[64, 64], pl.BF16],
        cond: pl.Scalar[pl.INDEX],
        out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
    ) -> pl.Tensor[[16, 64], pl.FP32]:
        sa_mat = pl.tile.load(lhs, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
        sb_mat = pl.tile.load(rhs, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        sa = pl.tile.move(sa_mat, target_memory=pl.Mem.Left)
        sb = pl.tile.move(sb_mat, target_memory=pl.Mem.Right)
        previous = pl.tile.matmul(sa, sb)
        accumulated = pl.tile.matmul_acc(previous, sa, sb)
{aliases}
{phis}
        return pl.tile.store(merged_{chain_length - 1}, [0, 0], out)
"""

        before = passes.init_mem_ref()(pl.parse_program(source))
        with pytest.raises(InternalError, match="cannot reconcile divergent L0C accumulator buffers"):
            passes.memory_reuse()(passes.materialize_semantic_aliases()(before))

    def test_gating_vec_inplace_if_phi_is_not_acc_coalesced(self):
        """Gating: the accumulator coalescer is Acc-scoped. A structurally
        identical if-phi in Vec space -- ``else`` is an in-place
        ``fillpad_inplace`` (reuses input, output aliases it), ``then`` a fresh
        seed on a different Vec buffer -- must NOT be coalesced by the seed
        retarget. ``IsInplaceAccumulatorProducer`` returns true for the Vec
        branch, but the ``MemorySpace::Acc`` gate skips it, so the existing
        ``YieldFixupMutator`` reconciles it with a legal Vec->Vec ``tile.move``
        (Vec->Vec is a legal tmov pair, unlike Acc->Acc). Two Vec buffers survive.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                x: pl.Tensor[[64, 64], pl.FP32],
                cond: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                base: pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                prev: pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec] = pl.tile.fillpad_inplace(
                    base, pad_value=pl.PadValue.zero
                )
                if cond < 1:
                    # Fresh, non-in-place producer (tile.fillpad, not _inplace) so the
                    # seed is NOT an accumulator, while still carrying a tile_view to
                    # match the else branch (IfStmt requires consistent tile_view).
                    seed: pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec] = pl.tile.fillpad(
                        base, pad_value=pl.PadValue.max
                    )
                    phi: pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec] = pl.yield_(seed)
                else:
                    acc: pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec] = pl.tile.fillpad_inplace(
                        prev, pad_value=pl.PadValue.max
                    )
                    phi: pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec] = pl.yield_(acc)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(phi, [0, 0], out)
                return result

        After = _run_pipeline(Before)
        bases = {b for b in _collect_tile_memref_bases(After).values() if "vec" in b}
        # Not acc-coalesced: the two branch buffers survive and the existing path
        # inserts a (legal, Vec->Vec) tile.move to reconcile the phi.
        assert len(bases) == 2, f"Vec accumulator-shaped phi must not be acc-coalesced; bases={sorted(bases)}"
        assert "tile.move" in ir.python_print(After), (
            f"expected the pre-existing Vec->Vec move (coalescer must skip non-Acc):\n{ir.python_print(After)}"
        )

    def test_pre_if_acc_seed_not_coalesced_onto_accumulator(self):
        """Branch-locality guard: the accumulator coalescer must only retarget a
        seed that is defined *inside* the non-accumulator branch.

        Here ``then`` yields ``pre`` — a *pre-if* Acc value (computed before the
        ``if``, so it runs unconditionally) — and ``else`` accumulates in place
        into ``prev``. Coalescing would retarget ``pre`` onto ``prev``'s buffer,
        writing it before the ``if`` and clobbering the accumulator that the else
        branch reads. Branch exclusivity does NOT hold for a pre-if producer, so
        the coalescer must skip this phi (leaving it to YieldFixup) and keep
        ``pre`` and ``prev`` on distinct buffers.
        """
        # Branch-locality correctly prevents unsafe coalescing. Because Acc->Acc
        # tile.move is unsupported, YieldFixup must then fail loudly instead of
        # emitting invalid IR for this unlowerable control-flow shape.
        with pytest.raises(InternalError, match="cannot reconcile divergent L0C accumulator buffers"):
            _run_pipeline(_divergent_acc_phi_program())

    def test_pre_if_accumulator_loop_is_not_treated_as_branch_local(self):
        """A loop result defined before an if cannot justify branch-exclusive reuse."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 64], pl.BF16],
                rhs: pl.Tensor[[64, 64], pl.BF16],
                cond: pl.Scalar[pl.INDEX],
                bypass_out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> tuple[pl.Tensor[[16, 64], pl.FP32], pl.Tensor[[16, 64], pl.FP32]]:
                sa_mat = pl.tile.load(lhs, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
                sb_mat = pl.tile.load(rhs, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
                sa = pl.tile.move(sa_mat, target_memory=pl.Mem.Left)
                sb = pl.tile.move(sb_mat, target_memory=pl.Mem.Right)
                initial = pl.tile.matmul(sa, sb)
                for _k, (carried,) in pl.range(1, init_values=(initial,)):
                    updated = pl.tile.matmul_acc(carried, sa, sb)
                    loop_result = pl.yield_(updated)
                if cond < 1:
                    merged = pl.yield_(loop_result)
                else:
                    seed = pl.tile.matmul(sa, sb)
                    merged = pl.yield_(seed)
                bypass_result = pl.tile.store(loop_result, [0, 0], bypass_out)
                result = pl.tile.store(merged, [0, 0], out)
                return bypass_result, result

        # The pre-if loop result remains live after the if. Treating it as a
        # branch-local accumulator would retarget the sibling seed onto its
        # buffer and clobber bypass_result on that path. Decline and fail closed
        # because the remaining divergent Acc phi has no legal repair move.
        with pytest.raises(InternalError, match="cannot reconcile divergent L0C accumulator buffers"):
            _run_pipeline(Before)

    def test_branch_local_accumulator_loop_preserves_external_seed_after_if(self):
        """A branch-local accumulator loop cannot donate an externally live buffer.

        The loop mutates ``initial`` only on the then path. Retargeting the else
        branch's fresh ``seed`` onto that allocation would also overwrite
        ``bypass_result`` on the else path, where the loop never executes.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 64], pl.BF16],
                rhs: pl.Tensor[[64, 64], pl.BF16],
                cond: pl.Scalar[pl.INDEX],
                bypass_out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> tuple[pl.Tensor[[16, 64], pl.FP32], pl.Tensor[[16, 64], pl.FP32]]:
                sa_mat = pl.tile.load(lhs, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
                sb_mat = pl.tile.load(rhs, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
                sa = pl.tile.move(sa_mat, target_memory=pl.Mem.Left)
                sb = pl.tile.move(sb_mat, target_memory=pl.Mem.Right)
                initial = pl.tile.matmul(sa, sb)
                if cond < 1:
                    for _k, (carried,) in pl.range(1, init_values=(initial,)):
                        updated = pl.tile.matmul_acc(carried, sa, sb)
                        loop_result = pl.yield_(updated)
                    merged = pl.yield_(loop_result)
                else:
                    seed = pl.tile.matmul(sa, sb)
                    merged = pl.yield_(seed)
                bypass_result = pl.tile.store(initial, [0, 0], bypass_out)
                result = pl.tile.store(merged, [0, 0], out)
                return bypass_result, result

        # Retargeting ``seed`` onto ``initial`` is unsafe because ``initial``
        # remains independently observable after the if on the else path. The
        # remaining divergent Acc phi has no legal Acc-to-Acc repair move.
        with pytest.raises(InternalError, match="cannot reconcile divergent L0C accumulator buffers"):
            _run_pipeline(Before)

    def test_direct_accumulator_phi_preserves_reused_input_after_if(self):
        """A direct ``matmul_acc`` arm cannot donate a reused input read after the phi."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 64], pl.BF16],
                rhs: pl.Tensor[[64, 64], pl.BF16],
                cond: pl.Scalar[pl.INDEX],
                bypass_out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> tuple[pl.Tensor[[16, 64], pl.FP32], pl.Tensor[[16, 64], pl.FP32]]:
                sa_mat = pl.tile.load(lhs, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
                sb_mat = pl.tile.load(rhs, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
                sa = pl.tile.move(sa_mat, target_memory=pl.Mem.Left)
                sb = pl.tile.move(sb_mat, target_memory=pl.Mem.Right)
                previous = pl.tile.matmul(sa, sb)
                if cond < 1:
                    seed = pl.tile.matmul(sa, sb)
                    merged = pl.yield_(seed)
                else:
                    accumulated = pl.tile.matmul_acc(previous, sa, sb)
                    merged = pl.yield_(accumulated)
                bypass_result = pl.tile.store(previous, [0, 0], bypass_out)
                result = pl.tile.store(merged, [0, 0], out)
                return bypass_result, result

        with pytest.raises(InternalError, match="cannot reconcile divergent L0C accumulator buffers"):
            _run_pipeline(Before)

    def test_direct_accumulator_phi_preserves_stale_bare_alias_after_if(self):
        """Bare identity remains observable even when its MemRef metadata has drifted."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 64], pl.BF16],
                rhs: pl.Tensor[[64, 64], pl.BF16],
                cond: pl.Scalar[pl.INDEX],
                bypass_out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> tuple[pl.Tensor[[16, 64], pl.FP32], pl.Tensor[[16, 64], pl.FP32]]:
                sa_mat = pl.tile.load(lhs, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
                sb_mat = pl.tile.load(rhs, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
                sa = pl.tile.move(sa_mat, target_memory=pl.Mem.Left)
                sb = pl.tile.move(sb_mat, target_memory=pl.Mem.Right)
                previous = pl.tile.matmul(sa, sb)
                old_value = previous
                if cond < 1:
                    seed = pl.tile.matmul(sa, sb)
                    merged = pl.yield_(seed)
                else:
                    accumulated = pl.tile.matmul_acc(previous, sa, sb)
                    merged = pl.yield_(accumulated)
                bypass_result = pl.tile.store(old_value, [0, 0], bypass_out)
                result = pl.tile.store(merged, [0, 0], out)
                return bypass_result, result

        initialized = passes.init_mem_ref()(Before)
        aliases: dict[str, ir.Var] = {}

        class _AliasCollector(ir.IRVisitor):
            def visit_assign_stmt(self, stmt):  # type: ignore[override]
                if stmt.var.name_hint == "old_value":
                    aliases[stmt.var.name_hint] = stmt.var
                super().visit_assign_stmt(stmt)

        function = initialized.get_function("kernel")
        assert function is not None
        _AliasCollector().visit_stmt(function.body)
        old_alias = aliases["old_value"]
        old_type = old_alias.type
        assert isinstance(old_type, ir.TileType) and old_type.memref is not None
        stale_base = ir.Var("stale_acc", ir.PtrType(), old_alias.span)
        stale_memref = ir.MemRef(stale_base, 8192, old_type.memref.size_, old_alias.span)
        stale_type = ir.TileType(
            old_type.shape,
            old_type.dtype,
            stale_memref,
            old_type.tile_view,
            old_type.memory_space,
        )
        stale_alias = ir.Var(old_alias.name_hint, stale_type, old_alias.span)

        class _DriftBareAlias(ir.IRMutator):
            def visit_var(self, op):
                if op is old_alias:
                    return stale_alias
                return super().visit_var(op)

        drifted = _DriftBareAlias().visit_program(initialized)
        with pytest.raises(InternalError, match="cannot reconcile divergent L0C accumulator buffers"):
            passes.memory_reuse()(passes.materialize_semantic_aliases()(drifted))

    def test_direct_accumulator_phi_tracks_iter_arg_initializer_after_if(self):
        """A carried accumulator remains in the initializer's semantic alias family."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 64], pl.BF16],
                rhs: pl.Tensor[[64, 64], pl.BF16],
                cond: pl.Scalar[pl.INDEX],
                bypass_out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> tuple[pl.Tensor[[16, 64], pl.FP32], pl.Tensor[[16, 64], pl.FP32]]:
                sa_mat = pl.tile.load(lhs, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
                sb_mat = pl.tile.load(rhs, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
                sa = pl.tile.move(sa_mat, target_memory=pl.Mem.Left)
                sb = pl.tile.move(sb_mat, target_memory=pl.Mem.Right)
                previous = pl.tile.matmul(sa, sb)
                for _i, (carried,) in pl.range(1, init_values=(previous,)):
                    if cond < 1:
                        seed = pl.tile.matmul(sa, sb)
                        merged = pl.yield_(seed)
                    else:
                        accumulated = pl.tile.matmul_acc(carried, sa, sb)
                        merged = pl.yield_(accumulated)
                    _bypass_result = pl.tile.store(previous, [0, 0], bypass_out)
                    loop_result = pl.yield_(merged)
                result = pl.tile.store(loop_result, [0, 0], out)
                return bypass_out, result

        with pytest.raises(InternalError, match="cannot reconcile divergent L0C accumulator buffers"):
            _run_pipeline(Before)

    def test_direct_accumulator_phi_preserves_metadata_alias_after_if(self):
        """A pre-if metadata view remains an independent observer of the reused input."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 64], pl.BF16],
                rhs: pl.Tensor[[64, 64], pl.BF16],
                cond: pl.Scalar[pl.INDEX],
                bypass_out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> tuple[pl.Tensor[[16, 64], pl.FP32], pl.Tensor[[16, 64], pl.FP32]]:
                sa_mat = pl.tile.load(lhs, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
                sb_mat = pl.tile.load(rhs, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
                sa = pl.tile.move(sa_mat, target_memory=pl.Mem.Left)
                sb = pl.tile.move(sb_mat, target_memory=pl.Mem.Right)
                previous = pl.tile.matmul(sa, sb)
                old_value = pl.tile.set_validshape(previous, 16, 64)
                if cond < 1:
                    seed = pl.tile.matmul(sa, sb)
                    merged = pl.yield_(seed)
                else:
                    accumulated = pl.tile.matmul_acc(previous, sa, sb)
                    merged = pl.yield_(accumulated)
                bypass_result = pl.tile.store(old_value, [0, 0], bypass_out)
                result = pl.tile.store(merged, [0, 0], out)
                return bypass_result, result

        with pytest.raises(InternalError, match="cannot reconcile divergent L0C accumulator buffers"):
            _run_pipeline(Before)

    def test_accumulator_if_phi_same_base_disjoint_windows_are_coalesced(self):
        """Same base with a different byte window is not an aligned accumulator.

        This models post-InitMemRef IR where two Acc tiles occupy disjoint halves
        of one allocation. The fresh seed must be retargeted to the accumulator's
        exact window; base-pointer equality alone leaves the phi reading bytes
        that the seed branch never wrote.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 64], pl.BF16, pl.MemRef("mem_ddr_0", 0, 2048)],
                rhs: pl.Tensor[[64, 64], pl.BF16, pl.MemRef("mem_ddr_1", 0, 8192)],
                cond: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32, pl.MemRef("mem_ddr_2", 0, 4096)]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                mem_mat_3: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 2048)
                mem_mat_4: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 8192)
                mem_acc_5: pl.Ptr = pl.tile.alloc(pl.Mem.Acc, 8192)
                sa: pl.Tile[[16, 64], pl.BF16, pl.MemRef(mem_mat_3, 0, 2048), pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 64], [16, 64], target_memory=pl.Mem.Mat
                )
                sb: pl.Tile[[64, 64], pl.BF16, pl.MemRef(mem_mat_4, 0, 8192), pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [64, 64], [64, 64], target_memory=pl.Mem.Mat
                )
                prev: pl.Tile[[16, 64], pl.FP32, pl.MemRef(mem_acc_5, 0, 4096), pl.Mem.Acc] = pl.tile.matmul(
                    sa, sb
                )
                if cond < 1:
                    seed: pl.Tile[[16, 64], pl.FP32, pl.MemRef(mem_acc_5, 4096, 4096), pl.Mem.Acc] = (
                        pl.tile.matmul(sa, sb)
                    )
                    phi = pl.yield_(seed)
                else:
                    acc: pl.Tile[[16, 64], pl.FP32, pl.MemRef(mem_acc_5, 0, 4096), pl.Mem.Acc] = (
                        pl.tile.matmul_acc(prev, sa, sb)
                    )
                    phi = pl.yield_(acc)
                return pl.tile.store(phi, [0, 0], out)

        after = passes.memory_reuse()(Before)
        ranges = _collect_allocated_tile_ranges(after)
        for name in ("prev", "seed", "acc"):
            assert ranges[name] == (0, 4096), f"{name} did not use the canonical Acc window: {ranges}"

        phi_ranges: list[tuple[int, int]] = []

        class _IfReturnCollector(ir.IRVisitor):
            def visit_if_stmt(self, stmt):  # type: ignore[override]
                for var in stmt.return_vars:
                    tile_type = var.type
                    if isinstance(tile_type, ir.TileType) and tile_type.memref is not None:
                        offset = tile_type.memref.byte_offset_
                        assert isinstance(offset, ir.ConstInt)
                        phi_ranges.append((offset.value, tile_type.memref.size_))
                super().visit_if_stmt(stmt)

        main = after.get_function("kernel")
        assert main is not None
        _IfReturnCollector().visit_stmt(main.body)
        assert phi_ranges == [(0, 4096)]

    def test_divergent_bare_acc_alias_fails_closed(self):
        """An alias with a stale MemRef cannot select the accumulator target."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 64], pl.BF16, pl.MemRef("mem_ddr_0", 0, 2048)],
                rhs: pl.Tensor[[64, 64], pl.BF16, pl.MemRef("mem_ddr_1", 0, 8192)],
                cond: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32, pl.MemRef("mem_ddr_2", 0, 4096)]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                mem_mat_3: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 2048)
                mem_mat_4: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 8192)
                mem_acc_5: pl.Ptr = pl.tile.alloc(pl.Mem.Acc, 4096)
                mem_acc_6: pl.Ptr = pl.tile.alloc(pl.Mem.Acc, 4096)
                mem_acc_7: pl.Ptr = pl.tile.alloc(pl.Mem.Acc, 4096)
                sa: pl.Tile[[16, 64], pl.BF16, pl.MemRef(mem_mat_3, 0, 2048), pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 64], [16, 64], target_memory=pl.Mem.Mat
                )
                sb: pl.Tile[[64, 64], pl.BF16, pl.MemRef(mem_mat_4, 0, 8192), pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [64, 64], [64, 64], target_memory=pl.Mem.Mat
                )
                prev: pl.Tile[[16, 64], pl.FP32, pl.MemRef(mem_acc_5, 0, 4096), pl.Mem.Acc] = pl.tile.matmul(
                    sa, sb
                )
                if cond < 1:
                    seed: pl.Tile[[16, 64], pl.FP32, pl.MemRef(mem_acc_7, 0, 4096), pl.Mem.Acc] = (
                        pl.tile.matmul(sa, sb)
                    )
                    phi = pl.yield_(seed)
                else:
                    acc: pl.Tile[[16, 64], pl.FP32, pl.MemRef(mem_acc_5, 0, 4096), pl.Mem.Acc] = (
                        pl.tile.matmul_acc(prev, sa, sb)
                    )
                    stale_alias: pl.Tile[[16, 64], pl.FP32, pl.MemRef(mem_acc_6, 0, 4096), pl.Mem.Acc] = acc
                    phi = pl.yield_(stale_alias)
                return pl.tile.store(phi, [0, 0], out)

        with pytest.raises(InternalError, match="cannot align the accumulator branch"):
            passes.materialize_semantic_aliases()(Before)

    def test_seed_branch_write_only_clobber_blocks_acc_coalesce(self):
        """Safety gate for the accumulator-if-phi coalescer's branch-tail
        liveness scan: a *write* to the accumulator buffer after the seed (with
        no read) must block coalescing, not just a read.

        The seed branch computes the fresh ``seed`` (its own Acc buffer) and then
        a *write-only* op ``_clob`` that lands on the accumulator buffer
        (``mem_acc_5``) — a fresh matmul reading only Mat operands, so it never
        *reads* ``mem_acc_5``.  If the coalescer retargeted ``seed`` onto
        ``mem_acc_5`` (as the read-only scan would allow), ``_clob`` — sequenced
        after ``seed`` — would overwrite the yielded value before the phi is read.
        The scan must therefore reject a later write of the target base, not only
        a later read (``SubtreeReadsBase`` alone misses the write-only clobber
        because the read collector skips the LHS definition of each stmt).

        Authored in fully-lowered form (explicit allocs + MemRefs) and run through
        ``memory_reuse`` alone: the clobbering alias is a specific buffer layout
        that only surfaces after allocation, so it cannot be expressed through the
        high-level ``init_mem_ref`` path (which hands every tile a distinct base).
        The required safety decline leaves divergent Acc buffers. Because no
        legal Acc->Acc move exists, YieldFixup must reject this unlowerable shape.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 64], pl.BF16, pl.MemRef("mem_ddr_0", 0, 2048)],
                rhs: pl.Tensor[[64, 64], pl.BF16, pl.MemRef("mem_ddr_1", 0, 8192)],
                cond: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32, pl.MemRef("mem_ddr_2", 0, 4096)]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                mem_mat_3: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 2048)
                mem_mat_4: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 8192)
                mem_acc_5: pl.Ptr = pl.tile.alloc(pl.Mem.Acc, 4096)
                mem_acc_6: pl.Ptr = pl.tile.alloc(pl.Mem.Acc, 4096)
                sa: pl.Tile[[16, 64], pl.BF16, pl.MemRef(mem_mat_3, 0, 2048), pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 64], [16, 64], target_memory=pl.Mem.Mat
                )
                sb: pl.Tile[[64, 64], pl.BF16, pl.MemRef(mem_mat_4, 0, 8192), pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [64, 64], [64, 64], target_memory=pl.Mem.Mat
                )
                prev: pl.Tile[[16, 64], pl.FP32, pl.MemRef(mem_acc_5, 0, 4096), pl.Mem.Acc] = pl.tile.matmul(
                    sa, sb
                )
                if cond < 1:
                    seed: pl.Tile[[16, 64], pl.FP32, pl.MemRef(mem_acc_6, 0, 4096), pl.Mem.Acc] = (
                        pl.tile.matmul(sa, sb)
                    )
                    # Write-only clobber of the accumulator buffer mem_acc_5: a
                    # fresh matmul reading only Mat operands, so it never *reads*
                    # mem_acc_5. Sequenced after `seed`, before the yield. Left
                    # deliberately unread (``_`` prefix) — only its write to the
                    # accumulator base matters; a read here would already trip the
                    # read-only scan and mask the write-only gap this test guards.
                    _clob: pl.Tile[[16, 64], pl.FP32, pl.MemRef(mem_acc_5, 0, 4096), pl.Mem.Acc] = (
                        pl.tile.matmul(sa, sb)
                    )
                    phi: pl.Tile[[16, 64], pl.FP32, pl.MemRef(mem_acc_6, 0, 4096), pl.Mem.Acc] = pl.yield_(
                        seed
                    )
                else:
                    acc: pl.Tile[[16, 64], pl.FP32, pl.MemRef(mem_acc_5, 0, 4096), pl.Mem.Acc] = (
                        pl.tile.matmul_acc(prev, sa, sb)
                    )
                    phi: pl.Tile[[16, 64], pl.FP32, pl.MemRef(mem_acc_5, 0, 4096), pl.Mem.Acc] = pl.yield_(
                        acc
                    )
                result: pl.Tensor[[16, 64], pl.FP32, pl.MemRef("mem_ddr_2", 0, 4096)] = pl.tile.store(
                    phi, [0, 0], out
                )
                return result

        with pytest.raises(InternalError, match="cannot reconcile divergent L0C accumulator buffers"):
            passes.memory_reuse()(Before)

    def test_retargeter_declines_when_target_still_live(self):
        """Safety check: if target's base is read after the candidate
        producer (here, via another op that reads the iter_arg), the
        retargeter must leave the producer alone so that the iter_arg's
        value is preserved until its last read. YieldFixup then inserts
        a tile.move to unify the yield to the iter_arg buffer.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                init_0: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_tensor, [0, 0], [64, 64]
                )
                for _i, (acc_0,) in pl.range(0, 4, init_values=(init_0,)):
                    tmp: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(acc_0, acc_0)
                    # `other` reads acc_0 AFTER tmp is written. If the
                    # retargeter retyped tmp onto acc_0's buffer here, the
                    # subsequent read of acc_0 would see the already-
                    # clobbered value. So the retargeter must decline.
                    other: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.mul(tmp, acc_0)
                    _use: pl.Tensor[[64, 64], pl.FP32] = pl.store(other, [0, 0], output)
                    loop_out = pl.yield_(tmp)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(loop_out, [0, 0], output)
                return result

        # tmp stays on its own buffer mem_vec_3 (retargeter declined).
        # YieldFixup inserts tmp_mv = tile.move(tmp, ...) onto the iter_arg
        # buffer mem_vec_2, and loop_out yields tmp_mv.
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_4: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                init_0: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_tensor, [0, 0], [64, 64], [64, 64]
                )
                for _i, (acc_0,) in pl.range(4, init_values=(init_0,)):
                    tmp: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = pl.tile.add(
                        acc_0, acc_0
                    )
                    other: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_4, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.mul(tmp, acc_0)
                    )
                    _use: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                        other, [0, 0], output
                    )
                    tmp_mv: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.move(tmp, target_memory=pl.Mem.Vec)
                    )
                    loop_out: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = (
                        pl.yield_(tmp_mv)
                    )
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    loop_out, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_retargeter_declines_when_read_after_nested_if(self):
        """Regression test for the ancestor-walking liveness check.

        The yield producer (``tile_c``) sits inside an IfStmt branch, but
        a subsequent op reads ``acc_0`` *after* the IfStmt in the
        enclosing loop body.  An innermost-branch-only liveness check
        would miss this read and incorrectly retype ``tile_c`` onto
        ``acc_0``'s buffer, clobbering the iter_arg before the post-
        IfStmt read runs.  The ancestor-walking check sees the read and
        declines.

        The post-IfStmt read is expressed as ``pl.store(acc_0, ...)``
        directly rather than via an intermediate ``side = op(acc_0)`` so
        the assertion is not muddied by any lifetime-coalescing that
        could place ``side`` and ``if_result`` in the same buffer.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                init_0: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    input_tensor, [0, 0], [64, 64]
                )
                for i, (acc_0,) in pl.range(0, 4, init_values=(init_0,)):
                    if i < 2:
                        tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(acc_0, acc_0)
                        if_result = pl.yield_(tile_c)
                    else:
                        if_result = pl.yield_(acc_0)
                    # Reads acc_0 (target base) AFTER the IfStmt.
                    _use: pl.Tensor[[64, 64], pl.FP32] = pl.store(acc_0, [0, 0], output)
                    loop_out = pl.yield_(if_result)
                result: pl.Tensor[[64, 64], pl.FP32] = pl.store(loop_out, [0, 0], output)
                return result

        # acc_0/init_0 share mem_vec_2.  tile_c stays on mem_vec_3 (NOT
        # retargeted onto mem_vec_2) because the liveness check detects
        # the post-IfStmt read of acc_0.  YieldFixup then inserts a
        # tile.move to unify if_result to the iter_arg buffer at the yield.
        #
        # The else arm yields the iter_arg, which lives on mem_vec_2 while the
        # phi is on mem_vec_3, so it needs its own tile.move into the phi
        # buffer -- without it mem_vec_3 is unwritten on that path and the
        # carry writeback below copies stale data back onto acc_0.
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                input_tensor: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_0", 0, 16384)],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_3: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                init_0: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = pl.tile.load(
                    input_tensor, [0, 0], [64, 64], [64, 64]
                )
                for i, (acc_0,) in pl.range(4, init_values=(init_0,)):
                    if i < 2:
                        tile_c: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = (
                            pl.tile.add(acc_0, acc_0)
                        )
                        if_result: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = (
                            pl.yield_(tile_c)
                        )
                    else:
                        acc_0_mv: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = (
                            pl.tile.move(acc_0, target_memory=pl.Mem.Vec)
                        )
                        if_result: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_3, 0, 16384), pl.Mem.Vec] = (
                            pl.yield_(acc_0_mv)
                        )
                    _use: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                        acc_0, [0, 0], output
                    )
                    if_result_mv: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.move(if_result, target_memory=pl.Mem.Vec)
                    )
                    loop_out: pl.Tile[[64, 64], pl.FP32, pl.MemRef(mem_vec_2, 0, 16384), pl.Mem.Vec] = (
                        pl.yield_(if_result_mv)
                    )
                result: pl.Tensor[[64, 64], pl.FP32, pl.MemRef("mem_ddr_1", 0, 16384)] = pl.tile.store(
                    loop_out, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_retargeter_declines_for_not_inplace_safe_op(self):
        """Regression test for the not_inplace_safe check.

        ``tile.mrgsort_format1`` is registered ``.not_inplace_safe()`` —
        its implementation requires distinct src/dst buffers.  In a
        merge-sort accumulator loop the yield producer both reads and
        (would) write ``tile_iter``'s buffer, so retargeting ``merged``
        onto that buffer creates an in-place execution the op cannot
        handle and fails at runtime with NPU error 507017
        (``rtStreamSynchronize AICPU failed``).  The retargeter must
        decline, and YieldFixup then inserts a ``tile.move`` to unify
        the yield with the iter_arg buffer.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                src_tensor: pl.Tensor[[1, 2048], pl.FP32],
                idx_tensor: pl.Tensor[[1, 2048], pl.UINT32],
                val_output: pl.Out[pl.Tensor[[1, 2048], pl.FP32]],
            ) -> pl.Tensor[[1, 2048], pl.FP32]:
                # Pinned via the annotation (not a kwarg): this pipeline stops before
                # InferTileMemorySpace, so the space has to come from the source.
                src_tile: pl.Tile[[1, 2048], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    src_tensor, [0, 0], [1, 2048]
                )
                idx_tile: pl.Tile[[1, 2048], pl.UINT32, pl.MemorySpace.Vec] = pl.load(
                    idx_tensor, [0, 0], [1, 2048]
                )
                sorted_tile: pl.Tile[[1, 4096], pl.FP32] = pl.tile.sort32(src_tile, idx_tile)
                for i, (tile_iter,) in pl.range(3, init_values=(sorted_tile,)):
                    block_len = 1 << (6 + i * 2)
                    merged: pl.Tile[[1, 4096], pl.FP32] = pl.tile.mrgsort(tile_iter, block_len=block_len)
                    result = pl.yield_(merged)
                vals: pl.Tile[[1, 2048], pl.FP32] = pl.tile.gather_mask(
                    result, mask_pattern=pl.tile.MaskPattern.P0101
                )
                out_val: pl.Tensor[[1, 2048], pl.FP32] = pl.store(vals, [0, 0], val_output)
                return out_val

        # tile_iter/sorted_tile/result live on mem_vec_5 (loop-carry buffer).
        # `merged` is allocated on its own buffer mem_vec_6 so src (tile_iter
        # on mem_vec_5) and dst (merged on mem_vec_6) differ — the retargeter
        # still declines because mrgsort cannot run src==dst.  YieldFixup
        # inserts merged_mv on mem_vec_5 so the yield matches the iter_arg.
        # Global largest-first packing additionally lets the two 8 KB tiles
        # src_tile and vals (both lifetime-disjoint from `merged`) reuse
        # `merged`'s larger 16 KB mem_vec_6 buffer, so only three Vec buffers
        # are allocated instead of four.
        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                src_tensor: pl.Tensor[[1, 2048], pl.FP32, pl.MemRef("mem_ddr_0", 0, 8192)],
                idx_tensor: pl.Tensor[[1, 2048], pl.UINT32, pl.MemRef("mem_ddr_1", 0, 8192)],
                val_output: pl.Out[pl.Tensor[[1, 2048], pl.FP32, pl.MemRef("mem_ddr_2", 0, 8192)]],
            ) -> pl.Tensor[[1, 2048], pl.FP32]:
                mem_vec_4: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 8192)
                mem_vec_5: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                mem_vec_6: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384)
                src_tile: pl.Tile[
                    [1, 2048], pl.FP32, pl.MemRef(mem_vec_6, pl.const(0, pl.INDEX), 8192), pl.Mem.Vec
                ] = pl.tile.load(src_tensor, [0, 0], [1, 2048], [1, 2048])
                idx_tile: pl.Tile[[1, 2048], pl.UINT32, pl.MemRef(mem_vec_4, 0, 8192), pl.Mem.Vec] = (
                    pl.tile.load(idx_tensor, [0, 0], [1, 2048], [1, 2048])
                )
                sorted_tile: pl.Tile[[1, 4096], pl.FP32, pl.MemRef(mem_vec_5, 0, 16384), pl.Mem.Vec] = (
                    pl.tile.sort32(src_tile, idx_tile)
                )
                for i, (tile_iter,) in pl.range(3, init_values=(sorted_tile,)):
                    block_len = 1 << (6 + i * 2)
                    merged: pl.Tile[[1, 4096], pl.FP32, pl.MemRef(mem_vec_6, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.mrgsort(tile_iter, block_len=block_len)
                    )
                    merged_mv: pl.Tile[[1, 4096], pl.FP32, pl.MemRef(mem_vec_5, 0, 16384), pl.Mem.Vec] = (
                        pl.tile.move(merged, target_memory=pl.Mem.Vec)
                    )
                    result: pl.Tile[[1, 4096], pl.FP32, pl.MemRef(mem_vec_5, 0, 16384), pl.Mem.Vec] = (
                        pl.yield_(merged_mv)
                    )
                vals: pl.Tile[
                    [1, 2048], pl.FP32, pl.MemRef(mem_vec_6, pl.const(0, pl.INDEX), 8192), pl.Mem.Vec
                ] = pl.tile.gather_mask(result, mask_pattern=pl.tile.MaskPattern.P0101)
                out_val: pl.Tensor[[1, 2048], pl.FP32, pl.MemRef("mem_ddr_2", 0, 8192)] = pl.tile.store(
                    vals, [0, 0], val_output
                )
                return out_val

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

    def test_predicated_pipelined_kloop_uses_one_acc_buffer(self):
        """The migration target for the peel the sibling test rejects.

        Spelling the same stage-2 pipelined split-K reduction as one predicated
        ``tile.matmul_acc(c_iter, sa, sb, init_cond=(ko == 0))`` keeps the whole
        accumulator chain (``tile.create`` init + the per-block accumulate + the
        loop yield) on ONE Acc allocation with no ``tile.move`` -- exactly what
        the deleted coalescer used to reconstruct after the fact. Runs the real
        ``lower_pipeline_loops`` under BASIC verification, so this checks legal
        IR, not just a buffer count.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[176, 192], pl.BF16],
                rhs: pl.Tensor[[192, 176], pl.BF16],
                out: pl.Out[pl.Tensor[[176, 176], pl.FP32]],
            ) -> pl.Tensor[[176, 176], pl.FP32]:
                lhs_mat: pl.Tile[[176, 192], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [176, 192], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[192, 176], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [192, 176], target_memory=pl.Mem.Mat
                )
                c_init: pl.Tile[[176, 176], pl.FP32, pl.Mem.Acc] = pl.tile.create(
                    [176, 176], dtype=pl.FP32, target_memory=pl.Mem.Acc
                )
                for ko, (c_iter,) in pl.pipeline(0, 192, 64, init_values=(c_init,), stage=2):
                    sa: pl.Tile[[176, 64], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                        lhs_mat, 0, ko, shape=[176, 64], target_memory=pl.Mem.Left
                    )
                    sb: pl.Tile[[64, 176], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                        rhs_mat, ko, 0, shape=[64, 176], target_memory=pl.Mem.Right
                    )
                    c_acc: pl.Tile[[176, 176], pl.FP32, pl.Mem.Acc] = pl.tile.matmul_acc(
                        c_iter, sa, sb, init_cond=(ko == 0)
                    )
                    c: pl.Tile[[176, 176], pl.FP32, pl.Mem.Acc] = pl.yield_(c_acc)
                result: pl.Tensor[[176, 176], pl.FP32] = pl.store(c, [0, 0], out)
                return result

        peeled = passes.init_mem_ref()(passes.lower_pipeline_loops()(Before))

        with passes.PassContext([], passes.VerificationLevel.BASIC, enable_buffer_ir=False):
            legacy_after = passes.memory_reuse()(passes.materialize_semantic_aliases()(peeled))
        _assert_single_acc_buffer_no_move(legacy_after, "PYPTO")

        with passes.PassContext(
            [],
            passes.VerificationLevel.BASIC,
            memory_planner=passes.MemoryPlanner.DSA_RP,
            enable_buffer_ir=False,
        ):
            dsa_after = passes.materialize_semantic_aliases()(peeled)
        _assert_single_acc_buffer_no_move(dsa_after, "DSA_RP")

    def test_peel_inside_a_carrying_loop_still_compiles(self):
        """The common source spelling of split-K -- an ``if k == 0`` peel *inside*
        a loop that carries the accumulator -- must keep compiling.

        ``MaterializeSemanticAliases`` propagates the carry's buffer down through
        the if-phi into BOTH arms, so the two producers land on the accumulator
        buffer and no divergence ever reaches YieldFixup. This is the shape of
        every existing peeled kernel, so it is the regression guard that the
        diagnostic does not fire on code that compiles today.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 192], pl.BF16],
                rhs: pl.Tensor[[192, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[16, 192], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 192], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[192, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [192, 64], target_memory=pl.Mem.Mat
                )
                c_init: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.create(
                    [16, 64], dtype=pl.FP32, target_memory=pl.Mem.Acc
                )
                for ko, (c_iter,) in pl.range(0, 192, 64, init_values=(c_init,)):
                    sa: pl.Tile[[16, 64], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                        lhs_mat, 0, ko, shape=[16, 64], target_memory=pl.Mem.Left
                    )
                    sb: pl.Tile[[64, 64], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                        rhs_mat, ko, 0, shape=[64, 64], target_memory=pl.Mem.Right
                    )
                    if ko == 0:
                        c_first: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(sa, sb)
                        c_phi: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.yield_(c_first)
                    else:
                        c_acc: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul_acc(c_iter, sa, sb)
                        c_phi: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.yield_(c_acc)
                    c: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.yield_(c_phi)
                result: pl.Tensor[[16, 64], pl.FP32] = pl.store(c, [0, 0], out)
                return result

        _assert_single_acc_buffer_no_move(_run_pipeline(Before), "peel-in-carry")

    def test_predicated_accumulate_inside_a_carrying_loop(self):
        """The ``init_cond`` spelling of the peel above lowers to the same result.

        Keeps the diagnostic's advice testable rather than aspirational: the form
        the message recommends must reach one Acc allocation with no ``tile.move``.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 192], pl.BF16],
                rhs: pl.Tensor[[192, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[16, 192], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 192], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[192, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [192, 64], target_memory=pl.Mem.Mat
                )
                c_init: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.create(
                    [16, 64], dtype=pl.FP32, target_memory=pl.Mem.Acc
                )
                for ko, (c_iter,) in pl.range(0, 192, 64, init_values=(c_init,)):
                    sa: pl.Tile[[16, 64], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                        lhs_mat, 0, ko, shape=[16, 64], target_memory=pl.Mem.Left
                    )
                    sb: pl.Tile[[64, 64], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                        rhs_mat, ko, 0, shape=[64, 64], target_memory=pl.Mem.Right
                    )
                    c_acc: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul_acc(
                        c_iter, sa, sb, init_cond=(ko == 0)
                    )
                    c: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.yield_(c_acc)
                result: pl.Tensor[[16, 64], pl.FP32] = pl.store(c, [0, 0], out)
                return result

        _assert_single_acc_buffer_no_move(_run_pipeline(Before), "init_cond-in-carry")

    def test_preserves_split_metadata(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.AIV, attrs={"split": pl.SplitMode.UP_DOWN})
            def vector_producer(
                self,
                input_tensor: pl.Tensor[[16, 16], pl.FP16],
                output: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
            ) -> pl.Tensor[[16, 16], pl.FP16]:
                tile_a: pl.Tile[[16, 16], pl.FP16, pl.MemorySpace.Vec] = pl.load(
                    input_tensor, [0, 0], [16, 16]
                )
                tile_b: pl.Tile[[16, 16], pl.FP16, pl.MemorySpace.Vec] = pl.add(tile_a, tile_a)
                result: pl.Tensor[[16, 16], pl.FP16] = pl.store(tile_b, [0, 0], output)
                return result

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIV, attrs={"split": pl.SplitMode.UP_DOWN})
            def vector_producer(
                self,
                input_tensor: pl.Tensor[[16, 16], pl.FP16, pl.MemRef("mem_ddr_0", 0, 512)],
                output: pl.Out[pl.Tensor[[16, 16], pl.FP16, pl.MemRef("mem_ddr_1", 0, 512)]],
            ) -> pl.Tensor[[16, 16], pl.FP16]:
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 512)
                tile_a: pl.Tile[[16, 16], pl.FP16, pl.MemRef(mem_vec_2, 0, 512), pl.Mem.Vec] = pl.tile.load(
                    input_tensor, [0, 0], [16, 16], [16, 16]
                )
                tile_b: pl.Tile[[16, 16], pl.FP16, pl.MemRef(mem_vec_2, 0, 512), pl.Mem.Vec] = pl.tile.add(
                    tile_a, tile_a
                )
                result: pl.Tensor[[16, 16], pl.FP16, pl.MemRef("mem_ddr_1", 0, 512)] = pl.tile.store(
                    tile_b, [0, 0], output
                )
                return result

        After = _run_pipeline(Before)
        ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))

        # Sanity: split metadata round-trips through the pass.
        after_vp = After.get_function("vector_producer")
        assert after_vp is not None
        assert after_vp.split == ir.SplitMode.UP_DOWN


class TestWhileNestedAliasTraversal:
    """Scalar while wrappers must preserve nested alias rules and their safety checks."""

    @pytest.mark.parametrize(
        "first_loop",
        ["runtime_for", "zero_for", "positive_for", "descending_for", "runtime_while", "zero_while"],
    )
    @pytest.mark.parametrize("observe_result", [False, True], ids=["unused_result", "observed_result"])
    @pytest.mark.parametrize("forward_carry", [False, True], ids=["reload_yield", "forward_yield"])
    def test_zero_trip_result_observes_initializer(self, first_loop, observe_result, forward_carry):
        """A zero-trip result can observe an old seed without ever reading its carry."""
        if first_loop.endswith("for"):
            bounds = {
                "runtime_for": "trips",
                "zero_for": "0",
                "positive_for": "2",
                "descending_for": "2, 0, -1",
            }[first_loop]
            header = f"            for _first, (_carry,) in pl.range({bounds}, init_values=(seed,)):\n"
            first_yield = "                first_result = pl.yield_(first_reload)\n"
        else:
            bound = "trips" if first_loop == "runtime_while" else "0"
            header = (
                "            for _carry, step in pl.while_(init_values=(seed, 0)):\n"
                f"                pl.cond(step < {bound})\n"
            )
            first_yield = "                first_result, _steps = pl.yield_(first_reload, step + 1)\n"
        observation = (
            "            snapshot = pl.tile.move(first_result, target_memory=pl.Mem.Vec)\n"
            "            _observed = pl.tile.store(snapshot, [0, 0], observed)\n"
            if observe_result
            else ""
        )
        if forward_carry:
            first_yield = first_yield.replace("first_reload", "_carry")
        before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, pool: pl.Tensor[[32, 32], pl.FP16], trips: pl.Scalar[pl.INDEX],
               observed: pl.Out[pl.Tensor[[16, 32], pl.FP16]],
               out: pl.Out[pl.Tensor[[16, 32], pl.FP16]]) -> pl.Tensor[[16, 32], pl.FP16]:
        seed = pl.tile.load(pool, [0, 0], [16, 32], target_memory=pl.Mem.Mat)
        for (wave,) in pl.while_(init_values=(0,)):
            pl.cond(wave < 2)
{header}                first_reload = pl.tile.load(pool, [16, 0], [16, 32], target_memory=pl.Mem.Mat)
{first_yield}{observation}            for _second, (_unused,) in pl.range(2, init_values=(seed,)):
                replacement = pl.tile.load(pool, [16, 0], [16, 32], target_memory=pl.Mem.Mat)
                result = pl.yield_(replacement)
            vector = pl.tile.move(result, target_memory=pl.Mem.Vec)
            _used = pl.tile.store(vector, [0, 0], out)
            _wave_out = pl.yield_(wave + 1)
        return out
""")
        after = passes.materialize_semantic_aliases()(passes.init_mem_ref()(before))
        refs = _collect_named_tile_memrefs(after, {"seed", "replacement"})
        can_skip = first_loop not in {"positive_for", "descending_for"}
        if observe_result and (can_skip or forward_carry):
            assert not ir.MemRef.may_alias(refs["seed"], refs["replacement"]), after.as_python()
        else:
            assert _same_base_address(refs["seed"], refs["replacement"]), after.as_python()

    @pytest.mark.parametrize(
        "first_loop", ["for", "while", "alias", "view", "dead_for", "dead_while", "dead_while_result"]
    )
    @pytest.mark.parametrize("buffer_ir", [False, True], ids=["legacy_storage", "buffer_ir"])
    def test_unused_forwarded_accumulator_allows_retarget(self, first_loop, buffer_ir):
        """Forwarding an unused Acc carry must not require an unsupported Acc copy."""
        forwarding = (
            "            for _first, (carry,) in pl.range(2, init_values=(seed,)):\n"
            "                _unused = pl.yield_(carry)\n"
            if first_loop == "for"
            else "            for carry, step in pl.while_(init_values=(seed, 0)):\n"
            "                pl.cond(step < 2)\n"
            "                _unused, _steps = pl.yield_(carry, step + 1)\n"
        )
        carry_seed = "seed"
        other_seed = ""
        if first_loop in {"alias", "view"}:
            value = "seed" if first_loop == "alias" else "pl.tile.reshape(seed, [16, 64])"
            forwarding = f"            alias = {value}\n"
            carry_seed = "alias"
        if first_loop == "dead_for":
            forwarding = (
                "            for _dead in pl.range(0, 1, -1):\n"
                "                _unreachable_store = pl.tile.store(seed, [0, 0], out)\n"
            )
        elif first_loop == "dead_while":
            forwarding = (
                "            for (step,) in pl.while_(init_values=(0,)):\n"
                "                pl.cond(False)\n"
                "                _unreachable_store = pl.tile.store(seed, [0, 0], out)\n"
                "                _unused_step = pl.yield_(step + 1)\n"
            )
        elif first_loop == "dead_while_result":
            other_seed = "        other = pl.tile.matmul(sa, sb)\n"
            forwarding = (
                "            for carry, step in pl.while_(init_values=(other, 0)):\n"
                "                pl.cond(False)\n"
                "                first_result, _unused_step = pl.yield_(seed, step + 1)\n"
                "            _first_used = pl.tile.store(first_result, [0, 0], out)\n"
            )
        before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, lhs: pl.Tensor[[16, 64], pl.BF16], rhs: pl.Tensor[[64, 64], pl.BF16],
               out: pl.Out[pl.Tensor[[16, 64], pl.FP32]]) -> pl.Tensor[[16, 64], pl.FP32]:
        lhs_mat = pl.tile.load(lhs, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
        rhs_mat = pl.tile.load(rhs, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        sa = pl.tile.extract(lhs_mat, 0, 0, [16, 64], target_memory=pl.Mem.Left)
        sb = pl.tile.extract(rhs_mat, 0, 0, [64, 64], target_memory=pl.Mem.Right)
        seed = pl.tile.matmul(sa, sb)
{other_seed}        for (wave,) in pl.while_(init_values=(0,)):
            pl.cond(wave < 2)
{forwarding}            for _second, (_carry,) in pl.range(2, init_values=({carry_seed},)):
                replacement = pl.tile.matmul(sa, sb)
                result = pl.yield_(replacement)
            _used = pl.tile.store(result, [0, 0], out)
            _wave_out = pl.yield_(wave + 1)
        return out
""")
        with passes.PassContext([], enable_buffer_ir=buffer_ir):
            after = passes.materialize_semantic_aliases()(passes.init_mem_ref()(before))
        refs = _collect_named_tile_memrefs(after, {"seed", "replacement"})
        assert _same_base_address(refs["seed"], refs["replacement"]), after.as_python()
        _assert_carry_yield_lands_in_its_buffer(after)

    @pytest.mark.parametrize("bounds", ["0", "1", "2", "2, 1, -1"])
    @pytest.mark.parametrize("observe_result", [False, True])
    def test_forwarding_yield_requires_reachable_consumer(self, bounds, observe_result):
        """Only a reachable result/backedge can observe the other external seed."""
        observation = (
            "            snapshot = pl.tile.move(first_result, target_memory=pl.Mem.Vec)\n"
            "            _first_used = pl.tile.store(snapshot, [0, 0], out)\n"
            if observe_result
            else ""
        )
        before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, pool: pl.Tensor[[32, 32], pl.FP16],
               out: pl.Out[pl.Tensor[[16, 32], pl.FP16]]) -> pl.Tensor[[16, 32], pl.FP16]:
        seed = pl.tile.load(pool, [0, 0], [16, 32], target_memory=pl.Mem.Mat)
        initial = pl.tile.load(pool, [16, 0], [16, 32], target_memory=pl.Mem.Mat)
        for (wave,) in pl.while_(init_values=(0,)):
            pl.cond(wave < 2)
            for _first, (carry,) in pl.range({bounds}, init_values=(initial,)):
                vector = pl.tile.move(carry, target_memory=pl.Mem.Vec)
                _used = pl.tile.store(vector, [0, 0], out)
                first_result = pl.yield_(seed)
{observation}            for _second, (_unused,) in pl.range(2, init_values=(seed,)):
                replacement = pl.tile.load(pool, [16, 0], [16, 32], target_memory=pl.Mem.Mat)
                result = pl.yield_(replacement)
            final_vector = pl.tile.move(result, target_memory=pl.Mem.Vec)
            _final_used = pl.tile.store(final_vector, [0, 0], out)
            _wave_out = pl.yield_(wave + 1)
        return out
""")
        with passes.PassContext([], enable_buffer_ir=False):
            after = passes.materialize_semantic_aliases()(passes.init_mem_ref()(before))
        refs = _collect_named_tile_memrefs(after, {"seed", "replacement"})
        observed = bounds == "2" or (observe_result and bounds != "0")
        if observed:
            assert not ir.MemRef.may_alias(refs["seed"], refs["replacement"]), after.as_python()
        else:
            assert _same_base_address(refs["seed"], refs["replacement"]), after.as_python()

    @pytest.mark.parametrize("effect", ["write", "read", "read_write"])
    def test_operand_effect_controls_old_payload_observation(self, effect):
        """Scratch writes discard old contents; reads and read-modify-writes retain them."""
        operation = {
            "write": "pl.tile.sels(mask, src, seed, -1.0)",
            "read": "pl.tile.add(seed, src)",
            "read_write": "pl.tile.assemble(seed, src, [0, 0])",
        }[effect]
        before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, pool: pl.Tensor[[16, 16], pl.FP32],
               out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
        seed = pl.tile.load(pool, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
        src = pl.tile.load(pool, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
        mask = pl.tile.cmps(src, 0.0, cmp_type=4)
        for (wave,) in pl.while_(init_values=(0,)):
            pl.cond(wave < 2)
            observed = {operation}
            _observed = pl.tile.store(observed, [0, 0], out)
            for _inner, (_carry,) in pl.range(2, init_values=(seed,)):
                replacement = pl.tile.load(pool, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
                result = pl.yield_(replacement)
            _used = pl.tile.store(result, [0, 0], out)
            _wave_out = pl.yield_(wave + 1)
        return out
""")
        after = passes.materialize_semantic_aliases()(passes.init_mem_ref()(before))
        refs = _collect_named_tile_memrefs(after, {"seed", "replacement"})
        if effect == "write":
            assert _same_base_address(refs["seed"], refs["replacement"]), after.as_python()
        else:
            assert not ir.MemRef.may_alias(refs["seed"], refs["replacement"]), after.as_python()

    @pytest.mark.parametrize("trips", [1, 2])
    @pytest.mark.parametrize("read_handle", ["seed", "carry", "view"])
    def test_for_backedge_preserves_original_seed(self, trips, read_handle):
        """A seed defined inside While is still old across the nested For backedge."""
        observation = "pl.tile.reshape(seed, [16, 64])" if read_handle == "view" else read_handle
        before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, lhs: pl.Tensor[[16, 64], pl.BF16], rhs: pl.Tensor[[64, 64], pl.BF16],
               out: pl.Out[pl.Tensor[[16, 64], pl.FP32]]) -> pl.Tensor[[16, 64], pl.FP32]:
        lhs_mat = pl.tile.load(lhs, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
        rhs_mat = pl.tile.load(rhs, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        sa = pl.tile.extract(lhs_mat, 0, 0, [16, 64], target_memory=pl.Mem.Left)
        sb = pl.tile.extract(rhs_mat, 0, 0, [64, 64], target_memory=pl.Mem.Right)
        for (wave,) in pl.while_(init_values=(0,)):
            pl.cond(wave < 2)
            seed = pl.tile.matmul(sa, sb)
            for _inner, (carry,) in pl.range({trips}, init_values=(seed,)):
                observed = {observation}
                _old_used = pl.tile.store(observed, [0, 0], out)
                replacement = pl.tile.matmul(sa, sb)
                result = pl.yield_(replacement)
            _used = pl.tile.store(result, [0, 0], out)
            _wave_out = pl.yield_(wave + 1)
        return out
""")
        after = passes.materialize_semantic_aliases()(passes.init_mem_ref()(before))
        refs = _collect_named_tile_memrefs(after, {"seed", "replacement"})
        if trips > 1 and read_handle != "carry":
            assert not ir.MemRef.may_alias(refs["seed"], refs["replacement"]), after.as_python()
        else:
            assert _same_base_address(refs["seed"], refs["replacement"]), after.as_python()
            _assert_carry_yield_lands_in_its_buffer(after)

    @pytest.mark.parametrize("inner_trips", [1, 2])
    def test_nested_identity_loop_follows_isolated_carry(self, inner_trips):
        """An entry copy must reanchor nested identity carries before lifetime analysis."""
        before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, pool: pl.Tensor[[16, 16], pl.FP32],
               out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
        seed = pl.tile.load(pool, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
        for _outer, (carry,) in pl.range(2, init_values=(seed,)):
            for _inner, (inner,) in pl.range({inner_trips}, init_values=(carry,)):
                inner_result = pl.yield_(inner)
            observed = inner_result
            _observed = pl.tile.store(observed, [0, 0], out)
            replacement = pl.tile.add(carry, seed)
            result = pl.yield_(replacement)
        _used = pl.tile.store(result, [0, 0], out)
        return out
""")
        after = passes.materialize_semantic_aliases()(passes.init_mem_ref()(before))
        refs = _collect_named_tile_memrefs(after, {"seed", "observed", "replacement"})
        assert not ir.MemRef.may_alias(refs["seed"], refs["replacement"]), after.as_python()
        assert _same_base_address(refs["observed"], refs["replacement"]), after.as_python()
        _assert_carry_yield_lands_in_its_buffer(after)

    def test_nested_carry_chain_preserves_intermediate_version(self):
        """An inner carry restarts from the outer carry on every intervening While entry."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                pool: pl.Tensor[[16, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
            ) -> pl.Tensor[[16, 32], pl.FP32]:
                seed = pl.tile.load(pool, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
                for _outer, (outer_carry,) in pl.range(2, init_values=(seed,)):
                    for (wave,) in pl.while_(init_values=(0,)):
                        pl.cond(wave < 2)
                        for _inner, (inner_carry,) in pl.range(2, init_values=(outer_carry,)):
                            replacement = pl.tile.add(inner_carry, inner_carry)
                            result = pl.yield_(replacement)
                        _used = pl.tile.store(result, [0, 0], out)
                        _wave_out = pl.yield_(wave + 1)
                    _outer_out = pl.yield_(outer_carry)
                return out

        after = passes.materialize_semantic_aliases()(passes.init_mem_ref()(Before))
        refs = _collect_named_tile_memrefs(after, {"seed", "replacement"})
        assert not ir.MemRef.may_alias(refs["seed"], refs["replacement"]), after.as_python()

    @pytest.mark.parametrize("outer_kind", ["for", "while"])
    @pytest.mark.parametrize("read_carry", [False, True], ids=["unused_binding", "observed_carry"])
    @pytest.mark.parametrize("seed_scope", ["outside", "inside"])
    def test_while_carry_observation_survives_outer_reentry(self, outer_kind, read_carry, seed_scope):
        """A later reload must preserve a seed read through a While on the next outer entry."""
        seed = "        seed = pl.tile.load(pool, [0, 0], [16, 32], target_memory=pl.Mem.Mat)\n"
        outside = seed if seed_scope == "outside" else ""
        inside = "    " + seed if seed_scope == "inside" else ""
        outer = (
            "        for wave in pl.range(2):\n"
            if outer_kind == "for"
            else "        for (wave,) in pl.while_(init_values=(0,)):\n            pl.cond(wave < 2)\n"
        )
        observation = (
            "                snapshot = pl.tile.move(current, target_memory=pl.Mem.Vec)\n"
            "                _observed = pl.tile.store(snapshot, [0, 0], observed)\n"
            if read_carry
            else ""
        )
        carry_yield = (
            "                _current_out, _step_out = pl.yield_(current, step + 1)\n"
            if read_carry
            else "                reloaded = pl.tile.load(pool, [0, 0], [16, 32], target_memory=pl.Mem.Mat)\n"
            "                _current_out, _step_out = pl.yield_(reloaded, step + 1)\n"
        )
        outer_yield = "            _wave_out = pl.yield_(wave + 1)\n" if outer_kind == "while" else ""
        before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, pool: pl.Tensor[[16, 32], pl.FP16],
               observed: pl.Out[pl.Tensor[[16, 32], pl.FP16]],
               out: pl.Out[pl.Tensor[[16, 32], pl.FP16]]) -> pl.Tensor[[16, 32], pl.FP16]:
{outside}{outer}{inside}            for current, step in pl.while_(init_values=(seed, 0)):
                pl.cond(step < 2)
{observation}{carry_yield}            for _i, (_carry,) in pl.range(2, init_values=(seed,)):
                replacement = pl.tile.load(pool, [0, 0], [16, 32], target_memory=pl.Mem.Mat)
                result = pl.yield_(replacement)
            vector = pl.tile.move(result, target_memory=pl.Mem.Vec)
            _used = pl.tile.store(vector, [0, 0], out)
{outer_yield}        return out
""")
        after = passes.materialize_semantic_aliases()(passes.init_mem_ref()(before))
        refs = _collect_named_tile_memrefs(after, {"seed", "replacement"})
        if read_carry and seed_scope == "outside":
            assert not ir.MemRef.may_alias(refs["seed"], refs["replacement"]), after.as_python()
        else:
            assert _same_base_address(refs["seed"], refs["replacement"]), after.as_python()

    @pytest.mark.parametrize("read_carry", [False, True], ids=["unused_binding", "observed_carry"])
    @pytest.mark.parametrize("seed_scope", ["outside", "inside"])
    @pytest.mark.parametrize("alias_kind", ["identity", "view"])
    @pytest.mark.parametrize("nested_trips", [1, 2])
    def test_nested_for_carry_observes_initializer_version(
        self, read_carry, seed_scope, alias_kind, nested_trips
    ):
        """An observed carry needs the original seed on every enclosing While entry."""
        seed = "        seed = pl.tile.load(pool, [0, 0], [16, 32], target_memory=pl.Mem.Vec)\n"
        outside = seed if seed_scope == "outside" else ""
        inside = "    " + seed if seed_scope == "inside" else ""
        producer = (
            "pl.tile.add(carry, carry)"
            if read_carry
            else "pl.tile.load(pool, [0, 0], [16, 32], target_memory=pl.Mem.Vec)"
        )
        alias = "seed" if alias_kind == "identity" else "pl.tile.reshape(seed, [16, 32])"
        before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, pool: pl.Tensor[[16, 32], pl.FP32], waves: pl.Scalar[pl.INDEX],
               out: pl.Out[pl.Tensor[[16, 32], pl.FP32]]) -> pl.Tensor[[16, 32], pl.FP32]:
{outside}        for (wave,) in pl.while_(init_values=(0,)):
            pl.cond(wave < waves)
{inside}            alias = {alias}
            for _i, (carry,) in pl.range({nested_trips}, init_values=(alias,)):
                replacement = {producer}
                result = pl.yield_(replacement)
            _used = pl.tile.store(result, [0, 0], out)
            _wave_out = pl.yield_(wave + 1)
        return out
""")
        after = passes.materialize_semantic_aliases()(passes.init_mem_ref()(before))
        refs = _collect_named_tile_memrefs(after, {"seed", "replacement"})
        if read_carry and seed_scope == "outside":
            assert not ir.MemRef.may_alias(refs["seed"], refs["replacement"]), after.as_python()
        else:
            assert _same_base_address(refs["seed"], refs["replacement"]), after.as_python()

    def test_scalar_while_retargets_nested_mat_carry(self):
        """An inner For's reload still writes directly into its Mat carry buffer."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                pool: pl.Tensor[[16, 32], pl.FP16],
                waves: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[16, 32], pl.FP16]],
            ) -> pl.Tensor[[16, 32], pl.FP16]:
                seed = pl.tile.load(pool, [0, 0], [16, 32], target_memory=pl.Mem.Mat)
                for (wave,) in pl.while_(init_values=(0,)):
                    pl.cond(wave < waves)
                    for _i, (_carry,) in pl.range(2, init_values=(seed,)):
                        replacement = pl.tile.load(pool, [0, 0], [16, 32], target_memory=pl.Mem.Mat)
                        result = pl.yield_(replacement)
                    _used = pl.tile.extract(result, 0, 0, [16, 32], target_memory=pl.Mem.Left)
                    _wave_out = pl.yield_(wave + 1)
                return out

        after = passes.materialize_semantic_aliases()(passes.init_mem_ref()(Before))
        refs = _collect_named_tile_memrefs(after, {"seed", "replacement"})
        assert _same_base_address(refs["seed"], refs["replacement"]), (
            f"scalar while hid the nested For's Mat carry retarget:\n{after.as_python()}"
        )
        _assert_carry_yield_lands_in_its_buffer(after)

    def test_scalar_while_coalesces_accumulator_if_phi(self):
        """A nested matmul/matmul_acc choice needs one written Acc destination."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 64], pl.BF16],
                rhs: pl.Tensor[[64, 64], pl.BF16],
                waves: pl.Scalar[pl.INDEX],
                cond: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat = pl.tile.load(lhs, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
                rhs_mat = pl.tile.load(rhs, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
                sa = pl.tile.extract(lhs_mat, 0, 0, [16, 64], target_memory=pl.Mem.Left)
                sb = pl.tile.extract(rhs_mat, 0, 0, [64, 64], target_memory=pl.Mem.Right)
                for (wave,) in pl.while_(init_values=(0,)):
                    pl.cond(wave < waves)
                    previous = pl.tile.matmul(sa, sb)
                    if cond < 1:
                        fresh = pl.tile.matmul(sa, sb)
                        merged = pl.yield_(fresh)
                    else:
                        accumulated = pl.tile.matmul_acc(previous, sa, sb)
                        merged = pl.yield_(accumulated)
                    _used = pl.tile.store(merged, [0, 0], out)
                    _wave_out = pl.yield_(wave + 1)
                return out

        after = passes.materialize_semantic_aliases()(passes.init_mem_ref()(Before))
        refs = _collect_named_tile_memrefs(after, {"previous", "fresh", "accumulated"})
        for name in ("fresh", "accumulated"):
            assert _same_base_address(refs["previous"], refs[name]), (
                f"scalar while hid accumulator phi coalescing for {name}:\n{after.as_python()}"
            )
        _assert_if_phi_arms_write_the_phi_buffer(after)

    @pytest.mark.parametrize("buffer_ir", [False, True], ids=["legacy_storage", "buffer_ir"])
    def test_zero_trip_while_preserves_external_payload(self, buffer_ir, pass_verification_instruments):
        """Work inside a zero-trip scalar while cannot displace an external payload."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                inp: pl.Tensor[[8, 16], pl.FP32],
                original_out: pl.Out[pl.Tensor[[8, 16], pl.FP32]],
                out: pl.Out[pl.Tensor[[8, 16], pl.FP32]],
            ) -> tuple[pl.Tensor[[8, 16], pl.FP32], pl.Tensor[[8, 16], pl.FP32]]:
                seed = pl.tile.load(inp, [0, 0], [8, 16], target_memory=pl.Mem.Vec)
                for (wave,) in pl.while_(init_values=(0,)):
                    pl.cond(wave < 0)
                    for _i, (carry,) in pl.range(2, init_values=(seed,)):
                        replacement = pl.tile.add(carry, carry)
                        result = pl.yield_(replacement)
                    _used = pl.tile.store(result, [0, 0], out)
                    _wave_out = pl.yield_(wave + 1)
                original = pl.tile.store(seed, [0, 0], original_out)
                return original, out

        with passes.PassContext(pass_verification_instruments, enable_buffer_ir=buffer_ir):
            initialized = passes.init_mem_ref()(Before)
            original_seed = _collect_named_tile_memrefs(initialized, {"seed"})["seed"]
            after = passes.materialize_semantic_aliases()(initialized)

        function = after.get_function("kernel")
        assert function is not None and isinstance(function.body, ir.SeqStmts)
        loop = next(stmt for stmt in function.body.stmts if isinstance(stmt, ir.WhileStmt))
        assert len(loop.iter_args) == 1
        assert isinstance(loop.iter_args[0].initValue, ir.ConstInt)
        assert loop.iter_args[0].initValue.value == 0
        assert isinstance(loop.condition, ir.Lt)
        assert loop.condition.left.same_as(loop.iter_args[0])
        assert isinstance(loop.condition.right, ir.ConstInt) and loop.condition.right.value == 0
        assert not any(isinstance(stmt, ir.ForStmt) for stmt in function.body.stmts)
        assert isinstance(loop.body.stmts, ir.SeqStmts)
        inner = next(stmt for stmt in loop.body.stmts if isinstance(stmt, ir.ForStmt))
        assert isinstance(inner.body.stmts, ir.SeqStmts)
        assert any(
            isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint == "replacement"
            for stmt in inner.body.stmts
        )
        seed = _collect_named_tile_memrefs(after, {"seed"})["seed"]
        assert _same_base_address(seed, original_seed)
        original_store = next(
            stmt
            for stmt in function.body.stmts
            if isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint == "original"
        )
        assert isinstance(original_store.value, ir.Call)
        observed = _carry_memref(original_store.value.args[0])
        assert observed is not None and _same_base_address(observed, seed)

    def test_nested_mat_carry_preserves_old_value_read_after_reload(self):
        """Reaching an inner For must not bypass its existing old-value liveness check."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                pool: pl.Tensor[[16, 32], pl.FP16],
                waves: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[16, 32], pl.FP16]],
            ) -> pl.Tensor[[16, 32], pl.FP16]:
                seed = pl.tile.load(pool, [0, 0], [16, 32], target_memory=pl.Mem.Mat)
                for (wave,) in pl.while_(init_values=(0,)):
                    pl.cond(wave < waves)
                    for _i, (carry,) in pl.range(2, init_values=(seed,)):
                        replacement = pl.tile.load(pool, [0, 0], [16, 32], target_memory=pl.Mem.Mat)
                        _old = pl.tile.extract(carry, 0, 0, [16, 32], target_memory=pl.Mem.Left)
                        result = pl.yield_(replacement)
                    _used = pl.tile.extract(result, 0, 0, [16, 32], target_memory=pl.Mem.Left)
                    _wave_out = pl.yield_(wave + 1)
                return out

        after = passes.materialize_semantic_aliases()(passes.init_mem_ref()(Before))
        refs = _collect_named_tile_memrefs(after, {"seed", "replacement"})
        assert not ir.MemRef.may_alias(refs["seed"], refs["replacement"]), (
            "the reload would overwrite the old carry before its extract"
        )

    def test_simultaneously_live_nested_mat_carries_remain_distinct(self):
        """Two carried results consumed after the inner For need independent storage."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                pool: pl.Tensor[[32, 32], pl.FP16],
                waves: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[16, 32], pl.FP16]],
            ) -> pl.Tensor[[16, 32], pl.FP16]:
                seed_a = pl.tile.load(pool, [0, 0], [16, 32], target_memory=pl.Mem.Mat)
                seed_b = pl.tile.load(pool, [16, 0], [16, 32], target_memory=pl.Mem.Mat)
                for (wave,) in pl.while_(init_values=(0,)):
                    pl.cond(wave < waves)
                    for _i, (_carry_a, _carry_b) in pl.range(2, init_values=(seed_a, seed_b)):
                        replacement_a = pl.tile.load(pool, [0, 0], [16, 32], target_memory=pl.Mem.Mat)
                        replacement_b = pl.tile.load(pool, [16, 0], [16, 32], target_memory=pl.Mem.Mat)
                        result_a, result_b = pl.yield_(replacement_a, replacement_b)
                    _used_a = pl.tile.extract(result_a, 0, 0, [16, 32], target_memory=pl.Mem.Left)
                    _used_b = pl.tile.extract(result_b, 0, 0, [16, 32], target_memory=pl.Mem.Left)
                    _wave_out = pl.yield_(wave + 1)
                return out

        after = passes.materialize_semantic_aliases()(passes.init_mem_ref()(Before))
        refs = _collect_named_tile_memrefs(after, {"seed_a", "seed_b", "replacement_a", "replacement_b"})
        assert not ir.MemRef.may_alias(refs["seed_a"], refs["seed_b"])
        assert not ir.MemRef.may_alias(refs["replacement_a"], refs["replacement_b"]), (
            "the second reload would overwrite the first carried result"
        )


class TestWhileAccumulatorAliasSafety:
    """Accumulator phi coalescing must account for old handles across while iterations."""

    @pytest.mark.parametrize("buffer_ir", [False, True], ids=["legacy_storage", "buffer_ir"])
    def test_accumulator_phi_with_metadata_view_yield(self, buffer_ir, pass_verification_instruments):
        """A carry advances on its own backedge; that read is not an old-seed observer.

        The metadata view prevents the initial For retarget from handling the
        producer, so accumulator-phi coalescing must remain independently valid.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 64], pl.BF16],
                rhs: pl.Tensor[[64, 64], pl.BF16],
                cond: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat = pl.tile.load(lhs, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
                rhs_mat = pl.tile.load(rhs, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
                sa = pl.tile.extract(lhs_mat, 0, 0, [16, 64], target_memory=pl.Mem.Left)
                sb = pl.tile.extract(rhs_mat, 0, 0, [64, 64], target_memory=pl.Mem.Right)
                initial = pl.tile.matmul(sa, sb)
                for _i, (carry,) in pl.range(2, init_values=(initial,)):
                    # An unused forwarding loop must not keep the old Acc seed live.
                    for _unused_i, (unused_carry,) in pl.range(2, init_values=(initial,)):
                        _unused_result = pl.yield_(unused_carry)
                    if cond < 1:
                        fresh = pl.tile.matmul(sa, sb)
                        merged = pl.yield_(fresh)
                    else:
                        accumulated = pl.tile.matmul_acc(carry, sa, sb)
                        merged = pl.yield_(accumulated)
                    viewed = pl.tile.reshape(merged, [16, 64])
                    result = pl.yield_(viewed)
                _used = pl.tile.store(result, [0, 0], out)
                return out

        with passes.PassContext(pass_verification_instruments, enable_buffer_ir=buffer_ir):
            after = passes.materialize_semantic_aliases()(passes.init_mem_ref()(Before))
        refs = _collect_named_tile_memrefs(after, {"initial", "fresh", "accumulated", "viewed"})
        for name in ("fresh", "accumulated", "viewed"):
            assert _same_base_address(refs["initial"], refs[name]), after.as_python()
        _assert_if_phi_arms_write_the_phi_buffer(after)

    @pytest.mark.parametrize("buffer_ir", [False, True], ids=["legacy_storage", "buffer_ir"])
    @pytest.mark.parametrize("forwarded", ["carry", "seed", "alias", "view"])
    def test_identity_loop_accepts_initializer_alias(self, buffer_ir, forwarded):
        """Yielding an initializer or its identity alias leaves the Acc payload unchanged."""
        before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, lhs: pl.Tensor[[16, 64], pl.BF16], rhs: pl.Tensor[[64, 64], pl.BF16],
               out: pl.Out[pl.Tensor[[16, 64], pl.FP32]]) -> pl.Tensor[[16, 64], pl.FP32]:
        lhs_mat = pl.tile.load(lhs, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
        rhs_mat = pl.tile.load(rhs, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        sa = pl.tile.extract(lhs_mat, 0, 0, [16, 64], target_memory=pl.Mem.Left)
        sb = pl.tile.extract(rhs_mat, 0, 0, [64, 64], target_memory=pl.Mem.Right)
        seed = pl.tile.matmul(sa, sb)
        alias = seed
        view = pl.tile.reshape(alias, [16, 64])
        for _inner, (carry,) in pl.range(2, init_values=(seed,)):
            result = pl.yield_({forwarded})
        observed_result = result
        _used = pl.tile.store(observed_result, [0, 0], out)
        return out
""")
        with passes.PassContext([], enable_buffer_ir=buffer_ir):
            after = passes.materialize_semantic_aliases()(passes.init_mem_ref()(before))
        refs = _collect_named_tile_memrefs(after, {"seed", "observed_result"})
        assert _same_base_address(refs["seed"], refs["observed_result"]), after.as_python()
        _assert_carry_yield_lands_in_its_buffer(after)

    @pytest.mark.parametrize("bounds", ["1", "2", "1, 0, -1", "0, 1, -1"])
    def test_accumulator_phi_observation_requires_backedge(self, bounds):
        """A read before an If repeats only when the surrounding For has a backedge."""
        before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, lhs: pl.Tensor[[16, 64], pl.BF16], rhs: pl.Tensor[[64, 64], pl.BF16],
               cond: pl.Scalar[pl.INDEX],
               out: pl.Out[pl.Tensor[[16, 64], pl.FP32]]) -> pl.Tensor[[16, 64], pl.FP32]:
        lhs_mat = pl.tile.load(lhs, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
        rhs_mat = pl.tile.load(rhs, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        sa = pl.tile.extract(lhs_mat, 0, 0, [16, 64], target_memory=pl.Mem.Left)
        sb = pl.tile.extract(rhs_mat, 0, 0, [64, 64], target_memory=pl.Mem.Right)
        initial = pl.tile.matmul(sa, sb)
        for _wave in pl.range({bounds}):
            _old_used = pl.tile.store(initial, [0, 0], out)
            if cond < 1:
                fresh = pl.tile.matmul(sa, sb)
                merged = pl.yield_(fresh)
            else:
                accumulated = pl.tile.matmul_acc(initial, sa, sb)
                merged = pl.yield_(accumulated)
            viewed = pl.tile.reshape(merged, [16, 64])
            _used = pl.tile.store(viewed, [0, 0], out)
        return out
""")
        after = passes.materialize_semantic_aliases()(passes.init_mem_ref()(before))
        refs = _collect_named_tile_memrefs(after, {"initial", "fresh"})
        if bounds == "2":
            assert not ir.MemRef.may_alias(refs["initial"], refs["fresh"]), after.as_python()
        else:
            assert _same_base_address(refs["initial"], refs["fresh"]), after.as_python()
            _assert_if_phi_arms_write_the_phi_buffer(after)

    @pytest.mark.parametrize("nested_for", [False, True], ids=["direct_phi", "for_carry_phi"])
    @pytest.mark.parametrize("buffer_ir", [False, True], ids=["legacy_storage", "buffer_ir"])
    @pytest.mark.parametrize(
        "accumulator_scope, handle_scope",
        [("outside", "outside"), ("outside", "inside"), ("inside", "inside")],
        ids=["external_acc_external_handle", "external_acc_local_handle", "recreated_acc_local_handle"],
    )
    def test_accumulator_phi_respects_while_backedge_observations(
        self, accumulator_scope, handle_scope, buffer_ir, nested_for, pass_verification_instruments
    ):
        self._check_accumulator_phi_backedge(
            accumulator_scope, handle_scope, buffer_ir, nested_for, pass_verification_instruments
        )

    def test_for_carry_preserves_external_handle_with_stale_memref(self, pass_verification_instruments):
        """A stale descriptor must not hide the external accumulator's actual storage."""
        self._check_accumulator_phi_backedge(
            "outside", "outside", False, True, pass_verification_instruments, stale_alias=True
        )

    def _check_accumulator_phi_backedge(
        self,
        accumulator_scope,
        handle_scope,
        buffer_ir,
        nested_for,
        pass_verification_instruments,
        *,
        stale_alias=False,
    ):
        """A local alias still observes an external value on the next iteration."""
        definitions: dict[str, list[str]] = {"outside": [], "inside": []}
        definitions[accumulator_scope].append("previous = pl.tile.matmul(sa, sb)")
        definitions[handle_scope].append("old_value = previous")
        outside_definitions = "".join(f"        {line}\n" for line in definitions["outside"])
        inside_definitions = "".join(f"            {line}\n" for line in definitions["inside"])
        for_header = (
            "            for _i, (carry,) in pl.range(2, init_values=(previous,)):\n" if nested_for else ""
        )
        for_yield = "                loop_result = pl.yield_(merged)\n" if nested_for else ""
        indent = "    " if nested_for else ""
        accumulator_input = "carry" if nested_for else "previous"
        result = "loop_result" if nested_for else "merged"
        before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, lhs: pl.Tensor[[32, 64], pl.BF16],
               rhs: pl.Tensor[[64, 64], pl.BF16], waves: pl.Scalar[pl.INDEX],
               cond: pl.Scalar[pl.INDEX],
               observed: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
               out: pl.Out[pl.Tensor[[16, 64], pl.FP32]]) -> pl.Tensor[[16, 64], pl.FP32]:
        lhs_mat = pl.tile.load(lhs, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
        other_lhs_mat = pl.tile.load(lhs, [16, 0], [16, 64], target_memory=pl.Mem.Mat)
        rhs_mat = pl.tile.load(rhs, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        sa = pl.tile.extract(lhs_mat, 0, 0, [16, 64], target_memory=pl.Mem.Left)
        other_sa = pl.tile.extract(other_lhs_mat, 0, 0, [16, 64], target_memory=pl.Mem.Left)
        sb = pl.tile.extract(rhs_mat, 0, 0, [64, 64], target_memory=pl.Mem.Right)
{outside_definitions}        for (wave,) in pl.while_(init_values=(0,)):
            pl.cond(wave < waves)
{inside_definitions}            snapshot = pl.tile.move(old_value, target_memory=pl.Mem.Vec)
            _observed = pl.tile.store(snapshot, [0, 0], observed)
{for_header}{indent}            if cond < 1:
{indent}                fresh = pl.tile.matmul(other_sa, sb)
{indent}                merged = pl.yield_(fresh)
{indent}            else:
{indent}                accumulated = pl.tile.matmul_acc({accumulator_input}, sa, sb)
{indent}                merged = pl.yield_(accumulated)
{for_yield}            _used = pl.tile.store({result}, [0, 0], out)
            _wave_out = pl.yield_(wave + 1)
        return out
""")
        recreated = accumulator_scope == "inside"
        with passes.PassContext(pass_verification_instruments, enable_buffer_ir=buffer_ir):
            initialized = passes.init_mem_ref()(before)
            if stale_alias:
                replacements: dict[int, ir.Var] = {}

                class _DriftAliasDescriptor(ir.IRMutator):
                    def visit_var(self, op):
                        if op.name_hint != "old_value":
                            return super().visit_var(op)
                        if op.unique_id not in replacements:
                            tile_type = op.type
                            assert isinstance(tile_type, ir.TileType) and tile_type.memref is not None
                            stale_base = ir.Var("stale_acc", ir.PtrType(), op.span)
                            stale_memref = ir.MemRef(stale_base, 8192, tile_type.memref.size_, op.span)
                            stale_type = ir.TileType(
                                tile_type.shape,
                                tile_type.dtype,
                                stale_memref,
                                tile_type.tile_view,
                                tile_type.memory_space,
                            )
                            replacements[op.unique_id] = ir.Var(op.name_hint, stale_type, op.span)
                        return replacements[op.unique_id]

                initialized = _DriftAliasDescriptor().visit_program(initialized)
            if buffer_ir and not recreated:
                # Acc has no same-space copy to preserve the independently live
                # old value: either loop-input isolation or phi legalization
                # must reject the unsupported transfer before it can clobber it.
                message = (
                    "cannot preserve an independently live loop input"
                    if nested_for
                    else "divergent Acc branch results to be coalesced"
                )
                with pytest.raises(ValueError, match=message):
                    passes.materialize_semantic_aliases()(initialized)
                return
            after = passes.materialize_semantic_aliases()(initialized)

        refs = _collect_named_tile_memrefs(after, {"previous", "old_value", "fresh", "accumulated"})
        assert _same_base_address(refs["previous"], refs["old_value"])
        if recreated:
            for name in ("fresh", "accumulated"):
                assert _same_base_address(refs["previous"], refs[name]), after.as_python()
            _assert_if_phi_arms_write_the_phi_buffer(after)
        else:
            assert not ir.MemRef.may_alias(refs["previous"], refs["fresh"]), (
                f"the fresh branch would clobber next iteration's old-value read:\n{after.as_python()}"
            )

    @pytest.mark.parametrize("read_initial", [False, True], ids=["carry_only", "independent_initial_read"])
    def test_while_carry_tracks_initializer_alias_family(self, read_initial):
        """Reading the initializer independently must block reuse through its While iter-arg."""
        observation = (
            "            snapshot = pl.tile.move(initial, target_memory=pl.Mem.Vec)\n"
            "            _observed = pl.tile.store(snapshot, [0, 0], observed)\n"
            if read_initial
            else ""
        )
        before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, lhs: pl.Tensor[[32, 64], pl.BF16],
               rhs: pl.Tensor[[64, 64], pl.BF16], waves: pl.Scalar[pl.INDEX],
               cond: pl.Scalar[pl.INDEX],
               observed: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
               out: pl.Out[pl.Tensor[[16, 64], pl.FP32]]) -> pl.Tensor[[16, 64], pl.FP32]:
        lhs_mat = pl.tile.load(lhs, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
        other_lhs_mat = pl.tile.load(lhs, [16, 0], [16, 64], target_memory=pl.Mem.Mat)
        rhs_mat = pl.tile.load(rhs, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        sa = pl.tile.extract(lhs_mat, 0, 0, [16, 64], target_memory=pl.Mem.Left)
        other_sa = pl.tile.extract(other_lhs_mat, 0, 0, [16, 64], target_memory=pl.Mem.Left)
        sb = pl.tile.extract(rhs_mat, 0, 0, [64, 64], target_memory=pl.Mem.Right)
        initial = pl.tile.matmul(sa, sb)
        for current, wave in pl.while_(init_values=(initial, 0)):
            pl.cond(wave < waves)
            if cond < 1:
                fresh = pl.tile.matmul(other_sa, sb)
                merged = pl.yield_(fresh)
            else:
                accumulated = pl.tile.matmul_acc(current, sa, sb)
                merged = pl.yield_(accumulated)
{observation}            _used = pl.tile.store(merged, [0, 0], out)
            _final, _wave_out = pl.yield_(merged, wave + 1)
        return out
""")
        after = passes.materialize_semantic_aliases()(passes.init_mem_ref()(before))
        refs = _collect_named_tile_memrefs(after, {"initial", "fresh", "accumulated"})
        if read_initial:
            assert not ir.MemRef.may_alias(refs["initial"], refs["fresh"]), (
                f"the fresh branch would overwrite the independently read initializer:\n{after.as_python()}"
            )
        else:
            for name in ("fresh", "accumulated"):
                assert _same_base_address(refs["initial"], refs[name]), after.as_python()
            _assert_if_phi_arms_write_the_phi_buffer(after)


class TestStructuralShapeEquality:
    """Structural-equality tile compatibility.

    ``AreTileTypesCompatible`` used to compare shape/TileView expressions via
    pointer identity (with a ConstInt value-equality fallback). That missed
    freshly-allocated non-ConstInt expressions that were structurally identical
    — e.g. tiles produced by DeepClone — and blocked legitimate reuse. The pass
    now uses ``structural_equal`` so such tiles are recognised as compatible.
    """

    def test_pointer_distinct_but_structurally_equal_shape_reuses_memref(self):
        """Two tiles whose shape contains pointer-distinct composite expressions
        that are structurally identical must share a MemRef after memory_reuse.

        Constructing fresh ``Add(ConstInt(32), ConstInt(32))`` nodes for each
        tile simulates what DeepClone produces: identical tree shape, but
        freshly-allocated ``ExprPtr``s. The old pointer-equality check (with a
        ConstInt value-equality fallback) missed these non-ConstInt composite
        expressions and blocked reuse; ``structural_equal`` recurses into the
        tree and correctly recognises them as compatible.
        """
        span = ir.Span.unknown()
        c64 = ir.ConstInt(64, DataType.INT64, span)

        def make_add64() -> ir.Add:
            # Fresh Add(ConstInt(32), ConstInt(32)) — non-ConstInt expression
            # that is structurally equal across calls but pointer-distinct.
            return ir.Add(
                ir.ConstInt(32, DataType.INT64, span),
                ir.ConstInt(32, DataType.INT64, span),
                DataType.INT64,
                span,
            )

        add_1 = make_add64()
        add_2 = make_add64()
        assert add_1 is not add_2

        memref_a = ir.MemRef(ir.MemorySpace.Vec, ir.ConstInt(0, DataType.INT64, span), 16384, 0)
        memref_b = ir.MemRef(ir.MemorySpace.Vec, ir.ConstInt(16384, DataType.INT64, span), 16384, 1)

        input_x = ir.Var("input_x", ir.TensorType([64, 64], DataType.FP32), span)
        output_x = ir.Var("output_x", ir.TensorType([64, 64], DataType.FP32), span)

        tile_a = ir.Var(
            "tile_a",
            ir.TileType([add_1, c64], DataType.FP32, memref_a, memory_space=ir.MemorySpace.Vec),
            span,
        )
        tile_b = ir.Var(
            "tile_b",
            ir.TileType([add_2, c64], DataType.FP32, memref_b, memory_space=ir.MemorySpace.Vec),
            span,
        )
        store_a = ir.Var("store_a", ir.TensorType([64, 64], DataType.FP32), span)
        store_b = ir.Var("store_b", ir.TensorType([64, 64], DataType.FP32), span)

        body = ir.SeqStmts(
            [
                ir.AssignStmt(
                    tile_a,
                    tile.load(input_x, offsets=[0, 0], shapes=[add_1, c64], target_memory=ir.MemorySpace.Vec),
                    span,
                ),
                ir.AssignStmt(
                    store_a,
                    tile.store(tile_a, offsets=[0, 0], output_tensor=output_x),
                    span,
                ),
                ir.AssignStmt(
                    tile_b,
                    tile.load(input_x, offsets=[0, 0], shapes=[add_2, c64], target_memory=ir.MemorySpace.Vec),
                    span,
                ),
                ir.AssignStmt(
                    store_b,
                    tile.store(tile_b, offsets=[0, 0], output_tensor=output_x),
                    span,
                ),
                ir.ReturnStmt(span),
            ],
            span,
        )
        func = ir.Function("main", [input_x, output_x], [], body, span, ir.FunctionType.InCore)
        Before = ir.Program([func], "test_struct_shape_reuse", span)

        After = passes.memory_reuse()(Before)

        after_func = After.get_function("main")
        assert after_func is not None
        after_body = after_func.body
        assert isinstance(after_body, ir.SeqStmts)
        assign_a = after_body.stmts[0]
        assign_b = after_body.stmts[2]
        assert isinstance(assign_a, ir.AssignStmt)
        assert isinstance(assign_b, ir.AssignStmt)
        tile_a_type = assign_a.var.type
        tile_b_type = assign_b.var.type
        assert isinstance(tile_a_type, ir.TileType)
        assert isinstance(tile_b_type, ir.TileType)
        assert tile_a_type.shares_memref_with(tile_b_type)


class TestParallelPlaceholdersInIfThen:
    """Regression: two parallel `tile.create` placeholders inside an IfStmt
    then-branch, each feeding a sibling inner ForStmt, must NOT be aliased
    to the same buffer when both inner loops' results are simultaneously
    consumed at the if-then yield. Mirrors the kv_proj pattern that
    surfaces in qwen3_decode."""

    def test_parallel_placeholders_must_not_alias(self):
        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                cond_param: pl.Scalar[pl.INDEX],
                output_a: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
                output_b: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> tuple[pl.Tensor[[64, 64], pl.FP32], pl.Tensor[[64, 64], pl.FP32]]:
                outer_init_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
                    [64, 64], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                outer_init_b: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
                    [64, 64], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                if cond_param < 2:
                    inner_init_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
                        [64, 64], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                    )
                    for _i, (acc_a,) in pl.range(0, 4, init_values=(inner_init_a,)):
                        next_a: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(acc_a, acc_a)
                        loop_a_out = pl.yield_(next_a)
                    inner_init_b: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
                        [64, 64], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                    )
                    for _j, (acc_b,) in pl.range(0, 4, init_values=(inner_init_b,)):
                        next_b: pl.Tile[[64, 64], pl.FP32, pl.MemorySpace.Vec] = pl.add(acc_b, acc_b)
                        loop_b_out = pl.yield_(next_b)
                    phi_a, phi_b = pl.yield_(loop_a_out, loop_b_out)
                else:
                    phi_a, phi_b = pl.yield_(outer_init_a, outer_init_b)
                result_a: pl.Tensor[[64, 64], pl.FP32] = pl.store(phi_a, [0, 0], output_a)
                result_b: pl.Tensor[[64, 64], pl.FP32] = pl.store(phi_b, [0, 0], output_b)
                return result_a, result_b

        After = _run_pipeline(Before)

        # Walk the IR after MemoryReuse and confirm inner_init_a and
        # inner_init_b are NOT on the same MemRef base.  They are simultaneously
        # consumed at the if-then yield, so aliasing them is a correctness bug
        # (the second loop's writes would clobber the first loop's value before
        # the if-then yield reads both).
        func = After.get_function("main")
        assert func is not None
        # Find the two inner_init AssignStmts inside the if-then body
        inits: dict[str, ir.MemRef] = {}

        def visit(stmt: ir.Stmt) -> None:
            if isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint in ("inner_init_a", "inner_init_b"):
                t = stmt.var.type
                assert isinstance(t, ir.TileType)
                assert t.memref is not None
                inits[stmt.var.name_hint] = t.memref
            if isinstance(stmt, ir.SeqStmts):
                for s in stmt.stmts:
                    visit(s)
            elif isinstance(stmt, ir.IfStmt):
                visit(stmt.then_body.stmts)
                if stmt.has_else():
                    visit(stmt.else_body.stmts)
            elif isinstance(stmt, ir.ForStmt):
                visit(stmt.body.stmts)

        visit(func.body)
        assert "inner_init_a" in inits, "inner_init_a not found in After IR"
        assert "inner_init_b" in inits, "inner_init_b not found in After IR"
        assert inits["inner_init_a"].base_ is not inits["inner_init_b"].base_, (
            f"inner_init_a and inner_init_b must NOT share MemRef base; both at "
            f"{inits['inner_init_a'].base_.name_hint}"
        )


class TestL0CrossShapeReuse:
    """L0 cube-input buffers (Left/Right) hold sub-tiles produced by view ops
    (tile.extract), which codegen materialises per tile var at the buffer base.

    Two such buffers in the same L0 space, with non-overlapping lifetimes and
    sufficient byte size, may therefore share one slot even when their *shapes*
    differ — unlike Vec/Acc/Mat buffers, which keep the strict shape match.
    This is what lets fused-attention reuse the QK Right buffer ([k, SEQ]) for
    the PV Right buffer ([k', HEAD]) (issue #1595)."""

    def test_capacity_overflow_subdivides_dead_right_buffer(self):
        """A dead 64 KiB L0B panel backs two later co-live 32 KiB panels."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                large_lhs: pl.Tensor[[16, 128], pl.BF16],
                large_rhs: pl.Tensor[[128, 256], pl.BF16],
                small_lhs: pl.Tensor[[16, 64], pl.BF16],
                small_rhs0: pl.Tensor[[64, 256], pl.BF16],
                small_rhs1: pl.Tensor[[64, 256], pl.BF16],
                out_large: pl.Out[pl.Tensor[[16, 256], pl.FP32]],
                out_small0: pl.Out[pl.Tensor[[16, 256], pl.FP32]],
                out_small1: pl.Out[pl.Tensor[[16, 256], pl.FP32]],
            ) -> tuple[
                pl.Tensor[[16, 256], pl.FP32], pl.Tensor[[16, 256], pl.FP32], pl.Tensor[[16, 256], pl.FP32]
            ]:
                large_lhs_mat = pl.tile.load(large_lhs, [0, 0], [16, 128], target_memory=pl.Mem.Mat)
                large_rhs_mat = pl.tile.load(large_rhs, [0, 0], [128, 256], target_memory=pl.Mem.Mat)
                large_l = pl.tile.move(large_lhs_mat, target_memory=pl.Mem.Left)
                large_r = pl.tile.move(large_rhs_mat, target_memory=pl.Mem.Right)
                large_acc = pl.tile.matmul(large_l, large_r)
                _stored_large = pl.tile.store(large_acc, [0, 0], out_large)

                small_lhs_mat = pl.tile.load(small_lhs, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
                small_rhs0_mat = pl.tile.load(small_rhs0, [0, 0], [64, 256], target_memory=pl.Mem.Mat)
                small_rhs1_mat = pl.tile.load(small_rhs1, [0, 0], [64, 256], target_memory=pl.Mem.Mat)
                small_l = pl.tile.move(small_lhs_mat, target_memory=pl.Mem.Left)
                small_r0 = pl.tile.move(small_rhs0_mat, target_memory=pl.Mem.Right)
                small_r1 = pl.tile.move(small_rhs1_mat, target_memory=pl.Mem.Right)
                small_acc0 = pl.tile.matmul(small_l, small_r0)
                _stored_small0 = pl.tile.store(small_acc0, [0, 0], out_small0)
                small_acc1 = pl.tile.matmul(small_l, small_r1)
                stored_small1 = pl.tile.store(small_acc1, [0, 0], out_small1)
                return _stored_large, _stored_small0, stored_small1

        after_reuse = _run_pipeline(Before)
        ranges = _collect_named_tile_memrefs(after_reuse, {"large_r", "small_r0", "small_r1"})
        assert ranges["large_r"].base_ is ranges["small_r0"].base_
        assert ranges["large_r"].base_ is ranges["small_r1"].base_

        relative = {}
        for name, memref in ranges.items():
            assert isinstance(memref.byte_offset_, ir.ConstInt)
            relative[name] = (memref.byte_offset_.value, memref.size_)
        assert relative == {
            "large_r": (0, 65536),
            "small_r0": (0, 32768),
            "small_r1": (32768, 32768),
        }
        small0_offset, small0_size = relative["small_r0"]
        small1_offset, _ = relative["small_r1"]
        assert small0_offset + small0_size <= small1_offset

        allocated = passes.allocate_memory_addr()(after_reuse)
        physical = _collect_named_tile_memrefs(allocated, {"large_r", "small_r0", "small_r1"})
        physical_ranges = {}
        for name, memref in physical.items():
            assert isinstance(memref.byte_offset_, ir.ConstInt)
            physical_ranges[name] = (memref.byte_offset_.value, memref.size_)
        assert physical_ranges == relative

    def test_capacity_overflow_subdivides_root_with_dynamic_view(self):
        """A dynamic view keeps its relative offset when its 32 KiB root is placed at 32 KiB."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                large_lhs: pl.Tensor[[16, 128], pl.BF16],
                large_rhs: pl.Tensor[[128, 256], pl.BF16],
                small_lhs: pl.Tensor[[16, 64], pl.BF16],
                small_rhs0: pl.Tensor[[64, 256], pl.BF16],
                small_rhs1: pl.Tensor[[64, 256], pl.BF16],
                k_offset: pl.Scalar[pl.INDEX],
                out_large: pl.Out[pl.Tensor[[16, 256], pl.FP32]],
                out_small0: pl.Out[pl.Tensor[[16, 256], pl.FP32]],
                out_small1: pl.Out[pl.Tensor[[16, 256], pl.FP32]],
            ) -> tuple[
                pl.Tensor[[16, 256], pl.FP32], pl.Tensor[[16, 256], pl.FP32], pl.Tensor[[16, 256], pl.FP32]
            ]:
                large_lhs_mat = pl.tile.load(large_lhs, [0, 0], [16, 128], target_memory=pl.Mem.Mat)
                large_rhs_mat = pl.tile.load(large_rhs, [0, 0], [128, 256], target_memory=pl.Mem.Mat)
                large_l = pl.tile.move(large_lhs_mat, target_memory=pl.Mem.Left)
                large_r = pl.tile.move(large_rhs_mat, target_memory=pl.Mem.Right)
                large_acc = pl.tile.matmul(large_l, large_r)
                _stored_large = pl.tile.store(large_acc, [0, 0], out_large)

                small_lhs_mat = pl.tile.load(small_lhs, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
                small_rhs0_mat = pl.tile.load(small_rhs0, [0, 0], [64, 256], target_memory=pl.Mem.Mat)
                small_rhs1_mat = pl.tile.load(small_rhs1, [0, 0], [64, 256], target_memory=pl.Mem.Mat)
                small_l = pl.tile.move(small_lhs_mat, target_memory=pl.Mem.Left)
                small_r0 = pl.tile.move(small_rhs0_mat, target_memory=pl.Mem.Right)
                small_r1 = pl.tile.move(small_rhs1_mat, target_memory=pl.Mem.Right)
                small_acc0 = pl.tile.matmul(small_l, small_r0)
                _stored_small0 = pl.tile.store(small_acc0, [0, 0], out_small0)
                small_l_view = pl.tile.slice(small_l, [16, 32], [0, 0])
                small_r1_view = pl.tile.slice(small_r1, [32, 256], [k_offset, 0])
                small_acc1 = pl.tile.matmul(small_l_view, small_r1_view)
                stored_small1 = pl.tile.store(small_acc1, [0, 0], out_small1)
                return _stored_large, _stored_small0, stored_small1

        initialized = passes.init_mem_ref()(Before)
        before_view = _collect_named_tile_memrefs(initialized, {"small_r1_view"})["small_r1_view"]
        assert not isinstance(before_view.byte_offset_, ir.ConstInt)

        after_reuse = passes.memory_reuse()(passes.materialize_semantic_aliases()(initialized))
        ranges = _collect_named_tile_memrefs(
            after_reuse, {"large_r", "small_r0", "small_r1", "small_r1_view"}
        )
        assert ranges["large_r"].base_ is ranges["small_r0"].base_
        assert ranges["large_r"].base_ is ranges["small_r1"].base_
        assert ranges["large_r"].base_ is ranges["small_r1_view"].base_
        assert isinstance(ranges["small_r1"].byte_offset_, ir.ConstInt)
        assert ranges["small_r1"].byte_offset_.value == 32768
        assert ranges["small_r1_view"].size_ == before_view.size_

        displacement = Analyzer().simplify(
            ir.Sub(
                ranges["small_r1_view"].byte_offset_,
                before_view.byte_offset_,
                DataType.INDEX,
                ir.Span.unknown(),
            )
        )
        assert isinstance(displacement, ir.ConstInt)
        assert displacement.value == 32768

        allocated = passes.allocate_memory_addr()(after_reuse)
        physical = _collect_named_tile_memrefs(
            allocated, {"large_r", "small_r0", "small_r1", "small_r1_view"}
        )
        assert physical["large_r"].base_ is physical["small_r0"].base_
        assert physical["large_r"].base_ is physical["small_r1"].base_
        assert physical["large_r"].base_ is physical["small_r1_view"].base_
        assert isinstance(physical["large_r"].byte_offset_, ir.ConstInt)
        assert physical["large_r"].byte_offset_.value == 0
        assert physical["large_r"].size_ == 65536
        assert isinstance(physical["small_r0"].byte_offset_, ir.ConstInt)
        assert physical["small_r0"].byte_offset_.value == 0
        assert isinstance(physical["small_r1"].byte_offset_, ir.ConstInt)
        assert physical["small_r1"].byte_offset_.value == 32768
        # The view keeps its symbolic row offset: the placed address is its original
        # relative offset displaced by the root's 32 KiB rebase (buffer base 0).
        placed_displacement = Analyzer().simplify(
            ir.Sub(
                physical["small_r1_view"].byte_offset_,
                before_view.byte_offset_,
                DataType.INDEX,
                ir.Span.unknown(),
            )
        )
        assert isinstance(placed_displacement, ir.ConstInt)
        assert placed_displacement.value == 32768

        mlir = codegen.PTOCodegen().generate(allocated)
        small_r1_alloc = next(
            line for line in mlir.splitlines() if line.strip().startswith("%small_r1 = pto.alloc_tile")
        )
        assert "addr = %c32768_i64" in small_r1_alloc
        dynamic_subview = next(line for line in mlir.splitlines() if "pto.subview %small_r1[" in line)
        assert re.search(r"pto\.subview %small_r1\[%arg\d+, %c0_index\]", dynamic_subview)

    def test_dynamic_transpose_view_disables_subrange_for_space(self):
        """A dynamic-offset view without offset operands disables Mat subdivision.

        The two co-live 192 KiB roots could otherwise occupy the two halves of
        the expired 384 KiB root, leaving the dynamic-view 128 KiB root beside
        that arena and making the 512 KiB Mat space fit.  ``transpose_view``
        cannot reconstruct the dynamic slice offset from its own operands,
        though, so AllocateMemoryAddr would collapse its address to the root
        base and PTO codegen would silently read the wrong bytes.  Keep the
        whole space on the legacy layout and surface the original overflow.
        """
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                large: pl.Tensor[[192, 1024], pl.BF16],
                small0: pl.Tensor[[96, 1024], pl.BF16],
                small1: pl.Tensor[[96, 1024], pl.BF16],
                dynamic: pl.Tensor[[64, 1024], pl.BF16],
                row: pl.Scalar[pl.INDEX],
                out_large: pl.Out[pl.Tensor[[32, 1024], pl.BF16]],
                out_small0: pl.Out[pl.Tensor[[96, 1024], pl.BF16]],
                out_small1: pl.Out[pl.Tensor[[96, 1024], pl.BF16]],
                out_dynamic: pl.Out[pl.Tensor[[1024, 32], pl.BF16]],
            ) -> tuple[
                pl.Tensor[[32, 1024], pl.BF16],
                pl.Tensor[[96, 1024], pl.BF16],
                pl.Tensor[[96, 1024], pl.BF16],
                pl.Tensor[[1024, 32], pl.BF16],
            ]:
                large_mat = pl.tile.load(large, [0, 0], [192, 1024], target_memory=pl.Mem.Mat)
                large_slice = pl.tile.slice(large_mat, [32, 1024], [0, 0])
                large_vec = pl.tile.move(large_slice, target_memory=pl.Mem.Vec)
                _stored_large = pl.tile.store(large_vec, [0, 0], out_large)

                small_mat0 = pl.tile.load(small0, [0, 0], [96, 1024], target_memory=pl.Mem.Mat)
                small_mat1 = pl.tile.load(small1, [0, 0], [96, 1024], target_memory=pl.Mem.Mat)
                dynamic_mat = pl.tile.load(dynamic, [0, 0], [64, 1024], target_memory=pl.Mem.Mat)
                dynamic_slice = pl.tile.slice(dynamic_mat, [32, 1024], [row, 0])
                transposed = pl.tile.transpose_view(dynamic_slice)
                small_vec0 = pl.tile.move(small_mat0, target_memory=pl.Mem.Vec)
                _stored_small0 = pl.tile.store(small_vec0, [0, 0], out_small0)
                small_vec1 = pl.tile.move(small_mat1, target_memory=pl.Mem.Vec)
                _stored_small1 = pl.tile.store(small_vec1, [0, 0], out_small1)
                dynamic_vec = pl.tile.move(transposed, target_memory=pl.Mem.Vec)
                stored_dynamic = pl.tile.store(dynamic_vec, [0, 0], out_dynamic)
                return _stored_large, _stored_small0, _stored_small1, stored_dynamic

        after_reuse = _run_pipeline(Before)
        ranges = _collect_named_tile_memrefs(
            after_reuse, {"large_mat", "small_mat0", "small_mat1", "dynamic_mat", "transposed"}
        )
        assert ranges["large_mat"].base_ is ranges["small_mat0"].base_
        assert ranges["large_mat"].base_ is not ranges["small_mat1"].base_
        assert ranges["large_mat"].base_ is not ranges["dynamic_mat"].base_
        assert ranges["dynamic_mat"].base_ is ranges["transposed"].base_

        with pytest.raises(ValueError, match=r"Mat buffer usage .* exceeds platform limit"):
            passes.allocate_memory_addr()(after_reuse)

    def test_static_transpose_view_keeps_subrange_enabled(self):
        """A constant-offset transpose view keeps its root eligible for subdivision."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                large: pl.Tensor[[256, 1024], pl.BF16],
                small0: pl.Tensor[[128, 1024], pl.BF16],
                small1: pl.Tensor[[128, 1024], pl.BF16],
                out_large: pl.Out[pl.Tensor[[64, 1024], pl.BF16]],
                out_small0: pl.Out[pl.Tensor[[64, 1024], pl.BF16]],
                out_transposed: pl.Out[pl.Tensor[[1024, 64], pl.BF16]],
            ) -> tuple[
                pl.Tensor[[64, 1024], pl.BF16], pl.Tensor[[64, 1024], pl.BF16], pl.Tensor[[1024, 64], pl.BF16]
            ]:
                large_mat = pl.tile.load(large, [0, 0], [256, 1024], target_memory=pl.Mem.Mat)
                large_slice = pl.tile.slice(large_mat, [64, 1024], [0, 0])
                large_vec = pl.tile.move(large_slice, target_memory=pl.Mem.Vec)
                _stored_large = pl.tile.store(large_vec, [0, 0], out_large)

                small_mat0 = pl.tile.load(small0, [0, 0], [128, 1024], target_memory=pl.Mem.Mat)
                small_mat1 = pl.tile.load(small1, [0, 0], [128, 1024], target_memory=pl.Mem.Mat)
                small1_slice = pl.tile.slice(small_mat1, [64, 1024], [64, 0])
                transposed = pl.tile.transpose_view(small1_slice)
                small0_slice = pl.tile.slice(small_mat0, [64, 1024], [0, 0])
                small0_vec = pl.tile.move(small0_slice, target_memory=pl.Mem.Vec)
                _stored_small0 = pl.tile.store(small0_vec, [0, 0], out_small0)
                transposed_vec = pl.tile.move(transposed, target_memory=pl.Mem.Vec)
                stored_transposed = pl.tile.store(transposed_vec, [0, 0], out_transposed)
                return _stored_large, _stored_small0, stored_transposed

        after_reuse = _run_pipeline(Before)
        ranges = _collect_named_tile_memrefs(
            after_reuse, {"large_mat", "small_mat0", "small_mat1", "transposed"}
        )
        assert ranges["large_mat"].base_ is ranges["small_mat0"].base_
        assert ranges["large_mat"].base_ is ranges["small_mat1"].base_
        assert ranges["large_mat"].base_ is ranges["transposed"].base_
        assert isinstance(ranges["small_mat1"].byte_offset_, ir.ConstInt)
        assert ranges["small_mat1"].byte_offset_.value == 256 * 1024
        assert isinstance(ranges["transposed"].byte_offset_, ir.ConstInt)
        assert ranges["transposed"].byte_offset_.value == 384 * 1024

        allocated = passes.allocate_memory_addr()(after_reuse)
        physical = _collect_named_tile_memrefs(allocated, {"small_mat1", "transposed"})
        assert isinstance(physical["small_mat1"].byte_offset_, ir.ConstInt)
        assert physical["small_mat1"].byte_offset_.value == 256 * 1024
        assert isinstance(physical["transposed"].byte_offset_, ir.ConstInt)
        assert physical["transposed"].byte_offset_.value == 384 * 1024

    def test_right_buffers_different_shapes_reuse(self):
        """``rb`` ([64, 256] Right) is dead before ``rd`` ([128, 128] Right) is
        born; both are 32 KB extract sub-tiles, so ``rd`` reuses ``rb``'s buffer
        despite the differing shape.  ``la`` ([16, 64] Left, 2 KB) is dead before
        ``lc`` ([16, 128] Left, 4 KB) is born; global largest-first packing makes
        the larger ``lc`` the buffer representative and lets the smaller, earlier
        ``la`` share it — cross-shape L0 reuse is bidirectional."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[16, 64], pl.BF16],
                b: pl.Tensor[[64, 256], pl.BF16],
                c: pl.Tensor[[16, 128], pl.BF16],
                d: pl.Tensor[[128, 128], pl.BF16],
                out1: pl.Out[pl.Tensor[[16, 256], pl.FP32]],
                out2: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> tuple[pl.Tensor[[16, 256], pl.FP32], pl.Tensor[[16, 128], pl.FP32]]:
                a_mat: pl.Tile[[16, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    a, [0, 0], [16, 64], target_memory=pl.Mem.Mat
                )
                b_mat: pl.Tile[[64, 256], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    b, [0, 0], [64, 256], target_memory=pl.Mem.Mat
                )
                la: pl.Tile[[16, 64], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                    a_mat, 0, 0, [16, 64], target_memory=pl.Mem.Left
                )
                rb: pl.Tile[[64, 256], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                    b_mat, 0, 0, [64, 256], target_memory=pl.Mem.Right
                )
                m1: pl.Tile[[16, 256], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(la, rb)
                out1 = pl.store(m1, [0, 0], out1)
                c_mat: pl.Tile[[16, 128], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    c, [0, 0], [16, 128], target_memory=pl.Mem.Mat
                )
                d_mat: pl.Tile[[128, 128], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    d, [0, 0], [128, 128], target_memory=pl.Mem.Mat
                )
                lc: pl.Tile[[16, 128], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                    c_mat, 0, 0, [16, 128], target_memory=pl.Mem.Left
                )
                rd: pl.Tile[[128, 128], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                    d_mat, 0, 0, [128, 128], target_memory=pl.Mem.Right
                )
                m2: pl.Tile[[16, 128], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lc, rd)
                out2 = pl.store(m2, [0, 0], out2)
                return out1, out2

        After = _run_pipeline(Before)

        # Collect the MemRef base of each extract-produced L0 tile.
        func = After.get_function("kernel")
        assert func is not None
        bases: dict[str, ir.Var] = {}

        def visit(stmt: ir.Stmt) -> None:
            if isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint in ("la", "rb", "lc", "rd"):
                t = stmt.var.type
                assert isinstance(t, ir.TileType)
                assert t.memref is not None
                bases[stmt.var.name_hint] = t.memref.base_
            if isinstance(stmt, ir.SeqStmts):
                for s in stmt.stmts:
                    visit(s)
            elif isinstance(stmt, ir.IfStmt):
                visit(stmt.then_body.stmts)
                if stmt.has_else():
                    visit(stmt.else_body.stmts)
            elif isinstance(stmt, ir.ForStmt):
                visit(stmt.body.stmts)

        visit(func.body)
        for name in ("la", "rb", "lc", "rd"):
            assert name in bases, f"{name} not found in After IR"

        # rb ([64,256]) and rd ([128,128]) are different shapes but reuse the
        # same Right buffer — the cross-shape L0 reuse this pass now allows.
        assert bases["rb"] is bases["rd"], (
            f"rd ([128,128] Right) must reuse rb's ([64,256] Right) buffer; "
            f"got rb@{bases['rb'].name_hint} vs rd@{bases['rd'].name_hint}"
        )
        # la ([16,64] Left, 2 KB) is dead before lc ([16,128] Left, 4 KB) is born.
        # Global largest-first packing makes the larger lc the representative and
        # lets the smaller, earlier la share its buffer — the former one-directional
        # size gate (source.size >= target.size) could never capture this. Saves 2 KB
        # of L0A; lc's 4 KB buffer is large enough to hold la.
        assert bases["la"] is bases["lc"], (
            "la ([16,64]) should reuse lc's ([16,128]) larger L0A buffer under global "
            f"packing; got la@{bases['la'].name_hint} vs lc@{bases['lc'].name_hint}"
        )


class TestStorageLayoutReuse:
    """Disjoint tiles may reuse storage across TileView representations.

    The tile.move ``not_inplace_safe`` constraint precisely separates a move
    from its source. Unrelated ND and NZ values therefore need no global layout
    gate and remain eligible for ordinary lifetime-based reuse.
    """

    @staticmethod
    def _build_nd_nz_program() -> ir.Program:
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                inp: pl.Tensor[[64, 64], pl.BF16],
                out_nd: pl.Out[pl.Tensor[[64, 64], pl.BF16]],
                out_nz: pl.Out[pl.Tensor[[64, 64], pl.BF16]],
            ) -> pl.Tensor[[64, 64], pl.BF16]:
                tile_nd: pl.Tile[[64, 64], pl.BF16, pl.Mem.Vec] = pl.tile.load(
                    inp, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                _a: pl.Tensor[[64, 64], pl.BF16] = pl.tile.store(tile_nd, [0, 0], out_nd)
                tile_nz: pl.Tile[
                    [64, 64],
                    pl.BF16,
                    pl.Mem.Vec,
                    pl.TileView(
                        blayout=pl.TileLayout.col_major,
                        slayout=pl.TileLayout.row_major,
                        fractal=1024,
                    ),
                ] = pl.tile.load(inp, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
                result: pl.Tensor[[64, 64], pl.BF16] = pl.tile.store(tile_nz, [0, 0], out_nz)
                return result

        return Before

    def test_nd_and_nz_vec_tiles_can_reuse(self):
        """Disjoint-lifetime ND and NZ Vec tiles of equal size share a buffer."""

        Before = self._build_nd_nz_program()
        After = _run_pipeline(Before)
        bases = _collect_tile_memref_bases(After)
        assert "tile_nd" in bases and "tile_nz" in bases, f"missing tiles in {bases}"
        assert bases["tile_nd"] == bases["tile_nz"], (
            "unrelated ND and NZ Vec tiles should share a lifetime-compatible MemRef; "
            f"got {bases['tile_nd']} vs {bases['tile_nz']}"
        )

    def test_dsa_rp_nd_and_nz_vec_tiles_have_no_layout_separation(self, ascend_backend):
        """DSA-RP does not add a hard edge solely for ND/NZ representations."""

        Before = self._build_nd_nz_program()
        initialized = passes.init_mem_ref()(Before)
        function = next(iter(initialized.functions.values()))
        edges = {
            (edge["first_name"], edge["second_name"], edge["cost"])
            for edge in testing.recognize_dsa_reuse_penalties(function)
        }
        assert ("tile_nd", "tile_nz", 1) in edges

    def test_same_nz_family_different_fractal_vec_tiles_can_reuse(self):
        """Same NZ family (col_major) with fractal-only difference may coalesce."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                inp: pl.Tensor[[64, 64], pl.BF16],
                out_a: pl.Out[pl.Tensor[[64, 64], pl.BF16]],
                out_b: pl.Out[pl.Tensor[[64, 64], pl.BF16]],
            ) -> tuple[pl.Tensor[[64, 64], pl.BF16], pl.Tensor[[64, 64], pl.BF16]]:
                tile_a: pl.Tile[
                    [64, 64],
                    pl.BF16,
                    pl.Mem.Vec,
                    pl.TileView(
                        blayout=pl.TileLayout.col_major,
                        slayout=pl.TileLayout.row_major,
                        fractal=512,
                    ),
                ] = pl.tile.load(inp, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
                _a: pl.Tensor[[64, 64], pl.BF16] = pl.tile.store(tile_a, [0, 0], out_a)
                tile_b: pl.Tile[
                    [64, 64],
                    pl.BF16,
                    pl.Mem.Vec,
                    pl.TileView(
                        blayout=pl.TileLayout.col_major,
                        slayout=pl.TileLayout.row_major,
                        fractal=1024,
                    ),
                ] = pl.tile.load(inp, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
                result: pl.Tensor[[64, 64], pl.BF16] = pl.tile.store(tile_b, [0, 0], out_b)
                return _a, result

        After = _run_pipeline(Before)
        bases = _collect_tile_memref_bases(After)
        assert "tile_a" in bases and "tile_b" in bases, f"missing tiles in {bases}"
        assert bases["tile_a"] == bases["tile_b"], (
            "same NZ-family Vec tiles should still share a MemRef; "
            f"got {bases['tile_a']} vs {bases['tile_b']}"
        )

    def test_same_layout_nd_vec_tiles_can_reuse(self):
        """Equal-size ND Vec tiles with matching layout still coalesce (#1788)."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                inp: pl.Tensor[[64, 64], pl.BF16],
                out_a: pl.Out[pl.Tensor[[64, 64], pl.BF16]],
                out_b: pl.Out[pl.Tensor[[64, 64], pl.BF16]],
            ) -> tuple[pl.Tensor[[64, 64], pl.BF16], pl.Tensor[[64, 64], pl.BF16]]:
                tile_a: pl.Tile[[64, 64], pl.BF16, pl.Mem.Vec] = pl.tile.load(
                    inp, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                _a: pl.Tensor[[64, 64], pl.BF16] = pl.tile.store(tile_a, [0, 0], out_a)
                tile_b: pl.Tile[[64, 64], pl.BF16, pl.Mem.Vec] = pl.tile.load(
                    inp, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                result: pl.Tensor[[64, 64], pl.BF16] = pl.tile.store(tile_b, [0, 0], out_b)
                return _a, result

        After = _run_pipeline(Before)
        bases = _collect_tile_memref_bases(After)
        assert "tile_a" in bases and "tile_b" in bases, f"missing tiles in {bases}"
        assert bases["tile_a"] == bases["tile_b"], (
            "matching-layout ND Vec tiles should still share a MemRef; "
            f"got {bases['tile_a']} vs {bases['tile_b']}"
        )


class TestAscend910LoadTpopHazard:
    """MemoryReuse must not coalesce a writer that consumes a tile.load result
    and a tile.tpop_from_aic value into the load's buffer on Ascend910 split-AIV
    functions — that in-place sharing is a silent hardware hazard.  This guard
    folds in the responsibility formerly owned by LegalizePTOBufferReuse.
    """

    @staticmethod
    def _build_bufferless_program(tpop_path: str, split: bool) -> ir.Program:
        """Use ordinary TPOP declarations, not synthetic general-pool MemRefs."""

        @pl.program
        class Direct:
            @pl.function(type=pl.FunctionType.AIV)
            def main(self, down: pl.InOut[pl.Tensor[[16, 128], pl.FP32]]) -> pl.Tensor[[16, 128], pl.FP32]:
                pl.func_attr({"split": pl.SplitMode.UP_DOWN})
                down_prev = pl.tile.load(down, [0, 0], [8, 128], target_memory=pl.Mem.Vec)
                pipe_chunk: pl.Tile[[8, 128], pl.FP32, pl.Mem.Vec] = pl.tile.tpop_from_aic(split=1)
                down_next = pl.tile.add(down_prev, pipe_chunk)
                result = pl.tile.store(down_next, [0, 0], down)
                return result

        @pl.program
        class Viewed:
            @pl.function(type=pl.FunctionType.AIV)
            def main(self, down: pl.InOut[pl.Tensor[[16, 128], pl.FP32]]) -> pl.Tensor[[16, 128], pl.FP32]:
                pl.func_attr({"split": pl.SplitMode.UP_DOWN})
                down_prev = pl.tile.load(down, [0, 0], [8, 128], target_memory=pl.Mem.Vec)
                pipe_chunk: pl.Tile[[8, 128], pl.FP32, pl.Mem.Vec] = pl.tile.tpop_from_aic(split=1)
                pipe_wide = pl.tile.reshape(pipe_chunk, [4, 256])
                pipe_view = pl.tile.reshape(pipe_wide, [8, 128])
                down_next = pl.tile.add(down_prev, pipe_view)
                result = pl.tile.store(down_next, [0, 0], down)
                return result

        @pl.program
        class Aliased:
            @pl.function(type=pl.FunctionType.AIV)
            def main(self, down: pl.InOut[pl.Tensor[[16, 128], pl.FP32]]) -> pl.Tensor[[16, 128], pl.FP32]:
                pl.func_attr({"split": pl.SplitMode.UP_DOWN})
                down_prev = pl.tile.load(down, [0, 0], [8, 128], target_memory=pl.Mem.Vec)
                pipe_chunk: pl.Tile[[8, 128], pl.FP32, pl.Mem.Vec] = pl.tile.tpop_from_aic(split=1)
                pipe_alias = pipe_chunk
                down_next = pl.tile.add(down_prev, pipe_alias)
                result = pl.tile.store(down_next, [0, 0], down)
                return result

        before = {"direct": Direct, "view": Viewed, "alias": Aliased}[tpop_path]
        if split:
            return before
        # Keep the entire body identical for the nonsplit target control.
        function = next(iter(before.functions.values()))
        nonsplit = ir.Function(
            function.name,
            list(zip(function.params, function.param_directions, strict=True)),
            function.return_types,
            function.body,
            function.span,
            type=function.func_type,
            attrs={key: value for key, value in function.attrs.items() if key != "split"},
        )
        return ir.Program([nonsplit], before.name, before.span)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    @pytest.mark.parametrize("tpop_path", ["direct", "view", "alias"])
    @pytest.mark.parametrize("split", [True, False])
    @pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910, BackendType.Ascend950], indirect=True)
    def test_bufferless_tpop_keeps_target_hazard(self, planner, tpop_path, split, ascend_backend):
        """Both planners must see TPOP provenance after real initialization."""
        with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
            initialized = passes.init_mem_ref()(self._build_bufferless_program(tpop_path, split))
            bufferless: set[str] = set()

            class CheckPipeStorage(ir.IRVisitor):
                def visit_assign_stmt(self, op: ir.AssignStmt) -> None:
                    if op.var.name_hint.startswith("pipe_"):
                        assert isinstance(op.var.type, ir.TileType)
                        assert op.var.type.memref is None
                        bufferless.add(op.var.name_hint)
                    super().visit_assign_stmt(op)

            CheckPipeStorage().visit_stmt(next(iter(initialized.functions.values())).body)
            expected = {"pipe_chunk"}
            if tpop_path == "view":
                expected |= {"pipe_wide", "pipe_view"}
            elif tpop_path == "alias":
                expected.add("pipe_alias")
            assert bufferless == expected

            prepared = passes.materialize_semantic_aliases()(initialized)
            # Placement alone cannot distinguish a hard hazard edge from a soft
            # reuse penalty: DSA may prefer separate addresses in either case.
            function = next(iter(prepared.functions.values()))
            soft_pairs = {
                frozenset((edge["first_name"], edge["second_name"]))
                for edge in testing.recognize_dsa_reuse_penalties(function)
            }
            hazardous = ascend_backend == BackendType.Ascend910 and split
            assert (frozenset(("down_prev", "down_next")) not in soft_pairs) == hazardous
            if planner == passes.MemoryPlanner.PYPTO:
                prepared = passes.memory_reuse()(prepared)
                bases = _collect_tile_memref_bases(prepared)
                assert (bases["down_prev"] != bases["down_next"]) == (
                    ascend_backend == BackendType.Ascend910 and split
                )
            after = passes.allocate_memory_addr()(prepared)

        ranges = _collect_allocated_tile_ranges(after)
        load_offset, load_size = ranges["down_prev"]
        output_offset, output_size = ranges["down_next"]
        separate = load_offset + load_size <= output_offset or output_offset + output_size <= load_offset
        if hazardous:
            assert separate, ranges
        elif planner == passes.MemoryPlanner.PYPTO:
            assert not separate, ranges

    @pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910, BackendType.Ascend950], indirect=True)
    def test_target_hazard_without_pass_context(self, ascend_backend):
        """Call shared analysis directly, without a pass's internal context."""
        before = self._build_program()
        outer = passes.PassContext.current()
        assert outer is not None
        function = next(iter(before.functions.values()))

        def analyze_without_context():
            assert passes.PassContext.current() is None
            edges = testing.recognize_dsa_reuse_penalties(function)
            # This entry point calls BuildDsaAllocationPlan directly. In
            # contrast, MemoryReuse installs a BufferIRFunctionScope itself.
            assert passes.PassContext.current() is None
            return {frozenset((edge["first_name"], edge["second_name"])) for edge in edges}

        with ThreadPoolExecutor(max_workers=1) as executor:
            soft_pairs = executor.submit(analyze_without_context).result()
        assert passes.PassContext.current() is outer
        assert (frozenset(("down_prev", "down_next")) not in soft_pairs) == (
            ascend_backend == BackendType.Ascend910
        )

    @staticmethod
    def _build_program():
        """down_next = tile.add(down_prev=tile.load, pipe_chunk=tile.tpop_from_aic).

        Each tile starts in its own buffer (pre-MemoryReuse state).  ``down_prev``
        and ``pipe_chunk`` are both last-used at the ``tile.add``, so without the
        hazard guard MemoryReuse would in-place-reuse ``down_prev``'s buffer for
        ``down_next``.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.AIV, attrs={"split": pl.SplitMode.UP_DOWN})
            def main(self, down: pl.InOut[pl.Tensor[[16, 128], pl.FP32]]) -> pl.Tensor[[16, 128], pl.FP32]:
                mem_vec_0: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 4096)
                mem_vec_1: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 4096)
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 4096)
                down_prev: pl.Tile[[8, 128], pl.FP32, pl.MemRef(mem_vec_0, 0, 4096), pl.Mem.Vec] = (
                    pl.tile.load(down, [0, 0], [8, 128], [8, 128], target_memory=pl.Mem.Vec)
                )
                pipe_chunk: pl.Tile[[8, 128], pl.FP32, pl.MemRef(mem_vec_1, 0, 4096), pl.Mem.Vec] = (
                    pl.tile.tpop_from_aic(split=1)
                )
                down_next: pl.Tile[[8, 128], pl.FP32, pl.MemRef(mem_vec_2, 0, 4096), pl.Mem.Vec] = (
                    pl.tile.add(down_prev, pipe_chunk)
                )
                result: pl.Tensor[[16, 128], pl.FP32] = pl.tile.store(down_next, [0, 0], down)
                return result

        return Prog

    def test_ascend910_split_aiv_does_not_reuse_load_buffer(self):
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        try:
            After = passes.memory_reuse()(self._build_program())
        finally:
            backend.reset_for_testing()

        bases = _collect_tile_memref_bases(After)
        assert "down_prev" in bases and "down_next" in bases, f"missing tile vars; got {bases}"
        assert bases["down_next"] != bases["down_prev"], (
            "Ascend910 split-AIV: tile.add output must NOT reuse the tile.load buffer "
            f"(load+tpop_from_aic hazard), but both bind to {bases['down_prev']}"
        )

    def test_dsa_rp_ascend910_split_aiv_physically_separates_load_buffer(self):
        """DSA-RP exports the load+tpop target hazard as an unrelaxable edge."""

        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        try:
            with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
                after = passes.allocate_memory_addr()(
                    passes.materialize_semantic_aliases()(passes.init_mem_ref()(self._build_program()))
                )
        finally:
            backend.reset_for_testing()

        ranges = _collect_allocated_tile_ranges(after)
        previous_offset, previous_size = ranges["down_prev"]
        next_offset, next_size = ranges["down_next"]
        assert previous_offset + previous_size <= next_offset or next_offset + next_size <= previous_offset, (
            "Ascend910 split-AIV: DSA-RP must physically separate tile.add output "
            f"{ranges['down_next']} from load buffer {ranges['down_prev']}"
        )

    @staticmethod
    def _build_loop_carried_program():
        """Same hazard, but the tpop value reaches the writer through a loop carry.

        ``down_next = tile.add(down_prev=tile.load, pipe_carry)`` where
        ``pipe_carry`` is the loop's ``IterArg``, initialised from the
        ``tile.tpop_from_aic`` result and so must-aliased onto its buffer.  The
        writer still reads a load result and a tpop value at one statement, so
        the hazard is identical to ``_build_program``'s straight-line form — only
        the spelling of the tpop operand differs.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.AIV, attrs={"split": pl.SplitMode.UP_DOWN})
            def main(self, down: pl.InOut[pl.Tensor[[16, 128], pl.FP32]]) -> pl.Tensor[[16, 128], pl.FP32]:
                mem_vec_0: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 4096)
                mem_vec_1: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 4096)
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 4096)
                pipe_chunk: pl.Tile[[8, 128], pl.FP32, pl.MemRef(mem_vec_0, 0, 4096), pl.Mem.Vec] = (
                    pl.tile.tpop_from_aic(split=1)
                )
                for _i, (pipe_carry,) in pl.range(0, 2, init_values=(pipe_chunk,)):
                    down_prev: pl.Tile[[8, 128], pl.FP32, pl.MemRef(mem_vec_1, 0, 4096), pl.Mem.Vec] = (
                        pl.tile.load(down, [0, 0], [8, 128], [8, 128], target_memory=pl.Mem.Vec)
                    )
                    down_next: pl.Tile[[8, 128], pl.FP32, pl.MemRef(mem_vec_2, 0, 4096), pl.Mem.Vec] = (
                        pl.tile.add(down_prev, pipe_carry)
                    )
                    loop_out = pl.yield_(down_next)
                result: pl.Tensor[[16, 128], pl.FP32] = pl.tile.store(loop_out, [0, 0], down)
                return result

        return Prog

    def test_iter_arg_tpop_operand_still_blocks_load_buffer_reuse(self):
        """A loop-carried tpop operand must not escape the guard.

        The operand is an ``IterArg``, which has its own ``ObjectKind`` and is
        never itself an ``AssignStmt`` def, so neither ``As<Var>`` nor Var
        identity can classify it.  ``HazardInputCollector`` reads operands with
        ``AsVarLike`` and resolves a carry through the MemRef base its chain was
        fused onto; without that, ``down_next`` is not recognised as reading a
        tpop value and MemoryReuse forms the in-place load touch.
        """
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        try:
            After = passes.memory_reuse()(self._build_loop_carried_program())
        finally:
            backend.reset_for_testing()

        bases = _collect_tile_memref_bases(After)
        assert "down_prev" in bases and "down_next" in bases, f"missing tile vars; got {bases}"
        assert bases["down_next"] != bases["down_prev"], (
            "Ascend910 split-AIV: tile.add output must NOT reuse the tile.load buffer when the "
            "tpop_from_aic operand arrives as a loop-carried IterArg, but both bind to "
            f"{bases['down_prev']}"
        )

    @staticmethod
    def _build_back_edge_program():
        """The tpop producer stands *after* the writer that consumes its value.

        ``pipe_carry`` starts out as a plain ``tile.create``, so iteration 0 is
        safe; from iteration 1 on it holds the ``tile.tpop_from_aic`` result that
        the loop yields back into it.  The writer ``down_next`` therefore reads a
        load result and a tpop value, but its tpop producer is only reached
        *later* in program order — a single forward walk classifies the writer
        before the carry's buffer is known to be tainted.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.AIV, attrs={"split": pl.SplitMode.UP_DOWN})
            def main(self, down: pl.InOut[pl.Tensor[[16, 128], pl.FP32]]) -> pl.Tensor[[16, 128], pl.FP32]:
                mem_vec_0: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 4096)
                mem_vec_1: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 4096)
                mem_vec_2: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 4096)
                pipe_seed: pl.Tile[[8, 128], pl.FP32, pl.MemRef(mem_vec_0, 0, 4096), pl.Mem.Vec] = (
                    pl.tile.create([8, 128], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                )
                for _i, (pipe_carry,) in pl.range(0, 2, init_values=(pipe_seed,)):
                    down_prev: pl.Tile[[8, 128], pl.FP32, pl.MemRef(mem_vec_1, 0, 4096), pl.Mem.Vec] = (
                        pl.tile.load(down, [0, 0], [8, 128], [8, 128], target_memory=pl.Mem.Vec)
                    )
                    # noqa: F841 — `down_next` is the writer under test; consuming it
                    # (yielding it into a second carry) would move its lifetime and stop
                    # MemoryReuse coalescing it onto the load buffer, defeating the test.
                    down_next: pl.Tile[[8, 128], pl.FP32, pl.MemRef(mem_vec_2, 0, 4096), pl.Mem.Vec] = (  # noqa: F841
                        pl.tile.add(down_prev, pipe_carry)
                    )
                    pipe_next: pl.Tile[[8, 128], pl.FP32, pl.MemRef(mem_vec_0, 0, 4096), pl.Mem.Vec] = (
                        pl.tile.tpop_from_aic(split=1)
                    )
                    loop_out = pl.yield_(pipe_next)
                result: pl.Tensor[[16, 128], pl.FP32] = pl.tile.store(loop_out, [0, 0], down)
                return result

        return Prog

    def test_tpop_reaching_a_writer_across_the_back_edge_blocks_reuse(self):
        """Taint arriving through the loop back edge must still block the reuse.

        The carry's buffer is only known to hold a tpop value once the *yielded*
        producer is reached, which is after the writer in program order.  A
        single forward traversal misses it and coalesces ``down_next`` onto the
        load buffer; ``HazardInputCollector::Run`` walks the body twice so the
        completed buffer taint is in hand before the writer is classified.
        """
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        try:
            After = passes.memory_reuse()(self._build_back_edge_program())
        finally:
            backend.reset_for_testing()

        bases = _collect_tile_memref_bases(After)
        assert "down_prev" in bases and "down_next" in bases, f"missing tile vars; got {bases}"
        assert bases["down_next"] != bases["down_prev"], (
            "Ascend910 split-AIV: tile.add output must NOT reuse the tile.load buffer when the "
            "tpop_from_aic value reaches it across the loop back edge, but both bind to "
            f"{bases['down_prev']}"
        )

    def test_ascend950_allows_load_buffer_reuse(self):
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)
        try:
            After = passes.memory_reuse()(self._build_program())
        finally:
            backend.reset_for_testing()

        bases = _collect_tile_memref_bases(After)
        assert "down_prev" in bases and "down_next" in bases, f"missing tile vars; got {bases}"
        assert bases["down_next"] == bases["down_prev"], (
            "Ascend950 has no load+tpop hazard, so MemoryReuse should in-place-reuse the "
            f"load buffer for the tile.add output; got down_next={bases['down_next']} "
            f"down_prev={bases['down_prev']}"
        )


class TestCarryOutputAlias:
    """Native carry ops remain safe when MemoryReuse aliases dst with src0."""

    def test_all_carry_variants_reuse_their_dead_src0_buffer(self):
        """TADDC/TSUBC/TADDSC/TSUBSC are per-element and support dst == src0."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[8, 16], pl.FP32],
                b: pl.Tensor[[8, 16], pl.FP32],
                carry: pl.Tensor[[8, 16], pl.FP32],
                out_addc: pl.Out[pl.Tensor[[8, 16], pl.FP32]],
                out_subc: pl.Out[pl.Tensor[[8, 16], pl.FP32]],
                out_addsc: pl.Out[pl.Tensor[[8, 16], pl.FP32]],
                out_subsc: pl.Out[pl.Tensor[[8, 16], pl.FP32]],
            ) -> tuple[
                pl.Tensor[[8, 16], pl.FP32],
                pl.Tensor[[8, 16], pl.FP32],
                pl.Tensor[[8, 16], pl.FP32],
                pl.Tensor[[8, 16], pl.FP32],
            ]:
                addc_src0: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(a, [0, 0], [8, 16])
                addc_src1: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(b, [0, 0], [8, 16])
                addc_carry: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(carry, [0, 0], [8, 16])
                addc_dst: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.addc(
                    addc_src0, addc_src1, addc_carry
                )
                _stored_addc: pl.Tensor[[8, 16], pl.FP32] = pl.store(addc_dst, [0, 0], out_addc)

                subc_src0: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(a, [0, 0], [8, 16])
                subc_src1: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(b, [0, 0], [8, 16])
                subc_carry: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(carry, [0, 0], [8, 16])
                subc_dst: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.subc(
                    subc_src0, subc_src1, subc_carry
                )
                _stored_subc: pl.Tensor[[8, 16], pl.FP32] = pl.store(subc_dst, [0, 0], out_subc)

                addsc_src0: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(a, [0, 0], [8, 16])
                addsc_carry: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(carry, [0, 0], [8, 16])
                addsc_dst: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.addsc(
                    addsc_src0, 1.0, addsc_carry
                )
                _stored_addsc: pl.Tensor[[8, 16], pl.FP32] = pl.store(addsc_dst, [0, 0], out_addsc)

                subsc_src0: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(a, [0, 0], [8, 16])
                subsc_carry: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(carry, [0, 0], [8, 16])
                subsc_dst: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.subsc(
                    subsc_src0, 1.0, subsc_carry
                )
                result: pl.Tensor[[8, 16], pl.FP32] = pl.store(subsc_dst, [0, 0], out_subsc)
                return _stored_addc, _stored_subc, _stored_addsc, result

        after = _run_pipeline(Before)
        bases = _collect_tile_memref_bases(after)
        for op_name in ("addc", "subc", "addsc", "subsc"):
            src0 = f"{op_name}_src0"
            dst = f"{op_name}_dst"
            assert src0 in bases and dst in bases, f"missing {op_name} tile vars; got {bases}"
            assert bases[dst] == bases[src0], (
                f"{op_name} dst should safely reuse dead src0, got dst={bases[dst]} src0={bases[src0]}"
            )


class TestForbidOutputAlias:
    """Outputs must not alias operand buffers that the hardware still reads.

    These constraints live in the op registry so MemoryReuse can distinguish
    operands whose lifetimes end at an op from operands safe for its output to
    overwrite.
    """

    def test_carry_outputs_do_not_alias_carry(self):
        """Carry ops may reuse src0, but their final TADD still reads carry."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[8, 16], pl.FP32],
                b: pl.Tensor[[8, 16], pl.FP32],
                carry: pl.Tensor[[8, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[8, 16], pl.FP32]],
            ) -> pl.Tensor[[8, 16], pl.FP32]:
                addc_src0: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(a, [0, 0], [8, 16])
                addc_src1: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(b, [0, 0], [8, 16])
                addc_carry: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(carry, [0, 0], [8, 16])
                addc_dst: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.addc(
                    addc_src0, addc_src1, addc_carry
                )
                addc_keep_src0_live: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.add(
                    addc_src0, addc_dst
                )
                addc_keep_sources_live: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.add(
                    addc_src1, addc_keep_src0_live
                )

                subc_src0: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(a, [0, 0], [8, 16])
                subc_src1: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(b, [0, 0], [8, 16])
                subc_carry: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(carry, [0, 0], [8, 16])
                subc_dst: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.subc(
                    subc_src0, subc_src1, subc_carry
                )
                subc_keep_src0_live: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.add(
                    subc_src0, subc_dst
                )
                subc_keep_sources_live: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.add(
                    subc_src1, subc_keep_src0_live
                )

                addsc_src0: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(a, [0, 0], [8, 16])
                addsc_carry: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(carry, [0, 0], [8, 16])
                addsc_dst: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.addsc(
                    addsc_src0, 1.0, addsc_carry
                )
                addsc_keep_src0_live: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.add(
                    addsc_src0, addsc_dst
                )

                subsc_src0: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(b, [0, 0], [8, 16])
                subsc_carry: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(carry, [0, 0], [8, 16])
                subsc_dst: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.subsc(
                    subsc_src0, 1.0, subsc_carry
                )
                subsc_keep_src0_live: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.add(
                    subsc_src0, subsc_dst
                )
                combined_tile: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.add(
                    addc_keep_sources_live, subc_keep_sources_live
                )
                combined_scalar: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.add(
                    addsc_keep_src0_live, subsc_keep_src0_live
                )
                combined: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.add(
                    combined_tile, combined_scalar
                )
                result: pl.Tensor[[8, 16], pl.FP32] = pl.store(combined, [0, 0], out)
                return result

        after = _run_pipeline(Before)
        bases = _collect_tile_memref_bases(after)
        for op_name in ("addc", "subc", "addsc", "subsc"):
            dst = f"{op_name}_dst"
            carry = f"{op_name}_carry"
            assert dst in bases and carry in bases, f"missing {op_name} tile vars; got {bases}"
            assert bases[dst] != bases[carry], (
                f"tile.{op_name} output must not alias carry, but both bind to {bases[dst]}"
            )

    def test_ci_output_does_not_alias_compiler_scratch(self):
        """InitMemRef must append tile.ci tmp on 910; MemoryReuse forbids dst alias tmp."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self) -> pl.Tile[[1, 32], pl.INT32, pl.Mem.Vec]:
                seq: pl.Tile[[1, 32], pl.INT32, pl.Mem.Vec] = pl.tile.ci(
                    31, [1, 32], dtype=pl.INT32, descending=True
                )
                return seq

        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        try:
            After = _run_pipeline(Before)
        finally:
            backend.reset_for_testing()

        ci_calls: list[ir.Call] = []

        class _CiCollector(ir.IRVisitor):
            def visit_call(self, op: ir.Call) -> None:
                if op.op.name == ir.get_op("tile.ci").name:
                    ci_calls.append(op)
                super().visit_call(op)

        _CiCollector().visit_program(After)
        assert len(ci_calls) == 1 and len(ci_calls[0].args) == 3
        tmp_type = ci_calls[0].args[2].type
        assert isinstance(tmp_type, ir.TileType) and tmp_type.memref is not None

        bases = _collect_tile_memref_bases(After)
        assert "seq" in bases, f"Expected seq in After IR; got bases: {bases}"
        tmp_base = tmp_type.memref.base_.name_hint
        assert bases["seq"] != tmp_base, (
            f"tile.ci output must not alias its tmp buffer, but both bind to {tmp_base}"
        )

    def test_sel_output_does_not_alias_mask_or_tmp(self):
        """dst skips the mask/tmp buffers while remaining free to reuse a value operand."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                b: pl.Tensor[[16, 16], pl.FP32],
                tmp_in: pl.Tensor[[1, 32], pl.UINT8],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                # t1 (FP32 16x16, 1024B) dies at the cmp, so its buffer is free
                # and large enough for the sel output. The mask reuses it; the
                # forbid_output_alias marker is the only thing keeping dst off it.
                t0: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(a, [0, 0], [16, 16])
                t1: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.add(t0, t0)
                t2: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(b, [0, 0], [16, 16])
                mask: pl.Tile[[16, 32], pl.UINT8, pl.MemorySpace.Vec] = pl.cmp(t1, t2, cmp_type=0)
                tmp: pl.Tile[[1, 32], pl.UINT8, pl.MemorySpace.Vec] = pl.load(tmp_in, [0, 0], [1, 32])
                dst: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.sel(mask, t2, t2, tmp)
                res: pl.Tensor[[16, 16], pl.FP32] = pl.store(dst, [0, 0], out)
                return res

        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        try:
            After = _run_pipeline(Before)
        finally:
            backend.reset_for_testing()
        bases = _collect_tile_memref_bases(After)
        for name in ("dst", "mask", "tmp"):
            assert name in bases, f"Expected {name} in After IR; got bases: {bases}"

        # The mask reuses the dead 1024B FP32 buffer — big enough to hold dst —
        # so without the marker the greedy allocator would place dst there.
        assert bases["dst"] != bases["mask"], (
            f"tile.sel output must not alias its mask buffer, but both bind to {bases['dst']}"
        )
        assert bases["dst"] != bases["tmp"], (
            f"tile.sel output must not alias its tmp buffer, but both bind to {bases['dst']}"
        )

    @pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
    def test_sel_output_may_reuse_dead_lhs(self, backend_type):
        """TSEL may reuse a dying lhs/rhs buffer; mask and tmp stay forbidden."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                lhs: pl.Tensor[[8, 16], pl.FP32],
                rhs: pl.Tensor[[8, 16], pl.FP32],
                tmp_in: pl.Tensor[[1, 16], pl.UINT32],
                out: pl.Out[pl.Tensor[[8, 16], pl.FP32]],
            ) -> pl.Tensor[[8, 16], pl.FP32]:
                scattered: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(lhs, [0, 0], [8, 16])
                base: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(rhs, [0, 0], [8, 16])
                dead: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.add(scattered, scattered)
                mask: pl.Tile[[8, 32], pl.UINT8, pl.MemorySpace.Vec] = pl.cmps(dead, 0.0, cmp_type=1)
                tmp: pl.Tile[[1, 16], pl.UINT32, pl.MemorySpace.Vec] = pl.load(tmp_in, [0, 0], [1, 16])
                dst: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.sel(mask, scattered, base, tmp)
                keep_base_live: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.add(base, dst)
                res: pl.Tensor[[8, 16], pl.FP32] = pl.store(keep_base_live, [0, 0], out)
                return res

        backend.reset_for_testing()
        backend.set_backend_type(backend_type)
        try:
            After = _run_pipeline(Before)
        finally:
            backend.reset_for_testing()
        bases = _collect_tile_memref_bases(After)
        for name in ("dst", "scattered", "base", "mask", "tmp"):
            assert name in bases, f"Expected {name} in After IR; got bases: {bases}"
        assert bases["dst"] == bases["scattered"]
        assert bases["dst"] != bases["base"]
        assert bases["dst"] != bases["mask"]
        assert bases["dst"] != bases["tmp"]

    @pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
    def test_sels_output_may_reuse_dead_tmp(self, backend_type):
        """TSELS consumes tmp before dst writes on A2/A3; A5 leaves tmp unread."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                b: pl.Tensor[[16, 16], pl.FP32],
                tmp_in: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                t0: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(a, [0, 0], [16, 16])
                src: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(b, [0, 0], [16, 16])
                mask: pl.Tile[[16, 32], pl.UINT8, pl.MemorySpace.Vec] = pl.cmps(t0, 0.0, cmp_type=4)
                tmp: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(tmp_in, [0, 0], [16, 16])
                dst: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.sels(mask, src, tmp, -1.0)
                # Keep t0 and src live past the sels: this test is about which
                # buffer `dst` may JOIN, so no earlier buffer may fall dead and
                # offer itself first. A dead one here would also hand `tmp` a
                # buffer a preceding op still reads, which the A2/A3 TSELS
                # scratch guard forbids (see test_sels_scratch_* below).
                keep_src_live: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.add(src, dst)
                keep_t0_live: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.add(t0, keep_src_live)
                res: pl.Tensor[[16, 16], pl.FP32] = pl.store(keep_t0_live, [0, 0], out)
                return res

        backend.reset_for_testing()
        backend.set_backend_type(backend_type)
        try:
            After = _run_pipeline(Before)
        finally:
            backend.reset_for_testing()

        bases = _collect_tile_memref_bases(After)
        for name in ("dst", "src", "mask", "tmp"):
            assert name in bases, f"Expected {name} in After IR; got bases: {bases}"
        assert bases["dst"] == bases["tmp"]
        assert bases["dst"] != bases["src"]
        assert bases["dst"] != bases["mask"]

    @pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
    def test_written_workspace_does_not_inherit_a_buffer_a_preceding_op_reads(self, backend_type):
        """A workspace the intrinsic writes itself may not recycle a buffer.

        `tile.sels` declares its `tmp` a written workspace: A2/A3's TSELS opens
        with ``*scalarPtr = scalar`` into it -- a one-element store issued on
        the SCALAR pipe and ordered forward only by
        ``PtoSetWaitFlag<PIPE_S, PIPE_V>``. Nothing retires an earlier VECTOR
        reader of that buffer first, so letting the workspace inherit `dead`'s
        storage lets the store land before ``pl.cmps`` has read element 0,
        silently corrupting it.

        The guard is registry-driven, not backend-gated: PyPTO cannot know
        which pipe a given intrinsic writes a workspace from, so every declared
        one is isolated. A5's TSELS happens to leave `tmp` untouched (it dups
        the scalar into a vector register), and paying a 512-byte buffer there
        is the price of not encoding per-intrinsic pipe knowledge in the pass.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                b: pl.Tensor[[16, 16], pl.FP32],
                tmp_in: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                dead: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(a, [0, 0], [16, 16])
                src: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(b, [0, 0], [16, 16])
                # `dead` dies here, one statement before the scratch is created.
                mask: pl.Tile[[16, 32], pl.UINT8, pl.MemorySpace.Vec] = pl.cmps(dead, 0.0, cmp_type=4)
                tmp: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(tmp_in, [0, 0], [16, 16])
                dst: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.sels(mask, src, tmp, -1.0)
                res: pl.Tensor[[16, 16], pl.FP32] = pl.store(dst, [0, 0], out)
                return res

        backend.reset_for_testing()
        backend.set_backend_type(backend_type)
        try:
            After = _run_pipeline(Before)
        finally:
            backend.reset_for_testing()

        bases = _collect_tile_memref_bases(After)
        for name in ("dead", "tmp"):
            assert name in bases, f"Expected {name} in After IR; got bases: {bases}"
        assert bases["tmp"] != bases["dead"], (
            "a written workspace must not inherit the buffer of a value the preceding cmps "
            f"still reads, but both landed on {bases['tmp']} (backend {backend_type})"
        )

    def test_loop_carried_written_workspace_is_still_isolated(self):
        """Var identity alone misses this; the guard keys on the MemRef base.

        A lifetime interval is keyed on ONE representative of its sharing group,
        and an `IterArg` never gets an interval of its own -- its carry chain
        (init value, IterArg, yield value) is fused onto a single MemRef base by
        MaterializeSemanticAliases. The `tile.sels` here sees the carry's
        `IterArg`, so a Var-pointer lookup matches no interval and the guard
        would silently not fire, letting the carry's storage stay on `dead`'s
        buffer -- which the `cmps` right before it still reads.

        The dead value and the carry's init must both sit BEFORE the loop: the
        carry's storage is established at its init value, so a value dying
        inside the body can never be inherited by it.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                b: pl.Tensor[[16, 16], pl.FP32],
                tmp_in: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                dead: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(a, [0, 0], [16, 16])
                src: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(b, [0, 0], [16, 16])
                # `dead` dies here, one statement before the carry's init value.
                mask: pl.Tile[[16, 32], pl.UINT8, pl.MemorySpace.Vec] = pl.cmps(dead, 0.0, cmp_type=4)
                tmp0: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(tmp_in, [0, 0], [16, 16])
                for _, (carry_tmp,) in pl.range(2, init_values=(tmp0,)):
                    got: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.sels(mask, src, carry_tmp, -1.0)
                    next_tmp = pl.yield_(got)
                res: pl.Tensor[[16, 16], pl.FP32] = pl.store(next_tmp, [0, 0], out)
                return res

        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        try:
            After = _run_pipeline(Before)
        finally:
            backend.reset_for_testing()

        bases = _collect_tile_memref_bases(After)
        for name in ("dead", "tmp0"):
            assert name in bases, f"Expected {name} in After IR; got bases: {bases}"
        assert bases["tmp0"] != bases["dead"], (
            "a loop-carried written workspace must not inherit the buffer of a value the "
            f"preceding cmps still reads, but both landed on {bases['tmp0']}"
        )

    def test_written_workspace_in_a_loop_takes_an_exclusive_buffer(self):
        """Across a back edge the directional argument collapses.

        The straight-line rule lets a LATER value join a workspace's buffer,
        because by then the workspace has retired. Inside a loop that stops
        holding: iteration i+1 re-writes the workspace from the SCALAR pipe
        while iteration i's vector reads of a co-resident value -- here the
        TSELS `dst` and the `add` that consumes it -- can still be in flight.
        Lifetime order within one iteration proves nothing about the next, so a
        looping workspace takes an exclusive buffer in both directions.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                b: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                src: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(b, [0, 0], [16, 16])
                acc0: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(a, [0, 0], [16, 16])
                for _i, (acc,) in pl.range(4, init_values=(acc0,)):
                    tmp: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
                        [1, 16], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                    )
                    mask: pl.Tile[[16, 32], pl.UINT8, pl.MemorySpace.Vec] = pl.cmps(acc, 0.0, cmp_type=4)
                    dst: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.sels(mask, src, tmp, -1.0)
                    # Reads dst on the vector pipe, so it can still be in flight
                    # when the next iteration's TSELS stages its scalar.
                    used: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.add(dst, dst)
                    nxt = pl.yield_(used)
                res: pl.Tensor[[16, 16], pl.FP32] = pl.store(nxt, [0, 0], out)
                return res

        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        try:
            After = _run_pipeline(Before)
        finally:
            backend.reset_for_testing()

        bases = _collect_tile_memref_bases(After)
        for name in ("tmp", "dst", "used", "src", "mask"):
            assert name in bases, f"Expected {name} in After IR; got bases: {bases}"
        for other in ("dst", "used", "src", "mask"):
            assert bases["tmp"] != bases[other], (
                "a workspace written inside a loop must not share its buffer with anything, but "
                f"tmp and {other} both landed on {bases['tmp']}"
            )

    def test_prelu_output_does_not_alias_any_input(self):
        """A2/A3 TPRELU reads src, slope, and tmp while writing dst."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                src_in: pl.Tensor[[16, 16], pl.FP32],
                slope_in: pl.Tensor[[16, 16], pl.FP32],
                tmp_in: pl.Tensor[[17, 32], pl.UINT8],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                src: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(src_in, [0, 0], [16, 16])
                slope: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(slope_in, [0, 0], [16, 16])
                tmp: pl.Tile[[17, 32], pl.UINT8, pl.MemorySpace.Vec] = pl.load(tmp_in, [0, 0], [17, 32])
                dst: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.prelu(src, slope, tmp)
                res: pl.Tensor[[16, 16], pl.FP32] = pl.store(dst, [0, 0], out)
                return res

        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        try:
            After = _run_pipeline(Before)
        finally:
            backend.reset_for_testing()
        bases = _collect_tile_memref_bases(After)
        for name in ("dst", "src", "slope", "tmp"):
            assert name in bases, f"Expected {name} in After IR; got bases: {bases}"
        assert bases["dst"] != bases["src"]
        assert bases["dst"] != bases["slope"]
        assert bases["dst"] != bases["tmp"]

    def test_a5_prelu_output_may_reuse_dead_tmp(self):
        """A5 retains unread TPRELU tmp, so dst may reuse it while src/slope stay live."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                src_in: pl.Tensor[[16, 16], pl.FP32],
                slope_in: pl.Tensor[[16, 16], pl.FP32],
                tmp_in: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                src: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(src_in, [0, 0], [16, 16])
                slope: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(slope_in, [0, 0], [16, 16])
                tmp: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(tmp_in, [0, 0], [16, 16])
                dst: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.prelu(src, slope, tmp)
                live_inputs: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.add(src, slope)
                result: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.add(dst, live_inputs)
                res: pl.Tensor[[16, 16], pl.FP32] = pl.store(result, [0, 0], out)
                return res

        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)
        try:
            After = _run_pipeline(Before)
        finally:
            backend.reset_for_testing()

        bases = _collect_tile_memref_bases(After)
        for name in ("dst", "src", "slope", "tmp"):
            assert name in bases, f"Expected {name} in After IR; got bases: {bases}"
        assert bases["dst"] == bases["tmp"]
        assert bases["dst"] != bases["src"]
        assert bases["dst"] != bases["slope"]

    def test_row_sum_output_does_not_alias_input_or_tmp(self):
        """A row reduction output must not share a buffer with its input or tmp.

        ``tile.row_sum`` reads the full input row and the tmp scratch while
        writing the reduced ``[M, 1]`` output, so it is ``not_inplace_safe``.
        Here ``sq`` (the squared input, reusing ``t0``) and ``tmp`` both die at
        the reduction and are large enough to hold the small output, so without
        the marker the greedy allocator would place ``s`` on one of them.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                tmp_in: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                t0: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(a, [0, 0], [16, 16])
                sq: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.mul(t0, t0)
                tmp: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(tmp_in, [0, 0], [16, 16])
                s: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.row_sum(sq, tmp)
                res: pl.Tensor[[16, 1], pl.FP32] = pl.store(s, [0, 0], out)
                return res

        After = _run_pipeline(Before)
        bases = _collect_tile_memref_bases(After)
        for name in ("s", "sq", "tmp"):
            assert name in bases, f"Expected {name} in After IR; got bases: {bases}"
        assert bases["s"] != bases["sq"], (
            f"row_sum output must not alias its input buffer, but both bind to {bases['s']}"
        )
        assert bases["s"] != bases["tmp"], (
            f"row_sum output must not alias its tmp buffer, but both bind to {bases['s']}"
        )

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    @pytest.mark.parametrize("rows", [63, 64])
    def test_a5_binary_col_sum_output_is_disjoint_from_scratch(self, rows, planner):
        scratch_rows = (rows + 1) // 2

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                x: pl.Tensor[[rows, 192], pl.FP32],
                out: pl.Out[pl.Tensor[[1, 192], pl.FP32]],
                kept: pl.Out[pl.Tensor[[rows, 192], pl.FP32]],
            ) -> tuple[pl.Tensor[[1, 192], pl.FP32], pl.Tensor[[rows, 192], pl.FP32]]:
                source = pl.load(x, [0, 0], [rows, 192])
                scratch = pl.tile.create([scratch_rows, 192], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                result = pl.tile.col_sum(source, scratch)
                sums = pl.store(result, [0, 0], out)
                # Keep the source live so the planner has only scratch available for reuse at col_sum.
                incremented = pl.add(source, 1)
                saved = pl.store(incremented, [0, 0], kept)
                return sums, saved

        with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
            after = passes.infer_tile_memory_space()(Before)
            after = passes.init_mem_ref()(after)
            after = passes.materialize_semantic_aliases()(after)
            if planner == passes.MemoryPlanner.PYPTO:
                after = passes.memory_reuse()(after)
            after = passes.allocate_memory_addr()(after)
        ranges = _collect_allocated_tile_ranges(after)
        scratch_start, scratch_size = ranges["scratch"]
        result_start, result_size = ranges["result"]
        assert result_start + result_size <= scratch_start or scratch_start + scratch_size <= result_start

    def test_forbidden_input_reached_through_view_is_honored(self):
        """A not_inplace_safe op reading a VIEW of its input must still not alias it.

        ``tile.recip`` is ``not_inplace_safe``. Its input ``v`` is a reshape
        *view* of ``t0`` (sharing ``t0``'s MemRef base), and ``t0`` dies at the
        recip, so the recip output ``r`` is the same size and would greedily
        reuse ``t0``'s buffer. A Var-identity-only guard misses this (``v`` is a
        view with no reuse-map entry); the guard must resolve the operand to its
        physical base and keep ``r`` off it. Mirrors the on-device gather /
        qk_recip corruption the gate removal exposed.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                x: pl.Tensor[[8, 8], pl.FP32],
                out: pl.Out[pl.Tensor[[8, 8], pl.FP32]],
            ) -> pl.Tensor[[8, 8], pl.FP32]:
                t0: pl.Tile[[8, 8], pl.FP32, pl.MemorySpace.Vec] = pl.load(x, [0, 0], [8, 8])
                v: pl.Tile[[64, 1], pl.FP32, pl.MemorySpace.Vec] = pl.reshape(t0, [64, 1])
                r: pl.Tile[[64, 1], pl.FP32, pl.MemorySpace.Vec] = pl.recip(v)
                r2: pl.Tile[[8, 8], pl.FP32, pl.MemorySpace.Vec] = pl.reshape(r, [8, 8])
                res: pl.Tensor[[8, 8], pl.FP32] = pl.store(r2, [0, 0], out)
                return res

        After = _run_pipeline(Before)
        bases = _collect_tile_memref_bases(After)
        for name in ("r", "t0", "v"):
            assert name in bases, f"Expected {name} in After IR; got bases: {bases}"
        # ``v`` shares ``t0``'s base (it is a view); the recip output must not
        # land on that physical buffer even though ``v`` itself is the operand.
        assert bases["r"] != bases["t0"], (
            f"recip output must not alias its (viewed) input's buffer, but both bind to {bases['r']}"
        )

    def test_widening_cast_output_does_not_alias_input(self):
        """A dtype-widening cast output must not alias its (narrower) input.

        Element i is read at ``i*in_bytes`` but written at ``i*out_bytes``; with
        the output wider, the write cursor outruns the read cursor and clobbers
        input elements not yet converted. The bf16 input here reuses a dead FP32
        buffer (cross-dtype reuse) so it is large enough to hold the FP32 output,
        making the in-place upcast reachable — the guard must forbid it.
        A2/A3 narrowing casts also require disjoint storage (#2973).
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[8, 16], pl.FP32],
                b: pl.Tensor[[8, 16], pl.BF16],
                out: pl.Out[pl.Tensor[[8, 16], pl.FP32]],
            ) -> pl.Tensor[[8, 16], pl.FP32]:
                t0: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(a, [0, 0], [8, 16])
                _dead: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.add(t0, t0)
                bf: pl.Tile[[8, 16], pl.BF16, pl.MemorySpace.Vec] = pl.load(b, [0, 0], [8, 16])
                r: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.cast(bf, target_type=pl.FP32)
                res: pl.Tensor[[8, 16], pl.FP32] = pl.store(r, [0, 0], out)
                return res

        After = _run_pipeline(Before)
        bases = _collect_tile_memref_bases(After)
        for name in ("r", "bf"):
            assert name in bases, f"Expected {name} in After IR; got bases: {bases}"
        assert bases["r"] != bases["bf"], (
            f"widening cast output must not alias its input buffer, but both bind to {bases['r']}"
        )

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    @pytest.mark.parametrize("width", [128, 528])
    def test_narrowing_cast_source_is_disjoint(self, planner, width):
        """A2/A3 TCVT must not overwrite an unread source tail, including views."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                x: pl.Tensor[[16, width], pl.FP32],
                out: pl.Out[pl.Tensor[[16, width], pl.BF16]],
                valid_rows: pl.Scalar[pl.INDEX],
            ) -> pl.Tensor[[16, width], pl.BF16]:
                source = pl.load(x, [0, 0], [16, width], valid_shape=[valid_rows, width])
                viewed = pl.reshape(source, [16, width])
                result = pl.cast(viewed, pl.BF16)
                return pl.store(result, [0, 0], out)

        with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
            after = passes.infer_tile_memory_space()(Before)
            after = passes.init_mem_ref()(after)
            after = passes.materialize_semantic_aliases()(after)
            if planner == passes.MemoryPlanner.PYPTO:
                after = passes.memory_reuse()(after)
            after = passes.allocate_memory_addr()(after)
        ranges = _collect_allocated_tile_ranges(after)
        source_offset, source_size = ranges["source"]
        result_offset, result_size = ranges["result"]
        assert source_offset + source_size <= result_offset or result_offset + result_size <= source_offset

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_narrowing_cast_loop_carry_is_disjoint(self, planner):
        """Retargeting a cast onto a loop carry must preserve source separation."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                x: pl.Tensor[[16, 528], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 528], pl.BF16]],
            ) -> pl.Tensor[[16, 528], pl.BF16]:
                initial = pl.tile.create([16, 528], dtype=pl.BF16, target_memory=pl.Mem.Vec)
                for _, (carry,) in pl.range(2, init_values=(initial,)):
                    source = pl.load(x, [0, 0], [16, 528])
                    result = pl.cast(source, pl.BF16)
                    final = pl.yield_(result)
                return pl.store(final, [0, 0], out)

        with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
            after = passes.infer_tile_memory_space()(Before)
            after = passes.init_mem_ref()(after)
            after = passes.materialize_semantic_aliases()(after)
            if planner == passes.MemoryPlanner.PYPTO:
                after = passes.memory_reuse()(after)
            after = passes.allocate_memory_addr()(after)
        ranges = _collect_allocated_tile_ranges(after)
        source_offset, source_size = ranges["source"]
        result_offset, result_size = ranges["result"]
        assert source_offset + source_size <= result_offset or result_offset + result_size <= source_offset

    def test_col_expand_mul_output_does_not_alias_col_vector(self):
        """col_expand_mul output must not alias its broadcast column vector.

        ``out[i, j] = target[i, j] * col[0, j]`` re-reads the column vector for
        every output row, so an output that aliases the column buffer overwrites
        it after row 0 and multiplies later rows by garbage. ``col`` here is a
        view of a dead [8, 16] tile, so its buffer is large enough for the output
        to greedily reuse — the forbid_output_alias(1) marker must prevent it.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[8, 16], pl.FP32],
                c: pl.Tensor[[8, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[8, 16], pl.FP32]],
            ) -> pl.Tensor[[8, 16], pl.FP32]:
                t0: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(a, [0, 0], [8, 16])
                tgt: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.add(t0, t0)
                cbig: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(c, [0, 0], [8, 16])
                col_src: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.add(cbig, cbig)
                col: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.slice(col_src, [1, 16], [0, 0])
                r: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec] = pl.col_expand_mul(tgt, col)
                res: pl.Tensor[[8, 16], pl.FP32] = pl.store(r, [0, 0], out)
                return res

        After = _run_pipeline(Before)
        bases = _collect_tile_memref_bases(After)
        for name in ("r", "col", "col_src"):
            assert name in bases, f"Expected {name} in After IR; got bases: {bases}"
        # ``col`` is a view of ``col_src``; the expand output must not land on
        # that physical buffer (it re-reads the column for every row).
        assert bases["r"] != bases["col_src"], (
            f"col_expand_mul output must not alias its column vector's buffer, but both bind to {bases['r']}"
        )

    def test_rsqrt_output_does_not_alias_input(self):
        """tile.rsqrt output must not alias its input (``not_inplace_safe``).

        Like ``tile.recip``, ``rsqrt``'s high-precision lowering reads the input
        while writing the output, so it is marked ``not_inplace_safe`` (the tmp
        scratch is injected by a later pass, so at MemoryReuse the only operand
        is the input). ``sq`` (reusing ``t0``) dies at the rsqrt and is the same
        size as the output, so without the marker the output would reuse it.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                t0: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.load(a, [0, 0], [16, 16])
                sq: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.mul(t0, t0)
                r: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.rsqrt(sq)
                res: pl.Tensor[[16, 16], pl.FP32] = pl.store(r, [0, 0], out)
                return res

        After = _run_pipeline(Before)
        bases = _collect_tile_memref_bases(After)
        for name in ("r", "sq"):
            assert name in bases, f"Expected {name} in After IR; got bases: {bases}"
        assert bases["r"] != bases["sq"], (
            f"rsqrt output must not alias its input buffer, but both bind to {bases['r']}"
        )


class TestPipelineStageSeparation:
    """``pl.pipeline`` stage tiles must stay on distinct buffers (ping-pong).

    ``LowerPipelineLoops`` tags each replicated clone's tile-producing ``Call``
    with a ``pipeline_membership`` ``(group, stage)`` attr; ``MemoryReuse`` then
    refuses to coalesce two tiles that share a group with different stages, even
    when their program-order lifetimes are disjoint (the disjointness pipelining
    deliberately hides). These tests run the lower → reuse chain WITHOUT
    ``CanonicalizeIOOrder`` so the separation is attributable to the explicit
    constraint alone, not to clustering-induced lifetime overlap.
    """

    @staticmethod
    def _lower_then_reuse(program: ir.Program) -> ir.Program:
        # Deliberately skip CanonicalizeIOOrder: the two clones' loads are then
        # NOT co-live (program-order-disjoint lifetimes), the exact condition
        # under which MemoryReuse would otherwise coalesce them into one buffer.
        p = passes.lower_pipeline_loops()(program)
        p = passes.materialize_tensor_strides()(p)
        p = passes.init_mem_ref()(p)
        return passes.memory_reuse()(p)

    @staticmethod
    def _tile_def_bases(program: ir.Program) -> list[str]:
        """Return the MemRef base name of every tile-typed AssignStmt, in order.

        Unlike ``_collect_tile_memref_bases``, this keeps duplicates: the two
        pipeline clones share a ``name_hint`` (``t``) — the printer only adds the
        ``_1`` suffix for display — so a name-keyed dict would collapse them.
        """
        bases: list[str] = []
        main_func = next(iter(program.functions.values()))

        class _Collector(ir.IRVisitor):
            def visit_assign_stmt(self, stmt):  # type: ignore[override]
                var_type = stmt.var.type
                if isinstance(var_type, ir.TileType) and var_type.memref is not None:
                    bases.append(var_type.memref.base_.name_hint)
                super().visit_assign_stmt(stmt)

        _Collector().visit_stmt(main_func.body)
        return bases

    def test_stage_tiles_get_distinct_buffers(self):
        """The two stage clones of a ``stage=2`` pipeline never share a buffer."""

        @pl.program
        class Before:
            @pl.function(strict_ssa=True)
            def main(
                self,
                x: pl.Tensor[[512], pl.FP32],
                out: pl.Out[pl.Tensor[[512], pl.FP32]],
            ) -> pl.Tensor[[512], pl.FP32]:
                for i in pl.pipeline(0, 4, 1, stage=2):
                    t: pl.Tile[[128], pl.FP32, pl.MemorySpace.Vec] = pl.tile.load(
                        x, [i * 128], [128], [128], target_memory=pl.MemorySpace.Vec
                    )
                    _r: pl.Tensor[[512], pl.FP32] = pl.tile.store(t, [i * 128], out)
                return x

        After = self._lower_then_reuse(Before)
        bases = self._tile_def_bases(After)
        # Two clones (stage 0 and stage 1) → two tile defs on distinct buffers.
        assert len(bases) == 2, f"expected two tile defs (one per stage clone), got {bases}"
        assert len(set(bases)) == 2, (
            f"pipeline stage clones must occupy distinct buffers, but bind to {bases}"
        )
        # MemoryReuse consumes pipeline_membership and must strip it so the attr
        # does not ride downstream into codegen.
        assert "pipeline_membership" not in ir.python_print(After), (
            "pipeline_membership attr must be stripped after MemoryReuse"
        )

    @staticmethod
    def _tile_defs_with_role(program: ir.Program) -> list[tuple[bool, str]]:
        """Return ``(is_load, memref_base_name)`` for every tile-typed AssignStmt.

        ``is_load`` is True when the defining op is ``tile.load`` / ``tile.read``.
        """
        defs: list[tuple[bool, str]] = []
        main_func = next(iter(program.functions.values()))

        class _Collector(ir.IRVisitor):
            def visit_assign_stmt(self, stmt):  # type: ignore[override]
                var_type = stmt.var.type
                if isinstance(var_type, ir.TileType) and var_type.memref is not None:
                    val = stmt.value
                    is_load = isinstance(val, ir.Call) and val.op.name in _LOAD_LIKE_OPS
                    defs.append((is_load, var_type.memref.base_.name_hint))
                super().visit_assign_stmt(stmt)

        _Collector().visit_stmt(main_func.body)
        return defs

    def test_load_buffers_separate_but_compute_may_coalesce(self):
        """Role-aware granularity: load buffers stay per-stage; compute relaxes.

        Forbidding *all* cross-stage reuse (depth = F) overflows real kernels, so
        only load buffers are kept private. Here a ``stage=2`` body has one load
        and one compute per clone: the two load buffers must differ (ping-pong),
        but the total buffer count stays below ``depth = F`` because the compute
        tile coalesces (here in-place onto its own stage's load) instead of
        demanding a fourth independent buffer.
        """

        @pl.program
        class Before:
            @pl.function(strict_ssa=True)
            def main(
                self,
                x: pl.Tensor[[512], pl.FP32],
                out: pl.Out[pl.Tensor[[512], pl.FP32]],
            ) -> pl.Tensor[[512], pl.FP32]:
                for i in pl.pipeline(0, 4, 1, stage=2):
                    ld: pl.Tile[[128], pl.FP32, pl.MemorySpace.Vec] = pl.tile.load(
                        x, [i * 128], [128], [128], target_memory=pl.MemorySpace.Vec
                    )
                    c: pl.Tile[[128], pl.FP32, pl.MemorySpace.Vec] = pl.tile.exp(ld)
                    _r: pl.Tensor[[512], pl.FP32] = pl.tile.store(c, [i * 128], out)
                return x

        After = self._lower_then_reuse(Before)
        defs = self._tile_defs_with_role(After)
        load_bases = [base for is_load, base in defs if is_load]
        all_bases = [base for _, base in defs]
        # Both stage loads present and on distinct buffers (ping-pong preserved).
        assert len(load_bases) == 2, f"expected one load per stage, got {defs}"
        assert len(set(load_bases)) == 2, f"stage load buffers must differ, got {load_bases}"
        # Compute relaxation: fewer buffers than depth = F (4 tile defs → 4 buffers).
        assert len(set(all_bases)) < len(defs), (
            f"compute tiles should coalesce instead of forcing depth=F separation, got {defs}"
        )

    def test_disjoint_non_pipeline_tiles_still_merge(self):
        """Control: identical disjoint tiles WITHOUT pipeline tags do coalesce.

        Confirms the harness merges lifetime-disjoint tiles by default, so the
        separation asserted above is the pipeline constraint at work — not an
        artifact of the tiles being inherently unmergeable.
        """

        @pl.program
        class Before:
            @pl.function(strict_ssa=True)
            def main(
                self,
                x: pl.Tensor[[512], pl.FP32],
                out: pl.Out[pl.Tensor[[512], pl.FP32]],
            ) -> pl.Tensor[[512], pl.FP32]:
                a: pl.Tile[[128], pl.FP32, pl.MemorySpace.Vec] = pl.tile.load(
                    x, [0], [128], [128], target_memory=pl.MemorySpace.Vec
                )
                _r0: pl.Tensor[[512], pl.FP32] = pl.tile.store(a, [0], out)
                b: pl.Tile[[128], pl.FP32, pl.MemorySpace.Vec] = pl.tile.load(
                    x, [128], [128], [128], target_memory=pl.MemorySpace.Vec
                )
                _r1: pl.Tensor[[512], pl.FP32] = pl.tile.store(b, [128], out)
                return x

        After = passes.memory_reuse()(passes.init_mem_ref()(passes.materialize_tensor_strides()(Before)))
        bases = _collect_tile_memref_bases(After)
        assert "a" in bases and "b" in bases, f"Expected both tiles; got {bases}"
        assert bases["a"] == bases["b"], (
            f"disjoint non-pipeline tiles should merge, but bind to {bases['a']} and {bases['b']}"
        )


class TestCapacityGatedReuse:
    """Capacity-gated reuse (now the unconditional default, #1475 L0b fix) keeps
    cross-stage pipeline operands in separate L0 buffers when the space can afford
    it — instead of the legacy ``is_l0_space`` exemption that merges them and
    serialises the matmuls.

    Asserted by the **buffer signature**, not by synchronisation count: the two
    cross-stage ``Right`` operands get distinct buffers (the depth-2 ping-pong that
    shows up downstream as the ``0 A 0 A`` address stream) whenever the space can
    afford it; when it cannot, the shed / force_legacy floor merges them (the
    fa_fused 8->1 collapse in miniature). The success metric is WAR distance /
    overlap, *never* sync-flag count (see the pipeline-stage guard in
    docs/en/dev/passes/35-memory_reuse.md). The operands are ``tile.move``
    results (not loads), so the legacy load-only guard never protected them either.
    """

    @staticmethod
    def _collect_bases(program: ir.Program, names: tuple[str, ...]) -> dict[str, ir.Var]:
        """MemRef ``base_`` of each named Right operand in the result IR."""
        func = program.get_function("kernel")
        assert func is not None
        bases: dict[str, ir.Var] = {}

        def visit(stmt: ir.Stmt) -> None:
            if isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint in names:
                t = stmt.var.type
                assert isinstance(t, ir.TileType) and t.memref is not None
                bases[stmt.var.name_hint] = t.memref.base_
            if isinstance(stmt, ir.SeqStmts):
                for s in stmt.stmts:
                    visit(s)
            elif isinstance(stmt, ir.IfStmt):
                visit(stmt.then_body.stmts)
                if stmt.has_else():
                    visit(stmt.else_body.stmts)
            elif isinstance(stmt, ir.ForStmt):
                visit(stmt.body.stmts)

        visit(func.body)
        missing = [n for n in names if n not in bases]
        assert not missing, f"operands {missing} not found in After IR: {list(bases)}"
        return bases

    @staticmethod
    def _collect_offsets(program: ir.Program, names: tuple[str, ...]) -> dict[str, int]:
        """Concrete byte offsets of named tiles after DSA-RP writeback."""
        func = program.get_function("kernel")
        assert func is not None
        offsets: dict[str, int] = {}

        def visit(stmt: ir.Stmt) -> None:
            if isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint in names:
                tile = stmt.var.type
                assert isinstance(tile, ir.TileType) and tile.memref is not None
                offset = tile.memref.byte_offset_
                assert isinstance(offset, ir.ConstInt)
                offsets[stmt.var.name_hint] = offset.value
            if isinstance(stmt, ir.SeqStmts):
                for child in stmt.stmts:
                    visit(child)
            elif isinstance(stmt, ir.IfStmt):
                visit(stmt.then_body.stmts)
                if stmt.has_else():
                    visit(stmt.else_body.stmts)
            elif isinstance(stmt, (ir.ForStmt, ir.WhileStmt)):
                visit(stmt.body.stmts)

        visit(func.body)
        missing = [name for name in names if name not in offsets]
        assert not missing, f"operands {missing} not found in After IR: {list(offsets)}"
        return offsets

    @staticmethod
    def _two_stage_matmuls(
        a_shape: tuple[int, int] = (32, 32),
        b_shape: tuple[int, int] = (32, 32),
    ) -> ir.Program:
        """Two matmuls whose Left and Right operand pairs are cross-stage pipeline
        clones (``pipeline_membership`` ``"0:0"`` vs ``"0:1"`` — same group, distinct
        stage) with disjoint lifetimes: the minimal fa_fused shape. ``a_shape`` is the
        Left ``[M, K]`` and ``b_shape`` the Right ``[K, N]``; the default ``[32, 32]``
        BF16 => 2 KB each fits L0b (64 KB) with room. Pass a larger ``b_shape`` to force
        the depth-2 overflow that pins the group to a single buffer."""
        a_m, a_k = a_shape
        b_k, b_n = b_shape

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a0: pl.Tensor[[a_m, a_k], pl.BF16],
                b0: pl.Tensor[[b_k, b_n], pl.BF16],
                a1: pl.Tensor[[a_m, a_k], pl.BF16],
                b1: pl.Tensor[[b_k, b_n], pl.BF16],
                out0: pl.Out[pl.Tensor[[a_m, b_n], pl.FP32]],
                out1: pl.Out[pl.Tensor[[a_m, b_n], pl.FP32]],
            ) -> pl.Tensor[[a_m, b_n], pl.FP32]:
                a0m: pl.Tile[[a_m, a_k], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    a0, [0, 0], [a_m, a_k], target_memory=pl.Mem.Mat
                )
                b0m: pl.Tile[[b_k, b_n], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    b0, [0, 0], [b_k, b_n], target_memory=pl.Mem.Mat
                )
                l0: pl.Tile[[a_m, a_k], pl.BF16, pl.Mem.Left] = pl.tile.move(
                    a0m, target_memory=pl.Mem.Left, attrs={"pipeline_membership": "0:0"}
                )
                r0: pl.Tile[[b_k, b_n], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    b0m, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "0:0"}
                )
                m0: pl.Tile[[a_m, b_n], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(l0, r0)
                out0 = pl.store(m0, [0, 0], out0)
                a1m: pl.Tile[[a_m, a_k], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    a1, [0, 0], [a_m, a_k], target_memory=pl.Mem.Mat
                )
                b1m: pl.Tile[[b_k, b_n], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    b1, [0, 0], [b_k, b_n], target_memory=pl.Mem.Mat
                )
                l1: pl.Tile[[a_m, a_k], pl.BF16, pl.Mem.Left] = pl.tile.move(
                    a1m, target_memory=pl.Mem.Left, attrs={"pipeline_membership": "0:1"}
                )
                r1: pl.Tile[[b_k, b_n], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    b1m, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "0:1"}
                )
                m1: pl.Tile[[a_m, b_n], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(l1, r1)
                out1 = pl.store(m1, [0, 0], out1)
                return out1

        return Before

    @staticmethod
    def _retag_stage_ordinals(program: ir.Program, memberships: tuple[str, ...]) -> ir.Program:
        # Operation attributes accept string literals. Generate the variant from
        # the same literal-tagged fixture so the only differences are the tags.
        source = re.sub(
            r'("pipeline_membership": )"0:(\d+)"',
            lambda match: f'{match[1]}"{memberships[int(match[2])]}"',
            ir.python_print(program),
        )
        return pl.parse_program(source)

    def test_separates_affordable_cross_stage_right_operands(self):
        """Affordable: L0b (64 KB) holds both 2 KB operands, so the gate keeps them
        in distinct buffers — the depth-2 ping-pong. This is the ->2 address
        signature (the ``0 A 0 A`` stream) capacity-gated reuse produces."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        Before = self._two_stage_matmuls()
        After = passes.memory_reuse()(passes.init_mem_ref()(Before))
        bases = self._collect_bases(After, ("r0", "r1"))
        assert bases["r0"] is not bases["r1"], (
            "capacity-gated reuse should keep affordable cross-stage Right operands in separate L0b buffers"
        )

    def test_merges_when_slot_too_large_to_double_buffer(self):
        """Slot too large to double-buffer: each 48 KB Right operand leaves
        room for only k = min(2, floor(64/48)) = 1 buffer in the 64 KB L0b, so the two
        stages share it (depth-1). Depth-2 would need 96 KB > 64 KB. This is the
        capacity-pinned projection behaviour, preventing the overflow that blind
        separation would cause."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        # [128, 192] BF16 Right operand => 48 KB, so depth-2 (96 KB) overflows the 64 KB L0b.
        Before = self._two_stage_matmuls(a_shape=(16, 128), b_shape=(128, 192))
        After = passes.memory_reuse()(passes.init_mem_ref()(Before))
        bases = self._collect_bases(After, ("r0", "r1"))
        assert bases["r0"] is bases["r1"], (
            "L0b that fits only one 48 KB buffer (k=1) must merge the two stages"
        )

    def test_emits_perf_hint_when_pipeline_depth_capacity_reduced(self, tmp_path):
        """Explicit ``pl.pipeline`` intent that cannot fit must NOT degrade silently. The same
        48 KB Right operand caps ``F_g`` to 1 in the 64 KB L0b while the programmer requested
        depth 2, so the pass emits a loud ``PH-MR-001`` perf hint naming requested-vs-achieved
        depth and the fix. Routed through the diagnostic channel and captured via a
        ``ReportInstrument``'s ``perf_hints.log`` — the serialization is no longer silent."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        Before = self._two_stage_matmuls(a_shape=(16, 128), b_shape=(128, 192))
        with passes.PassContext([passes.ReportInstrument(str(tmp_path))], enable_buffer_ir=False):
            passes.memory_reuse()(passes.init_mem_ref()(Before))
        log = tmp_path / "perf_hints.log"
        assert log.exists(), "a capacity-reduced pipeline depth must emit a perf hint, not serialize silently"
        text = log.read_text()
        assert "PH-MR-001" in text, f"expected the capacity-gate perf hint PH-MR-001, got: {text!r}"
        assert "requested depth 2" in text and "only 1 of 2 buffers" in text, (
            f"the hint must name the requested vs achieved depth, got: {text!r}"
        )
        # This shed is slot-bound (48 KB operand can't be double-buffered in 64 KB), so the fix is the
        # exact byte threshold — not the space-pressure wording.
        assert "shrink the per-stage tile" in text, (
            f"an operand-too-large shed must give the byte-threshold fix, got: {text!r}"
        )

    def test_dsa_rp_keeps_affordable_pipeline_stages_separate(self, tmp_path):
        """The strict DSA-RP solve preserves pipeline intent when it fits."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        Before = self._two_stage_matmuls()

        with passes.PassContext(
            [passes.ReportInstrument(str(tmp_path))],
            memory_planner=passes.MemoryPlanner.DSA_RP,
            enable_buffer_ir=False,
        ):
            After = passes.allocate_memory_addr()(passes.init_mem_ref()(Before))

        offsets = self._collect_offsets(After, ("r0", "r1"))
        assert offsets["r0"] != offsets["r1"]
        log = tmp_path / "perf_hints.log"
        assert not log.exists() or "PH-DSA-001" not in log.read_text()

    @pytest.mark.parametrize(("m", "n", "tight"), [(16, 192, "Right"), (192, 16, "Left")])
    @pytest.mark.parametrize("nested", [False, True])
    def test_dsa_rp_relaxes_only_the_space_with_a_capacity_proof(self, tmp_path, m, n, tight, nested):
        """Only the space with two 48 KiB operands can drop its pipeline separation.

        Left and Right have the same stage tags and local buffer IDs. Both 4 KiB
        operands in the other space must retain their strict placement. A global
        relaxation would report two relaxed pairs even if it kept one disjoint.
        """
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        Before = self._two_stage_matmuls(a_shape=(m, 128), b_shape=(128, n))
        if nested:
            Before = self._retag_stage_ordinals(Before, ("9:7;4:1", "4:5;9:2"))

        with passes.PassContext(
            [passes.ReportInstrument(str(tmp_path))],
            memory_planner=passes.MemoryPlanner.DSA_RP,
            enable_buffer_ir=False,
        ):
            After = passes.allocate_memory_addr()(passes.init_mem_ref()(Before))

        offsets = self._collect_offsets(After, ("l0", "l1", "r0", "r1"))
        assert (offsets["l0"] == offsets["l1"]) == (tight == "Left")
        assert (offsets["r0"] == offsets["r1"]) == (tight == "Right")
        text = (tmp_path / "perf_hints.log").read_text()
        assert text.count("PH-DSA-001") == 1
        assert "proved that the requested pipeline separations cannot fit" in text
        assert f"in {tight}. 1 of 1 relaxed pair(s) reuse physical storage" in text
        assert "(1 eligible, 1 overlaps with independent reuse-hazard evidence" in text
        assert f"relaxed pipeline groups {'4, 9' if nested else '0'})." in text
        assert "pipeline_membership" not in ir.python_print(After)

    @pytest.mark.parametrize("trips", [60, 61])
    def test_dsa_rp_repeating_right_pipeline(self, ascend_backend, trips):
        """A four-stage main region repeats 15 times. A single tail has no period."""
        source = f"""
@pl.program
class Repeating:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[16, 128], pl.BF16], w: pl.Tensor[[128, 80], pl.BF16],
               out: pl.Out[pl.Tensor[[{trips * 16}, 80], pl.FP32]]) -> pl.Tensor[[{trips * 16}, 80], pl.FP32]:
        xm = pl.tile.load(x, [0, 0], [16, 128], target_memory=pl.Mem.Mat)
        lhs = pl.tile.move(xm, target_memory=pl.Mem.Left)
        for i, (state,) in pl.pipeline(0, {trips}, 1, stage=4, init_values=(out,)):
            wm = pl.tile.load(w, [0, 0], [128, 80], target_memory=pl.Mem.Mat)
            r = pl.tile.move(wm, target_memory=pl.Mem.Right)
            c = pl.tile.matmul(lhs, r)
            stored = pl.tile.store(c, [i * 16, 0], state)
            result = pl.yield_(stored)
        return result
"""
        with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
            lowered = passes.lower_pipeline_loops()(pl.parse_program(source))
            scheduled = passes.canonicalize_io_order()(lowered)
            prepared = passes.materialize_semantic_aliases()(passes.init_mem_ref()(scheduled))
            placed = passes.allocate_memory_addr()(prepared)

        def right_tiles(program: ir.Program) -> list[ir.AssignStmt]:
            function = program.get_function("kernel")
            assert function is not None
            result: list[ir.AssignStmt] = []

            class Collector(ir.IRVisitor):
                def visit_assign_stmt(self, op: ir.AssignStmt) -> None:
                    tile = op.var.type
                    if isinstance(tile, ir.TileType) and tile.memory_space == ir.MemorySpace.Right:
                        result.append(op)
                    super().visit_assign_stmt(op)

            Collector().visit_stmt(function.body)
            return result

        kernel = lowered.get_function("kernel")
        assert kernel is not None
        loop = next(stmt for stmt in ir.flatten_to_stmts(kernel.body) if isinstance(stmt, ir.ForStmt))
        assert isinstance(loop.start, ir.ConstInt) and loop.start.value == 0
        assert isinstance(loop.stop, ir.ConstInt) and loop.stop.value == 60
        assert isinstance(loop.step, ir.ConstInt) and loop.step.value == 4
        tags = []
        for stmt in right_tiles(lowered):
            assert isinstance(stmt.value, ir.Call)
            tags.append(stmt.value.attrs["pipeline_membership"])
        assert tags[:4] == [f"0:{i}" for i in range(4)]
        assert tags[4:] == (["1:0"] if trips == 61 else [])

        offsets = []
        for stmt in right_tiles(placed):
            tile = stmt.var.type
            assert isinstance(tile, ir.TileType) and tile.memref is not None
            assert tile.memref.size_ == 20480
            offset = tile.memref.byte_offset_
            assert isinstance(offset, ir.ConstInt)
            assert offset.value % 512 == 0
            assert 0 <= offset.value <= 65536 - 20480
            offsets.append(offset.value)
        assert len(offsets) == len(tags)
        # Four 20 KiB windows cannot all fit. Check physical overlaps without
        # fixing which address or stage pair the solver chooses to reuse.
        assert any(abs(a - b) < 20480 for i, a in enumerate(offsets[:4]) for b in offsets[i + 1 : 4])

    def test_dsa_rp_real_pipeline_releases_both_groups(self, tmp_path):
        """Both Right pairs are released, but only the two 48 KiB operands need to overlap."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                a: pl.Tensor[[256, 192], pl.BF16],
                b: pl.Tensor[[256, 64], pl.BF16],
                y: pl.Out[pl.Tensor[[32, 192], pl.FP32]],
                z: pl.Out[pl.Tensor[[32, 64], pl.FP32]],
            ) -> tuple[pl.Tensor[[32, 192], pl.FP32], pl.Tensor[[32, 64], pl.FP32]]:
                xm = pl.tile.load(x, [0, 0], [16, 128], target_memory=pl.Mem.Mat)
                left = pl.tile.move(xm, target_memory=pl.Mem.Left)
                for i in pl.pipeline(0, 2, 1, stage=3):
                    am = pl.tile.load(a, [i * 128, 0], [128, 192], target_memory=pl.Mem.Mat)
                    ra = pl.tile.move(am, target_memory=pl.Mem.Right)
                    ca = pl.tile.matmul(left, ra)
                    y = pl.store(ca, [i * 16, 0], y)
                for j in pl.pipeline(0, 2, 1, stage=3):
                    bm = pl.tile.load(b, [j * 128, 0], [128, 64], target_memory=pl.Mem.Mat)
                    rb = pl.tile.move(bm, target_memory=pl.Mem.Right)
                    cb = pl.tile.matmul(left, rb)
                    z = pl.store(cb, [j * 16, 0], z)
                return y, z

        with passes.PassContext(
            [passes.ReportInstrument(str(tmp_path))],
            memory_planner=passes.MemoryPlanner.DSA_RP,
            enable_buffer_ir=False,
        ):
            pm = PassManager.get_strategy(OptimizationStrategy.Default)
            pipeline = passes.PassPipeline()
            for transform in pm.passes[: pm.pass_names.index("AllocateMemoryAddr") + 1]:
                pipeline.add_pass(transform)
            after = pipeline.run(Before)

        ranges: list[tuple[int, int]] = []

        class RightRanges(ir.IRVisitor):
            def visit_assign_stmt(self, stmt):  # type: ignore[override]
                tile = stmt.var.type
                if isinstance(tile, ir.TileType) and tile.memory_space == pl.Mem.Right:
                    assert tile.memref is not None
                    offset = tile.memref.byte_offset_
                    assert isinstance(offset, ir.ConstInt)
                    ranges.append((offset.value, tile.memref.size_))
                super().visit_assign_stmt(stmt)

        kernel = after.get_function("kernel")
        assert kernel is not None
        # Clones can have repeated name hints, including the tail. Count each
        # assignment and identify the two groups by their operand sizes.
        RightRanges().visit_stmt(kernel.body)
        ra = [offset for offset, size in ranges if size == 49152]
        rb = [offset for offset, size in ranges if size == 16384]
        assert len(ra) == len(rb) == 2, ranges
        assert len(set(ra)) == 1
        assert abs(rb[0] - rb[1]) >= 16384
        text = (tmp_path / "perf_hints.log").read_text()
        assert text.count("PH-DSA-001") == 1
        assert "in Right. 1 of 2 relaxed pair(s) reuse physical storage (2 eligible" in text
        assert "relaxed pipeline groups 0, 1)." in text

    @staticmethod
    def _three_stage_matmuls() -> ir.Program:
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a0: pl.Tensor[[16, 128], pl.BF16],
                b0: pl.Tensor[[128, 128], pl.BF16],
                a1: pl.Tensor[[16, 128], pl.BF16],
                b1: pl.Tensor[[128, 128], pl.BF16],
                a2: pl.Tensor[[16, 128], pl.BF16],
                b2: pl.Tensor[[128, 128], pl.BF16],
                out0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
                out1: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
                out2: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> tuple[
                pl.Tensor[[16, 128], pl.FP32], pl.Tensor[[16, 128], pl.FP32], pl.Tensor[[16, 128], pl.FP32]
            ]:
                a0m: pl.Tile[[16, 128], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    a0, [0, 0], [16, 128], target_memory=pl.Mem.Mat
                )
                b0m: pl.Tile[[128, 128], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    b0, [0, 0], [128, 128], target_memory=pl.Mem.Mat
                )
                l0: pl.Tile[[16, 128], pl.BF16, pl.Mem.Left] = pl.tile.move(a0m, target_memory=pl.Mem.Left)
                r0: pl.Tile[[128, 128], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    b0m, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "0:0"}
                )
                m0: pl.Tile[[16, 128], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(l0, r0)
                out0 = pl.store(m0, [0, 0], out0)
                a1m: pl.Tile[[16, 128], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    a1, [0, 0], [16, 128], target_memory=pl.Mem.Mat
                )
                b1m: pl.Tile[[128, 128], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    b1, [0, 0], [128, 128], target_memory=pl.Mem.Mat
                )
                l1: pl.Tile[[16, 128], pl.BF16, pl.Mem.Left] = pl.tile.move(a1m, target_memory=pl.Mem.Left)
                r1: pl.Tile[[128, 128], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    b1m, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "0:1"}
                )
                m1: pl.Tile[[16, 128], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(l1, r1)
                out1 = pl.store(m1, [0, 0], out1)
                a2m: pl.Tile[[16, 128], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    a2, [0, 0], [16, 128], target_memory=pl.Mem.Mat
                )
                b2m: pl.Tile[[128, 128], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    b2, [0, 0], [128, 128], target_memory=pl.Mem.Mat
                )
                l2: pl.Tile[[16, 128], pl.BF16, pl.Mem.Left] = pl.tile.move(a2m, target_memory=pl.Mem.Left)
                r2: pl.Tile[[128, 128], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    b2m, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "0:2"}
                )
                m2: pl.Tile[[16, 128], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(l2, r2)
                out2 = pl.store(m2, [0, 0], out2)
                return out0, out1, out2

        return Before

    def test_finds_max_affordable_double_buffer_depth(self):
        """Three 32 KiB stages fit in two slots by sharing the first and last."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        After = passes.memory_reuse()(passes.init_mem_ref()(self._three_stage_matmuls()))
        bases = self._collect_bases(After, ("r0", "r1", "r2"))
        distinct = {b.name_hint for b in bases.values()}
        assert len(distinct) == 2, (
            f"depth-aware gate must keep the max-affordable depth-2 (2 buffers), got {len(distinct)}: {distinct}"
        )
        assert bases["r0"] is bases["r2"], "stages 0 and 2 (0 mod 2 == 2 mod 2) must share a ping-pong buffer"
        assert bases["r0"] is not bases["r1"], "stages 0 and 1 must occupy different ping-pong buffers"

    @pytest.mark.parametrize("nested", [False, True])
    def test_dsa_rp_releases_each_pair_once_for_nested_groups(self, tmp_path, nested):
        """Three sparse stages yield three pairs even when two groups own the outer pair."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        memberships = ("9:7;4:1", "4:5", "4:200;9:2") if nested else ("4:1", "4:5", "4:200")
        Before = self._retag_stage_ordinals(self._three_stage_matmuls(), memberships)

        with passes.PassContext(
            [passes.ReportInstrument(str(tmp_path))],
            memory_planner=passes.MemoryPlanner.DSA_RP,
            enable_buffer_ir=False,
        ):
            after = passes.allocate_memory_addr()(passes.init_mem_ref()(Before))

        offsets = self._collect_offsets(after, ("r0", "r1", "r2"))
        # Two 32 KiB slots fit. Exactly one pair must overlap regardless of
        # which stages share a slot or how many groups own that pair.
        first, second, third = sorted(offsets.values())
        assert third - first == 32768
        assert second in (first, third)
        text = (tmp_path / "perf_hints.log").read_text()
        assert text.count("PH-DSA-001") == 1
        assert "in Right. 1 of 3 relaxed pair(s) reuse physical storage (3 eligible" in text
        assert f"relaxed pipeline groups {'4, 9' if nested else '4'})." in text

    @pytest.mark.parametrize("mandatory", [False, True])
    def test_dsa_rp_pipeline_fallback_and_mandatory_conflict(self, tmp_path, mandatory):
        """All four 48 KiB pairs need to share storage. A co-live pair is never released."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        source = [
            "@pl.program",
            "class Before:",
            "    @pl.function(type=pl.FunctionType.InCore)",
            "    def kernel(self, x: pl.Tensor[[16, 128], pl.BF16], b: pl.Tensor[[1024, 192], pl.BF16],",
            "               out: pl.Out[pl.Tensor[[128, 192], pl.FP32]]) -> pl.Tensor[[128, 192], pl.FP32]:",
            "        xm = pl.tile.load(x, [0, 0], [16, 128], target_memory=pl.Mem.Mat)",
            "        left = pl.tile.move(xm, target_memory=pl.Mem.Left)",
        ]
        for group in range(4):
            stores = []
            for stage in range(2):
                index = 2 * group + stage
                source.extend(
                    [
                        f"        bm{index} = pl.tile.load(b, [{index * 128}, 0], [128, 192], "
                        "target_memory=pl.Mem.Mat)",
                        f"        r{index} = pl.tile.move(bm{index}, target_memory=pl.Mem.Right, "
                        f'attrs={{"pipeline_membership": "{group}:{stage}"}})',
                    ]
                )
                stores.extend(
                    [
                        f"        acc{index} = pl.tile.matmul(left, r{index})",
                        f"        out = pl.store(acc{index}, [{index * 16}, 0], out)",
                    ]
                )
                # Only group zero keeps both Right values live at once.
                if not mandatory or group != 0:
                    source.extend(stores)
                    stores.clear()
            source.extend(stores)
        source.append("        return out")

        with passes.PassContext(
            [passes.ReportInstrument(str(tmp_path))],
            memory_planner=passes.MemoryPlanner.DSA_RP,
            enable_buffer_ir=False,
        ):
            before = passes.init_mem_ref()(pl.parse_program("\n".join(source)))
            if mandatory:
                with pytest.raises(ValueError, match=r"within the Right capacity.*mutually disjoint buffers"):
                    passes.allocate_memory_addr()(before)
                return
            after = passes.allocate_memory_addr()(before)

        offsets = self._collect_offsets(after, tuple(f"r{i}" for i in range(8)))
        assert all(offsets[f"r{i}"] == offsets[f"r{i + 1}"] for i in range(0, 8, 2))
        text = (tmp_path / "perf_hints.log").read_text()
        assert "4 of 4 relaxed pair(s) reuse physical storage (4 eligible" in text
        assert "relaxed pipeline groups 0, 1, 2, 3)." in text

    def test_merges_same_stage_operands(self):
        """Within-stage coalescing (the other half of the §5 tie-break): two operands
        tagged the SAME (group, stage) map to the same ping-pong residue, so they merge
        — only *cross-stage* operands are kept apart."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a0: pl.Tensor[[32, 32], pl.BF16],
                b0: pl.Tensor[[32, 32], pl.BF16],
                a1: pl.Tensor[[32, 32], pl.BF16],
                b1: pl.Tensor[[32, 32], pl.BF16],
                out0: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
                out1: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> tuple[pl.Tensor[[32, 32], pl.FP32], pl.Tensor[[32, 32], pl.FP32]]:
                a0m: pl.Tile[[32, 32], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    a0, [0, 0], [32, 32], target_memory=pl.Mem.Mat
                )
                b0m: pl.Tile[[32, 32], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    b0, [0, 0], [32, 32], target_memory=pl.Mem.Mat
                )
                l0: pl.Tile[[32, 32], pl.BF16, pl.Mem.Left] = pl.tile.move(a0m, target_memory=pl.Mem.Left)
                r0: pl.Tile[[32, 32], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    b0m, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "0:0"}
                )
                m0: pl.Tile[[32, 32], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(l0, r0)
                out0 = pl.store(m0, [0, 0], out0)
                a1m: pl.Tile[[32, 32], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    a1, [0, 0], [32, 32], target_memory=pl.Mem.Mat
                )
                b1m: pl.Tile[[32, 32], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    b1, [0, 0], [32, 32], target_memory=pl.Mem.Mat
                )
                l1: pl.Tile[[32, 32], pl.BF16, pl.Mem.Left] = pl.tile.move(a1m, target_memory=pl.Mem.Left)
                r1: pl.Tile[[32, 32], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    b1m, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "0:0"}
                )
                m1: pl.Tile[[32, 32], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(l1, r1)
                out1 = pl.store(m1, [0, 0], out1)
                return out0, out1

        After = passes.memory_reuse()(passes.init_mem_ref()(Before))
        bases = self._collect_bases(After, ("r0", "r1"))
        assert bases["r0"] is bases["r1"], "same-stage operands must share a buffer"

    def test_separates_sparse_stage_ids(self):
        """Sparse stage IDs: stages {0, 2} are two distinct stages, so with k=2 they
        must stay separate. The fix compares the dense stage *ordinal* (0, 1) mod k,
        not the raw stage value — raw `2 mod 2 == 0 mod 2` would wrongly merge them."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a0: pl.Tensor[[32, 32], pl.BF16],
                b0: pl.Tensor[[32, 32], pl.BF16],
                a1: pl.Tensor[[32, 32], pl.BF16],
                b1: pl.Tensor[[32, 32], pl.BF16],
                out0: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
                out1: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> tuple[pl.Tensor[[32, 32], pl.FP32], pl.Tensor[[32, 32], pl.FP32]]:
                a0m: pl.Tile[[32, 32], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    a0, [0, 0], [32, 32], target_memory=pl.Mem.Mat
                )
                b0m: pl.Tile[[32, 32], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    b0, [0, 0], [32, 32], target_memory=pl.Mem.Mat
                )
                l0: pl.Tile[[32, 32], pl.BF16, pl.Mem.Left] = pl.tile.move(a0m, target_memory=pl.Mem.Left)
                r0: pl.Tile[[32, 32], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    b0m, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "0:0"}
                )
                m0: pl.Tile[[32, 32], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(l0, r0)
                out0 = pl.store(m0, [0, 0], out0)
                a1m: pl.Tile[[32, 32], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    a1, [0, 0], [32, 32], target_memory=pl.Mem.Mat
                )
                b1m: pl.Tile[[32, 32], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    b1, [0, 0], [32, 32], target_memory=pl.Mem.Mat
                )
                l1: pl.Tile[[32, 32], pl.BF16, pl.Mem.Left] = pl.tile.move(a1m, target_memory=pl.Mem.Left)
                r1: pl.Tile[[32, 32], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    b1m, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "0:2"}
                )
                m1: pl.Tile[[32, 32], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(l1, r1)
                out1 = pl.store(m1, [0, 0], out1)
                return out0, out1

        After = passes.memory_reuse()(passes.init_mem_ref()(Before))
        bases = self._collect_bases(After, ("r0", "r1"))
        assert bases["r0"] is not bases["r1"], (
            "sparse stages {0,2} are distinct; dense-ordinal mod k must keep them apart"
        )

    def test_sheds_depth_when_coresident_tile_would_overflow(self, tmp_path):
        """Whole-space footprint safety with the *exact* SpaceFootprint: two 32 KB
        pipeline operands fill L0b at depth 2 (64 KB) on their own; a **co-live**
        non-pipeline Right tile ``np0`` (defined before stage 0, used after stage 1)
        cannot reuse either pipeline buffer, so it adds real capacity and the space
        overflows. The gate sheds the pipeline group's depth (2 -> 1) so the two
        operands merge, and AllocateMemoryAddr completes without overflow.

        Note ``np0`` must be *co-live*: a disjoint-lifetime non-pipeline tile would
        reuse a pipeline buffer for free (the exact footprint sees this), so the
        operands would correctly stay separated — the old conservative Sum(size)
        estimate over-counted a disjoint tile as its own buffer."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a0: pl.Tensor[[16, 128], pl.BF16],
                b0: pl.Tensor[[128, 128], pl.BF16],
                a1: pl.Tensor[[16, 128], pl.BF16],
                b1: pl.Tensor[[128, 128], pl.BF16],
                a2: pl.Tensor[[16, 128], pl.BF16],
                b2: pl.Tensor[[128, 128], pl.BF16],
                out0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
                out1: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
                out2: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> tuple[
                pl.Tensor[[16, 128], pl.FP32], pl.Tensor[[16, 128], pl.FP32], pl.Tensor[[16, 128], pl.FP32]
            ]:
                # np0 sourced + defined at the top and consumed last, so it is live
                # across both pipeline stages — a genuine co-resident that cannot reuse.
                a2m: pl.Tile[[16, 128], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    a2, [0, 0], [16, 128], target_memory=pl.Mem.Mat
                )
                b2m: pl.Tile[[128, 128], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    b2, [0, 0], [128, 128], target_memory=pl.Mem.Mat
                )
                l2: pl.Tile[[16, 128], pl.BF16, pl.Mem.Left] = pl.tile.move(a2m, target_memory=pl.Mem.Left)
                np0: pl.Tile[[128, 128], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    b2m, target_memory=pl.Mem.Right
                )
                a0m: pl.Tile[[16, 128], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    a0, [0, 0], [16, 128], target_memory=pl.Mem.Mat
                )
                b0m: pl.Tile[[128, 128], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    b0, [0, 0], [128, 128], target_memory=pl.Mem.Mat
                )
                l0: pl.Tile[[16, 128], pl.BF16, pl.Mem.Left] = pl.tile.move(a0m, target_memory=pl.Mem.Left)
                r0: pl.Tile[[128, 128], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    b0m, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "0:0"}
                )
                m0: pl.Tile[[16, 128], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(l0, r0)
                out0 = pl.store(m0, [0, 0], out0)
                a1m: pl.Tile[[16, 128], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    a1, [0, 0], [16, 128], target_memory=pl.Mem.Mat
                )
                b1m: pl.Tile[[128, 128], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    b1, [0, 0], [128, 128], target_memory=pl.Mem.Mat
                )
                l1: pl.Tile[[16, 128], pl.BF16, pl.Mem.Left] = pl.tile.move(a1m, target_memory=pl.Mem.Left)
                r1: pl.Tile[[128, 128], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    b1m, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "0:1"}
                )
                m1: pl.Tile[[16, 128], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(l1, r1)
                out1 = pl.store(m1, [0, 0], out1)
                m2: pl.Tile[[16, 128], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(l2, np0)
                out2 = pl.store(m2, [0, 0], out2)
                return out0, out1, out2

        with passes.PassContext([passes.ReportInstrument(str(tmp_path))], enable_buffer_ir=False):
            after_reuse = passes.memory_reuse()(passes.init_mem_ref()(Before))
        bases = self._collect_bases(after_reuse, ("r0", "r1"))
        assert bases["r0"] is bases["r1"], "co-resident non-pipeline tile must force fallback to merge"
        # The merged allocation fits; AllocateMemoryAddr must complete without overflow.
        allocated = passes.allocate_memory_addr()(after_reuse)
        assert allocated.get_function("kernel") is not None
        # This shed is *space-pressure*, not slot-bound: each 32 KB operand fits depth 2 in the 64 KB L0b on
        # its own — the co-live np tile is what overflows. The hint must therefore blame the co-residents and
        # NOT hand out the misleading per-slot byte threshold (the tile already satisfies slot <= cap/depth).
        text = (tmp_path / "perf_hints.log").read_text()
        assert "PH-MR-001" in text, f"a co-live shed must still emit the capacity hint, got: {text!r}"
        assert "over-subscribe the space" in text, (
            f"a space-pressure shed must point at co-residents, got: {text!r}"
        )
        assert "shrink the per-stage tile" not in text, (
            f"the per-slot byte threshold is misleading when the operand fits alone, got: {text!r}"
        )

    def test_is_deterministic(self):
        """Same IR in => identical buffer assignment out (the direct depth-cap is
        order-free — no ratio-greedy merge ordering to diverge)."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        Before = self._two_stage_matmuls()
        first = self._collect_bases(passes.memory_reuse()(passes.init_mem_ref()(Before)), ("r0", "r1"))
        second = self._collect_bases(passes.memory_reuse()(passes.init_mem_ref()(Before)), ("r0", "r1"))
        assert (first["r0"] is first["r1"]) == (second["r0"] is second["r1"])
        assert {b.name_hint for b in first.values()} == {b.name_hint for b in second.values()}

    def test_composes_with_matmul_acc_carry(self):
        """Carry composition (#1352; see the loop-carry re-alignment in
        docs/en/dev/passes/35-memory_reuse.md): the gate only ever *adds* separation and
        excludes loop carries from the packer, so capacity-gated reuse must not disturb a
        matmul_acc accumulator chain. These operands carry no pipeline_membership tags,
        so they never trip the gated residue constraint and behave like legacy. The pass
        + allocation must complete cleanly. (Note: this exercises the *untagged* bypass,
        NOT the shed-loop `force_legacy` fallback branch, which needs a tagged,
        capacity-overflowing space to fire.)"""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                input_a: pl.Tensor[[32, 32], pl.FP16],
                input_b: pl.Tensor[[32, 32], pl.FP16],
                output: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                tile_a_l1: pl.Tile[[32, 32], pl.FP16, pl.MemorySpace.Mat] = pl.load(
                    input_a, [0, 0], [32, 32], target_memory=pl.MemorySpace.Mat
                )
                tile_b_l1: pl.Tile[[32, 32], pl.FP16, pl.MemorySpace.Mat] = pl.load(
                    input_b, [0, 0], [32, 32], target_memory=pl.MemorySpace.Mat
                )
                tile_a_l0a: pl.Tile[[32, 32], pl.FP16, pl.MemorySpace.Left] = pl.move(
                    tile_a_l1, target_memory=pl.MemorySpace.Left
                )
                tile_b_l0b: pl.Tile[[32, 32], pl.FP16, pl.MemorySpace.Right] = pl.move(
                    tile_b_l1, target_memory=pl.MemorySpace.Right
                )
                init_acc: pl.Tile[[32, 32], pl.FP32, pl.MemorySpace.Acc] = pl.matmul(tile_a_l0a, tile_b_l0b)
                for _k, (acc,) in pl.range(0, 4, init_values=(init_acc,)):
                    acc_next: pl.Tile[[32, 32], pl.FP32, pl.MemorySpace.Acc] = pl.matmul_acc(
                        acc, tile_a_l0a, tile_b_l0b
                    )
                    loop_out = pl.yield_(acc_next)
                result: pl.Tensor[[32, 32], pl.FP32] = pl.store(loop_out, [0, 0], output)
                return result

        after = passes.memory_reuse()(passes.init_mem_ref()(Before))
        allocated = passes.allocate_memory_addr()(after)
        assert allocated.get_function("main") is not None, (
            "capacity-gated reuse must compose cleanly with an untagged matmul_acc carry chain"
        )

    def test_real_pipeline_membership_tags_reach_the_gate(self):
        """End-to-end tag flow on a REAL same-core ``pl.pipeline``: AutoTileMatmulL0
        turns a full-K matmul into ``pl.pipeline(stage=2)``, LowerPipelineLoops stamps
        real ``pipeline_membership`` tags, and they must reach MemoryReuse — verified
        by running the actual Default pipeline (truncated at MemoryReuse), not by
        hand-stamping tags.

        Note: same-core stage clones are *co-live*, so they are already double-buffered
        (OFF and ON both keep 2). The fa 8->1 *collapse* is cross-core-skew-specific —
        SkewCrossCorePipeline leaves the operands disjoint in each core's local order,
        which is what the legacy gate over-merges — and is modeled by the hand-tagged
        tests above. This guards the real tag production/consumption flow and that the
        gate yields a valid <=L0b allocation on a real pipeline."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 2048], pl.BF16],
                rhs: pl.Tensor[[2048, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[16, 2048], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 2048], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[2048, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [2048, 64], target_memory=pl.Mem.Mat
                )
                c: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lhs_mat, rhs_mat)
                out = pl.store(c, [0, 0], out)
                return out

        def pm_upto(upto: str) -> PassManager:
            pm = PassManager.get_strategy(OptimizationStrategy.Default)
            idx = pm.pass_names.index(upto)
            pipe = passes.PassPipeline()
            for p in pm.passes[: idx + 1]:
                pipe.add_pass(p)
            pm._pipeline = pipe
            return pm

        # Real LowerPipelineLoops tags reach MemoryReuse's input (they are stripped in
        # MemoryReuse's own output, so assert on the pre-pass IR).
        before_reuse = ir.python_print(pm_upto("InitMemRef").run_passes(Prog))
        assert '"pipeline_membership"' in before_reuse, "LowerPipelineLoops tags must reach MemoryReuse"
        assert "Mem.Right" in before_reuse, "expected pipelined Right operands in the lowered IR"

        # The gate runs on the real tags and yields a valid ≤ L0b allocation (no overflow).
        after_reuse = pm_upto("MemoryReuse").run_passes(Prog)
        allocated = passes.allocate_memory_addr()(after_reuse)
        assert allocated.get_function("kernel") is not None

    def test_stage4_uses_balanced_modulo_coloring(self):
        """Stage-4 group, room for 2 buffers (F = min(4, 64/32) = 2): the surviving
        coloring must be the balanced modulo-2 residues {0,2},{1,3} — every adjacent
        clone pair in different buffers — not a def-order adjacent collapse. This is the
        adjacency guarantee at depth > 2 that a distance-blind shed would break; it is
        why mod F is kept rather than recovered from a scalar ShedScore."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[16, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                # One Left / one Mat load reused; the four stage clones r0..r3 are distinct
                # disjoint-lifetime moves (each its own buffer candidate), tagged 0:0..0:3.
                am: pl.Tile[[16, 128], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    a, [0, 0], [16, 128], target_memory=pl.Mem.Mat
                )
                bm: pl.Tile[[128, 128], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    b, [0, 0], [128, 128], target_memory=pl.Mem.Mat
                )
                lt: pl.Tile[[16, 128], pl.BF16, pl.Mem.Left] = pl.tile.move(am, target_memory=pl.Mem.Left)
                r0: pl.Tile[[128, 128], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    bm, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "0:0"}
                )
                m0: pl.Tile[[16, 128], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lt, r0)
                out = pl.store(m0, [0, 0], out)
                r1: pl.Tile[[128, 128], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    bm, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "0:1"}
                )
                m1: pl.Tile[[16, 128], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lt, r1)
                out = pl.store(m1, [0, 0], out)
                r2: pl.Tile[[128, 128], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    bm, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "0:2"}
                )
                m2: pl.Tile[[16, 128], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lt, r2)
                out = pl.store(m2, [0, 0], out)
                r3: pl.Tile[[128, 128], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    bm, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "0:3"}
                )
                m3: pl.Tile[[16, 128], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lt, r3)
                out = pl.store(m3, [0, 0], out)
                return out

        # Empty-instruments context suppresses the autouse SSA verification: this kernel
        # intentionally reassigns `out` per stage (non-SSA input) to model the stage clones.
        with passes.PassContext([], enable_buffer_ir=False):
            after = passes.memory_reuse()(passes.init_mem_ref()(Before))
        bases = self._collect_bases(after, ("r0", "r1", "r2", "r3"))
        assert len({b.name_hint for b in bases.values()}) == 2, "exactly 2 ping-pong buffers at F=2"
        assert bases["r0"] is bases["r2"], "residue 0 = stages {0,2} share a buffer"
        assert bases["r1"] is bases["r3"], "residue 1 = stages {1,3} share a buffer"
        assert bases["r0"] is not bases["r1"], "adjacent stages 0,1 must be in different buffers"
        allocated = passes.allocate_memory_addr()(after)
        assert allocated.get_function("kernel") is not None

    def test_sequential_groups_time_share_without_false_shed(self):
        """Two *sequential* pipeline groups in L0b — group A (16 KB slots, stages 0:0/0:1)
        then group B (24 KB slots, 1:0/1:1). The naive per-group sum is 2·16 + 2·24 =
        80 KB > 64 KB, but the groups are disjoint in time, so the exact SpaceFootprint
        lets them **cross-merge diagonally** (A's operands reuse B's freed buffers) and
        both keep depth 2 in just 2 physical buffers (48 KB). No false shed — this is the
        co-resident/whole-space accuracy that the old Sum(size) estimate lacked. (The shed
        loop itself is exercised by the co-resident test, where a co-live tile forces it.)"""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                la: pl.Tensor[[16, 128], pl.BF16],
                ba0: pl.Tensor[[128, 64], pl.BF16],
                ba1: pl.Tensor[[128, 64], pl.BF16],
                bb0: pl.Tensor[[128, 96], pl.BF16],
                bb1: pl.Tensor[[128, 96], pl.BF16],
                outa0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
                outa1: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
                outb0: pl.Out[pl.Tensor[[16, 96], pl.FP32]],
                outb1: pl.Out[pl.Tensor[[16, 96], pl.FP32]],
            ) -> tuple[
                pl.Tensor[[16, 64], pl.FP32],
                pl.Tensor[[16, 64], pl.FP32],
                pl.Tensor[[16, 96], pl.FP32],
                pl.Tensor[[16, 96], pl.FP32],
            ]:
                lam: pl.Tile[[16, 128], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    la, [0, 0], [16, 128], target_memory=pl.Mem.Mat
                )
                lt: pl.Tile[[16, 128], pl.BF16, pl.Mem.Left] = pl.tile.move(lam, target_memory=pl.Mem.Left)
                # group A (16 KB Right slots), stages 0:0 / 0:1
                ba0m: pl.Tile[[128, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    ba0, [0, 0], [128, 64], target_memory=pl.Mem.Mat
                )
                ra0: pl.Tile[[128, 64], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    ba0m, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "0:0"}
                )
                ma0: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lt, ra0)
                outa0 = pl.store(ma0, [0, 0], outa0)
                ba1m: pl.Tile[[128, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    ba1, [0, 0], [128, 64], target_memory=pl.Mem.Mat
                )
                ra1: pl.Tile[[128, 64], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    ba1m, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "0:1"}
                )
                ma1: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lt, ra1)
                outa1 = pl.store(ma1, [0, 0], outa1)
                # group B (24 KB Right slots), stages 1:0 / 1:1
                bb0m: pl.Tile[[128, 96], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    bb0, [0, 0], [128, 96], target_memory=pl.Mem.Mat
                )
                rb0: pl.Tile[[128, 96], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    bb0m, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "1:0"}
                )
                mb0: pl.Tile[[16, 96], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lt, rb0)
                outb0 = pl.store(mb0, [0, 0], outb0)
                bb1m: pl.Tile[[128, 96], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    bb1, [0, 0], [128, 96], target_memory=pl.Mem.Mat
                )
                rb1: pl.Tile[[128, 96], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    bb1m, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "1:1"}
                )
                mb1: pl.Tile[[16, 96], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lt, rb1)
                outb1 = pl.store(mb1, [0, 0], outb1)
                return outa0, outa1, outb0, outb1

        after = passes.memory_reuse()(passes.init_mem_ref()(Before))
        bases = self._collect_bases(after, ("ra0", "ra1", "rb0", "rb1"))
        assert bases["ra0"] is not bases["ra1"], "group A keeps depth 2 — its operands stay separate"
        assert bases["rb0"] is not bases["rb1"], "group B keeps depth 2 — its operands stay separate"
        assert len({b.name_hint for b in bases.values()}) == 2, "both groups fit in 2 buffers by time-sharing"
        allocated = passes.allocate_memory_addr()(after)
        assert allocated.get_function("kernel") is not None

    def test_reserved_region_reduces_available_capacity(self):
        """The fit check begins free allocation at reserved_start — the top of any
        system.reserve_buffer region — matching AllocateMemoryAddr. Two 48 KB Vec
        pipeline operands fit at depth 2 (96 KB) on their own, but a 128 KB reserved
        buffer leaves too little Vec room, so the gate sheds them to a shared buffer.
        Without the reserve they stay separate: the only difference is the
        reserved_start accounting. (reserve_buffer lives in Vec for InCore functions;
        L0 — the #1475 L0b target — has no reserve region, so it is unaffected.)"""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        @pl.program
        class WithReserve:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x0: pl.Tensor[[128, 96], pl.FP32],
                x1: pl.Tensor[[128, 96], pl.FP32],
                out0: pl.Out[pl.Tensor[[128, 96], pl.FP32]],
                out1: pl.Out[pl.Tensor[[128, 96], pl.FP32]],
            ) -> tuple[pl.Tensor[[128, 96], pl.FP32], pl.Tensor[[128, 96], pl.FP32]]:
                pl.reserve_buffer(name="scratch", size=131072)
                r0: pl.Tile[[128, 96], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x0, [0, 0], [128, 96], target_memory=pl.Mem.Vec, attrs={"pipeline_membership": "0:0"}
                )
                s0: pl.Tile[[128, 96], pl.FP32, pl.Mem.Vec] = pl.tile.add(r0, r0)
                out0 = pl.store(s0, [0, 0], out0)
                r1: pl.Tile[[128, 96], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x1, [0, 0], [128, 96], target_memory=pl.Mem.Vec, attrs={"pipeline_membership": "0:1"}
                )
                s1: pl.Tile[[128, 96], pl.FP32, pl.Mem.Vec] = pl.tile.add(r1, r1)
                out1 = pl.store(s1, [0, 0], out1)
                return out0, out1

        @pl.program
        class NoReserve:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x0: pl.Tensor[[128, 96], pl.FP32],
                x1: pl.Tensor[[128, 96], pl.FP32],
                out0: pl.Out[pl.Tensor[[128, 96], pl.FP32]],
                out1: pl.Out[pl.Tensor[[128, 96], pl.FP32]],
            ) -> tuple[pl.Tensor[[128, 96], pl.FP32], pl.Tensor[[128, 96], pl.FP32]]:
                r0: pl.Tile[[128, 96], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x0, [0, 0], [128, 96], target_memory=pl.Mem.Vec, attrs={"pipeline_membership": "0:0"}
                )
                s0: pl.Tile[[128, 96], pl.FP32, pl.Mem.Vec] = pl.tile.add(r0, r0)
                out0 = pl.store(s0, [0, 0], out0)
                r1: pl.Tile[[128, 96], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x1, [0, 0], [128, 96], target_memory=pl.Mem.Vec, attrs={"pipeline_membership": "0:1"}
                )
                s1: pl.Tile[[128, 96], pl.FP32, pl.Mem.Vec] = pl.tile.add(r1, r1)
                out1 = pl.store(s1, [0, 0], out1)
                return out0, out1

        no_r = self._collect_bases(passes.memory_reuse()(passes.init_mem_ref()(NoReserve)), ("r0", "r1"))
        with_r = self._collect_bases(passes.memory_reuse()(passes.init_mem_ref()(WithReserve)), ("r0", "r1"))
        assert no_r["r0"] is not no_r["r1"], "without the reserve, 96 KB of Vec operands fit at depth 2"
        assert with_r["r0"] is with_r["r1"], "the 128 KB reserve reduces free Vec room, forcing the merge"

    def test_multi_group_shed_prefers_largest_slot(self):
        """The hardcoded ``max_relief`` shed policy: when a space overflows and *two*
        pipeline groups can each give up double-buffering, shed the **larger-slot**
        group first (freeing the most bytes per level ⇒ fewest levels lost).

        Two sheddable groups alone cannot force this — being lifetime-disjoint within a
        group is precisely what lets them *diagonal cross-merge* and time-share, so they
        never overflow (see ``test_on_sequential_groups_time_share_without_false_shed``;
        this is provable, not incidental: a group sheddable enough to merge its own
        stages always has a stage disjoint from the other group's, so a diagonal merge
        exists). The selection only becomes reachable with a **co-live non-pipeline
        blocker** that adds fixed pressure on top of the time-shared groups.

        Here group A (24 KB slots, ``0:0``/``0:1``) and B (16 KB slots, ``1:0``/``1:1``)
        are sequential (so they diagonal-merge to 2×24 KB), and ``np0`` (24 KB) is live
        across both. Full: 24 (A/B shared) + 24 (A/B shared) + 24 (np0) = 72 KB > 64 KB
        L0b ⇒ shed. ``max_relief`` drops A (24 KB > 16 KB) to depth 1; the space then
        fits at exactly 64 KB with **B still double-buffered**. A min-relief / arrival
        policy would instead shed B first — which does *not* relieve enough (A's two
        24 KB buffers + np0 still overflow), so it would go on to shed A too and lose
        B's depth as well. So the assertion below discriminates ``max_relief`` from the
        alternatives, not merely "some group shed"."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                la: pl.Tensor[[16, 128], pl.BF16],
                bnp: pl.Tensor[[128, 96], pl.BF16],
                ba: pl.Tensor[[128, 96], pl.BF16],
                bb: pl.Tensor[[128, 64], pl.BF16],
                onp: pl.Out[pl.Tensor[[16, 96], pl.FP32]],
                oa: pl.Out[pl.Tensor[[16, 96], pl.FP32]],
                ob: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> tuple[
                pl.Tensor[[16, 96], pl.FP32], pl.Tensor[[16, 96], pl.FP32], pl.Tensor[[16, 64], pl.FP32]
            ]:
                lam: pl.Tile[[16, 128], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    la, [0, 0], [16, 128], target_memory=pl.Mem.Mat
                )
                lt: pl.Tile[[16, 128], pl.BF16, pl.Mem.Left] = pl.tile.move(lam, target_memory=pl.Mem.Left)
                # co-live blocker np0: defined at the top, consumed last — cannot reuse a pipeline buffer.
                bnpm: pl.Tile[[128, 96], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    bnp, [0, 0], [128, 96], target_memory=pl.Mem.Mat
                )
                np0: pl.Tile[[128, 96], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    bnpm, target_memory=pl.Mem.Right
                )
                # group A (24 KB Right slots), sequential stages 0:0 / 0:1 (both loads reuse `ba`)
                ba0m: pl.Tile[[128, 96], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    ba, [0, 0], [128, 96], target_memory=pl.Mem.Mat
                )
                ra0: pl.Tile[[128, 96], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    ba0m, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "0:0"}
                )
                ma0: pl.Tile[[16, 96], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lt, ra0)
                oa = pl.store(ma0, [0, 0], oa)
                ba1m: pl.Tile[[128, 96], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    ba, [0, 0], [128, 96], target_memory=pl.Mem.Mat
                )
                ra1: pl.Tile[[128, 96], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    ba1m, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "0:1"}
                )
                ma1: pl.Tile[[16, 96], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lt, ra1)
                oa = pl.store(ma1, [0, 0], oa)
                # group B (16 KB Right slots), sequential stages 1:0 / 1:1 (both loads reuse `bb`)
                bb0m: pl.Tile[[128, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    bb, [0, 0], [128, 64], target_memory=pl.Mem.Mat
                )
                rb0: pl.Tile[[128, 64], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    bb0m, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "1:0"}
                )
                mb0: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lt, rb0)
                ob = pl.store(mb0, [0, 0], ob)
                bb1m: pl.Tile[[128, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    bb, [0, 0], [128, 64], target_memory=pl.Mem.Mat
                )
                rb1: pl.Tile[[128, 64], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    bb1m, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "1:1"}
                )
                mb1: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lt, rb1)
                ob = pl.store(mb1, [0, 0], ob)
                mnp: pl.Tile[[16, 96], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lt, np0)
                onp = pl.store(mnp, [0, 0], onp)
                return onp, oa, ob

        # Empty-instruments context suppresses the autouse SSA verification: this kernel
        # intentionally reassigns `oa`/`ob` per stage (non-SSA input) to model the stage clones.
        with passes.PassContext([], enable_buffer_ir=False):
            after = passes.memory_reuse()(passes.init_mem_ref()(Before))
        bases = self._collect_bases(after, ("ra0", "ra1", "rb0", "rb1"))
        assert bases["ra0"] is bases["ra1"], "max_relief sheds the larger-slot group A to depth 1"
        assert bases["rb0"] is not bases["rb1"], "the smaller group B keeps its depth-2 double-buffering"
        # After the shed the space fits at exactly cap — AllocateMemoryAddr must complete.
        allocated = passes.allocate_memory_addr()(after)
        assert allocated.get_function("kernel") is not None

    def test_unknown_capacity_matches_legacy_not_merge_all(self):
        """Unknown capacity (`cap == 0` — here no backend configured) must fall through to the
        legacy predicate, **not** gate every group to F_g == 1. Gating to F_g == 1 would merge
        everything and silently drop the legacy non-L0 load-only separation (#1900's Mat/L1 fix),
        separating strictly *less* than legacy. With an unknown budget the capacity-gated path is a
        no-op equivalent to legacy, so "never worse than legacy" holds for separation, not only for
        overflow. Two cross-stage Vec (non-L0) *load* tiles must stay apart."""
        backend.reset_for_testing()  # deliberately NO backend → GetMemSize == 0 for every space

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x0: pl.Tensor[[128, 96], pl.FP32],
                x1: pl.Tensor[[128, 96], pl.FP32],
                o0: pl.Out[pl.Tensor[[128, 96], pl.FP32]],
                o1: pl.Out[pl.Tensor[[128, 96], pl.FP32]],
            ) -> tuple[pl.Tensor[[128, 96], pl.FP32], pl.Tensor[[128, 96], pl.FP32]]:
                r0: pl.Tile[[128, 96], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x0, [0, 0], [128, 96], target_memory=pl.Mem.Vec, attrs={"pipeline_membership": "0:0"}
                )
                s0: pl.Tile[[128, 96], pl.FP32, pl.Mem.Vec] = pl.tile.add(r0, r0)
                o0 = pl.store(s0, [0, 0], o0)
                r1: pl.Tile[[128, 96], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x1, [0, 0], [128, 96], target_memory=pl.Mem.Vec, attrs={"pipeline_membership": "0:1"}
                )
                s1: pl.Tile[[128, 96], pl.FP32, pl.Mem.Vec] = pl.tile.add(r1, r1)
                o1 = pl.store(s1, [0, 0], o1)
                return o0, o1

        bases = self._collect_bases(passes.memory_reuse()(passes.init_mem_ref()(Before)), ("r0", "r1"))
        assert bases["r0"] is not bases["r1"], (
            "unknown capacity must NOT merge the two cross-stage Vec load tiles (legacy fallthrough)"
        )

    def test_fallback_repacks_legacy_on_genuine_overflow(self, capfd):
        """The ``force_legacy`` shed-loop floor (§8.4): when a tagged space genuinely cannot fit
        at *any* depth, the shed exhausts (every group at F_g == 1) and the packer re-runs the
        legacy predicate + logs a diagnostic. One pipeline group, 4 co-live 20 KB stages (all four
        defined before any use ⇒ lifetimes overlap): 4×20 = 80 KB > 64 KB L0b, and co-liveness
        keeps ``can_share`` false at every depth, so the shed can never reduce the footprint and
        lands in ``force_legacy``. This is a genuine overflow legacy would also hit, so we don't
        assert allocation succeeds — we assert the branch's contract: the fallback re-runs exactly
        the legacy packing, which keeps the 4 co-live operands in distinct buffers."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                la: pl.Tensor[[16, 128], pl.BF16],
                b: pl.Tensor[[128, 80], pl.BF16],
                o0: pl.Out[pl.Tensor[[16, 80], pl.FP32]],
                o1: pl.Out[pl.Tensor[[16, 80], pl.FP32]],
                o2: pl.Out[pl.Tensor[[16, 80], pl.FP32]],
                o3: pl.Out[pl.Tensor[[16, 80], pl.FP32]],
            ) -> tuple[
                pl.Tensor[[16, 80], pl.FP32],
                pl.Tensor[[16, 80], pl.FP32],
                pl.Tensor[[16, 80], pl.FP32],
                pl.Tensor[[16, 80], pl.FP32],
            ]:
                lam: pl.Tile[[16, 128], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    la, [0, 0], [16, 128], target_memory=pl.Mem.Mat
                )
                lt: pl.Tile[[16, 128], pl.BF16, pl.Mem.Left] = pl.tile.move(lam, target_memory=pl.Mem.Left)
                # all four stages of one group defined before any use → mutually co-live (20 KB each)
                b0m: pl.Tile[[128, 80], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    b, [0, 0], [128, 80], target_memory=pl.Mem.Mat
                )
                r0: pl.Tile[[128, 80], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    b0m, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "0:0"}
                )
                b1m: pl.Tile[[128, 80], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    b, [0, 0], [128, 80], target_memory=pl.Mem.Mat
                )
                r1: pl.Tile[[128, 80], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    b1m, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "0:1"}
                )
                b2m: pl.Tile[[128, 80], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    b, [0, 0], [128, 80], target_memory=pl.Mem.Mat
                )
                r2: pl.Tile[[128, 80], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    b2m, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "0:2"}
                )
                b3m: pl.Tile[[128, 80], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    b, [0, 0], [128, 80], target_memory=pl.Mem.Mat
                )
                r3: pl.Tile[[128, 80], pl.BF16, pl.Mem.Right] = pl.tile.move(
                    b3m, target_memory=pl.Mem.Right, attrs={"pipeline_membership": "0:3"}
                )
                m0: pl.Tile[[16, 80], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lt, r0)
                o0 = pl.store(m0, [0, 0], o0)
                m1: pl.Tile[[16, 80], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lt, r1)
                o1 = pl.store(m1, [0, 0], o1)
                m2: pl.Tile[[16, 80], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lt, r2)
                o2 = pl.store(m2, [0, 0], o2)
                m3: pl.Tile[[16, 80], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lt, r3)
                o3 = pl.store(m3, [0, 0], o3)
                return o0, o1, o2, o3

        names = ("r0", "r1", "r2", "r3")
        bases = self._collect_bases(passes.memory_reuse()(passes.init_mem_ref()(Before)), names)
        # co-live ⇒ the force_legacy floor reproduces the legacy packing, keeping all four separate.
        assert len({bases[n].name_hint for n in names}) == 4, (
            "force_legacy fallback must keep the 4 co-live operands in distinct buffers"
        )
        # The fallback is not silent: it emits a Warning through the unified diagnostic channel (stderr).
        err = capfd.readouterr().err
        assert "fell back to the legacy packing" in err, (
            f"force_legacy must warn through the diagnostic channel, got stderr: {err!r}"
        )

    def test_intrinsically_oversized_buffer_defers_to_allocator_without_reuse_warning(self, capfd):
        """One 128 KiB Right tile in a 64 KiB L0B is not a reuse failure.

        MemoryReuse still applies its legacy fallback so placement behavior is
        unchanged, but it must not suggest that packing or pipeline depth caused
        the failure. AllocateMemoryAddr remains the hard generic capacity gate;
        operation-specific passes may diagnose it earlier with more context.
        """
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[128, 256], pl.FP16],
                b: pl.Tensor[[256, 256], pl.FP16],
                out: pl.Out[pl.Tensor[[128, 256], pl.FP32]],
            ) -> pl.Tensor[[128, 256], pl.FP32]:
                a_mat = pl.tile.load(a, [0, 0], [128, 256], target_memory=pl.Mem.Mat)
                b_mat = pl.tile.load(b, [0, 0], [256, 256], target_memory=pl.Mem.Mat)
                a_left = pl.tile.extract(a_mat, 0, 0, [128, 256], target_memory=pl.Mem.Left)
                b_right = pl.tile.extract(b_mat, 0, 0, [256, 256], target_memory=pl.Mem.Right)
                acc = pl.tile.matmul(a_left, b_right)
                out = pl.tile.store(acc, [0, 0], out)
                return out

        after = passes.memory_reuse()(passes.init_mem_ref()(Before))
        err = capfd.readouterr().err
        assert "capacity-gated reuse could not fit memory space Right" not in err

        with pytest.raises(ValueError, match=r"Right buffer usage \(131072 bytes\).*\(65536 bytes\)"):
            passes.allocate_memory_addr()(after)


class TestAliasingOutputPropagation:
    """Every semantic alias follows the current input window after storage rewrites."""

    @pytest.mark.parametrize("buffer_ir", [False, True], ids=["legacy_storage", "buffer_ir"])
    def test_gather_view_chain_follows_reanchored_result(self, buffer_ir, pass_verification_instruments):
        """Repairing a DPS result must repair all following metadata views (#3027)."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                pool: pl.Tensor[[16, 32], pl.FP16, pl.MemRef("mem_pool", 0, 1024)],
                out: pl.Out[pl.Tensor[[8, 64], pl.FP16, pl.MemRef("mem_out", 0, 1024)]],
            ) -> pl.Tensor[[8, 64], pl.FP16]:
                current: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 1024)
                _stale: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 1024)
                seed: pl.Tile[[16, 32], pl.FP16, pl.MemRef(current, 0, 1024), pl.Mem.Mat] = pl.tile.load(
                    pool, [0, 0], [16, 32], target_memory=pl.Mem.Mat
                )
                gathered: pl.Tile[[16, 32], pl.FP16, pl.MemRef(_stale, 0, 1024), pl.Mem.Mat] = (
                    pl.tile.gather_row(seed, pool, [0, 0], [0, 0], [16, 32])
                )
                transposed: pl.Tile[[32, 16], pl.FP16, pl.MemRef(_stale, 0, 1024), pl.Mem.Mat] = (
                    pl.tile.transpose_view(gathered)
                )
                reshaped: pl.Tile[[8, 64], pl.FP16, pl.MemRef(_stale, 0, 1024), pl.Mem.Mat] = pl.tile.reshape(
                    transposed, [8, 64]
                )
                return pl.tile.store(reshaped, [0, 0], out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                pool: pl.Tensor[[16, 32], pl.FP16, pl.MemRef("mem_pool", 0, 1024)],
                out: pl.Out[pl.Tensor[[8, 64], pl.FP16, pl.MemRef("mem_out", 0, 1024)]],
            ) -> pl.Tensor[[8, 64], pl.FP16]:
                current: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 1024)
                _stale: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 1024)
                seed: pl.Tile[[16, 32], pl.FP16, pl.MemRef(current, 0, 1024), pl.Mem.Mat] = pl.tile.load(
                    pool, [0, 0], [16, 32], target_memory=pl.Mem.Mat
                )
                gathered: pl.Tile[[16, 32], pl.FP16, pl.MemRef(current, 0, 1024), pl.Mem.Mat] = (
                    pl.tile.gather_row(seed, pool, [0, 0], [0, 0], [16, 32])
                )
                transposed: pl.Tile[[32, 16], pl.FP16, pl.MemRef(current, 0, 1024), pl.Mem.Mat] = (
                    pl.tile.transpose_view(gathered)
                )
                reshaped: pl.Tile[[8, 64], pl.FP16, pl.MemRef(current, 0, 1024), pl.Mem.Mat] = (
                    pl.tile.reshape(transposed, [8, 64])
                )
                return pl.tile.store(reshaped, [0, 0], out)

        with passes.PassContext(pass_verification_instruments, enable_buffer_ir=buffer_ir):
            after = passes.materialize_semantic_aliases()(Before)
            # BufferIR also removes the now-unused stale allocation.
            expected = passes.materialize_semantic_aliases()(Expected) if buffer_ir else Expected
            ir.assert_structural_equal(without_call_memrefs(after), without_call_memrefs(expected))
            memrefs = _collect_named_tile_memrefs(after, {"seed", "gathered", "transposed", "reshaped"})
            for name, memref in memrefs.items():
                assert _same_base_address(memref, memrefs["seed"]), name
            # Re-derivation must be stable instead of accumulating old absolute offsets.
            ir.assert_structural_equal(passes.materialize_semantic_aliases()(after), after)

    def test_same_allocation_slice_uses_current_parent_offset_once(self):
        """A same-base DPS repair propagates its new offset through mixed alias kinds."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                inp: pl.Tensor[[8, 16], pl.FP32, pl.MemRef("mem_inp", 0, 512)],
                out: pl.Out[pl.Tensor[[32, 1], pl.INT16, pl.MemRef("mem_out", 0, 64)]],
            ) -> pl.Tensor[[32, 1], pl.INT16]:
                storage: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 1024)
                seed: pl.Tile[[8, 16], pl.FP32, pl.MemRef(storage, 512, 512), pl.Mem.Vec] = pl.tile.load(
                    inp, [0, 0], [8, 16], target_memory=pl.Mem.Vec
                )
                updated: pl.Tile[[8, 16], pl.FP32, pl.MemRef(storage, 0, 512), pl.Mem.Vec] = (
                    pl.tile.fillpad_inplace(seed)
                )
                row: pl.Tile[[1, 16], pl.FP32, pl.MemRef(storage, 192, 64), pl.Mem.Vec] = pl.tile.slice(
                    updated, [1, 16], [3, 0]
                )
                reshaped: pl.Tile[[16, 1], pl.FP32, pl.MemRef(storage, 192, 64), pl.Mem.Vec] = (
                    pl.tile.reshape(row, [16, 1])
                )
                reinterpreted: pl.Tile[[32, 1], pl.INT16, pl.MemRef(storage, 192, 64), pl.Mem.Vec] = (
                    pl.tile.reinterpret_view(reshaped, pl.INT16)
                )
                valid: pl.Tile[[32, 1], pl.INT16, pl.MemRef(storage, 192, 64), pl.Mem.Vec] = (
                    pl.tile.set_validshape(reinterpreted, 8, 1)
                )
                renamed: pl.Tile[[32, 1], pl.INT16, pl.MemRef(storage, 192, 64), pl.Mem.Vec] = valid
                return pl.tile.store(renamed, [0, 0], out)

        after = passes.materialize_semantic_aliases()(Before)
        memrefs = _collect_named_tile_memrefs(
            after, {"seed", "updated", "row", "reshaped", "reinterpreted", "valid", "renamed"}
        )
        for name, memref in memrefs.items():
            assert memref.base_ is memrefs["seed"].base_, f"{name} changed allocation"
            assert isinstance(memref.byte_offset_, ir.ConstInt)
            expected_offset, expected_size = (512, 512) if name in {"seed", "updated"} else (704, 64)
            assert (memref.byte_offset_.value, memref.size_) == (expected_offset, expected_size), name
        # Preserve the dtype and valid-shape metadata of each individual view.
        function = after.get_function("kernel")
        assert function is not None and isinstance(function.body, ir.SeqStmts)
        valid = next(
            stmt.var
            for stmt in function.body.stmts
            if isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint == "valid"
        )
        assert isinstance(valid.type, ir.TileType) and valid.type.dtype == DataType.INT16
        assert valid.type.tile_view is not None
        valid_shape = valid.type.tile_view.valid_shape
        assert len(valid_shape) == 2
        for dim, expected in zip(valid_shape, (8, 1)):
            assert isinstance(dim, ir.ConstInt) and dim.value == expected
        ir.assert_structural_equal(passes.materialize_semantic_aliases()(after), after)

    def test_loop_retarget_updates_view_when_only_parent_window_changes(self):
        """A reload retarget within one allocation still moves its off-chain slice."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                inp: pl.Tensor[[8, 16], pl.FP32, pl.MemRef("mem_inp", 0, 512)],
                row_out: pl.Out[pl.Tensor[[1, 16], pl.FP32, pl.MemRef("mem_row_out", 0, 64)]],
                out: pl.Out[pl.Tensor[[8, 16], pl.FP32, pl.MemRef("mem_out", 0, 512)]],
            ) -> pl.Tensor[[8, 16], pl.FP32]:
                storage: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 1024)
                seed: pl.Tile[[8, 16], pl.FP32, pl.MemRef(storage, 512, 512), pl.Mem.Vec] = pl.tile.load(
                    inp, [0, 0], [8, 16], target_memory=pl.Mem.Vec
                )
                for _i, (_carry,) in pl.range(2, init_values=(seed,)):
                    reloaded: pl.Tile[[8, 16], pl.FP32, pl.MemRef(storage, 0, 512), pl.Mem.Vec] = (
                        pl.tile.load(inp, [0, 0], [8, 16], target_memory=pl.Mem.Vec)
                    )
                    row: pl.Tile[[1, 16], pl.FP32, pl.MemRef(storage, 192, 64), pl.Mem.Vec] = pl.tile.slice(
                        reloaded, [1, 16], [3, 0]
                    )
                    _observed_row = pl.tile.store(row, [0, 0], row_out)
                    final: pl.Tile[[8, 16], pl.FP32, pl.MemRef(storage, 512, 512), pl.Mem.Vec] = pl.yield_(
                        reloaded
                    )
                return pl.tile.store(final, [0, 0], out)

        after = passes.materialize_semantic_aliases()(Before)
        memrefs = _collect_named_tile_memrefs(after, {"seed", "reloaded", "row"})
        # Prove the retarget happened without an allocation-identity change.
        assert _same_base_address(memrefs["seed"], memrefs["reloaded"])
        row = memrefs["row"]
        assert row.base_ is memrefs["seed"].base_
        assert isinstance(row.byte_offset_, ir.ConstInt) and row.byte_offset_.value == 704
        assert row.size_ == 64
        ir.assert_structural_equal(passes.materialize_semantic_aliases()(after), after)

    @pytest.mark.parametrize("runtime_slot", [False, True], ids=["constant_slot", "runtime_slot"])
    def test_slice_and_reshape_preserve_source_slot_identity(self, runtime_slot):
        """Both initialization and late repair retain slot identity on correct windows."""
        slots = pl.MemRef(slots=2)

        @pl.program
        class ConstantSlot:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                inp: pl.Tensor[[8, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                seed: pl.Tile[[8, 16], pl.FP32, slots[1], pl.Mem.Vec] = pl.tile.load(
                    inp, [0, 0], [8, 16], target_memory=pl.Mem.Vec
                )
                row = pl.tile.slice(seed, [1, 16], [3, 0])
                reshaped = pl.tile.reshape(row, [16, 1])
                return pl.tile.store(reshaped, [0, 0], out)

        @pl.program
        class RuntimeSlot:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                inp: pl.Tensor[[8, 16], pl.FP32],
                slot_index: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                seed: pl.Tile[[8, 16], pl.FP32, slots[slot_index], pl.Mem.Vec] = pl.tile.load(
                    inp, [0, 0], [8, 16], target_memory=pl.Mem.Vec
                )
                row = pl.tile.slice(seed, [1, 16], [3, 0])
                reshaped = pl.tile.reshape(row, [16, 1])
                return pl.tile.store(reshaped, [0, 0], out)

        initialized = passes.init_mem_ref()(RuntimeSlot if runtime_slot else ConstantSlot)
        function = initialized.get_function("kernel")
        assert function is not None and isinstance(function.body, ir.SeqStmts)
        index = function.params[1] if runtime_slot else ir.ConstInt(1, DataType.INDEX, function.span)
        initial_memrefs = _collect_named_tile_memrefs(initialized, {"seed", "row", "reshaped"})
        for name, memref in initial_memrefs.items():
            assert memref.slot_count_ == 2, f"InitMemRef lost the slot count on {name}"
            assert memref.slot_index_ is not None
            if runtime_slot:
                assert memref.slot_index_ is index
            else:
                assert isinstance(memref.slot_index_, ir.ConstInt) and memref.slot_index_.value == 1

        # Simulate a later type rebuild dropping only slots, without moving bytes.
        replacements: dict[int, ir.Var] = {}
        for stmt in function.body.stmts:
            if not isinstance(stmt, ir.AssignStmt) or stmt.var.name_hint not in {"row", "reshaped"}:
                continue
            old_type = stmt.var.type
            assert isinstance(old_type, ir.TileType) and old_type.memref is not None
            old_memref = old_type.memref
            incomplete = ir.MemRef(old_memref.base_, old_memref.byte_offset_, old_memref.size_, stmt.span)
            new_type = ir.TileType(
                old_type.shape, old_type.dtype, incomplete, old_type.tile_view, old_type.memory_space
            )
            replacements[stmt.var.unique_id] = ir.Var(stmt.var.name_hint, new_type, stmt.var.span)

        class _ForgetViewSlots(ir.IRMutator):
            def visit_var(self, op):
                return replacements.get(op.unique_id, op)

        drifted = _ForgetViewSlots().visit_program(initialized)
        drifted_memrefs = _collect_named_tile_memrefs(drifted, {"row", "reshaped"})
        for name, memref in drifted_memrefs.items():
            assert memref.slot_count_ == 1 and memref.slot_index_ is None
            assert _same_base_address(memref, initial_memrefs[name])
            assert memref.size_ == initial_memrefs[name].size_

        after = passes.materialize_semantic_aliases()(drifted)
        memrefs = _collect_named_tile_memrefs(after, {"seed", "row", "reshaped"})
        for name, memref in memrefs.items():
            assert memref.base_ is memrefs["seed"].base_
            assert memref.slot_count_ == 2, f"{name} lost the allocation's slot count"
            assert memref.slot_index_ is not None
            if runtime_slot:
                assert memref.slot_index_ is index
            else:
                assert isinstance(memref.slot_index_, ir.ConstInt) and memref.slot_index_.value == 1
            expected_offset: ir.Expr = ir.Mul(
                index, ir.ConstInt(512, DataType.INDEX, function.span), DataType.INDEX, function.span
            )
            if name != "seed":
                expected_offset = ir.Add(
                    expected_offset,
                    ir.ConstInt(192, DataType.INDEX, function.span),
                    DataType.INDEX,
                    function.span,
                )
            difference = Analyzer().simplify(
                ir.Sub(memref.byte_offset_, expected_offset, DataType.INDEX, function.span)
            )
            assert isinstance(difference, ir.ConstInt) and difference.value == 0, name
            assert memref.size_ == (512 if name == "seed" else 64)
        ir.assert_structural_equal(passes.materialize_semantic_aliases()(after), after)

    def test_data_moving_transpose_and_extract_keep_independent_buffers(self):
        """Repaired DPS inputs must not turn allocating consumers into aliases."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                inp: pl.Tensor[[8, 16], pl.FP32, pl.MemRef("mem_inp", 0, 512)],
                out: pl.Out[pl.Tensor[[16, 8], pl.FP32, pl.MemRef("mem_out", 0, 512)]],
                out_extract: pl.Out[pl.Tensor[[4, 16], pl.FP32, pl.MemRef("mem_out_extract", 0, 256)]],
            ) -> pl.Tensor[[16, 8], pl.FP32]:
                current: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 512)
                stale: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 512)
                transpose_storage: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 512)
                extract_storage: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 256)
                scratch_storage: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 512)
                seed: pl.Tile[[8, 16], pl.FP32, pl.MemRef(current, 0, 512), pl.Mem.Vec] = pl.tile.load(
                    inp, [0, 0], [8, 16], target_memory=pl.Mem.Vec
                )
                updated: pl.Tile[[8, 16], pl.FP32, pl.MemRef(stale, 0, 512), pl.Mem.Vec] = (
                    pl.tile.fillpad_inplace(seed)
                )
                scratch: pl.Tile[[8, 16], pl.FP32, pl.MemRef(scratch_storage, 0, 512), pl.Mem.Vec] = (
                    pl.tile.create([8, 16], pl.FP32, target_memory=pl.Mem.Vec)
                )
                transposed: pl.Tile[[16, 8], pl.FP32, pl.MemRef(transpose_storage, 0, 512), pl.Mem.Vec] = (
                    pl.tile.transpose(updated, 0, 1, scratch)
                )
                extracted: pl.Tile[[4, 16], pl.FP32, pl.MemRef(extract_storage, 0, 256), pl.Mem.Vec] = (
                    pl.tile.extract(updated, 0, 0, [4, 16], target_memory=pl.Mem.Vec)
                )
                _extract_result = pl.tile.store(extracted, [0, 0], out_extract)
                return pl.tile.store(transposed, [0, 0], out)

        original = _collect_named_tile_memrefs(Before, {"transposed", "extracted", "scratch"})
        after = passes.materialize_semantic_aliases()(Before)
        memrefs = _collect_named_tile_memrefs(
            after, {"seed", "updated", "transposed", "extracted", "scratch"}
        )
        assert memrefs["updated"].base_ is memrefs["seed"].base_
        for name, old_memref in original.items():
            assert memrefs[name].base_ is old_memref.base_, f"{name} unexpectedly became an alias"
            assert memrefs[name].base_ is not memrefs["updated"].base_

    @pytest.mark.parametrize("views_on_canonical", [False, True], ids=["pending_views", "canonical_views"])
    @pytest.mark.parametrize("buffer_ir", [False, True], ids=["legacy_storage", "buffer_ir"])
    def test_unsettled_phi_propagates_through_view_and_rename(
        self, views_on_canonical, buffer_ir, pass_verification_instruments
    ):
        """A view of a pending phi must not choose storage for the next DPS producer."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                pool: pl.Tensor[[16, 32], pl.FP16, pl.MemRef("mem_pool", 0, 1024)],
                cond: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[16, 32], pl.FP16, pl.MemRef("mem_out", 0, 1024)]],
            ) -> pl.Tensor[[16, 32], pl.FP16]:
                current: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 1024)
                pending: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 1024)
                pending_next: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 1024)
                seed: pl.Tile[[16, 32], pl.FP16, pl.MemRef(current, 0, 1024), pl.Mem.Mat] = pl.tile.load(
                    pool, [0, 0], [16, 32], target_memory=pl.Mem.Mat
                )
                if cond < 1:
                    first: pl.Tile[[16, 32], pl.FP16, pl.MemRef(current, 0, 1024), pl.Mem.Mat] = (
                        pl.tile.gather_row(seed, pool, [0, 0], [0, 0], [16, 32])
                    )
                    phi: pl.Tile[[16, 32], pl.FP16, pl.MemRef(pending, 0, 1024), pl.Mem.Mat] = pl.yield_(
                        first
                    )
                else:
                    phi: pl.Tile[[16, 32], pl.FP16, pl.MemRef(pending, 0, 1024), pl.Mem.Mat] = pl.yield_(seed)
                viewed: pl.Tile[[16, 32], pl.FP16, pl.MemRef(pending, 0, 1024), pl.Mem.Mat] = pl.tile.reshape(
                    phi, [16, 32]
                )
                renamed: pl.Tile[[16, 32], pl.FP16, pl.MemRef(pending, 0, 1024), pl.Mem.Mat] = viewed
                if cond < 2:
                    second: pl.Tile[[16, 32], pl.FP16, pl.MemRef(current, 0, 1024), pl.Mem.Mat] = (
                        pl.tile.gather_row(renamed, pool, [0, 0], [0, 0], [16, 32])
                    )
                    result: pl.Tile[[16, 32], pl.FP16, pl.MemRef(pending_next, 0, 1024), pl.Mem.Mat] = (
                        pl.yield_(second)
                    )
                else:
                    result: pl.Tile[[16, 32], pl.FP16, pl.MemRef(pending_next, 0, 1024), pl.Mem.Mat] = (
                        pl.yield_(renamed)
                    )
                final_view: pl.Tile[[16, 32], pl.FP16, pl.MemRef(pending_next, 0, 1024), pl.Mem.Mat] = (
                    pl.tile.reshape(result, [16, 32])
                )
                return pl.tile.store(final_view, [0, 0], out)

        input_program = Before
        if views_on_canonical:
            canonical = _collect_named_tile_memrefs(Before, {"seed"})["seed"]
            replacements: dict[int, ir.Var] = {}

            class _SeedViewTypes(ir.IRMutator):
                def visit_var(self, op):
                    if op.name_hint not in {"viewed", "renamed"}:
                        return op
                    if op.unique_id not in replacements:
                        old_type = op.type
                        assert isinstance(old_type, ir.TileType)
                        new_type = ir.TileType(
                            old_type.shape,
                            old_type.dtype,
                            canonical,
                            old_type.tile_view,
                            old_type.memory_space,
                        )
                        replacements[op.unique_id] = ir.Var(op.name_hint, new_type, op.span)
                    return replacements[op.unique_id]

            input_program = _SeedViewTypes().visit_program(Before)

        with passes.PassContext(pass_verification_instruments, enable_buffer_ir=buffer_ir):
            after = passes.memory_reuse()(passes.materialize_semantic_aliases()(input_program))
        _assert_if_phi_arms_write_the_phi_buffer(after)
        memrefs = _collect_named_tile_memrefs(
            after, {"seed", "first", "viewed", "renamed", "second", "final_view"}
        )

        class _AliasWindowChecker(ir.IRVisitor):
            def visit_assign_stmt(self, stmt):  # type: ignore[override]
                value = stmt.value
                if isinstance(value, ir.Var):
                    source = value
                elif isinstance(value, ir.Call) and value.op.name in {
                    ir.get_op("tile.gather_row").name,
                    ir.get_op("tile.reshape").name,
                }:
                    source = value.args[0]
                else:
                    return super().visit_assign_stmt(stmt)
                output_memref, source_memref = _carry_memref(stmt.var), _carry_memref(source)
                assert output_memref is not None and source_memref is not None
                assert _same_base_address(output_memref, source_memref), stmt.var.name_hint
                super().visit_assign_stmt(stmt)

        function = after.get_function("kernel")
        assert function is not None
        _AliasWindowChecker().visit_stmt(function.body)
        if not buffer_ir:
            for name, memref in memrefs.items():
                assert _same_base_address(memref, memrefs["seed"]), f"{name} left the written L1 buffer"
        assert "pl.tile.move(" not in after.as_python(), "phi repair emitted an unlowerable Mat->Mat move"


class TestConditionalResetCapacity:
    """A conditional overwrite can reuse storage only when the old payload is dead."""

    def test_conditional_reset_reuses_value_read_only_in_sibling(self, ascend_backend):
        """Keep issue #3256's exact same-range and two-allocation capacity contract."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.AIV)
            def kernel(
                self,
                pool: pl.Tensor[[128, 256], pl.FP32],
                flags: pl.Tensor[[1], pl.INT32],
                out: pl.Out[pl.Tensor[[128, 256], pl.FP32]],
            ) -> pl.Tensor[[128, 256], pl.FP32]:
                held = pl.tile.load(pool, [64, 0], [64, 256], target_memory=pl.Mem.Vec)
                current = pl.tile.load(pool, [0, 0], [64, 256], target_memory=pl.Mem.Vec)
                flag = pl.tensor.read(flags, [0])
                if flag != 0:
                    reset = pl.tile.full([64, 256], dtype=pl.FP32, value=0.0)
                    selected = reset
                else:
                    selected = current
                saved = pl.tile.store(selected, [0, 0], out)
                result = pl.tile.store(held, [64, 0], saved)
                return result

        after = _run_pipeline(passes.convert_to_ssa()(Before))
        allocated = passes.allocate_memory_addr()(after)
        ranges = _collect_allocated_tile_ranges(allocated)
        assert ranges["current__ssa_v0"] == ranges["reset__ssa_v0"]
        # The independently live held value must not overlap the shared reset slot.
        assert set(ranges.values()) == {(0, 65536), (65536, 65536)}
        function = allocated.get_function("kernel")
        assert function is not None and isinstance(function.body, ir.SeqStmts)
        allocations = [
            stmt.value
            for stmt in function.body.stmts
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == ir.get_op("tile.alloc").name
        ]
        assert len(allocations) == 2
        assert all(
            isinstance(alloc.args[1], ir.ConstInt) and alloc.args[1].value == 65536 for alloc in allocations
        )

    def test_conditional_reset_preserves_same_branch_tail_read(self, ascend_backend):
        """A read after reset on the taken arm still observes the old payload."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.AIV)
            def kernel(
                self,
                pool: pl.Tensor[[128, 256], pl.FP32],
                flags: pl.Tensor[[1], pl.INT32],
                out: pl.Out[pl.Tensor[[192, 256], pl.FP32]],
            ) -> pl.Tensor[[192, 256], pl.FP32]:
                held = pl.tile.load(pool, [64, 0], [64, 256], target_memory=pl.Mem.Vec)
                current = pl.tile.load(pool, [0, 0], [64, 256], target_memory=pl.Mem.Vec)
                flag = pl.tensor.read(flags, [0])
                if flag != 0:
                    reset = pl.tile.full([64, 256], dtype=pl.FP32, value=0.0)
                    out = pl.tile.store(current, [64, 0], out)
                    selected = reset
                else:
                    selected = current
                saved = pl.tile.store(selected, [0, 0], out)
                result = pl.tile.store(held, [128, 0], saved)
                return result

        after = _run_pipeline(passes.convert_to_ssa()(Before))
        with pytest.raises(ValueError, match="exceeds"):
            passes.allocate_memory_addr()(after)

    def test_conditional_reset_preserves_loop_invariant(self, ascend_backend):
        """A sibling-only old-value read can execute on a later iteration."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.AIV)
            def kernel(
                self,
                pool: pl.Tensor[[128, 256], pl.FP32],
                out: pl.Out[pl.Tensor[[128, 256], pl.FP32]],
            ) -> pl.Tensor[[128, 256], pl.FP32]:
                held = pl.tile.load(pool, [64, 0], [64, 256], target_memory=pl.Mem.Vec)
                current = pl.tile.load(pool, [0, 0], [64, 256], target_memory=pl.Mem.Vec)
                for i in pl.range(2):
                    if i == 0:
                        reset = pl.tile.full([64, 256], dtype=pl.FP32, value=0.0)
                        selected = reset
                    else:
                        selected = current
                    out = pl.tile.store(selected, [0, 0], out)
                result = pl.tile.store(held, [64, 0], out)
                return result

        after = _run_pipeline(passes.convert_to_ssa()(Before))
        with pytest.raises(ValueError, match="exceeds"):
            passes.allocate_memory_addr()(after)


class TestConditionalOverwriteIfPhiCoalescing:
    """A row-local default and its conditional replacement can share one Vec tile (#4058)."""

    @staticmethod
    def _assert_single_buffer(after: ir.Program) -> None:
        printed = ir.python_print(after)
        assert "tile.move" not in printed, printed
        assert printed.count("pl.tile.alloc(") == 1, printed
        _assert_if_phi_arms_write_the_phi_buffer(after)

    @pytest.mark.parametrize(
        "planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP, passes.MemoryPlanner.PTOAS]
    )
    @pytest.mark.parametrize("buffer_ir", [False, True])
    @pytest.mark.parametrize("case", ["then", "else", "before", "chain", "nested"])
    def test_select_rows(
        self, case, planner, buffer_ir, pass_verification_instruments, ascend_backend
    ) -> None:
        # Exercise both explicit yields and the implicit pass-through inserted by ConvertToSSA.
        load = "pl.load(hidden, [row, 0], [1, 128], target_memory=pl.Mem.Vec)"
        update = {
            "then": f"""if row < limit:
                selected = {load}""",
            "else": f"""if row < limit:
                result = pl.yield_(selected)
            else:
                replacement = {load}
                result = pl.yield_(replacement)""",
            "before": """if row < limit:
                prior = pl.store(selected, [row + 8, 0], out)
                selected = pl.tile.full([1, 128], dtype=pl.BF16, value=1.0)""",
            "chain": f"""if row < limit:
                selected = {load}
            if row > 2:
                selected = pl.load(hidden, [0, 0], [1, 128], target_memory=pl.Mem.Vec)""",
            "nested": f"""if row < limit:
                if row > 2:
                    selected = {load}""",
        }[case]
        before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, hidden: pl.Tensor[[8, 128], pl.BF16], limit: pl.Scalar[pl.INDEX],
               out: pl.Out[pl.Tensor[[16, 128], pl.BF16]]) -> pl.Tensor[[16, 128], pl.BF16]:
        for row in pl.range(8):
            selected = pl.tile.full([1, 128], dtype=pl.BF16, value=0.0)
            {update}
            saved = pl.store({"result" if case == "else" else "selected"}, [row, 0], out)
        return out
""")
        with passes.PassContext(
            pass_verification_instruments, memory_planner=planner, enable_buffer_ir=buffer_ir
        ):
            if case != "else":
                before = passes.convert_to_ssa()(before)
            after = passes.materialize_semantic_aliases()(passes.init_mem_ref()(before))
            if planner == passes.MemoryPlanner.PYPTO:
                after = passes.memory_reuse()(after)
            self._assert_single_buffer(after)
            if planner != passes.MemoryPlanner.PTOAS:
                passes.allocate_memory_addr()(after)

    def test_buffer_ir_outside_loop(self, pass_verification_instruments, ascend_backend) -> None:
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.AIV)
            def kernel(
                self,
                hidden: pl.Tensor[[1, 128], pl.BF16],
                flag: pl.Scalar[pl.INT32],
                out: pl.Out[pl.Tensor[[1, 128], pl.BF16]],
            ) -> pl.Tensor[[1, 128], pl.BF16]:
                selected = pl.tile.full([1, 128], dtype=pl.BF16, value=0.0)
                if flag > 0:
                    selected = pl.load(hidden, [0, 0], [1, 128], target_memory=pl.Mem.Vec)
                return pl.store(selected, [0, 0], out)

        with passes.PassContext(pass_verification_instruments, enable_buffer_ir=True):
            after = _run_pipeline(passes.convert_to_ssa()(Before))
        self._assert_single_buffer(after)

    @pytest.mark.parametrize("buffer_ir", [False, True])
    @pytest.mark.parametrize(
        "case",
        [
            "invariant",
            "tail",
            "after",
            "early",
            "late",
            "view",
            "forward",
            "recip",
            "pinned",
            "pipeline",
            "workspace",
        ],
    )
    def test_preserve_old_storage(
        self, case, buffer_ir, pass_verification_instruments, ascend_backend
    ) -> None:
        # Inspect the semantic rewrite before optional lifetime packing. A late
        # rename and a later yield must count even though neither reads payload.
        annotation = (
            ': pl.Tile[[1, 128], pl.FP32, pl.MemRef("fixed"), pl.Mem.Vec]' if case == "pinned" else ""
        )
        old_attrs = ', attrs={"pipeline_membership": "0:0"}' if case == "pipeline" else ""
        new_attrs = ', attrs={"pipeline_membership": "0:1"}' if case == "pipeline" else ""
        init = f"old{annotation} = pl.tile.full([1, 128], dtype=pl.FP32, value=1.0{old_attrs})"
        load = f"pl.tile.load(x, [row, 0], [1, 128], target_memory=pl.Mem.Vec{new_attrs})"
        use = "prior = pl.store(old, [row + 8, 0], out)"
        alias_use = "prior = pl.store(alias, [row + 8, 0], out)"
        early = {
            "early": "alias = old",
            "view": "alias = pl.tile.reshape(old, [1, 128])",
            # sels writes its workspace even when there is no later observer.
            "workspace": """src = pl.tile.full([1, 128], dtype=pl.FP32, value=1.0)
            mask = pl.tile.cmps(src, 0.0, cmp_type=4)
            chosen = pl.tile.sels(mask, src, old, -1.0)
            prior = pl.store(chosen, [row + 8, 0], out)""",
        }.get(case, "")
        later = {
            "after": use,
            "early": alias_use,
            "late": f"alias = old\n            {alias_use}",
            "view": alias_use,
            "forward": """if row > 2:
                forwarded = pl.yield_(old)
            else:
                forwarded = pl.yield_(selected)
            prior = pl.store(forwarded, [row + 8, 0], out)""",
        }.get(case, "")
        before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, x: pl.Tensor[[8, 128], pl.FP32], limit: pl.Scalar[pl.INDEX],
               out: pl.Out[pl.Tensor[[16, 128], pl.FP32]]) -> pl.Tensor[[16, 128], pl.FP32]:
        {init if case == "invariant" else ""}
        for row in pl.range(8):
            {init if case != "invariant" else ""}
            {early}
            if row < limit:
                replacement = {"pl.tile.recip(old)" if case == "recip" else load}
                {use if case == "tail" else ""}
                selected = pl.yield_(replacement)
            else:
                selected = pl.yield_(old)
            {later}
            saved = pl.store(selected, [row, 0], out)
        return out
""")
        with passes.PassContext(pass_verification_instruments, enable_buffer_ir=buffer_ir):
            after = passes.materialize_semantic_aliases()(passes.init_mem_ref()(before))
        refs = _collect_named_tile_memrefs(after, {"old", "replacement"})
        assert not ir.MemRef.same_allocation(refs["old"], refs["replacement"])

    @pytest.mark.parametrize("buffer_ir", [False, True])
    def test_split_aiv_load_tpop(self, buffer_ir, pass_verification_instruments, ascend_backend) -> None:
        """On Ascend910 the split-AIV separation applies even to an otherwise legal in-place add."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.AIV)
            def kernel(self, x: pl.InOut[pl.Tensor[[16, 128], pl.FP32]]) -> pl.Tensor[[16, 128], pl.FP32]:
                pl.func_attr({"split": pl.SplitMode.UP_DOWN})
                for row in pl.range(2):
                    old = pl.tile.load(x, [row * 8, 0], [8, 128], target_memory=pl.Mem.Vec)
                    if row > 0:
                        chunk: pl.Tile[[8, 128], pl.FP32, pl.Mem.Vec] = pl.tile.tpop_from_aic(split=1)
                        replacement = pl.tile.add(old, chunk)
                        result = pl.yield_(replacement)
                    else:
                        result = pl.yield_(old)
                    _saved = pl.store(result, [row * 8, 0], x)
                return x

        with passes.PassContext(pass_verification_instruments, enable_buffer_ir=buffer_ir):
            after = passes.materialize_semantic_aliases()(passes.init_mem_ref()(Before))
        refs = _collect_named_tile_memrefs(after, {"old", "replacement"})
        assert not ir.MemRef.same_allocation(refs["old"], refs["replacement"])

    @pytest.mark.parametrize("buffer_ir", [False, True])
    @pytest.mark.parametrize("case", ["two_results", "read_first", "recip_first"])
    def test_independent_results(
        self, case, buffer_ir, pass_verification_instruments, ascend_backend
    ) -> None:
        # The first update changes first's base. A second write must still
        # respect reads and forbidden operands indexed under the original base.
        second = (
            "pl.tile.recip(first)"
            if case == "recip_first"
            else "pl.tile.full([1, 128], dtype=pl.FP32, value=2.0)"
        )
        if case == "two_results":
            joins = f"""other = {second}
                first, last = pl.yield_(replacement, other)
            else:
                first, last = pl.yield_(old, old)"""
        else:
            joins = f"""first = pl.yield_(replacement)
            else:
                first = pl.yield_(old)
            if row > 2:
                other = {second}
                last = pl.yield_(other)
            else:
                last = pl.yield_(first)"""
        before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, x: pl.Tensor[[8, 128], pl.FP32], limit: pl.Scalar[pl.INDEX],
               out: pl.Out[pl.Tensor[[16, 128], pl.FP32]]) -> pl.Tensor[[16, 128], pl.FP32]:
        for row in pl.range(8):
            old = pl.tile.full([1, 128], dtype=pl.FP32, value=1.0)
            if row < limit:
                replacement = pl.tile.load(x, [row, 0], [1, 128], target_memory=pl.Mem.Vec)
                {joins}
            {"prior = pl.store(first, [row + 8, 0], out)" if case != "recip_first" else ""}
            saved = pl.store(last, [row, 0], out)
        return out
""")
        with passes.PassContext(pass_verification_instruments, enable_buffer_ir=buffer_ir):
            after = passes.materialize_semantic_aliases()(passes.init_mem_ref()(before))
        refs = _collect_named_tile_memrefs(after, {"old", "replacement", "other", "first", "last"})
        assert not ir.MemRef.same_allocation(refs["first"], refs["last"])
        assert not ir.MemRef.same_allocation(refs["replacement"], refs["other"])
        if case != "two_results":
            assert ir.MemRef.same_allocation(refs["old"], refs["replacement"])

    @pytest.mark.parametrize("buffer_ir", [False, True])
    @pytest.mark.parametrize("case", ["recip", "tail", "chain_tail", "forward_first", "forward_last"])
    def test_nested_overwrite_preserves_inner_result(
        self, case, buffer_ir, pass_verification_instruments, ascend_backend
    ) -> None:
        # The inner join moves p1 onto old. The original access index still
        # associates reads of p1 (including forbidden recip inputs) with its former base.
        forward = case in {"forward_first", "forward_last"}
        # A second sibling can reuse p1, but its parent must still protect the
        # shared window until the store following r2.
        chain = ""
        if case == "chain_tail":
            chain = """if row > 4:
                    update = pl.tile.load(x, [0, 0], [1, 128], target_memory=pl.Mem.Vec)
                    p2 = pl.yield_(update)
                else:
                    p2 = pl.yield_(p1)"""
        selected = "p2" if chain else "p1"
        store = f"prior = pl.store({selected}, [row + 8, 0], out)" if case.endswith("tail") else ""
        results = "first, last" if forward else "last"
        then_values = {"forward_first": "p1, r2", "forward_last": "r2, p1"}.get(case, "r2")
        producer = (
            "pl.tile.recip(p1)" if case == "recip" else "pl.tile.full([1, 128], dtype=pl.FP32, value=2.0)"
        )
        before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, x: pl.Tensor[[8, 128], pl.FP32], limit: pl.Scalar[pl.INDEX],
               out: pl.Out[pl.Tensor[[16, 128], pl.FP32]]) -> pl.Tensor[[16, 128], pl.FP32]:
        for row in pl.range(8):
            old = pl.tile.full([1, 128], dtype=pl.FP32, value=1.0)
            if row < limit:
                if row > 2:
                    replacement = pl.tile.load(x, [row, 0], [1, 128], target_memory=pl.Mem.Vec)
                    p1 = pl.yield_(replacement)
                else:
                    p1 = pl.yield_(old)
                {chain}
                r2 = {producer}
                {store}
                {results} = pl.yield_({then_values})
            else:
                {results} = pl.yield_({"old, old" if forward else "old"})
            {"prior = pl.store(first, [row + 8, 0], out)" if forward else ""}
            saved = pl.store(last, [row, 0], out)
        return out
""")
        with passes.PassContext(pass_verification_instruments, enable_buffer_ir=buffer_ir):
            after = passes.materialize_semantic_aliases()(passes.init_mem_ref()(before))
        names = {"old", "p1", "r2", selected}
        if forward:
            names.update(("first", "last"))
        refs = _collect_named_tile_memrefs(after, names)
        assert ir.MemRef.same_allocation(refs["old"], refs["p1"])
        assert ir.MemRef.same_allocation(refs["old"], refs[selected])
        assert not ir.MemRef.same_allocation(refs[selected], refs["r2"])
        if forward:
            assert not ir.MemRef.same_allocation(refs["first"], refs["last"])

    @pytest.mark.parametrize(
        "planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP, passes.MemoryPlanner.PTOAS]
    )
    @pytest.mark.parametrize("buffer_ir", [False, True])
    def test_repeated_branch_producer(
        self, planner, buffer_ir, pass_verification_instruments, ascend_backend
    ) -> None:
        # x has one destination. Retargeting it for just one slot can overwrite
        # old_a or leave the other slot without a legal yield transfer.
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.AIV)
            def kernel(
                self,
                src: pl.Tensor[[8, 128], pl.FP32],
                limit: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                for row in pl.range(8):
                    old_a = pl.tile.full([1, 128], dtype=pl.FP32, value=1.0)
                    old_b = pl.tile.full([1, 128], dtype=pl.FP32, value=2.0)
                    if row < limit:
                        x = pl.tile.load(src, [row, 0], [1, 128], target_memory=pl.Mem.Vec)
                        first, last = pl.yield_(x, x)
                    else:
                        first, last = pl.yield_(old_a, old_b)
                    prior = pl.store(first, [row, 0], out)
                    _saved = pl.store(last, [row + 8, 0], prior)
                return out

        with passes.PassContext(
            pass_verification_instruments, memory_planner=planner, enable_buffer_ir=buffer_ir
        ):
            after = passes.materialize_semantic_aliases()(passes.init_mem_ref()(Before))
            inputs = _collect_named_tile_memrefs(after, {"old_a", "x"})
            assert not ir.MemRef.same_allocation(inputs["old_a"], inputs["x"])
            if planner == passes.MemoryPlanner.PYPTO:
                after = passes.memory_reuse()(after)
            if planner != passes.MemoryPlanner.PTOAS:
                passes.allocate_memory_addr()(after)
        refs = _collect_named_tile_memrefs(after, {"first", "last"})
        assert not ir.MemRef.same_allocation(refs["first"], refs["last"])

    @pytest.mark.parametrize(
        "planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP, passes.MemoryPlanner.PTOAS]
    )
    @pytest.mark.parametrize("buffer_ir", [False, True])
    def test_nested_coalesced_result_repeated_in_outer_join(
        self, planner, buffer_ir, pass_verification_instruments, ascend_backend
    ) -> None:
        # When an inner join moves p onto old and an outer join yields (p, p)
        # against (old, other), refreshing inherited Vec join results keeps the
        # divergent second slot eligible for protection instead of stranding it.
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.AIV)
            def kernel(
                self,
                src: pl.Tensor[[8, 128], pl.FP32],
                limit: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                for row in pl.range(8):
                    old = pl.tile.full([1, 128], dtype=pl.FP32, value=1.0)
                    other = pl.tile.full([1, 128], dtype=pl.FP32, value=2.0)
                    if row < limit:
                        if row > 2:
                            x = pl.tile.load(src, [row, 0], [1, 128], target_memory=pl.Mem.Vec)
                            p = pl.yield_(x)
                        else:
                            p = pl.yield_(old)
                        first, last = pl.yield_(p, p)
                    else:
                        first, last = pl.yield_(old, other)
                    prior = pl.store(first, [row, 0], out)
                    _saved = pl.store(last, [row + 8, 0], prior)
                return out

        with passes.PassContext(
            pass_verification_instruments, memory_planner=planner, enable_buffer_ir=buffer_ir
        ):
            after = passes.materialize_semantic_aliases()(passes.init_mem_ref()(Before))
            refs = _collect_named_tile_memrefs(after, {"old", "x", "p", "first", "last"})
            assert ir.MemRef.same_allocation(refs["old"], refs["x"])
            assert ir.MemRef.same_allocation(refs["old"], refs["p"])
            assert ir.MemRef.same_allocation(refs["old"], refs["first"])
            assert not ir.MemRef.same_allocation(refs["first"], refs["last"])
            if planner == passes.MemoryPlanner.PYPTO:
                after = passes.memory_reuse()(after)
            if planner != passes.MemoryPlanner.PTOAS:
                passes.allocate_memory_addr()(after)
        final_refs = _collect_named_tile_memrefs(after, {"first", "last"})
        assert not ir.MemRef.same_allocation(final_refs["first"], final_refs["last"])

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize("buffer_ir", [False, True])
    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
    @pytest.mark.parametrize(
        "ascend_backend,arch",
        [(BackendType.Ascend950, "a5"), (BackendType.Ascend910, "a3")],
        indirect=["ascend_backend"],
    )
    def test_select_rows_sync(
        self, planner, buffer_ir, ascend_backend, arch, pass_verification_instruments, tmp_path: Path
    ) -> None:
        # Compile the tensor spelling too, including the implicit else yield
        # and the runtime-selected source row from _lm_head_select_rows.
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                hidden: pl.Tensor[[8, 128], pl.BF16],
                indices: pl.Tensor[[8], pl.INT32],
                out: pl.Out[pl.Tensor[[8, 128], pl.BF16]],
            ) -> pl.Tensor[[8, 128], pl.BF16]:
                for row in pl.range(8):
                    source_raw = pl.read(indices, [row])
                    selected = pl.full([1, 128], dtype=pl.BF16, value=0.0)
                    if source_raw >= 0:
                        source = pl.cast(source_raw, pl.INDEX)
                        selected = hidden[source : source + 1, :]
                    out[row : row + 1, :] = selected
                return out

        addressed = planner == passes.MemoryPlanner.PYPTO
        with passes.PassContext(
            pass_verification_instruments, memory_planner=planner, enable_buffer_ir=buffer_ir
        ):
            after = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(Before)
            mlir = codegen.PTOCodegen().generate(after, emit_tile_addr=addressed)
        assert "pto.tmov" not in mlir, mlir
        assert all(op in mlir for op in ("pto.texpands", "pto.tload", "pto.tstore")), mlir
        if find_ptoas_binary() is None:
            pytest.skip("PTOAS is not available")
        source = tmp_path / "select_rows.pto"
        source.write_text(mlir)
        target = f"--pto-arch={arch}"
        if not addressed:
            # Level 3 requires explicit addresses. Let PTOAS plan the
            # address-free module first, preserving its own storage choice.
            planned = tmp_path / "planned.pto"
            pto_backend._run_ptoas(str(source), str(planned), ["--pto-level=level2", target, "--emit-pto-ir"])
            planned_ir = planned.read_text()
            assert planned_ir.count("pto.alloc_tile") == 1 and "pto.tmov" not in planned_ir
            source = planned
        flags = ["--pto-level=level3", target, "--enable-insert-sync", "--check-sync-self-coverage"]
        pto_backend._run_ptoas(str(source), str(tmp_path / "select_rows.cpp"), flags)


class TestChainedInPlaceIfPhis:
    """An in-place producer must never be anchored onto an unsettled `if` phi.

    An `scf.if` return_var is not a tracked def in the reuse analysis, so it still
    carries its pre-reuse buffer when the pre-YieldFixup identity-copy
    normalization runs. Re-anchoring an in-place producer onto that stale buffer
    pins it to storage YieldFixup is about to abandon, which then reconciles the
    sibling arm with a same-space `tile.move` no target can lower, and leaves the
    phi buffer unwritten on the taken arm.
    """

    @pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
    @pytest.mark.parametrize("buffer_ir", [False, True])
    @pytest.mark.parametrize("nested_loop", [False, True])
    def test_chained_conditional_matmul_acc_reuses_previous_acc(
        self, ascend_backend, buffer_ir, nested_loop, pass_verification_instruments
    ):
        """The first if's Acc result feeds the next update directly or through a loop init (#3877)."""
        update = "acc = pl.matmul_acc(acc, lhs, rhs)"
        if nested_loop:
            update = f"for _half in pl.range(2):\n                    {update}"
        before = pl.parse_program(f"""
@pl.program
class Projection:
    @pl.function(type=pl.FunctionType.AIC)
    def main(
        self,
        x: pl.Tensor[[64, 256], pl.BF16],
        y: pl.Tensor[[128, 64], pl.BF16],
        z: pl.Out[pl.Tensor[[64, 128], pl.FP32]],
    ) -> pl.Tensor[[64, 128], pl.FP32]:
        a = pl.load(x, [0, 0], [64, 256], target_memory=pl.Mem.Mat)
        b = pl.load(y, [0, 0], [128, 64], target_memory=pl.Mem.Mat)
        lhs = pl.tile.extract(a, 0, 0, [64, 128], target_memory=pl.Mem.Left)
        rhs = pl.tile.extract(b, 0, 0, [128, 64], target_memory=pl.Mem.Right)
        first = pl.tile.extract(a, 0, 128, [64, 128], target_memory=pl.Mem.Left)
        prev = pl.matmul(first, rhs)
        z = pl.store(prev, [0, 0], z)
        acc = pl.create_tile([64, 64], dtype=pl.FP32, target_memory=pl.Mem.Acc)
        for wave in pl.range(4):
            if wave == 0:
                acc = pl.matmul(lhs, rhs)
            if wave > 0:
                {update}
        z = pl.store(acc, [0, 64], z)
        return z
""")
        with passes.PassContext(pass_verification_instruments, enable_buffer_ir=buffer_ir):
            after = _run_pipeline(passes.convert_to_ssa()(before))
        _assert_single_acc_buffer_no_move(after, "chained conditional matmul_acc")
        _assert_if_phi_arms_write_the_phi_buffer(after)

    def test_chained_conditional_gather_row_shares_one_l1_buffer(self, ascend_backend):
        """Two chained `if`s over one in-place `gather_row` keep a single L1 buffer.

        A dynamic `pl.pipeline` trip count makes LowerPipelineLoops peel a remainder
        epilogue onto its own buffer, which is what gives MemoryReuse a retarget to
        make; `pl.unroll(2)` around the `if` is what chains two phis over the same
        tile. Both are required to reach the bug.
        """

        @pl.program
        class ChainedGather:
            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                pool: pl.Tensor[[4096, 128], pl.INT8],
                q: pl.Tensor[[32, 128], pl.INT8],
                limits: pl.Tensor[[2], pl.INT32],
                out: pl.Out[pl.Tensor[[4, 64, 32], pl.INT32]],
            ) -> pl.Tensor[[4, 64, 32], pl.INT32]:
                with pl.at(level=pl.Level.CORE_GROUP):
                    pages = pl.cast(pl.read(limits, [0]), pl.INDEX)
                    groups = pl.cast(pl.read(limits, [1]), pl.INDEX)
                    for group in pl.pipeline(0, groups, stage=2):
                        kv = pl.create_l1([64, 128], pl.INT8)
                        for slot in pl.unroll(2):
                            page = group * 2 + slot
                            if page < pages:
                                row = pl.cast(page * 32, pl.INDEX)
                                kv = pl.gather_row(kv, pool, [slot * 32, 0], [row, 0], [32, 128])
                        score = pl.matmul(kv, q, out_dtype=pl.INT32, b_trans=True)
                        out = pl.assemble(out, score, [group, 0, 0])
                return out

        lowered = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(ChainedGather)
        aic_functions = [
            function for function in lowered.functions.values() if function.func_type == ir.FunctionType.AIC
        ]
        assert len(aic_functions) == 1

        body = aic_functions[0].as_python()
        # A Mat -> Mat tile.move has no legal `pto.tmov` address-space pair; the phi
        # must resolve in place instead.
        assert not any(
            "pl.tile.move(" in line and "target_memory=pl.Mem.Mat" in line for line in body.splitlines()
        ), f"MemoryReuse emitted an unlowerable Mat->Mat tile.move:\n{body}"

        # Every gather in one epilogue/steady-state copy, and the phi feeding the
        # matmul, must name one L1 allocation — otherwise the taken arm writes a
        # buffer the matmul never reads.
        pto = codegen.PTOCodegen().generate(
            ir.Program([aic_functions[0]], aic_functions[0].name, lowered.span),
            emit_tile_addr=True,
        )
        assert not re.search(r"pto\.tmov ins\([^)]*loc=mat[^)]*\) outs\([^)]*loc=mat[^)]*\)", pto), (
            f"codegen emitted a same-space Mat->Mat pto.tmov:\n{pto}"
        )


def test_input_rmsnorm_keeps_four_stages_and_shared_scratch():
    """Keep four pipelined RMSNorm reductions within the legacy Tile IR UB budget."""
    BATCH = 16
    HIDDEN = 8192
    RMSNORM_K_CHUNK = 512
    EPS = 1e-6
    HIDDEN_INV = 1.0 / HIDDEN

    @pl.jit
    def input_rmsnorm(
        hidden_states: pl.Tensor[[BATCH, HIDDEN], pl.BF16],
        input_rms_weight: pl.Tensor[[1, HIDDEN], pl.FP32],
        normed_states: pl.Out[pl.Tensor[[BATCH, HIDDEN], pl.BF16]],
    ) -> pl.Tensor[[BATCH, HIDDEN], pl.BF16]:
        """Two-pass RMSNorm: variance reduction, then normalisation × gamma."""
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="rmsnorm"):
            partial_sq = pl.full([1, BATCH], dtype=pl.FP32, value=0.0)

            for kb in pl.pipeline(HIDDEN // RMSNORM_K_CHUNK, stage=4):
                k0 = kb * RMSNORM_K_CHUNK
                x_chunk = pl.cast(hidden_states[:, k0 : k0 + RMSNORM_K_CHUNK], target_type=pl.FP32)
                partial_sq = pl.add(
                    partial_sq,
                    pl.reshape(pl.row_sum(pl.mul(x_chunk, x_chunk)), [1, BATCH]),
                )

            variance = pl.reshape(pl.add(pl.mul(partial_sq, HIDDEN_INV), EPS), [BATCH, 1])
            inv_rms = pl.recip(pl.sqrt(variance))

            for kb in pl.pipeline(HIDDEN // RMSNORM_K_CHUNK, stage=4):
                k0 = kb * RMSNORM_K_CHUNK
                x_chunk = pl.cast(hidden_states[:, k0 : k0 + RMSNORM_K_CHUNK], target_type=pl.FP32)
                gamma = input_rms_weight[:, k0 : k0 + RMSNORM_K_CHUNK]
                normed = pl.col_expand_mul(pl.row_expand_mul(x_chunk, inv_rms), gamma)
                normed_states = pl.assemble(normed_states, pl.cast(normed, target_type=pl.BF16), [0, k0])
        return normed_states

    # Each stage reduces sequentially, so one 32 KiB scratch allocation can serve all four.
    backend.reset_for_testing()
    try:
        with passes.PassContext([], enable_buffer_ir=False):
            post_pass = input_rmsnorm.lower()
    finally:
        backend.reset_for_testing()
    function = post_pass.get_function("rmsnorm")
    assert function is not None
    scratch_bases: list[ir.Var] = []
    allocation_bytes: list[int] = []

    class Storage(ir.IRVisitor):
        def visit_call(self, op: ir.Call) -> None:
            if op.op.name == ir.get_op("tile.row_sum").name:
                scratch = op.args[1]
                assert isinstance(scratch.type, ir.TileType)
                assert scratch.type.memref is not None
                scratch_bases.append(scratch.type.memref.base_)
            elif op.op.name == ir.get_op("tile.alloc").name:
                size = op.args[1]
                assert isinstance(size, ir.ConstInt)
                allocation_bytes.append(size.value)
            super().visit_call(op)

    Storage().visit_stmt(function.body)
    assert len(scratch_bases) == 4, "Preserve the original four-stage reduction schedule"
    assert all(base.same_as(scratch_bases[0]) for base in scratch_bases), (
        "Sequential reductions must retain scratch reuse"
    )
    assert sum(allocation_bytes) <= 188416, "The original schedule must fit the 910 UB budget"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
