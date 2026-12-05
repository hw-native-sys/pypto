# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for UnrollLoops pass.

Tests compare unrolled programs with hand-expanded equivalents. Checks on the
pre-SSA IR cover shared bindings, and convert_to_ssa() exposes their versions.
"""

import pypto.language as pl
import pytest
from pypto import InternalError, ir, passes
from pypto.arith import Analyzer
from pypto.backend import BackendType
from pypto.ir.printer import python_print
from pypto.language.parser.diagnostics import ParserSyntaxError


def _unroll_and_ssa(program):
    """Apply unroll_loops followed by convert_to_ssa."""
    return passes.convert_to_ssa()(passes.unroll_loops()(program))


def _declared_slot(stmt: ir.Stmt) -> int:
    assert isinstance(stmt, ir.AssignStmt) and isinstance(stmt.var.type, ir.TileType)
    memref = stmt.var.type.memref
    assert memref is not None and memref.slot_index_ is not None
    slot = Analyzer().simplify(memref.slot_index_)
    assert isinstance(slot, ir.ConstInt)
    return slot.value


class TestBasicUnroll:
    """Tests for basic loop unrolling."""

    def test_unroll_specializes_declared_tile_slots(self, tmp_path):
        """A two-row copy uses both slots of one allocation and threads the output through both stores."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self, x: pl.Tensor[[2, 64], pl.FP32], y: pl.Out[pl.Tensor[[2, 64], pl.FP32]]
            ) -> pl.Tensor[[2, 64], pl.FP32]:
                for i in pl.unroll(2):
                    v: pl.Tile[[1, 64], pl.FP32, pl.MemRef("buf", slots=2)[i], pl.Mem.Vec] = pl.load(
                        x, [i, 0], [1, 64]
                    )
                    y = pl.store(v, [i, 0], y)
                return y

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self, x: pl.Tensor[[2, 64], pl.FP32], y: pl.Out[pl.Tensor[[2, 64], pl.FP32]]
            ) -> pl.Tensor[[2, 64], pl.FP32]:
                v0: pl.Tile[[1, 64], pl.FP32, pl.MemRef("buf", slots=2)[0], pl.Mem.Vec] = pl.load(
                    x, [pl.const(0, pl.INDEX), 0], [1, 64]
                )
                y = pl.store(v0, [pl.const(0, pl.INDEX), 0], y)
                v1: pl.Tile[[1, 64], pl.FP32, pl.MemRef("buf", slots=2)[1], pl.Mem.Vec] = pl.load(
                    x, [pl.const(1, pl.INDEX), 0], [1, 64]
                )
                y = pl.store(v1, [pl.const(1, pl.INDEX), 0], y)
                return y

        after = passes.unroll_loops()(Before)
        ir.assert_structural_equal(after, Expected)
        ir.assert_structural_equal(passes.convert_to_ssa()(after), passes.convert_to_ssa()(Expected))
        ir.compile(Before, backend_type=BackendType.Ascend950, output_dir=str(tmp_path), skip_ptoas=True)
        assert any((tmp_path / "kernels").rglob("*.pto"))

    def test_unroll_uses_last_declared_tile_after_loop(self):
        """A use outside nested loops reads the tile selected by their final iterations."""
        buf = pl.MemRef("buf", slots=4)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self, x: pl.Tensor[[2, 64], pl.FP32], y: pl.Out[pl.Tensor[[2, 64], pl.FP32]]
            ) -> pl.Tensor[[2, 64], pl.FP32]:
                for i in pl.unroll(2):
                    for j in pl.unroll(1, -1, -1):
                        v: pl.Tile[[1, 64], pl.FP32, buf[2 * i + j], pl.Mem.Vec] = pl.load(x, [i, 0], [1, 64])
                return pl.store(v, [0, 0], y)

        # The leaked tile's input annotation still refers to loop-local i and j.
        # Check its scope after UnrollLoops has replaced both indices.
        with passes.PassContext([passes.VerificationInstrument(passes.VerificationMode.AFTER)]):
            func = passes.unroll_loops()(Before).get_function("main")
        assert func is not None
        *loads, ret = ir.flatten_to_stmts(func.body)
        assert isinstance(ret, ir.ReturnStmt) and isinstance(ret.value[0], ir.Call)
        assert isinstance(loads[-1], ir.AssignStmt)
        assert ret.value[0].args[0] is loads[-1].var
        assert [_declared_slot(load) for load in loads] == [1, 0, 3, 2]

    def test_fixed_then_slot_with_unrolled_else_bindings(self):
        buf = pl.MemRef("buf", slots=2)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                x: pl.Tensor[[2, 64], pl.FP32],
                flag: pl.Scalar[pl.INT32],
                y: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
            ) -> pl.Tensor[[2, 64], pl.FP32]:
                if flag > 0:
                    v: pl.Tile[[1, 64], pl.FP32, buf[1], pl.Mem.Vec] = pl.load(x, [1, 0], [1, 64])
                    alias: pl.Tile[[1, 64], pl.FP32, buf[1], pl.Mem.Vec] = v
                else:
                    for i in pl.unroll(1):
                        v: pl.Tile[[1, 64], pl.FP32, buf[i], pl.Mem.Vec] = pl.load(x, [i, 0], [1, 64])
                        alias: pl.Tile[[1, 64], pl.FP32, buf[i], pl.Mem.Vec] = v
                return pl.store(alias, [0, 0], y)

        func = _unroll_and_ssa(Before).get_function("main")
        assert func is not None
        branch = ir.flatten_to_stmts(func.body)[0]
        assert isinstance(branch, ir.IfStmt) and branch.has_else()
        for arm, slot in ((branch.then_body, 1), (branch.else_body, 0)):
            load, *aliases = arm.stmts.stmts
            assert _declared_slot(load) == slot
            assert aliases and all(_declared_slot(alias) == slot for alias in aliases)
            assert isinstance(aliases[-1], ir.AssignStmt)
            assert any(value is aliases[-1].var for value in arm.yield_values)

    def test_unrolled_branches_yield_their_own_last_tile(self):
        buf = pl.MemRef("buf", slots=2)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                x: pl.Tensor[[2, 64], pl.FP32],
                flag: pl.Scalar[pl.INT32],
                y: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
            ) -> pl.Tensor[[2, 64], pl.FP32]:
                if flag > 0:
                    for i in pl.unroll(2):
                        v: pl.Tile[[1, 64], pl.FP32, buf[i], pl.Mem.Vec] = pl.load(x, [i, 0], [1, 64])
                else:
                    v: pl.Tile[[1, 64], pl.FP32, buf[0], pl.Mem.Vec] = pl.load(x, [0, 0], [1, 64])
                    for j in pl.unroll(1, -1, -1):
                        v: pl.Tile[[1, 64], pl.FP32, buf[j], pl.Mem.Vec] = pl.load(x, [j, 0], [1, 64])
                return pl.store(v, [0, 0], y)

        func = _unroll_and_ssa(Before).get_function("main")
        assert func is not None
        branch, ret = ir.flatten_to_stmts(func.body)
        assert isinstance(branch, ir.IfStmt) and branch.has_else()
        for arm, slots in ((branch.then_body, [0, 1]), (branch.else_body, [0, 1, 0])):
            loads = arm.stmts.stmts
            assert [_declared_slot(load) for load in loads] == slots
            last = loads[-1]
            assert isinstance(last, ir.AssignStmt)
            assert arm.yield_values[0] is last.var
        assert isinstance(ret, ir.ReturnStmt) and isinstance(ret.value[0], ir.Call)
        assert ret.value[0].args[0] is branch.return_vars[0]

    def test_reassignment_across_runtime_loop_keeps_declared_slot(self, tmp_path):
        buf = pl.MemRef("buf", slots=2)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                x: pl.Tensor[[2, 64], pl.FP32],
                steps: pl.Scalar[pl.INT32],
                out: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
            ) -> pl.Tensor[[2, 64], pl.FP32]:
                for k in pl.range(2):
                    for i in pl.unroll(2):
                        v: pl.Tile[[1, 64], pl.FP32, buf[i], pl.Mem.Vec] = pl.load(x, [i, 0], [1, 64])
                        out = pl.store(v, [i, 0], out)
                keep: pl.Tile[[1, 64], pl.FP32, buf[1], pl.Mem.Vec] = pl.load(x, [1, 0], [1, 64])
                v: pl.Tile[[1, 64], pl.FP32, buf[0], pl.Mem.Vec] = pl.load(x, [0, 0], [1, 64])
                out = pl.store(v, [0, 0], out)
                out = pl.store(keep, [1, 0], out)
                while steps > 0:
                    w: pl.Tile[[1, 64], pl.FP32, buf[1], pl.Mem.Vec] = pl.load(x, [1, 0], [1, 64])
                    out = pl.store(w, [1, 0], out)
                    steps = steps - pl.const(1, pl.INT32)
                for j in pl.unroll(2):
                    w: pl.Tile[[1, 64], pl.FP32, buf[j], pl.Mem.Vec] = pl.load(x, [j, 0], [1, 64])
                    out = pl.store(w, [j, 0], out)
                return out

        func = _unroll_and_ssa(Before).get_function("main")
        assert func is not None
        # Top-level loads are keep, the reassigned v, and the two versions of w.
        assert [
            _declared_slot(stmt)
            for stmt in ir.flatten_to_stmts(func.body)
            if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.var.type, ir.TileType)
        ] == [1, 0, 0, 1]
        ir.compile(Before, backend_type=BackendType.Ascend950, output_dir=str(tmp_path), skip_ptoas=True)

    def test_unroll_preserves_fixed_slot_accumulator(self):
        """Reassigning a tile with a fixed slot still updates its original binding before SSA."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(self, x: pl.Tensor[[1, 64], pl.FP32]) -> pl.Tile[[1, 64], pl.FP32]:
                acc: pl.Tile[[1, 64], pl.FP32, pl.MemRef("buf", slots=2)[0], pl.Mem.Vec] = pl.load(
                    x, [0, 0], [1, 64]
                )
                for _ in pl.unroll(2):
                    acc = pl.add(acc, 1.0)
                return acc

        after = passes.unroll_loops()(Before).get_function("main")
        assert after is not None
        init, first, second, ret = ir.flatten_to_stmts(after.body)
        assert isinstance(init, ir.AssignStmt)
        for update in (first, second):
            assert isinstance(update, ir.AssignStmt) and isinstance(update.value, ir.Call)
            assert update.var is update.value.args[0] is init.var
        assert isinstance(ret, ir.ReturnStmt) and ret.value[0] is init.var

    def test_unroll_preserves_enclosing_iter_arg(self):
        """The clone_def_vars=false path must also preserve external loop state."""

        @pl.program
        class Before:
            @pl.function(strict_ssa=True)
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                for step, (old,) in pl.range(3, init_values=(0,)):
                    for chunk in pl.unroll(2):
                        _value: pl.Scalar[pl.INDEX] = old + chunk
                    _result = pl.yield_(old + 16)
                return pl.assemble(destination, x, [0])

        @pl.program
        class Expected:
            @pl.function(strict_ssa=True)
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                for step, (old,) in pl.range(3, init_values=(0,)):
                    _value: pl.Scalar[pl.INDEX] = old + pl.const(0, pl.INDEX)
                    _value_1: pl.Scalar[pl.INDEX] = old + pl.const(1, pl.INDEX)
                    _result = pl.yield_(old + 16)
                return pl.assemble(destination, x, [0])

        ir.assert_structural_equal(_unroll_and_ssa(Before), Expected)

    def test_unroll_clones_owned_iter_args(self):
        """Keeping assignment Vars must not share nested loop definitions between clones."""

        @pl.program
        class Before:
            @pl.function(strict_ssa=True)
            def main(self):
                for chunk in pl.unroll(2):
                    for (state,) in pl.while_(init_values=(chunk,)):
                        pl.cond(state < 3)
                        _result = pl.yield_(state + 1)

        @pl.program
        class Expected:
            @pl.function(strict_ssa=True)
            def main(self):
                for (state,) in pl.while_(init_values=(pl.const(0, pl.INDEX),)):
                    pl.cond(state < 3)
                    _result = pl.yield_(state + 1)
                for (state_1,) in pl.while_(init_values=(pl.const(1, pl.INDEX),)):
                    pl.cond(state_1 < 3)
                    _result_1 = pl.yield_(state_1 + 1)

        # Unroll deliberately shares ordinary return Vars until ConvertToSSA.
        # Check the final SSA form; printing/reparsing the intermediate shared
        # loop return definitions cannot preserve their pointer identity.
        with passes.PassContext([]):
            after = _unroll_and_ssa(Before)
        ir.assert_structural_equal(after, Expected)
        props = passes.IRPropertySet()
        props.insert(passes.IRProperty.SSAForm)
        assert not passes.PropertyVerifierRegistry.verify(props, after)

    def test_simple_unroll(self):
        """Unroll a simple loop with 3 iterations."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                for i in pl.unroll(3):
                    x = pl.add(x, 1.0)
                return pl.assemble(destination, x, [0])

        @pl.program
        class Expected:
            @pl.function(strict_ssa=True)
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                x_0: pl.Tensor[[64], pl.FP32] = pl.add(x, 1.0)
                x_1: pl.Tensor[[64], pl.FP32] = pl.add(x_0, 1.0)
                x_2: pl.Tensor[[64], pl.FP32] = pl.add(x_1, 1.0)
                return pl.assemble(destination, x_2, [0])

        After = _unroll_and_ssa(Before)
        ir.assert_structural_equal(After, Expected)

    def test_unroll_with_start_stop_step(self):
        """Unroll with explicit start, stop, step: unroll(0, 6, 2) -> 3 iterations."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                for i in pl.unroll(0, 6, 2):
                    x = pl.add(x, 1.0)
                return pl.assemble(destination, x, [0])

        @pl.program
        class Expected:
            @pl.function(strict_ssa=True)
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                x_0: pl.Tensor[[64], pl.FP32] = pl.add(x, 1.0)
                x_1: pl.Tensor[[64], pl.FP32] = pl.add(x_0, 1.0)
                x_2: pl.Tensor[[64], pl.FP32] = pl.add(x_1, 1.0)
                return pl.assemble(destination, x_2, [0])

        After = _unroll_and_ssa(Before)
        ir.assert_structural_equal(After, Expected)

    def test_unroll_loop_var_in_expression(self):
        """Verify loop variable is substituted with constants in expressions."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                for i in pl.unroll(3):
                    # ``i`` is an INDEX loop var; a tile/tensor scalar operand may
                    # not carry ``index``, so cast it (see _normalize_scalar_operand).
                    x = pl.add(x, pl.cast(i, pl.INT32))
                return pl.assemble(destination, x, [0])

        @pl.program
        class Expected:
            @pl.function(strict_ssa=True)
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                x_0: pl.Tensor[[64], pl.FP32] = pl.add(x, pl.cast(pl.const(0, pl.INDEX), pl.INT32))
                x_1: pl.Tensor[[64], pl.FP32] = pl.add(x_0, pl.cast(pl.const(1, pl.INDEX), pl.INT32))
                x_2: pl.Tensor[[64], pl.FP32] = pl.add(x_1, pl.cast(pl.const(2, pl.INDEX), pl.INT32))
                return pl.assemble(destination, x_2, [0])

        After = _unroll_and_ssa(Before)
        ir.assert_structural_equal(After, Expected)

    def test_single_iteration_unroll(self):
        """Unroll with a single iteration."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                for i in pl.unroll(1):
                    x = pl.add(x, 1.0)
                return pl.assemble(destination, x, [0])

        @pl.program
        class Expected:
            @pl.function(strict_ssa=True)
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                x_0: pl.Tensor[[64], pl.FP32] = pl.add(x, 1.0)
                return pl.assemble(destination, x_0, [0])

        After = _unroll_and_ssa(Before)
        ir.assert_structural_equal(After, Expected)

    def test_negative_step_unroll(self):
        """Negative step unroll(6, 0, -2) iterates i = 6, 4, 2 (3 iterations).

        Exercises both the ``step < 0`` trip-count / emit branches
        (unroll_loops_pass.cpp:99-101, 124-126) and the ``Neg(ConstInt)``
        negative-literal extraction in GetConstIntValue (lines 58-64): the
        parser represents the ``-2`` step as ``neg(ConstInt(2))``. The loop
        variable is substituted with each descending constant value, so the
        added literals must be 6, 4, 2 in that order.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                for i in pl.unroll(6, 0, -2):
                    # ``i`` is an INDEX loop var; cast before use as a scalar operand.
                    x = pl.add(x, pl.cast(i, pl.INT32))
                return pl.assemble(destination, x, [0])

        @pl.program
        class Expected:
            @pl.function(strict_ssa=True)
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                x_0: pl.Tensor[[64], pl.FP32] = pl.add(x, pl.cast(pl.const(6, pl.INDEX), pl.INT32))
                x_1: pl.Tensor[[64], pl.FP32] = pl.add(x_0, pl.cast(pl.const(4, pl.INDEX), pl.INT32))
                x_2: pl.Tensor[[64], pl.FP32] = pl.add(x_1, pl.cast(pl.const(2, pl.INDEX), pl.INT32))
                return pl.assemble(destination, x_2, [0])

        After = _unroll_and_ssa(Before)
        ir.assert_structural_equal(After, Expected)


class TestNestedLoops:
    """Tests for unrolling with nested loops."""

    def test_unroll_inside_regular_loop(self):
        """Unroll loop nested inside a regular pl.range() loop."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                n: pl.Scalar[pl.INT64],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                for j in pl.range(n):
                    for i in pl.unroll(2):
                        x = pl.add(x, 1.0)
                return pl.assemble(destination, x, [0])

        @pl.program
        class Expected:
            @pl.function(strict_ssa=True)
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                n: pl.Scalar[pl.INT64],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                for j, (x_iter,) in pl.range(n, init_values=(x,)):
                    x_0: pl.Tensor[[64], pl.FP32] = pl.add(x_iter, 1.0)
                    x_1: pl.Tensor[[64], pl.FP32] = pl.add(x_0, 1.0)
                    x_rv = pl.yield_(x_1)
                return pl.assemble(destination, x_rv, [0])

        After = _unroll_and_ssa(Before)
        ir.assert_structural_equal(After, Expected)

    def test_regular_loop_not_unrolled(self):
        """Regular (non-unroll) loops should remain unchanged."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                for i in pl.range(10):
                    x = pl.add(x, 1.0)
                return pl.assemble(destination, x, [0])

        After = passes.unroll_loops()(Before)
        ir.assert_structural_equal(After, Before)


class TestZeroTripLoop:
    """Tests for zero-trip unrolled loops."""

    def test_zero_trip(self):
        """Unroll loop with zero iterations produces empty body."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                for i in pl.unroll(0, 0, 1):
                    x = pl.add(x, 1.0)
                return pl.assemble(destination, x, [0])

        @pl.program
        class Expected:
            @pl.function(strict_ssa=True)
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                return pl.assemble(destination, x, [0])

        After = _unroll_and_ssa(Before)
        ir.assert_structural_equal(After, Expected)


class TestUnrollLimits:
    """Tests for the compile-time unroll trip-count limit."""

    def test_trip_count_exceeds_max_raises(self):
        """Trip count above kMaxUnrollIterations (1024) raises ValueError.

        unroll_loops_pass.cpp:102-106 rejects any loop whose computed trip
        count exceeds 1024. ``pl.unroll(2000)`` has trip count 2000 > 1024,
        so running the pass must raise rather than expand 2000 body copies.
        """

        @pl.program
        class Before:
            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                for i in pl.unroll(2000):
                    x = pl.add(x, 1.0)
                return x

        with pytest.raises(ValueError, match="exceeds maximum allowed"):
            passes.unroll_loops()(Before)


class TestParserValidation:
    """Tests for parser-level validation of pl.unroll()."""

    def test_unroll_with_init_values_roundtrips_but_cannot_be_unrolled(self):
        """SSA Unroll is representable IR, but violates UnrollLoops' input contract."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                for i, (acc,) in pl.unroll(3, init_values=(x,)):
                    updated = pl.add(acc, 1.0)
                    result = pl.yield_(updated)
                return pl.assemble(destination, result, [0])

        restored = pl.parse_program(python_print(Before, format=False))
        ir.assert_structural_equal(Before, restored)
        assert ir.structural_hash(Before) == ir.structural_hash(restored)
        with pytest.raises(InternalError, match="Unroll loops cannot have iter_args"):
            passes.unroll_loops()(restored)


class TestPrinterRoundTrip:
    """Tests for IR printing of unroll loops."""

    @pytest.mark.parametrize("bounds", ["4", "6, 0, -2", "0"])
    def test_ssa_unroll_nested_multiple_iter_args(self, bounds):
        """Nested SSA loops preserve carried values, attrs and signed/empty ranges."""
        before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function
    def main(self, x: pl.Scalar[pl.INDEX], y: pl.Scalar[pl.INDEX]) -> pl.Scalar[pl.INDEX]:
        for i in pl.unroll({bounds}, attrs={{"marker": 7}}):
            for j in pl.unroll(2):
                x = x + i
                y = y + j
        return x + y
""")
        after = passes.convert_to_ssa()(before)
        printed = python_print(after, format=False)
        assert printed.count("init_values=") == 2
        assert 'attrs={"marker": 7}' in printed
        restored = pl.parse_program(printed)
        ir.assert_structural_equal(after, restored)
        assert ir.structural_hash(after) == ir.structural_hash(restored)

    @pytest.mark.parametrize(
        ("header", "message"),
        [
            ("i in pl.unroll(4, init_values=(x,))", "target must be a tuple"),
            ("i, (a, b) in pl.unroll(4, init_values=(x,))", "Mismatch"),
            ("i, (a,) in pl.unroll(0, 4, 0, init_values=(x,))", "step cannot be zero"),
            ("i, (a,) in pl.unroll(x, init_values=(x,))", "constant integer bounds"),
        ],
    )
    def test_ssa_unroll_rejects_malformed_headers(self, header, message):
        """Text support retains loop binding and compile-time-bound validation."""
        with pytest.raises(ParserSyntaxError, match=message):
            pl.parse_program(f"""
@pl.program
class Invalid:
    @pl.function
    def main(self, x: pl.Scalar[pl.INDEX]) -> pl.Scalar[pl.INDEX]:
        for {header}:
            result = pl.yield_(x)
        return result
""")

    def test_unroll_iterator_accepts_init_values(self):
        """The Python helper agrees with the parsed transitional syntax."""
        iterator = pl.unroll(2, init_values=(3, 5))
        assert iterator.__next__() == (0, (3, 5))
        assert iterator.__next__() == (1, (3, 5))
        with pytest.raises(StopIteration):
            iterator.__next__()

    def test_unroll_prints_as_pl_unroll(self):
        """ForKind.Unroll should print as pl.unroll() in output."""

        @pl.program
        class Prog:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                for i in pl.unroll(3):
                    x = pl.add(x, 1.0)
                return pl.assemble(destination, x, [0])

        printed = python_print(Prog)
        assert "pl.unroll(" in printed


class TestCallAttrSubstitution:
    """Tests that Call attrs referencing the loop var are substituted on unroll."""

    def test_device_attr_substituted_on_single_iteration_unroll(self):
        """A ``device=`` attr (kAttrDevice) referencing the loop var must be
        substituted with the literal when a single-iteration loop is unrolled.

        Regression test: ``IRMutator::VisitExpr_(const CallPtr&)`` re-mutated a
        whitelist of ``Var``-typed dependency attrs during loop-var substitution
        but omitted ``kAttrDevice`` (an ``ExprPtr``-valued attr). At P==1 in a
        host-orchestration loop, this left ``device=r`` dangling to the
        now-unbound loop var after unrolling folded ``r`` -> ``0``, producing a
        ``NameError`` in generated orchestration code.
        """

        SIZE = 8

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.Orchestration)
            def chip_orch(self, out: pl.Out[pl.Tensor[[SIZE], pl.FP32]]) -> pl.Tensor[[SIZE], pl.FP32]:
                return out

            @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
            def host_orch(
                self,
                outputs: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
            ) -> pl.Tensor[[1, SIZE], pl.FP32]:
                for r in pl.unroll(1):
                    self.chip_orch(outputs[r], device=r)
                return outputs

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.Orchestration, strict_ssa=True)
            def chip_orch(self, out: pl.Out[pl.Tensor[[SIZE], pl.FP32]]) -> pl.Tensor[[SIZE], pl.FP32]:
                return out

            @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator, strict_ssa=True)
            def host_orch(
                self,
                outputs: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
            ) -> pl.Tensor[[1, SIZE], pl.FP32]:
                self.chip_orch(outputs[0], device=0)
                return outputs

        After = _unroll_and_ssa(Before)
        ir.assert_structural_equal(After, Expected)


class TestPipelineFallback:
    """Tests that unexpanded unroll loops survive non-codegen pipeline stages."""

    def test_unexpanded_unroll_survives_pipeline(self):
        """Skipping UnrollLoops should not crash through SSA/flatten/verifier pipeline."""

        @pl.program
        class Prog:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                for i in pl.unroll(3):
                    x = pl.add(x, 1.0)
                return pl.assemble(destination, x, [0])

        # Run SSA and verifier without UnrollLoops — this validates pipeline
        # robustness before backend codegen.
        result = passes.convert_to_ssa()(Prog)
        result = passes.flatten_call_expr()(result)
        result = passes.run_verifier()(result)
        assert result is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
