# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for FlattenCallExpr pass.

This pass flattens nested call expressions into three-address code by extracting
nested calls into temporary variables.

Tests use the Before/Expected pattern with @pl.program decorator.
Uses assert_structural_equal to compare pass output with expected IR.
"""

import pypto.language as pl
import pytest
from pypto import ir, passes
from pypto.language.parser import parse_program
from pypto.pypto_core import passes as _core_passes


def NormalizeIR(program):
    """Normalize Expected IR structure to match flatten_call_expr pass output.

    This is a test comparison utility, not a second pass under test.
    The flatten_call_expr pass internally applies normalize_stmt_structure
    before call expression flattening. Expected IR from the DSL must go
    through the same structural transformation for assert_structural_equal
    to succeed.
    """
    return passes.normalize_stmt_structure()(program)


def test_tensor_dim_in_loop_carried_type_stays_an_expression():
    """Type metadata must not acquire statement-local temporaries (#2951)."""

    @pl.program
    class Before:
        @pl.function
        def main(self, x: pl.Tensor[[8, 32], pl.FP32]):
            flat = pl.reshape(x, [pl.tensor.dim(x, 0) * 2, 16])
            for i, (acc,) in pl.range(2, init_values=(flat,)):
                result = pl.yield_(pl.add(pl.exp(acc), 1.0))
            return result

    after = passes.flatten_call_expr()(Before)
    before_func = next(iter(Before.functions.values()))
    after_func = next(iter(after.functions.values()))
    assert isinstance(before_func.body, ir.SeqStmts)
    assert isinstance(after_func.body, ir.SeqStmts)
    before_assign = before_func.body.stmts[0]
    assert isinstance(before_assign, ir.AssignStmt)
    before_flat = before_assign.var
    after_flat = next(
        stmt.var
        for stmt in after_func.body.stmts
        if isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint == "flat"
    )
    ir.assert_structural_equal(before_flat, after_flat)
    assert before_flat.unique_id == after_flat.unique_id
    assert "__FREE_VAR" not in ir.python_print(after)


def test_asymmetric_atomic_operands_keep_evaluation_order():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.SIMT)
        def main(self, buf: pl.InOut[pl.Tensor[[1], pl.INT32]]):
            one = pl.const(1, pl.INT32)
            two = pl.const(2, pl.INT32)
            result = pl.simt.atomic_exch(buf, (0,), one) - (pl.simt.atomic_exch(buf, (0,), two) + one)
            pl.simt.store(buf, (0,), result)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.SIMT)
        def main(self, buf: pl.InOut[pl.Tensor[[1], pl.INT32]]):
            one = pl.const(1, pl.INT32)
            two = pl.const(2, pl.INT32)
            t__tmp_v0 = pl.simt.atomic_exch(buf, (0,), one)
            t__tmp_v1 = pl.simt.atomic_exch(buf, (0,), two)
            result = t__tmp_v0 - (t__tmp_v1 + one)
            pl.simt.store(buf, (0,), result)

    # Deeper nesting on the right must not make its exchange execute first.
    after = passes.flatten_call_expr()(Before)
    ir.assert_structural_equal(after, NormalizeIR(Expected))


def test_tuple_projection_materializes_all_atomic_elements_in_order():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.SIMT)
        def main(self, buf: pl.InOut[pl.Tensor[[1], pl.INT32]]):
            one = pl.const(1, pl.INT32)
            two = pl.const(2, pl.INT32)
            result = (pl.simt.atomic_exch(buf, (0,), one), pl.simt.atomic_exch(buf, (0,), two) + one)[0]
            pl.simt.store(buf, (0,), result)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.SIMT)
        def main(self, buf: pl.InOut[pl.Tensor[[1], pl.INT32]]):
            one = pl.const(1, pl.INT32)
            two = pl.const(2, pl.INT32)
            t__tmp_v0 = pl.simt.atomic_exch(buf, (0,), one)
            t__tmp_v1 = pl.simt.atomic_exch(buf, (0,), two)
            result = (t__tmp_v0, t__tmp_v1 + one)[0]
            pl.simt.store(buf, (0,), result)

    # Both slots are evaluated before projection, including the unselected one.
    after = passes.flatten_call_expr()(Before)
    ir.assert_structural_equal(after, NormalizeIR(Expected))
    # Composite lowering may fold the projection only after calls are bound.
    ir.assert_structural_equal(passes.lower_composite_ops()(after), passes.lower_composite_ops()(Expected))


def test_asymmetric_range_operands_keep_evaluation_order():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.SIMT)
        def main(self, buf: pl.InOut[pl.Tensor[[1], pl.INT32]]):
            one = pl.const(1, pl.INT32)
            two = pl.const(2, pl.INT32)
            for i in pl.range(pl.simt.atomic_exch(buf, (0,), one), pl.simt.atomic_exch(buf, (0,), two) + one):
                pl.simt.store(buf, (0,), pl.cast(i, pl.INT32))

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.SIMT)
        def main(self, buf: pl.InOut[pl.Tensor[[1], pl.INT32]]):
            one = pl.const(1, pl.INT32)
            two = pl.const(2, pl.INT32)
            t__tmp_v0 = pl.simt.atomic_exch(buf, (0,), one)
            t__tmp_v1 = pl.simt.atomic_exch(buf, (0,), two)
            for i in pl.range(t__tmp_v0, t__tmp_v1 + one):
                pl.simt.store(buf, (0,), pl.cast(i, pl.INT32))

    ir.assert_structural_equal(passes.flatten_call_expr()(Before), NormalizeIR(Expected))


class TestFlattenCallInCallArgs:
    """Tests for flattening nested calls in call arguments."""

    def test_single_nested_call_in_args(self):
        """Test flattening a single nested call in arguments: mul(add(x, 1.0), 2.0)"""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                # Nested call: mul(add(x, 1.0), 2.0)
                result: pl.Tensor[[64], pl.FP32] = pl.mul(pl.add(x, 1.0), 2.0)
                stored = pl.assemble(destination, result, [0])
                return stored

        @pl.program
        class Expected:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                # Flattened: temp variable for inner call
                t__tmp_v0: pl.Tensor[[64], pl.FP32] = pl.add(x, 1.0)
                result: pl.Tensor[[64], pl.FP32] = pl.mul(t__tmp_v0, 2.0)
                stored = pl.assemble(destination, result, [0])
                return stored

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))

    def test_multiple_nested_calls_in_args(self):
        """Test flattening multiple nested calls: add(mul(x, 2.0), mul(y, 3.0))"""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                y: pl.Tensor[[64], pl.FP32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                # Multiple nested calls in args
                result: pl.Tensor[[64], pl.FP32] = pl.add(pl.mul(x, 2.0), pl.mul(y, 3.0))
                stored = pl.assemble(destination, result, [0])
                return stored

        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                y: pl.Tensor[[64], pl.FP32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                # Both nested calls extracted
                t__tmp_v0: pl.Tensor[[64], pl.FP32] = pl.mul(x, 2.0)
                t__tmp_v1: pl.Tensor[[64], pl.FP32] = pl.mul(y, 3.0)
                result: pl.Tensor[[64], pl.FP32] = pl.add(t__tmp_v0, t__tmp_v1)
                stored = pl.assemble(destination, result, [0])
                return stored

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))

    def test_deeply_nested_calls(self):
        """Test deeply nested calls: mul(add(exp(x), 1.0), 2.0)"""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                # Deeply nested: mul(add(exp(x), 1.0), 2.0)
                result: pl.Tensor[[64], pl.FP32] = pl.mul(pl.add(pl.exp(x), 1.0), 2.0)
                stored = pl.assemble(destination, result, [0])
                return stored

        @pl.program
        class Expected:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                # All nested calls extracted in order
                t__tmp_v0: pl.Tensor[[64], pl.FP32] = pl.exp(x)
                t__tmp_v1: pl.Tensor[[64], pl.FP32] = pl.add(t__tmp_v0, 1.0)
                result: pl.Tensor[[64], pl.FP32] = pl.mul(t__tmp_v1, 2.0)
                stored = pl.assemble(destination, result, [0])
                return stored

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))


class TestFlattenCallInBinaryExpr:
    """Tests for flattening calls in binary expression operands.

    Note: Currently tensor operations don't support scalar binary expressions with calls,
    so these tests verify the pass handles tensor operations correctly.
    """

    def test_call_in_left_operand(self):
        """Test call in left operand: add(mul(x, 2.0), x)"""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                # Nested call in left operand
                result: pl.Tensor[[64], pl.FP32] = pl.add(pl.mul(x, 2.0), x)
                stored = pl.assemble(destination, result, [0])
                return stored

        @pl.program
        class Expected:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                t__tmp_v0: pl.Tensor[[64], pl.FP32] = pl.mul(x, 2.0)
                result: pl.Tensor[[64], pl.FP32] = pl.add(t__tmp_v0, x)
                stored = pl.assemble(destination, result, [0])
                return stored

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))

    def test_call_in_right_operand(self):
        """Test call in right operand: add(x, exp(x))"""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                # Nested call in right operand
                result: pl.Tensor[[64], pl.FP32] = pl.add(x, pl.exp(x))
                stored = pl.assemble(destination, result, [0])
                return stored

        @pl.program
        class Expected:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                t__tmp_v0: pl.Tensor[[64], pl.FP32] = pl.exp(x)
                result: pl.Tensor[[64], pl.FP32] = pl.add(x, t__tmp_v0)
                stored = pl.assemble(destination, result, [0])
                return stored

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))

    def test_calls_in_both_operands(self):
        """Test calls in both operands: add(mul(x, 2.0), exp(x))"""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                # Nested calls in both operands
                result: pl.Tensor[[64], pl.FP32] = pl.add(pl.mul(x, 2.0), pl.exp(x))
                stored = pl.assemble(destination, result, [0])
                return stored

        @pl.program
        class Expected:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                t__tmp_v0: pl.Tensor[[64], pl.FP32] = pl.mul(x, 2.0)
                t__tmp_v1: pl.Tensor[[64], pl.FP32] = pl.exp(x)
                result: pl.Tensor[[64], pl.FP32] = pl.add(t__tmp_v0, t__tmp_v1)
                stored = pl.assemble(destination, result, [0])
                return stored

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))


class TestFlattenCallInUnaryExpr:
    """Tests for flattening calls in unary-like expression operands."""

    def test_call_in_unary_operand(self):
        """Test call in unary-like expression: exp(exp(x))"""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                # Unary-like operation with nested call: exp(exp(x))
                result: pl.Tensor[[64], pl.FP32] = pl.exp(pl.exp(x))
                stored = pl.assemble(destination, result, [0])
                return stored

        @pl.program
        class Expected:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                t__tmp_v0: pl.Tensor[[64], pl.FP32] = pl.exp(x)
                result: pl.Tensor[[64], pl.FP32] = pl.exp(t__tmp_v0)
                stored = pl.assemble(destination, result, [0])
                return stored

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))


class TestFlattenCallInIfCondition:
    """Tests for flattening calls in if statement conditions.

    Note: In the current DSL, if conditions use scalar comparisons, not calls.
    This test ensures the pass handles if statements correctly.
    """

    def test_if_with_nested_calls_in_branches(self):
        """Test nested calls inside if branches"""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                result: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                for i in pl.range(10):
                    if i > 5:
                        # Nested call in then branch
                        result = pl.add(pl.mul(result, 2.0), 1.0)
                stored = pl.assemble(destination, result, [0])
                return stored

        @pl.program
        class Expected:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                result: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                for i in pl.range(10):
                    if i > 5:
                        t__tmp_v0: pl.Tensor[[64], pl.FP32] = pl.mul(result, 2.0)
                        result = pl.add(t__tmp_v0, 1.0)
                stored = pl.assemble(destination, result, [0])
                return stored

        After = passes.flatten_call_expr()(passes.convert_to_ssa()(Before))
        ir.assert_structural_equal(After, NormalizeIR(passes.convert_to_ssa()(Expected)))

    def test_nested_calls_before_and_after_if(self):
        """Test nested calls before and after if statement

        This test verifies that temporary variables are correctly inserted when:
        1. There's a nested call before an if statement
        2. There's a nested call after the if statement
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                y: pl.Tensor[[64], pl.FP32],
                z: pl.Tensor[[64], pl.FP32],
                b: pl.Tensor[[64], pl.FP32],
                c: pl.Tensor[[64], pl.FP32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                result: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                # Nested call before if
                x: pl.Tensor[[64], pl.FP32] = pl.mul(pl.add(y, 1.0), z)
                for i in pl.range(10):
                    if i > 5:
                        _result: pl.Tensor[[64], pl.FP32] = pl.add(result, 1.0)
                # Nested call after if
                a: pl.Tensor[[64], pl.FP32] = pl.mul(pl.add(b, 2.0), c)
                stored = pl.assemble(destination, pl.add(x, a), [0])
                return stored

        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                y: pl.Tensor[[64], pl.FP32],
                z: pl.Tensor[[64], pl.FP32],
                b: pl.Tensor[[64], pl.FP32],
                c: pl.Tensor[[64], pl.FP32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                result: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                # Flattened: temp variable for first nested call
                t__tmp_v0: pl.Tensor[[64], pl.FP32] = pl.add(y, 1.0)
                x: pl.Tensor[[64], pl.FP32] = pl.mul(t__tmp_v0, z)
                for i in pl.range(10):
                    if i > 5:
                        _result: pl.Tensor[[64], pl.FP32] = pl.add(result, 1.0)
                # Flattened: temp variable for second nested call
                t__tmp_v1: pl.Tensor[[64], pl.FP32] = pl.add(b, 2.0)
                a: pl.Tensor[[64], pl.FP32] = pl.mul(t__tmp_v1, c)
                t__tmp_v2: pl.Tensor[[64], pl.FP32] = pl.add(x, a)
                stored = pl.assemble(destination, t__tmp_v2, [0])
                return stored

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))

    def test_if_with_get_block_idx_in_condition(self):
        """Test get_block_idx call in if condition"""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, a: pl.Tensor[[64, 64], pl.FP32], output: pl.Out[pl.Tensor[[64, 64], pl.FP32]]
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                # get_block_idx() in if condition
                if pl.tile.get_block_idx() < 10:
                    tile: pl.Tile[[32, 32], pl.FP32] = pl.tile.load(a, offsets=[0, 0], shapes=[32, 32])
                    pl.tile.store(tile, offsets=[0, 0], output_tensor=output)
                return output

        @pl.program
        class Expected:
            @pl.function
            def main(
                self, a: pl.Tensor[[64, 64], pl.FP32], output: pl.Out[pl.Tensor[[64, 64], pl.FP32]]
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t__tmp_v0: pl.Scalar[pl.INDEX] = pl.tile.get_block_idx()
                if t__tmp_v0 < 10:
                    tile: pl.Tile[[32, 32], pl.FP32] = pl.tile.load(a, offsets=[0, 0], shapes=[32, 32])
                    pl.tile.store(tile, offsets=[0, 0], output_tensor=output)
                return output

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))


class TestFlattenCallInWhileCondition:
    """Tests for flattening calls in WhileStmt conditions.

    The WhileStmt visitor (flatten_call_expr_pass.cpp:302-326) visits the
    condition, then saves any extracted temporaries as ``condition_pending``
    and restores them for the parent ``SeqStmts`` so they land *before* the
    while loop. A nested call in the condition therefore hoists to a sibling
    statement preceding the ``for ... in pl.while_(...)`` node, leaving the
    iter-arg / yield machinery untouched (the visitor only rewrites
    ``condition_`` and ``body_`` via MutableCopy).
    """

    def test_poll_uses_initial_and_yielded_indices(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.AIV, strict_ssa=True)
            def main(self, flags: pl.Tensor[[8], pl.INT32], start: pl.Scalar[pl.INDEX]):
                for (i,) in pl.while_(init_values=(start,)):
                    pl.cond(
                        pl.tensor.read(flags, i, cache=pl.CachePolicy.DCACHE_BYPASS) == pl.const(0, pl.INT32)
                    )
                    next_i = (i + 1) % 8
                    i = pl.yield_(next_i)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIV, strict_ssa=True)
            def main(self, flags: pl.Tensor[[8], pl.INT32], start: pl.Scalar[pl.INDEX]):
                first = pl.tensor.read(flags, start, cache=pl.CachePolicy.DCACHE_BYPASS)
                initial = first == pl.const(0, pl.INT32)
                for i, poll in pl.while_(init_values=(start, initial)):
                    pl.cond(poll)
                    next_i = (i + 1) % 8
                    value = pl.tensor.read(flags, next_i, cache=pl.CachePolicy.DCACHE_BYPASS)
                    again = value == pl.const(0, pl.INT32)
                    i, poll = pl.yield_(next_i, again)

        after = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(after, NormalizeIR(Expected))

    def test_nested_call_in_while_condition(self):
        """`pl.cond(get_block_idx() < 10)` hoists the call before the while loop.

        The condition is a ``Lt`` whose left operand is the ``get_block_idx()``
        Call. ProcessBinaryExpr extracts that operand into ``t__tmp_v0``; the
        WhileStmt visitor surfaces it to the enclosing SeqStmts so it sits as a
        sibling before the loop, and the condition becomes ``t__tmp_v0 < 10``.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore, strict_ssa=True)
            def main(
                self, x_0: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                n: pl.Scalar[pl.INT64] = 0
                for cnt, x_iter in pl.while_(init_values=(n, x_0)):
                    pl.cond(pl.tile.get_block_idx() < 10)
                    y: pl.Tensor[[64], pl.FP32] = pl.add(x_iter, x_iter)
                    c2: pl.Scalar[pl.INT64] = cnt + 1
                    cnt, x_iter = pl.yield_(c2, y)
                stored = pl.assemble(destination, x_iter, [0])
                return stored

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, strict_ssa=True)
            def main(
                self, x_0: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                n: pl.Scalar[pl.INT64] = 0
                # get_block_idx() hoisted to a sibling before the while loop.
                t__tmp_v0: pl.Scalar[pl.INDEX] = pl.tile.get_block_idx()
                for cnt, x_iter in pl.while_(init_values=(n, x_0)):
                    pl.cond(t__tmp_v0 < 10)
                    y: pl.Tensor[[64], pl.FP32] = pl.add(x_iter, x_iter)
                    c2: pl.Scalar[pl.INT64] = cnt + 1
                    cnt, x_iter = pl.yield_(c2, y)
                stored = pl.assemble(destination, x_iter, [0])
                return stored

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))


@pytest.mark.parametrize(
    "condition",
    [
        "pl.simt.vote_any(n > 0)",
        "pl.simt.vote_any(pl.simt.shuffle_idx(n, 0) > 0)",
        "pl.simt.vote_ballot(n > 0) != 0",
        "not pl.simt.vote_all(n <= 0)",
    ],
)
def test_simt_while_condition_keeps_calls_in_loop(condition):
    """Condition calls use loop IterArgs and must execute on every check."""
    before = parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.SIMT)
    def helper(self, dst: pl.InOut[pl.Tensor[[32], pl.INT32]]):
        n = pl.simt.lane_id()
        while {condition}:
            pl.simt.store(dst, (n,), pl.cast(pl.simt.redux_max(n) + 1, pl.INT32))
            n = pl.cast(n - 1, pl.INT32)
        return
""")
    before = passes.convert_to_ssa()(before)
    props = _core_passes.IRPropertySet()
    props.insert(_core_passes.IRProperty.NoNestedCalls)
    # Exempting conditions must not also exempt nested calls in the body.
    assert _core_passes.PropertyVerifierRegistry.verify(props, before)
    after = passes.flatten_call_expr()(before)
    props.insert(_core_passes.IRProperty.SSAForm)
    props.insert(_core_passes.IRProperty.UseAfterDef)
    assert not _core_passes.PropertyVerifierRegistry.verify(props, after)

    def condition_of(program):
        loops = []

        class Collector(ir.IRVisitor):
            def visit_while_stmt(self, op):
                loops.append(op)
                super().visit_while_stmt(op)

        Collector().visit_program(program)
        assert len(loops) == 1
        return loops[0].condition

    ir.assert_structural_equal(condition_of(before), condition_of(after))


class TestFlattenCallInForRange:
    """Tests for flattening calls in for loop bodies.

    Note: In the current DSL, for loop range expressions use constants/scalars, not calls.
    This test ensures the pass handles for loops correctly.
    """

    def test_nested_calls_in_for_body(self):
        """Test nested calls inside for loop body"""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                result: pl.Tensor[[64], pl.FP32] = x
                for i in pl.range(10):
                    # Nested call in loop body
                    result = pl.mul(pl.add(result, 1.0), 2.0)
                stored = pl.assemble(destination, result, [0])
                return stored

        @pl.program
        class Expected:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                result: pl.Tensor[[64], pl.FP32] = x
                for i in pl.range(10):
                    t__tmp_v0: pl.Tensor[[64], pl.FP32] = pl.add(result, 1.0)
                    result = pl.mul(t__tmp_v0, 2.0)
                stored = pl.assemble(destination, result, [0])
                return stored

        After = passes.flatten_call_expr()(passes.convert_to_ssa()(Before))
        ir.assert_structural_equal(After, NormalizeIR(passes.convert_to_ssa()(Expected)))

    def test_single_statement_for_body_hoists_into_body(self):
        """Regression for issue #1708.

        A for-loop whose body is a *single* statement (here a void call whose
        args are rank slices) is NOT a SeqStmts. The ForStmt visitor used to
        clear/restore ``pending_stmts_`` around the body, discarding any temps
        hoisted while visiting that single statement — the slices became
        undefined free vars and later distributed codegen referenced
        ``tensors["t__tmp_v*"]`` without materializing them (runtime KeyError).
        FlattenScopeBody now wraps the body + its pending stmts into a SeqStmts
        so the hoisted slice assigns land inside the loop body.
        """

        @pl.program
        class Before:
            @pl.function
            def child(
                self, a: pl.Tensor[[16, 32], pl.FP32], b: pl.Out[pl.Tensor[[16, 32], pl.FP32]]
            ) -> pl.Tensor[[16, 32], pl.FP32]:
                b = pl.add(a, 1.0)
                return b

            @pl.function
            def main(
                self, x: pl.Tensor[[2, 16, 32], pl.FP32], y: pl.Out[pl.Tensor[[2, 16, 32], pl.FP32]]
            ) -> pl.Tensor[[2, 16, 32], pl.FP32]:
                for r in pl.range(2):
                    # Single-statement (non-SeqStmts) loop body; both args are
                    # rank slices that must be hoisted into the body.
                    self.child(x[r], y[r])
                return y

        @pl.program
        class Expected:
            @pl.function
            def child(
                self, a: pl.Tensor[[16, 32], pl.FP32], b: pl.Out[pl.Tensor[[16, 32], pl.FP32]]
            ) -> pl.Tensor[[16, 32], pl.FP32]:
                b = pl.add(a, 1.0)
                return b

            @pl.function
            def main(
                self, x: pl.Tensor[[2, 16, 32], pl.FP32], y: pl.Out[pl.Tensor[[2, 16, 32], pl.FP32]]
            ) -> pl.Tensor[[2, 16, 32], pl.FP32]:
                for r in pl.range(2):
                    t__tmp_v0: pl.Tensor[[16, 32], pl.FP32] = x[r]
                    t__tmp_v1: pl.Tensor[[16, 32], pl.FP32] = y[r]
                    self.child(t__tmp_v0, t__tmp_v1)
                return y

        After = passes.flatten_call_expr()(passes.convert_to_ssa()(Before))
        ir.assert_structural_equal(After, NormalizeIR(passes.convert_to_ssa()(Expected)))

    def test_for_with_get_block_idx_in_range(self):
        """Test get_block_idx call in for range expression"""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, a: pl.Tensor[[64, 64], pl.FP32], output: pl.Out[pl.Tensor[[64, 64], pl.FP32]]
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                # get_block_idx() in for range
                for _i in pl.range(pl.tile.get_block_idx()):
                    tile: pl.Tile[[32, 32], pl.FP32] = pl.tile.load(a, offsets=[0, 0], shapes=[32, 32])
                    pl.tile.store(tile, offsets=[0, 0], output_tensor=output)
                return output

        @pl.program
        class Expected:
            @pl.function
            def main(
                self, a: pl.Tensor[[64, 64], pl.FP32], output: pl.Out[pl.Tensor[[64, 64], pl.FP32]]
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t__tmp_v0: pl.Scalar[pl.INDEX] = pl.tile.get_block_idx()
                for _i in pl.range(t__tmp_v0):
                    tile: pl.Tile[[32, 32], pl.FP32] = pl.tile.load(a, offsets=[0, 0], shapes=[32, 32])
                    pl.tile.store(tile, offsets=[0, 0], output_tensor=output)
                return output

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))

    def test_for_with_calls_in_start_and_step(self):
        """Calls in for-range start and step are both hoisted before the loop.

        The ForStmt visitor (flatten_call_expr_pass.cpp:266-300) visits
        ``start``, ``stop``, ``step`` in that order and extracts any Call into a
        temp. Here ``start = get_block_idx()`` and ``step = get_block_num()``
        are calls (``stop = 10`` is a constant), so two temps are emitted in
        start-then-step order before the loop: ``t__tmp_v0`` for start,
        ``t__tmp_v1`` for step.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self, a: pl.Tensor[[64, 64], pl.FP32], output: pl.Out[pl.Tensor[[64, 64], pl.FP32]]
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                for _i in pl.range(pl.tile.get_block_idx(), 10, pl.tile.get_block_num()):
                    tile: pl.Tile[[32, 32], pl.FP32] = pl.tile.load(a, offsets=[0, 0], shapes=[32, 32])
                    pl.tile.store(tile, offsets=[0, 0], output_tensor=output)
                return output

        @pl.program
        class Expected:
            @pl.function
            def main(
                self, a: pl.Tensor[[64, 64], pl.FP32], output: pl.Out[pl.Tensor[[64, 64], pl.FP32]]
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t__tmp_v0: pl.Scalar[pl.INDEX] = pl.tile.get_block_idx()
                t__tmp_v1: pl.Scalar[pl.INDEX] = pl.tile.get_block_num()
                for _i in pl.range(t__tmp_v0, 10, t__tmp_v1):
                    tile: pl.Tile[[32, 32], pl.FP32] = pl.tile.load(a, offsets=[0, 0], shapes=[32, 32])
                    pl.tile.store(tile, offsets=[0, 0], output_tensor=output)
                return output

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))


class TestFlattenComplexNesting:
    """Tests for complex nesting scenarios."""

    def test_nested_control_flow_with_calls(self):
        """Test nested control flow with multiple call sites"""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                result: pl.Tensor[[64], pl.FP32] = x
                for i in pl.range(5):
                    temp: pl.Tensor[[64], pl.FP32] = pl.add(pl.mul(result, 2.0), pl.exp(x))
                    if i > 2:
                        result = temp
                    else:
                        result = pl.add(temp, 1.0)
                stored = pl.assemble(destination, result, [0])
                return stored

        @pl.program
        class Expected:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                result: pl.Tensor[[64], pl.FP32] = x
                for i in pl.range(5):
                    t__tmp_v0: pl.Tensor[[64], pl.FP32] = pl.mul(result, 2.0)
                    t__tmp_v1: pl.Tensor[[64], pl.FP32] = pl.exp(x)
                    temp: pl.Tensor[[64], pl.FP32] = pl.add(t__tmp_v0, t__tmp_v1)
                    if i > 2:
                        result = temp
                    else:
                        result = pl.add(temp, 1.0)
                stored = pl.assemble(destination, result, [0])
                return stored

        After = passes.flatten_call_expr()(passes.convert_to_ssa()(Before))
        ir.assert_structural_equal(After, NormalizeIR(passes.convert_to_ssa()(Expected)))

    def test_multiple_statements_with_nested_calls(self):
        """Test multiple statements with nested calls"""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                a: pl.Tensor[[64], pl.FP32] = pl.add(pl.mul(x, 2.0), 1.0)
                b: pl.Tensor[[64], pl.FP32] = pl.mul(pl.add(a, 3.0), 4.0)
                c: pl.Tensor[[64], pl.FP32] = pl.add(pl.exp(b), pl.exp(a))
                stored = pl.assemble(destination, c, [0])
                return stored

        @pl.program
        class Expected:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                t__tmp_v0: pl.Tensor[[64], pl.FP32] = pl.mul(x, 2.0)
                a: pl.Tensor[[64], pl.FP32] = pl.add(t__tmp_v0, 1.0)
                t__tmp_v1: pl.Tensor[[64], pl.FP32] = pl.add(a, 3.0)
                b: pl.Tensor[[64], pl.FP32] = pl.mul(t__tmp_v1, 4.0)
                t__tmp_v2: pl.Tensor[[64], pl.FP32] = pl.exp(b)
                t__tmp_v3: pl.Tensor[[64], pl.FP32] = pl.exp(a)
                c: pl.Tensor[[64], pl.FP32] = pl.add(t__tmp_v2, t__tmp_v3)
                stored = pl.assemble(destination, c, [0])
                return stored

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))


class TestFlattenAlreadyFlat:
    """Tests for IR that is already flat (no nested calls)."""

    def test_already_flat_code(self):
        """Test that already flat code is unchanged"""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                a: pl.Tensor[[64], pl.FP32] = pl.add(x, 1.0)
                b: pl.Tensor[[64], pl.FP32] = pl.mul(a, 2.0)
                c: pl.Tensor[[64], pl.FP32] = pl.exp(b)
                stored = pl.assemble(destination, c, [0])
                return stored

        @pl.program
        class Expected:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                a: pl.Tensor[[64], pl.FP32] = pl.add(x, 1.0)
                b: pl.Tensor[[64], pl.FP32] = pl.mul(a, 2.0)
                c: pl.Tensor[[64], pl.FP32] = pl.exp(b)
                stored = pl.assemble(destination, c, [0])
                return stored

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))

    def test_no_calls_at_all(self):
        """Test IR with no operation calls"""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                stored = pl.assemble(destination, x, [0])
                return stored

        @pl.program
        class Expected:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                stored = pl.assemble(destination, x, [0])
                return stored

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))


class TestFlattenPreservesFuncType:
    """Tests that flatten_call_expr preserves func_type_ on functions."""

    def test_preserve_orchestration_func_type(self):
        """func_type=Orchestration is preserved after flattening."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                result: pl.Tensor[[64], pl.FP32] = pl.mul(pl.add(x, 1.0), 2.0)
                stored = pl.assemble(destination, result, [0])
                return stored

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                tmp0: pl.Tensor[[64], pl.FP32] = pl.tensor.adds(x, 1.0)
                result: pl.Tensor[[64], pl.FP32] = pl.tensor.muls(tmp0, 2.0)
                stored = pl.assemble(destination, result, [0])
                return stored

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_preserve_incore_func_type(self):
        """func_type=InCore is preserved after flattening."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                result: pl.Tensor[[64], pl.FP32] = pl.mul(pl.add(x, 1.0), 2.0)
                stored = pl.assemble(destination, result, [0])
                return stored

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                tmp0: pl.Tensor[[64], pl.FP32] = pl.tensor.adds(x, 1.0)
                result: pl.Tensor[[64], pl.FP32] = pl.tensor.muls(tmp0, 2.0)
                stored = pl.assemble(destination, result, [0])
                return stored

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, Expected)


class TestFlattenPreservesAttrs:
    """Tests that flatten_call_expr preserves Submit.deps when rewriting args.

    A ``pl.submit(..., deps=[tid, ...])`` lowers to an ``ir.Submit`` whose
    typed ``deps_`` field carries the producer TaskIds. FlattenCallExpr
    rebuilds the Submit when it hoists nested arg expressions to fresh
    temporaries; the rebuild must keep ``deps_`` intact, otherwise codegen
    never emits the ``params.set_dependencies(arr, count)`` call and the
    user's explicit dep wiring is silently lost.
    """

    def test_submit_deps_survive_arg_flatten(self):
        instruments: list[_core_passes.PassInstrument] = [
            _core_passes.VerificationInstrument(_core_passes.VerificationMode.BEFORE_AND_AFTER)
        ]
        ctx = _core_passes.PassContext(instruments)

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def k1(
                self, x: pl.Tensor[[64], pl.FP32], out: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                return pl.assemble(out, x, [0])

            @pl.function(type=pl.FunctionType.InCore)
            def k2(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[32], pl.FP32]],
            ) -> pl.Tensor[[32], pl.FP32]:
                return out

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.manual_scope():
                    k1_out = pl.create_tensor([64], dtype=pl.FP32)
                    a, a_tid = pl.submit(self.k1, x, k1_out)
                    # Inline `pl.slice(...)` arg forces FlattenCallExpr to rebuild
                    # the k2 Submit. The deps=[a_tid] kwarg attaches the dep on
                    # Submit::deps_ which must survive the rebuild.
                    _b, _ = pl.submit(self.k2, x, pl.slice(out, [32], [0]), deps=[a_tid])
                return out

        with ctx:
            After = passes.flatten_call_expr()(Prog)
        fn = After.get_function("main")
        assert fn is not None, "main function must exist after flatten_call_expr"

        def find_k2_submit(stmt):
            if isinstance(stmt, ir.SeqStmts):
                for s in stmt.stmts:
                    r = find_k2_submit(s)
                    if r is not None:
                        return r
            elif isinstance(stmt, ir.RuntimeScopeStmt):
                return find_k2_submit(stmt.body)
            elif isinstance(stmt, ir.AssignStmt):
                v = stmt.value
                if isinstance(v, ir.Submit) and v.op.name == "k2":
                    return v
            return None

        k2_submit = find_k2_submit(fn.body)
        assert k2_submit is not None, "expected the k2 pl.submit in the manual scope"
        assert len(k2_submit.deps) == 1, (
            f"Submit.deps dropped after FlattenCallExpr; got {list(k2_submit.deps)!r}"
        )

    def test_nested_call_arg_in_submit_is_flattened(self):
        """A nested Call passed as a Submit arg should be hoisted to a temp.

        The pass doc rule #1 states "Call arguments cannot be calls", and
        ``.claude/rules/pass-submit-awareness.md`` rule #1 requires Submit to be
        walked like Call. The semantically-correct output therefore hoists the
        ``pl.slice(out, [32], [0])`` arg of the ``k2`` submit into ``t__tmp_v0``
        before the submit, exactly as a plain ``Call`` arg would be flattened.

        Regression test for #1615: FlattenCallExpr's ``VisitExpr_(SubmitPtr)``
        hoists nested Call/Submit args of a Submit to temps (preserving
        ``deps_``), just as ``VisitExpr_(CallPtr)`` does for a Call.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def k2(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[32], pl.FP32]],
            ) -> pl.Tensor[[32], pl.FP32]:
                return out

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.manual_scope():
                    _b, _ = pl.submit(self.k2, x, pl.slice(out, [32], [0]))
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def k2(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[32], pl.FP32]],
            ) -> pl.Tensor[[32], pl.FP32]:
                return out

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.manual_scope():
                    # Nested slice() Call hoisted to a temp before the submit.
                    t__tmp_v0: pl.Tensor[[32], pl.FP32] = pl.slice(out, [32], [0])
                    _b, _ = pl.submit(self.k2, x, t__tmp_v0)
                return out

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))


class TestFlattenCallInScopeStmt:
    """Tests for flattening nested calls inside ScopeStmt (pl.incore / pl.at) blocks.

    Verifies that extracted temporaries stay inside the enclosing scope,
    preventing tensor ops from being hoisted outside incore/at blocks.
    Regression tests for issue #941.
    """

    def test_nested_call_inside_at_core_group(self):
        """Test that nested call inside pl.at(level=CORE_GROUP) keeps temp inside the scope."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.at(level=pl.Level.CORE_GROUP):
                    result: pl.Tensor[[64], pl.FP32] = pl.mul(pl.add(x, 1.0), 2.0)
                stored = pl.assemble(destination, result, [0])
                return stored

        @pl.program
        class Expected:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.at(level=pl.Level.CORE_GROUP):
                    t__tmp_v0: pl.Tensor[[64], pl.FP32] = pl.add(x, 1.0)
                    result: pl.Tensor[[64], pl.FP32] = pl.mul(t__tmp_v0, 2.0)
                stored = pl.assemble(destination, result, [0])
                return stored

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))

    def test_multiple_nested_calls_inside_scope(self):
        """Test multiple nested calls inside a scope block preserve ordering."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.at(level=pl.Level.CORE_GROUP):
                    a: pl.Tensor[[64], pl.FP32] = pl.add(pl.mul(x, 2.0), 1.0)
                    b: pl.Tensor[[64], pl.FP32] = pl.mul(pl.add(a, 3.0), 4.0)
                stored = pl.assemble(destination, b, [0])
                return stored

        @pl.program
        class Expected:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.at(level=pl.Level.CORE_GROUP):
                    t__tmp_v0: pl.Tensor[[64], pl.FP32] = pl.mul(x, 2.0)
                    a: pl.Tensor[[64], pl.FP32] = pl.add(t__tmp_v0, 1.0)
                    t__tmp_v1: pl.Tensor[[64], pl.FP32] = pl.add(a, 3.0)
                    b: pl.Tensor[[64], pl.FP32] = pl.mul(t__tmp_v1, 4.0)
                stored = pl.assemble(destination, b, [0])
                return stored

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))

    def test_nested_scope_blocks(self):
        """Test nested scope blocks keep temporaries in the correct inner scope."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                y: pl.Tensor[[64], pl.FP32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                a: pl.Tensor[[64], pl.FP32] = pl.mul(pl.add(x, 1.0), 2.0)
                with pl.at(level=pl.Level.CORE_GROUP):
                    b: pl.Tensor[[64], pl.FP32] = pl.add(pl.exp(y), 3.0)
                stored = pl.assemble(destination, pl.add(a, b), [0])
                return stored

        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                y: pl.Tensor[[64], pl.FP32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t__tmp_v0: pl.Tensor[[64], pl.FP32] = pl.add(x, 1.0)
                a: pl.Tensor[[64], pl.FP32] = pl.mul(t__tmp_v0, 2.0)
                with pl.at(level=pl.Level.CORE_GROUP):
                    t__tmp_v1: pl.Tensor[[64], pl.FP32] = pl.exp(y)
                    b: pl.Tensor[[64], pl.FP32] = pl.add(t__tmp_v1, 3.0)
                t__tmp_v2: pl.Tensor[[64], pl.FP32] = pl.add(a, b)
                stored = pl.assemble(destination, t__tmp_v2, [0])
                return stored

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))

    def test_scope_inside_for_loop_with_nested_calls(self):
        """Test scope block inside a for loop with nested calls."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                result: pl.Tensor[[64], pl.FP32] = x
                for _i in pl.range(10):
                    with pl.at(level=pl.Level.CORE_GROUP):
                        result = pl.mul(pl.add(result, 1.0), 2.0)
                stored = pl.assemble(destination, result, [0])
                return stored

        @pl.program
        class Expected:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                result: pl.Tensor[[64], pl.FP32] = x
                for _i in pl.range(10):
                    with pl.at(level=pl.Level.CORE_GROUP):
                        t__tmp_v0: pl.Tensor[[64], pl.FP32] = pl.add(result, 1.0)
                        result = pl.mul(t__tmp_v0, 2.0)
                stored = pl.assemble(destination, result, [0])
                return stored

        After = passes.flatten_call_expr()(passes.convert_to_ssa()(Before))
        ir.assert_structural_equal(After, NormalizeIR(passes.convert_to_ssa()(Expected)))

    def test_deeply_nested_call_inside_scope(self):
        """Test deeply nested calls inside scope: mul(add(exp(x), 1.0), 2.0)"""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.at(level=pl.Level.CORE_GROUP):
                    result: pl.Tensor[[64], pl.FP32] = pl.mul(pl.add(pl.exp(x), 1.0), 2.0)
                stored = pl.assemble(destination, result, [0])
                return stored

        @pl.program
        class Expected:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.at(level=pl.Level.CORE_GROUP):
                    t__tmp_v0: pl.Tensor[[64], pl.FP32] = pl.exp(x)
                    t__tmp_v1: pl.Tensor[[64], pl.FP32] = pl.add(t__tmp_v0, 1.0)
                    result: pl.Tensor[[64], pl.FP32] = pl.mul(t__tmp_v1, 2.0)
                stored = pl.assemble(destination, result, [0])
                return stored

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))


class TestFlattenCallInClusterScope:
    """Tests for flattening nested calls inside a Cluster scope body.

    ``with pl.cluster():`` lowers to a ``ClusterScopeStmt``. The scope visitor
    (flatten_call_expr_pass.cpp:399-404) delegates to the shared
    ``FlattenScopeBody`` helper (lines 364-382), which keeps extracted
    temporaries *inside* the scope body (mirroring the ``pl.at()`` behaviour)
    so execution-context boundaries are preserved. The sibling Spmd scope
    visitor (lines 414-420) reuses the same helper and is covered by
    ``test_nested_call_inside_spmd_scope`` below.
    """

    def test_nested_call_inside_cluster_scope(self):
        """Nested call directly in a ``pl.cluster()`` body keeps its temp inside.

        ``mul(add(x, 1.0), 2.0)`` flattens to ``t__tmp_v0 = add(x, 1.0)`` then
        ``result = mul(t__tmp_v0, 2.0)``, both staying inside the cluster scope
        (FlattenScopeBody, lines 364-382 + 399-404).
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.cluster():
                    result: pl.Tensor[[64], pl.FP32] = pl.mul(pl.add(x, 1.0), 2.0)
                stored = pl.assemble(destination, result, [0])
                return stored

        @pl.program
        class Expected:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.cluster():
                    t__tmp_v0: pl.Tensor[[64], pl.FP32] = pl.add(x, 1.0)
                    result: pl.Tensor[[64], pl.FP32] = pl.mul(t__tmp_v0, 2.0)
                stored = pl.assemble(destination, result, [0])
                return stored

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))

    def test_nested_call_inside_spmd_scope(self):
        """A nested call arg in a ``pl.spmd()`` dispatch body keeps its temp inside.

        The hoisted temporary leaves the SPMD body with two statements. That is a
        *dispatch* body — the per-block work is in the callee, which reads the block
        index internally — so it stays unwrapped (no ``InCoreScopeStmt``) and remains
        expressible in the ``with pl.spmd(...)`` surface syntax.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def worker(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.at(level=pl.Level.CORE_GROUP):
                    out = pl.add(x, x)
                return out

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.spmd(4):
                    out = self.worker(pl.add(x, 1.0), out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def worker(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.at(level=pl.Level.CORE_GROUP):
                    out = pl.add(x, x)
                return out

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.spmd(4):
                    t__tmp_v0: pl.Tensor[[64], pl.FP32] = pl.add(x, 1.0)
                    out = self.worker(t__tmp_v0, out)
                return out

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))


class TestFlattenCallInReturn:
    """Tests for flattening Call expressions that appear directly inside ReturnStmt.

    Regression tests for issue #1394: `return some_call(...)` (no intermediate
    variable) used to leave a ReturnStmt-wrapped Call untouched, and the
    OrchestrationCodegen's ReturnStmt visitor is a no-op — so the kernel
    dispatch was silently dropped from generated chip orchestration code.
    """

    def test_single_call_in_return(self):
        """`return pl.add(x, 1.0)` is rewritten to bind the call to a temp first."""

        @pl.program
        class Before:
            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                return pl.add(x, 1.0)

        @pl.program
        class Expected:
            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                t__tmp_v0: pl.Tensor[[64], pl.FP32] = pl.add(x, 1.0)
                return t__tmp_v0

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))

    def test_nested_call_in_return(self):
        """`return pl.mul(pl.add(x, 1.0), 2.0)` extracts both calls into temps."""

        @pl.program
        class Before:
            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                return pl.mul(pl.add(x, 1.0), 2.0)

        @pl.program
        class Expected:
            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                t__tmp_v0: pl.Tensor[[64], pl.FP32] = pl.add(x, 1.0)
                t__tmp_v1: pl.Tensor[[64], pl.FP32] = pl.mul(t__tmp_v0, 2.0)
                return t__tmp_v1

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))


class TestFlattenCallInYield:
    """Tests for flattening Call expressions that appear directly in yield values.

    Regression tests for issue #2229: `pl.yield_(some_call(...))` (no intermediate
    variable) used to leave a yielded Call untouched. Passes that rewrite
    operations walk top-level AssignStmt/EvalStmt, so they silently skipped it — a
    `tensor.add` carried by a loop stayed `tensor.add` through
    ConvertTensorToTileOps while its operands became Tiles, and the tensor-level
    type check then rejected its own operand.
    """

    def test_single_call_in_for_yield(self):
        """`pl.yield_(pl.add(acc, x))` binds the call to a temp before the yield."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                for _i, (acc,) in pl.range(1, 4, init_values=(x,)):
                    total: pl.Tensor[[64], pl.FP32] = pl.yield_(pl.add(acc, x))
                stored = pl.assemble(destination, total, [0])
                return stored

        @pl.program
        class Expected:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                for _i, (acc,) in pl.range(1, 4, init_values=(x,)):
                    t__tmp_v0: pl.Tensor[[64], pl.FP32] = pl.add(acc, x)
                    total: pl.Tensor[[64], pl.FP32] = pl.yield_(t__tmp_v0)
                stored = pl.assemble(destination, total, [0])
                return stored

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))

    def test_nested_call_in_for_yield(self):
        """A nested `pl.yield_(pl.mul(pl.add(...), 2.0))` extracts both calls."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                for _i, (acc,) in pl.range(1, 4, init_values=(x,)):
                    total: pl.Tensor[[64], pl.FP32] = pl.yield_(pl.mul(pl.add(acc, x), 2.0))
                stored = pl.assemble(destination, total, [0])
                return stored

        @pl.program
        class Expected:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                for _i, (acc,) in pl.range(1, 4, init_values=(x,)):
                    t__tmp_v0: pl.Tensor[[64], pl.FP32] = pl.add(acc, x)
                    t__tmp_v1: pl.Tensor[[64], pl.FP32] = pl.mul(t__tmp_v0, 2.0)
                    total: pl.Tensor[[64], pl.FP32] = pl.yield_(t__tmp_v1)
                stored = pl.assemble(destination, total, [0])
                return stored

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))

    def test_call_in_if_yield(self):
        """An IfStmt yield gets the same treatment; temps stay inside their branch."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                flag: pl.Scalar[pl.INT32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                if flag > 0:
                    out: pl.Tensor[[64], pl.FP32] = pl.yield_(pl.add(x, 1.0))
                else:
                    out: pl.Tensor[[64], pl.FP32] = pl.yield_(pl.mul(x, 2.0))
                stored = pl.assemble(destination, out, [0])
                return stored

        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                flag: pl.Scalar[pl.INT32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                if flag > 0:
                    t__tmp_v0: pl.Tensor[[64], pl.FP32] = pl.add(x, 1.0)
                    out: pl.Tensor[[64], pl.FP32] = pl.yield_(t__tmp_v0)
                else:
                    t__tmp_v1: pl.Tensor[[64], pl.FP32] = pl.mul(x, 2.0)
                    out: pl.Tensor[[64], pl.FP32] = pl.yield_(t__tmp_v1)
                stored = pl.assemble(destination, out, [0])
                return stored

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))

    def test_call_in_if_yield_stays_in_runtime_scope(self):
        """The extracted tensor read must be in the C++ scope that declares its index."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
            def main(self, a: pl.Tensor[[64], pl.FP32], n: pl.Scalar[pl.INDEX]):
                if n > 0:
                    with pl.scope(mode=pl.ScopeMode.MANUAL):
                        idx = n + 1
                        _result = pl.yield_(pl.tensor.read(a, [idx]))
                else:
                    _result = pl.yield_(pl.tensor.read(a, [0]))

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
            def main(self, a: pl.Tensor[[64], pl.FP32], n: pl.Scalar[pl.INDEX]):
                if n > 0:
                    with pl.scope(mode=pl.ScopeMode.MANUAL):
                        idx = n + 1
                        t__tmp_v0 = pl.tensor.read(a, [idx])
                        _result = pl.yield_(t__tmp_v0)
                else:
                    t__tmp_v1 = pl.tensor.read(a, [0])
                    _result = pl.yield_(t__tmp_v1)

        After = passes.flatten_call_expr()(Before)
        ir.assert_structural_equal(After, NormalizeIR(Expected))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
