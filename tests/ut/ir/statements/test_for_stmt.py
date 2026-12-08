# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for ForStmt class."""

from typing import cast

import pypto.language as pl
import pytest
from pypto import DataType, backend, ir, passes


class TestForStmt:
    """Test ForStmt class."""

    def test_for_stmt_creation(self):
        """Test creating a ForStmt instance."""
        span = ir.Span("test.py", 1, 1, 1, 10)
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        start = ir.ConstInt(0, dtype, span)
        stop = ir.ConstInt(10, dtype, span)
        step = ir.ConstInt(1, dtype, span)
        assign = ir.AssignStmt(i, start, span)
        for_stmt = ir.ForStmt(i, start, stop, step, [], ir.ControlFlowBody([assign], [], span), [], span)

        assert for_stmt is not None
        assert for_stmt.span.filename == "test.py"
        assert cast(ir.Var, for_stmt.loop_var).name_hint == "i"
        assert isinstance(for_stmt.start, ir.ConstInt)
        assert isinstance(for_stmt.stop, ir.ConstInt)
        assert isinstance(for_stmt.step, ir.ConstInt)
        assert isinstance(for_stmt.body.stmts.stmts[0], ir.AssignStmt)

    def test_for_stmt_has_attributes(self):
        """Test that ForStmt has loop_var, start, stop, step, and body attributes."""
        span = ir.Span("test.py", 10, 5, 10, 15)
        dtype = DataType.INT64
        loop_var = ir.Var("i", ir.ScalarType(dtype), span)
        start = ir.ConstInt(0, dtype, span)
        stop = ir.ConstInt(10, dtype, span)
        step = ir.ConstInt(2, dtype, span)
        assign1 = ir.AssignStmt(loop_var, start, span)
        assign2 = ir.AssignStmt(loop_var, stop, span)
        body_seq = ir.SeqStmts([assign1, assign2], span)
        body = ir.ControlFlowBody(body_seq, [], span)
        for_stmt = ir.ForStmt(loop_var, start, stop, step, [], body, [], span, attrs={"batch_size": 8})

        assert for_stmt.attrs == {"batch_size": 8}
        assert for_stmt.loop_var is not None
        assert for_stmt.start is not None
        assert for_stmt.stop is not None
        assert for_stmt.step is not None
        assert isinstance(for_stmt.body.stmts, ir.SeqStmts)
        assert len(for_stmt.body.stmts.stmts) == 2
        assert cast(ir.Var, for_stmt.loop_var).name_hint == "i"
        assert cast(ir.ConstInt, for_stmt.start).value == 0
        assert cast(ir.ConstInt, for_stmt.stop).value == 10
        assert cast(ir.ConstInt, for_stmt.step).value == 2
        assert len(for_stmt.return_vars) == 0

    def test_for_stmt_is_stmt(self):
        """Test that ForStmt is an instance of Stmt."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        start = ir.ConstInt(0, dtype, span)
        stop = ir.ConstInt(10, dtype, span)
        step = ir.ConstInt(1, dtype, span)
        assign = ir.AssignStmt(i, start, span)
        for_stmt = ir.ForStmt(i, start, stop, step, [], ir.ControlFlowBody([assign], [], span), [], span)

        assert isinstance(for_stmt, ir.Stmt)
        assert isinstance(for_stmt, ir.IRNode)

    def test_for_stmt_immutability(self):
        """Test that ForStmt attributes are immutable."""
        span = ir.Span("test.py", 1, 1, 1, 5)
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        j = ir.Var("j", ir.ScalarType(dtype), span)
        start = ir.ConstInt(0, dtype, span)
        stop = ir.ConstInt(10, dtype, span)
        step = ir.ConstInt(1, dtype, span)
        assign = ir.AssignStmt(i, start, span)
        for_stmt = ir.ForStmt(i, start, stop, step, [], ir.ControlFlowBody([assign], [], span), [], span)

        # Attempting to modify should raise AttributeError
        with pytest.raises(AttributeError):
            for_stmt.loop_var = j  # type: ignore
        with pytest.raises(AttributeError):
            for_stmt.start = ir.ConstInt(1, dtype, span)  # type: ignore
        with pytest.raises(AttributeError):
            for_stmt.stop = ir.ConstInt(20, dtype, span)  # type: ignore
        with pytest.raises(AttributeError):
            for_stmt.step = ir.ConstInt(2, dtype, span)  # type: ignore
        with pytest.raises(AttributeError):
            for_stmt.body = []  # type: ignore
        with pytest.raises(AttributeError):
            for_stmt.return_vars = []  # type: ignore

    def test_for_stmt_with_empty_body(self):
        """Test ForStmt with empty body."""
        span = ir.Span("test.py", 1, 1, 1, 10)
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        start = ir.ConstInt(0, dtype, span)
        stop = ir.ConstInt(10, dtype, span)
        step = ir.ConstInt(1, dtype, span)
        # Empty body should use a SeqStmts with empty list
        empty_body = ir.SeqStmts([], span)
        for_stmt = ir.ForStmt(i, start, stop, step, [], ir.ControlFlowBody(empty_body, [], span), [], span)

        assert isinstance(for_stmt.body.stmts, ir.SeqStmts)
        assert len(for_stmt.body.stmts.stmts) == 0

    def test_for_stmt_with_different_expression_types(self):
        """Test ForStmt with different expression types for start, stop, step."""
        span = ir.Span("test.py", 1, 1, 1, 10)
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        z = ir.Var("z", ir.ScalarType(dtype), span)
        assign = ir.AssignStmt(i, x, span)

        # Test with Var expressions
        for_stmt1 = ir.ForStmt(i, x, y, z, [], ir.ControlFlowBody([assign], [], span), [], span)
        assert isinstance(for_stmt1.start, ir.Var)
        assert isinstance(for_stmt1.stop, ir.Var)
        assert isinstance(for_stmt1.step, ir.Var)

        # Test with ConstInt expressions
        start_const = ir.ConstInt(0, dtype, span)
        stop_const = ir.ConstInt(10, dtype, span)
        step_const = ir.ConstInt(1, dtype, span)
        for_stmt2 = ir.ForStmt(
            i, start_const, stop_const, step_const, [], ir.ControlFlowBody([assign], [], span), [], span
        )
        assert isinstance(for_stmt2.start, ir.ConstInt)
        assert isinstance(for_stmt2.stop, ir.ConstInt)
        assert isinstance(for_stmt2.step, ir.ConstInt)

        # Test with binary expression
        add_expr = ir.Add(x, y, dtype, span)
        for_stmt3 = ir.ForStmt(
            i, start_const, add_expr, step_const, [], ir.ControlFlowBody([assign], [], span), [], span
        )
        assert isinstance(for_stmt3.stop, ir.Add)

    def test_for_stmt_with_multiple_statements(self):
        """Test ForStmt with multiple statements in body."""
        span = ir.Span("test.py", 1, 1, 1, 10)
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        start = ir.ConstInt(0, dtype, span)
        stop = ir.ConstInt(10, dtype, span)
        step = ir.ConstInt(1, dtype, span)
        assign1 = ir.AssignStmt(i, x, span)
        assign2 = ir.AssignStmt(x, y, span)
        assign3 = ir.AssignStmt(y, i, span)
        body_seq = ir.SeqStmts([assign1, assign2, assign3], span)
        for_stmt = ir.ForStmt(i, start, stop, step, [], ir.ControlFlowBody(body_seq, [], span), [], span)

        assert isinstance(for_stmt.body.stmts, ir.SeqStmts)
        assert len(for_stmt.body.stmts.stmts) == 3
        assert isinstance(for_stmt.body.stmts[0], ir.AssignStmt)
        assert isinstance(for_stmt.body.stmts[1], ir.AssignStmt)
        assert isinstance(for_stmt.body.stmts[2], ir.AssignStmt)

    def test_for_stmt_with_return_vars(self):
        """Test ForStmt with return_vars."""
        span = ir.Span("test.py", 1, 1, 1, 10)
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        z = ir.Var("z", ir.ScalarType(dtype), span)
        start = ir.ConstInt(0, dtype, span)
        stop = ir.ConstInt(10, dtype, span)
        step = ir.ConstInt(1, dtype, span)
        assign = ir.AssignStmt(i, start, span)

        # ForStmt with empty return_vars
        for_stmt1 = ir.ForStmt(i, start, stop, step, [], ir.ControlFlowBody([assign], [], span), [], span)
        assert len(for_stmt1.return_vars) == 0

        # ForStmt with single return variable
        for_stmt2 = ir.ForStmt(
            i,
            start,
            stop,
            step,
            [ir.IterArg(v.name_hint + "_iter", v.type, start, span) for v in [x]],
            ir.ControlFlowBody([assign], [start], span),
            [x],
            span,
        )
        assert len(for_stmt2.return_vars) == 1
        assert for_stmt2.return_vars[0].name_hint == "x"

        # ForStmt with multiple return variables
        for_stmt3 = ir.ForStmt(
            i,
            start,
            stop,
            step,
            [ir.IterArg(v.name_hint + "_iter", v.type, start, span) for v in [x, y, z]],
            ir.ControlFlowBody([assign], [x, y, z], span),
            [x, y, z],
            span,
        )
        assert len(for_stmt3.return_vars) == 3
        assert for_stmt3.return_vars[0].name_hint == "x"
        assert for_stmt3.return_vars[1].name_hint == "y"
        assert for_stmt3.return_vars[2].name_hint == "z"

    def test_for_stmt_with_iter_args(self):
        """Test ForStmt with iter_args."""
        span = ir.Span("test.py", 1, 1, 1, 10)
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        x = ir.Var("x", ir.ScalarType(dtype), span)
        start = ir.ConstInt(0, dtype, span)
        stop = ir.ConstInt(10, dtype, span)
        step = ir.ConstInt(1, dtype, span)
        assign = ir.AssignStmt(i, start, span)

        # Create IterArg instances
        init_value1 = ir.ConstInt(5, dtype, span)
        iter_arg1 = ir.IterArg("arg1", ir.ScalarType(dtype), init_value1, span)

        init_value2 = x
        iter_arg2 = ir.IterArg("arg2", ir.ScalarType(dtype), init_value2, span)

        # ForStmt with empty iter_args
        for_stmt1 = ir.ForStmt(i, start, stop, step, [], ir.ControlFlowBody([assign], [], span), [], span)
        assert len(for_stmt1.iter_args) == 0

        # ForStmt with single iter_arg
        for_stmt2 = ir.ForStmt(
            i, start, stop, step, [iter_arg1], ir.ControlFlowBody([assign], [iter_arg1], span), [x], span
        )
        assert len(for_stmt2.iter_args) == 1
        assert for_stmt2.iter_args[0].name_hint == "arg1"

        # ForStmt with multiple iter_args
        for_stmt3 = ir.ForStmt(
            i,
            start,
            stop,
            step,
            [iter_arg1, iter_arg2],
            ir.ControlFlowBody([assign], [iter_arg1, iter_arg2], span),
            [x, i],
            span,
        )
        assert len(for_stmt3.iter_args) == 2
        assert for_stmt3.iter_args[0].name_hint == "arg1"
        assert for_stmt3.iter_args[1].name_hint == "arg2"


class TestForStmtHash:
    """Tests for ForStmt hash function."""

    def test_for_stmt_same_structure_hash(self):
        """Test ForStmt nodes with same structure hash."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i1 = ir.Var("i", ir.ScalarType(dtype), span)
        start1 = ir.ConstInt(0, dtype, span)
        stop1 = ir.ConstInt(10, dtype, span)
        step1 = ir.ConstInt(1, dtype, span)
        assign1 = ir.AssignStmt(i1, start1, span)
        for_stmt1 = ir.ForStmt(
            i1, start1, stop1, step1, [], ir.ControlFlowBody([assign1], [], span), [], span
        )

        i2 = ir.Var("i", ir.ScalarType(dtype), span)
        start2 = ir.ConstInt(0, dtype, span)
        stop2 = ir.ConstInt(10, dtype, span)
        step2 = ir.ConstInt(1, dtype, span)
        assign2 = ir.AssignStmt(i2, start2, span)
        for_stmt2 = ir.ForStmt(
            i2, start2, stop2, step2, [], ir.ControlFlowBody([assign2], [], span), [], span
        )

        hash1 = ir.structural_hash(for_stmt1)
        hash2 = ir.structural_hash(for_stmt2)
        assert hash1 == hash2

    def test_for_stmt_different_loop_var_hash(self):
        """Test ForStmt nodes with different loop vars hash differently."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        j = ir.Var("j", ir.ScalarType(dtype), span)
        start = ir.ConstInt(0, dtype, span)
        stop = ir.ConstInt(10, dtype, span)
        step = ir.ConstInt(1, dtype, span)
        assign = ir.AssignStmt(i, start, span)

        for_stmt1 = ir.ForStmt(i, start, stop, step, [], ir.ControlFlowBody([assign], [], span), [], span)
        for_stmt2 = ir.ForStmt(j, start, stop, step, [], ir.ControlFlowBody([assign], [], span), [], span)

        hash1 = ir.structural_hash(for_stmt1)
        hash2 = ir.structural_hash(for_stmt2)
        assert hash1 != hash2

    def test_for_stmt_different_range_hash(self):
        """Test ForStmt nodes with different range values hash differently."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        start1 = ir.ConstInt(0, dtype, span)
        stop1 = ir.ConstInt(10, dtype, span)
        step1 = ir.ConstInt(1, dtype, span)
        start2 = ir.ConstInt(0, dtype, span)
        stop2 = ir.ConstInt(20, dtype, span)
        step2 = ir.ConstInt(1, dtype, span)
        assign = ir.AssignStmt(i, start1, span)

        for_stmt1 = ir.ForStmt(i, start1, stop1, step1, [], ir.ControlFlowBody([assign], [], span), [], span)
        for_stmt2 = ir.ForStmt(i, start2, stop2, step2, [], ir.ControlFlowBody([assign], [], span), [], span)

        hash1 = ir.structural_hash(for_stmt1)
        hash2 = ir.structural_hash(for_stmt2)
        assert hash1 != hash2

    def test_for_stmt_different_body_hash(self):
        """Test ForStmt nodes with different body statements hash differently."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        x = ir.Var("x", ir.ScalarType(dtype), span)
        start = ir.ConstInt(0, dtype, span)
        stop = ir.ConstInt(10, dtype, span)
        step = ir.ConstInt(1, dtype, span)
        assign1 = ir.AssignStmt(i, start, span)
        assign2 = ir.AssignStmt(i, x, span)

        for_stmt1 = ir.ForStmt(i, start, stop, step, [], ir.ControlFlowBody([assign1], [], span), [], span)
        for_stmt2 = ir.ForStmt(i, start, stop, step, [], ir.ControlFlowBody([assign2], [], span), [], span)

        hash1 = ir.structural_hash(for_stmt1)
        hash2 = ir.structural_hash(for_stmt2)
        assert hash1 != hash2

    def test_for_stmt_different_return_vars_hash(self):
        """Test ForStmt nodes with different return_vars hash."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        start = ir.ConstInt(0, dtype, span)
        stop = ir.ConstInt(10, dtype, span)
        step = ir.ConstInt(1, dtype, span)
        assign = ir.AssignStmt(i, start, span)

        for_stmt1 = ir.ForStmt(
            i,
            start,
            stop,
            step,
            [ir.IterArg(v.name_hint + "_iter", v.type, start, span) for v in [x]],
            ir.ControlFlowBody([assign], [start], span),
            [x],
            span,
        )
        for_stmt2 = ir.ForStmt(
            i,
            start,
            stop,
            step,
            [ir.IterArg(v.name_hint + "_iter", v.type, start, span) for v in [y]],
            ir.ControlFlowBody([assign], [start], span),
            [y],
            span,
        )
        for_stmt3 = ir.ForStmt(
            i,
            start,
            stop,
            step,
            [ir.IterArg(v.name_hint + "_iter", v.type, start, span) for v in [x, y]],
            ir.ControlFlowBody([assign], [start, start], span),
            [x, y],
            span,
        )

        hash1 = ir.structural_hash(for_stmt1)
        hash2 = ir.structural_hash(for_stmt2)
        hash3 = ir.structural_hash(for_stmt3)
        assert hash1 == hash2
        assert hash1 != hash3
        assert hash2 != hash3

    def test_for_stmt_empty_vs_non_empty_return_vars_hash(self):
        """Test ForStmt nodes with empty and non-empty return_vars hash differently."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        x = ir.Var("x", ir.ScalarType(dtype), span)
        start = ir.ConstInt(0, dtype, span)
        stop = ir.ConstInt(10, dtype, span)
        step = ir.ConstInt(1, dtype, span)
        assign = ir.AssignStmt(i, start, span)

        for_stmt1 = ir.ForStmt(i, start, stop, step, [], ir.ControlFlowBody([assign], [], span), [], span)
        for_stmt2 = ir.ForStmt(
            i,
            start,
            stop,
            step,
            [ir.IterArg(v.name_hint + "_iter", v.type, start, span) for v in [x]],
            ir.ControlFlowBody([assign], [start], span),
            [x],
            span,
        )

        hash1 = ir.structural_hash(for_stmt1)
        hash2 = ir.structural_hash(for_stmt2)
        assert hash1 != hash2


class TestForStmtEquality:
    """Tests for ForStmt structural equality function."""

    def test_for_stmt_structural_equal(self):
        """Test structural equality of ForStmt nodes."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i1 = ir.Var("i", ir.ScalarType(dtype), span)
        start1 = ir.ConstInt(0, dtype, span)
        stop1 = ir.ConstInt(10, dtype, span)
        step1 = ir.ConstInt(1, dtype, span)
        assign1 = ir.AssignStmt(i1, start1, span)
        for_stmt1 = ir.ForStmt(
            i1, start1, stop1, step1, [], ir.ControlFlowBody([assign1], [], span), [], span
        )

        i2 = ir.Var("i", ir.ScalarType(dtype), span)
        start2 = ir.ConstInt(0, dtype, span)
        stop2 = ir.ConstInt(10, dtype, span)
        step2 = ir.ConstInt(1, dtype, span)
        assign2 = ir.AssignStmt(i2, start2, span)
        for_stmt2 = ir.ForStmt(
            i2, start2, stop2, step2, [], ir.ControlFlowBody([assign2], [], span), [], span
        )

        ir.assert_structural_equal(for_stmt1, for_stmt2)

    def test_for_stmt_shared_body_with_different_binder_not_equal(self):
        """A shared body must still respect the loop-variable bijection."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        j = ir.Var("j", ir.ScalarType(dtype), span)
        start = ir.ConstInt(0, dtype, span)
        stop = ir.ConstInt(10, dtype, span)
        step = ir.ConstInt(1, dtype, span)
        assign = ir.AssignStmt(i, start, span)

        for_stmt1 = ir.ForStmt(i, start, stop, step, [], ir.ControlFlowBody([assign], [], span), [], span)
        for_stmt2 = ir.ForStmt(j, start, stop, step, [], ir.ControlFlowBody([assign], [], span), [], span)

        assert not ir.structural_equal(for_stmt1, for_stmt2)
        with pytest.raises(ValueError, match="binding:"):
            ir.assert_structural_equal(for_stmt1, for_stmt2)

    def test_for_stmt_different_range_not_equal(self):
        """Test ForStmt nodes with different range values are not equal."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        start1 = ir.ConstInt(0, dtype, span)
        stop1 = ir.ConstInt(10, dtype, span)
        step1 = ir.ConstInt(1, dtype, span)
        start2 = ir.ConstInt(0, dtype, span)
        stop2 = ir.ConstInt(20, dtype, span)
        step2 = ir.ConstInt(1, dtype, span)
        assign = ir.AssignStmt(i, start1, span)

        for_stmt1 = ir.ForStmt(i, start1, stop1, step1, [], ir.ControlFlowBody([assign], [], span), [], span)
        for_stmt2 = ir.ForStmt(i, start2, stop2, step2, [], ir.ControlFlowBody([assign], [], span), [], span)

        assert not ir.structural_equal(for_stmt1, for_stmt2)

    def test_for_stmt_different_body_not_equal(self):
        """Test ForStmt nodes with different body statements are not equal."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        x = ir.Var("x", ir.ScalarType(dtype), span)
        start = ir.ConstInt(0, dtype, span)
        stop = ir.ConstInt(10, dtype, span)
        step = ir.ConstInt(1, dtype, span)
        assign1 = ir.AssignStmt(i, start, span)
        assign2 = ir.AssignStmt(i, x, span)

        for_stmt1 = ir.ForStmt(i, start, stop, step, [], ir.ControlFlowBody([assign1], [], span), [], span)
        for_stmt2 = ir.ForStmt(i, start, stop, step, [], ir.ControlFlowBody([assign2], [], span), [], span)

        assert not ir.structural_equal(for_stmt1, for_stmt2)

    def test_for_stmt_empty_vs_non_empty_body_not_equal(self):
        """Test ForStmt nodes with empty and non-empty body lists are not equal."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        start = ir.ConstInt(0, dtype, span)
        stop = ir.ConstInt(10, dtype, span)
        step = ir.ConstInt(1, dtype, span)
        assign = ir.AssignStmt(i, start, span)

        empty_body = ir.SeqStmts([], span)
        for_stmt1 = ir.ForStmt(i, start, stop, step, [], ir.ControlFlowBody(empty_body, [], span), [], span)
        for_stmt2 = ir.ForStmt(i, start, stop, step, [], ir.ControlFlowBody([assign], [], span), [], span)

        assert not ir.structural_equal(for_stmt1, for_stmt2)

    def test_for_stmt_different_from_base_stmt_not_equal(self):
        """Test ForStmt and different Stmt type are not equal."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        start = ir.ConstInt(0, dtype, span)
        stop = ir.ConstInt(10, dtype, span)
        step = ir.ConstInt(1, dtype, span)
        assign = ir.AssignStmt(i, start, span)
        for_stmt = ir.ForStmt(i, start, stop, step, [], ir.ControlFlowBody([assign], [], span), [], span)
        x = ir.Var("x", ir.ScalarType(dtype), span)
        other_stmt = ir.ControlFlowBody([], [x], span, span)

        assert not ir.structural_equal(for_stmt, other_stmt)

    def test_for_stmt_different_return_vars_not_equal(self):
        """Test ForStmt nodes with different return_vars are not equal."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        start = ir.ConstInt(0, dtype, span)
        stop = ir.ConstInt(10, dtype, span)
        step = ir.ConstInt(1, dtype, span)
        assign = ir.AssignStmt(i, start, span)

        for_stmt1 = ir.ForStmt(
            i,
            start,
            stop,
            step,
            [ir.IterArg(v.name_hint + "_iter", v.type, start, span) for v in [x]],
            ir.ControlFlowBody([assign], [start], span),
            [x],
            span,
        )
        for_stmt2 = ir.ForStmt(
            i,
            start,
            stop,
            step,
            [ir.IterArg(v.name_hint + "_iter", v.type, start, span) for v in [y]],
            ir.ControlFlowBody([assign], [start], span),
            [y],
            span,
        )
        for_stmt3 = ir.ForStmt(
            i,
            start,
            stop,
            step,
            [ir.IterArg(v.name_hint + "_iter", v.type, start, span) for v in [x, y]],
            ir.ControlFlowBody([assign], [start, start], span),
            [x, y],
            span,
        )

        ir.assert_structural_equal(for_stmt1, for_stmt2)
        assert not ir.structural_equal(for_stmt1, for_stmt3)
        assert not ir.structural_equal(for_stmt2, for_stmt3)

    def test_for_stmt_empty_vs_non_empty_return_vars_not_equal(self):
        """Test ForStmt nodes with empty and non-empty return_vars are not equal."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        x = ir.Var("x", ir.ScalarType(dtype), span)
        start = ir.ConstInt(0, dtype, span)
        stop = ir.ConstInt(10, dtype, span)
        step = ir.ConstInt(1, dtype, span)
        assign = ir.AssignStmt(i, start, span)

        for_stmt1 = ir.ForStmt(i, start, stop, step, [], ir.ControlFlowBody([assign], [], span), [], span)
        for_stmt2 = ir.ForStmt(
            i,
            start,
            stop,
            step,
            [ir.IterArg(v.name_hint + "_iter", v.type, start, span) for v in [x]],
            ir.ControlFlowBody([assign], [start], span),
            [x],
            span,
        )

        assert not ir.structural_equal(for_stmt1, for_stmt2)


class TestForStmtAutoMapping:
    """Tests for auto mapping feature with ForStmt."""

    def test_auto_mapping_with_for_stmt(self):
        """Test auto mapping with ForStmt."""
        # Build: for i in range(0, 10, 1): i = 0
        i1 = ir.Var("i", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        start1 = ir.ConstInt(0, DataType.INT64, ir.Span.unknown())
        stop1 = ir.ConstInt(10, DataType.INT64, ir.Span.unknown())
        step1 = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())
        assign1 = ir.AssignStmt(i1, start1, ir.Span.unknown())
        for_stmt1 = ir.ForStmt(
            i1,
            start1,
            stop1,
            step1,
            [],
            ir.ControlFlowBody([assign1], [], ir.Span.unknown()),
            [],
            ir.Span.unknown(),
        )

        # Build: for j in range(0, 10, 1): j = 0
        j = ir.Var("j", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        start2 = ir.ConstInt(0, DataType.INT64, ir.Span.unknown())
        stop2 = ir.ConstInt(10, DataType.INT64, ir.Span.unknown())
        step2 = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())
        assign2 = ir.AssignStmt(j, start2, ir.Span.unknown())
        for_stmt2 = ir.ForStmt(
            j,
            start2,
            stop2,
            step2,
            [],
            ir.ControlFlowBody([assign2], [], ir.Span.unknown()),
            [],
            ir.Span.unknown(),
        )

        ir.assert_structural_equal(for_stmt1, for_stmt2, enable_auto_mapping=True)
        ir.assert_structural_equal(for_stmt1, for_stmt2, enable_auto_mapping=False)

        hash_with_auto1 = ir.structural_hash(for_stmt1, enable_auto_mapping=True)
        hash_with_auto2 = ir.structural_hash(for_stmt2, enable_auto_mapping=True)
        assert hash_with_auto1 == hash_with_auto2

        hash_without_auto1 = ir.structural_hash(for_stmt1, enable_auto_mapping=False)
        hash_without_auto2 = ir.structural_hash(for_stmt2, enable_auto_mapping=False)
        assert hash_without_auto1 == hash_without_auto2

    def test_auto_mapping_for_stmt_different_structure(self):
        """Test auto mapping with ForStmt where structures differ."""
        # Build: for i in range(0, 10, 1): i = 0
        i1 = ir.Var("i", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        start1 = ir.ConstInt(0, DataType.INT64, ir.Span.unknown())
        stop1 = ir.ConstInt(10, DataType.INT64, ir.Span.unknown())
        step1 = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())
        assign1 = ir.AssignStmt(i1, start1, ir.Span.unknown())
        for_stmt1 = ir.ForStmt(
            i1,
            start1,
            stop1,
            step1,
            [],
            ir.ControlFlowBody([assign1], [], ir.Span.unknown()),
            [],
            ir.Span.unknown(),
        )

        # Build: for j in range(0, 20, 1): j = 0
        j = ir.Var("j", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        start2 = ir.ConstInt(0, DataType.INT64, ir.Span.unknown())
        stop2 = ir.ConstInt(20, DataType.INT64, ir.Span.unknown())
        step2 = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())
        assign2 = ir.AssignStmt(j, start2, ir.Span.unknown())
        for_stmt2 = ir.ForStmt(
            j,
            start2,
            stop2,
            step2,
            [],
            ir.ControlFlowBody([assign2], [], ir.Span.unknown()),
            [],
            ir.Span.unknown(),
        )

        # Different stop values should not be equal
        assert not ir.structural_equal(for_stmt1, for_stmt2, enable_auto_mapping=True)

    def test_auto_mapping_for_stmt_with_return_vars(self):
        """Test auto mapping with ForStmt that has return_vars."""
        # Build: for i in range(0, 10, 1): i = 0 return i, x
        i1 = ir.Var("i", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        x1 = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        start1 = ir.ConstInt(0, DataType.INT64, ir.Span.unknown())
        stop1 = ir.ConstInt(10, DataType.INT64, ir.Span.unknown())
        step1 = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())
        assign1 = ir.AssignStmt(i1, start1, ir.Span.unknown())
        for_stmt1 = ir.ForStmt(
            i1,
            start1,
            stop1,
            step1,
            [ir.IterArg("carry", start1.type, start1, start1.span) for _ in range(2)],
            ir.ControlFlowBody([assign1], [start1, start1], ir.Span.unknown()),
            [i1, x1],
            ir.Span.unknown(),
        )

        # Build: for j in range(0, 10, 1): j = 0 return j, y
        j = ir.Var("j", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        start2 = ir.ConstInt(0, DataType.INT64, ir.Span.unknown())
        stop2 = ir.ConstInt(10, DataType.INT64, ir.Span.unknown())
        step2 = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())
        assign2 = ir.AssignStmt(j, start2, ir.Span.unknown())
        for_stmt2 = ir.ForStmt(
            j,
            start2,
            stop2,
            step2,
            [ir.IterArg("carry", start2.type, start2, start2.span) for _ in range(2)],
            ir.ControlFlowBody([assign2], [start2, start2], ir.Span.unknown()),
            [j, y],
            ir.Span.unknown(),
        )

        ir.assert_structural_equal(for_stmt1, for_stmt2, enable_auto_mapping=True)
        ir.assert_structural_equal(for_stmt1, for_stmt2, enable_auto_mapping=False)

        hash_with_auto1 = ir.structural_hash(for_stmt1, enable_auto_mapping=True)
        hash_with_auto2 = ir.structural_hash(for_stmt2, enable_auto_mapping=True)
        assert hash_with_auto1 == hash_with_auto2

        hash_without_auto1 = ir.structural_hash(for_stmt1, enable_auto_mapping=False)
        hash_without_auto2 = ir.structural_hash(for_stmt2, enable_auto_mapping=False)
        assert hash_without_auto1 == hash_without_auto2


class TestForKind:
    """Tests for ForKind enum and ForStmt kind field."""

    def test_for_kind_enum_values(self):
        """Test ForKind enum has Sequential and Parallel values."""
        assert ir.ForKind.Sequential is not None
        assert ir.ForKind.Parallel is not None
        assert ir.ForKind.Sequential != ir.ForKind.Parallel

    def test_for_stmt_default_kind_is_sequential(self):
        """Test ForStmt defaults to Sequential kind."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        start = ir.ConstInt(0, dtype, span)
        stop = ir.ConstInt(10, dtype, span)
        step = ir.ConstInt(1, dtype, span)
        assign = ir.AssignStmt(i, start, span)
        for_stmt = ir.ForStmt(i, start, stop, step, [], ir.ControlFlowBody([assign], [], span), [], span)

        assert for_stmt.kind == ir.ForKind.Sequential

    def test_for_stmt_with_parallel_kind(self):
        """Test ForStmt with explicit Parallel kind."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        start = ir.ConstInt(0, dtype, span)
        stop = ir.ConstInt(10, dtype, span)
        step = ir.ConstInt(1, dtype, span)
        assign = ir.AssignStmt(i, start, span)
        for_stmt = ir.ForStmt(
            i, start, stop, step, [], ir.ControlFlowBody([assign], [], span), [], span, ir.ForKind.Parallel
        )

        assert for_stmt.kind == ir.ForKind.Parallel

    def test_for_stmt_with_sequential_kind(self):
        """Test ForStmt with explicit Sequential kind."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        start = ir.ConstInt(0, dtype, span)
        stop = ir.ConstInt(10, dtype, span)
        step = ir.ConstInt(1, dtype, span)
        assign = ir.AssignStmt(i, start, span)
        for_stmt = ir.ForStmt(
            i, start, stop, step, [], ir.ControlFlowBody([assign], [], span), [], span, ir.ForKind.Sequential
        )

        assert for_stmt.kind == ir.ForKind.Sequential

    def test_for_stmt_kind_immutability(self):
        """Test ForStmt kind attribute is immutable."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        start = ir.ConstInt(0, dtype, span)
        stop = ir.ConstInt(10, dtype, span)
        step = ir.ConstInt(1, dtype, span)
        assign = ir.AssignStmt(i, start, span)
        for_stmt = ir.ForStmt(i, start, stop, step, [], ir.ControlFlowBody([assign], [], span), [], span)

        with pytest.raises(AttributeError):
            for_stmt.kind = ir.ForKind.Parallel  # type: ignore


class TestForKindHash:
    """Tests for ForKind impact on structural hash."""

    def test_same_kind_same_hash(self):
        """Test ForStmt nodes with same kind have same hash."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i1 = ir.Var("i", ir.ScalarType(dtype), span)
        start1 = ir.ConstInt(0, dtype, span)
        stop1 = ir.ConstInt(10, dtype, span)
        step1 = ir.ConstInt(1, dtype, span)
        assign1 = ir.AssignStmt(i1, start1, span)
        for_stmt1 = ir.ForStmt(
            i1,
            start1,
            stop1,
            step1,
            [],
            ir.ControlFlowBody([assign1], [], span),
            [],
            span,
            ir.ForKind.Parallel,
        )

        i2 = ir.Var("i", ir.ScalarType(dtype), span)
        start2 = ir.ConstInt(0, dtype, span)
        stop2 = ir.ConstInt(10, dtype, span)
        step2 = ir.ConstInt(1, dtype, span)
        assign2 = ir.AssignStmt(i2, start2, span)
        for_stmt2 = ir.ForStmt(
            i2,
            start2,
            stop2,
            step2,
            [],
            ir.ControlFlowBody([assign2], [], span),
            [],
            span,
            ir.ForKind.Parallel,
        )

        assert ir.structural_hash(for_stmt1) == ir.structural_hash(for_stmt2)

    def test_different_kind_different_hash(self):
        """Test ForStmt nodes with different kind have different hash."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i1 = ir.Var("i", ir.ScalarType(dtype), span)
        start1 = ir.ConstInt(0, dtype, span)
        stop1 = ir.ConstInt(10, dtype, span)
        step1 = ir.ConstInt(1, dtype, span)
        assign1 = ir.AssignStmt(i1, start1, span)
        for_stmt1 = ir.ForStmt(
            i1,
            start1,
            stop1,
            step1,
            [],
            ir.ControlFlowBody([assign1], [], span),
            [],
            span,
            ir.ForKind.Sequential,
        )

        i2 = ir.Var("i", ir.ScalarType(dtype), span)
        start2 = ir.ConstInt(0, dtype, span)
        stop2 = ir.ConstInt(10, dtype, span)
        step2 = ir.ConstInt(1, dtype, span)
        assign2 = ir.AssignStmt(i2, start2, span)
        for_stmt2 = ir.ForStmt(
            i2,
            start2,
            stop2,
            step2,
            [],
            ir.ControlFlowBody([assign2], [], span),
            [],
            span,
            ir.ForKind.Parallel,
        )

        assert ir.structural_hash(for_stmt1) != ir.structural_hash(for_stmt2)


class TestForKindEquality:
    """Tests for ForKind impact on structural equality."""

    def test_same_kind_equal(self):
        """Test ForStmt nodes with same kind are structurally equal."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i1 = ir.Var("i", ir.ScalarType(dtype), span)
        start1 = ir.ConstInt(0, dtype, span)
        stop1 = ir.ConstInt(10, dtype, span)
        step1 = ir.ConstInt(1, dtype, span)
        assign1 = ir.AssignStmt(i1, start1, span)
        for_stmt1 = ir.ForStmt(
            i1,
            start1,
            stop1,
            step1,
            [],
            ir.ControlFlowBody([assign1], [], span),
            [],
            span,
            ir.ForKind.Parallel,
        )

        i2 = ir.Var("i", ir.ScalarType(dtype), span)
        start2 = ir.ConstInt(0, dtype, span)
        stop2 = ir.ConstInt(10, dtype, span)
        step2 = ir.ConstInt(1, dtype, span)
        assign2 = ir.AssignStmt(i2, start2, span)
        for_stmt2 = ir.ForStmt(
            i2,
            start2,
            stop2,
            step2,
            [],
            ir.ControlFlowBody([assign2], [], span),
            [],
            span,
            ir.ForKind.Parallel,
        )

        ir.assert_structural_equal(for_stmt1, for_stmt2)

    def test_different_kind_not_equal(self):
        """Test ForStmt nodes with different kind are not structurally equal."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i1 = ir.Var("i", ir.ScalarType(dtype), span)
        start1 = ir.ConstInt(0, dtype, span)
        stop1 = ir.ConstInt(10, dtype, span)
        step1 = ir.ConstInt(1, dtype, span)
        assign1 = ir.AssignStmt(i1, start1, span)
        for_stmt1 = ir.ForStmt(
            i1,
            start1,
            stop1,
            step1,
            [],
            ir.ControlFlowBody([assign1], [], span),
            [],
            span,
            ir.ForKind.Sequential,
        )

        i2 = ir.Var("i", ir.ScalarType(dtype), span)
        start2 = ir.ConstInt(0, dtype, span)
        stop2 = ir.ConstInt(10, dtype, span)
        step2 = ir.ConstInt(1, dtype, span)
        assign2 = ir.AssignStmt(i2, start2, span)
        for_stmt2 = ir.ForStmt(
            i2,
            start2,
            stop2,
            step2,
            [],
            ir.ControlFlowBody([assign2], [], span),
            [],
            span,
            ir.ForKind.Parallel,
        )

        assert not ir.structural_equal(for_stmt1, for_stmt2)

    def test_assert_structural_equal_different_kind_raises(self):
        """Test assert_structural_equal raises on ForKind mismatch."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i1 = ir.Var("i", ir.ScalarType(dtype), span)
        start1 = ir.ConstInt(0, dtype, span)
        stop1 = ir.ConstInt(10, dtype, span)
        step1 = ir.ConstInt(1, dtype, span)
        assign1 = ir.AssignStmt(i1, start1, span)
        for_stmt1 = ir.ForStmt(
            i1,
            start1,
            stop1,
            step1,
            [],
            ir.ControlFlowBody([assign1], [], span),
            [],
            span,
            ir.ForKind.Sequential,
        )

        i2 = ir.Var("i", ir.ScalarType(dtype), span)
        start2 = ir.ConstInt(0, dtype, span)
        stop2 = ir.ConstInt(10, dtype, span)
        step2 = ir.ConstInt(1, dtype, span)
        assign2 = ir.AssignStmt(i2, start2, span)
        for_stmt2 = ir.ForStmt(
            i2,
            start2,
            stop2,
            step2,
            [],
            ir.ControlFlowBody([assign2], [], span),
            [],
            span,
            ir.ForKind.Parallel,
        )

        with pytest.raises(ValueError, match=r"root\.kind"):
            ir.assert_structural_equal(for_stmt1, for_stmt2)


class TestForStmtIterArgMutatorRemap:
    """Regression tests for IRMutator IterArg pointer remapping (issue #517)."""

    def test_structural_equal_after_pass_with_iter_args(self):
        """Test that structural equality works after an IRMutator-based pass on ForStmt with iter_args.

        When an IRMutator visits a ForStmt, if an IterArg's initValue_ changes,
        a new IterArg object is created. The body must reference the new IterArg,
        not the old one, otherwise structural equality comparison fails.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def f(
                self,
                x: pl.Tensor[[4], pl.FP32],
                out: pl.Out[pl.Tensor[[4], pl.FP32]],
            ) -> pl.Tensor[[4], pl.FP32]:
                acc: pl.Tile[[4], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tile.create(
                    [4], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                for i, (a,) in pl.range(2, init_values=(acc,)):
                    # Spelled out so `Before` is already fully placed: this test is about
                    # IterArg pointer remapping, not about memory-space inference.
                    t: pl.Tile[[4], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.load(
                        x,
                        [0],
                        [4],
                        target_memory=pl.Mem.Vec,
                    )
                    s: pl.Tile[[4], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.add(a, t)
                    r: pl.Tile[[4], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.yield_(s)
                out: pl.Tensor[[4], pl.FP32] = pl.store(r, [0], out)
                return out

        After = passes.infer_tile_memory_space()(Before)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def f(
                self,
                x: pl.Tensor[[4], pl.FP32],
                out: pl.Out[pl.Tensor[[4], pl.FP32]],
            ) -> pl.Tensor[[4], pl.FP32]:
                acc: pl.Tile[[4], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tile.create(
                    [4], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                for i, (a,) in pl.range(2, init_values=(acc,)):
                    t: pl.Tile[[4], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.load(
                        x,
                        [0],
                        [4],
                        target_memory=pl.Mem.Vec,
                    )
                    s: pl.Tile[[4], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.add(a, t)
                    r: pl.Tile[[4], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.yield_(s)
                out: pl.Tensor[[4], pl.FP32] = pl.store(r, [0], out)
                return out

        # Self-equality and no-pass comparison should always work
        ir.assert_structural_equal(After, After)
        ir.assert_structural_equal(Before, Expected)
        # This was failing before the fix (issue #517):
        # IRMutator created new IterArg pointers but body still referenced old ones
        ir.assert_structural_equal(After, Expected)


def test_hardware_loop_policy_identity_and_mutation():
    span = ir.Span.unknown()
    i = ir.Var("i", ir.ScalarType(DataType.INDEX), span)
    zero, stop, step = [ir.ConstInt(n, DataType.INDEX, span) for n in (0, 8, 1)]
    body = ir.EvalStmt(zero, span)
    auto = ir.ForStmt(i, zero, stop, step, [], ir.ControlFlowBody([body], [], span), [], span)
    require = ir.ForStmt(
        i,
        zero,
        stop,
        step,
        [],
        ir.ControlFlowBody([body], [], span),
        [],
        span,
        hardware_loop_policy=ir.HardwareLoopPolicy.Require,
    )
    assert auto.hardware_loop_policy == ir.HardwareLoopPolicy.Auto
    assert require.hardware_loop_policy == ir.HardwareLoopPolicy.Require
    assert not ir.structural_equal(auto, require)
    assert ir.structural_hash(auto) != ir.structural_hash(require)
    restored = ir.deserialize(ir.serialize(require))
    ir.assert_structural_equal(require, restored)
    assert isinstance(restored, ir.ForStmt)
    assert restored.hardware_loop_policy == ir.HardwareLoopPolicy.Require

    class ChangeBound(ir.IRMutator):
        def visit_const_int(self, op):
            return ir.ConstInt(op.value + 1, op.dtype, op.span)

    mutated = ChangeBound().visit_stmt(require)
    assert isinstance(mutated, ir.ForStmt)
    assert isinstance(mutated.stop, ir.ConstInt)
    assert mutated.stop.value == 9
    assert mutated.hardware_loop_policy == ir.HardwareLoopPolicy.Require


def _policy_loop():
    span = ir.Span.unknown()
    return ir.ForStmt(
        ir.Var("i", ir.ScalarType(DataType.INDEX), span),
        ir.ConstInt(0, DataType.INDEX, span),
        ir.ConstInt(8, DataType.INDEX, span),
        ir.ConstInt(1, DataType.INDEX, span),
        [],
        ir.ControlFlowBody(ir.SeqStmts([], span), [], span),
        [],
        span,
    )


def test_legacy_for_stmt_defaults_to_auto():
    payload = bytearray(ir.serialize(_policy_loop()))
    offset = payload.index(b"fields") + len(b"fields")
    assert 0x80 <= payload[offset] <= 0x8F
    entry = b"\xb4hardware_loop_policy\x00"
    entry_offset = payload.index(entry)
    del payload[entry_offset : entry_offset + len(entry)]
    payload[offset] -= 1
    restored = ir.deserialize(bytes(payload))
    assert isinstance(restored, ir.ForStmt)
    assert restored.hardware_loop_policy == ir.HardwareLoopPolicy.Auto


@pytest.mark.parametrize("policy", [b"\x02", b"\xcd\x01\x00", b"\xff", b"\xc3", b"\xc0"])
def test_for_stmt_rejects_unknown_serialized_policy(policy):
    payload = ir.serialize(_policy_loop())
    old = b"\xb4hardware_loop_policy\x00"
    assert payload.count(old) == 1
    with pytest.raises(ValueError, match="hardware_loop_policy"):
        ir.deserialize(payload.replace(old, b"\xb4hardware_loop_policy" + policy))


@pytest.mark.parametrize("stop", [1, 8])
@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
def test_simplify_preserves_required_loop(stop, ascend_backend):
    # Nonempty Require loops must survive for later qualification, even when
    # Simplify could otherwise unfold a single trip.
    span = ir.Span.unknown()
    loop = _policy_loop()
    required = ir.ForStmt(
        loop.loop_var,
        loop.start,
        ir.ConstInt(stop, DataType.INDEX, span),
        loop.step,
        [],
        loop.body,
        [],
        span,
        hardware_loop_policy=ir.HardwareLoopPolicy.Require,
    )
    function = ir.Function(
        "main", [], [], ir.RegScopeStmt("", required, span), span, type=ir.FunctionType.AIV
    )
    program = ir.Program([function], "Required", span)
    # Text roundtrip support is PR2; retain property verification for this IR-only fixture.
    with passes.PassContext([passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)]):
        changed = passes.simplify()(program)
    result = changed.get_function("main")
    assert result is not None

    class RequiredLoops(ir.IRVisitor):
        def __init__(self):
            super().__init__()
            self.policies = []

        def visit_for_stmt(self, op):
            self.policies.append(op.hardware_loop_policy)
            super().visit_for_stmt(op)

    visitor = RequiredLoops()
    visitor.visit_stmt(result.body)
    assert visitor.policies == [ir.HardwareLoopPolicy.Require]


@pytest.mark.parametrize("policy", [ir.HardwareLoopPolicy.Auto, ir.HardwareLoopPolicy.Require])
@pytest.mark.parametrize("stop", [0, -1])
@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
def test_simplify_eliminates_empty_loop_and_preserves_initial_carry(policy, stop, ascend_backend):
    span = ir.Span.unknown()
    index_type = ir.ScalarType(DataType.INDEX)
    initial = ir.Var("initial", index_type, span)
    carry = ir.IterArg("carry", index_type, initial, span)
    result = ir.Var("result", index_type, span)
    loop = ir.ForStmt(
        ir.Var("i", index_type, span),
        ir.ConstInt(0, DataType.INDEX, span),
        ir.ConstInt(stop, DataType.INDEX, span),
        ir.ConstInt(1, DataType.INDEX, span),
        [carry],
        ir.ControlFlowBody([], [ir.ConstInt(99, DataType.INDEX, span)], span, span),
        [result],
        span,
        hardware_loop_policy=policy,
    )
    function = ir.Function(
        "main",
        [initial],
        [],
        ir.RegScopeStmt("", ir.SeqStmts([loop, ir.EvalStmt(result, span)], span), span),
        span,
        type=ir.FunctionType.AIV,
    )
    expected = ir.Function(
        "main",
        [initial],
        [],
        ir.RegScopeStmt(
            "", ir.SeqStmts([ir.AssignStmt(result, initial, span), ir.EvalStmt(result, span)], span), span
        ),
        span,
        type=ir.FunctionType.AIV,
    )
    with passes.PassContext([passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)]):
        changed = passes.simplify()(ir.Program([function], "Empty", span))
    ir.assert_structural_equal(changed, ir.Program([expected], "Empty", span))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
