# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for Stmt base class."""

from typing import cast

import pytest
from pypto import DataType, ir


class TestStmt:
    """Test Stmt base class properties through concrete subclass."""

    def test_stmt_creation(self):
        """Test creating a Stmt instance through concrete subclass."""
        span = ir.Span("test.py", 1, 1, 1, 10)
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        stmt = ir.AssignStmt(x, y, span)
        assert stmt is not None
        assert stmt.span.filename == "test.py"

    def test_stmt_has_span(self):
        """Test that Stmt has span attribute."""
        span = ir.Span("test.py", 10, 5, 10, 15)
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        stmt = ir.AssignStmt(x, y, span)
        assert stmt.span.begin_line == 10
        assert stmt.span.begin_column == 5

    def test_stmt_is_irnode(self):
        """Test that Stmt is an instance of IRNode."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        stmt = ir.AssignStmt(x, y, span)
        assert isinstance(stmt, ir.IRNode)

    def test_stmt_immutability(self):
        """Test that Stmt attributes are immutable."""
        span = ir.Span("test.py", 1, 1, 1, 5)
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        stmt = ir.AssignStmt(x, y, span)

        # Attempting to modify should raise AttributeError
        with pytest.raises(AttributeError):
            stmt.span = ir.Span("other.py", 2, 2, 2, 5)  # type: ignore

    def test_stmt_with_unknown_span(self):
        """Test creating Stmt with unknown span."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        stmt = ir.AssignStmt(x, y, span)
        assert stmt.span.is_valid() is False


class TestAssignStmt:
    """Test AssignStmt class."""

    def test_assign_stmt_creation(self):
        """Test creating an AssignStmt instance."""
        span = ir.Span("test.py", 1, 1, 1, 10)
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        assign = ir.AssignStmt(x, y, span)

        assert assign is not None
        assert assign.span.filename == "test.py"
        assert cast(ir.Var, assign.var).name_hint == "x"
        assert cast(ir.Var, assign.value).name_hint == "y"

    def test_assign_stmt_has_lhs_rhs(self):
        """Test that AssignStmt has var and value attributes."""
        span = ir.Span("test.py", 10, 5, 10, 15)
        dtype = DataType.INT64
        a = ir.Var("a", ir.ScalarType(dtype), span)
        b = ir.Var("b", ir.ScalarType(dtype), span)
        assign = ir.AssignStmt(a, b, span)

        assert assign.var is not None
        assert assign.value is not None
        assert cast(ir.Var, assign.var).name_hint == "a"
        assert cast(ir.Var, assign.value).name_hint == "b"

    def test_assign_stmt_is_stmt(self):
        """Test that AssignStmt is an instance of Stmt."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        assign = ir.AssignStmt(x, y, span)

        assert isinstance(assign, ir.Stmt)
        assert isinstance(assign, ir.IRNode)

    def test_assign_stmt_immutability(self):
        """Test that AssignStmt attributes are immutable."""
        span = ir.Span("test.py", 1, 1, 1, 5)
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        assign = ir.AssignStmt(x, y, span)

        # Attempting to modify should raise AttributeError
        with pytest.raises(AttributeError):
            assign.var = ir.Var("z", ir.ScalarType(dtype), span)  # type: ignore
        with pytest.raises(AttributeError):
            assign.value = ir.Var("w", ir.ScalarType(dtype), span)  # type: ignore

    def test_assign_stmt_with_different_expressions(self):
        """Test AssignStmt with different expression types."""
        span = ir.Span("test.py", 1, 1, 1, 10)
        dtype = DataType.INT64

        # Test with Var on value
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        assign1 = ir.AssignStmt(x, y, span)
        assert cast(ir.Var, assign1.var).name_hint == "x"
        assert cast(ir.Var, assign1.value).name_hint == "y"

        # Test with ConstInt on value
        c5 = ir.ConstInt(5, dtype, span)
        assign2 = ir.AssignStmt(x, c5, span)
        assert cast(ir.Var, assign2.var).name_hint == "x"
        assert cast(ir.ConstInt, assign2.value).value == 5

        # Test with Call on value
        op = ir.Op("add")
        z = ir.Var("z", ir.ScalarType(dtype), span)
        call = ir.Call(op, [x, z], span)
        assign3 = ir.AssignStmt(y, call, span)
        assert cast(ir.Var, assign3.var).name_hint == "y"
        assert isinstance(assign3.value, ir.Call)

        # Test with binary expression on value
        add_expr = ir.Add(x, z, dtype, span)
        assign4 = ir.AssignStmt(x, add_expr, span)
        assert cast(ir.Var, assign4.var).name_hint == "x"
        assert isinstance(assign4.value, ir.Add)


class TestControlFlowBody:
    """Test ControlFlowBody class."""

    def test_body_creation_with_value(self):
        """Test creating a ControlFlowBody instance with a value."""
        span = ir.Span("test.py", 1, 1, 1, 10)
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        body = ir.ControlFlowBody([], [x], span, span)

        assert body is not None
        assert body.span.filename == "test.py"
        assert len(body.yield_values) == 1
        assert isinstance(body.yield_values[0], ir.Var)
        assert body.yield_values[0].name_hint == "x"

    def test_body_creation_without_value(self):
        """Test creating a ControlFlowBody instance without a value."""
        span = ir.Span("test.py", 1, 1, 1, 10)
        body = ir.ControlFlowBody(span)

        assert body is not None
        assert body.span.filename == "test.py"
        assert len(body.yield_values) == 0

    def test_body_has_value_attribute(self):
        """Test that ControlFlowBody has value attribute."""
        span = ir.Span("test.py", 10, 5, 10, 15)
        dtype = DataType.INT64
        a = ir.Var("a", ir.ScalarType(dtype), span)
        body = ir.ControlFlowBody([], [a], span, span)

        assert len(body.yield_values) == 1
        assert isinstance(body.yield_values[0], ir.Var)
        assert body.yield_values[0].name_hint == "a"

    def test_body_is_stmt(self):
        """Test that ControlFlowBody inherits directly from IRNode."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        body = ir.ControlFlowBody([], [x], span, span)

        assert not isinstance(body, ir.Stmt)
        assert isinstance(body, ir.IRNode)

    def test_body_immutability(self):
        """Test that ControlFlowBody attributes are immutable."""
        span = ir.Span("test.py", 1, 1, 1, 5)
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        body = ir.ControlFlowBody([], [x], span, span)

        # Attempting to modify should raise AttributeError
        with pytest.raises(AttributeError):
            body.yield_values = [y]  # type: ignore

    def test_body_with_multiple_vars(self):
        """Test ControlFlowBody with multiple variables."""
        span = ir.Span("test.py", 1, 1, 1, 10)
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        z = ir.Var("z", ir.ScalarType(dtype), span)

        # Test with single Var
        body1 = ir.ControlFlowBody([], [x], span, span)
        assert len(body1.yield_values) == 1
        assert isinstance(body1.yield_values[0], ir.Var)
        assert body1.yield_values[0].name_hint == "x"

        # Test with multiple Vars
        body2 = ir.ControlFlowBody([], [x, y], span, span)
        assert len(body2.yield_values) == 2
        assert isinstance(body2.yield_values[0], ir.Var)
        assert isinstance(body2.yield_values[1], ir.Var)
        assert body2.yield_values[0].name_hint == "x"
        assert body2.yield_values[1].name_hint == "y"

        # Test with three Vars
        body3 = ir.ControlFlowBody([], [x, y, z], span, span)
        assert len(body3.yield_values) == 3
        assert isinstance(body3.yield_values[0], ir.Var)
        assert isinstance(body3.yield_values[1], ir.Var)
        assert isinstance(body3.yield_values[2], ir.Var)
        assert body3.yield_values[0].name_hint == "x"
        assert body3.yield_values[1].name_hint == "y"
        assert body3.yield_values[2].name_hint == "z"


class TestReturnStmt:
    """Test ReturnStmt class."""

    def test_return_stmt_creation_with_value(self):
        """Test creating a ReturnStmt instance with a value."""
        span = ir.Span("test.py", 1, 1, 1, 10)
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        return_stmt = ir.ReturnStmt([x], span)

        assert return_stmt is not None
        assert return_stmt.span.filename == "test.py"
        assert len(return_stmt.value) == 1
        assert isinstance(return_stmt.value[0], ir.Var)
        assert cast(ir.Var, return_stmt.value[0]).name_hint == "x"

    def test_return_stmt_creation_without_value(self):
        """Test creating a ReturnStmt instance without a value."""
        span = ir.Span("test.py", 1, 1, 1, 10)
        return_stmt = ir.ReturnStmt(span)

        assert return_stmt is not None
        assert return_stmt.span.filename == "test.py"
        assert len(return_stmt.value) == 0

    def test_return_stmt_has_value_attribute(self):
        """Test that ReturnStmt has value attribute."""
        span = ir.Span("test.py", 10, 5, 10, 15)
        dtype = DataType.INT64
        a = ir.Var("a", ir.ScalarType(dtype), span)
        return_stmt = ir.ReturnStmt([a], span)

        assert len(return_stmt.value) == 1
        assert isinstance(return_stmt.value[0], ir.Var)
        assert cast(ir.Var, return_stmt.value[0]).name_hint == "a"

    def test_return_stmt_is_stmt(self):
        """Test that ReturnStmt is an instance of Stmt."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        return_stmt = ir.ReturnStmt([x], span)

        assert isinstance(return_stmt, ir.Stmt)
        assert isinstance(return_stmt, ir.IRNode)

    def test_return_stmt_immutability(self):
        """Test that ReturnStmt attributes are immutable."""
        span = ir.Span("test.py", 1, 1, 1, 5)
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        return_stmt = ir.ReturnStmt([x], span)

        # Attempting to modify should raise AttributeError
        with pytest.raises(AttributeError):
            return_stmt.value = [y]  # type: ignore

    def test_return_stmt_with_multiple_values(self):
        """Test ReturnStmt with multiple values."""
        span = ir.Span("test.py", 1, 1, 1, 10)
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        z = ir.Var("z", ir.ScalarType(dtype), span)

        # Test with single value
        return_stmt1 = ir.ReturnStmt([x], span)
        assert len(return_stmt1.value) == 1
        assert cast(ir.Var, return_stmt1.value[0]).name_hint == "x"

        # Test with multiple values
        return_stmt2 = ir.ReturnStmt([x, y], span)
        assert len(return_stmt2.value) == 2
        assert cast(ir.Var, return_stmt2.value[0]).name_hint == "x"
        assert cast(ir.Var, return_stmt2.value[1]).name_hint == "y"

        # Test with three values
        return_stmt3 = ir.ReturnStmt([x, y, z], span)
        assert len(return_stmt3.value) == 3
        assert cast(ir.Var, return_stmt3.value[0]).name_hint == "x"
        assert cast(ir.Var, return_stmt3.value[1]).name_hint == "y"
        assert cast(ir.Var, return_stmt3.value[2]).name_hint == "z"

    def test_return_stmt_with_expressions(self):
        """Test ReturnStmt with different expression types."""
        span = ir.Span("test.py", 1, 1, 1, 10)
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)

        # Test with constant
        const_val = ir.ConstInt(42, dtype, span)
        return_stmt1 = ir.ReturnStmt([const_val], span)
        assert len(return_stmt1.value) == 1
        assert isinstance(return_stmt1.value[0], ir.ConstInt)
        assert cast(ir.ConstInt, return_stmt1.value[0]).value == 42

        # Test with binary expression
        add_expr = ir.Add(x, y, dtype, span)
        return_stmt2 = ir.ReturnStmt([add_expr], span)
        assert len(return_stmt2.value) == 1
        assert isinstance(return_stmt2.value[0], ir.Add)

        # Test with call
        op = ir.Op("func")
        call = ir.Call(op, [x, y], span)
        return_stmt3 = ir.ReturnStmt([call], span)
        assert len(return_stmt3.value) == 1
        assert isinstance(return_stmt3.value[0], ir.Call)

        # Test with mixed types
        return_stmt4 = ir.ReturnStmt([x, const_val, add_expr], span)
        assert len(return_stmt4.value) == 3
        assert isinstance(return_stmt4.value[0], ir.Var)
        assert isinstance(return_stmt4.value[1], ir.ConstInt)
        assert isinstance(return_stmt4.value[2], ir.Add)

    def test_return_stmt_empty_value_list(self):
        """Test ReturnStmt with explicitly empty value list."""
        span = ir.Span("test.py", 1, 1, 1, 10)
        return_stmt = ir.ReturnStmt([], span)

        assert return_stmt is not None
        assert len(return_stmt.value) == 0
        assert isinstance(return_stmt, ir.Stmt)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
