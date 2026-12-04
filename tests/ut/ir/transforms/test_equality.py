# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for IR hash and equality functionality."""

import pytest
from pypto import DataType, ir


class TestReferenceEquality:
    """Tests for reference equality (pointer-based)."""

    def test_different_pointers_not_equal(self):
        """Test that different pointers with same structure are not reference-equal."""
        x1 = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        x2 = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())

        # Different objects, even with same content
        assert x1 != x2

    def test_different_content_not_equal(self):
        """Test that different variables are not equal."""
        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())

        assert x != y

    def test_inequality_operator(self):
        """Test reference inequality (use 'is not' for pointer comparison)."""
        x1 = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        x2 = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())

        # Use 'is not' for reference inequality checks since == now creates IR expressions
        assert x1 is not x2
        assert id(x1) != id(x2)

    """Tests for structural equality function."""

    def test_same_var_structural_equal(self):
        """Test that variables with same name are structurally equal with auto mapping."""
        x1 = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        x2 = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())

        # Different objects, need auto mapping to be equal
        ir.assert_structural_equal(x1, x2, enable_auto_mapping=True)

    def test_different_var_not_structural_equal(self):
        """Test that variables with different names are not structurally equal."""
        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())

        assert not ir.structural_equal(x, y)

    def test_same_const_structural_equal(self):
        """Test that constants with same value are structurally equal."""
        c1 = ir.ConstInt(42, DataType.INT64, ir.Span.unknown())
        c2 = ir.ConstInt(42, DataType.INT64, ir.Span.unknown())

        ir.assert_structural_equal(c1, c2)

    def test_different_const_not_structural_equal(self):
        """Test that constants with different values are not structurally equal."""
        c1 = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())
        c2 = ir.ConstInt(2, DataType.INT64, ir.Span.unknown())

        assert not ir.structural_equal(c1, c2)

    def test_const_bool_structural_equal(self):
        """Test that ConstBool with same value are structurally equal."""
        b_true1 = ir.ConstBool(True, ir.Span.unknown())
        b_true2 = ir.ConstBool(True, ir.Span.unknown())
        b_false1 = ir.ConstBool(False, ir.Span.unknown())
        b_false2 = ir.ConstBool(False, ir.Span.unknown())

        ir.assert_structural_equal(b_true1, b_true2)
        ir.assert_structural_equal(b_false1, b_false2)
        assert not ir.structural_equal(b_true1, b_false1)

    def test_different_types_not_equal(self):
        """Test that different expression types are not structurally equal."""
        var = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        const = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())

        assert not ir.structural_equal(var, const)

    def test_binary_expr_structural_equal(self):
        """Test structural equality of binary expressions."""
        x1 = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y1 = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        add1 = ir.Add(x1, y1, DataType.INT64, ir.Span.unknown())

        x2 = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y2 = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        add2 = ir.Add(x2, y2, DataType.INT64, ir.Span.unknown())

        # Same structure with auto mapping
        ir.assert_structural_equal(add1, add2, enable_auto_mapping=True)

    def test_different_binary_ops_not_equal(self):
        """Test that different binary operations are not structurally equal."""
        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())

        add_expr = ir.Add(x, y, DataType.INT64, ir.Span.unknown())
        sub_expr = ir.Sub(x, y, DataType.INT64, ir.Span.unknown())

        assert not ir.structural_equal(add_expr, sub_expr)

    def test_operand_order_matters_in_equality(self):
        """Test that operand order matters for structural equality."""
        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())

        add1 = ir.Add(x, y, DataType.INT64, ir.Span.unknown())  # x + y
        add2 = ir.Add(y, x, DataType.INT64, ir.Span.unknown())  # y + x

        # Different operand order
        assert not ir.structural_equal(add1, add2)

    def test_nested_expressions_structural_equal(self):
        """Test structural equality of nested expressions."""
        # Build (x + 5) * 2
        x1 = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        c5_1 = ir.ConstInt(5, DataType.INT64, ir.Span.unknown())
        c2_1 = ir.ConstInt(2, DataType.INT64, ir.Span.unknown())
        expr1 = ir.Mul(
            ir.Add(x1, c5_1, DataType.INT64, ir.Span.unknown()), c2_1, DataType.INT64, ir.Span.unknown()
        )

        x2 = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        c5_2 = ir.ConstInt(5, DataType.INT64, ir.Span.unknown())
        c2_2 = ir.ConstInt(2, DataType.INT64, ir.Span.unknown())
        expr2 = ir.Mul(
            ir.Add(x2, c5_2, DataType.INT64, ir.Span.unknown()), c2_2, DataType.INT64, ir.Span.unknown()
        )

        ir.assert_structural_equal(expr1, expr2, enable_auto_mapping=True)

    def test_different_nested_structure_not_equal(self):
        """Test that different nested structures are not equal."""
        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        c5 = ir.ConstInt(5, DataType.INT64, ir.Span.unknown())
        c2 = ir.ConstInt(2, DataType.INT64, ir.Span.unknown())

        expr1 = ir.Mul(
            ir.Add(x, c5, DataType.INT64, ir.Span.unknown()), c2, DataType.INT64, ir.Span.unknown()
        )  # (x + 5) * 2
        expr2 = ir.Add(
            ir.Mul(x, c5, DataType.INT64, ir.Span.unknown()), c2, DataType.INT64, ir.Span.unknown()
        )  # (x * 5) + 2

        assert not ir.structural_equal(expr1, expr2)

    def test_unary_expr_structural_equal(self):
        """Test structural equality of unary expressions."""
        x1 = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        neg1 = ir.Neg(x1, DataType.INT64, ir.Span.unknown())

        x2 = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        neg2 = ir.Neg(x2, DataType.INT64, ir.Span.unknown())

        ir.assert_structural_equal(neg1, neg2, enable_auto_mapping=True)

    def test_different_unary_ops_not_equal(self):
        """Test that different unary operations are not equal."""
        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())

        neg_expr = ir.Neg(x, DataType.INT64, ir.Span.unknown())
        abs_expr = ir.Abs(x, DataType.INT64, ir.Span.unknown())

        assert not ir.structural_equal(neg_expr, abs_expr)

    def test_call_expr_structural_equal(self):
        """Test structural equality of call expressions."""
        op1 = ir.Op("func")
        op2 = ir.Op("func")

        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())

        call1 = ir.Call(op1, [x, y], ir.Span.unknown())
        call2 = ir.Call(op2, [x, y], ir.Span.unknown())

        # Same op name and args
        ir.assert_structural_equal(call1, call2)

    def test_different_op_names_not_equal(self):
        """Test that calls with different op names are not equal."""
        op1 = ir.Op("func1")
        op2 = ir.Op("func2")

        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())

        call1 = ir.Call(op1, [x], ir.Span.unknown())
        call2 = ir.Call(op2, [x], ir.Span.unknown())

        assert not ir.structural_equal(call1, call2)

    def test_different_arg_count_not_equal(self):
        """Test that calls with different argument counts are not equal."""
        op = ir.Op("func")

        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())

        call1 = ir.Call(op, [x], ir.Span.unknown())
        call2 = ir.Call(op, [x, y], ir.Span.unknown())

        assert not ir.structural_equal(call1, call2)

    def test_empty_call_args_equal(self):
        """Test that calls with empty args lists can be equal."""
        op1 = ir.Op("func")
        op2 = ir.Op("func")

        call1 = ir.Call(op1, [], ir.Span.unknown())
        call2 = ir.Call(op2, [], ir.Span.unknown())

        ir.assert_structural_equal(call1, call2)

    def test_stmt_different_from_expr_not_equal(self):
        """Test that Stmt and Expr nodes are not structurally equal."""
        span = ir.Span.unknown()

        assign = ir.AssignStmt(
            ir.Var("x", ir.ScalarType(DataType.INT64), span),
            ir.Var("y", ir.ScalarType(DataType.INT64), span),
            span,
        )
        expr = ir.Var("x", ir.ScalarType(DataType.INT64), span)

        # Different IR node types should not be equal
        assert not ir.structural_equal(assign, expr)

    def test_assign_stmt_structural_equal(self):
        """Test structural equality of AssignStmt nodes."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x1 = ir.Var("x", ir.ScalarType(dtype), span)
        y1 = ir.Var("y", ir.ScalarType(dtype), span)
        x2 = ir.Var("x", ir.ScalarType(dtype), span)
        y2 = ir.Var("y", ir.ScalarType(dtype), span)

        assign1 = ir.AssignStmt(x1, y1, span)
        assign2 = ir.AssignStmt(x2, y2, span)

        # Different variable pointers, so not equal without auto_mapping
        assert not ir.structural_equal(assign1, assign2, enable_auto_mapping=False)
        # With auto_mapping, they should be equal
        ir.assert_structural_equal(assign1, assign2, enable_auto_mapping=True)

    def test_assign_stmt_different_var_not_equal(self):
        """Test AssignStmt nodes with different var are not equal."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        z = ir.Var("z", ir.ScalarType(dtype), span)

        assign1 = ir.AssignStmt(x, y, span)
        assign2 = ir.AssignStmt(z, y, span)

        ir.assert_structural_equal(assign1, assign2, enable_auto_mapping=True)

    def test_assign_stmt_different_value_not_equal(self):
        """Test AssignStmt nodes with different value are not equal."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        z = ir.Var("z", ir.ScalarType(dtype), span)

        assign1 = ir.AssignStmt(x, y, span)
        assign2 = ir.AssignStmt(x, z, span)

        # Different value, so not equal
        assert not ir.structural_equal(assign1, assign2, enable_auto_mapping=False)
        # With auto_mapping, they should be equal (x maps to x, y maps to z)
        ir.assert_structural_equal(assign1, assign2, enable_auto_mapping=True)

    def test_assign_stmt_different_from_base_stmt_not_equal(self):
        """Test AssignStmt and different Stmt type are not equal."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)

        assign = ir.AssignStmt(x, y, span)
        other_stmt = ir.ControlFlowBody([], [x], span, span)

        # Different types, so not equal
        assert not ir.structural_equal(assign, other_stmt)

    def test_yield_stmt_structural_equal(self):
        """Test structural equality of ControlFlowBody nodes."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x1 = ir.Var("x", ir.ScalarType(dtype), span)
        y1 = ir.Var("y", ir.ScalarType(dtype), span)
        x2 = ir.Var("x", ir.ScalarType(dtype), span)
        y2 = ir.Var("y", ir.ScalarType(dtype), span)

        yield_stmt1 = ir.ControlFlowBody([], [x1, y1], span, span)
        yield_stmt2 = ir.ControlFlowBody([], [x2, y2], span, span)

        # Different variable pointers, so not equal without auto_mapping
        assert not ir.structural_equal(yield_stmt1, yield_stmt2, enable_auto_mapping=False)
        # With auto_mapping, they should be equal
        ir.assert_structural_equal(yield_stmt1, yield_stmt2, enable_auto_mapping=True)

    def test_yield_stmt_different_vars_not_equal(self):
        """Test ControlFlowBody nodes with different vars are not equal."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        z = ir.Var("z", ir.ScalarType(dtype), span)

        yield_stmt1 = ir.ControlFlowBody([], [x, y], span, span)
        yield_stmt2 = ir.ControlFlowBody([], [x, z], span, span)

        assert not ir.structural_equal(yield_stmt1, yield_stmt2)

    def test_yield_stmt_empty_vs_non_empty_not_equal(self):
        """Test ControlFlowBody nodes with empty and non-empty value lists are not equal."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)

        yield_stmt1 = ir.ControlFlowBody([], [], span, span)
        yield_stmt2 = ir.ControlFlowBody([], [x], span, span)

        assert not ir.structural_equal(yield_stmt1, yield_stmt2)

    def test_yield_stmt_different_from_base_stmt_not_equal(self):
        """Test ControlFlowBody and different Stmt type are not equal."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)

        yield_stmt = ir.ControlFlowBody([], [x], span, span)
        other_stmt = ir.AssignStmt(x, y, span)

        assert not ir.structural_equal(yield_stmt, other_stmt)


class TestHashEqualityConsistency:
    """Test that hash and equality are consistent."""

    def test_equal_implies_same_hash(self):
        """Test that structurally equal expressions have the same hash."""
        # Create several pairs of structurally equal expressions
        test_cases = [
            (
                ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown()),
                ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown()),
            ),
            (
                ir.ConstInt(42, DataType.INT64, ir.Span.unknown()),
                ir.ConstInt(42, DataType.INT64, ir.Span.unknown()),
            ),
            (
                ir.Add(
                    ir.Var("a", ir.ScalarType(DataType.INT64), ir.Span.unknown()),
                    ir.Var("b", ir.ScalarType(DataType.INT64), ir.Span.unknown()),
                    DataType.INT64,
                    ir.Span.unknown(),
                ),
                ir.Add(
                    ir.Var("a", ir.ScalarType(DataType.INT64), ir.Span.unknown()),
                    ir.Var("b", ir.ScalarType(DataType.INT64), ir.Span.unknown()),
                    DataType.INT64,
                    ir.Span.unknown(),
                ),
            ),
            (
                ir.Neg(
                    ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown()),
                    DataType.INT64,
                    ir.Span.unknown(),
                ),
                ir.Neg(
                    ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown()),
                    DataType.INT64,
                    ir.Span.unknown(),
                ),
            ),
            (
                ir.AssignStmt(
                    ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown()),
                    ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown()),
                    ir.Span.unknown(),
                ),
                ir.AssignStmt(
                    ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown()),
                    ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown()),
                    ir.Span.unknown(),
                ),
            ),
        ]

        # These are bare fragments, so their vars are free -- there is no def point to
        # remap them at, hence enable_auto_mapping (matching the rest of this file).
        # Assert equality rather than branching on it: a structural_equal regression
        # toward False would otherwise skip the hash check below and silence the very
        # inconsistency this test exists to catch.
        for expr1, expr2 in test_cases:
            ir.assert_structural_equal(expr1, expr2, enable_auto_mapping=True)
            assert ir.structural_hash(expr1, enable_auto_mapping=True) == ir.structural_hash(
                expr2, enable_auto_mapping=True
            ), f"Equal expressions should have same hash: {expr1} vs {expr2}"

    def test_deep_nested_consistency(self):
        """Test hash/equality consistency for deeply nested expressions."""

        # Build: (((x + 1) - 2) * 3) / 4
        def build_expr(dtype, sp):
            x = ir.Var("x", ir.ScalarType(dtype), sp)
            c1 = ir.ConstInt(1, dtype, sp)
            c2 = ir.ConstInt(2, dtype, sp)
            c3 = ir.ConstInt(3, dtype, sp)
            c4 = ir.ConstInt(4, dtype, sp)

            return ir.FloatDiv(
                ir.Mul(ir.Sub(ir.Add(x, c1, dtype, sp), c2, dtype, sp), c3, dtype, sp), c4, dtype, sp
            )

        expr1 = build_expr(DataType.INT64, ir.Span.unknown())
        expr2 = build_expr(DataType.INT64, ir.Span.unknown())

        ir.assert_structural_equal(expr1, expr2, enable_auto_mapping=True)
        assert ir.structural_hash(expr1, enable_auto_mapping=True) == ir.structural_hash(
            expr2, enable_auto_mapping=True
        )


class TestEdgeCases:
    """Test edge cases and special scenarios."""

    def test_comparison_operations(self):
        """Test all comparison operation types."""
        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())

        ops = [
            (ir.Eq, ir.Eq),
            (ir.Ne, ir.Ne),
            (ir.Lt, ir.Lt),
            (ir.Le, ir.Le),
            (ir.Gt, ir.Gt),
            (ir.Ge, ir.Ge),
        ]

        for op1, op2 in ops:
            expr1 = op1(x, y, DataType.INT64, ir.Span.unknown())
            expr2 = op2(x, y, DataType.INT64, ir.Span.unknown())
            ir.assert_structural_equal(expr1, expr2)

    def test_logical_operations(self):
        """Test all logical operation types."""
        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())

        ops = [(ir.And, ir.And), (ir.Or, ir.Or), (ir.Xor, ir.Xor)]

        for op1, op2 in ops:
            expr1 = op1(x, y, DataType.INT64, ir.Span.unknown())
            expr2 = op2(x, y, DataType.INT64, ir.Span.unknown())
            ir.assert_structural_equal(expr1, expr2)

    def test_bitwise_operations(self):
        """Test all bitwise operation types."""
        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())

        ops = [
            (ir.BitAnd, ir.BitAnd),
            (ir.BitOr, ir.BitOr),
            (ir.BitXor, ir.BitXor),
            (ir.BitShiftLeft, ir.BitShiftLeft),
            (ir.BitShiftRight, ir.BitShiftRight),
        ]

        for op1, op2 in ops:
            expr1 = op1(x, y, DataType.INT64, ir.Span.unknown())
            expr2 = op2(x, y, DataType.INT64, ir.Span.unknown())
            ir.assert_structural_equal(expr1, expr2)

    def test_all_unary_operations(self):
        """Test all unary operation types."""
        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())

        ops = [(ir.Abs, ir.Abs), (ir.Neg, ir.Neg), (ir.Not, ir.Not), (ir.BitNot, ir.BitNot)]

        for op1, op2 in ops:
            expr1 = op1(x, DataType.INT64, ir.Span.unknown())
            expr2 = op2(x, DataType.INT64, ir.Span.unknown())
            ir.assert_structural_equal(expr1, expr2)

    def test_math_operations(self):
        """Test mathematical operation types."""
        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())

        ops = [(ir.Min, ir.Min), (ir.Max, ir.Max), (ir.Pow, ir.Pow)]

        for op1, op2 in ops:
            expr1 = op1(x, y, DataType.INT64, ir.Span.unknown())
            expr2 = op2(x, y, DataType.INT64, ir.Span.unknown())
            ir.assert_structural_equal(expr1, expr2)


class TestAutoMapping:
    """Tests for auto mapping feature in structural equality and hash."""

    def test_auto_mapping_simple_vars_equal(self):
        """Test that x+1 equals y+1 with auto mapping enabled."""
        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        c1_1 = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())
        c1_2 = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())

        expr1 = ir.Add(x, c1_1, DataType.INT64, ir.Span.unknown())  # x + 1
        expr2 = ir.Add(y, c1_2, DataType.INT64, ir.Span.unknown())  # y + 1

        # Without auto mapping, they should NOT be equal
        assert not ir.structural_equal(expr1, expr2, enable_auto_mapping=False)

        # With auto mapping, they SHOULD be equal
        ir.assert_structural_equal(expr1, expr2, enable_auto_mapping=True)

    def test_auto_mapping_simple_vars_not_equal(self):
        """Test that x+1 does not equal y+1 without auto mapping."""
        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        c1 = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())

        expr1 = ir.Add(x, c1, DataType.INT64, ir.Span.unknown())  # x + 1
        expr2 = ir.Add(y, c1, DataType.INT64, ir.Span.unknown())  # y + 1

        # Without auto mapping (default), they should NOT be equal
        assert not ir.structural_equal(expr1, expr2)
        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        c1 = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())

        expr1 = ir.Add(x, c1, DataType.INT64, ir.Span.unknown())  # x + 1
        expr2 = ir.Add(y, c1, DataType.INT64, ir.Span.unknown())  # y + 1

        # Without auto mapping (default), they should NOT be equal
        assert not ir.structural_equal(expr1, expr2)

    def test_auto_mapping_hash_consistency(self):
        """Test that x+1 and y+1 hash to same value with auto mapping."""
        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        c1_1 = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())
        c1_2 = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())

        expr1 = ir.Add(x, c1_1, DataType.INT64, ir.Span.unknown())  # x + 1
        expr2 = ir.Add(y, c1_2, DataType.INT64, ir.Span.unknown())  # y + 1

        # Without auto mapping, hashes should be different
        hash1_no_auto = ir.structural_hash(expr1, enable_auto_mapping=False)
        hash2_no_auto = ir.structural_hash(expr2, enable_auto_mapping=False)
        assert hash1_no_auto != hash2_no_auto

        # With auto mapping, hashes should be the same
        hash1_auto = ir.structural_hash(expr1, enable_auto_mapping=True)
        hash2_auto = ir.structural_hash(expr2, enable_auto_mapping=True)
        assert hash1_auto == hash2_auto

    def test_auto_mapping_multiple_vars(self):
        """Test auto mapping with multiple different variables."""

        # Build: (x + y) * z
        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        z = ir.Var("z", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        expr1 = ir.Mul(ir.Add(x, y, DataType.INT64, ir.Span.unknown()), z, DataType.INT64, ir.Span.unknown())

        # Build: (a + b) * c
        a = ir.Var("a", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        b = ir.Var("b", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        c = ir.Var("c", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        expr2 = ir.Mul(ir.Add(a, b, DataType.INT64, ir.Span.unknown()), c, DataType.INT64, ir.Span.unknown())

        # Without auto mapping, should not be equal
        assert not ir.structural_equal(expr1, expr2, enable_auto_mapping=False)

        # With auto mapping, should be equal
        ir.assert_structural_equal(expr1, expr2, enable_auto_mapping=True)

        # Hashes should also match with auto mapping
        assert ir.structural_hash(expr1, enable_auto_mapping=True) == ir.structural_hash(
            expr2, enable_auto_mapping=True
        )

    def test_auto_mapping_consistent_mapping(self):
        """Test that auto mapping maintains consistent variable mapping."""
        # Build: x + x (same variable used twice)
        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        expr1 = ir.Add(x, x, DataType.INT64, ir.Span.unknown())

        # Build: y + y (same variable used twice)
        y = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        expr2 = ir.Add(y, y, DataType.INT64, ir.Span.unknown())

        # With auto mapping, x maps to y consistently
        ir.assert_structural_equal(expr1, expr2, enable_auto_mapping=True)

    def test_auto_mapping_inconsistent_mapping_fails(self):
        """Test that inconsistent variable mapping is rejected."""
        # Build: x + x (same variable used twice)
        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        expr1 = ir.Add(x, x, DataType.INT64, ir.Span.unknown())

        # Build: y + z (different variables)
        y = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        z = ir.Var("z", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        expr2 = ir.Add(y, z, DataType.INT64, ir.Span.unknown())

        # With auto mapping, this should fail because x can't map to both y and z
        assert not ir.structural_equal(expr1, expr2, enable_auto_mapping=True)

    def test_auto_mapping_different_vars_vs_same_var(self):
        """Test that Var(x) + Var(y) is not equal to Var(a) + Var(a)."""
        # Build: x + y (two different variables)
        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        expr1 = ir.Add(x, y, DataType.INT64, ir.Span.unknown())

        # Build: a + a (same variable used twice)
        a = ir.Var("a", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        expr2 = ir.Add(a, a, DataType.INT64, ir.Span.unknown())

        # Without auto mapping, they should not be equal
        assert not ir.structural_equal(expr1, expr2, enable_auto_mapping=False)

        # With auto mapping, they should still not be equal because:
        # - x and y are different variables
        # - They cannot both map to the same variable a
        assert not ir.structural_equal(expr1, expr2, enable_auto_mapping=True)

        # Hashes should also be different
        hash1 = ir.structural_hash(expr1, enable_auto_mapping=True)
        hash2 = ir.structural_hash(expr2, enable_auto_mapping=True)
        assert hash1 != hash2

    def test_auto_mapping_complex_expression(self):
        """Test auto mapping with complex nested expressions."""

        # Build: ((x + 1) * (y - 2)) / (x + y)
        x1 = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y1 = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        c1_1 = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())
        c2_1 = ir.ConstInt(2, DataType.INT64, ir.Span.unknown())
        expr1 = ir.FloatDiv(
            ir.Mul(
                ir.Add(x1, c1_1, DataType.INT64, ir.Span.unknown()),
                ir.Sub(y1, c2_1, DataType.INT64, ir.Span.unknown()),
                DataType.INT64,
                ir.Span.unknown(),
            ),
            ir.Add(x1, y1, DataType.INT64, ir.Span.unknown()),
            DataType.INT64,
            ir.Span.unknown(),
        )

        # Build: ((a + 1) * (b - 2)) / (a + b)
        a = ir.Var("a", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        b = ir.Var("b", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        c1_2 = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())
        c2_2 = ir.ConstInt(2, DataType.INT64, ir.Span.unknown())
        expr2 = ir.FloatDiv(
            ir.Mul(
                ir.Add(a, c1_2, DataType.INT64, ir.Span.unknown()),
                ir.Sub(b, c2_2, DataType.INT64, ir.Span.unknown()),
                DataType.INT64,
                ir.Span.unknown(),
            ),
            ir.Add(a, b, DataType.INT64, ir.Span.unknown()),
            DataType.INT64,
            ir.Span.unknown(),
        )

        # With auto mapping: x->a, y->b consistently
        ir.assert_structural_equal(expr1, expr2, enable_auto_mapping=True)
        assert ir.structural_hash(expr1, enable_auto_mapping=True) == ir.structural_hash(
            expr2, enable_auto_mapping=True
        )

    def test_auto_mapping_same_vars_still_equal(self):
        """Test that expressions with same variable names are still equal with auto mapping."""
        x1 = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        x2 = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        c1 = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())
        c2 = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())

        expr1 = ir.Add(x1, c1, DataType.INT64, ir.Span.unknown())
        expr2 = ir.Add(x2, c2, DataType.INT64, ir.Span.unknown())

        # Should be equal both with and without auto mapping
        assert not ir.structural_equal(expr1, expr2, enable_auto_mapping=False)
        ir.assert_structural_equal(expr1, expr2, enable_auto_mapping=True)

    def test_auto_mapping_default_false(self):
        """Test that auto mapping is disabled by default."""
        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        c1 = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())

        expr1 = ir.Add(x, c1, DataType.INT64, ir.Span.unknown())
        expr2 = ir.Add(y, c1, DataType.INT64, ir.Span.unknown())

        # Default behavior should require exact variable name match
        assert not ir.structural_equal(expr1, expr2)

        # Hash should also include variable names by default
        assert ir.structural_hash(expr1) != ir.structural_hash(expr2)

    def test_auto_mapping_with_unary_ops(self):
        """Test auto mapping with unary operations."""

        # Build: -x
        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        expr1 = ir.Neg(x, DataType.INT64, ir.Span.unknown())

        # Build: -y
        y = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        expr2 = ir.Neg(y, DataType.INT64, ir.Span.unknown())

        # With auto mapping, should be equal
        ir.assert_structural_equal(expr1, expr2, enable_auto_mapping=True)
        assert ir.structural_hash(expr1, enable_auto_mapping=True) == ir.structural_hash(
            expr2, enable_auto_mapping=True
        )

    def test_auto_mapping_with_call_expr(self):
        """Test auto mapping with call expressions."""
        op = ir.Op("func")

        # Build: func(x, y)
        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        call1 = ir.Call(op, [x, y], ir.Span.unknown())

        # Build: func(a, b)
        a = ir.Var("a", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        b = ir.Var("b", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        call2 = ir.Call(op, [a, b], ir.Span.unknown())

        # With auto mapping, should be equal
        ir.assert_structural_equal(call1, call2, enable_auto_mapping=True)
        assert ir.structural_hash(call1, enable_auto_mapping=True) == ir.structural_hash(
            call2, enable_auto_mapping=True
        )

    def test_auto_mapping_with_assign_stmt(self):
        """Test auto mapping with AssignStmt."""
        # Build: x = y
        x1 = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y1 = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        assign1 = ir.AssignStmt(x1, y1, ir.Span.unknown())

        # Build: a = b
        a = ir.Var("a", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        b = ir.Var("b", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        assign2 = ir.AssignStmt(a, b, ir.Span.unknown())

        ir.assert_structural_equal(assign1, assign2, enable_auto_mapping=True)
        assert not ir.structural_equal(assign1, assign2, enable_auto_mapping=False)

        hash_with_auto1 = ir.structural_hash(assign1, enable_auto_mapping=True)
        hash_with_auto2 = ir.structural_hash(assign2, enable_auto_mapping=True)
        assert hash_with_auto1 == hash_with_auto2

        hash_without_auto1 = ir.structural_hash(assign1, enable_auto_mapping=False)
        hash_without_auto2 = ir.structural_hash(assign2, enable_auto_mapping=False)
        assert hash_without_auto1 != hash_without_auto2

    def test_auto_mapping_assign_stmt_different_var_same_value(self):
        """Test auto mapping with AssignStmt where var differs but value is same."""
        # Build: x = y
        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        assign1 = ir.AssignStmt(x, y, ir.Span.unknown())

        # Build: z = y
        z = ir.Var("z", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        assign2 = ir.AssignStmt(z, y, ir.Span.unknown())

        equal_with_auto = ir.structural_equal(assign1, assign2, enable_auto_mapping=True)
        assert equal_with_auto

        hash_with_auto1 = ir.structural_hash(assign1, enable_auto_mapping=True)
        hash_with_auto2 = ir.structural_hash(assign2, enable_auto_mapping=True)
        assert hash_with_auto1 == hash_with_auto2

        equal_without_auto = ir.structural_equal(assign1, assign2, enable_auto_mapping=False)
        assert equal_without_auto

        hash_without_auto1 = ir.structural_hash(assign1, enable_auto_mapping=False)
        hash_without_auto2 = ir.structural_hash(assign2, enable_auto_mapping=False)
        assert hash_without_auto1 == hash_without_auto2

    def test_auto_mapping_assign_stmt_same_var_different_value(self):
        """Test auto mapping with AssignStmt where var is same but value differs."""
        # Build: x = y
        x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        assign1 = ir.AssignStmt(x, y, ir.Span.unknown())

        # Build: x = z
        z = ir.Var("z", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        assign2 = ir.AssignStmt(x, z, ir.Span.unknown())

        equal_with_auto = ir.structural_equal(assign1, assign2, enable_auto_mapping=True)
        assert equal_with_auto

        hash_with_auto1 = ir.structural_hash(assign1, enable_auto_mapping=True)
        hash_with_auto2 = ir.structural_hash(assign2, enable_auto_mapping=True)
        assert hash_with_auto1 == hash_with_auto2

        equal_without_auto = ir.structural_equal(assign1, assign2, enable_auto_mapping=False)
        assert not equal_without_auto

        hash_without_auto1 = ir.structural_hash(assign1, enable_auto_mapping=False)
        hash_without_auto2 = ir.structural_hash(assign2, enable_auto_mapping=False)
        assert hash_without_auto1 != hash_without_auto2

    def test_auto_mapping_assign_stmt_with_expression(self):
        """Test auto mapping with AssignStmt containing complex expressions."""
        # Build: x = y + z
        x1 = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y1 = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        z1 = ir.Var("z", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        add1 = ir.Add(y1, z1, DataType.INT64, ir.Span.unknown())
        assign1 = ir.AssignStmt(x1, add1, ir.Span.unknown())

        # Build: a = b + c
        a = ir.Var("a", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        b = ir.Var("b", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        c = ir.Var("c", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        add2 = ir.Add(b, c, DataType.INT64, ir.Span.unknown())
        assign2 = ir.AssignStmt(a, add2, ir.Span.unknown())

        equal_with_auto = ir.structural_equal(assign1, assign2, enable_auto_mapping=True)
        assert equal_with_auto
        hash_with_auto1 = ir.structural_hash(assign1, enable_auto_mapping=True)
        hash_with_auto2 = ir.structural_hash(assign2, enable_auto_mapping=True)
        assert hash_with_auto1 == hash_with_auto2

        equal_without_auto = ir.structural_equal(assign1, assign2, enable_auto_mapping=False)
        assert not equal_without_auto

        hash_without_auto1 = ir.structural_hash(assign1, enable_auto_mapping=False)
        hash_without_auto2 = ir.structural_hash(assign2, enable_auto_mapping=False)
        assert hash_without_auto1 != hash_without_auto2

    def test_auto_mapping_with_yield_stmt(self):
        """Test auto mapping with ControlFlowBody."""
        # Build: yield x, y
        x1 = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        y1 = ir.Var("y", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        yield_stmt1 = ir.ControlFlowBody([], [x1, y1], ir.Span.unknown(), ir.Span.unknown())

        # Build: yield a, b
        a = ir.Var("a", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        b = ir.Var("b", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        yield_stmt2 = ir.ControlFlowBody([], [a, b], ir.Span.unknown(), ir.Span.unknown())

        ir.assert_structural_equal(yield_stmt1, yield_stmt2, enable_auto_mapping=True)
        assert not ir.structural_equal(yield_stmt1, yield_stmt2, enable_auto_mapping=False)

        hash_with_auto1 = ir.structural_hash(yield_stmt1, enable_auto_mapping=True)
        hash_with_auto2 = ir.structural_hash(yield_stmt2, enable_auto_mapping=True)
        assert hash_with_auto1 == hash_with_auto2

        hash_without_auto1 = ir.structural_hash(yield_stmt1, enable_auto_mapping=False)
        hash_without_auto2 = ir.structural_hash(yield_stmt2, enable_auto_mapping=False)
        assert hash_without_auto1 != hash_without_auto2

    def test_auto_mapping_yield_stmt_different_length(self):
        """Test auto mapping with ControlFlowBody where list lengths differ."""
        # Build: yield x
        x1 = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        yield_stmt1 = ir.ControlFlowBody([], [x1], ir.Span.unknown(), ir.Span.unknown())

        # Build: yield a, b
        a = ir.Var("a", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        b = ir.Var("b", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        yield_stmt2 = ir.ControlFlowBody([], [a, b], ir.Span.unknown(), ir.Span.unknown())

        # Different lengths should not be equal
        assert not ir.structural_equal(yield_stmt1, yield_stmt2, enable_auto_mapping=True)


class TestAssertStructuralEqual:
    """Tests for assert_structural_equal function."""

    def test_assert_equal_nodes_no_error(self):
        """Test that equal nodes don't raise an error."""
        c1 = ir.ConstInt(42, DataType.INT64, ir.Span.unknown())
        c2 = ir.ConstInt(42, DataType.INT64, ir.Span.unknown())

        # Should not raise
        ir.assert_structural_equal(c1, c2)

    def test_assert_const_value_mismatch(self):
        """Test error message for constant value mismatch."""
        c1 = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())
        c2 = ir.ConstInt(2, DataType.INT64, ir.Span.unknown())

        with pytest.raises(ValueError, match=r"value.*1, 0 fields.*2, 0 fields"):
            ir.assert_structural_equal(c1, c2)

    def test_assert_type_mismatch(self):
        """Test error message for node type mismatch."""
        span = ir.Span.unknown()
        c = ir.ConstInt(1, DataType.INT64, span)
        v = ir.Var("x", ir.ScalarType(DataType.INT64), span)

        with pytest.raises(ValueError, match="root: ConstInt.*Var"):
            ir.assert_structural_equal(c, v)

    def test_assert_binary_expr_mismatch(self):
        """Test error message for binary expression mismatch."""
        span = ir.Span.unknown()
        x = ir.Var("x", ir.ScalarType(DataType.INT64), span)
        y = ir.Var("y", ir.ScalarType(DataType.INT64), span)

        add_expr = ir.Add(x, y, DataType.INT64, span)
        sub_expr = ir.Sub(x, y, DataType.INT64, span)

        with pytest.raises(ValueError, match="root: Add.*Sub"):
            ir.assert_structural_equal(add_expr, sub_expr)

    def test_assert_nested_mismatch_with_path(self):
        """Test that error shows field-name path to nested mismatch."""
        span = ir.Span.unknown()
        x = ir.Var("x", ir.ScalarType(DataType.INT64), span)
        c1 = ir.ConstInt(1, DataType.INT64, span)
        c2 = ir.ConstInt(2, DataType.INT64, span)

        # x + 1
        expr1 = ir.Add(x, c1, DataType.INT64, span)
        # x + 2
        expr2 = ir.Add(x, c2, DataType.INT64, span)

        with pytest.raises(ValueError, match=r"value.*1, 0 fields.*2, 0 fields") as exc_info:
            ir.assert_structural_equal(expr1, expr2, enable_auto_mapping=True)

        # Error path (first line) uses field names, not C++ type names
        path_line = str(exc_info.value).split("\n")[0]
        assert "right" in path_line  # field name of the RHS operand
        assert "BinaryExpr" not in path_line

    def test_assert_vector_size_mismatch(self):
        """Test error message for vector size mismatch."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        z = ir.Var("z", ir.ScalarType(dtype), span)

        stmt1 = ir.AssignStmt(x, y, span)
        stmt2 = ir.AssignStmt(x, z, span)

        seq1 = ir.SeqStmts([stmt1], span)
        seq2 = ir.SeqStmts([stmt1, stmt2], span)

        with pytest.raises(ValueError, match="root.stmts.*1 fields.*2 fields"):
            ir.assert_structural_equal(seq1, seq2, enable_auto_mapping=True)

    def test_assert_variable_mapping_conflict(self):
        """Test error message for variable mapping conflict."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        z = ir.Var("z", ir.ScalarType(dtype), span)

        # x + x
        expr1 = ir.Add(x, x, dtype, span)
        # y + z (cannot map x to both y and z)
        expr2 = ir.Add(y, z, dtype, span)

        with pytest.raises(ValueError, match="binding:"):
            ir.assert_structural_equal(expr1, expr2, enable_auto_mapping=True)

    def test_assert_dtype_mismatch(self):
        """Test error message for data type mismatch."""
        span = ir.Span.unknown()
        c1 = ir.ConstInt(1, DataType.INT64, span)
        c2 = ir.ConstInt(1, DataType.INT32, span)

        with pytest.raises(ValueError, match="dtype.*20.*19"):
            ir.assert_structural_equal(c1, c2)

    def test_assert_null_vs_nonnull(self):
        """Test error message for null vs non-null node."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)

        # If with else branch
        if_stmt1 = ir.IfStmt(
            x,
            ir.ControlFlowBody([ir.EvalStmt(y, span)], [], span),
            ir.ControlFlowBody([ir.EvalStmt(x, span)], [], span),
            [],
            span,
        )
        # If without else branch
        if_stmt2 = ir.IfStmt(
            x, ir.ControlFlowBody([ir.EvalStmt(y, span)], [], span), ir.ControlFlowBody(span), [], span
        )

        with pytest.raises(ValueError, match="else_body.*stmts"):
            ir.assert_structural_equal(if_stmt1, if_stmt2, enable_auto_mapping=True)

    def test_assert_function_mismatch(self):
        """Test error message for function structure mismatch."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)

        body1 = ir.AssignStmt(x, y, span)
        body2 = ir.ReturnStmt([y], span)

        func1 = ir.Function("test", [x], [ir.ScalarType(dtype)], body1, span)
        func2 = ir.Function("test", [x], [ir.ScalarType(dtype)], body2, span)

        with pytest.raises(ValueError, match="root.body: AssignStmt.*ReturnStmt"):
            ir.assert_structural_equal(func1, func2, enable_auto_mapping=True)

    def test_assert_type_mismatch_in_var(self):
        """Test error message for variable type mismatch."""
        span = ir.Span.unknown()
        x1 = ir.Var("x", ir.ScalarType(DataType.INT64), span)
        x2 = ir.Var("x", ir.ScalarType(DataType.INT32), span)

        with pytest.raises(ValueError, match="dtype.*20.*19"):
            ir.assert_structural_equal(x1, x2, enable_auto_mapping=True)

    def test_assert_tensor_shape_mismatch(self):
        """Test error message for tensor shape rank mismatch."""
        span = ir.Span.unknown()

        # Create tensor types with different rank
        c4 = ir.ConstInt(4, DataType.INT64, span)
        c8 = ir.ConstInt(8, DataType.INT64, span)

        type1 = ir.TensorType([c4, c8], DataType.FP32)  # 2D tensor
        type2 = ir.TensorType([c4], DataType.FP32)  # 1D tensor

        with pytest.raises(ValueError, match="root.shape.*2 fields.*1 fields"):
            ir.assert_structural_equal(type1, type2)

    def test_assert_with_auto_mapping_enabled(self):
        """Test that auto-mapping works correctly in assert mode."""
        span = ir.Span.unknown()
        dtype = DataType.INT64

        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        c = ir.ConstInt(1, dtype, span)

        # x + 1
        expr1 = ir.Add(x, c, dtype, span)
        # y + 1
        expr2 = ir.Add(y, c, dtype, span)

        # Should not raise with auto_mapping
        ir.assert_structural_equal(expr1, expr2, enable_auto_mapping=True)

        # Should raise without auto_mapping
        with pytest.raises(ValueError, match="binding: free_identity"):
            ir.assert_structural_equal(expr1, expr2, enable_auto_mapping=False)

    def test_assert_complex_nested_structure(self):
        """Test error messages with complex nested structures."""
        span = ir.Span.unknown()
        dtype = DataType.INT64

        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        c1 = ir.ConstInt(1, dtype, span)
        c2 = ir.ConstInt(2, dtype, span)

        # Build: if x: y = y + 1
        then_body1 = ir.AssignStmt(y, ir.Add(y, c1, dtype, span), span)
        if_stmt1 = ir.IfStmt(
            x, ir.ControlFlowBody([then_body1], [], span), ir.ControlFlowBody(span), [], span
        )

        # Build: if x: y = y + 2  (different constant)
        then_body2 = ir.AssignStmt(y, ir.Add(y, c2, dtype, span), span)
        if_stmt2 = ir.IfStmt(
            x, ir.ControlFlowBody([then_body2], [], span), ir.ControlFlowBody(span), [], span
        )

        with pytest.raises(ValueError, match=r"value.*1, 0 fields.*2, 0 fields") as exc_info:
            ir.assert_structural_equal(if_stmt1, if_stmt2, enable_auto_mapping=True)

        # Verify error message contains path information
        error_msg = str(exc_info.value)
        assert "Structural mismatch at root.then_body.stmts.stmts.[0].value.right.value" in error_msg

    def test_assert_equal_types(self):
        """Test assert_structural_equal with Type objects."""
        dtype1 = ir.ScalarType(DataType.INT64)
        dtype2 = ir.ScalarType(DataType.INT64)

        # Should not raise
        ir.assert_structural_equal(dtype1, dtype2)

    def test_assert_type_dtype_mismatch(self):
        """Test error message for ScalarType dtype mismatch."""
        dtype1 = ir.ScalarType(DataType.INT64)
        dtype2 = ir.ScalarType(DataType.FP32)

        with pytest.raises(ValueError, match="dtype.*20.*52"):
            ir.assert_structural_equal(dtype1, dtype2)

    def test_assert_tuple_type_size_mismatch(self):
        """Test error message for TupleType size mismatch."""
        t1 = ir.ScalarType(DataType.INT64)
        t2 = ir.ScalarType(DataType.FP32)

        tuple1 = ir.TupleType([t1, t2])
        tuple2 = ir.TupleType([t1])

        with pytest.raises(ValueError, match="root.types.*2 fields.*1 fields"):
            ir.assert_structural_equal(tuple1, tuple2)


# ---------------------------------------------------------------------------
# Helper for path tests
# ---------------------------------------------------------------------------


def _get_mismatch_path(lhs, rhs) -> str:
    """Run assert_structural_equal and return the first line of the error message.

    The first line contains the "at: <path>" portion, e.g.:
        Structural equality assertion failed at: ['main'].body[1].value
    Raises if the two nodes are unexpectedly equal.
    """
    with pytest.raises(ValueError) as exc_info:
        ir.assert_structural_equal(lhs, rhs)
    return str(exc_info.value).split("\n")[0]


# ---------------------------------------------------------------------------
# Error path format tests (transparent container folding)
# ---------------------------------------------------------------------------


class TestAssertStructuralEqualPath:
    """Tests for error path format: field names with transparent container folding.

    Program and SeqStmts are transparent containers: their field
    names are suppressed so that vector/map accessors attach directly to the
    parent context.

    Example paths produced:
        ['main'].body[1].var        (not .body.stmts[1].var)
        ['main'].body[0].body[1]    (SeqStmts inside ForStmt body also folded)
    """

    def test_path_simple(self):
        """Mismatch in SeqStmts[1] → path: ['main'].body[1]"""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        x2 = ir.Var("x", ir.ScalarType(dtype), span)
        y2 = ir.Var("y", ir.ScalarType(dtype), span)

        body1 = ir.SeqStmts(
            [
                ir.AssignStmt(x, ir.ConstInt(1, dtype, span), span),
                ir.AssignStmt(y, ir.ConstInt(2, dtype, span), span),
            ],
            span,
        )
        prog1 = ir.Program([ir.Function("main", [], [], body1, span)], "test", span)

        body2 = ir.SeqStmts(
            [
                ir.AssignStmt(x2, ir.ConstInt(1, dtype, span), span),
                ir.AssignStmt(y2, ir.ConstInt(999, dtype, span), span),
            ],
            span,
        )  # differs
        prog2 = ir.Program([ir.Function("main", [], [], body2, span)], "test", span)

        path = _get_mismatch_path(prog1, prog2)

        assert "Structural mismatch at root" in path
        assert "root.functions.main.value.body.stmts.[1]" in path
        assert "Function" not in path
        assert "SeqStmts" not in path
        assert "AssignStmt" not in path

    def test_path_nested_for(self):
        """Mismatch inside for-loop body → path: ['main'].body[0].body[1]"""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        x = ir.Var("x", ir.ScalarType(dtype), span)
        i2 = ir.Var("i", ir.ScalarType(dtype), span)
        x2 = ir.Var("x", ir.ScalarType(dtype), span)

        for_body1 = ir.SeqStmts(
            [
                ir.AssignStmt(x, ir.ConstInt(1, dtype, span), span),
                ir.AssignStmt(x, ir.Add(x, i, dtype, span), span),
            ],
            span,
        )
        for_stmt1 = ir.ForStmt(
            i,
            ir.ConstInt(0, dtype, span),
            ir.ConstInt(10, dtype, span),
            ir.ConstInt(1, dtype, span),
            [],
            ir.ControlFlowBody(for_body1, [], span),
            [],
            span,
        )
        prog1 = ir.Program([ir.Function("main", [], [], ir.SeqStmts([for_stmt1], span), span)], "test", span)

        for_body2 = ir.SeqStmts(
            [
                ir.AssignStmt(x2, ir.ConstInt(1, dtype, span), span),
                ir.AssignStmt(x2, ir.Mul(x2, i2, dtype, span), span),  # differs
            ],
            span,
        )
        for_stmt2 = ir.ForStmt(
            i2,
            ir.ConstInt(0, dtype, span),
            ir.ConstInt(10, dtype, span),
            ir.ConstInt(1, dtype, span),
            [],
            ir.ControlFlowBody(for_body2, [], span),
            [],
            span,
        )
        prog2 = ir.Program([ir.Function("main", [], [], ir.SeqStmts([for_stmt2], span), span)], "test", span)

        path = _get_mismatch_path(prog1, prog2)

        assert "Structural mismatch at root" in path
        assert (
            "root.functions.main.value.body.stmts.[0].body.stmts.stmts.[1]" in path
        )  # nested transparent folding
        assert "Function" not in path
        assert "SeqStmts" not in path
        assert "ForStmt" not in path
        assert "AssignStmt" not in path

    def test_path_if_stmt(self):
        """Mismatch in IfStmt.then_body → path: ['main'].body[0].body.then_body"""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        x = ir.Var("x", ir.ScalarType(dtype), span)
        i2 = ir.Var("i", ir.ScalarType(dtype), span)
        x2 = ir.Var("x", ir.ScalarType(dtype), span)
        cond = ir.Gt(i, ir.ConstInt(5, dtype, span), dtype, span)
        cond2 = ir.Gt(i2, ir.ConstInt(5, dtype, span), dtype, span)

        if_stmt1 = ir.IfStmt(
            cond,
            ir.ControlFlowBody([ir.AssignStmt(x, ir.ConstInt(1, dtype, span), span)], [], span),
            ir.ControlFlowBody(span),
            [],
            span,
        )
        for_stmt1 = ir.ForStmt(
            i,
            ir.ConstInt(0, dtype, span),
            ir.ConstInt(10, dtype, span),
            ir.ConstInt(1, dtype, span),
            [],
            ir.ControlFlowBody([if_stmt1], [], span),
            [],
            span,
        )
        prog1 = ir.Program([ir.Function("main", [], [], ir.SeqStmts([for_stmt1], span), span)], "test", span)

        if_stmt2 = ir.IfStmt(
            cond2,
            ir.ControlFlowBody([ir.AssignStmt(x2, ir.ConstInt(2, dtype, span), span)], [], span),
            ir.ControlFlowBody(span),
            [],
            span,
        )  # differs
        for_stmt2 = ir.ForStmt(
            i2,
            ir.ConstInt(0, dtype, span),
            ir.ConstInt(10, dtype, span),
            ir.ConstInt(1, dtype, span),
            [],
            ir.ControlFlowBody([if_stmt2], [], span),
            [],
            span,
        )
        prog2 = ir.Program([ir.Function("main", [], [], ir.SeqStmts([for_stmt2], span), span)], "test", span)

        path = _get_mismatch_path(prog1, prog2)

        assert "Structural mismatch at root" in path
        assert "root.functions.main.value.body.stmts.[0].body.stmts.stmts.[0].then_body" in path
        assert "Function" not in path
        assert "SeqStmts" not in path
        assert "ForStmt" not in path
        assert "IfStmt" not in path
        assert "AssignStmt" not in path

    def test_path_var_type_mismatch(self):
        """Mismatch in AssignStmt.var type → path: ['main'].body[0].var"""
        span = ir.Span.unknown()
        x_int = ir.Var("x", ir.ScalarType(DataType.INT64), span)
        x_fp = ir.Var("x", ir.ScalarType(DataType.FP32), span)  # same name, different type

        prog1 = ir.Program(
            [
                ir.Function(
                    "main",
                    [],
                    [],
                    ir.SeqStmts([ir.AssignStmt(x_int, ir.ConstInt(1, DataType.INT64, span), span)], span),
                    span,
                )
            ],
            "test",
            span,
        )
        prog2 = ir.Program(
            [
                ir.Function(
                    "main",
                    [],
                    [],
                    ir.SeqStmts([ir.AssignStmt(x_fp, ir.ConstInt(1, DataType.INT64, span), span)], span),
                    span,
                )
            ],
            "test",
            span,
        )

        path = _get_mismatch_path(prog1, prog2)

        assert "Structural mismatch at root" in path
        assert "root.functions.main.value.body.stmts.[0].var" in path  # mismatch in var_ field
        assert "SeqStmts" not in path
        assert "AssignStmt" not in path

    def test_path_function_params(self):
        """Mismatch in Function params → path: ['main'].params[0]"""
        span = ir.Span.unknown()
        p_int = ir.Var("p", ir.ScalarType(DataType.INT64), span)
        p_fp = ir.Var("p", ir.ScalarType(DataType.FP32), span)  # different type
        body = ir.AssignStmt(
            ir.Var("x", ir.ScalarType(DataType.INT64), span), ir.ConstInt(1, DataType.INT64, span), span
        )

        prog1 = ir.Program(
            [ir.Function("main", [p_int], [ir.ScalarType(DataType.INT64)], body, span)], "test", span
        )
        prog2 = ir.Program(
            [ir.Function("main", [p_fp], [ir.ScalarType(DataType.FP32)], body, span)], "test", span
        )

        path = _get_mismatch_path(prog1, prog2)

        assert "Structural mismatch at root" in path
        assert "root.functions.main.value.params.[0]" in path  # mismatch in first param
        assert "SeqStmts" not in path
        assert "Function" not in path

    def test_path_if_else_body(self):
        """Mismatch in IfStmt.else_body → path: ['main'].body[0].else_body"""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        cond = ir.Var("cond", ir.ScalarType(dtype), span)
        x = ir.Var("x", ir.ScalarType(dtype), span)
        x2 = ir.Var("x", ir.ScalarType(dtype), span)

        if_stmt1 = ir.IfStmt(
            cond,
            ir.ControlFlowBody([ir.AssignStmt(x, ir.ConstInt(1, dtype, span), span)], [], span),
            ir.ControlFlowBody([ir.AssignStmt(x, ir.ConstInt(10, dtype, span), span)], [], span),
            [],
            span,
        )
        prog1 = ir.Program([ir.Function("main", [], [], ir.SeqStmts([if_stmt1], span), span)], "test", span)

        if_stmt2 = ir.IfStmt(
            cond,
            ir.ControlFlowBody([ir.AssignStmt(x2, ir.ConstInt(1, dtype, span), span)], [], span),
            ir.ControlFlowBody([ir.AssignStmt(x2, ir.ConstInt(99, dtype, span), span)], [], span),
            [],
            span,
        )  # else differs
        prog2 = ir.Program([ir.Function("main", [], [], ir.SeqStmts([if_stmt2], span), span)], "test", span)

        path = _get_mismatch_path(prog1, prog2)

        assert "Structural mismatch at root" in path
        assert "root.functions.main.value.body.stmts.[0].else_body" in path
        assert "SeqStmts" not in path
        assert "IfStmt" not in path

    def test_path_for_stmt_stop(self):
        """Mismatch in ForStmt.stop → path: ['main'].body[0].stop"""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i = ir.Var("i", ir.ScalarType(dtype), span)
        i2 = ir.Var("i", ir.ScalarType(dtype), span)
        body = ir.AssignStmt(ir.Var("x", ir.ScalarType(dtype), span), ir.ConstInt(1, dtype, span), span)

        for_stmt1 = ir.ForStmt(
            i,
            ir.ConstInt(0, dtype, span),
            ir.ConstInt(10, dtype, span),
            ir.ConstInt(1, dtype, span),
            [],
            ir.ControlFlowBody([body], [], span),
            [],
            span,
        )
        prog1 = ir.Program([ir.Function("main", [], [], ir.SeqStmts([for_stmt1], span), span)], "test", span)

        for_stmt2 = ir.ForStmt(
            i2,
            ir.ConstInt(0, dtype, span),
            ir.ConstInt(20, dtype, span),
            ir.ConstInt(1, dtype, span),
            [],
            ir.ControlFlowBody([body], [], span),
            [],
            span,
        )  # stop=20 differs
        prog2 = ir.Program([ir.Function("main", [], [], ir.SeqStmts([for_stmt2], span), span)], "test", span)

        path = _get_mismatch_path(prog1, prog2)

        assert "Structural mismatch at root" in path
        assert "root.functions.main.value.body.stmts.[0].stop" in path
        assert "SeqStmts" not in path
        assert "ForStmt" not in path

    def test_path_multiple_functions(self):
        """Mismatch in second function → path uses second function's name."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        x2 = ir.Var("x", ir.ScalarType(dtype), span)

        main_body = ir.AssignStmt(x, ir.ConstInt(1, dtype, span), span)
        other_body1 = ir.SeqStmts([ir.AssignStmt(x, ir.ConstInt(42, dtype, span), span)], span)
        other_body2 = ir.SeqStmts([ir.AssignStmt(x2, ir.ConstInt(99, dtype, span), span)], span)  # differs

        prog1 = ir.Program(
            [ir.Function("main", [], [], main_body, span), ir.Function("other", [], [], other_body1, span)],
            "test",
            span,
        )
        prog2 = ir.Program(
            [ir.Function("main", [], [], main_body, span), ir.Function("other", [], [], other_body2, span)],
            "test",
            span,
        )

        path = _get_mismatch_path(prog1, prog2)

        assert "Structural mismatch at root" in path
        assert "root.functions.other.value.body.stmts.[0]" in path  # second function's mismatch
        assert "SeqStmts" not in path
        assert "Function" not in path


# ---------------------------------------------------------------------------
# __getitem__ navigation tests
# ---------------------------------------------------------------------------


class TestGetItemNavigation:
    """Tests for Program.__getitem__ and SeqStmts.__getitem__.

    These methods make error paths copy-pasteable:
        program['main'].body[1].var  — navigate directly to the mismatched node
    """

    def test_program_getitem(self):
        """Program.__getitem__(str) returns the named function."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        body = ir.SeqStmts([ir.AssignStmt(x, ir.ConstInt(1, dtype, span), span)], span)
        program = ir.Program([ir.Function("main", [], [], body, span)], "test", span)

        func = program["main"]
        assert func is not None
        assert func.name == "main"
        assert program["nonexistent"] is None

    def test_seqstmts_getitem(self):
        """SeqStmts.__getitem__(int) returns statements, supports negative indexing."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        body = ir.SeqStmts(
            [
                ir.AssignStmt(x, ir.ConstInt(1, dtype, span), span),
                ir.AssignStmt(y, ir.ConstInt(2, dtype, span), span),
            ],
            span,
        )

        stmt0, stmt1, stmt_last, stmt_first = body[0], body[1], body[-1], body[-2]
        assert isinstance(stmt0, ir.AssignStmt) and stmt0.var.name_hint == "x"
        assert isinstance(stmt1, ir.AssignStmt) and stmt1.var.name_hint == "y"
        assert isinstance(stmt_last, ir.AssignStmt) and stmt_last.var.name_hint == "y"
        assert isinstance(stmt_first, ir.AssignStmt) and stmt_first.var.name_hint == "x"

    def test_seqstmts_getitem_out_of_range(self):
        """SeqStmts.__getitem__ raises for out-of-range indices."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        body = ir.SeqStmts([ir.AssignStmt(x, ir.ConstInt(1, dtype, span), span)], span)

        with pytest.raises(IndexError):
            _ = body[5]

        with pytest.raises(IndexError):
            _ = body[-5]

    def test_path_is_copy_pasteable(self):
        """Error path program['main'].body[1].var is directly navigable."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        y = ir.Var("y", ir.ScalarType(dtype), span)
        body = ir.SeqStmts(
            [
                ir.AssignStmt(x, ir.ConstInt(1, dtype, span), span),
                ir.AssignStmt(y, ir.ConstInt(2, dtype, span), span),
            ],
            span,
        )
        program = ir.Program([ir.Function("main", [], [], body, span)], "test", span)

        # Simulate copy-pasting path: program['main'].body[1].var
        func = program["main"]
        assert func is not None
        func_body = func.body
        assert isinstance(func_body, ir.SeqStmts)
        stmt = func_body[1]
        assert isinstance(stmt, ir.AssignStmt)
        assert stmt.var.name_hint == "y"


# ---------------------------------------------------------------------------
# Sub-node comparison tests (path relative to starting node)
# ---------------------------------------------------------------------------


class TestSubNodeComparison:
    """Tests for comparing sub-nodes extracted from the same program.

    When comparing sub-nodes, the reported path is relative to the starting
    node passed to assert_structural_equal.  The caller already knows the
    navigation chain they used to extract those nodes, so the partial path
    is sufficient to locate the mismatch.

    Example: extracting prog['main'].body[0] and comparing it with
    prog['main'].body[1] gives a path like '.stop' — the user reconstructs
    the full location as prog['main'].body[0].stop.
    """

    def test_compare_two_for_stmts_from_same_body(self):
        """Compare two ForStmt nodes - path is relative to ForStmt: 'stop'"""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        i0 = ir.Var("i", ir.ScalarType(dtype), span)
        i1 = ir.Var("i", ir.ScalarType(dtype), span)
        body_stmt = ir.AssignStmt(ir.Var("x", ir.ScalarType(dtype), span), ir.ConstInt(1, dtype, span), span)

        for_stmt0 = ir.ForStmt(
            i0,
            ir.ConstInt(0, dtype, span),
            ir.ConstInt(10, dtype, span),
            ir.ConstInt(1, dtype, span),
            [],
            ir.ControlFlowBody([body_stmt], [], span),
            [],
            span,
        )
        for_stmt1 = ir.ForStmt(
            i1,
            ir.ConstInt(0, dtype, span),
            ir.ConstInt(20, dtype, span),
            ir.ConstInt(1, dtype, span),
            [],
            ir.ControlFlowBody([body_stmt], [], span),
            [],
            span,
        )  # stop differs
        prog = ir.Program(
            [ir.Function("main", [], [], ir.SeqStmts([for_stmt0, for_stmt1], span), span)], "test", span
        )

        main = prog["main"]
        assert main is not None
        assert isinstance(main.body, ir.SeqStmts)
        for0 = main.body[0]
        for1 = main.body[1]

        path = _get_mismatch_path(for0, for1)

        assert "Structural mismatch at root" in path
        assert "stop" in path  # relative to ForStmt (no leading dot at root)
        assert "root.functions.main.value" not in path  # no program-level prefix

    def test_compare_functions_from_same_program(self):
        """Compare two Function nodes - path is relative to Function: 'body[0]'"""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        x2 = ir.Var("x", ir.ScalarType(dtype), span)

        main_body = ir.SeqStmts([ir.AssignStmt(x, ir.ConstInt(1, dtype, span), span)], span)
        helper_body = ir.SeqStmts([ir.AssignStmt(x2, ir.ConstInt(99, dtype, span), span)], span)
        prog = ir.Program(
            [ir.Function("main", [], [], main_body, span), ir.Function("helper", [], [], helper_body, span)],
            "test",
            span,
        )

        path = _get_mismatch_path(prog["main"], prog["helper"])

        assert "Structural mismatch at root" in path
        assert "body.stmts.[0]" in path  # Function.body field + transparent SeqStmts (no leading dot at root)
        assert "root.functions.main.value" not in path
        assert "root.functions.helper.value" not in path

    def test_compare_seqstmts_from_two_functions(self):
        """Compare SeqStmts bodies - SeqStmts transparent → path: '[0]'"""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        x2 = ir.Var("x", ir.ScalarType(dtype), span)

        main_body = ir.SeqStmts([ir.AssignStmt(x, ir.ConstInt(1, dtype, span), span)], span)
        helper_body = ir.SeqStmts([ir.AssignStmt(x2, ir.ConstInt(99, dtype, span), span)], span)
        prog = ir.Program(
            [ir.Function("main", [], [], main_body, span), ir.Function("helper", [], [], helper_body, span)],
            "test",
            span,
        )

        main, helper = prog["main"], prog["helper"]
        assert main is not None and helper is not None
        path = _get_mismatch_path(main.body, helper.body)

        assert "Structural mismatch at root" in path
        assert "[0]" in path  # SeqStmts transparent: index with no field prefix
        assert "root.functions.main.value" not in path
        assert "body" not in path  # SeqStmts field name suppressed


class TestWindowBufferIdentity:
    """``WindowBuffer`` must fold Var identity on the equality side too.

    ``WindowBuffer`` is a ``Var`` subclass with its own ``ObjectKind``, so the
    precise-match ``As<Var>`` arm in ``Equal`` never saw it and it fell through
    to plain field comparison, while ``HashNode`` listed it alongside
    ``MemRef`` / ``IterArg`` / ``Var`` in the identity fold. The two sides
    disagreed about whether the node carries identity, which broke the
    equal-implies-equal-hash guarantee and left the buffer's identity
    unchecked between its definition and its uses.
    """

    @staticmethod
    def _span() -> ir.Span:
        return ir.Span.unknown()

    def _buffer(self, base: ir.Var, size: int) -> ir.WindowBuffer:
        return ir.WindowBuffer(
            base, ir.ConstInt(size, DataType.INDEX, self._span()), False, False, self._span()
        )

    def test_field_identical_buffers_fold_identity_on_both_sides(self):
        """Two distinct buffers sharing every field are not interchangeable.

        They differ in ``UniqueId``, which the hash folds in, so equality must
        fold it in too -- otherwise they compare equal yet hash apart.
        """
        base = ir.Var("win", ir.PtrType(), self._span())
        first, second = self._buffer(base, 4096), self._buffer(base, 4096)

        assert not ir.structural_equal(first, second)
        assert ir.structural_hash(first) != ir.structural_hash(second)

    def test_buffer_is_equal_to_itself_and_hashes_stably(self):
        buffer = self._buffer(ir.Var("win", ir.PtrType(), self._span()), 4096)
        assert ir.structural_equal(buffer, buffer)
        assert ir.structural_hash(buffer) == ir.structural_hash(buffer)

    def test_enclosing_scopes_fold_buffer_identity(self):
        """The same gap at container level, which is what a hash-keyed cache hits."""
        base = ir.Var("win", ir.PtrType(), self._span())

        def scope() -> ir.CommDomainScopeStmt:
            return ir.CommDomainScopeStmt(
                [0, 1],
                [self._buffer(base, 4096)],
                "d0",
                body=ir.BreakStmt(self._span()),
                span=self._span(),
            )

        lhs, rhs = scope(), scope()
        assert not ir.structural_equal(lhs, rhs)
        assert ir.structural_hash(lhs) != ir.structural_hash(rhs)

    def test_size_mismatch_still_reports_the_field_path(self):
        """Field names must survive the hand-written identity arm.

        The arm bypasses the ``EQUAL_DISPATCH`` reflection visitor, which is
        what pushes ``size`` onto the mismatch path. Comparing the fields by
        hand instead would degrade ``assert_structural_equal``'s diagnostic to
        a bare ``value``, dropping the very location the API promises.
        """
        base = ir.Var("win", ir.PtrType(), self._span())
        first, second = self._buffer(base, 4096), self._buffer(base, 8192)

        with pytest.raises(ValueError) as exc_info:
            ir.assert_structural_equal(first, second, enable_auto_mapping=True)
        assert "size.value" in str(exc_info.value).split("\n")[0]

    def test_a_slot_and_its_type_back_reference_are_cross_checked(self):
        """A buffer's identity must tie its definition to its uses.

        ``CommDomainScopeStmt::slots_`` defines the buffers;
        ``DistributedTensorType::window_buffer_`` refers back to one of them.
        While ``WindowBuffer`` never reached ``EqualVar`` it was never entered
        into the variable bijection, so nothing checked that the two sides pick
        the *same* slot -- and ``EqualVar`` alone cannot tell two buffers apart,
        since ``WindowBufferType`` is a field-less singleton.
        """

        def scope(pick_second_slot: bool) -> ir.CommDomainScopeStmt:
            base = ir.Var("win", ir.PtrType(), self._span())
            slots = [self._buffer(base, 4096), self._buffer(base, 8192)]
            bound = slots[1] if pick_second_slot else slots[0]
            tensor = ir.DistributedTensorType(
                [ir.ConstInt(64, DataType.INDEX, self._span())], DataType.FP32, bound
            )
            return ir.CommDomainScopeStmt(
                [0, 1],
                slots,
                "d0",
                body=ir.EvalStmt(ir.Var("dt", tensor, self._span()), self._span()),
                span=self._span(),
            )

        # Same slot list; the tensor is bound to a different allocation in each.
        assert not ir.structural_equal(scope(False), scope(True), enable_auto_mapping=True)
        # ... and binding the same slot still matches.
        assert ir.structural_equal(scope(False), scope(False), enable_auto_mapping=True)


@pytest.mark.parametrize("shared_subtree", [False, True])
def test_shared_nodes_do_not_bypass_variable_bijection(shared_subtree):
    span = ir.Span.unknown()
    scalar = ir.ScalarType(DataType.INT64)
    x = ir.Var("x", scalar, span)
    y = ir.Var("y", scalar, span)
    lhs = ir.Add(x, x, DataType.INT64, span)
    rhs = ir.Add(x, y, DataType.INT64, span)
    if shared_subtree:
        lhs, rhs = (
            ir.Add(lhs, lhs, DataType.INT64, span),
            ir.Add(ir.Add(y, y, DataType.INT64, span), lhs, DataType.INT64, span),
        )
    assert not ir.structural_equal(lhs, rhs, True)
    assert not ir.structural_equal(rhs, lhs, True)
    with pytest.raises(ValueError, match="binding:"):
        ir.assert_structural_equal(lhs, rhs, True)


def test_shared_use_must_respect_parameter_mapping():
    span = ir.Span.unknown()
    scalar = ir.ScalarType(DataType.INT64)
    x = ir.Var("x", scalar, span)
    y = ir.Var("y", scalar, span)
    lhs = ir.Function("f", [x], [scalar], ir.ReturnStmt([x], span), span)
    rhs = ir.Function("g", [y], [scalar], ir.ReturnStmt([x], span), span)
    assert not ir.structural_equal(lhs, rhs)
    assert not ir.structural_equal(rhs, lhs)


@pytest.mark.parametrize("bind_right", [False, True])
def test_cached_free_variable_equality_is_invalidated_on_either_binding_side(bind_right):
    span = ir.Span.unknown()
    x = ir.Var("x", ir.ScalarType(DataType.INT64), span)
    y = ir.Var("y", x.type, span)
    one = ir.ConstInt(1, DataType.INT64, span)
    shared = ir.Add(x, x, DataType.INT64, span)
    shared = ir.Add(shared, shared, DataType.INT64, span)

    def sequence(bound):
        return ir.SeqStmts(
            [ir.EvalStmt(shared, span), ir.AssignStmt(bound, one, span), ir.EvalStmt(shared, span)],
            span,
        )

    lhs, rhs = (sequence(y), sequence(x)) if bind_right else (sequence(x), sequence(y))
    assert not ir.structural_equal(lhs, rhs)
    with pytest.raises(ValueError, match="binding:"):
        ir.assert_structural_equal(lhs, rhs)


@pytest.mark.parametrize("free_variable", [False, True])
def test_default_equality_reuses_shared_dags_across_unrelated_bindings(free_variable):
    span = ir.Span.unknown()
    leaf = (
        ir.Var("capture", ir.ScalarType(DataType.INT64), span)
        if free_variable
        else ir.ConstInt(1, DataType.INT64, span)
    )

    def sequence(prefix):
        shared = leaf
        for _ in range(64):
            shared = ir.Add(shared, shared, DataType.INT64, span)
        stmts = []
        for i in range(256):
            fresh = ir.Var(f"{prefix}{i}", ir.ScalarType(DataType.INT64), span)
            stmts += [
                ir.AssignStmt(fresh, ir.ConstInt(1, DataType.INT64, span), span),
                ir.EvalStmt(shared, span),
            ]
        return ir.SeqStmts(stmts, span)

    lhs, rhs = sequence("a"), sequence("b")
    assert ir.structural_equal(lhs, rhs)
    ir.assert_structural_equal(lhs, rhs)
    assert ir.structural_hash(lhs) == ir.structural_hash(rhs)


if __name__ == "__main__":
    pytest.main(["-v", __file__])
