# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for IR Builder."""

import pytest
from pypto import DataType, ir
from pypto.ir import IRBuilder
from pypto.pypto_core.ir import IRBuilder as NativeIRBuilder


class TestIRBuilderFunction:
    """Test IR Builder for function construction."""

    def test_simple_function_with_auto_span(self):
        """Test building a simple function with automatic span capture."""
        ib = IRBuilder()

        with ib.function("my_func") as f:
            x = f.param("x", ir.ScalarType(DataType.INT64))
            y = f.param("y", ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))

            # Build body
            result = ib.var("result", ir.ScalarType(DataType.INT64))
            add_expr = ir.Add(x, y, DataType.INT64, ir.Span.unknown())
            ib.assign(result, add_expr)

        func = f.get_result()

        assert func is not None
        assert func.name == "my_func"
        assert len(func.params) == 2
        assert len(func.return_types) == 1
        assert func.params[0].name_hint == "x"
        assert func.params[1].name_hint == "y"
        assert func.body is not None

    def test_function_with_explicit_span(self):
        """Test building a function with explicit span."""
        ib = IRBuilder()
        my_span = ir.Span("test.py", 10, 1)

        with ib.function("explicit_func", span=my_span) as f:
            _x = f.param("x", ir.ScalarType(DataType.INT32), span=my_span)
            f.return_type(ir.ScalarType(DataType.INT32))

        func = f.get_result()

        assert func is not None
        assert func.name == "explicit_func"
        assert func.span.filename == "test.py"
        assert func.span.begin_line == 10

    def test_function_with_multiple_statements(self):
        """Test function with multiple statements in body."""
        ib = IRBuilder()

        with ib.function("multi_stmt") as f:
            x = f.param("x", ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))

            a = ib.var("a", ir.ScalarType(DataType.INT64))
            b = ib.var("b", ir.ScalarType(DataType.INT64))

            ib.assign(a, x)
            const_one = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())
            add_expr = ir.Add(a, const_one, DataType.INT64, ir.Span.unknown())
            ib.assign(b, add_expr)

        func = f.get_result()

        assert func is not None
        assert isinstance(func.body, ir.SeqStmts)
        assert len(func.body.stmts) == 2

    def test_nested_function_error(self):
        """Test that nested functions raise an error."""
        ib = IRBuilder()

        with pytest.raises(RuntimeError, match="Cannot begin function"):
            with ib.function("outer") as f:
                f.return_type(ir.ScalarType(DataType.INT64))

                # Try to nest another function - should fail
                with ib.function("inner") as _f2:
                    pass

    def test_function_type_default(self):
        """Test that function_type defaults to ORCHESTRATION."""
        ib = IRBuilder()

        with ib.function("test_func", type=ir.FunctionType.Orchestration) as f:
            f.return_type(ir.ScalarType(DataType.INT64))

        func = f.get_result()

        assert func is not None
        assert func.func_type == ir.FunctionType.Orchestration

    def test_function_type_explicit_incore(self):
        """Test explicit INCORE function_type."""
        ib = IRBuilder()

        with ib.function("test_kernel", type=ir.FunctionType.InCore) as f:
            f.return_type(ir.TileType([16, 16], DataType.FP32))

        func = f.get_result()

        assert func is not None
        assert func.func_type == ir.FunctionType.InCore

    def test_function_type_explicit_orchestration(self):
        """Test explicit ORCHESTRATION function_type."""
        ib = IRBuilder()

        with ib.function("test_orch", type=ir.FunctionType.Orchestration) as f:
            f.return_type(ir.TensorType([128, 128], DataType.FP32))

        func = f.get_result()

        assert func is not None
        assert func.func_type == ir.FunctionType.Orchestration


class TestIRBuilderForLoop:
    """Test IR Builder for loop construction."""

    def test_simple_for_loop(self):
        """Test building a simple for loop."""
        ib = IRBuilder()

        with ib.function("loop_func") as f:
            f.return_type(ir.ScalarType(DataType.INT64))

            i = ib.var("i", ir.ScalarType(DataType.INT64))

            with ib.for_loop(i, 0, 10, 1):
                # Empty loop body
                pass

        func = f.get_result()

        assert func is not None
        # Function body should be a for loop
        assert isinstance(func.body, ir.ForStmt)
        assert func.body.loop_var.name_hint == "i"

    def test_for_loop_with_iter_args(self):
        """Test for loop with iteration arguments."""
        ib = IRBuilder()

        with ib.function("sum_func") as f:
            n = f.param("n", ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))

            i = ib.var("i", ir.ScalarType(DataType.INT64))

            with ib.for_loop(i, 0, n, 1) as loop:
                sum_iter = loop.iter_arg("sum", 0)
                sum_final = loop.return_var("sum_final")

                # Body: sum = sum + i
                add_expr = ir.Add(sum_iter, i, DataType.INT64, ir.Span.unknown())
                ib.set_yield([add_expr], ir.Span.unknown())
            ib.return_stmt(sum_final)
        func = f.get_result()

        assert func is not None

    def test_for_loop_iter_args_mismatch_error(self):
        """Test that mismatched iter_args and return_vars raises error."""
        ib = IRBuilder()

        # The error will be raised when exiting the for_loop context
        # Note: Error handling with context managers can be complex, so we just
        # check that RuntimeError is raised
        with pytest.raises(ValueError, match="equal lengths"):
            with ib.function("mismatch_func") as f:
                f.return_type(ir.ScalarType(DataType.INT64))

                i = ib.var("i", ir.ScalarType(DataType.INT64))

                with ib.for_loop(i, 0, 10, 1) as loop:
                    # Add iter_arg but no return_var - should fail
                    loop.iter_arg("sum", 0)
                    # Missing loop.return_var() - will fail when exiting context


class TestIRBuilderWhileLoop:
    """Test IR Builder for while loop construction."""

    def test_simple_while_loop(self):
        """Test building a simple while loop."""
        ib = IRBuilder()

        with ib.function("while_func") as f:
            f.return_type(ir.ScalarType(DataType.INT64))

            x = ib.var("x", ir.ScalarType(DataType.INT64))
            ten = ir.ConstInt(10, DataType.INT64, ir.Span.unknown())
            condition = ir.Lt(x, ten, DataType.INT64, ir.Span.unknown())

            with ib.while_loop(condition):
                # Empty loop body
                pass

        func = f.get_result()

        assert func is not None
        # Function body should be a while loop
        assert isinstance(func.body, ir.WhileStmt)
        assert isinstance(func.body.condition, ir.Lt)

    def test_while_loop_with_iter_args(self):
        """Test while loop with iteration arguments."""
        ib = IRBuilder()

        with ib.function("while_sum_func") as f:
            n = f.param("n", ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))

            # Initialize x
            init_x = ir.ConstInt(0, DataType.INT64, ir.Span.unknown())

            with ib.while_loop(ir.Lt(init_x, n, DataType.INT64, ir.Span.unknown())) as loop:
                x_iter = loop.iter_arg("x", init_x)
                x_final = loop.return_var("x_final")

                # Body: x = x + 1
                one = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())
                add_expr = ir.Add(x_iter, one, DataType.INT64, ir.Span.unknown())
                ib.set_yield([add_expr], ir.Span.unknown())

            ib.return_stmt(x_final)

        func = f.get_result()

        assert func is not None
        assert isinstance(func.body, ir.SeqStmts)
        # First statement should be the while loop
        while_stmt = func.body.stmts[0]
        assert isinstance(while_stmt, ir.WhileStmt)
        assert len(while_stmt.iter_args) == 1
        assert len(while_stmt.return_vars) == 1

    def test_while_loop_iter_args_mismatch_error(self):
        """Test that mismatched iter_args and return_vars raises error."""
        ib = IRBuilder()

        with pytest.raises(ValueError, match="equal lengths"):
            with ib.function("mismatch_func") as f:
                f.return_type(ir.ScalarType(DataType.INT64))

                x = ib.var("x", ir.ScalarType(DataType.INT64))
                ten = ir.ConstInt(10, DataType.INT64, ir.Span.unknown())
                condition = ir.Lt(x, ten, DataType.INT64, ir.Span.unknown())

                with ib.while_loop(condition) as loop:
                    # Add iter_arg but no return_var - should fail
                    loop.iter_arg("x", 0)
                    # Missing loop.return_var() - will fail when exiting context

    def test_while_loop_output(self):
        """Test while loop output() method."""
        ib = IRBuilder()

        with ib.function("while_output_func") as f:
            f.return_type(ir.ScalarType(DataType.INT64))

            init_x = ir.ConstInt(0, DataType.INT64, ir.Span.unknown())
            ten = ir.ConstInt(10, DataType.INT64, ir.Span.unknown())

            with ib.while_loop(ir.Lt(init_x, ten, DataType.INT64, ir.Span.unknown())) as loop:
                x_iter = loop.iter_arg("x", init_x)
                _x_final = loop.return_var("x_final")

                # Body: x = x + 1
                one = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())
                add_expr = ir.Add(x_iter, one, DataType.INT64, ir.Span.unknown())
                ib.set_yield([add_expr], ir.Span.unknown())

            # Access output after loop
            x_result = loop.output()
            ib.return_stmt(x_result)

        func = f.get_result()

        assert func is not None
        assert isinstance(func.body, ir.SeqStmts)


class TestIRBuilderIfStmt:
    """Test IR Builder for if statement construction."""

    def test_simple_if_stmt(self):
        """Test building a simple if statement."""
        ib = IRBuilder()

        with ib.function("if_func") as f:
            x = f.param("x", ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))

            # if x > 0: result = x
            zero = ir.ConstInt(0, DataType.INT64, ir.Span.unknown())
            condition = ir.Gt(x, zero, DataType.INT64, ir.Span.unknown())

            with ib.if_stmt(condition):
                result = ib.var("result", ir.ScalarType(DataType.INT64))
                ib.assign(result, x)

        func = f.get_result()

        assert func is not None
        assert isinstance(func.body, ir.IfStmt)
        assert func.body.condition is not None
        assert not func.body.has_else()

    def test_if_else_stmt(self):
        """Test building an if-else statement."""
        ib = IRBuilder()

        with ib.function("if_else_func") as f:
            x = f.param("x", ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))

            zero = ir.ConstInt(0, DataType.INT64, ir.Span.unknown())
            one = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())
            condition = ir.Gt(x, zero, DataType.INT64, ir.Span.unknown())
            result = ib.var("result", ir.ScalarType(DataType.INT64))

            with ib.if_stmt(condition) as if_builder:
                # Then branch
                ib.assign(result, one)

                # Else branch
                if_builder.else_()
                ib.assign(result, zero)

        func = f.get_result()

        assert func is not None
        # When there's only one statement (the if), it becomes the body directly
        if isinstance(func.body, ir.IfStmt):
            if_stmt = func.body
        else:
            # If there are multiple statements, find the if
            body = func.body
            assert isinstance(body, ir.SeqStmts)
            if_stmt = None
            for stmt in body.stmts:
                if isinstance(stmt, ir.IfStmt):
                    if_stmt = stmt
                    break
            assert if_stmt is not None

        assert if_stmt.has_else()


class TestIRBuilderReturnStmt:
    """Test IR Builder for return statement construction."""

    def test_simple_return_with_value(self):
        """Test building a return statement with a value."""
        ib = IRBuilder()

        with ib.function("return_func") as f:
            x = f.param("x", ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))

            # return x
            ib.return_stmt(x)

        func = f.get_result()

        assert func is not None
        assert isinstance(func.body, ir.ReturnStmt)
        assert len(func.body.value) == 1

    def test_return_with_multiple_values(self):
        """Test return statement with multiple values."""
        ib = IRBuilder()

        with ib.function("multi_return_func") as f:
            x = f.param("x", ir.ScalarType(DataType.INT64))
            y = f.param("y", ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))

            # return x, y
            ib.return_stmt([x, y])

        func = f.get_result()

        assert func is not None
        assert isinstance(func.body, ir.ReturnStmt)
        assert len(func.body.value) == 2

    def test_return_without_value(self):
        """Test return statement without values."""
        ib = IRBuilder()

        with ib.function("void_return_func") as f:
            f.return_type(ir.ScalarType(DataType.INT64))

            # return
            ib.return_stmt()

        func = f.get_result()

        assert func is not None
        assert isinstance(func.body, ir.ReturnStmt)
        assert len(func.body.value) == 0

    def test_return_with_expression(self):
        """Test return statement with expression."""
        ib = IRBuilder()

        with ib.function("expr_return_func") as f:
            x = f.param("x", ir.ScalarType(DataType.INT64))
            y = f.param("y", ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))

            # return x + y
            add_expr = ir.Add(x, y, DataType.INT64, ir.Span.unknown())
            ib.return_stmt(add_expr)

        func = f.get_result()

        assert func is not None
        assert isinstance(func.body, ir.ReturnStmt)
        assert len(func.body.value) == 1
        assert isinstance(func.body.value[0], ir.Add)

    def test_return_in_if_statement(self):
        """Test return statement inside if statement."""
        ib = IRBuilder()

        with ib.function("conditional_return") as f:
            x = f.param("x", ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))

            zero = ir.ConstInt(0, DataType.INT64, ir.Span.unknown())
            one = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())
            condition = ir.Gt(x, zero, DataType.INT64, ir.Span.unknown())

            with ib.if_stmt(condition) as if_builder:
                # Then branch: return 1
                ib.return_stmt(one)

                # Else branch: return 0
                if_builder.else_()
                ib.return_stmt(zero)

        func = f.get_result()

        assert func is not None
        assert isinstance(func.body, ir.IfStmt)

    def test_return_with_explicit_span(self):
        """Test return statement with explicit span."""
        ib = IRBuilder()
        my_span = ir.Span("test.py", 42, 1)

        with ib.function("span_return") as f:
            x = f.param("x", ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))

            ib.return_stmt(x, span=my_span)

        func = f.get_result()

        assert func is not None
        assert isinstance(func.body, ir.ReturnStmt)
        assert func.body.span.filename == "test.py"
        assert func.body.span.begin_line == 42


class TestIRBuilderContextQueries:
    """Test IR Builder context state queries."""

    def test_in_function_query(self):
        """Test InFunction query."""
        ib = IRBuilder()

        assert not ib.in_function()

        with ib.function("test") as f:
            assert ib.in_function()
            f.return_type(ir.ScalarType(DataType.INT64))

        assert not ib.in_function()

    def test_in_loop_query(self):
        """Test InLoop query."""
        ib = IRBuilder()

        with ib.function("test") as f:
            f.return_type(ir.ScalarType(DataType.INT64))

            assert not ib.in_loop()

            i = ib.var("i", ir.ScalarType(DataType.INT64))

            with ib.for_loop(i, 0, 10, 1):
                assert ib.in_loop()

            assert not ib.in_loop()

    def test_in_if_query(self):
        """Test InIf query."""
        ib = IRBuilder()

        with ib.function("test") as f:
            f.return_type(ir.ScalarType(DataType.INT64))

            assert not ib.in_if()

            with ib.if_stmt(1):
                assert ib.in_if()

            assert not ib.in_if()


class TestIRBuilderLet:
    """Test IR Builder let() method with type inference."""

    def test_let_with_inferred_type(self):
        """Test basic let() usage with type inference from expression."""
        ib = IRBuilder()

        with ib.function("let_test") as f:
            f.return_type(ir.ScalarType(DataType.INT64))

            # Create an expression with known type
            const = ir.ConstInt(42, DataType.INT64, ir.Span.unknown())

            # let() should infer the type from the expression
            x = ib.let("x", const)

            assert x.name_hint == "x"
            assert isinstance(x.type, ir.ScalarType)
            assert x.type.dtype == DataType.INT64

        func = f.get_result()
        assert func is not None

    def test_let_with_type_validation(self):
        """Test let() with explicit type that matches inferred type."""
        ib = IRBuilder()

        with ib.function("validation_test") as f:
            f.return_type(ir.ScalarType(DataType.INT64))

            # Create an expression
            const = ir.ConstInt(42, DataType.INT64, ir.Span.unknown())

            # Provide matching type for validation
            explicit_type = ir.ScalarType(DataType.INT64)
            x = ib.let("x", const, type=explicit_type)

            assert x.name_hint == "x"
            assert isinstance(x.type, ir.ScalarType)
            assert x.type.dtype == DataType.INT64

        func = f.get_result()
        assert func is not None

    def test_let_with_compatible_type_override(self):
        """Test that let() allows type override with same-kind type (e.g., adding memref)."""
        ib = IRBuilder()

        with ib.function("override_test") as f:
            f.return_type(ir.TensorType([64], DataType.FP32))

            # Create a tensor expression
            param = f.param("x", ir.TensorType([64], DataType.FP32))

            # Override with same-kind type that includes memref
            span = ir.Span.unknown()
            memref = ir.MemRef(ir.MemorySpace.DDR, ir.ConstInt(0, DataType.INT64, span), 256, 0)
            override_type = ir.TensorType([64], DataType.FP32, memref)

            x = ib.let("x", param, type=override_type)
            assert isinstance(x.type, ir.TensorType)
            assert x.type.memref is not None

    def test_let_with_incompatible_type_override(self):
        """Test that let() rejects incompatible type overrides (different type kinds)."""
        ib = IRBuilder()

        with pytest.raises(TypeError, match="incompatible"):
            with ib.function("mismatch_test") as f:
                f.return_type(ir.ScalarType(DataType.INT64))

                # Create INT64 scalar but try to override with TensorType
                const = ir.ConstInt(42, DataType.INT64, ir.Span.unknown())
                wrong_type = ir.TensorType([64], DataType.FP32)

                ib.let("x", const, type=wrong_type)

    def test_let_with_scalar_value(self):
        """Test let() with int/float values that get normalized."""
        ib = IRBuilder()

        with ib.function("scalar_test") as f:
            f.return_type(ir.ScalarType(DataType.INT64))

            # let() should handle int values via _normalize_expr
            x = ib.let("x", 42)

            assert x.name_hint == "x"
            # Type should be inferred from the normalized expression
            assert isinstance(x.type, ir.ScalarType)

        func = f.get_result()
        assert func is not None

    def test_let_with_tensor_expr(self):
        """Test let() with tensor operation result."""
        ib = IRBuilder()

        with ib.function("tensor_test") as f:
            f.return_type(ir.ScalarType(DataType.INT64))

            # Create a tensor operation
            tensor_create = ir.op.tensor.create([4, 8], DataType.FP32)

            # let() should infer TensorType from the create operation
            t = ib.let("t", tensor_create)

            assert t.name_hint == "t"
            assert isinstance(t.type, ir.TensorType)
            assert t.type.dtype == DataType.FP32

        func = f.get_result()
        assert func is not None

    def test_let_with_binary_expr(self):
        """Test let() with binary expression result."""
        ib = IRBuilder()

        with ib.function("binary_test") as f:
            x = f.param("x", ir.ScalarType(DataType.INT64))
            y = f.param("y", ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))

            # Create binary expression
            add_expr = ir.Add(x, y, DataType.INT64, ir.Span.unknown())

            # let() should infer type from Add expression
            result = ib.let("result", add_expr)

            assert result.name_hint == "result"
            assert isinstance(result.type, ir.ScalarType)
            assert result.type.dtype == DataType.INT64

        func = f.get_result()
        assert func is not None

    def test_let_with_explicit_span(self):
        """Test let() with explicit span parameter."""
        ib = IRBuilder()
        my_span = ir.Span("test.py", 100, 5)

        with ib.function("span_test") as f:
            f.return_type(ir.ScalarType(DataType.INT64))

            const = ir.ConstInt(42, DataType.INT64, ir.Span.unknown())
            x = ib.let("x", const, span=my_span)

            assert x.name_hint == "x"
            assert x.span.filename == "test.py"
            assert x.span.begin_line == 100

        func = f.get_result()
        assert func is not None


class TestIRBuilderIterArgAndReturnVar:
    """Test iter_arg and return_var with type inference."""

    def test_iter_arg_with_inferred_type(self):
        """Test iter_arg with type inference from init_value."""
        ib = IRBuilder()

        with ib.function("iter_test") as f:
            f.return_type(ir.ScalarType(DataType.INT64))

            i = ib.var("i", ir.ScalarType(DataType.INT64))

            with ib.for_loop(i, 0, 10, 1) as loop:
                # Type should be inferred from initial value
                sum_iter = loop.iter_arg("sum", 0)
                # Must have matching return_var
                _ = loop.return_var("sum_final")

                ib.set_yield([sum_iter], sum_iter.span)
                assert sum_iter.name_hint == "sum"
                assert isinstance(sum_iter.type, ir.ScalarType)
                # Integer literal 0 defaults to DEFAULT_CONST_INT = INDEX
                assert sum_iter.type.dtype == DataType.INDEX

        func = f.get_result()
        assert func is not None

    def test_iter_arg_with_type_validation(self):
        """Test iter_arg with explicit type that matches inferred type."""
        ib = IRBuilder()

        with ib.function("iter_validation_test") as f:
            f.return_type(ir.ScalarType(DataType.INT64))

            i = ib.var("i", ir.ScalarType(DataType.INT64))

            with ib.for_loop(i, 0, 10, 1) as loop:
                # Provide matching type for validation
                explicit_type = ir.ScalarType(DataType.INDEX)
                sum_iter = loop.iter_arg("sum", 0, type=explicit_type)
                # Must have matching return_var
                _ = loop.return_var("sum_final")

                ib.set_yield([sum_iter], sum_iter.span)
                assert sum_iter.name_hint == "sum"
                assert isinstance(sum_iter.type, ir.ScalarType)
                assert sum_iter.type.dtype == DataType.INDEX

        func = f.get_result()
        assert func is not None

    def test_iter_arg_with_type_mismatch(self):
        """Test that iter_arg raises error when explicit type doesn't match inferred type."""
        ib = IRBuilder()

        with pytest.raises(ValueError, match="Type mismatch"):
            with ib.function("iter_mismatch_test") as f:
                f.return_type(ir.ScalarType(DataType.INT64))

                i = ib.var("i", ir.ScalarType(DataType.INT64))

                with ib.for_loop(i, 0, 10, 1) as loop:
                    # Wrong type - init_value is INT64 but we provide FP32
                    wrong_type = ir.ScalarType(DataType.FP32)
                    loop.iter_arg("sum", 0, type=wrong_type)

    def test_return_var_with_inferred_type(self):
        """Test return_var with type inference from corresponding iter_arg."""
        ib = IRBuilder()

        with ib.function("return_var_test") as f:
            f.return_type(ir.ScalarType(DataType.INT64))

            i = ib.var("i", ir.ScalarType(DataType.INT64))

            with ib.for_loop(i, 0, 10, 1) as loop:
                sum_iter = loop.iter_arg("sum", 0)
                # Type should be inferred from corresponding iter_arg
                sum_final = loop.return_var("sum_final")

                ib.set_yield([sum_iter], sum_iter.span)
                assert sum_final.name_hint == "sum_final"
                assert isinstance(sum_final.type, ir.ScalarType)
                assert sum_final.type.dtype == DataType.INDEX

        func = f.get_result()
        assert func is not None

    def test_return_var_with_multiple_iter_args(self):
        """Test return_var inference with multiple iter_args."""
        ib = IRBuilder()

        with ib.function("multi_return_var_test") as f:
            f.return_type(ir.ScalarType(DataType.INT64))

            i = ib.var("i", ir.ScalarType(DataType.INT64))

            with ib.for_loop(i, 0, 10, 1) as loop:
                # Multiple iter_args with different types
                sum_iter = loop.iter_arg("sum", 0)  # INT64
                count_iter = loop.iter_arg("count", 1)  # INT64

                # Return vars should match iter_args by index
                sum_final = loop.return_var("sum_final")  # Should be INT64
                count_final = loop.return_var("count_final")  # Should be INT64
                ib.set_yield([sum_iter, count_iter], sum_iter.span)

                assert isinstance(sum_final.type, ir.ScalarType)
                assert isinstance(count_final.type, ir.ScalarType)
                assert sum_final.type.dtype == DataType.INDEX
                assert count_final.type.dtype == DataType.INDEX

        func = f.get_result()
        assert func is not None

    def test_return_var_explicit_type_validation(self):
        """Test return_var with explicit type that matches inferred type."""
        ib = IRBuilder()

        with ib.function("return_var_validation_test") as f:
            f.return_type(ir.ScalarType(DataType.INT64))

            i = ib.var("i", ir.ScalarType(DataType.INT64))

            with ib.for_loop(i, 0, 10, 1) as loop:
                sum_iter = loop.iter_arg("sum", 0)
                # Provide explicit type that matches iter_arg type
                explicit_type = ir.ScalarType(DataType.INDEX)
                sum_final = loop.return_var("sum_final", type=explicit_type)

                ib.set_yield([sum_iter], sum_iter.span)
                assert isinstance(sum_final.type, ir.ScalarType)
                assert sum_final.type.dtype == DataType.INDEX

        func = f.get_result()
        assert func is not None


class TestIRBuilderIfReturnVar:
    """Test if statement return_var - type must be provided explicitly."""

    def test_if_return_var_with_explicit_type(self):
        """Test if return_var requires explicit type."""
        ib = IRBuilder()

        with ib.function("if_return_test") as f:
            x = f.param("x", ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))

            zero = ir.ConstInt(0, DataType.INT64, ir.Span.unknown())
            one = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())
            condition = ir.Gt(x, zero, DataType.INT64, ir.Span.unknown())

            with ib.if_stmt(condition) as if_builder:
                # Type must be provided explicitly
                if_builder.return_var("result", ir.ScalarType(DataType.INT64))

                # Then branch: yield 1
                ib.set_yield([one], ir.Span.unknown())

                # Else branch: yield 0
                if_builder.else_()
                ib.set_yield([zero], ir.Span.unknown())

        func = f.get_result()
        assert func is not None
        # Verify the if statement has return_vars
        assert isinstance(func.body, ir.IfStmt)
        assert len(func.body.return_vars) == 1

    def test_if_return_var_with_multiple_returns(self):
        """Test if return_var with multiple return variables."""
        ib = IRBuilder()

        with ib.function("multi_if_return_test") as f:
            x = f.param("x", ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))

            zero = ir.ConstInt(0, DataType.INT64, ir.Span.unknown())
            one = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())
            two = ir.ConstInt(2, DataType.INT64, ir.Span.unknown())
            condition = ir.Gt(x, zero, DataType.INT64, ir.Span.unknown())

            with ib.if_stmt(condition) as if_builder:
                # Both return vars need explicit types
                if_builder.return_var("result1", ir.ScalarType(DataType.INT64))
                if_builder.return_var("result2", ir.ScalarType(DataType.INT64))

                # Then branch: yield two values
                ib.set_yield([one, two], ir.Span.unknown())

                # Else branch: yield two values
                if_builder.else_()
                ib.set_yield([zero, zero], ir.Span.unknown())

        func = f.get_result()
        assert func is not None
        # Verify the if statement has 2 return_vars
        assert isinstance(func.body, ir.IfStmt)
        assert len(func.body.return_vars) == 2


class TestIRBuilderForLoopOutput:
    """Test for loop output() and outputs() methods."""

    def test_loop_output_single_return_var(self):
        """Test output() with single return variable."""
        ib = IRBuilder()

        with ib.function("loop_output_test") as f:
            n = f.param("n", ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))

            i = ib.var("i", ir.ScalarType(DataType.INT64))

            with ib.for_loop(i, 0, n, 1) as loop:
                sum_iter = loop.iter_arg("sum", 0)
                loop.return_var("sum_final")

                # Loop body
                add_expr = ir.Add(sum_iter, i, DataType.INT64, ir.Span.unknown())
                ib.set_yield([add_expr], ir.Span.unknown())

            # Get the output return variable
            result = loop.output()

            assert result.name_hint == "sum_final"
            assert isinstance(result.type, ir.ScalarType)
            assert result.type.dtype == DataType.INDEX

            ib.return_stmt(result)

        func = f.get_result()
        assert func is not None

    def test_loop_output_multiple_return_vars(self):
        """Test output() with multiple return variables."""
        ib = IRBuilder()

        with ib.function("multi_output_loop_test") as f:
            n = f.param("n", ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))

            i = ib.var("i", ir.ScalarType(DataType.INT64))

            with ib.for_loop(i, 0, n, 1) as loop:
                sum_iter = loop.iter_arg("sum", 0)
                prod_iter = loop.iter_arg("prod", 1)

                loop.return_var("sum_final")
                loop.return_var("prod_final")

                # Loop body
                add_expr = ir.Add(sum_iter, i, DataType.INT64, ir.Span.unknown())
                mul_expr = ir.Mul(prod_iter, i, DataType.INT64, ir.Span.unknown())
                ib.set_yield([add_expr, mul_expr], ir.Span.unknown())

            # Get individual outputs
            result1 = loop.output(0)
            result2 = loop.output(1)

            assert result1.name_hint == "sum_final"
            assert result2.name_hint == "prod_final"
            assert isinstance(result1.type, ir.ScalarType)
            assert isinstance(result2.type, ir.ScalarType)
            assert result1.type.dtype == DataType.INDEX
            assert result2.type.dtype == DataType.INDEX

            ib.return_stmt([result1, result2])

        func = f.get_result()
        assert func is not None

    def test_loop_outputs_method(self):
        """Test outputs() method to get all return variables at once."""
        ib = IRBuilder()

        with ib.function("loop_outputs_test") as f:
            n = f.param("n", ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))

            i = ib.var("i", ir.ScalarType(DataType.INT64))

            with ib.for_loop(i, 0, n, 1) as loop:
                sum_iter = loop.iter_arg("sum", 0)
                prod_iter = loop.iter_arg("prod", 1)

                loop.return_var("sum_final")
                loop.return_var("prod_final")

                # Loop body
                add_expr = ir.Add(sum_iter, i, DataType.INT64, ir.Span.unknown())
                mul_expr = ir.Mul(prod_iter, i, DataType.INT64, ir.Span.unknown())
                ib.set_yield([add_expr, mul_expr], ir.Span.unknown())

            # Get all outputs at once
            results = loop.outputs()

            assert len(results) == 2
            assert results[0].name_hint == "sum_final"
            assert results[1].name_hint == "prod_final"

            # Test unpacking
            sum_out, prod_out = loop.outputs()
            assert sum_out.name_hint == "sum_final"
            assert prod_out.name_hint == "prod_final"

            ib.return_stmt(results)

        func = f.get_result()
        assert func is not None

    def test_loop_output_default_index(self):
        """Test output() with default index (0)."""
        ib = IRBuilder()

        with ib.function("default_index_test") as f:
            n = f.param("n", ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))

            i = ib.var("i", ir.ScalarType(DataType.INT64))

            with ib.for_loop(i, 0, n, 1) as loop:
                sum_iter = loop.iter_arg("sum", 0)
                prod_iter = loop.iter_arg("prod", 1)

                loop.return_var("sum_final")
                loop.return_var("prod_final")

                # Loop body
                add_expr = ir.Add(sum_iter, i, DataType.INT64, ir.Span.unknown())
                mul_expr = ir.Mul(prod_iter, i, DataType.INT64, ir.Span.unknown())
                ib.set_yield([add_expr, mul_expr], ir.Span.unknown())

            # Default index should be 0
            default_output = loop.output()
            explicit_output = loop.output(0)

            assert default_output.name_hint == explicit_output.name_hint
            assert default_output.name_hint == "sum_final"

        func = f.get_result()
        assert func is not None

    def test_loop_output_index_out_of_range(self):
        """Test that output() raises IndexError for out of range index."""
        ib = IRBuilder()

        with ib.function("out_of_range_test") as f:
            n = f.param("n", ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))

            i = ib.var("i", ir.ScalarType(DataType.INT64))

            with ib.for_loop(i, 0, n, 1) as loop:
                sum_iter = loop.iter_arg("sum", 0)
                loop.return_var("sum_final")

                # Loop body
                add_expr = ir.Add(sum_iter, i, DataType.INT64, ir.Span.unknown())
                ib.set_yield([add_expr], ir.Span.unknown())

            # Try to access index out of range
            with pytest.raises(IndexError, match="Return variable index 1 out of range"):
                loop.output(1)

        func = f.get_result()
        assert func is not None


class TestIRBuilderIfOutput:
    """Test if statement output() and outputs() methods."""

    def test_if_output_single_return_var(self):
        """Test output() with single return variable."""
        ib = IRBuilder()

        with ib.function("if_output_test") as f:
            x = f.param("x", ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))

            zero = ir.ConstInt(0, DataType.INT64, ir.Span.unknown())
            one = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())
            condition = ir.Gt(x, zero, DataType.INT64, ir.Span.unknown())

            with ib.if_stmt(condition) as if_builder:
                if_builder.return_var("result", ir.ScalarType(DataType.INT64))

                ib.set_yield([one], ir.Span.unknown())
                if_builder.else_()
                ib.set_yield([zero], ir.Span.unknown())

            # Get the output return variable
            result = if_builder.output()

            assert result.name_hint == "result"
            assert isinstance(result.type, ir.ScalarType)
            assert result.type.dtype == DataType.INT64

        func = f.get_result()
        assert func is not None

    def test_if_output_multiple_return_vars(self):
        """Test output() with multiple return variables."""
        ib = IRBuilder()

        with ib.function("multi_output_test") as f:
            x = f.param("x", ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))

            zero = ir.ConstInt(0, DataType.INT64, ir.Span.unknown())
            one = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())
            two = ir.ConstInt(2, DataType.INT64, ir.Span.unknown())
            condition = ir.Gt(x, zero, DataType.INT64, ir.Span.unknown())

            with ib.if_stmt(condition) as if_builder:
                if_builder.return_var("result1", ir.ScalarType(DataType.INT64))
                if_builder.return_var("result2", ir.ScalarType(DataType.INT64))

                ib.set_yield([one, two], ir.Span.unknown())
                if_builder.else_()
                ib.set_yield([zero, zero], ir.Span.unknown())

            # Get individual outputs
            result1 = if_builder.output(0)
            result2 = if_builder.output(1)

            assert result1.name_hint == "result1"
            assert result2.name_hint == "result2"
            assert isinstance(result1.type, ir.ScalarType)
            assert isinstance(result2.type, ir.ScalarType)
            assert result1.type.dtype == DataType.INT64
            assert result2.type.dtype == DataType.INT64

        func = f.get_result()
        assert func is not None

    def test_if_outputs_method(self):
        """Test outputs() method to get all return variables at once."""
        ib = IRBuilder()

        with ib.function("outputs_test") as f:
            x = f.param("x", ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))

            zero = ir.ConstInt(0, DataType.INT64, ir.Span.unknown())
            one = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())
            two = ir.ConstInt(2, DataType.INT64, ir.Span.unknown())
            condition = ir.Gt(x, zero, DataType.INT64, ir.Span.unknown())

            with ib.if_stmt(condition) as if_builder:
                if_builder.return_var("result1", ir.ScalarType(DataType.INT64))
                if_builder.return_var("result2", ir.ScalarType(DataType.INT64))

                ib.set_yield([one, two], ir.Span.unknown())
                if_builder.else_()
                ib.set_yield([zero, zero], ir.Span.unknown())

            # Get all outputs at once
            results = if_builder.outputs()

            assert len(results) == 2
            assert results[0].name_hint == "result1"
            assert results[1].name_hint == "result2"

        func = f.get_result()
        assert func is not None


class TestIRBuilderSerialization:
    """Test that builder output can be serialized."""

    def test_serialize_builder_output(self):
        """Test serializing and deserializing builder output."""
        ib = IRBuilder()

        with ib.function("serialize_test") as f:
            x = f.param("x", ir.ScalarType(DataType.INT64))
            f.return_type(ir.ScalarType(DataType.INT64))

            result = ib.var("result", ir.ScalarType(DataType.INT64))
            one = ir.ConstInt(1, DataType.INT64, ir.Span.unknown())
            add_expr = ir.Add(x, one, DataType.INT64, ir.Span.unknown())
            ib.assign(result, add_expr)

        func = f.get_result()
        assert func is not None

        # Serialize
        data = ir.serialize(func)
        assert data is not None
        assert len(data) > 0

        # Deserialize
        restored = ir.deserialize(data)
        assert restored is not None
        assert isinstance(restored, ir.Function)

        # Check structure is preserved
        ir.assert_structural_equal(func, restored)


class TestIRBuilderProgram:
    """Test IR Builder for program construction."""

    def test_empty_program(self):
        """Test building an empty program."""
        ib = IRBuilder()

        with ib.program("empty_program") as p:
            pass

        program = p.get_result()

        assert program is not None
        assert program.name == "empty_program"
        assert len(program.functions) == 0

    def test_program_with_single_function(self):
        """Test building a program with a single function."""
        ib = IRBuilder()

        with ib.program("simple_program") as p:
            # Declare function
            p.declare_function("add")

            # Build function
            with ib.function("add") as f:
                x = f.param("x", ir.ScalarType(DataType.INT64))
                y = f.param("y", ir.ScalarType(DataType.INT64))
                f.return_type(ir.ScalarType(DataType.INT64))

                result = ib.let("result", x + y)
                ib.return_stmt(result)

            add_func = f.get_result()
            p.add_function(add_func)

        program = p.get_result()

        assert program is not None
        assert program.name == "simple_program"
        assert len(program.functions) == 1

        # Verify function is accessible
        retrieved_func = program.get_function("add")
        assert retrieved_func is not None
        assert retrieved_func.name == "add"
        assert len(retrieved_func.params) == 2

    def test_program_with_multiple_functions(self):
        """Test building a program with multiple functions."""
        ib = IRBuilder()

        with ib.program("math_lib") as p:
            # Declare functions
            p.declare_function("square")
            p.declare_function("double")

            # Build square function
            with ib.function("square") as f:
                x = f.param("x", ir.ScalarType(DataType.INT64))
                f.return_type(ir.ScalarType(DataType.INT64))
                result = ib.let("result", x * x)
                ib.return_stmt(result)

            p.add_function(f.get_result())

            # Build double function
            with ib.function("double") as f:
                x = f.param("x", ir.ScalarType(DataType.INT64))
                f.return_type(ir.ScalarType(DataType.INT64))
                two = ib.let("two", ir.ConstInt(2, DataType.INT64, ir.Span.unknown()))
                result = ib.let("result", x * two)
                ib.return_stmt(result)

            p.add_function(f.get_result())

        program = p.get_result()

        assert program is not None
        assert len(program.functions) == 2

        # Verify both functions are accessible
        square_func = program.get_function("square")
        double_func = program.get_function("double")
        assert square_func is not None
        assert double_func is not None

    def test_program_with_cross_function_calls(self):
        """Test building a program with cross-function calls using GlobalVar."""
        ib = IRBuilder()

        with ib.program("call_test") as p:
            # Declare both functions up front
            square_gvar = p.declare_function("square")
            p.declare_function("sum_of_squares")

            # Build square function
            with ib.function("square") as f:
                x = f.param("x", ir.ScalarType(DataType.INT64))
                f.return_type(ir.ScalarType(DataType.INT64))
                result = ib.let("result", x * x)
                ib.return_stmt(result)

            p.add_function(f.get_result())

            # Build sum_of_squares function that calls square
            # This is an orchestration function because it calls another function
            with ib.function("sum_of_squares", type=ir.FunctionType.Orchestration) as f:
                a = f.param("a", ir.ScalarType(DataType.INT64))
                b = f.param("b", ir.ScalarType(DataType.INT64))
                f.return_type(ir.ScalarType(DataType.INT64))

                # Call square function using GlobalVar - return type auto-inferred
                a_sq = ib.let("a_sq", ir.Call(square_gvar, [a], ir.Span.unknown()))
                b_sq = ib.let("b_sq", ir.Call(square_gvar, [b], ir.Span.unknown()))
                result = ib.let("result", a_sq + b_sq)
                ib.return_stmt(result)

            p.add_function(f.get_result())

        program = p.get_result()

        assert program is not None
        assert len(program.functions) == 2

        # Verify cross-function call exists in IR
        sum_func = program.get_function("sum_of_squares")
        assert sum_func is not None

    def test_get_global_var(self):
        """Test retrieving GlobalVar from ProgramBuilder."""
        ib = IRBuilder()

        with ib.program("test_program") as p:
            # Declare a function
            helper_gvar = p.declare_function("helper")

            # Get it back using get_global_var
            retrieved_gvar = p.get_global_var("helper")

            assert retrieved_gvar is not None
            assert retrieved_gvar.name == "helper"
            assert retrieved_gvar == helper_gvar

    def test_add_function_without_declaring(self):
        """Test that adding a function without declaring it works (with warning)."""
        ib = IRBuilder()

        with ib.program("test_program") as p:
            # Build function without declaring it first
            with ib.function("undeclared") as f:
                x = f.param("x", ir.ScalarType(DataType.INT64))
                f.return_type(ir.ScalarType(DataType.INT64))
                ib.return_stmt(x)

            # This should work (C++ code logs a warning and declares it)
            p.add_function(f.get_result())

        program = p.get_result()
        assert program.get_function("undeclared") is not None

    def test_get_undeclared_global_var_error(self):
        """Test that getting an undeclared GlobalVar raises an error."""
        ib = IRBuilder()

        with pytest.raises(RuntimeError):  # Should raise RuntimeError
            with ib.program("test_program") as p:
                # Try to get a GlobalVar that wasn't declared
                p.get_global_var("nonexistent")


class TestIRBuilderBreakContinue:
    """Test IR Builder for break and continue statements."""

    def test_break_in_for_loop(self):
        """Test building a break statement inside a for loop."""
        ib = IRBuilder()

        with ib.function("break_func") as f:
            f.return_type(ir.ScalarType(DataType.INT64))
            i = ib.var("i", ir.ScalarType(DataType.INDEX))

            with ib.for_loop(i, 0, 10, 1):
                ib.break_stmt()

        func = f.get_result()
        assert func is not None
        assert isinstance(func.body, ir.ForStmt)
        assert isinstance(func.body.body.stmts[0], ir.BreakStmt)

    def test_continue_in_for_loop(self):
        """Test building a continue statement inside a for loop."""
        ib = IRBuilder()

        with ib.function("continue_func") as f:
            f.return_type(ir.ScalarType(DataType.INT64))
            i = ib.var("i", ir.ScalarType(DataType.INDEX))

            with ib.for_loop(i, 0, 10, 1):
                ib.continue_stmt()

        func = f.get_result()
        assert func is not None
        assert isinstance(func.body, ir.ForStmt)
        assert isinstance(func.body.body.stmts[0], ir.ContinueStmt)

    def test_break_in_while_loop(self):
        """Test building a break statement inside a while loop."""
        ib = IRBuilder()

        with ib.function("while_break") as f:
            f.return_type(ir.ScalarType(DataType.INT64))
            condition = ir.ConstBool(True, ir.Span.unknown())

            with ib.while_loop(condition):
                ib.break_stmt()

        func = f.get_result()
        assert func is not None
        assert isinstance(func.body, ir.WhileStmt)
        assert isinstance(func.body.body.stmts[0], ir.BreakStmt)

    def test_break_with_explicit_span(self):
        """Test break statement with explicit span."""
        ib = IRBuilder()
        my_span = ir.Span("test.py", 42, 1)

        with ib.function("span_break") as f:
            f.return_type(ir.ScalarType(DataType.INT64))
            i = ib.var("i", ir.ScalarType(DataType.INDEX))

            with ib.for_loop(i, 0, 10, 1):
                ib.break_stmt(span=my_span)

        func = f.get_result()
        assert isinstance(func.body, ir.ForStmt)
        assert isinstance(func.body.body.stmts[0], ir.BreakStmt)
        assert func.body.body.stmts[0].span.filename == "test.py"
        assert func.body.body.stmts[0].span.begin_line == 42

    def test_continue_with_explicit_span(self):
        """Test continue statement with explicit span."""
        ib = IRBuilder()
        my_span = ir.Span("test.py", 99, 5)

        with ib.function("span_continue") as f:
            f.return_type(ir.ScalarType(DataType.INT64))
            i = ib.var("i", ir.ScalarType(DataType.INDEX))

            with ib.for_loop(i, 0, 10, 1):
                ib.continue_stmt(span=my_span)

        func = f.get_result()
        assert isinstance(func.body, ir.ForStmt)
        assert isinstance(func.body.body.stmts[0], ir.ContinueStmt)
        assert func.body.body.stmts[0].span.filename == "test.py"
        assert func.body.body.stmts[0].span.begin_line == 99

    def test_break_prints_correctly(self):
        """Test that break statement prints correctly via as_python()."""
        ib = IRBuilder()

        with ib.function("print_break") as f:
            f.return_type(ir.ScalarType(DataType.INT64))
            i = ib.var("i", ir.ScalarType(DataType.INDEX))

            with ib.for_loop(i, 0, 10, 1):
                ib.break_stmt()

        func = f.get_result()
        printed = func.as_python()
        assert "break" in printed

    def test_continue_prints_correctly(self):
        """Test that continue statement prints correctly via as_python()."""
        ib = IRBuilder()

        with ib.function("print_continue") as f:
            f.return_type(ir.ScalarType(DataType.INT64))
            i = ib.var("i", ir.ScalarType(DataType.INDEX))

            with ib.for_loop(i, 0, 10, 1):
                ib.continue_stmt()

        func = f.get_result()
        printed = func.as_python()
        assert "continue" in printed


class TestIRBuilderScopeMirrorDiscipline:
    """The Python scope mirror must stay truthful across a failing close.

    ``begin_scope`` appends to the mirror only on C++ success; ``end_scope``
    must pop only on C++ success too — otherwise a rejected close (nothing
    open, or a mismatched context on top) leaves the mirror claiming a scope
    closed while the native builder still has it open.
    """

    def test_end_scope_with_nothing_open_raises(self):
        ib = IRBuilder()
        with pytest.raises(ValueError, match="not inside a scope"):
            ib.end_scope()
        assert ib.innermost_scope_kind() is None

    def test_mismatched_end_scope_leaves_mirror_unchanged(self):
        """A close rejected by the native builder (a for-loop context is on
        top, not a scope) must not pop the Python-side mirror."""
        ib = IRBuilder()
        with ib.function("f"):
            ib.begin_scope(ir.ScopeKind.InCore)
            i = ib.var("i", ir.ScalarType(DataType.INT32))
            ib.begin_for_loop(i, 0, 4, 1)

            with pytest.raises(ValueError, match="not inside a scope"):
                ib.end_scope()
            # the mirror still reports the open InCore scope
            assert ib.innermost_scope_kind() == ir.ScopeKind.InCore
            assert ib.is_inside_scope(ir.ScopeKind.InCore)

            # unwinding in the correct order still succeeds
            ib.end_for_loop()
            ib.end_scope()
            assert ib.innermost_scope_kind() is None

    def test_comm_domain_scope_updates_mirror(self):
        ib = IRBuilder()
        span = ir.Span("test.py", 1, 1)

        with ib.function("f"):
            with ib.comm_domain_scope([], [], "comm", span):
                assert ib.innermost_scope_kind() == ir.ScopeKind.CommDomain
                assert ib.is_inside_scope(ir.ScopeKind.CommDomain)
            assert ib.innermost_scope_kind() is None

    @pytest.mark.parametrize("native", [False, True])
    def test_begin_scope_rejects_program_parent(self, native):
        ib = NativeIRBuilder() if native else IRBuilder()
        span = ir.Span("test.py", 1, 1)
        ib.begin_program("P", span)
        with pytest.raises(ValueError, match="program context"):
            ib.begin_scope(ir.ScopeKind.InCore, span)
        if isinstance(ib, IRBuilder):
            assert ib.innermost_scope_kind() is None
        assert ib.end_program(span).name == "P"

    @pytest.mark.parametrize("native", [False, True])
    @pytest.mark.parametrize("region", ["for", "while", "if"])
    def test_begin_control_flow_rejects_program_parent(self, native, region):
        ib = NativeIRBuilder() if native else IRBuilder()
        span = ir.Span("test.py", 1, 1)
        ib.begin_program("P", span)
        if region == "for":
            loop_var = ib.var("i", ir.ScalarType(DataType.INDEX), span)
            zero = ir.ConstInt(0, DataType.INDEX, span)

        with pytest.raises(ValueError, match="program context"):
            if region == "for":
                ib.begin_for_loop(loop_var, zero, zero, zero, span)
            elif region == "while":
                ib.begin_while_loop(ir.ConstBool(True, span), span)
            else:
                ib.begin_if(ir.ConstBool(True, span), span)
        assert ib.end_program(span).name == "P"

    @pytest.mark.parametrize("native", [False, True])
    @pytest.mark.parametrize("inner_context", ["function", "if", "scope"])
    def test_end_program_rejects_open_context(self, native, inner_context):
        # Both public surfaces must reject a non-program stack top without
        # consuming it, so the caller can unwind and retry in LIFO order.
        ib = NativeIRBuilder() if native else IRBuilder()
        span = ir.Span("test.py", 1, 1)
        ib.begin_program("P", span)
        ib.begin_function("f", span)
        if inner_context == "if":
            ib.begin_if(ir.ConstBool(True, span), span)
        elif inner_context == "scope":
            ib.begin_scope(ir.ScopeKind.InCore, span)

        with pytest.raises(ValueError, match="directly in program context"):
            ib.end_program(span)

        if inner_context == "if":
            ib.end_if(span)
        elif inner_context == "scope":
            ib.end_scope(span)
        ib.end_function(span)
        assert ib.end_program(span).name == "P"

    @pytest.mark.parametrize("native", [False, True])
    def test_begin_program_rejects_open_function(self, native):
        ib = NativeIRBuilder() if native else IRBuilder()
        span = ir.Span("test.py", 1, 1)
        ib.begin_function("f", span)
        with pytest.raises(ValueError, match="empty builder context"):
            ib.begin_program("P", span)
        assert ib.end_function(span).name == "f"
        ib.begin_program("P", span)
        assert ib.end_program(span).name == "P"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
