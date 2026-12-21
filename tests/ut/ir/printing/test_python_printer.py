# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tests for Python IR printer with type annotations and SSA-style syntax."""

import textwrap

import pypto
import pypto.language as pl
import pytest
from pypto import DataType, ir
from pypto.ir import MemorySpace
from pypto.ir.op import tile
from pypto.ir.printer import python_print
from pypto.language.parser.diagnostics import ParserSyntaxError


def test_python_print_basic_expressions():
    """Test Python-style printing of basic expressions."""
    span = ir.Span.unknown()
    dtype = DataType.INDEX

    # Variables should include just the name
    x = ir.Var("x", ir.ScalarType(dtype), span)
    assert "x" in x.as_python()

    # Constants
    c = ir.ConstInt(42, dtype, span)
    assert "42" in c.as_python()

    # Boolean constants
    b_true = ir.ConstBool(True, span)
    assert "True" in b_true.as_python()
    b_false = ir.ConstBool(False, span)
    assert "False" in b_false.as_python()

    # Binary operations
    a = ir.Var("a", ir.ScalarType(dtype), span)
    b = ir.Var("b", ir.ScalarType(dtype), span)
    c = ir.ConstInt(42, dtype, span)
    add = ir.Add(ir.Add(a, b, dtype, span), c, dtype, span)
    result = add.as_python()
    assert "a + b + 42" in result


def test_python_print_assignment_with_type_annotation():
    """Test assignment statements include type annotations."""
    span = ir.Span.unknown()
    dtype = DataType.INT64
    x = ir.Var("x", ir.ScalarType(dtype), span)
    c = ir.ConstInt(42, dtype, span)
    assign = ir.AssignStmt(x, c, span)

    result = assign.as_python()
    # Should have type annotation with default "pl" prefix
    assert "x:" in result or "x :" in result
    assert "pl.INT64" in result
    assert "42" in result


def test_python_print_tensor_type_annotation():
    """Test tensor type annotations."""
    span = ir.Span.unknown()
    dim1 = ir.ConstInt(64, DataType.INT32, span)
    dim2 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim1, dim2], DataType.FP32)
    a = ir.Var("a", tensor_type, span)
    b = ir.Var("b", tensor_type, span)

    # Create an assignment to see the type annotation
    assign = ir.AssignStmt(a, b, span)
    result = assign.as_python()

    assert "a:" in result or "a :" in result
    assert "pl.Tensor[[pl.const(64, pl.INT32), pl.const(128, pl.INT32)], pl.FP32]" in result


def test_python_print_function_with_annotations():
    """Test function definitions include type annotations."""
    span = ir.Span.unknown()
    dtype = DataType.INT64
    x = ir.Var("x", ir.ScalarType(dtype), span)
    y = ir.Var("y", ir.ScalarType(dtype), span)

    # Simple function body
    add = ir.Add(x, y, dtype, span)
    z = ir.Var("z", ir.ScalarType(dtype), span)
    assign = ir.AssignStmt(z, add, span)
    body = ir.SeqStmts([assign, ir.ReturnStmt([z], span)], span)

    func = ir.Function("add_func", [x, y], [ir.ScalarType(dtype)], body, span)
    result = func.as_python()

    # Check for function signature with type annotations
    assert "def add_func" in result
    assert "x:" in result or "x :" in result
    assert "y:" in result or "y :" in result
    assert "pl.INT64" in result
    assert "->" in result  # Return type annotation


def test_python_print_program():
    """Test program printing with header."""
    span = ir.Span.unknown()
    dtype = DataType.INT64
    x = ir.Var("x", ir.ScalarType(dtype), span)
    y = ir.Var("y", ir.ScalarType(dtype), span)

    assign = ir.AssignStmt(y, x, span)
    func = ir.Function("simple_func", [x], [ir.ScalarType(dtype)], assign, span)
    program = ir.Program([func], "test_program", span)

    result = program.as_python()

    # Check for program header with default "pl" prefix
    assert "# pypto.program: test_program" in result
    assert "import pypto.language as pl" in result
    assert "def simple_func" in result


def test_python_print_program_rejects_distributed_prefix():
    """The main DSL alias must not shadow the reserved distributed alias."""
    span = ir.Span.unknown()
    program = ir.Program([], "test_program", span)

    with pytest.raises(ValueError, match="prefix 'pld' is reserved"):
        program.as_python(prefix="pld")


def test_python_print_if_stmt_basic():
    """Test basic if statement printing."""
    span = ir.Span.unknown()
    dtype = DataType.INDEX
    x = ir.Var("x", ir.ScalarType(dtype), span)
    zero = ir.ConstInt(0, dtype, span)
    condition = ir.Gt(x, zero, dtype, span)

    y = ir.Var("y", ir.ScalarType(dtype), span)
    c1 = ir.ConstInt(1, dtype, span)
    assign = ir.AssignStmt(y, c1, span)

    if_stmt = ir.IfStmt(condition, ir.ControlFlowBody([assign], [], span), ir.ControlFlowBody(span), [], span)
    result = if_stmt.as_python()

    assert "if" in result
    assert "x > 0" in result or "x>0" in result


def test_python_print_for_stmt_basic():
    """Test basic for loop printing."""
    span = ir.Span.unknown()
    # Loop var, bounds, and body expression are all index-typed and consistent.
    dtype = DataType.INDEX
    i = ir.Var("i", ir.ScalarType(dtype), span)
    start = ir.ConstInt(0, dtype, span)
    stop = ir.ConstInt(10, dtype, span)
    step = ir.ConstInt(1, dtype, span)

    x = ir.Var("x", ir.ScalarType(dtype), span)
    c2 = ir.ConstInt(2, dtype, span)
    mul = ir.Mul(i, c2, dtype, span)
    assign = ir.AssignStmt(x, mul, span)

    for_stmt = ir.ForStmt(i, start, stop, step, [], ir.ControlFlowBody([assign], [], span), [], span)
    result = for_stmt.as_python()

    assert "for" in result
    assert "for i in pl.range(10)" in result  # Concise: start=0, step=1 omitted
    assert "pl.INDEX" in result  # Type annotation in body assignment


def test_python_print_for_range_concise_forms():
    """Test concise pl.range() printing follows Python range() convention.

    - range(stop) when start==0 and step==1
    - range(start, stop) when step==1 but start!=0
    - range(start, stop, step) otherwise
    """
    span = ir.Span.unknown()
    dtype = DataType.INDEX
    i = ir.Var("i", ir.ScalarType(dtype), span)
    body = ir.SeqStmts([], span)

    # Case 1: start=0, step=1 → range(stop)
    for_stmt = ir.ForStmt(
        i,
        ir.ConstInt(0, dtype, span),
        ir.ConstInt(8, dtype, span),
        ir.ConstInt(1, dtype, span),
        [],
        ir.ControlFlowBody(body, [], span),
        [],
        span,
    )
    assert "pl.range(8)" in for_stmt.as_python()

    # Case 2: start!=0, step=1 → range(start, stop)
    for_stmt = ir.ForStmt(
        i,
        ir.ConstInt(2, dtype, span),
        ir.ConstInt(8, dtype, span),
        ir.ConstInt(1, dtype, span),
        [],
        ir.ControlFlowBody(body, [], span),
        [],
        span,
    )
    result = for_stmt.as_python()
    assert "pl.range(2, 8)" in result
    assert result.count(",") == 1  # Only one comma (no step)

    # Case 3: step!=1 → range(start, stop, step)
    for_stmt = ir.ForStmt(
        i,
        ir.ConstInt(0, dtype, span),
        ir.ConstInt(8, dtype, span),
        ir.ConstInt(2, dtype, span),
        [],
        ir.ControlFlowBody(body, [], span),
        [],
        span,
    )
    result = for_stmt.as_python()
    assert "pl.range(0, 8, 2)" in result

    # Case 4: start!=0, step!=1 → range(start, stop, step)
    for_stmt = ir.ForStmt(
        i,
        ir.ConstInt(3, dtype, span),
        ir.ConstInt(24, dtype, span),
        ir.ConstInt(3, dtype, span),
        [],
        ir.ControlFlowBody(body, [], span),
        [],
        span,
    )
    assert "pl.range(3, 24, 3)" in for_stmt.as_python()


def test_python_print_for_range_concise_with_var_bounds():
    """Test that concise range omission only applies to ConstInt, not Var expressions."""
    span = ir.Span.unknown()
    dtype = DataType.INDEX
    i = ir.Var("i", ir.ScalarType(dtype), span)
    body = ir.SeqStmts([], span)

    # When start is a Var and step is ConstInt(1), use pl.range(start, stop) (omit step only)
    n = ir.Var("n", ir.ScalarType(dtype), span)
    for_stmt = ir.ForStmt(
        i,
        n,
        ir.ConstInt(8, dtype, span),
        ir.ConstInt(1, dtype, span),
        [],
        ir.ControlFlowBody(body, [], span),
        [],
        span,
    )
    result = for_stmt.as_python()
    assert "pl.range(n, 8)" in result

    # When step is a Var (not ConstInt 1), all three args are printed
    s = ir.Var("s", ir.ScalarType(dtype), span)
    for_stmt = ir.ForStmt(
        i,
        ir.ConstInt(0, dtype, span),
        ir.ConstInt(8, dtype, span),
        s,
        [],
        ir.ControlFlowBody(body, [], span),
        [],
        span,
    )
    result = for_stmt.as_python()
    assert "pl.range(0, 8, s)" in result


def test_python_print_for_range_concise_unroll_and_parallel():
    """Test concise range applies to pl.unroll() and pl.parallel() too."""
    span = ir.Span.unknown()
    dtype = DataType.INDEX
    i = ir.Var("i", ir.ScalarType(dtype), span)
    body = ir.SeqStmts([], span)

    # Unroll with start=0, step=1 → pl.unroll(stop)
    for_stmt = ir.ForStmt(
        i,
        ir.ConstInt(0, dtype, span),
        ir.ConstInt(4, dtype, span),
        ir.ConstInt(1, dtype, span),
        [],
        ir.ControlFlowBody(body, [], span),
        [],
        span,
        kind=ir.ForKind.Unroll,
    )
    assert "pl.unroll(4)" in for_stmt.as_python()

    # Parallel with start=0, step=1 → pl.parallel(stop)
    for_stmt = ir.ForStmt(
        i,
        ir.ConstInt(0, dtype, span),
        ir.ConstInt(16, dtype, span),
        ir.ConstInt(1, dtype, span),
        [],
        ir.ControlFlowBody(body, [], span),
        [],
        span,
        kind=ir.ForKind.Parallel,
    )
    assert "pl.parallel(16)" in for_stmt.as_python()

    # Parallel with non-zero start → pl.parallel(start, stop)
    for_stmt = ir.ForStmt(
        i,
        ir.ConstInt(2, dtype, span),
        ir.ConstInt(16, dtype, span),
        ir.ConstInt(1, dtype, span),
        [],
        ir.ControlFlowBody(body, [], span),
        [],
        span,
        kind=ir.ForKind.Parallel,
    )
    assert "pl.parallel(2, 16)" in for_stmt.as_python()


def test_python_print_all_binary_operators():
    """Test all binary operators are printed correctly."""
    span = ir.Span.unknown()
    dtype = DataType.INT64
    a = ir.Var("a", ir.ScalarType(dtype), span)
    b = ir.Var("b", ir.ScalarType(dtype), span)

    # Arithmetic operators
    ops_and_symbols = [
        (ir.Add(a, b, dtype, span), "+"),
        (ir.Sub(a, b, dtype, span), "-"),
        (ir.Mul(a, b, dtype, span), "*"),
        (ir.FloorDiv(a, b, dtype, span), "//"),
        (ir.FloorMod(a, b, dtype, span), "%"),
        (ir.FloatDiv(a, b, dtype, span), "/"),
        (ir.Pow(a, b, dtype, span), "**"),
        # Comparison operators
        (ir.Eq(a, b, dtype, span), "=="),
        (ir.Ne(a, b, dtype, span), "!="),
        (ir.Lt(a, b, dtype, span), "<"),
        (ir.Le(a, b, dtype, span), "<="),
        (ir.Gt(a, b, dtype, span), ">"),
        (ir.Ge(a, b, dtype, span), ">="),
        # Logical operators
        (ir.And(a, b, dtype, span), "and"),
        (ir.Or(a, b, dtype, span), "or"),
        # Bitwise operators
        (ir.BitAnd(a, b, dtype, span), "&"),
        (ir.BitOr(a, b, dtype, span), "|"),
        (ir.BitXor(a, b, dtype, span), "^"),
        (ir.BitShiftLeft(a, b, dtype, span), "<<"),
        (ir.BitShiftRight(a, b, dtype, span), ">>"),
    ]

    for expr, symbol in ops_and_symbols:
        result = expr.as_python()
        assert symbol in result, f"Symbol {symbol} not found in {result}"


def test_python_print_all_unary_operators():
    """Test all unary operators are printed correctly."""
    span = ir.Span.unknown()
    dtype = DataType.INT64
    x = ir.Var("x", ir.ScalarType(dtype), span)

    # Negation
    neg = ir.Neg(x, dtype, span)
    result = neg.as_python()
    assert "-x" in result or "- x" in result

    # Bitwise not
    bitnot = ir.BitNot(x, dtype, span)
    result = bitnot.as_python()
    assert "~x" in result or "~ x" in result

    # Logical not
    not_expr = ir.Not(x, dtype, span)
    result = not_expr.as_python()
    assert "not" in result

    # Abs
    abs_expr = ir.Abs(x, dtype, span)
    result = abs_expr.as_python()
    assert "abs" in result


def test_python_print_min_max():
    """Test min/max function-style operators."""
    span = ir.Span.unknown()
    dtype = DataType.INT64
    a = ir.Var("a", ir.ScalarType(dtype), span)
    b = ir.Var("b", ir.ScalarType(dtype), span)

    min_expr = ir.Min(a, b, dtype, span)
    result = min_expr.as_python()
    assert "min(a, b)" in result or "min( a, b )" in result or "min(a,b)" in result

    max_expr = ir.Max(a, b, dtype, span)
    result = max_expr.as_python()
    assert "max(a, b)" in result or "max( a, b )" in result or "max(a,b)" in result


def test_python_print_call_expression():
    """Test function call expressions."""
    span = ir.Span.unknown()
    dtype = DataType.INT64
    a = ir.Var("a", ir.ScalarType(dtype), span)
    b = ir.Var("b", ir.ScalarType(dtype), span)

    op = ir.Op("my_op")
    call = ir.Call(op, [a, b], span)
    result = call.as_python()

    assert "my_op" in result
    assert "(" in result
    assert ")" in result


def test_python_print_op_with_attributes():
    """Test Op calls with attributes are printed as keyword arguments."""
    span = ir.Span.unknown()
    dtype = DataType.INT64
    a = ir.Var("a", ir.ScalarType(dtype), span)
    b = ir.Var("b", ir.ScalarType(dtype), span)

    op = ir.Op("tensor_add")
    # Note: We can't easily set attributes from Python bindings without proper support
    # This is a basic structure test
    call = ir.Call(op, [a, b], span)
    result = call.as_python()

    assert "tensor_add" in result
    assert "a" in result
    assert "b" in result


def test_python_print_control_flow_body():
    """Test printing a control-flow body with a yield operand."""
    span = ir.Span.unknown()
    dtype = DataType.INT64
    x = ir.Var("x", ir.ScalarType(dtype), span)
    y = ir.Var("y", ir.ScalarType(dtype), span)

    cond = ir.ConstBool(True, span)
    for values in ([], [x], [x, y]):
        body = ir.ControlFlowBody([], list(values), span)
        phis = [ir.Var(f"phi{i}", value.type, span) for i, value in enumerate(values)]
        text = ir.IfStmt(cond, body, body, phis, span).as_python()
        if values:
            assert "yield_(" in text
            for value in values:
                assert value.name_hint in text
        else:
            assert "pass" in text


def test_python_print_seq_stmts():
    """Test sequence of statements."""
    span = ir.Span.unknown()
    dtype = DataType.INT64
    x = ir.Var("x", ir.ScalarType(dtype), span)
    y = ir.Var("y", ir.ScalarType(dtype), span)
    z = ir.Var("z", ir.ScalarType(dtype), span)

    c1 = ir.ConstInt(1, dtype, span)
    c2 = ir.ConstInt(2, dtype, span)

    assign1 = ir.AssignStmt(x, c1, span)
    assign2 = ir.AssignStmt(y, c2, span)
    add = ir.Add(x, y, dtype, span)
    assign3 = ir.AssignStmt(z, add, span)

    seq = ir.SeqStmts([assign1, assign2, assign3], span)
    result = seq.as_python()

    # All assignments should be present
    assert "x:" in result
    assert "y:" in result
    assert "z:" in result


def test_python_print_tile_type():
    """Test tile type annotations."""
    span = ir.Span.unknown()
    dim1 = ir.ConstInt(16, DataType.INT32, span)
    dim2 = ir.ConstInt(16, DataType.INT32, span)
    tile_type = ir.TileType([dim1, dim2], DataType.FP16)
    t = ir.Var("t", tile_type, span)

    assign = ir.AssignStmt(t, t, span)
    result = assign.as_python()

    assert "t:" in result
    assert "pl.Tile[[pl.const(16, pl.INT32), pl.const(16, pl.INT32)], pl.FP16]" in result


def test_python_print_tile_type_prints_explicit_tile_memory_space():
    """TileType printing keeps memory space on the tile annotation."""
    span = ir.Span.unknown()
    dim1 = ir.ConstInt(16, DataType.INT32, span)
    dim2 = ir.ConstInt(16, DataType.INT32, span)
    memref = ir.MemRef(ir.MemorySpace.Vec, ir.ConstInt(0, DataType.INDEX, span), 512, 0)
    tile_type = ir.TileType([dim1, dim2], DataType.FP16, memref, None, ir.MemorySpace.Vec)

    result = ir.python_print_type(tile_type)

    assert 'pl.MemRef("mem_vec_0", pl.const(0, pl.INDEX), 512)' in result
    assert ", pl.Mem.Vec" in result


def _tile(shape, dtype, memory_space):
    span = ir.Span.unknown()
    dims = [ir.ConstInt(d, DataType.INT32, span) for d in shape]
    return ir.TileType(dims, dtype, None, None, memory_space)


def test_python_print_tile_type_explicit_layout_default_omits_implicit():
    """Default (concise) printing omits the implicit layout for an Acc tile.

    Regression guard for issue #2088: a canonical Acc tile stores its boxed view
    as ``nullopt``, so the concise form prints no TileView at all — which reads,
    misleadingly, as "defaults".
    """
    acc = _tile([128, 128], DataType.FP32, MemorySpace.Acc)

    result = python_print(acc)

    assert result == "pl.Tile[[pl.const(128, pl.INT32), pl.const(128, pl.INT32)], pl.FP32, pl.Mem.Acc]"
    assert "TileView" not in result


def test_python_print_tile_type_explicit_layout_resolves_acc():
    """explicit_layout resolves an Acc tile's implicit boxed view (issue #2088).

    ``Mem.Acc``'s implicit view is ``blayout=col_major, slayout=row_major,
    fractal=1024`` even though the canonical ``tile_view_`` is ``nullopt``. Under
    explicit_layout the dump must state that real layout, not omit it.
    """
    acc = _tile([128, 128], DataType.FP32, MemorySpace.Acc)

    result = python_print(acc, explicit_layout=True)

    assert result == (
        "pl.Tile[[pl.const(128, pl.INT32), pl.const(128, pl.INT32)], pl.FP32, pl.Mem.Acc, "
        "pl.TileView(blayout=pl.TileLayout.col_major, "
        "slayout=pl.TileLayout.row_major, fractal=1024)]"
    )


@pytest.mark.parametrize(
    ("memory_space", "expected_view"),
    [
        (MemorySpace.Acc, "blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=1024"),
        (MemorySpace.Mat, "blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512"),
        (MemorySpace.Right, "blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.col_major, fractal=512"),
        (MemorySpace.Vec, "blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.none_box, fractal=512"),
    ],
)
def test_python_print_tile_type_explicit_layout_per_memory_space(memory_space, expected_view):
    """Every memory space's resolved blayout/slayout/fractal is printed in full."""
    tile_type = _tile([128, 64], DataType.FP16, memory_space)

    result = python_print(tile_type, explicit_layout=True)

    assert f"pl.TileView({expected_view})" in result


def test_python_print_tile_type_explicit_layout_roundtrips_to_canonical():
    """The explicit boxed view canonicalizes back to the concise form.

    Guarantees an explicit-layout dump stays parseable and reparses to identical
    IR: reconstructing an Acc tile from the printed boxed view collapses the view
    back to ``nullopt`` (matches the implicit), so both print identically concise.
    """
    span = ir.Span.unknown()
    dims = [ir.ConstInt(128, DataType.INT32, span), ir.ConstInt(128, DataType.INT32, span)]
    boxed = ir.TileView(blayout=ir.TileLayout.col_major, slayout=ir.TileLayout.row_major, fractal=1024)
    reconstructed = ir.TileType(dims, DataType.FP32, None, boxed, MemorySpace.Acc)

    # The explicit view matched the implicit Acc view -> canonicalized to nullopt.
    assert reconstructed.tile_view is None
    assert (
        python_print(reconstructed)
        == "pl.Tile[[pl.const(128, pl.INT32), pl.const(128, pl.INT32)], pl.FP32, pl.Mem.Acc]"
    )


def test_python_print_distributed_tensor_preserves_window_reference():
    """Both default and explicit dumps retain a distributed tensor's window identity."""
    span = ir.Span.unknown()
    dims = [ir.ConstInt(128, DataType.INT32, span), ir.ConstInt(128, DataType.INT32, span)]
    base = ir.Var("wbuf", ir.PtrType(), span)
    window_buffer = ir.WindowBuffer(base, ir.ConstInt(4096, DataType.INT32, span), False, False, span)
    dt_plain = ir.DistributedTensorType(dims, DataType.FP16)
    dt_wb = ir.DistributedTensorType(dims, DataType.FP16, window_buffer)

    for explicit in (False, True):
        plain = python_print(dt_plain, explicit_layout=explicit)
        with_window = python_print(dt_wb, explicit_layout=explicit)
        assert 'pl._dump.window_ref("wbuf_window")' in with_window
        assert plain != with_window


def test_python_print_var_subclasses_reach_the_expression_printer():
    """Every Var subclass must print as an Expr, not as the unsupported sentinel.

    ``IRPythonPrinter::Print`` gates its expression arm on ``As<Expr>(node)``,
    which consults the ``KindTrait<Expr>::kinds`` array. A Var subclass carrying
    its own ``ObjectKind`` but missing from that array falls straight through to
    ``"<unsupported IRNode type>"`` even though the printer has a working
    ``VisitExpr_`` overload for it. That is exactly what happened to
    ``WindowBuffer``: the overload at ``python_printer.cpp`` printed the
    inherited name hint, but ``Print`` never reached it.
    """
    span = ir.Span.unknown()
    index_ty = ir.ScalarType(DataType.INDEX)
    unsupported = "<unsupported IRNode type>"

    nodes = {
        "Var": ir.Var("v", index_ty, span),
        "IterArg": ir.IterArg("acc", index_ty, ir.ConstInt(0, DataType.INDEX, span), span),
        "MemRef": ir.MemRef(ir.MemorySpace.Vec, ir.ConstInt(0, DataType.INDEX, span), 256, 0),
        "WindowBuffer": ir.WindowBuffer(
            ir.Var("wbuf", ir.PtrType(), span), ir.ConstInt(4096, DataType.INT32, span), span=span
        ),
    }
    for name, node in nodes.items():
        assert python_print(node, format=False) != unsupported, f"{name} did not reach the Expr printer"

    # WindowBuffer uses the same identity reference as distributed tensor types.
    assert python_print(nodes["WindowBuffer"], format=False) == 'pl._dump.window_ref("wbuf_window")'


def test_python_print_all_scalar_types():
    """Test all scalar type annotations."""
    span = ir.Span.unknown()

    type_map = [
        (DataType.INT8, "pl.INT8"),
        (DataType.INT16, "pl.INT16"),
        (DataType.INT32, "pl.INT32"),
        (DataType.INT64, "pl.INT64"),
        (DataType.UINT8, "pl.UINT8"),
        (DataType.UINT16, "pl.UINT16"),
        (DataType.UINT32, "pl.UINT32"),
        (DataType.UINT64, "pl.UINT64"),
        (DataType.FP16, "pl.FP16"),
        (DataType.FP32, "pl.FP32"),
        (DataType.BF16, "pl.BF16"),
    ]

    for dtype, expected_str in type_map:
        x = ir.Var("x", ir.ScalarType(dtype), span)
        c = ir.ConstInt(1, dtype, span)
        assign = ir.AssignStmt(x, c, span)
        result = assign.as_python()
        assert expected_str in result, f"Expected {expected_str} in output for {dtype}"


def test_python_print_complex_nested_function():
    """Test complex function with nested control flow."""
    span = ir.Span.unknown()
    dtype = DataType.INT64

    # Parameters
    n = ir.Var("n", ir.ScalarType(dtype), span)

    # Initialize sum
    sum_var = ir.Var("sum", ir.ScalarType(dtype), span)
    zero = ir.ConstInt(0, dtype, span)
    init_sum = ir.AssignStmt(sum_var, zero, span)

    # Loop variable
    i = ir.Var("i", ir.ScalarType(dtype), span)
    start = ir.ConstInt(0, dtype, span)
    step = ir.ConstInt(1, dtype, span)

    # Loop body: sum = sum + i
    sum_copy = ir.Var("sum", ir.ScalarType(dtype), span)
    add_expr = ir.Add(sum_copy, i, dtype, span)
    update_sum = ir.AssignStmt(sum_var, add_expr, span)

    # For loop
    for_stmt = ir.ForStmt(i, start, n, step, [], ir.ControlFlowBody([update_sum], [], span), [], span)

    # Yield sum

    # Function body
    body = ir.SeqStmts([init_sum, for_stmt, ir.ReturnStmt([sum_var], span)], span)
    func = ir.Function("loop_sum", [n], [ir.ScalarType(dtype)], body, span)

    result = func.as_python()

    # Verify structure
    assert "def loop_sum" in result
    assert "n:" in result
    assert "pl.INT64" in result
    assert "for" in result
    assert "range" in result
    assert "return" in result  # Functions use return, not yield


def test_python_print_program_with_multiple_functions():
    """Test program with multiple functions."""
    span = ir.Span.unknown()
    dtype = DataType.INT64

    # Function 1
    x1 = ir.Var("x", ir.ScalarType(dtype), span)
    y1 = ir.Var("y", ir.ScalarType(dtype), span)
    assign1 = ir.AssignStmt(y1, x1, span)
    func1 = ir.Function("func1", [x1], [ir.ScalarType(dtype)], assign1, span)

    # Function 2
    x2 = ir.Var("a", ir.ScalarType(dtype), span)
    y2 = ir.Var("b", ir.ScalarType(dtype), span)
    assign2 = ir.AssignStmt(y2, x2, span)
    func2 = ir.Function("func2", [x2], [ir.ScalarType(dtype)], assign2, span)

    program = ir.Program([func1, func2], "multi_func_program", span)
    result = program.as_python()

    # Check program structure with default "pl" prefix
    assert "# pypto.program: multi_func_program" in result
    assert "import pypto.language as pl" in result
    assert "def func1" in result
    assert "def func2" in result


def test_python_print_str_method():
    """Test that str() uses the Python printer."""
    span = ir.Span.unknown()
    dtype = DataType.INT64
    x = ir.Var("x", ir.ScalarType(dtype), span)
    c = ir.ConstInt(42, dtype, span)
    assign = ir.AssignStmt(x, c, span)

    # str() should use Python printer with default "pl" prefix
    str_result = str(assign)
    # Should include type annotation
    assert "pl.INT64" in str_result

    # as_python() should match str() output
    assert assign.as_python() == str_result


def test_python_print_free_function():
    """Test ir.python_print() free function works (backward compatibility)."""
    span = ir.Span.unknown()
    dtype = DataType.INT64
    x = ir.Var("x", ir.ScalarType(dtype), span)
    c = ir.ConstInt(42, dtype, span)
    assign = ir.AssignStmt(x, c, span)

    # Free function should produce same output as method
    assert ir.python_print(assign) == assign.as_python()
    assert ir.python_print(assign, "ir") == assign.as_python("ir")
    assert ir.python_print(assign, concise=True) == assign.as_python(concise=True)


def test_python_print_custom_prefix():
    """Test configurable prefix for type annotations."""
    span = ir.Span.unknown()
    dtype = DataType.INT64
    x = ir.Var("x", ir.ScalarType(dtype), span)
    c = ir.ConstInt(42, dtype, span)
    assign = ir.AssignStmt(x, c, span)

    # Test default prefix "pl"
    result_pi = assign.as_python()
    assert "pl.INT64" in result_pi

    # Test "ir" prefix
    result_ir = assign.as_python("ir")
    assert "ir.INT64" in result_ir

    # Test custom prefix
    result_custom = assign.as_python("myir")
    assert "myir.INT64" in result_custom

    # Test with program to check import statement
    func = ir.Function("test", [x], [ir.ScalarType(dtype)], assign, span)
    program = ir.Program([func], "test_prog", span)

    # Default "pl" should use "import pypto.language as pl"
    prog_pi = program.as_python()
    assert "import pypto.language as pl" in prog_pi
    assert "pl.INT64" in prog_pi

    # "language" prefix (non-default) should use "from pypto import language"
    prog_ir = program.as_python("language")
    assert "from pypto import language" in prog_ir
    assert "language.INT64" in prog_ir

    # Custom prefix should use "from pypto import language as <prefix>"
    prog_custom = program.as_python("custom")
    assert "from pypto import language as custom" in prog_custom
    assert "custom.INT64" in prog_custom


def test_python_print_tile_load_store():
    """Test printing of tile.load and tile.store operations with tuple arguments."""
    span = ir.Span.unknown()

    # Create tensor and tile types
    dim1 = ir.ConstInt(64, DataType.INT32, span)
    dim2 = ir.ConstInt(64, DataType.INT32, span)
    tensor_type = ir.TensorType([dim1, dim2], DataType.FP32)
    tile_type = ir.TileType([dim1, dim2], DataType.FP32)

    # Create variables
    input_tensor = ir.Var("input_tensor", tensor_type, span)
    output_tensor = ir.Var("output_tensor", tensor_type, span)
    tile = ir.Var("tile", tile_type, span)

    # Create offset and shape tuples (use INDEX dtype for bare printing)
    zero = ir.ConstInt(0, DataType.INDEX, span)
    size = ir.ConstInt(64, DataType.INDEX, span)
    offsets_tuple = ir.MakeTuple([zero, zero], span)
    shapes_tuple = ir.MakeTuple([size, size], span)

    # Test tile.load
    load_op = ir.Op("tile.load")
    load_call = ir.Call(load_op, [input_tensor, offsets_tuple, shapes_tuple], span)

    load_result = load_call.as_python()

    # Should contain operation name
    assert "pl.tile.load" in load_result
    # Should contain tensor name
    assert "input_tensor" in load_result
    # Should contain tuple representation of offsets
    assert "[0, 0]" in load_result
    # Should contain tuple representation of shapes
    assert "[64, 64]" in load_result

    # Test tile.store
    store_op = ir.Op("tile.store")
    store_call = ir.Call(store_op, [tile, offsets_tuple, output_tensor], span)

    store_result = store_call.as_python()

    # Should contain operation name
    assert "pl.tile.store" in store_result
    # Should contain tile name
    assert "tile" in store_result
    # Should contain tuple representation of offsets
    assert "[0, 0]" in store_result
    # Should contain output tensor
    assert "output_tensor" in store_result

    # Test with target_memory kwarg (using MemorySpace enum)
    # Correct signature: Call(op, args, kwargs, span)
    load_call_with_kwargs = ir.Call(
        load_op, [input_tensor, offsets_tuple, shapes_tuple], {"target_memory": MemorySpace.Vec}, span
    )

    load_kwargs_result = load_call_with_kwargs.as_python()

    assert "pl.tile.load" in load_kwargs_result
    assert "target_memory=pl.Mem.Vec" in load_kwargs_result


def test_python_print_typed_int_kwargs_use_enum_form():
    """Typed integer kwargs print as public enums, not raw integer payloads.

    The DSL signature is ``atomic: AtomicType``; storage is ``int`` (the DSL
    casts before stashing on kwargs_). The printer must restore the enum form
    so the printed source is type-correct for static checkers and round-trips
    through the parser (``pl.AtomicType`` is exposed in ``pypto.language``).
    """
    span = ir.Span.unknown()

    dim = ir.ConstInt(16, DataType.INT32, span)
    tensor_type = ir.TensorType([dim, dim], DataType.FP32)
    tile_type = ir.TileType([dim, dim], DataType.FP32)
    tile = ir.Var("tile", tile_type, span)
    out = ir.Var("out", tensor_type, span)
    zero = ir.ConstInt(0, DataType.INDEX, span)
    offsets_tuple = ir.MakeTuple([zero, zero], span)

    store_op = ir.Op("tile.store")

    # atomic=Add (1) — must print as pl.AtomicType.Add, not atomic=1.
    add_call = ir.Call(store_op, [tile, offsets_tuple, out], {"atomic": int(ir.AtomicType.Add)}, span)
    add_result = add_call.as_python()
    assert "atomic=pl.AtomicType.Add" in add_result
    assert "atomic=1" not in add_result

    # atomic=None_ (0) — same enum-form treatment for symmetry.
    none_call = ir.Call(store_op, [tile, offsets_tuple, out], {"atomic": int(ir.AtomicType.None_)}, span)
    none_result = none_call.as_python()
    assert "atomic=pl.AtomicType.None_" in none_result
    assert "atomic=0" not in none_result

    store_phase_call = ir.Call(
        store_op,
        [tile, offsets_tuple, out],
        {"st_phase": int(ir.STPhase.Final)},
        span,
    )
    store_phase_result = store_phase_call.as_python()
    assert "st_phase=pl.STPhase.Final" in store_phase_result
    assert "st_phase=3" not in store_phase_result

    gemv_op = ir.Op("tile.gemv")
    acc_phase_call = ir.Call(
        gemv_op,
        [tile, tile],
        {"acc_phase": int(ir.AccPhase.Partial)},
        span,
    )
    acc_phase_result = acc_phase_call.as_python()
    assert "acc_phase=pl.AccPhase.Partial" in acc_phase_result
    assert "acc_phase=2" not in acc_phase_result


def test_python_print_while_stmt_natural():
    """Test natural while loop printing (no iter_args)."""
    span = ir.Span.unknown()
    dtype = DataType.INDEX
    x = ir.Var("x", ir.ScalarType(dtype), span)
    ten = ir.ConstInt(10, dtype, span)
    condition = ir.Lt(x, ten, dtype, span)

    # Body: x = x + 1
    one = ir.ConstInt(1, dtype, span)
    add = ir.Add(x, one, dtype, span)
    assign = ir.AssignStmt(x, add, span)

    while_stmt = ir.WhileStmt(condition, [], ir.ControlFlowBody([assign], [], span), [], span)
    result = while_stmt.as_python()

    assert "while" in result
    assert "x < 10" in result or "x<10" in result
    # Should NOT have pl.while_() for natural syntax
    assert "pl.while_" not in result


def test_python_print_while_stmt_ssa_single_iter_arg():
    """Test SSA while loop printing with single iter_arg."""
    span = ir.Span.unknown()
    dtype = DataType.INT64

    # Create iter_arg
    init_val = ir.ConstInt(0, dtype, span)
    x_iter = ir.IterArg("x", ir.ScalarType(dtype), init_val, span)

    # Condition uses iter_arg
    ten = ir.ConstInt(10, dtype, span)
    condition = ir.Lt(x_iter, ten, dtype, span)

    # Body: yield x + 1
    one = ir.ConstInt(1, dtype, span)
    add = ir.Add(x_iter, one, dtype, span)
    body = ir.ControlFlowBody([], [add], span, span)

    # Return var
    x_final = ir.Var("x_final", ir.ScalarType(dtype), span)

    while_stmt = ir.WhileStmt(condition, [x_iter], body, [x_final], span)
    result = while_stmt.as_python()

    # Should use DSL syntax with pl.while_()
    assert "for" in result
    assert "pl.while_" in result
    assert "init_values" in result
    # Should have tuple unpacking for iter_arg
    assert "(x" in result or "( x" in result
    # Should have pl.cond() for condition
    assert "pl.cond(" in result


def test_python_print_while_stmt_ssa_multiple_iter_args():
    """Test SSA while loop printing with multiple iter_args."""
    span = ir.Span.unknown()
    dtype = DataType.INT64

    # Create iter_args
    init_x = ir.ConstInt(0, dtype, span)
    init_y = ir.ConstInt(1, dtype, span)
    x_iter = ir.IterArg("x", ir.ScalarType(dtype), init_x, span)
    y_iter = ir.IterArg("y", ir.ScalarType(dtype), init_y, span)

    # Condition
    ten = ir.ConstInt(10, dtype, span)
    condition = ir.Lt(x_iter, ten, dtype, span)

    # Body: yield x + 1, y * 2
    one = ir.ConstInt(1, dtype, span)
    two = ir.ConstInt(2, dtype, span)
    x_add = ir.Add(x_iter, one, dtype, span)
    y_mul = ir.Mul(y_iter, two, dtype, span)
    body = ir.ControlFlowBody([], [x_add, y_mul], span, span)

    # Return vars
    x_final = ir.Var("x_final", ir.ScalarType(dtype), span)
    y_final = ir.Var("y_final", ir.ScalarType(dtype), span)

    while_stmt = ir.WhileStmt(condition, [x_iter, y_iter], body, [x_final, y_final], span)
    result = while_stmt.as_python()

    # Should use DSL syntax
    assert "for" in result
    assert "pl.while_" in result
    assert "init_values" in result
    # Should have tuple unpacking for both iter_args (ruff may remove redundant parens)
    assert "x, y" in result
    # Should have pl.cond() for condition
    assert "pl.cond(" in result


def test_python_print_while_stmt_with_complex_condition():
    """Test while loop printing with complex condition."""
    span = ir.Span.unknown()
    dtype = DataType.INDEX

    init_x = ir.ConstInt(0, dtype, span)
    x_iter = ir.IterArg("x", ir.ScalarType(dtype), init_x, span)

    # Complex condition: (x < 10) and (x > 0)
    ten = ir.ConstInt(10, dtype, span)
    zero = ir.ConstInt(0, dtype, span)
    cond1 = ir.Lt(x_iter, ten, dtype, span)
    cond2 = ir.Gt(x_iter, zero, dtype, span)
    condition = ir.And(cond1, cond2, dtype, span)

    # Body
    one = ir.ConstInt(1, dtype, span)
    add = ir.Add(x_iter, one, dtype, span)
    body = ir.ControlFlowBody([], [add], span, span)

    x_final = ir.Var("x_final", ir.ScalarType(dtype), span)

    while_stmt = ir.WhileStmt(condition, [x_iter], body, [x_final], span)
    result = while_stmt.as_python()

    assert "pl.while_" in result
    # Condition should be in pl.cond() call
    assert "pl.cond(" in result
    assert "and" in result  # Logical and operator
    assert "x < 10" in result or "x<10" in result
    assert "x > 0" in result or "x>0" in result


def test_python_print_nested_while_loops():
    """Test printing nested while loops."""
    span = ir.Span.unknown()
    dtype = DataType.INT64

    # Inner while loop
    init_y = ir.ConstInt(0, dtype, span)
    y_iter = ir.IterArg("y", ir.ScalarType(dtype), init_y, span)
    three = ir.ConstInt(3, dtype, span)
    inner_condition = ir.Lt(y_iter, three, dtype, span)
    one = ir.ConstInt(1, dtype, span)
    y_add = ir.Add(y_iter, one, dtype, span)
    inner_yield = ir.ControlFlowBody([], [y_add], span, span)
    y_final = ir.Var("y_final", ir.ScalarType(dtype), span)
    inner_while = ir.WhileStmt(inner_condition, [y_iter], inner_yield, [y_final], span)

    # Outer while loop
    init_x = ir.ConstInt(0, dtype, span)
    x_iter = ir.IterArg("x", ir.ScalarType(dtype), init_x, span)
    ten = ir.ConstInt(10, dtype, span)
    outer_condition = ir.Lt(x_iter, ten, dtype, span)
    # Outer body contains inner while and yield
    x_add = ir.Add(x_iter, one, dtype, span)
    outer_body = ir.ControlFlowBody([inner_while], [x_add], span, span)
    x_final = ir.Var("x_final", ir.ScalarType(dtype), span)
    outer_while = ir.WhileStmt(outer_condition, [x_iter], outer_body, [x_final], span)

    result = outer_while.as_python()

    # Both while loops should be present
    assert result.count("pl.while_") >= 2
    assert result.count("init_values") >= 2
    # Both should have pl.cond()
    assert result.count("pl.cond(") >= 2


def test_python_print_program_preserves_function_type():
    """Test that program printer preserves FunctionType on @pl.function decorator.

    Regression test for issue #221: Program printer drops FunctionType when
    printing functions inside @pl.program.
    """
    span = ir.Span.unknown()
    dim = ir.ConstInt(64, DataType.INT32, span)
    tensor_type = ir.TensorType([dim, dim], DataType.FP32)

    x = ir.Var("x", tensor_type, span)
    yield_stmt = ir.ReturnStmt([x], span)

    # Create function with InCore type
    func = ir.Function("test_func", [x], [tensor_type], yield_stmt, span, type=ir.FunctionType.InCore)
    program = ir.Program([func], "test_program", span)

    result = program.as_python()

    # The program printer must include the type parameter on the decorator
    assert "@pl.function(type=pl.FunctionType.InCore" in result

    # Also verify standalone function printing still works
    standalone_result = func.as_python()
    assert "@pl.function(type=pl.FunctionType.InCore" in standalone_result


def test_python_print_program_opaque_function_type():
    """Test that Opaque FunctionType (default) does not add type parameter."""
    span = ir.Span.unknown()
    dtype = DataType.INT64
    x = ir.Var("x", ir.ScalarType(dtype), span)
    yield_stmt = ir.ReturnStmt([x], span)

    # Create function with default Opaque type
    func = ir.Function("test_func", [x], [ir.ScalarType(dtype)], yield_stmt, span)
    program = ir.Program([func], "test_program", span)

    result = program.as_python()

    # Should have bare @pl.function without type parameter
    assert "@pl.function\n" in result
    assert "FunctionType" not in result


def test_python_print_const_int_non_default_dtype():
    """Test ConstInt with non-default dtype prints as pl.const(value, dtype)."""
    span = ir.Span.unknown()
    c = ir.ConstInt(42, DataType.INT32, span)
    result = c.as_python()
    assert result == "pl.const(42, pl.INT32)"


def test_python_print_const_int_default_dtype():
    """Test ConstInt with default (INDEX) dtype prints as bare value."""
    span = ir.Span.unknown()
    c = ir.ConstInt(42, DataType.INDEX, span)
    result = c.as_python()
    assert result == "42"


def test_python_print_const_float_non_default_dtype():
    """Test ConstFloat with non-default dtype prints as pl.const(value, dtype)."""
    span = ir.Span.unknown()
    c = ir.ConstFloat(1.0, DataType.FP16, span)
    result = c.as_python()
    assert result == "pl.const(1.0, pl.FP16)"


def test_python_print_const_float_default_dtype():
    """Test ConstFloat with default (FP32) dtype prints as bare value."""
    span = ir.Span.unknown()
    c = ir.ConstFloat(1.0, DataType.FP32, span)
    result = c.as_python()
    assert result == "1.0"


def test_python_print_tensor_shape_dims_preserve_dtype():
    """Test that tensor shape dimensions retain their integer dtype."""
    span = ir.Span.unknown()
    # Use INT32 (non-default) dtype for shape dims
    dim1 = ir.ConstInt(64, DataType.INT32, span)
    dim2 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim1, dim2], DataType.FP32)

    result = ir.python_print_type(tensor_type)
    # Non-INDEX shape dimensions need explicit dtype annotations
    assert "pl.Tensor[[pl.const(64, pl.INT32), pl.const(128, pl.INT32)], pl.FP32]" == result


def test_python_print_tile_shape_dims_preserve_dtype():
    """Test that tile shape dimensions retain their integer dtype."""
    span = ir.Span.unknown()
    dim1 = ir.ConstInt(16, DataType.INT32, span)
    dim2 = ir.ConstInt(16, DataType.INT32, span)
    tile_type = ir.TileType([dim1, dim2], DataType.FP16)

    result = ir.python_print_type(tile_type)
    assert "pl.Tile[[pl.const(16, pl.INT32), pl.const(16, pl.INT32)], pl.FP16]" == result


def test_python_print_concise_assignment():
    """Test that concise mode omits type annotations on AssignStmt."""
    span = ir.Span.unknown()
    dtype = DataType.INDEX
    x = ir.Var("x", ir.ScalarType(dtype), span)
    c = ir.ConstInt(42, dtype, span)
    assign = ir.AssignStmt(x, c, span)

    result = assign.as_python(concise=True)
    # Should NOT have type annotation
    assert "INT64" not in result
    assert "x = " in result
    assert "42" in result


def test_python_print_concise_preserves_function_signature():
    """Test that concise mode preserves function parameter and return type annotations."""
    span = ir.Span.unknown()
    dtype = DataType.INT64
    x = ir.Var("x", ir.ScalarType(dtype), span)
    y = ir.Var("y", ir.ScalarType(dtype), span)

    add = ir.Add(x, y, dtype, span)
    z = ir.Var("z", ir.ScalarType(dtype), span)
    assign = ir.AssignStmt(z, add, span)
    body = ir.SeqStmts([assign, ir.ReturnStmt([z], span)], span)

    func = ir.Function("add_func", [x, y], [ir.ScalarType(dtype)], body, span)
    result = func.as_python(concise=True)

    # Function signature types MUST still be present
    assert "x: pl.Scalar[pl.INT64]" in result
    assert "y: pl.Scalar[pl.INT64]" in result
    assert "-> pl.Scalar[pl.INT64]" in result
    # Body assignment type MUST be omitted
    lines = result.split("\n")
    body_lines = [line for line in lines if "z" in line and "=" in line]
    assert len(body_lines) == 1
    assert "INT64" not in body_lines[0]


def test_python_print_concise_yield_assignment():
    """Test that concise mode omits type on single yield-var assignment."""
    span = ir.Span.unknown()
    dtype = DataType.INT64

    x_iter = ir.IterArg("x", ir.ScalarType(dtype), ir.ConstInt(0, dtype, span), span)
    ten = ir.ConstInt(10, dtype, span)
    condition = ir.Lt(x_iter, ten, dtype, span)
    one = ir.ConstInt(1, dtype, span)
    add = ir.Add(x_iter, one, dtype, span)
    body = ir.ControlFlowBody([], [add], span, span)

    x_final = ir.Var("x_final", ir.ScalarType(dtype), span)
    while_stmt = ir.WhileStmt(condition, [x_iter], body, [x_final], span)

    verbose_result = while_stmt.as_python()
    concise_result = while_stmt.as_python(concise=True)

    # Verbose should have type on yield assignment var
    assert "x_final: pl.Scalar[pl.INT64]" in verbose_result
    # Concise should NOT have type on yield assignment var
    assert "x_final: pl.Scalar[pl.INT64]" not in concise_result
    assert "x_final" in concise_result


def test_python_print_concise_preserves_const_dtype():
    """Test that concise mode does not affect explicit const dtype printing."""
    span = ir.Span.unknown()
    c = ir.ConstInt(42, DataType.INT32, span)

    verbose_result = c.as_python()
    concise_result = c.as_python(concise=True)

    # pl.const(42, pl.INT32) should be identical in both modes
    assert verbose_result == concise_result
    assert "pl.const(42, pl.INT32)" in concise_result


def test_python_print_default_is_verbose():
    """Test that default (no concise param) still prints type annotations."""
    span = ir.Span.unknown()
    dtype = DataType.INT64
    x = ir.Var("x", ir.ScalarType(dtype), span)
    c = ir.ConstInt(42, dtype, span)
    assign = ir.AssignStmt(x, c, span)

    result = assign.as_python()
    # Default should include type annotation
    assert "pl.INT64" in result
    assert "x:" in result or "x :" in result


def test_python_print_distinct_iter_args_same_name_hint_disambiguated():
    """Two sibling ForStmts whose iter_args share name_hint must print as distinct identifiers.

    Regression test for #1244: the printer used to emit `op->name_hint_` directly
    for IterArgs (and only registered defs in the rename map), so two distinct
    IterArg pointers with name_hint_="acc" collapsed to a single `acc` token in
    headers and bodies, hiding pointer-identity bugs in post-pass dumps.
    """
    span = ir.Span.unknown()
    dtype = DataType.INT64
    scalar_ty = ir.ScalarType(dtype)
    one = ir.ConstInt(1, dtype, span)
    n = ir.ConstInt(8, dtype, span)

    def make_loop(loop_name: str, rv_name: str) -> tuple[ir.IterArg, ir.ForStmt]:
        acc = ir.IterArg("acc", scalar_ty, ir.ConstInt(0, dtype, span), span)
        loop_var = ir.Var(loop_name, scalar_ty, span)
        rv = ir.Var(rv_name, scalar_ty, span)
        body = ir.ControlFlowBody([], [ir.Add(acc, one, dtype, span)], span, span)
        for_stmt = ir.ForStmt(
            loop_var,
            ir.ConstInt(0, dtype, span),
            n,
            ir.ConstInt(1, dtype, span),
            [acc],
            body,
            [rv],
            span,
        )
        return acc, for_stmt

    _, for_outer = make_loop("i", "acc_final_i")
    _, for_inner = make_loop("j", "acc_final_j")

    func_body = ir.SeqStmts([for_outer, for_inner], span)
    func = ir.Function("f", [], [], func_body, span)
    text = func.as_python()

    # Both header tuples must appear, and the second one must be suffix-disambiguated.
    assert "(acc,)" in text
    assert "(acc_1,)" in text
    assert text.count("(acc,)") == 1
    assert text.count("(acc_1,)") == 1


def test_python_print_distinct_iter_args_disambiguated_at_stmt_root():
    """Bare `seq.as_python()` (no enclosing Function) must still disambiguate
    distinct IterArg* sharing a name_hint.

    Regression for the gap CodeRabbit flagged on PR #1247: BuildVarRenameMap
    used to run only from VisitFunction, so standalone stmt printing hit an
    empty rename map and collapsed colliding pointers back together.
    """
    span = ir.Span.unknown()
    dtype = DataType.INT64
    scalar_ty = ir.ScalarType(dtype)
    one = ir.ConstInt(1, dtype, span)
    n = ir.ConstInt(8, dtype, span)

    def make_loop(loop_name: str, rv_name: str) -> ir.ForStmt:
        acc = ir.IterArg("acc", scalar_ty, ir.ConstInt(0, dtype, span), span)
        loop_var = ir.Var(loop_name, scalar_ty, span)
        rv = ir.Var(rv_name, scalar_ty, span)
        body = ir.ControlFlowBody([], [ir.Add(acc, one, dtype, span)], span, span)
        return ir.ForStmt(
            loop_var,
            ir.ConstInt(0, dtype, span),
            n,
            ir.ConstInt(1, dtype, span),
            [acc],
            body,
            [rv],
            span,
        )

    seq = ir.SeqStmts([make_loop("i", "rv_a"), make_loop("j", "rv_b")], span)
    text = seq.as_python()

    assert "(acc,)" in text
    assert "(acc_1,)" in text


def test_python_print_dangling_iter_arg_use_disambiguated():
    """A body that references an IterArg pointer not present in any enclosing
    iter_args_ field must still print as a unique identifier — never collapsed
    onto an unrelated in-scope IterArg sharing the same name_hint.

    Mirrors the malformed-IR symptom from #1243 that motivated #1244: a
    transform drops pointer identity and the printed dump masks the divergence.
    """
    span = ir.Span.unknown()
    dtype = DataType.INT64
    scalar_ty = ir.ScalarType(dtype)
    one = ir.ConstInt(1, dtype, span)

    in_scope_acc = ir.IterArg("acc", scalar_ty, ir.ConstInt(0, dtype, span), span)
    stale_acc = ir.IterArg("acc", scalar_ty, ir.ConstInt(0, dtype, span), span)
    assert stale_acc is not in_scope_acc

    # Body uses `stale_acc`, but only `in_scope_acc` is in iter_args_ — a
    # pointer-identity bug surfaced as a dangling use.
    loop_var = ir.Var("i", scalar_ty, span)
    rv = ir.Var("acc_final", scalar_ty, span)
    body = ir.ControlFlowBody([], [ir.Add(stale_acc, one, dtype, span)], span, span)
    for_stmt = ir.ForStmt(
        loop_var,
        ir.ConstInt(0, dtype, span),
        ir.ConstInt(8, dtype, span),
        ir.ConstInt(1, dtype, span),
        [in_scope_acc],
        body,
        [rv],
        span,
    )
    func = ir.Function("f", [], [], for_stmt, span)
    text = func.as_python()

    # The in-scope iter_arg keeps "acc"; the dangling use must take a suffix
    # so the two distinct pointers are visibly different in the dump.
    assert "(acc,)" in text
    assert "acc_1" in text


def test_python_print_free_variable_marked():
    """A function body use that is neither a parameter nor a body-local
    definition is a free variable — malformed IR — and must print with a
    visible ``__FREE_VAR`` marker so the dump is unmistakably invalid.

    A well-formed function is a closed scope; a transform that leaks another
    function's Var across the function boundary (issue #1462) otherwise
    produces a dump that reuses an ordinary-looking name and reads as valid.
    """
    span = ir.Span.unknown()
    scalar_ty = ir.ScalarType(DataType.INT64)
    one = ir.ConstInt(1, DataType.INT64, span)

    a = ir.Var("a", scalar_ty, span)
    # Distinct pointer, same name_hint as the parameter — neither a param nor
    # a body definition, so it is a free variable.
    leaked = ir.Var("a", scalar_ty, span)
    assert leaked is not a
    local = ir.Var("local", scalar_ty, span)
    body = ir.SeqStmts(
        [
            ir.AssignStmt(local, ir.Add(a, one, DataType.INT64, span), span),
            ir.ReturnStmt([ir.Add(local, leaked, DataType.INT64, span)], span),
        ],
        span,
    )
    func = ir.Function("f", [a], [scalar_ty], body, span)
    text = func.as_python()

    # The parameter keeps "a"; the leaked use is both suffix-disambiguated
    # (distinct pointer) and flagged as free.
    assert "a_1__FREE_VAR" in text
    # The well-formed parameter and local must not be marked.
    assert "a__FREE_VAR" not in text
    assert "local__FREE_VAR" not in text


def test_python_print_free_variable_not_marked_for_bare_stmt():
    """Bare-stmt roots (``stmt.as_python()``) must NOT get the free-variable
    marker: a statement fragment is not a closed scope, so it legitimately
    references vars supplied by its absent surrounding context.
    """
    span = ir.Span.unknown()
    scalar_ty = ir.ScalarType(DataType.INT64)
    one = ir.ConstInt(1, DataType.INT64, span)

    outer = ir.Var("outer", scalar_ty, span)
    local = ir.Var("local", scalar_ty, span)
    stmt = ir.AssignStmt(local, ir.Add(outer, one, DataType.INT64, span), span)
    text = stmt.as_python()

    assert "outer" in text
    assert "__FREE_VAR" not in text


def test_int64_const_roundtrips_in_expression_context():
    """ConstInt(INT64) prints explicit ``pl.const(...)`` and survives print -> reparse.

    Regression: INT64 and INDEX both printed as bare integers, collapsing two
    distinct types into identical text; the parser always reconstructed INDEX,
    so a typed INT64 literal failed to round-trip (e.g. as a ``tensor.write``
    value into an INT64 tensor, where the op deducer requires an exact dtype
    match).
    """
    src = textwrap.dedent("""\
        @pl.function
        def main(out: pl.Tensor[[8], pl.INT64]):
            for i in pl.range(0, 8):
                pl.tensor.write(out, [i], pl.const(0, pl.INT64))
    """)
    func = pl.parse(src)

    printed = python_print(func, format=False)
    # INT64 literal must carry an explicit dtype, not print as a bare `0`.
    assert "pl.const(0, pl.INT64)" in printed
    # Reparse must not raise the tensor.write dtype-mismatch CHECK, and
    # printing must be a fixed point.
    reparsed = pl.parse(printed)
    assert python_print(reparsed, format=False) == printed


def _make_program_with_shape_dim(dim: ir.Expr) -> ir.Program:
    """Build a one-load program whose tile shape carries ``dim`` as dim 0."""
    span = ir.Span.unknown()
    c64 = ir.ConstInt(64, DataType.INT64, span)
    input_x = ir.Var("input_x", ir.TensorType([64, 64], DataType.FP32), span)
    output_x = ir.Var("output_x", ir.TensorType([64, 64], DataType.FP32), span)
    load = tile.load(input_x, offsets=[0, 0], shapes=[dim, c64])
    tile_a = ir.Var("tile_a", load.type, span)
    store_a = ir.Var("store_a", ir.TensorType([64, 64], DataType.FP32), span)
    body = ir.SeqStmts(
        [
            ir.AssignStmt(tile_a, load, span),
            ir.AssignStmt(store_a, tile.store(tile_a, offsets=[0, 0], output_tensor=output_x), span),
            ir.ReturnStmt(span),
        ],
        span,
    )
    func = ir.Function("main", [input_x, output_x], [], body, span, ir.FunctionType.InCore)
    return ir.Program([func], "composite_dim_roundtrip", span)


@pytest.mark.parametrize(
    "dim_factory",
    [
        pytest.param(lambda m, sp: m, id="bare_var"),
        pytest.param(
            lambda m, sp: ir.Add(m, ir.ConstInt(0, DataType.INDEX, sp), DataType.INDEX, sp),
            id="var_plus_const",
        ),
        pytest.param(
            lambda m, sp: ir.Mul(m, ir.ConstInt(2, DataType.INDEX, sp), DataType.INDEX, sp),
            id="var_times_const",
        ),
        pytest.param(
            lambda m, sp: ir.FloorDiv(m, ir.ConstInt(4, DataType.INDEX, sp), DataType.INDEX, sp),
            id="var_floordiv_const",
        ),
        pytest.param(
            lambda m, sp: ir.Add(
                m, ir.Mul(m, ir.ConstInt(2, DataType.INDEX, sp), DataType.INDEX, sp), DataType.INDEX, sp
            ),
            id="nested_composite",
        ),
        pytest.param(
            lambda m, sp: ir.Add(
                ir.ConstInt(32, DataType.INDEX, sp), ir.ConstInt(32, DataType.INDEX, sp), DataType.INDEX, sp
            ),
            id="const_index_composite",
        ),
        pytest.param(
            lambda m, sp: ir.Add(
                ir.ConstInt(32, DataType.INT64, sp), ir.ConstInt(32, DataType.INT64, sp), DataType.INT64, sp
            ),
            id="const_int64_composite",
        ),
    ],
)
def test_composite_shape_dim_roundtrips(dim_factory):
    """Composite (non-constant, non-Name) shape dims survive print -> reparse verbatim.

    Regression: the parser either rejected composites over symbolic vars
    ("Shape dimension must be int literal, variable, or evaluable expression")
    or constant-folded composites over constants (``Add(32, 32)`` reparsed as
    ``64``). Folding is the Simplify pass's job — print -> parse must be the
    identity on the IR.
    """
    span = ir.Span.unknown()
    m = ir.Var("m", ir.ScalarType(DataType.INDEX), span)
    prog = _make_program_with_shape_dim(dim_factory(m, span))
    printed = python_print(prog, format=False)
    reparsed = pl.parse(printed)
    ir.assert_structural_equal(prog, reparsed, enable_auto_mapping=True)
    # Printing must also be a fixed point.
    assert python_print(reparsed, format=False) == printed


@pytest.mark.parametrize("nested", [False, True])
def test_unallocated_tensor_dim_binding_roundtrips(nested):
    """Inlining may retain a dim call that the authoring parser normally folds."""
    span = ir.Span.unknown()
    extent = ir.Var("T", ir.ScalarType(DataType.INDEX), span)
    x = ir.Var("x", ir.TensorType([extent, ir.ConstInt(32, DataType.INDEX, span)], DataType.FP32), span)
    size = ir.Var("size", ir.ScalarType(DataType.INDEX), span)
    dim = ir.Call(
        ir.get_op("tensor.dim"),
        [x, ir.ConstInt(0, DataType.INDEX, span)],
        {},
        {},
        size.type,
        span,
    )
    value = ir.Add(dim, ir.ConstInt(1, DataType.INDEX, span), DataType.INDEX, span) if nested else dim
    function = ir.Function(
        "main",
        [x],
        [size.type],
        ir.SeqStmts([ir.AssignStmt(size, value, span), ir.ReturnStmt([size], span)], span),
        span,
        ir.FunctionType.Orchestration,
    )
    original = ir.Program([function], "DimBinding", span)
    restored = pl.parse(python_print(original, format=False))
    ir.assert_structural_equal(original, restored)
    assert ir.structural_hash(original) == ir.structural_hash(restored)


@pytest.mark.parametrize("prefix", ["pl", "custom"])
@pytest.mark.parametrize("dtype", [DataType.INDEX, DataType.INT64])
@pytest.mark.parametrize("composite", [False, True])
@pytest.mark.parametrize("shape_position", ["parameter", "local"])
def test_recorded_call_shape_dim_roundtrips(prefix, dtype, composite, shape_position):
    """Storage operands select recorded calls even inside shape annotations."""
    span = ir.Span.unknown()
    storage = ir.MemRef("storage", 0, 1024, span)
    x = ir.Var("x", ir.TensorType([8, 32], DataType.FP32, storage), span)
    # INT64 deliberately differs from tensor.dim's inferred INDEX type: a
    # recorded call must keep its saved type and metadata, without inference.
    dim_call = ir.Call(
        ir.get_op("tensor.dim"),
        [x, ir.ConstInt(0, DataType.INDEX, span)],
        {},
        {"saved": True},
        ir.ScalarType(dtype),
        span,
    )
    dim = ir.Mul(dim_call, ir.ConstInt(2, dtype, span), dtype, span) if composite else dim_call
    trailing = ir.ConstInt(16 if composite else 32, DataType.INDEX, span)
    result_type = ir.TensorType([dim, trailing], DataType.FP32, storage)
    y = ir.Var("y", result_type, span)
    params = [x, y] if shape_position == "parameter" else [x]
    stmts: list[ir.Stmt] = []
    if shape_position == "local":
        reshape = ir.Call(
            ir.get_op("tensor.reshape"),
            [x, ir.MakeTuple([dim, trailing], span)],
            {},
            {},
            result_type,
            span,
        )
        stmts.append(ir.AssignStmt(y, reshape, span))
    stmts.append(ir.ReturnStmt([y], span))
    body = ir.SeqStmts(stmts, span) if len(stmts) > 1 else stmts[0]
    func = ir.Function("main", params, [result_type], body, span, ir.FunctionType.InCore)
    program = ir.Program([func], "RecordedShapeDim", span)

    canonical = python_print(program, format=False)
    # Exercise the marker's configurable prefix independently of decorator
    # syntax, whose function-type enum uses the canonical pl qualifier.
    printed = canonical.replace("pl._dump.call(", f"{prefix}._dump.call(")
    if prefix != "pl":
        printed = f"import pypto.language as {prefix}\n{printed}"
    assert f'{prefix}._dump.call("tensor.dim"' in printed
    reparsed = pl.parse(printed)
    assert isinstance(reparsed, ir.Program)
    ir.verify_structural_bindings(reparsed)
    ir.assert_structural_equal(program, reparsed)
    assert ir.structural_hash(program) == ir.structural_hash(reparsed)
    assert python_print(reparsed, format=False) == canonical

    restored_func = next(iter(reparsed.functions.values()))
    restored_type = restored_func.return_types[0]
    assert isinstance(restored_type, ir.TensorType)
    restored_dim = restored_type.shape[0]
    if composite:
        assert isinstance(restored_dim, ir.Mul)
        assert isinstance(restored_dim.right, ir.ConstInt)
        assert restored_dim.right.value == 2
        assert restored_dim.right.dtype == dtype
        restored_dim = restored_dim.left
    assert isinstance(restored_dim, ir.Call)
    assert restored_dim.op.name == ir.get_op("tensor.dim").name
    assert isinstance(restored_dim.type, ir.ScalarType)
    assert restored_dim.type.dtype == dtype
    assert restored_dim.args[0] is restored_func.params[0]
    assert restored_dim.attrs == {"saved": True}
    source_type = restored_func.params[0].type
    assert isinstance(source_type, ir.TensorType)
    assert source_type.memref is not None
    assert restored_type.memref is not None
    assert restored_type.memref.base_ is source_type.memref.base_


@pytest.mark.parametrize("operand_scope", ["parameter", "local"])
@pytest.mark.parametrize("composite", [False, True])
def test_recorded_shape_call_preserves_renamed_operand(operand_scope, composite):
    """A shape call must keep the second x binding after name disambiguation."""
    span = ir.Span.unknown()
    storage = ir.MemRef("storage", 0, 1024, span)
    first = ir.Var("x", ir.TensorType([8, 32], DataType.FP32, storage), span)
    operand = ir.Var("x", ir.TensorType([16, 16], DataType.FP32, storage), span)
    params = [first]
    stmts: list[ir.Stmt] = []
    if operand_scope == "parameter":
        params.append(operand)
    else:
        shape = ir.MakeTuple([ir.ConstInt(16, DataType.INDEX, span)] * 2, span)
        value = ir.Call(ir.get_op("tensor.reshape"), [first, shape], {}, {}, operand.type, span)
        stmts.append(ir.AssignStmt(operand, value, span))
    dim = ir.Call(
        ir.get_op("tensor.dim"),
        [operand, ir.ConstInt(0, DataType.INDEX, span)],
        {},
        {},
        ir.ScalarType(DataType.INDEX),
        span,
    )
    shape_dim = ir.Mul(dim, ir.ConstInt(2, DataType.INDEX, span), DataType.INDEX, span) if composite else dim
    trailing = ir.ConstInt(8 if composite else 16, DataType.INDEX, span)
    result_type = ir.TensorType([shape_dim, trailing], DataType.FP32, storage)
    result = ir.Var("result", result_type, span)
    if operand_scope == "parameter":
        params.append(result)
    else:
        shape = ir.MakeTuple([shape_dim, trailing], span)
        value = ir.Call(ir.get_op("tensor.reshape"), [operand, shape], {}, {}, result_type, span)
        stmts.append(ir.AssignStmt(result, value, span))
    stmts.append(ir.ReturnStmt([result], span))
    body = ir.SeqStmts(stmts, span) if len(stmts) > 1 else stmts[0]
    func = ir.Function("main", params, [], body, span, ir.FunctionType.InCore)
    program = ir.Program([func], "RenamedShapeOperand", span)
    ir.verify_structural_bindings(program)

    printed = python_print(program, format=False)
    reparsed = pl.parse(printed)
    assert isinstance(reparsed, ir.Program)
    restored = next(iter(reparsed.functions.values()))
    if operand_scope == "parameter":
        restored_operand = restored.params[1]
        restored_result = restored.params[2]
    else:
        assert isinstance(restored.body, ir.SeqStmts)
        assignments = [stmt for stmt in restored.body.stmts if isinstance(stmt, ir.AssignStmt)]
        restored_operand, restored_result = (stmt.var for stmt in assignments)
    restored_type = restored_result.type
    assert isinstance(restored_type, ir.TensorType)
    restored_dim = restored_type.shape[0]
    if composite:
        assert isinstance(restored_dim, ir.Mul)
        restored_dim = restored_dim.left
    assert isinstance(restored_dim, ir.Call)
    # Both bindings are in scope: checking only parse success or scope validity
    # misses a call silently rebound to the first x (extent 8 instead of 16).
    assert restored_dim.args[0] is restored_operand
    assert restored_dim.args[0] is not restored.params[0]
    ir.verify_structural_bindings(reparsed)
    ir.assert_structural_equal(program, reparsed)
    assert ir.structural_hash(program) == ir.structural_hash(reparsed)
    assert python_print(reparsed, format=False) == printed


def test_pure_const_composite_prints_typed_leaves():
    """A pure-ConstInt composite prints ``pl.const`` leaves (never bare ``32 + 32``),
    so reparse rebuilds the tree instead of Python-eval folding it to one int."""
    span = ir.Span.unknown()
    c32 = ir.ConstInt(32, DataType.INDEX, span)
    dim = ir.Add(c32, c32, DataType.INDEX, span)
    printed = python_print(_make_program_with_shape_dim(dim), format=False)
    assert "pl.const(32, pl.INDEX) + pl.const(32, pl.INDEX)" in printed
    assert "32 + 32" not in printed


def test_generic_attr_in_attrs_dict_roundtrips():
    """A non-bespoke attrs key (``arg_direction_overrides``) written directly in
    DSL source survives print -> reparse via the generic attr codec.

    Regression for the printer silently dropping ``arg_direction_overrides`` on
    post-outline Calls: the printer now renders every non-sugar attr generically
    (``PrintAttrValue``) and the parser recovers any key (``_parse_attr_value``),
    so the round-trip preserves the attr instead of losing it.
    """

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            a: pl.Tensor[[16, 16], pl.FP32],
            b: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            return b

        @pl.function(type=pl.FunctionType.Orchestration)
        def orch(
            self,
            a: pl.Tensor[[16, 16], pl.FP32],
            b: pl.Tensor[[16, 16], pl.FP32],
        ):
            _r: pl.Tensor[[16, 16], pl.FP32] = self.kernel(
                a,
                b,
                attrs={
                    "arg_directions": [pl.adir.input, pl.adir.output_existing],
                    "arg_direction_overrides": [1],
                },
            )

    printed = python_print(Prog)
    assert "arg_direction_overrides" in printed, printed
    reparsed = pl.parse_program(printed)
    ir.assert_structural_equal(Prog, reparsed)

    # The generic attr actually survived as a typed value on the reparsed call.
    orch = reparsed.get_function("orch")
    assert orch is not None
    body = orch.body
    stmts = list(body.stmts) if isinstance(body, ir.SeqStmts) else [body]
    call = None
    for s in stmts:
        value = getattr(s, "value", None)
        if isinstance(value, ir.Call) and isinstance(value.op, ir.GlobalVar):
            call = value
            break
    assert call is not None
    assert call.attrs["arg_direction_overrides"] == [1]


def test_generic_empty_vector_attr_roundtrips():
    """An empty generic vector attr (`arg_direction_overrides=[]`) round-trips.

    The printer renders it as `[]`; the parser returns `[]` and the binding
    types it by key (vector<int32_t>). Rejecting `[]` would break the round-trip
    of a printed empty vector attr.
    """

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            x: pl.Tensor[[16, 16], pl.FP32],
            b: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            return b

        @pl.function(type=pl.FunctionType.Orchestration)
        def orch(
            self,
            a: pl.Tensor[[16, 16], pl.FP32],
            b: pl.Tensor[[16, 16], pl.FP32],
        ):
            _r: pl.Tensor[[16, 16], pl.FP32] = self.kernel(a, b, attrs={"arg_direction_overrides": []})

    reparsed = pl.parse_program(python_print(Prog))
    ir.assert_structural_equal(Prog, reparsed)


def test_attrs_structural_equality_is_order_insensitive():
    """``structural_equal`` treats a Call's attrs as a key->value map: the same
    keys in a different order compare equal (map-based, not positional).
    """

    def _prog(order):
        src = textwrap.dedent(f"""\
            @pl.program
            class Prog:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(self, a: pl.Tensor[[16, 16], pl.FP32],
                           b: pl.Out[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
                    return b

                @pl.function(type=pl.FunctionType.Orchestration)
                def orch(self, a: pl.Tensor[[16, 16], pl.FP32],
                         b: pl.Tensor[[16, 16], pl.FP32]) -> pl.Tensor[[16, 16], pl.FP32]:
                    r: pl.Tensor[[16, 16], pl.FP32] = self.kernel(a, b, attrs={{{order}}})
                    return r
        """)
        return pl.parse_program(src)

    dirs = '"arg_directions": [pl.adir.input, pl.adir.output_existing]'
    overrides = '"arg_direction_overrides": [1]'
    prog_ab = _prog(f"{dirs}, {overrides}")
    prog_ba = _prog(f"{overrides}, {dirs}")
    # Same attrs, different key order -> structurally equal under map-based compare.
    ir.assert_structural_equal(prog_ab, prog_ba)
    # And the hash must agree (equal nodes must hash equal): structural_hash folds
    # attrs commutatively, so key order does not change the hash.
    assert ir.structural_hash(prog_ab) == ir.structural_hash(prog_ba)


def test_reinterpret_view_public_api_print_parse_roundtrip():
    """Top-level tensor/tile calls round-trip with auto/explicit shapes.

    The IR stores ``shape`` positionally and ``dtype`` as a kwarg, so this also
    guards the printer's public argument ordering. The pipeline attr case
    ensures the specialized printer does not bypass generic attr serialization.
    """
    source = textwrap.dedent("""\
        @pl.program
        class ReinterpretViews:
            @pl.function(type=pl.FunctionType.InCore)
            def tensor_auto(
                self, data: pl.Tensor[[8, 16], pl.FP32]
            ) -> pl.Tensor[[8, 32], pl.INT16]:
                return pl.reinterpret_view(data, pl.INT16)

            @pl.function(type=pl.FunctionType.InCore)
            def tensor_explicit(
                self, data: pl.Tensor[[8, 16], pl.FP32]
            ) -> pl.Tensor[[4, 64], pl.INT16]:
                return pl.reinterpret_view(data, pl.INT16, shape=[4, 64])

            @pl.function(type=pl.FunctionType.InCore)
            def tile_auto(
                self, data: pl.Tile[[8, 16], pl.FP32]
            ) -> pl.Tile[[8, 32], pl.INT16]:
                return pl.reinterpret_view(data, pl.INT16)

            @pl.function(type=pl.FunctionType.InCore)
            def tile_explicit(
                self, data: pl.Tile[[8, 16], pl.FP32]
            ) -> pl.Tile[[4, 64], pl.INT16]:
                return pl.reinterpret_view(
                    data,
                    pl.INT16,
                    shape=[4, 64],
                    attrs={"pipeline_membership": "0:1"},
                )
    """)

    program = pl.parse_program(source)
    printed = python_print(program, format=False)

    assert printed.count("reinterpret_view") == 4
    assert "pl.tensor.reinterpret_view(data, dtype=pl.INT16)" in printed
    assert "pl.tensor.reinterpret_view(data, dtype=pl.INT16, shape=[4, 64])" in printed
    assert "pl.tile.reinterpret_view(data, dtype=pl.INT16)" in printed
    assert 'attrs={"pipeline_membership": "0:1"}' in printed

    reparsed = pl.parse_program(printed)
    ir.assert_structural_equal(program, reparsed)
    assert python_print(reparsed, format=False) == printed


def test_sort32_mrgsort_workspace_print_parse_roundtrip():
    """Keep scratch tiles distinct from the scalar and window operands."""

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            values: pl.Tensor[[1, 32], pl.FP32],
            indices: pl.Tensor[[1, 32], pl.UINT32],
            output: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
        ) -> pl.Tensor[[1, 128], pl.FP32]:
            v = pl.load(values, [0, 0], [1, 32])
            i = pl.load(indices, [0, 0], [1, 32])
            scratch = pl.tile.create([1, 32], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            left = pl.tile.sort32(v, i, tmp=scratch)
            right = pl.tile.sort32(v, i)
            workspace = pl.tile.create([1, 128], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            merged = pl.tile.mrgsort(left, right, tmp=workspace)
            return pl.store(merged, [0, 0], output)

    printed = python_print(Program, format=False)
    assert "pl.tile.sort32(v, i, tmp=scratch)" in printed
    assert "pl.tile.sort32(v, i)" in printed
    assert "pl.tile.mrgsort_format2(left, right, workspace" in printed
    ir.assert_structural_equal(Program, pl.parse_program(printed))


def test_sort32_mrgsort_print_parse_roundtrip():
    """Preserve aliasing, runtime controls and disabled channels in printed Tile calls."""

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            values: pl.Tensor[[1, 256], pl.FP32],
            indices: pl.Tensor[[1, 256], pl.UINT32],
            groups: pl.Scalar[pl.INDEX],
            length: pl.Scalar[pl.INDEX],
            start: pl.Scalar[pl.INDEX],
            output: pl.Out[pl.Tensor[[1, 512], pl.FP32]],
        ) -> pl.Tensor[[1, 512], pl.FP32]:
            v = pl.load(values, [0, 0], [1, 256])
            i = pl.load(indices, [0, 0], [1, 256])
            pairs = pl.tile.sort32(v, i, repeat_times=8)
            runs = pl.tile.mrgsort(
                pairs,
                pairs,
                pairs,
                pairs,
                lengths=(32, 32, 32, 32),
                offsets=(0, 64, 128, 192),
                out_cols=512,
                repeat_times=groups,
            )
            merged = pl.tile.mrgsort(
                runs,
                runs,
                runs,
                runs,
                lengths=(length, 128, 0, 0),
                offsets=(0, start, 0, 0),
                out_cols=512,
                exhausted=True,
            )
            return pl.store(merged, [0, 0], output)

    printed = python_print(Program, format=False)
    assert "pl.tile.sort32(v, i, repeat_times=8)" in printed
    assert "pl.tile.mrgsort(pairs, pairs, pairs, pairs, lengths=[32, 32, 32, 32]" in printed
    assert "offsets=[0, 64, 128, 192], repeat_times=groups" in printed
    assert "out_cols=512" in printed
    assert "lengths=[length, 128, 0, 0], offsets=[0, start, 0, 0]" in printed
    assert "exhausted=True" in printed
    ir.assert_structural_equal(Program, pl.parse_program(printed))


def test_acc_init_cond_print_parse_roundtrip():
    """The accumulate ops' predicate must print in the form its DSL signature takes.

    The IR stores ``init_cond`` as the 4th positional operand, but two DSL
    signatures already spend positional slot 4 on something else, so for those
    the printer must emit it as a keyword argument:

    - ``tensor.matmul_acc(acc, lhs, rhs, a_trans, b_trans, init_cond)`` --
      ``a_trans`` owns the slot. Printed positionally the predicate re-parses as
      a transpose flag, then collides with the printed ``a_trans=`` kwarg.
    - ``tile.gemv_acc(acc, lhs, rhs, acc_phase, *, init_cond)`` -- ``acc_phase``
      owns the slot, and is likewise also printed as a kwarg.

    ``tile.matmul_acc`` takes the predicate positionally and must keep printing
    it that way.
    """
    source = textwrap.dedent("""\
        @pl.program
        class PredicatedSplitK:
            @pl.function(type=pl.FunctionType.InCore)
            def tensor_acc(
                self,
                acc: pl.Tensor[[64, 64], pl.FP32],
                lhs: pl.Tensor[[64, 32], pl.FP16],
                rhs: pl.Tensor[[32, 64], pl.FP16],
                k0: pl.Scalar[pl.INDEX],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                return pl.tensor.matmul_acc(acc, lhs, rhs, init_cond=k0 == 0)

            @pl.function(type=pl.FunctionType.InCore)
            def tile_acc(
                self,
                acc: pl.Tile[[64, 64], pl.FP32, pl.Mem.Acc],
                lhs: pl.Tile[[64, 32], pl.FP16, pl.Mem.Mat],
                rhs: pl.Tile[[32, 64], pl.FP16, pl.Mem.Mat],
                k0: pl.Scalar[pl.INDEX],
            ) -> pl.Tile[[64, 64], pl.FP32, pl.Mem.Acc]:
                return pl.tile.matmul_acc(acc, lhs, rhs, k0 == 0)

            @pl.function(type=pl.FunctionType.InCore)
            def tile_gemv_acc(
                self,
                acc: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc, pl.TileView(valid_shape=[1, 64])],
                lhs: pl.Tile[[1, 128], pl.FP16, pl.Mem.Mat],
                rhs: pl.Tile[[128, 64], pl.FP16, pl.Mem.Mat],
                k0: pl.Scalar[pl.INDEX],
            ) -> pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc, pl.TileView(valid_shape=[1, 64])]:
                return pl.tile.gemv_acc(acc, lhs, rhs, init_cond=k0 == 0)
    """)

    program = pl.parse_program(source)
    printed = python_print(program, format=False)

    assert "pl.tensor.matmul_acc(acc, lhs, rhs, init_cond=k0 == 0, a_trans=False, b_trans=False)" in printed
    assert "pl.tile.matmul_acc(acc, lhs, rhs, k0 == 0)" in printed
    assert "pl.tile.gemv_acc(acc, lhs, rhs, init_cond=k0 == 0, acc_phase=pl.AccPhase.Unspecified)" in printed

    reparsed = pl.parse_program(printed)
    ir.assert_structural_equal(program, reparsed)
    assert python_print(reparsed, format=False) == printed


@pytest.mark.parametrize("phase", ["Partial", "Final"])
def test_matmul_acc_phase_print_parse_roundtrip(phase):
    """Explicit tile printing preserves phase without widening the tensor API."""
    source = textwrap.dedent(f"""\
        @pl.program
        class PhasedMatmul:
            @pl.function(type=pl.FunctionType.InCore)
            def base(
                self,
                lhs: pl.Tile[[16, 16], pl.FP32, pl.Mem.Mat],
                rhs: pl.Tile[[16, 16], pl.FP32, pl.Mem.Mat],
            ) -> pl.Tile[[16, 16], pl.FP32, pl.Mem.Acc]:
                return pl.tile.matmul(lhs, rhs, acc_phase=pl.AccPhase.{phase})

            @pl.function(type=pl.FunctionType.InCore)
            def acc(
                self,
                acc: pl.Tile[[16, 16], pl.FP32, pl.Mem.Acc],
                lhs: pl.Tile[[16, 16], pl.FP32, pl.Mem.Mat],
                rhs: pl.Tile[[16, 16], pl.FP32, pl.Mem.Mat],
                k0: pl.Scalar[pl.INDEX],
            ) -> pl.Tile[[16, 16], pl.FP32, pl.Mem.Acc]:
                return pl.tile.matmul_acc(acc, lhs, rhs, k0 == 0, acc_phase=pl.AccPhase.{phase})
    """)
    program = pl.parse_program(source)
    printed = python_print(program, format=False)
    assert f"pl.tile.matmul(lhs, rhs, acc_phase=pl.AccPhase.{phase})" in printed
    assert f"pl.tile.matmul_acc(acc, lhs, rhs, k0 == 0, acc_phase=pl.AccPhase.{phase})" in printed
    reparsed = pl.parse_program(printed)
    ir.assert_structural_equal(program, reparsed)
    assert python_print(reparsed, format=False) == printed


def test_full_special_case_preserves_serialized_attrs():
    """Special full-call printing must not drop pipeline membership."""
    source = textwrap.dedent("""\
        @pl.program
        class FullPipelineMembership:
            @pl.function(type=pl.FunctionType.InCore)
            def tile_full(self) -> pl.Tile[[8, 16], pl.FP32]:
                return pl.tile.full(
                    [8, 16],
                    dtype=pl.FP32,
                    value=1.0,
                    attrs={"pipeline_membership": "0:1"},
                )

            @pl.function(type=pl.FunctionType.InCore)
            def tensor_full(self) -> pl.Tensor[[8, 16], pl.FP32]:
                return pl.tensor.full(
                    [8, 16],
                    dtype=pl.FP32,
                    value=2.0,
                    attrs={"pipeline_membership": "1:1"},
                )
    """)

    program = pl.parse_program(source)
    printed = python_print(program, format=False)

    assert printed.count('attrs={"pipeline_membership":') == 2
    reparsed = pl.parse_program(printed)
    ir.assert_structural_equal(program, reparsed)
    assert python_print(reparsed, format=False) == printed


def test_tensor_full_typed_fill_roundtrips():
    """An explicitly typed fill keeps its dtype through print/parse.

    A bare ``value=0.5`` is retyped to the destination dtype, so an FP16 fill
    of an FP32 tensor must keep the typed ``pl.const`` form.
    """
    source = textwrap.dedent("""\
        @pl.program
        class TypedTensorFill:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self) -> pl.Tensor[[8, 16], pl.FP32]:
                return pl.tensor.full(
                    [8, 16],
                    dtype=pl.FP32,
                    value=pl.const(0.5, pl.FP16),
                )
    """)

    program = pl.parse_program(source)
    printed = python_print(program, format=False)
    assert "pl.const(0.5, pl.FP16)" in printed
    reparsed = pl.parse_program(printed)
    ir.assert_structural_equal(program, reparsed)
    assert python_print(reparsed, format=False) == printed


@pytest.mark.parametrize(
    ("op_name", "dsl_name"),
    [("and", "and_"), ("or", "or_"), ("not", "not_")],
)
def test_keyword_named_ops_print_with_dsl_underscore(op_name, dsl_name):
    """``tile.and`` must print as ``pl.tile.and_`` — the bare name is not valid Python.

    ``and``/``or``/``not`` are reserved words, so their DSL wrappers carry a trailing
    underscore while the IR keeps the bare operator name. Printing the bare name
    produced ``pl.tile.and(a, b)``, which the round-trip parser could not even
    compile.
    """
    span = ir.Span.unknown()
    tile_type = ir.TileType([ir.ConstInt(16, DataType.INT32, span)], DataType.INT16)
    lhs = ir.Var("a", tile_type, span)
    args = [lhs] if op_name == "not" else [lhs, ir.Var("b", tile_type, span)]

    printed = ir.create_op_call(f"tile.{op_name}", args, {}, span).as_python()

    assert f"tile.{dsl_name}(" in printed
    assert f"tile.{op_name}(" not in printed


@pytest.mark.parametrize("dsl_name", ["and_", "or_"])
def test_keyword_named_tile_op_round_trips(dsl_name):
    """A program using tile.and / tile.or survives print -> parse -> structural compare."""

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            a: pl.Tensor[[128, 128], pl.INT32],
            b: pl.Tensor[[128, 128], pl.INT32],
            output: pl.Out[pl.Tensor[[128, 128], pl.INT32]],
        ) -> pl.Tensor[[128, 128], pl.INT32]:
            tile_a: pl.Tile[[32, 32], pl.INT32] = pl.load(a, [0, 0], [32, 32])
            tile_b: pl.Tile[[32, 32], pl.INT32] = pl.load(b, [0, 0], [32, 32])
            tile_c: pl.Tile[[32, 32], pl.INT32] = pl.and_(tile_a, tile_b)
            tile_d: pl.Tile[[32, 32], pl.INT32] = pl.or_(tile_c, tile_b)
            return pl.store(tile_d, [0, 0], output)

    printed = python_print(Program, format=False)
    assert f"pl.tile.{dsl_name}(" in printed
    ir.assert_structural_equal(Program, pl.parse_program(printed))


@pytest.mark.parametrize("dsl_name", ["and_", "or_", "not_"])
def test_keyword_named_tensor_op_round_trips(dsl_name):
    """The tensor bitwise ops (issue #2216) round-trip through their underscore names."""

    @pl.program
    class Program:
        @pl.function
        def main(
            self,
            x: pl.Tensor[[128, 128], pl.INT16],
            mask: pl.Tensor[[128, 128], pl.INT16],
            destination: pl.Out[pl.Tensor[[128, 128], pl.INT16]],
        ) -> pl.Tensor[[128, 128], pl.INT16]:
            masked: pl.Tensor[[128, 128], pl.INT16] = pl.tensor.and_(x, mask)
            merged: pl.Tensor[[128, 128], pl.INT16] = pl.tensor.or_(masked, mask)
            return pl.assemble(destination, pl.tensor.not_(merged), [0, 0])

    printed = python_print(Program, format=False)
    assert f"pl.tensor.{dsl_name}(" in printed
    ir.assert_structural_equal(Program, pl.parse_program(printed))


def test_builtin_op_call_generic_attrs_roundtrip():
    """Every non-bespoke attr on a builtin-op Call round-trips, not just two keys.

    The builtin-op writer used to be a hardcoded 2-key allowlist
    (``pipeline_membership`` / the Tensor-to-Mat bridge marker), so any other key
    was silently dropped on print with no diagnostic. Writer and reader are now
    the same open-world denylist/``PrintAttrValue`` pair the GlobalVar-call and
    Submit branches use, so an arbitrary key of any codec-supported value type
    survives print -> reparse.
    """
    source = textwrap.dedent("""\
        @pl.program
        class BuiltinOpAttrs:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[128, 128], pl.FP32],
                out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
            ) -> pl.Tensor[[128, 128], pl.FP32]:
                t = pl.tile.load(
                    a,
                    [0, 0],
                    [128, 128],
                    [128, 128],
                    target_memory=pl.Mem.Vec,
                    attrs={
                        "my_int_attr": 11,
                        "my_float_attr": 2.5,
                        "my_bool_attr": True,
                        "my_str_attr": "hello",
                        "my_dtype_attr": pl.FP16,
                        "my_memory_attr": pl.Mem.Vec,
                        "my_tensor_layout_attr": pl.TensorLayout.ND,
                        "my_tile_layout_attr": pl.TileLayout.row_major,
                        "my_pad_attr": pl.PadValue.zero,
                        "my_direction_attr": pl.adir.input,
                        "pipeline_membership": "0:3",
                        "dump_vars": [a],
                    },
                )
                r = pl.tile.store(t, [0, 0], out)
                return r
    """)

    program = pl.parse_program(source)
    printed = python_print(program, format=False)
    for key in ("my_int_attr", "my_float_attr", "my_bool_attr", "my_str_attr", "dump_vars"):
        assert key in printed, printed
    # DataType attrs print in the ``pl.<DTYPE>`` form the dtype resolver reads back.
    assert '"my_dtype_attr": pl.FP16' in printed, printed
    assert '"my_memory_attr": pl.Mem.Vec' in printed, printed
    assert '"my_tensor_layout_attr": pl.TensorLayout.ND' in printed, printed
    assert '"my_tile_layout_attr": pl.TileLayout.row_major' in printed, printed
    assert '"my_pad_attr": pl.PadValue.zero' in printed, printed
    assert '"my_direction_attr": pl.adir.input' in printed, printed

    reparsed = pl.parse_program(printed)
    ir.assert_structural_equal(program, reparsed)
    assert python_print(reparsed, format=False) == printed

    loads: list[ir.Call] = []

    class _CollectLoads(ir.IRVisitor):
        def visit_call(self, op):
            if op.op.name == ir.get_op("tile.load").name:
                loads.append(op)
            super().visit_call(op)

    _CollectLoads().visit_program(reparsed)
    assert len(loads) == 1
    attrs = dict(loads[0].attrs)
    assert attrs["my_int_attr"] == 11
    assert attrs["my_float_attr"] == 2.5
    assert attrs["my_bool_attr"] is True
    assert attrs["my_str_attr"] == "hello"
    assert attrs["my_dtype_attr"] == DataType.FP16
    assert attrs["my_memory_attr"] == ir.MemorySpace.Vec
    assert attrs["my_tensor_layout_attr"] == ir.TensorLayout.ND
    assert attrs["my_tile_layout_attr"] == ir.TileLayout.row_major
    assert attrs["my_pad_attr"] == ir.PadValue.zero
    assert attrs["my_direction_attr"] == ir.ArgDirection.Input
    assert attrs["pipeline_membership"] == "0:3"
    # The Var-list attr resolves back to the very same operand, by identity.
    assert list(attrs["dump_vars"]) == [loads[0].args[0]]


def test_task_dummy_extra_attr_roundtrips_alongside_deps():
    """``system.task_dummy`` keeps its bespoke ``deps=`` surface AND an extra attr.

    ``manual_dep_edges`` prints as ``deps=[...]`` and ``dummy_task`` is re-derived
    from the op, so both stay out of the ``attrs={...}`` dict. Any third key must
    still survive — the printer emits it, so the ``task_dummy`` parse path has to
    accept ``attrs=`` rather than reject it as an unknown kwarg.
    """
    source = textwrap.dedent("""\
        @pl.program
        class TaskDummyAttrs:
            @pl.function
            def kernel(self) -> pl.Scalar[pl.TASK_ID]:
                return pl.system.task_invalid()

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self) -> pl.Scalar[pl.TASK_ID]:
                with pl.manual_scope():
                    tids = pl.array.create(4, pl.TASK_ID)
                    barrier = pl.system.task_dummy(deps=[tids], attrs={"my_marker": 7})
                    for p in pl.parallel(4):
                        a, a_tid = pl.submit(self.kernel, deps=[barrier])
                return pl.system.task_invalid()
    """)

    program = pl.parse_program(source)
    printed = python_print(program, format=False)
    assert "deps=[tids]" in printed, printed
    assert 'attrs={"my_marker": 7}' in printed, printed
    # dummy_task / manual_dep_edges keep their bespoke surfaces, so neither leaks
    # into the generic dict.
    assert "dummy_task" not in printed, printed
    assert "manual_dep_edges" not in printed, printed

    reparsed = pl.parse_program(printed)
    ir.assert_structural_equal(program, reparsed)
    assert python_print(reparsed, format=False) == printed

    dummies: list[ir.Call] = []

    class _CollectDummies(ir.IRVisitor):
        def visit_call(self, op):
            if op.op.name == ir.get_op("system.task_dummy").name:
                dummies.append(op)
            super().visit_call(op)

    _CollectDummies().visit_program(reparsed)
    assert len(dummies) == 1
    attrs = dict(dummies[0].attrs)
    assert attrs["my_marker"] == 7
    assert attrs["dummy_task"] is True
    assert len(list(attrs["manual_dep_edges"])) == 1


def test_dep_edge_attrs_are_rejected_outside_task_dummy():
    """`manual_dep_edges` / `dummy_task` are skipped ONLY on system.task_dummy.

    Both keys are omitted from the printed ``attrs={...}`` dict because
    task_dummy carries them on bespoke surfaces (``deps=[...]`` / re-derivation
    from the op). No other op has those surfaces, so skipping the key there
    would be exactly the silent drop the denylist exists to remove. The printer
    must fail loud, and the parser must refuse to build such IR in the first
    place.
    """
    source = textwrap.dedent("""\
        @pl.program
        class DepAttrOnPlainOp:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[128, 128], pl.FP32],
                out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
            ) -> pl.Tensor[[128, 128], pl.FP32]:
                t = pl.tile.load(a, [0, 0], [128, 128], [128, 128], attrs={"manual_dep_edges": [a]})
                r = pl.tile.store(t, [0, 0], out)
                return r
    """)
    # Parser side: refuses to attach a dep-edge attr to a plain op call.
    with pytest.raises(ParserSyntaxError, match="manual_dep_edges"):
        pl.parse_program(source)

    # Printer side: IR built directly (bypassing the parser) still fails loud
    # instead of dropping the attr.
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            a: pl.Tensor[[128, 128], pl.FP32],
            out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
        ) -> pl.Tensor[[128, 128], pl.FP32]:
            t = pl.tile.load(a, [0, 0], [128, 128])
            r = pl.tile.store(t, [0, 0], out)
            return r

    class _StampDepEdges(ir.IRMutator):
        def visit_call(self, op):
            expr = super().visit_call(op)
            call = expr if isinstance(expr, ir.Call) else op
            if call.op.name != ir.get_op("tile.load").name:
                return expr
            attrs = dict(call.attrs)
            attrs["manual_dep_edges"] = [call.args[0]]
            return ir.Call(call.op, list(call.args), dict(call.kwargs), attrs, call.type, call.span)

    stamped = _StampDepEdges().visit_program(Prog)
    with pytest.raises(pypto.InternalError, match="system.task_dummy"):
        python_print(stamped, format=False)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@pytest.mark.parametrize("multiple", [False, True])
def test_loop_result_storage_annotations_roundtrip(multiple):
    """Result storage is independent of both initializer and yielded value types."""
    result_type = 'pl.Tensor[[4], pl.FP32, pl.MemRef("result", 16, 16)]'
    initial_type = 'pl.Tensor[[4], pl.FP32, pl.MemRef("initial", 0, 16)]'
    yield_line = (
        f"x, y = pl._dump.yield_(a, b, types=[{result_type}, {initial_type}])"
        if multiple
        else f"x: {result_type} = pl.yield_(a)"
    )
    variables = "a, b" if multiple else "a,"
    seeds = "seed, seed" if multiple else "seed,"
    source = f"""@pl.program
class Example:
    @pl.function
    def main(self, seed: {initial_type}):
        for i, ({variables}) in pl.range(2, init_values=({seeds})):
            {yield_line}
        return x
"""
    program = pl.parse_program(source)
    function = next(iter(program.functions.values()))
    assert isinstance(function.body, ir.SeqStmts)
    loop = function.body.stmts[0]
    assert isinstance(loop, ir.ForStmt)
    result_descriptor = loop.return_vars[0].type
    assert isinstance(result_descriptor, ir.TensorType) and result_descriptor.memref is not None
    assert isinstance(result_descriptor.memref.byte_offset_, ir.ConstInt)
    assert result_descriptor.memref.byte_offset_.value == 16
    if multiple:
        second_type = loop.return_vars[1].type
        assert isinstance(second_type, ir.TensorType) and second_type.memref is not None
        assert isinstance(second_type.memref.byte_offset_, ir.ConstInt)
        assert second_type.memref.byte_offset_.value == 0
    printed = ir.python_print(program)
    reparsed = pl.parse_program(printed)
    ir.assert_structural_equal(program, reparsed)
    assert ir.structural_hash(program) == ir.structural_hash(reparsed)


@pytest.mark.parametrize("types", ["[]", "[pl.FP32]", "pl.FP32"])
def test_multi_result_dump_yield_rejects_wrong_type_count(types):
    source = f"""@pl.program
class Example:
    @pl.function
    def main(self, seed: pl.Tensor[[4], pl.FP32]):
        for i, (a, b) in pl.range(2, init_values=(seed, seed)):
            x, y = pl._dump.yield_(a, b, types={types})
        return x
"""
    with pytest.raises(ParserSyntaxError, match="types must match the number of results"):
        pl.parse_program(source)
