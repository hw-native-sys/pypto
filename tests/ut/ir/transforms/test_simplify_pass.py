# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tests for the Simplify pass.

This pass simplifies expressions and statements in the IR using algebraic
rewrite rules and bound analysis. IRMutatorWithAnalyzer binds ForStmt loop
variables to their ranges, and ConstraintContext propagates if-branch
conditions, enabling range-aware simplification.

Tests use the @pl.program DSL. Constant-folding tests author un-folded
constant expressions with ``pl.const(value, dtype)`` — each call builds a
distinct ``ConstInt`` IR node, so ``pl.const(3, ...) + pl.const(4, ...)``
reaches the parser as an un-evaluated ``Add`` (Python never sees two bare
literals to pre-fold).
"""

import operator

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import ir, passes
from pypto.pypto_core import DataType

from .storage_test_utils import without_call_memrefs

_OP_PLD_TENSOR_ALLREDUCE = ir.get_op("pld.tensor.allreduce").name


def _swap_if_branches(program: ir.Program) -> ir.Program:
    """Exercise the false polarity with the same live and dead branch bodies."""

    class SwapBranches(ir.IRMutator):
        def visit_if_stmt(self, op: ir.IfStmt) -> ir.Stmt:
            assert op.has_else()
            return ir.IfStmt(op.condition, op.else_body, op.then_body, op.return_vars, op.span)

    return SwapBranches().visit_program(program)


@pytest.mark.parametrize("axis, expected", [(0, 8), (-1, 32), (2, None), (-3, None), (None, None)])
def test_tensor_dim_constant_axis(axis, expected):
    span = ir.Span("dim.py", 1, 1, 1, 10)
    x = ir.Var("x", ir.TensorType([8, 32], DataType.FP32), span)
    index = ir.ScalarType(DataType.INDEX)
    dynamic = ir.Var("axis", index, span)
    operand = dynamic if axis is None else ir.ConstInt(axis, DataType.INDEX, span)
    # Explicitly typed IR also exercises axes that op construction rejects.
    call = ir.Call(ir.get_op("tensor.dim"), [x, operand], index, span)
    func = ir.Function("main", [x, dynamic], [index], ir.ReturnStmt([call], span), span)
    with passes.PassContext([], passes.VerificationLevel.BASIC):
        after = passes.simplify()(ir.Program([func], "Dim", span)).get_function("main")
    assert after is not None and isinstance(after.body, ir.ReturnStmt)
    (result,) = after.body.value
    if expected is None:
        assert isinstance(result, ir.Call) and result.same_as(call)
    else:
        assert isinstance(result, ir.ConstInt) and result.value == expected
        assert isinstance(result.type, ir.ScalarType) and result.type.dtype == DataType.INDEX
        assert result.span.filename == span.filename


def test_tensor_dim_dynamic_extent_is_preserved():
    rows = pl.dynamic("rows")

    @pl.program
    class Before:
        @pl.function
        def main(self, x: pl.Tensor[[rows, 16], pl.FP32], destination: pl.Out[pl.Tensor[[1], pl.INDEX]]):
            return pl.write(destination, [0], pl.tensor.dim(x, 0))

    ir.assert_structural_equal(passes.simplify()(Before), Before)


def test_reshaped_spmd_capture_has_static_extent():
    @pl.program
    class Before:
        @pl.function
        def main(self, x: pl.Tensor[[8, 32], pl.FP32], out: pl.Tensor[[16, 16], pl.FP32]):
            flat = pl.reshape(x, [pl.tensor.dim(x, 0) * 2, 16])
            for i in pl.spmd(2):
                pl.store(pl.load(flat, [i * 8, 0], [8, 16]), [i * 8, 0], out)

    simplified = passes.simplify()(passes.convert_to_ssa()(Before))
    after = passes.outline_cluster_scopes()(passes.outline_incore_scopes()(simplified))
    (kernel,) = [func for func in after.functions.values() if func.func_type == ir.FunctionType.InCore]
    (flat,) = [param for param in kernel.params if param.name_hint.startswith("flat")]
    assert isinstance(flat.type, ir.TensorType)
    assert len(flat.type.shape) == 2
    assert all(isinstance(dim, ir.ConstInt) and dim.value == 16 for dim in flat.type.shape)
    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.ClosedTypeSymbols)
    assert passes.PropertyVerifierRegistry.verify(props, after) == []


class TestPassMetadata:
    def test_pass_name(self):
        p = passes.simplify()
        assert p.get_name() == "Simplify"

    def test_pass_no_required_properties(self):
        p = passes.simplify()
        assert p.get_required_properties().empty()

    def test_pass_no_produced_properties(self):
        p = passes.simplify()
        assert p.get_produced_properties().empty()


# ============================================================================
# Identity simplifications (x + 0 -> x, x * 1 -> x)
# ============================================================================


class TestIdentitySimplification:
    """Scalars are written into a tensor sink so DCE does not prune them
    and the fold result stays observable in the IR."""

    def test_add_zero(self):
        """x + 0 should simplify to x."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    y: pl.Scalar[pl.INT64] = i + 0
                    pl.tensor.write(out, [i], y)

        @pl.program
        class Expected:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    y: pl.Scalar[pl.INT64] = i
                    pl.tensor.write(out, [i], y)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_zero_add(self):
        """0 + x should simplify to x."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    y: pl.Scalar[pl.INT64] = 0 + i
                    pl.tensor.write(out, [i], y)

        @pl.program
        class Expected:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    y: pl.Scalar[pl.INT64] = i
                    pl.tensor.write(out, [i], y)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_mul_one(self):
        """x * 1 should simplify to x."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    y: pl.Scalar[pl.INT64] = i * 1
                    pl.tensor.write(out, [i], y)

        @pl.program
        class Expected:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    y: pl.Scalar[pl.INT64] = i
                    pl.tensor.write(out, [i], y)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_sub_zero(self):
        """x - 0 should simplify to x."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    y: pl.Scalar[pl.INT64] = i - 0
                    pl.tensor.write(out, [i], y)

        @pl.program
        class Expected:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    y: pl.Scalar[pl.INT64] = i
                    pl.tensor.write(out, [i], y)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)


# ============================================================================
# Constant folding
# ============================================================================


class TestConstantFolding:
    """Verify arithmetic constant folding — tests put the expression
    directly in a ReturnStmt so the fold result stays observable after
    Simplify's scalar DCE step.

    ``pl.const(value, dtype)`` builds a single ``ConstInt`` IR node, so an
    expression like ``pl.const(3, ...) + pl.const(4, ...)`` reaches the
    parser as an un-folded ``Add`` (Python never sees two bare literals to
    fold) — letting these stay style-A ``@pl.program`` tests.
    """

    def test_add_constants(self):
        """3 + 4 should fold to 7."""

        @pl.program
        class Before:
            @pl.function
            def main(self, destination: pl.Out[pl.Tensor[[1], pl.INDEX]]):
                return pl.write(destination, [0], pl.const(3, pl.INDEX) + pl.const(4, pl.INDEX))

        @pl.program
        class Expected:
            @pl.function
            def main(self, destination: pl.Out[pl.Tensor[[1], pl.INDEX]]):
                return pl.write(destination, [0], pl.const(7, pl.INDEX))

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_mul_constants(self):
        """3 * 4 should fold to 12."""

        @pl.program
        class Before:
            @pl.function
            def main(self, destination: pl.Out[pl.Tensor[[1], pl.INDEX]]):
                return pl.write(destination, [0], pl.const(3, pl.INDEX) * pl.const(4, pl.INDEX))

        @pl.program
        class Expected:
            @pl.function
            def main(self, destination: pl.Out[pl.Tensor[[1], pl.INDEX]]):
                return pl.write(destination, [0], pl.const(12, pl.INDEX))

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_nested_constant_expr(self):
        """(2 + 3) * 4 should fold to 20."""

        @pl.program
        class Before:
            @pl.function
            def main(self, destination: pl.Out[pl.Tensor[[1], pl.INDEX]]):
                return pl.write(
                    destination, [0], (pl.const(2, pl.INDEX) + pl.const(3, pl.INDEX)) * pl.const(4, pl.INDEX)
                )

        @pl.program
        class Expected:
            @pl.function
            def main(self, destination: pl.Out[pl.Tensor[[1], pl.INDEX]]):
                return pl.write(destination, [0], pl.const(20, pl.INDEX))

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)


# ============================================================================
# Range-aware simplification (requires loop variable binding)
# ============================================================================


class TestRangeAwareSimplification:
    def test_floordiv_by_range_bound(self):
        """i // 8 should simplify to 0 when i is in [0, 8)."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    y: pl.Scalar[pl.INT64] = i // 8
                    pl.tensor.write(out, [i], y)

        @pl.program
        class Expected:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    pl.tensor.write(out, [i], pl.const(0, pl.INT64))

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_floormod_by_range_bound(self):
        """i % 8 should simplify to i when i is in [0, 8)."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    y: pl.Scalar[pl.INT64] = i % 8
                    pl.tensor.write(out, [i], y)

        @pl.program
        class Expected:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    y: pl.Scalar[pl.INT64] = i
                    pl.tensor.write(out, [i], y)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_floordiv_not_simplifiable(self):
        """i // 4 should NOT simplify when i is in [0, 8) — result is 0 or 1."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    y: pl.Scalar[pl.INT64] = i // 4
                    pl.tensor.write(out, [i], y)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Before)

    def test_nested_loops(self):
        """Inner loop variable binding should work in nested loops."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[8, 4], pl.INT64]):
                for i in pl.range(8):
                    for j in pl.range(4):
                        y: pl.Scalar[pl.INT64] = j // 4
                        pl.tensor.write(out, [i, j], y)

        @pl.program
        class Expected:
            @pl.function
            def main(self, out: pl.Tensor[[8, 4], pl.INT64]):
                for i in pl.range(8):
                    for j in pl.range(4):
                        pl.tensor.write(out, [i, j], pl.const(0, pl.INT64))

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)


_PY_OPS = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


def _remake_for(loop, loop_var=None, body=None):
    """Rebuild `loop` with a different loop variable and/or body (hand-built IR)."""
    if isinstance(body, ir.Stmt):
        body = loop.body.with_stmts([body])
    return ir.ForStmt(
        loop_var if loop_var is not None else loop.loop_var, loop.start, loop.stop, loop.step,
        list(loop.iter_args), body if body is not None else loop.body, list(loop.return_vars),
        loop.span, loop.kind,
    )  # fmt: skip


def _with_body(program, body):
    """Return `program` with its single function's body replaced (hand-built IR). A
    ForStmt `body` replaces just the leading loop of a `_single_loop` program."""
    func = next(iter(program.functions.values()))
    if isinstance(body, ir.ForStmt):
        func_body = func.body
        assert isinstance(func_body, ir.SeqStmts)
        body = ir.SeqStmts([body, *func_body.stmts[1:]], func_body.span)
    rebuilt = ir.Function(
        func.name, list(zip(func.params, func.param_directions)), list(func.return_types), body,
        func.span, func.func_type,
    )  # fmt: skip
    return ir.Program([rebuilt], program.name, program.span)


@pl.program
class _SingleLoop:
    @pl.function
    def main(
        self,
        a: pl.Tensor[[16, 64], pl.BF16],
        b: pl.Tensor[[64, 64], pl.BF16],
        acc: pl.Tensor[[16, 64], pl.FP32],
        destination: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
    ) -> pl.Tensor[[16, 64], pl.FP32]:
        for i in pl.range(0, 8):
            acc = pl.matmul_acc(acc, a, b, init_cond=(i == 0))
        return pl.assemble(destination, acc, [0, 0])


def _single_loop():
    """`(program, loop, call_stmt)` of `_SingleLoop`, for tests that rebuild it by hand."""
    func_body = next(iter(_SingleLoop.functions.values())).body
    assert isinstance(func_body, ir.SeqStmts)
    loop = func_body.stmts[0]
    assert isinstance(loop, ir.ForStmt)
    call_stmt = loop.body.stmts[0]
    assert isinstance(call_stmt, ir.AssignStmt)
    return _SingleLoop, loop, call_stmt


def _with_init_cond(call_stmt, cond):
    """`call_stmt` with its matmul_acc `init_cond` operand replaced by `cond`."""
    call = call_stmt.value
    assert isinstance(call, ir.Call)
    args = list(call.args)
    args[3] = cond
    new_call = ir.Call(call.op, args, call.kwargs, call.type, call.span)
    return ir.AssignStmt(call_stmt.var, new_call, call_stmt.span)


_MATMUL_ACC_OPS = frozenset({ir.get_op("tensor.matmul_acc").name, ir.get_op("tile.matmul_acc").name})


class _ReplaceInitCond(ir.IRMutator):
    """Replace the `init_cond` operand of the single `matmul_acc` call."""

    def __init__(self, new_cond: ir.Expr) -> None:
        super().__init__()
        self._new_cond = new_cond
        self.replaced = 0

    def visit_call(self, op: ir.Call) -> ir.Expr:
        new = super().visit_call(op)
        assert isinstance(new, ir.Call)
        if new.op.name in _MATMUL_ACC_OPS:
            args = list(new.args)
            args[3] = self._new_cond
            self.replaced += 1
            return ir.Call(new.op, args, new.kwargs, new.type, new.span)
        return new


def _simplify(program, ssa: bool = True, roundtrip: bool = True):
    """Run ConvertToSSA (unless `ssa=False`) then Simplify; return the transformed program."""
    if ssa:
        program = passes.convert_to_ssa()(program)
    if roundtrip:
        return passes.simplify()(program)
    with passes.PassContext([]):
        return passes.simplify()(program)


def _with_expected_init_cond(program, expected: ir.Expr):
    """`program` with its single `matmul_acc` predicate replaced by `expected`."""
    mutator = _ReplaceInitCond(expected)
    replaced = mutator.visit_program(program)
    assert mutator.replaced == 1, f"expected one matmul_acc call, replaced {mutator.replaced}"
    return replaced


def _init_cond_of(program) -> ir.Expr:
    """The single `matmul_acc` predicate, read structurally (not from printed text)."""
    conds: list[ir.Expr] = []

    class Collect(ir.IRVisitor):
        def visit_call(self, op: ir.Call) -> None:
            if op.op.name in _MATMUL_ACC_OPS:
                conds.append(op.args[3])
            super().visit_call(op)

    Collect().visit_program(program)
    assert len(conds) == 1, f"expected one matmul_acc call, found {len(conds)}"
    return conds[0]


def _prepare(program, ssa: bool = True):
    """The input Simplify actually receives (ConvertToSSA unless `ssa=False`)."""
    return passes.convert_to_ssa()(program) if ssa else program


def _assert_simplified(
    program,
    expected: ir.Expr | None = None,
    *,
    expected_program=None,
    ssa: bool = True,
    roundtrip: bool = True,
):
    """Assert Simplify's **complete** output, not only the rendered predicate.

    With `expected_program`, the transformed program must be structurally equal to it.
    Otherwise two structural checks cover every node:
    * everything except the `matmul_acc` predicate must be unchanged (both sides get the same
      sentinel predicate, so a dropped statement, a retyped result, or a rewritten sibling
      operand fails here);
    * the predicate itself must equal `expected` (a `ConstBool` literal) when the fold applies,
      or must not be a literal when `expected=None`.

    The predicate's symbolic form is deliberately not compared when the fold does not apply:
    the ordinary rewrite rules may canonicalize a comparison (`i < c` -> `c > i`), which is
    out of scope for this test class and covered by the rewriting tests.
    """
    prepared = _prepare(program, ssa)
    after = _simplify(prepared, ssa=False, roundtrip=roundtrip)

    if expected_program is not None:
        ir.assert_structural_equal(after, expected_program)
        return after

    sentinel = ir.ConstBool(True, ir.Span.unknown())
    ir.assert_structural_equal(
        _with_expected_init_cond(after, sentinel),
        _with_expected_init_cond(prepared, sentinel),
    )

    actual = _init_cond_of(after)
    if expected is None:
        assert not isinstance(actual, ir.ConstBool), f"predicate was unexpectedly folded: {actual}"
    else:
        ir.assert_structural_equal(actual, expected)
    return after


class TestProvableComparisonFold:
    """Simplify folds `loop_var OP constant` to a literal when the loop's static range decides
    it, wherever the comparison appears, so a call-argument predicate becomes a literal like
    an IfStmt condition does. Everything else must be left exactly as written."""

    def test_unbound_int64_min_comparison_is_kept(self):
        # x is a parameter: x == INT64_MIN is reachable, and the analyzer's -inf sentinel
        # is INT64_MIN + 1, so a bound-based proof would wrongly decide False.

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[16, 64], pl.BF16],
                b: pl.Tensor[[64, 64], pl.BF16],
                acc: pl.Tensor[[16, 64], pl.FP32],
                x: pl.Scalar[pl.INDEX],
                destination: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                r = pl.matmul_acc(acc, a, b, init_cond=(x == -9223372036854775808))
                return pl.assemble(destination, r, [0, 0])

        _assert_simplified(Before)

    def test_overflowing_product_comparison_is_kept(self):
        # i * (2**62 - 1) wraps negative at i == 3, so 0 < product is not always true.

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[16, 64], pl.BF16],
                b: pl.Tensor[[64, 64], pl.BF16],
                acc: pl.Tensor[[16, 64], pl.FP32],
                destination: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                for i in pl.range(2, 4):
                    acc = pl.matmul_acc(acc, a, b, init_cond=(0 < i * 4611686018427387903))
                return pl.assemble(destination, acc, [0, 0])

        _assert_simplified(Before)

    def test_narrow_loop_var_is_kept(self):
        # IR built through the bindings: an INT32 loop variable over INDEX bounds outside
        # INT32 wraps at run time (to -2147483648, -2147483647), so its header range does
        # not describe it. Only INDEX loop variables are trusted.
        program, loop, call_stmt = _single_loop()
        sp = loop.span
        i32 = ir.Var("i", ir.ScalarType(DataType.INT32), sp)
        cond = ir.Eq(i32, ir.ConstInt(-2147483647, DataType.INDEX, sp), DataType.BOOL, sp)
        rebuilt = ir.ForStmt(
            i32, ir.ConstInt(2147483648, DataType.INDEX, sp), ir.ConstInt(2147483650, DataType.INDEX, sp),
            loop.step, [], ir.ControlFlowBody([_with_init_cond(call_stmt, cond)], [], sp), [], sp, loop.kind,
        )  # fmt: skip
        _assert_simplified(_with_body(program, rebuilt), ssa=False, roundtrip=False)

    def test_loop_var_reassigned_after_a_nested_use_is_kept(self):
        # Pre-SSA: the second inner iteration reads i == 100, although the use precedes
        # the reassignment textually. A loop variable assigned anywhere is never trusted.

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[16, 64], pl.BF16],
                b: pl.Tensor[[64, 64], pl.BF16],
                acc: pl.Tensor[[16, 64], pl.FP32],
                destination: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                for i in pl.range(0, 8):
                    for j in pl.range(0, 2):  # noqa: B007
                        acc = pl.matmul_acc(acc, a, b, init_cond=(i < 8))
                        i = 100
                return pl.assemble(destination, acc, [0, 0])

        _assert_simplified(Before, ssa=False)

    def test_reassigned_loop_var_inside_a_single_trip_clone_is_kept(self):
        # Fold B clones the single-trip `k` body with fresh Vars; the clone's `i` must
        # inherit the "assigned" exclusion of the original.

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[16, 64], pl.BF16],
                b: pl.Tensor[[64, 64], pl.BF16],
                acc: pl.Tensor[[16, 64], pl.FP32],
                destination: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                for k in pl.range(0, 1):  # noqa: B007
                    for i in pl.range(0, 8):
                        for j in pl.range(0, 2):  # noqa: B007
                            r = pl.matmul_acc(acc, a, b, init_cond=(i < 8))  # noqa: F841
                            i = 100
                return pl.assemble(destination, acc, [0, 0])

        # Fold B inlines the single-trip `k` loop, so the expected program is the input
        # with that loop replaced by its (cloned) body; the predicate must survive.
        prepared = _prepare(Before, ssa=False)
        func_body = next(iter(prepared.functions.values())).body
        assert isinstance(func_body, ir.SeqStmts)
        single_trip = func_body.stmts[0]
        assert isinstance(single_trip, ir.ForStmt)
        expected = _with_body(
            prepared, ir.SeqStmts([*single_trip.body.stmts.stmts, *func_body.stmts[1:]], func_body.span)
        )
        _assert_simplified(Before, expected_program=expected, ssa=False)

    def test_if_constraint_from_a_wrapping_operand_does_not_decide(self):
        # `c + 1` wraps to -128 at run time, so the `if` always holds and j == 125 is
        # reachable. The analyzer believes `c + 1 == 128` and would narrow j to
        # [128, 135]; the fold reads only the loop header range [120, 135].

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[16, 64], pl.BF16],
                b: pl.Tensor[[64, 64], pl.BF16],
                acc: pl.Tensor[[16, 64], pl.FP32],
                destination: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                for j in pl.range(120, 136):
                    for i in pl.range(120, 128):
                        if i == 127:
                            c: pl.Scalar[pl.INT8] = pl.cast(i, pl.INT8)
                            if j >= pl.cast(c + pl.const(1, pl.INT8), pl.INDEX):
                                acc = pl.matmul_acc(acc, a, b, init_cond=(j == 125))
                return pl.assemble(destination, acc, [0, 0])

        # The ordinary rewrite rules canonicalize the wrapping `j >= cast(...)` guard to
        # `cast(...) <= j`; encode that rewrite so the full program can be compared.
        prepared = _prepare(Before)

        class CanonicalizeGe(ir.IRMutator):
            def visit_ge(self, op: ir.Ge) -> ir.Expr:
                return ir.Le(op.right, op.left, DataType.BOOL, op.span)

        expected = CanonicalizeGe().visit_program(prepared)
        _assert_simplified(Before, expected_program=expected)

    def test_out_of_range_narrow_loop_bound_is_kept(self):
        # The INT32 bounds fold to 2147483648 and 2147483650, outside INT32; codegen
        # emits them as i32 and sign-extends, so i takes -2147483648 and -2147483647.
        # Only loops with INDEX bounds are trusted. (The out-of-range literal does not
        # survive the print/parse round trip on main either, hence roundtrip=False.)

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[16, 64], pl.BF16],
                b: pl.Tensor[[64, 64], pl.BF16],
                acc: pl.Tensor[[16, 64], pl.FP32],
                destination: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                for i in pl.range(
                    pl.const(2147483647, pl.INT32) + pl.const(1, pl.INT32),
                    pl.const(2147483647, pl.INT32) + pl.const(3, pl.INT32),
                ):
                    acc = pl.matmul_acc(acc, a, b, init_cond=(i == -2147483647))
                return pl.assemble(destination, acc, [0, 0])

        # Simplify folds the INT32 bound arithmetic; encode that so the whole program
        # (including the untouched predicate) can be compared structurally.
        prepared = _prepare(Before)

        class FoldInt32Bounds(ir.IRMutator):
            def visit_for_stmt(self, op: ir.ForStmt) -> ir.Stmt:
                new = super().visit_for_stmt(op)
                assert isinstance(new, ir.ForStmt)
                if isinstance(new.start, ir.ConstInt):
                    return new
                return ir.ForStmt(
                    new.loop_var,
                    ir.ConstInt(2147483648, DataType.INT32, new.start.span),
                    ir.ConstInt(2147483650, DataType.INT32, new.stop.span),
                    new.step,
                    list(new.iter_args),
                    new.body,
                    list(new.return_vars),
                    new.span,
                    new.kind,
                )

        expected = FoldInt32Bounds().visit_program(prepared)
        _assert_simplified(Before, expected_program=expected, roundtrip=False)

    def test_loop_var_redefined_by_a_nested_loop_is_kept(self):
        # IR built directly through the bindings (the parser renames shadowed loop
        # variables, and cannot re-parse a reused Var, hence roundtrip=False): the inner
        # loop reuses the outer Var, so inside it i in [10, 19] and i == 15 is reachable.
        # A Var with more than one definition is never trusted.

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[16, 64], pl.BF16],
                b: pl.Tensor[[64, 64], pl.BF16],
                acc: pl.Tensor[[16, 64], pl.FP32],
                destination: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                for i in pl.range(0, 4):  # noqa: B007
                    for j in pl.range(10, 20):
                        acc = pl.matmul_acc(acc, a, b, init_cond=(j == 15))
                return pl.assemble(destination, acc, [0, 0])

        func = next(iter(Before.functions.values()))
        func_body = func.body
        assert isinstance(func_body, ir.SeqStmts)
        outer = func_body.stmts[0]
        assert isinstance(outer, ir.ForStmt)
        inner = outer.body.stmts[0]
        assert isinstance(inner, ir.ForStmt)
        shared = outer.loop_var
        inner_body = ir.deep_clone(inner.body, [(inner.loop_var, shared)])[0]
        new_outer = _remake_for(
            outer, body=outer.body.with_stmts([_remake_for(inner, loop_var=shared, body=inner_body)])
        )
        program = _with_body(Before, ir.SeqStmts([new_outer, *func_body.stmts[1:]], func_body.span))
        _assert_simplified(program, ssa=False, roundtrip=False)

    def test_parameter_reused_as_loop_var_is_kept(self):
        # IR built through the bindings: the parameter `n` is also the loop variable, and
        # Fold A binds r -> n from the always-true branch. `r == 7` means "parameter n is
        # 7" at that point, not the loop range, so the loop variable must not be trusted.

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[16, 64], pl.BF16],
                b: pl.Tensor[[64, 64], pl.BF16],
                acc: pl.Tensor[[16, 64], pl.FP32],
                n: pl.Scalar[pl.INDEX],
                destination: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                k: pl.Scalar[pl.INDEX] = 3
                if k > 0:
                    r: pl.Scalar[pl.INDEX] = pl.yield_(n)
                else:
                    r: pl.Scalar[pl.INDEX] = pl.yield_(pl.const(5, pl.INDEX))
                for i in pl.range(0, 4):  # noqa: B007
                    acc = pl.matmul_acc(acc, a, b, init_cond=(r == 7))
                return pl.assemble(destination, acc, [0, 0])

        func = next(iter(Before.functions.values()))
        func_body = func.body
        assert isinstance(func_body, ir.SeqStmts)
        stmts = list(func_body.stmts)
        idx = next(k for k, s in enumerate(stmts) if isinstance(s, ir.ForStmt))
        loop = stmts[idx]
        assert isinstance(loop, ir.ForStmt)
        stmts[idx] = _remake_for(loop, loop_var=func.params[3])
        program = _with_body(Before, ir.SeqStmts(stmts, func_body.span))

        # Fold A collapses the constant `if k > 0` branch and remaps r -> n, so the
        # expected program drops the pre-loop statements and folds `r == 7` to `n == 7`.
        param_loop = stmts[idx]
        assert isinstance(param_loop, ir.ForStmt)
        loop_body = param_loop.body.stmts[0]
        assert isinstance(loop_body, ir.AssignStmt)
        assert isinstance(loop_body.value, ir.Call)
        old_cond = loop_body.value.args[3]
        assert isinstance(old_cond, ir.Eq)
        param_n = func.params[3]
        new_cond = ir.Eq(param_n, old_cond.right, DataType.BOOL, old_cond.span)
        expected = _with_body(
            program,
            ir.SeqStmts(
                [_remake_for(param_loop, body=_with_init_cond(loop_body, new_cond)), *stmts[idx + 1 :]],
                func_body.span,
            ),
        )
        _assert_simplified(program, expected_program=expected, ssa=False, roundtrip=False)

    def test_non_bool_comparison_is_kept(self):
        # IR built through the bindings: `Eq(i, 100)` typed INT32 feeds an addition.
        # Folding it to a ConstBool would not type-check there, so only BOOL-typed
        # comparisons are decided.
        program, loop, call_stmt = _single_loop()
        sp = loop.span
        int_cmp = ir.Eq(loop.loop_var, ir.ConstInt(100, DataType.INDEX, sp), DataType.INT32, sp)
        shifted = ir.Add(int_cmp, ir.ConstInt(1, DataType.INT32, sp), DataType.INT32, sp)
        cond = ir.Eq(shifted, ir.ConstInt(2, DataType.INT32, sp), DataType.BOOL, sp)
        rebuilt = _remake_for(loop, body=_with_init_cond(call_stmt, cond))
        _assert_simplified(_with_body(program, rebuilt), ssa=False, roundtrip=False)

    def test_narrow_constant_against_an_index_loop_var_is_kept(self):
        # IR built through the bindings: an INT32 literal 4294967303 wraps to 7 at run
        # time, so `i == 4294967303` holds at i == 7 although the literal is outside
        # [0, 7]. Only INDEX constants are decided.
        program, loop, call_stmt = _single_loop()
        sp = loop.span
        cond = ir.Eq(loop.loop_var, ir.ConstInt(4294967303, DataType.INT32, sp), DataType.BOOL, sp)
        rebuilt = _remake_for(loop, body=_with_init_cond(call_stmt, cond))
        _assert_simplified(_with_body(program, rebuilt), ssa=False, roundtrip=False)

    @pytest.mark.parametrize("binder", ["if", "for", "while"])
    def test_loop_var_rebound_by_a_control_flow_result_is_kept(self, binder):
        # IR built through the bindings: a control-flow statement in the loop body binds
        # its result to the loop variable i, so at the call i is 100 (outside [0, 7]).
        program, loop, call_stmt = _single_loop()
        i, sp = loop.loop_var, loop.span
        hundred = ir.ConstInt(100, DataType.INDEX, sp)
        if binder == "if":
            cond = ir.Lt(i, ir.ConstInt(2, DataType.INDEX, sp), DataType.BOOL, sp)
            rebind = ir.IfStmt(
                cond,
                ir.ControlFlowBody([], [hundred], sp, sp),
                ir.ControlFlowBody([], [hundred], sp, sp),
                [i],
                sp,
            )
        elif binder == "for":
            k, x = ir.Var("k", i.type, sp), ir.IterArg("x", i.type, hundred, sp)
            zero, one, two = (ir.ConstInt(v, DataType.INDEX, sp) for v in (0, 1, 2))
            rebind = ir.ForStmt(k, zero, two, one, [x], ir.ControlFlowBody([], [x], sp, sp), [i], sp)
        else:
            x = ir.IterArg("x", i.type, hundred, sp)
            rebind = ir.WhileStmt(
                ir.Lt(x, hundred, DataType.BOOL, sp), [x], ir.ControlFlowBody([], [x], sp, sp), [i], sp
            )
        cond = ir.Eq(i, hundred, DataType.BOOL, sp)
        rebuilt = _remake_for(loop, body=ir.SeqStmts([rebind, _with_init_cond(call_stmt, cond)], sp))
        _assert_simplified(_with_body(program, rebuilt), ssa=False, roundtrip=False)

    @pytest.mark.parametrize("op", list(_PY_OPS))
    @pytest.mark.parametrize("start, stop", [(0, 8), (-2, 6), (3, 5)])
    def test_decision_matches_every_loop_value(self, op, start, stop):
        """Oracle: for both operand orders and constants around the range, the fold yields
        a literal exactly when every loop value agrees, and that literal is the value."""
        for constant in range(start - 2, stop + 2):
            for var_first in (True, False):
                cond = f"i {op} {constant}" if var_first else f"{constant} {op} i"
                program = pl.parse_program(f"""
import pypto.language as pl

@pl.program
class P:
    @pl.function
    def main(self, a: pl.Tensor[[16, 64], pl.BF16], b: pl.Tensor[[64, 64], pl.BF16],
             acc: pl.Tensor[[16, 64], pl.FP32]) -> pl.Tensor[[16, 64], pl.FP32]:
        for i in pl.range({start}, {stop}):
            acc = pl.matmul_acc(acc, a, b, init_cond=({cond}))
        return acc
""")
                outcomes = {
                    _PY_OPS[op](i, constant) if var_first else _PY_OPS[op](constant, i)
                    for i in range(start, stop)
                }
                expected = (
                    ir.ConstBool(next(iter(outcomes)), ir.Span.unknown()) if len(outcomes) == 1 else None
                )
                _assert_simplified(program, expected)


# ============================================================================
# If-branch constraint propagation
# ============================================================================


class TestIfBranchConstraint:
    def test_then_branch_uses_condition(self):
        """In then-branch of `if i < 4`, i is in [0, 4) so i // 4 == 0."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    if i < 4:
                        y: pl.Scalar[pl.INT64] = i // 4
                        pl.tensor.write(out, [i], y)

        @pl.program
        class Expected:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    if i < 4:
                        pl.tensor.write(out, [i], pl.const(0, pl.INT64))

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_else_branch_uses_negated_condition(self):
        """In else-branch of `if i < 4`, Not(i<4) → i>=4 tightens bounds to [4, 8).
        Combined with loop [0, 8): i // 8 ∈ [0, 0] → 0."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    if i < 4:
                        y: pl.Scalar[pl.INT64] = i // 4
                        pl.tensor.write(out, [i], y)
                    else:
                        y2: pl.Scalar[pl.INT64] = i // 8
                        pl.tensor.write(out, [i], y2)

        @pl.program
        class Expected:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    if i < 4:
                        pl.tensor.write(out, [i], pl.const(0, pl.INT64))
                    else:
                        pl.tensor.write(out, [i], pl.const(0, pl.INT64))

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_nested_if_in_loop(self):
        """Nested if inside for loop: both loop binding and condition constraint active."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[16], pl.INT64]):
                for i in pl.range(16):
                    if i < 8:
                        y: pl.Scalar[pl.INT64] = i // 8
                        pl.tensor.write(out, [i], y)
                    else:
                        z: pl.Scalar[pl.INT64] = i // 16
                        pl.tensor.write(out, [i], z)

        @pl.program
        class Expected:
            @pl.function
            def main(self, out: pl.Tensor[[16], pl.INT64]):
                for i in pl.range(16):
                    if i < 8:
                        pl.tensor.write(out, [i], pl.const(0, pl.INT64))
                    else:
                        pl.tensor.write(out, [i], pl.const(0, pl.INT64))

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)


# ============================================================================
# Comprehensive control flow (break, continue, scope, while, seq)
# ============================================================================


class TestControlFlow:
    def test_break_stmt_passthrough(self):
        """BreakStmt is a leaf — pass should simplify surrounding exprs without error."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    y: pl.Scalar[pl.INT64] = i + 0
                    pl.tensor.write(out, [i], y)
                    break

        @pl.program
        class Expected:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    y: pl.Scalar[pl.INT64] = i
                    pl.tensor.write(out, [i], y)
                    break

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_continue_stmt_passthrough(self):
        """ContinueStmt is a leaf — pass should simplify surrounding exprs without error."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[4], pl.INT64]):
                for i in pl.range(4):
                    y: pl.Scalar[pl.INT64] = i * 1
                    pl.tensor.write(out, [i], y)
                    continue

        @pl.program
        class Expected:
            @pl.function
            def main(self, out: pl.Tensor[[4], pl.INT64]):
                for i in pl.range(4):
                    y: pl.Scalar[pl.INT64] = i
                    pl.tensor.write(out, [i], y)
                    continue

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_scope_stmt_traversal(self):
        """Pass should traverse into ScopeStmt bodies and simplify."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    with pl.at(level=pl.Level.CORE_GROUP):
                        y: pl.Scalar[pl.INT64] = i + 0
                        pl.tensor.write(out, [i], y)

        @pl.program
        class Expected:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    with pl.at(level=pl.Level.CORE_GROUP):
                        y: pl.Scalar[pl.INT64] = i
                        pl.tensor.write(out, [i], y)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_while_condition_simplified(self):
        """WhileStmt condition expressions should be simplified."""

        @pl.program
        class Before:
            @pl.function
            def main(self, n: pl.Scalar[pl.INDEX]):
                i: pl.Scalar[pl.INDEX] = 0
                while i < n + 0:
                    i = i + 1

        @pl.program
        class Expected:
            @pl.function
            def main(self, n: pl.Scalar[pl.INDEX]):
                i: pl.Scalar[pl.INDEX] = 0
                while i < n:
                    i = i + 1

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_while_iter_arg_stays_one_node_when_its_init_folds(self):
        """A WhileStmt IterArg must not split into a header node + orphan uses.

        An ``IterArg`` *use* is the same node as its declaration and carries
        ``initValue_``, so ``IRMutator::VisitExpr_(IterArgPtr)`` mints a fresh
        IterArg at the first use whose init the analyzer rewrote. Here
        ``i = 0`` is a top-level constant, so ``VisitStmt_(AssignStmtPtr)``
        full-binds it and the init folds ``i -> 0``.

        ``ForStmt`` rebuilds ``iter_args_`` before its body so every reference
        resolves to the header's new node. ``WhileStmt`` did not: the header
        kept the stale IterArg while all four body/condition uses pointed at an
        undefined clone, which ``UseAfterDef`` reported four times.
        """

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INDEX]):
                i: pl.Scalar[pl.INDEX] = 0
                for (i_it,) in pl.while_(init_values=(i,)):
                    pl.cond(i_it < 4)
                    y: pl.Scalar[pl.INDEX] = i_it * 2
                    pl.tensor.write(out, [i_it], y)
                    nxt: pl.Scalar[pl.INDEX] = i_it + 1
                    i_end: pl.Scalar[pl.INDEX] = pl.yield_(nxt)
                # Reading the return_var after the loop keeps the carry live and
                # exercises the return_vars_ rebuild alongside the iter_args_ one.
                pl.tensor.write(out, [7], i_end)

        after = passes.simplify()(Before)

        props = passes.IRPropertySet()
        props.insert(passes.IRProperty.UseAfterDef)
        diagnostics = passes.PropertyVerifierRegistry.verify(props, after)
        errors = [d for d in diagnostics if d.severity == passes.DiagnosticSeverity.Error]
        assert not errors, f"UseAfterDef errors after Simplify: {[d.message for d in errors]}"

        # `i = 0` folds into the iter_arg and is then DCE'd, so the body may be
        # the bare WhileStmt rather than a SeqStmts.
        func = next(iter(after.functions.values()))
        body = func.body
        stmts = body.stmts if isinstance(body, ir.SeqStmts) else [body]
        while_stmt = next(s for s in stmts if isinstance(s, ir.WhileStmt))
        iter_arg = while_stmt.iter_args[0]

        # The fold did happen — otherwise the test would pass vacuously.
        assert isinstance(iter_arg.initValue, ir.ConstInt)
        assert iter_arg.initValue.value == 0

        # ... and the condition reads that same node, not a clone of it.
        condition = while_stmt.condition
        assert isinstance(condition, ir.Lt)
        assert condition.left.same_as(iter_arg)

    def test_tensor_iter_arg_memref_offset_preserves_identity(self):
        """Folding a use's MemRef offset must not invent a new carry definition."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                offset: pl.Scalar[pl.INDEX],
                cond: pl.Scalar[pl.BOOL],
                source: pl.Tensor[[8, 8], pl.FP32],
            ):
                view: pl.Tensor[[4, 8], pl.FP32, pl.MemRef("mem", offset * 8 * 4, 128)] = pl.tensor.slice(
                    source, [4, 8], [offset, 0]
                )
                for i, (carry,) in pl.parallel(4, init_values=(view,)):
                    if cond:
                        pl.tensor.write(carry, [i, 0], pl.const(1.0, pl.FP32))
                    else:
                        pl.tensor.write(carry, [i, 0], pl.const(2.0, pl.FP32))
                    _result = pl.yield_(carry)

        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                offset: pl.Scalar[pl.INDEX],
                cond: pl.Scalar[pl.BOOL],
                source: pl.Tensor[[8, 8], pl.FP32],
            ):
                view: pl.Tensor[[4, 8], pl.FP32, pl.MemRef("mem", offset * 8 * 4, 128)] = pl.tensor.slice(
                    source, [4, 8], [offset, 0]
                )
                for i, (carry,) in pl.parallel(4, init_values=(view,)):
                    if cond:
                        pl.tensor.write(carry, [i, 0], pl.const(1.0, pl.FP32))
                    else:
                        pl.tensor.write(carry, [i, 0], pl.const(2.0, pl.FP32))
                    _result = pl.yield_(carry)

        props = passes.IRPropertySet()
        props.insert(passes.IRProperty.SSAForm)
        props.insert(passes.IRProperty.UseAfterDef)
        assert not passes.PropertyVerifierRegistry.verify(props, Before)
        after = passes.simplify()(Before)
        diagnostics = passes.PropertyVerifierRegistry.verify(props, after)
        assert not diagnostics, [d.message for d in diagnostics]
        ir.assert_structural_equal(without_call_memrefs(after), without_call_memrefs(Expected))

    def test_while_tensor_iter_arg_memref_offset_preserves_identity(self):
        """Folding a use's MemRef offset must not invent a new carry definition."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                offset: pl.Scalar[pl.INDEX],
                cond: pl.Scalar[pl.BOOL],
                source: pl.Tensor[[8, 8], pl.FP32],
            ):
                view: pl.Tensor[[4, 8], pl.FP32, pl.MemRef("mem", offset * 8 * 4, 128)] = pl.tensor.slice(
                    source, [4, 8], [offset, 0]
                )
                for (carry,) in pl.while_(init_values=(view,)):
                    pl.cond(0 < offset)
                    if cond:
                        pl.tensor.write(carry, [0, 0], pl.const(1.0, pl.FP32))
                    else:
                        pl.tensor.write(carry, [0, 0], pl.const(2.0, pl.FP32))
                    _result = pl.yield_(carry)

        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                offset: pl.Scalar[pl.INDEX],
                cond: pl.Scalar[pl.BOOL],
                source: pl.Tensor[[8, 8], pl.FP32],
            ):
                view: pl.Tensor[[4, 8], pl.FP32, pl.MemRef("mem", offset * 8 * 4, 128)] = pl.tensor.slice(
                    source, [4, 8], [offset, 0]
                )
                for (carry,) in pl.while_(init_values=(view,)):
                    pl.cond(0 < offset)
                    if cond:
                        pl.tensor.write(carry, [0, 0], pl.const(1.0, pl.FP32))
                    else:
                        pl.tensor.write(carry, [0, 0], pl.const(2.0, pl.FP32))
                    _result = pl.yield_(carry)

        props = passes.IRPropertySet()
        props.insert(passes.IRProperty.SSAForm)
        props.insert(passes.IRProperty.UseAfterDef)
        assert not passes.PropertyVerifierRegistry.verify(props, Before)
        after = passes.simplify()(Before)
        diagnostics = passes.PropertyVerifierRegistry.verify(props, after)
        assert not diagnostics, [d.message for d in diagnostics]
        ir.assert_structural_equal(without_call_memrefs(after), without_call_memrefs(Expected))

    def test_while_body_fold_does_not_leak_var_remap_past_the_loop(self):
        """A fold inside a while body must not rewrite uses after the loop.

        ``VisitScopedBody`` unbinds scalars but not ``var_remap_``. A nested fold
        records ``outer_var -> body-local value``: the single-trip inner
        ``pl.range(0, 1)`` fires Fold B, which binds ``acc_next -> acc + 1`` with
        ``acc`` substituted by its init ``i``.

        Leaking that past the loop rewrote the post-loop ``acc_next`` into
        ``i + 1`` — silently *wrong*, not merely dangling: ``acc_next`` holds what
        the last iteration computed, which equals the post-loop ``i``, so ``i + 1``
        is off by one, and ``i`` being in scope means no verifier flags it.

        The same program with a ``for`` as the outer loop is checked alongside it:
        ``ForStmt`` has snapshotted ``var_remap_`` around its body all along, so
        the two loop kinds must agree here.

        Pre-SSA on purpose — leak-mode bodies only exist before SSA conversion,
        and this pass runs at pipeline position 5 and again at 46.

        Verification stays on: ``LiftBodyToReturnVars`` materialises
        ``AssignStmt(acc_next, ...)`` inside the loop body for a return var whose
        uses outlive the enclosing ``var_remap_`` restore, so the post-loop
        reference keeps a definition. See
        ``test_fold_materializes_escaping_return_var``.
        """

        @pl.program
        class WhileOuter:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INDEX]):
                i: pl.Scalar[pl.INDEX] = 0
                acc_next: pl.Scalar[pl.INDEX] = 0
                while i < 4:
                    for j, (acc,) in pl.range(0, 1, init_values=(i,)):
                        acc_next = pl.yield_(acc + 1)
                    i = i + 1
                pl.tensor.write(out, [0], acc_next)

        @pl.program
        class ForOuter:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INDEX]):
                acc_next: pl.Scalar[pl.INDEX] = 0
                for k in pl.range(4):
                    for j, (acc,) in pl.range(0, 1, init_values=(k,)):
                        acc_next = pl.yield_(acc + 1)
                pl.tensor.write(out, [0], acc_next)

        def post_loop_operand(program):
            after = passes.simplify()(program)
            func = next(iter(after.functions.values()))
            body = func.body
            stmts = body.stmts if isinstance(body, ir.SeqStmts) else [body]
            call = next(s.expr for s in stmts if isinstance(s, ir.EvalStmt) and isinstance(s.expr, ir.Call))
            assert isinstance(call, ir.Call)
            return call.args[-1]

        for label, program in (("while", WhileOuter), ("for", ForOuter)):
            operand = post_loop_operand(program)
            # Before the fix the `while` case produced an `Add` here — the
            # loop-private `i + 1` substituted into a use outside the loop.
            assert isinstance(operand, ir.Var), (
                f"{label}: post-loop use was rewritten to {operand.as_python()}"
            )
            assert operand.name_hint.startswith("acc_next"), label

    def test_fold_materializes_escaping_return_var(self):
        """A folded loop's return var read after the loop gets a real definition.

        Fold B lifts a single-trip body by recording ``return_var -> yielded``
        in ``var_remap_``; the enclosing loop then rebases that map, so a
        leak-mode read *after* the loop would keep a Var the fold just stripped
        the only definition of — ``UseAfterDef``. ``ReturnVarEscapeIndex`` spots
        the escaping use, and the lift emits ``AssignStmt`` instead.

        The assignment must land inside the loop body: its RHS names the loop
        variable, so it cannot be hoisted past the loop — and the last iteration
        writing last is exactly the value a leak-mode post-loop read expects.
        """

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INDEX]):
                acc_next: pl.Scalar[pl.INDEX] = 0
                for k in pl.range(4):
                    for j, (acc,) in pl.range(0, 1, init_values=(k,)):
                        acc_next = pl.yield_(acc + 1)
                pl.tensor.write(out, [0], acc_next)

        # Verification is on by default — the point of the test is that the
        # folded IR passes UseAfterDef.
        after = passes.simplify()(Before)
        func = next(iter(after.functions.values()))
        assert isinstance(func.body, ir.SeqStmts)
        stmts = func.body.stmts

        for_stmt = next(s for s in stmts if isinstance(s, ir.ForStmt))
        body_stmts = for_stmt.body.stmts.stmts
        assign = next(s for s in body_stmts if isinstance(s, ir.AssignStmt))
        assert assign.var.name_hint.startswith("acc_next")
        # RHS is the yielded `acc + 1` with `acc` substituted by its init `k`.
        assert assign.value.as_python() == "k + 1", assign.value.as_python()

        # The post-loop read still names that same Var — not a substituted copy
        # of a loop-private expression.
        call = next(s.expr for s in stmts if isinstance(s, ir.EvalStmt) and isinstance(s.expr, ir.Call))
        assert isinstance(call.args[-1], ir.Var)
        assert call.args[-1].name_hint == assign.var.name_hint

    def test_sequential_stmts(self):
        """Multiple statements should all be simplified."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out_y: pl.Tensor[[8], pl.INT64], out_z: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    y: pl.Scalar[pl.INT64] = i + 0
                    z: pl.Scalar[pl.INT64] = i * 1
                    pl.tensor.write(out_y, [i], y)
                    pl.tensor.write(out_z, [i], z)

        @pl.program
        class Expected:
            @pl.function
            def main(self, out_y: pl.Tensor[[8], pl.INT64], out_z: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    y: pl.Scalar[pl.INT64] = i
                    z: pl.Scalar[pl.INT64] = i
                    pl.tensor.write(out_y, [i], y)
                    pl.tensor.write(out_z, [i], z)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_if_with_break_and_continue(self):
        """If-branch with break/continue alongside simplifiable expressions."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    if i < 4:
                        y: pl.Scalar[pl.INT64] = i // 4
                        pl.tensor.write(out, [i], y)
                        break
                    else:
                        y2: pl.Scalar[pl.INT64] = i + 0
                        pl.tensor.write(out, [i], y2)
                        continue

        @pl.program
        class Expected:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    if i < 4:
                        pl.tensor.write(out, [i], pl.const(0, pl.INT64))
                        break
                    else:
                        y2: pl.Scalar[pl.INT64] = i
                        pl.tensor.write(out, [i], y2)
                        continue

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_for_loop_with_scope_and_if(self):
        """Complex nesting: for -> scope -> if with constraint propagation."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    with pl.at(level=pl.Level.CORE_GROUP):
                        if i < 4:
                            y: pl.Scalar[pl.INT64] = i // 4
                            pl.tensor.write(out, [i], y)

        @pl.program
        class Expected:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    with pl.at(level=pl.Level.CORE_GROUP):
                        if i < 4:
                            pl.tensor.write(out, [i], pl.const(0, pl.INT64))

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)


# ============================================================================
# No-op cases
# ============================================================================


class TestNoChange:
    def test_already_simplified(self):
        """An already-simple expression should not change."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(8):
                    y: pl.Scalar[pl.INT64] = i
                    pl.tensor.write(out, [i], y)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Before)

    def test_symbolic_loop_bounds(self):
        """Non-constant loop bounds: binding is skipped, identity simplification still works."""

        @pl.program
        class Before:
            @pl.function
            def main(self, n: pl.Scalar[pl.INDEX], out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(n):
                    y: pl.Scalar[pl.INT64] = i + 0
                    pl.tensor.write(out, [i], y)

        @pl.program
        class Expected:
            @pl.function
            def main(self, n: pl.Scalar[pl.INDEX], out: pl.Tensor[[8], pl.INT64]):
                for i in pl.range(n):
                    y: pl.Scalar[pl.INT64] = i
                    pl.tensor.write(out, [i], y)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_empty_function(self):
        """A function with no expressions should be unchanged."""

        @pl.program
        class Before:
            @pl.function
            def main(self):
                pass

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Before)


# ============================================================================
# Scalar constant propagation
# ============================================================================


class TestScalarConstantPropagation:
    """Binding scalar assignments so downstream uses fold to the literal.

    Only safe for Vars assigned exactly once (SSA invariant), enforced by the
    MultiAssignCollector pre-pass so these tests work pre-SSA.
    """

    def test_propagates_into_subsequent_expr(self):
        """CHUNK_K = 512 should fold into CHUNK_K + 1 → 513."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[1], pl.INDEX]):
                CHUNK_K: pl.Scalar[pl.INDEX] = 512
                y: pl.Scalar[pl.INDEX] = CHUNK_K + 1
                pl.tensor.write(out, [0], y)

        # After simplify + scalar DCE: 513 propagates into the write call,
        # and both CHUNK_K and y are dropped as dead scalar bindings.
        @pl.program
        class Expected:
            @pl.function
            def main(self, out: pl.Tensor[[1], pl.INDEX]):
                pl.tensor.write(out, [0], 513)  # pyright: ignore[reportArgumentType]

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_propagates_into_for_bounds(self):
        """CHUNK_K bound to 512 should fold into pl.range(0, 1024, CHUNK_K)."""

        @pl.program
        class Before:
            @pl.function
            def main(self):
                CHUNK_K: pl.Scalar[pl.INDEX] = 512
                for _i in pl.range(0, 1024, CHUNK_K):
                    pass

        # After simplify + scalar DCE: 512 propagates into the for-step and
        # CHUNK_K becomes dead, so the binding is removed.
        @pl.program
        class Expected:
            @pl.function
            def main(self):
                for _i in pl.range(0, 1024, 512):
                    pass

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_propagates_into_tensor_shape_annotation(self):
        """Var bound to 4 should fold into both the LHS type annotation and
        the RHS tensor-op call arguments."""

        @pl.program
        class Before:
            @pl.function
            def main(self):
                N: pl.Scalar[pl.INDEX] = 4
                _t: pl.Tensor[[N, 8], pl.FP32] = pl.tensor.create([N, 8], dtype=pl.FP32)

        # After simplify + scalar DCE: N folds into the tensor shape and
        # Call args, then its binding is dropped as dead scalar. `_t` is
        # Call-backed so its assignment is preserved despite being unused.
        @pl.program
        class Expected:
            @pl.function
            def main(self):
                _t: pl.Tensor[[4, 8], pl.FP32] = pl.tensor.create([4, 8], dtype=pl.FP32)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_propagates_into_distributed_tensor_view_type(self):
        """Simplified view shapes refresh DistributedTensorType metadata."""

        @pl.program
        class Before:
            @pl.function
            def main(self, x: pld.DistributedTensor[[4, 8], pl.FP32]):
                n: pl.Scalar[pl.INDEX] = 2
                _viewed = pl.tensor.view(x, [n * 2, 8])

        @pl.program
        class Expected:
            @pl.function
            def main(self, x: pld.DistributedTensor[[4, 8], pl.FP32]):
                _viewed = pl.tensor.view(x, [4, 8])

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_folds_nested_arithmetic_in_call_args(self):
        """`K + 0` buried inside a tensor-op argument should fold to `K` even
        though Analyzer::Simplify does not recurse into Call/MakeTuple."""

        @pl.program
        class Before:
            @pl.function
            def main(self, k: pl.Scalar[pl.INDEX]):
                _t: pl.Tensor[[1, 8], pl.FP32] = pl.tensor.create([1 * 1, k + 0 - k + 8], dtype=pl.FP32)

        @pl.program
        class Expected:
            @pl.function
            def main(self, k: pl.Scalar[pl.INDEX]):  # noqa: ARG002
                _t: pl.Tensor[[1, 8], pl.FP32] = pl.tensor.create([1, 8], dtype=pl.FP32)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_alias_of_unfolded_param_keeps_the_param_type(self):
        """Folding `N + 0` in an alias Var's own type would leave it unequal to
        the parameter it aliases, whose type Simplify does not rebuild; the Var
        keeps the parameter's type so the assignment stays symmetric."""
        n = pl.dynamic("N")

        @pl.program
        class Before:
            @pl.function
            def main(self, x: pl.Tensor[[n + 0, 4], pl.FP32]):
                _y: pl.Tensor[[n + 0, 4], pl.FP32] = x

        @pl.program
        class Expected:
            @pl.function
            def main(self, x: pl.Tensor[[n + 0, 4], pl.FP32]):
                _y: pl.Tensor[[n + 0, 4], pl.FP32] = x

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_not_propagated_when_assigned_in_branch(self):
        """A scalar assigned inside a conditional branch must NOT be bound —
        the assignment doesn't dominate uses outside the branch, so folding
        the literal would be incorrect on paths where the branch didn't run.
        """

        @pl.program
        class Before:
            @pl.function
            def main(self, cond: pl.Scalar[pl.BOOL], out: pl.Tensor[[1], pl.INDEX]):
                k: pl.Scalar[pl.INDEX] = 7
                if cond:
                    k = 5
                y: pl.Scalar[pl.INDEX] = k + 1
                pl.tensor.write(out, [0], y)

        # Expected: no folding of `k` — the binding inside the branch isn't
        # safe to propagate past the merge point. `k + 1` stays symbolic.
        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Before)

    def test_not_propagated_when_reassigned(self):
        """A Var reassigned inside the function must NOT be bound to its
        initial value — pre-SSA safety via MultiAssignCollector.
        """

        @pl.program
        class Before:
            @pl.function
            def main(self, n: pl.Scalar[pl.INDEX]):
                i: pl.Scalar[pl.INDEX] = 0
                while i < n:
                    i = i + 1

        # Expected: identical to Before (no folding of `i` to 0 because `i` is
        # reassigned inside the loop).
        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Before)

    def test_propagates_into_iter_arg_type(self):
        """Var bound to 4 should fold into a loop-carried iter_arg's type."""

        @pl.program
        class Before:
            @pl.function
            def main(self):
                N: pl.Scalar[pl.INDEX] = 4
                acc: pl.Tensor[[N, 8], pl.FP32] = pl.tensor.create([N, 8], dtype=pl.FP32)
                for _i, (acc_iter,) in pl.range(4, init_values=(acc,)):
                    acc_iter = pl.tensor.add(acc_iter, acc_iter)

        # After simplify + scalar DCE: N folds into every shape annotation
        # and Call arg, then its scalar binding is dropped. `acc` is
        # Call-backed so it survives despite being unused after the fold.
        @pl.program
        class Expected:
            @pl.function
            def main(self):
                acc: pl.Tensor[[4, 8], pl.FP32] = pl.tensor.create([4, 8], dtype=pl.FP32)
                for _i, (acc_iter,) in pl.range(4, init_values=(acc,)):
                    acc_iter = pl.tensor.add(acc_iter, acc_iter)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)


class TestNestedScalarConstantPropagation:
    """Nested constants fold at every use without freezing runtime control flow."""

    def test_branch_interval_does_not_escape_to_a_later_guard(self):
        @pl.program
        class Before:
            @pl.function
            def main(self, cond: pl.Scalar[pl.BOOL], x: pl.Scalar[pl.INDEX], out: pl.Tensor[[1], pl.INDEX]):
                if cond:
                    x = 1
                if 0 <= x:
                    pl.tensor.write(out, [0], x)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Before)

    def test_single_trip_clone_preserves_multiple_assignments(self):
        @pl.program
        class Before:
            @pl.function
            def main(self, n: pl.Scalar[pl.INDEX], out: pl.Tensor[[2], pl.INDEX]):
                for i in pl.range(2):
                    for _j in pl.range(1):
                        x: pl.Scalar[pl.INDEX] = 1
                        x = n
                        pl.tensor.write(out, [i], x)

        @pl.program
        class Expected:
            @pl.function
            def main(self, n: pl.Scalar[pl.INDEX], out: pl.Tensor[[2], pl.INDEX]):
                for i in pl.range(2):
                    x: pl.Scalar[pl.INDEX] = 1
                    x = n
                    pl.tensor.write(out, [i], x)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    @pytest.mark.parametrize("value", [1.00000001, -1.00000001])
    def test_float_rounding_keeps_both_branches(self, value):
        span = ir.Span.unknown()
        literal = ir.ConstFloat(value, DataType.FP32, span)
        rounded = ir.ConstFloat(1.0 if value > 0 else -1.0, DataType.FP32, span)

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[2], pl.INDEX]):
                for i in pl.range(2):
                    x: pl.Scalar[pl.FP32] = literal
                    if x == rounded:
                        pl.tensor.write(out, [i], pl.const(1, pl.INDEX))
                    else:
                        pl.tensor.write(out, [i], pl.const(2, pl.INDEX))

        @pl.program
        class Expected:
            @pl.function
            def main(self, out: pl.Tensor[[2], pl.INDEX]):
                for i in pl.range(2):
                    if literal == rounded:
                        pl.tensor.write(out, [i], pl.const(1, pl.INDEX))
                    else:
                        pl.tensor.write(out, [i], pl.const(2, pl.INDEX))

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_comm_domain_rebuilds_after_scalar_and_yield_slot_dce(self):
        before = pl.parse_program("""
@pl.program
class Before:
    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def main(self, cond: pl.Scalar[pl.BOOL], out: pl.Tensor[[2], pl.INDEX]):
        with pl._dump.comm_domain(name="domain", devices=[0, 1], slots=[]):
            for i in pl.range(2):
                value: pl.Scalar[pl.INDEX] = 1
                pl.tensor.write(out, [i], value)
            if cond:
                pl.tensor.write(out, [0], pl.const(2, pl.INDEX))
                unused = pl.yield_(1)
            else:
                pl.tensor.write(out, [0], pl.const(3, pl.INDEX))
                unused = pl.yield_(2)
""")
        expected = pl.parse_program("""
@pl.program
class Expected:
    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def main(self, cond: pl.Scalar[pl.BOOL], out: pl.Tensor[[2], pl.INDEX]):
        with pl._dump.comm_domain(name="domain", devices=[0, 1], slots=[]):
            for i in pl.range(2):
                pl.tensor.write(out, [i], pl.const(1, pl.INDEX))
            if cond:
                pl.tensor.write(out, [0], pl.const(2, pl.INDEX))
            else:
                pl.tensor.write(out, [0], pl.const(3, pl.INDEX))
""")
        after = passes.simplify()(before)
        ir.assert_structural_equal(after, expected)

    def test_nested_slice_and_assemble_origins(self):
        """A nested alias chain folds for both reading and writing a window."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                cond: pl.Scalar[pl.BOOL],
                source: pl.Tensor[[8, 8], pl.FP32],
                out: pl.Tensor[[8, 8], pl.FP32],
            ):
                for _iteration in pl.range(2):
                    if cond:
                        base: pl.Scalar[pl.INDEX] = 1
                        row: pl.Scalar[pl.INDEX] = base * 2
                        alias: pl.Scalar[pl.INDEX] = row
                        window = pl.tensor.slice(source, [4, 8], [alias, 0])
                        _result = pl.tensor.assemble(out, window, [row, 0])

        @pl.program
        class Expected:
            @pl.function
            def main(
                self,
                cond: pl.Scalar[pl.BOOL],
                source: pl.Tensor[[8, 8], pl.FP32],
                out: pl.Tensor[[8, 8], pl.FP32],
            ):
                for _iteration in pl.range(2):
                    if cond:
                        window = pl.tensor.slice(source, [4, 8], [2, 0])
                        _result = pl.tensor.assemble(out, window, [2, 0])

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_nested_load_and_store_origins(self):
        """Constant propagation also reaches transfer ops with different signatures."""

        @pl.program
        class Before:
            @pl.function
            def main(self, source: pl.Tensor[[8, 4], pl.FP32], out: pl.Tensor[[8, 4], pl.FP32]):
                for _iteration in pl.range(2):
                    row: pl.Scalar[pl.INDEX] = 4
                    loaded = pl.tile.load(source, [row, 0], [4, 4], target_memory=pl.Mem.Vec)
                    _result = pl.tile.store(loaded, [row, 0], out)

        @pl.program
        class Expected:
            @pl.function
            def main(self, source: pl.Tensor[[8, 4], pl.FP32], out: pl.Tensor[[8, 4], pl.FP32]):
                for _iteration in pl.range(2):
                    loaded = pl.tile.load(source, [4, 0], [4, 4], target_memory=pl.Mem.Vec)
                    _result = pl.tile.store(loaded, [4, 0], out)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_nested_shape_updates_call_and_assignment_types(self):
        """Folding a shape must update the Call and its binding together."""

        @pl.program
        class Before:
            @pl.function
            def main(self):
                for _iteration in pl.range(2):
                    rows: pl.Scalar[pl.INDEX] = 4
                    created: pl.Tensor[[rows, 8], pl.FP32] = pl.tensor.create([rows, 8], dtype=pl.FP32)
                    _reshaped: pl.Tensor[[rows * 2, 4], pl.FP32] = pl.tensor.reshape(created, [rows * 2, 4])

        @pl.program
        class Expected:
            @pl.function
            def main(self):
                for _iteration in pl.range(2):
                    created: pl.Tensor[[4, 8], pl.FP32] = pl.tensor.create([4, 8], dtype=pl.FP32)
                    _reshaped: pl.Tensor[[8, 4], pl.FP32] = pl.tensor.reshape(created, [8, 4])

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    @pytest.mark.parametrize("dtype", [pl.INT32, pl.INT64])
    def test_nested_typed_constants_round_trip(self, dtype):
        """Substituting a typed literal into a Call must preserve its dtype."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[2], dtype]):
                for i in pl.range(2):
                    literal: pl.Scalar[dtype] = pl.const(7, dtype)
                    derived: pl.Scalar[dtype] = literal
                    pl.tensor.write(out, [i], derived)

        @pl.program
        class Expected:
            @pl.function
            def main(self, out: pl.Tensor[[2], dtype]):
                for i in pl.range(2):
                    pl.tensor.write(out, [i], pl.const(7, dtype))

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)
        reparsed = pl.parse_program(ir.python_print(after))
        ir.assert_structural_equal(reparsed, after)

    @pytest.mark.parametrize("bool_as_int", [False, True])
    def test_nested_float_and_bool_constants_round_trip(self, bool_as_int):
        """Float and boolean literals retain their IR kinds and types after substitution."""
        span = ir.Span.unknown()
        true_value = ir.ConstInt(1, DataType.BOOL, span) if bool_as_int else ir.ConstBool(True, span)

        @pl.program
        class Before:
            @pl.function
            def main(self, floats: pl.Tensor[[2], pl.FP32], flags: pl.Tensor[[2], pl.BOOL]):
                for i in pl.range(2):
                    float_value: pl.Scalar[pl.FP32] = pl.const(3.5, pl.FP32)
                    flag: pl.Scalar[pl.BOOL] = true_value
                    pl.tensor.write(floats, [i], float_value)
                    pl.tensor.write(flags, [i], flag)

        @pl.program
        class Expected:
            @pl.function
            def main(self, floats: pl.Tensor[[2], pl.FP32], flags: pl.Tensor[[2], pl.BOOL]):
                for i in pl.range(2):
                    pl.tensor.write(floats, [i], pl.const(3.5, pl.FP32))
                    pl.tensor.write(flags, [i], true_value)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)
        reparsed = pl.parse_program(ir.python_print(after))
        ir.assert_structural_equal(reparsed, after)

    def test_for_carry_does_not_fold_to_its_constant_initializer(self):
        """A carry changes each iteration even when its first value is literal."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[2], pl.INDEX]):
                for i, (carry,) in pl.range(2, init_values=(pl.const(3, pl.INDEX),)):
                    pl.tensor.write(out, [i], carry)
                    next_value: pl.Scalar[pl.INDEX] = carry + 1
                    _result = pl.yield_(next_value)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Before)

    def test_if_result_does_not_fold_to_one_branch_constant(self):
        """Both branch-local constants fold, but the merged value stays dynamic."""

        @pl.program
        class Before:
            @pl.function
            def main(self, cond: pl.Scalar[pl.BOOL], out: pl.Tensor[[1], pl.INDEX]):
                if cond:
                    then_value: pl.Scalar[pl.INDEX] = 2
                    selected = pl.yield_(then_value)
                else:
                    else_value: pl.Scalar[pl.INDEX] = 4
                    selected = pl.yield_(else_value)
                pl.tensor.write(out, [0], selected)

        @pl.program
        class Expected:
            @pl.function
            def main(self, cond: pl.Scalar[pl.BOOL], out: pl.Tensor[[1], pl.INDEX]):
                if cond:
                    selected = pl.yield_(pl.const(2, pl.INDEX))
                else:
                    selected = pl.yield_(pl.const(4, pl.INDEX))
                pl.tensor.write(out, [0], selected)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_while_constants_fold_without_freezing_the_carry(self):
        """A local constant folds while the while-condition still reads its carry."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[4], pl.INDEX]):
                for (carry,) in pl.while_(init_values=(pl.const(0, pl.INDEX),)):
                    pl.cond(carry < 4)
                    step: pl.Scalar[pl.INDEX] = 1
                    pl.tensor.write(out, [carry], step)
                    next_value: pl.Scalar[pl.INDEX] = carry + step
                    _result = pl.yield_(next_value)

        @pl.program
        class Expected:
            @pl.function
            def main(self, out: pl.Tensor[[4], pl.INDEX]):
                for (carry,) in pl.while_(init_values=(pl.const(0, pl.INDEX),)):
                    pl.cond(carry < 4)
                    pl.tensor.write(out, [carry], pl.const(1, pl.INDEX))
                    next_value: pl.Scalar[pl.INDEX] = carry + 1
                    _result = pl.yield_(next_value)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_allocated_offset_keeps_its_scalar_definition(self):
        """A scalar used only by an allocated MemRef's offset must remain defined."""

        @pl.program
        class Before:
            @pl.function
            def main(self, source: pl.Tensor[[8, 8], pl.FP32]):
                for _iteration in pl.range(2):
                    offset: pl.Scalar[pl.INDEX] = 4
                    view: pl.Tensor[[4, 8], pl.FP32, pl.MemRef("mem", offset * 32, 128)] = pl.tensor.slice(
                        source, [4, 8], [0, 0]
                    )
                    pl.tensor.write(view, [0, 0], pl.const(1.0, pl.FP32))

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Before)

        def view_memref(program: ir.Program) -> ir.MemRef:
            function = next(iter(program.functions.values()))
            loop = next(stmt for stmt in ir.flatten_to_stmts(function.body) if isinstance(stmt, ir.ForStmt))
            view = next(
                stmt.var
                for stmt in loop.body.stmts.stmts
                if isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint == "view"
            )
            view_type = view.type
            assert isinstance(view_type, ir.TensorType)
            assert view_type.memref is not None
            return view_type.memref

        assert view_memref(after) is view_memref(Before)

    def test_allocated_memref_tracks_a_rebuilt_loop_carry(self):
        """Imported allocated storage follows a new carry without freezing its address."""

        @pl.program
        class Before:
            @pl.function
            def main(self, source: pl.Tensor[[2, 8], pl.FP32]):
                initial: pl.Scalar[pl.INDEX] = 0
                seed: pl.Scalar[pl.INDEX] = initial
                for _iteration, (carry,) in pl.range(2, init_values=(seed,)):
                    view: pl.Tensor[[1, 8], pl.FP32, pl.MemRef("mem", carry * 32, 32)] = pl.tensor.slice(
                        source, [1, 8], [carry, 0]
                    )
                    alias = view
                    pl.tensor.write(view, [0, 0], pl.const(1.0, pl.FP32))
                    pl.tensor.write(alias, [0, 1], pl.const(2.0, pl.FP32))
                    next_value: pl.Scalar[pl.INDEX] = carry + 1
                    _result = pl.yield_(next_value)

        def loop_of(program: ir.Program) -> ir.ForStmt:
            function = next(iter(program.functions.values()))
            return next(stmt for stmt in ir.flatten_to_stmts(function.body) if isinstance(stmt, ir.ForStmt))

        old_carry = loop_of(Before).iter_args[0]
        after = passes.simplify()(Before)
        loop = loop_of(after)
        carry = loop.iter_args[0]
        assert not carry.same_as(old_carry), "the initializer must actually rebuild the carry"
        assert isinstance(carry.initValue, ir.ConstInt) and carry.initValue.value == 0

        statements = loop.body.stmts.stmts
        views = [
            stmt.var.type
            for stmt in statements
            if isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint in {"view", "alias"}
        ]
        assert len(views) == 2
        view_type, alias_type = views
        assert isinstance(view_type, ir.TensorType) and isinstance(alias_type, ir.TensorType)
        memref = view_type.memref
        assert memref is not None and not memref.is_pinned_
        assert alias_type.memref is memref
        assert isinstance(memref.byte_offset_, ir.Mul), "the address must remain iteration-dependent"
        assert memref.byte_offset_.left.same_as(carry)
        assert memref.slot_count_ == 1 and memref.size_ == 32

        writes = [stmt.expr for stmt in statements if isinstance(stmt, ir.EvalStmt)]
        assert len(writes) == 2
        for write in writes:
            assert isinstance(write, ir.Call)
            assert write.op.name == ir.get_op("tensor.write").name
            result_type, input_type = write.type, write.args[0].type
            assert isinstance(result_type, ir.TensorType) and isinstance(input_type, ir.TensorType)
            assert result_type.memref is memref and input_type.memref is memref

    @pytest.mark.parametrize("loop_kind", ["for", "while"])
    @pytest.mark.parametrize("tensor_first", [True, False], ids=["tensor-first", "scalar-first"])
    @pytest.mark.parametrize("fold_initializer", [True, False], ids=["alias-init", "unchanged-init"])
    def test_loop_header_storage_rebinding_is_order_independent(
        self, loop_kind: str, tensor_first: bool, fold_initializer: bool
    ):
        """All carry definitions must exist before rebinding any carry's storage type."""
        span = ir.Span.unknown()
        index_type = ir.ScalarType(DataType.INDEX)

        def const(value: int) -> ir.ConstInt:
            return ir.ConstInt(value, DataType.INDEX, span)

        source_type = ir.TensorType([1, 8], DataType.FP32)
        source = ir.Var("source", source_type, span)
        sink = ir.Var("sink", ir.TensorType([8, 8], DataType.FP32), span)
        initial = ir.Var("initial", index_type, span)
        seed = ir.Var("seed", index_type, span)
        scalar = ir.IterArg("scalar", index_type, seed if fold_initializer else const(0), span)
        storage = ir.MemRef(
            ir.Var("mem", ir.PtrType(), span),
            ir.Mul(scalar, const(32), DataType.INDEX, span),
            32,
            span,
            slots=2,
            slot=scalar,
        )
        carried_type = ir.TensorType([1, 8], DataType.FP32, storage)
        tensor = ir.IterArg("tensor", carried_type, source, span)
        alias = ir.Var("alias", carried_type, span)
        next_scalar = ir.Var("next_scalar", index_type, span)
        tensor_result = ir.Var("tensor_result", source_type, span)
        scalar_result = ir.Var("scalar_result", index_type, span)

        def ordered(tensor_value: ir.Expr, scalar_value: ir.Expr) -> list[ir.Expr]:
            return [tensor_value, scalar_value] if tensor_first else [scalar_value, tensor_value]

        def write(destination: ir.Var, row: ir.Expr, column: int) -> ir.Call:
            return ir.create_op_call(
                "tensor.write",
                [
                    destination,
                    ir.MakeTuple([row, const(column)], span),
                    ir.ConstFloat(1.0, DataType.FP32, span),
                ],
                span,
            )

        body = ir.ControlFlowBody(
            [
                ir.AssignStmt(alias, tensor, span),
                ir.EvalStmt(write(tensor, const(0), 0), span),
                ir.EvalStmt(write(alias, const(0), 1), span),
                ir.AssignStmt(next_scalar, ir.Add(scalar, const(1), DataType.INDEX, span), span),
            ],
            ordered(tensor, next_scalar),
            span,
            span,
        )
        arguments = [tensor, scalar] if tensor_first else [scalar, tensor]
        results = [tensor_result, scalar_result] if tensor_first else [scalar_result, tensor_result]
        if loop_kind == "for":
            before_loop = ir.ForStmt(
                ir.Var("iteration", index_type, span),
                const(0),
                const(2),
                const(1),
                arguments,
                body,
                results,
                span,
            )
        else:
            before_loop = ir.WhileStmt(
                ir.Lt(scalar, const(2), DataType.BOOL, span), arguments, body, results, span
            )
        function = ir.Function(
            "main",
            [source, sink],
            [],
            ir.SeqStmts(
                [
                    ir.AssignStmt(initial, const(0), span),
                    ir.AssignStmt(seed, initial, span),
                    before_loop,
                    ir.EvalStmt(write(tensor_result, const(0), 0), span),
                    ir.EvalStmt(write(sink, scalar_result, 0), span),
                ],
                span,
            ),
            span,
        )
        before = ir.Program([function], "imported_loop_header", span)
        # Imported allocated metadata may refer to a later header binder. The DSL
        # infers carries' types from their outer initializers, so it cannot print/parse
        # this header type. Keep pass verification and check the complete IR below.
        instruments: list[passes.PassInstrument] = [
            passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)
        ]
        with passes.PassContext(instruments):
            after = passes.simplify()(before)
        after_function = after.get_function("main")
        assert after_function is not None
        loop = next(
            stmt
            for stmt in ir.flatten_to_stmts(after_function.body)
            if isinstance(stmt, (ir.ForStmt, ir.WhileStmt))
        )
        tensor_index, scalar_index = (0, 1) if tensor_first else (1, 0)
        new_tensor, new_scalar = loop.iter_args[tensor_index], loop.iter_args[scalar_index]
        assert isinstance(new_scalar.initValue, ir.ConstInt) and new_scalar.initValue.value == 0
        assert new_scalar.same_as(scalar) != fold_initializer
        assert new_tensor.same_as(tensor) != fold_initializer
        tensor_type = new_tensor.type
        assert isinstance(tensor_type, ir.TensorType) and tensor_type.memref is not None
        memref = tensor_type.memref
        assert memref.is_pinned_ is False and memref.slot_count_ == 2
        assert isinstance(memref.byte_offset_, ir.Mul), "the address must remain iteration-dependent"
        assert memref.byte_offset_.left.same_as(new_scalar), "storage names a discarded scalar carry"
        assert memref.slot_index_ is not None and memref.slot_index_.same_as(new_scalar)
        assert (memref is storage) != fold_initializer

        statements = loop.body.stmts.stmts
        alias_assignment = next(stmt for stmt in statements if isinstance(stmt, ir.AssignStmt))
        assert alias_assignment.value.same_as(new_tensor)
        alias_type = alias_assignment.var.type
        assert isinstance(alias_type, ir.TensorType) and alias_type.memref is memref
        writes = [stmt.expr for stmt in statements if isinstance(stmt, ir.EvalStmt)]
        assert len(writes) == 2
        for write_call, destination in zip(writes, [new_tensor, alias_assignment.var], strict=True):
            assert isinstance(write_call, ir.Call) and write_call.args[0].same_as(destination)
            write_type = write_call.type
            assert isinstance(write_type, ir.TensorType) and write_type.memref is memref
        update = next(
            stmt for stmt in statements if isinstance(stmt, ir.AssignStmt) and stmt is not alias_assignment
        )
        assert isinstance(update.value, ir.Add) and update.value.left.same_as(new_scalar)
        yielded = loop.body
        assert yielded.yield_values[tensor_index].same_as(new_tensor)
        assert yielded.yield_values[scalar_index].same_as(update.var)
        if isinstance(loop, ir.WhileStmt):
            assert isinstance(loop.condition, ir.Lt) and loop.condition.left.same_as(new_scalar)

        properties = passes.IRPropertySet()
        properties.insert(passes.IRProperty.SSAForm)
        properties.insert(passes.IRProperty.UseAfterDef)
        diagnostics = passes.PropertyVerifierRegistry.verify(properties, after)
        assert not diagnostics, [diagnostic.message for diagnostic in diagnostics]

    def test_if_result_storage_tracks_a_rebuilt_nested_loop_carry(self):
        """A retained branch result must share its yielded views' rebound storage."""

        @pl.program
        class Before:
            @pl.function
            def main(self, source: pl.Tensor[[2, 8], pl.FP32], cond: pl.Scalar[pl.BOOL]):
                for _outer in pl.range(2):
                    initial: pl.Scalar[pl.INDEX] = 0
                    seed: pl.Scalar[pl.INDEX] = initial
                    for _inner, (carry,) in pl.range(2, init_values=(seed,)):
                        view: pl.Tensor[[1, 8], pl.FP32, pl.MemRef("mem", carry * 32, 32)] = pl.tensor.slice(
                            source, [1, 8], [carry, 0]
                        )
                        if cond:
                            then_view = view
                            selected = pl.yield_(then_view)
                        else:
                            else_view = view
                            selected = pl.yield_(else_view)
                        pl.tensor.write(selected, [0, 0], pl.const(1.0, pl.FP32))
                        next_value: pl.Scalar[pl.INDEX] = carry + 1
                        _result = pl.yield_(next_value)

        def inner_loop(program: ir.Program) -> ir.ForStmt:
            function = next(iter(program.functions.values()))
            outer = next(stmt for stmt in ir.flatten_to_stmts(function.body) if isinstance(stmt, ir.ForStmt))
            return next(stmt for stmt in outer.body.stmts.stmts if isinstance(stmt, ir.ForStmt))

        original_loop = inner_loop(Before)
        old_carry = original_loop.iter_args[0]
        old_branch = next(stmt for stmt in original_loop.body.stmts.stmts if isinstance(stmt, ir.IfStmt))
        after = passes.simplify()(Before)
        loop = inner_loop(after)
        carry = loop.iter_args[0]
        assert not carry.same_as(old_carry)
        assert isinstance(carry.initValue, ir.ConstInt) and carry.initValue.value == 0

        statements = loop.body.stmts.stmts
        branch = next(stmt for stmt in statements if isinstance(stmt, ir.IfStmt))
        result = branch.return_vars[0]
        assert not result.same_as(old_branch.return_vars[0]), "the phi definition must adopt its rebound type"
        result_type = result.type
        assert isinstance(result_type, ir.TensorType) and result_type.memref is not None
        memref = result_type.memref
        assert isinstance(memref.byte_offset_, ir.Mul)
        assert memref.byte_offset_.left.same_as(carry), "the phi still names the discarded carry"
        assert branch.has_else()
        for body in (branch.then_body, branch.else_body):
            yielded = body
            yielded_type = yielded.yield_values[0].type
            assert isinstance(yielded_type, ir.TensorType)
            assert yielded_type.memref is memref

        write = next(stmt.expr for stmt in statements if isinstance(stmt, ir.EvalStmt))
        assert isinstance(write, ir.Call)
        assert write.args[0].same_as(result), "the consumer must reference the rebuilt phi definition"
        write_type = write.type
        assert isinstance(write_type, ir.TensorType) and write_type.memref is memref

        properties = passes.IRPropertySet()
        properties.insert(passes.IRProperty.SSAForm)
        properties.insert(passes.IRProperty.UseAfterDef)
        diagnostics = passes.PropertyVerifierRegistry.verify(properties, after)
        assert not diagnostics, [diagnostic.message for diagnostic in diagnostics]

    def test_if_result_used_only_in_a_slot_index_survives(self):
        """The selected slot is a live phi even when its only use is a type field."""
        buffers = pl.MemRef(slots=2)

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                cond: pl.Scalar[pl.BOOL],
                source: pl.Tensor[[4, 4], pl.FP32],
                out: pl.Tensor[[4, 4], pl.FP32],
            ):
                if cond:
                    slot = pl.yield_(0)
                else:
                    slot = pl.yield_(1)
                loaded: pl.Tile[[4, 4], pl.FP32, buffers[slot], pl.Mem.Vec] = pl.tile.load(
                    source, [0, 0], [4, 4], target_memory=pl.Mem.Vec
                )
                _result = pl.tile.store(loaded, [0, 0], out)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Before)

    def test_for_result_used_only_in_a_slot_index_survives(self):
        """A return slot keeps the loop's yielded value live through type metadata."""
        buffers = pl.MemRef(slots=2)

        @pl.program
        class Before:
            @pl.function
            def main(self, source: pl.Tensor[[4, 4], pl.FP32], out: pl.Tensor[[4, 4], pl.FP32]):
                for _iteration, (_slot,) in pl.range(2, init_values=(pl.const(0, pl.INDEX),)):
                    final_slot = pl.yield_(1)
                loaded: pl.Tile[[4, 4], pl.FP32, buffers[final_slot], pl.Mem.Vec] = pl.tile.load(
                    source, [0, 0], [4, 4], target_memory=pl.Mem.Vec
                )
                _result = pl.tile.store(loaded, [0, 0], out)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Before)


# ============================================================================
# Scalar dead-code elimination (conservative — preserves Call-RHS assigns)
# ============================================================================


class TestScalarDCE:
    """The final step of Simplify is a conservative scalar DCE. It removes
    AssignStmts whose LHS is scalar and whose RHS is not a Call, provided
    the LHS has no remaining uses. Call-backed and tensor-typed assigns
    are always preserved — the IR has no purity annotation yet."""

    def test_removes_unused_scalar_const(self):
        """A scalar constant with no uses is removed."""

        @pl.program
        class Before:
            @pl.function
            def main(self):
                y: pl.Scalar[pl.INDEX] = 5  # noqa: F841

        @pl.program
        class Expected:
            @pl.function
            def main(self):
                pass

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_cascade_scalar_chain(self):
        """`a = 5; b = a + 1` with b unused removes both."""

        @pl.program
        class Before:
            @pl.function
            def main(self):
                a: pl.Scalar[pl.INDEX] = 5
                b: pl.Scalar[pl.INDEX] = a + 1  # noqa: F841

        @pl.program
        class Expected:
            @pl.function
            def main(self):
                pass

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_keeps_call_rhs_even_if_lhs_unused(self):
        """A Call-backed assignment is preserved even when LHS is unused —
        the call might have side effects we cannot yet reason about."""

        @pl.program
        class Before:
            @pl.function
            def main(self):
                _t: pl.Tensor[[4], pl.FP32] = pl.tensor.create([4], dtype=pl.FP32)

        # _t is unused, but pl.tensor.create is a Call → preserved.
        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Before)

    def test_keeps_async_transfer_with_unused_result(self):
        """An async transfer writes dst through argument 0 (ReadWrite) and
        returns it. Even with the result unused, Simplify/DCE must keep the
        assignment and preserve its engine kwarg."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                dst: pld.DistributedTensor[[16, 64], pl.FP16],
                src: pld.DistributedTensor[[16, 64], pl.FP16],
                peer: pl.Scalar[pl.INT32],
            ):
                _out = pld.tensor.put_async(dst, peer=peer, src=src, engine=pld.CommEngine.URMA)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Before)
        assert "pld.CommEngine.URMA" in str(after)

    def test_keeps_explicit_get_even_when_event_is_unused(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                dst: pl.Tensor[[32], pl.FP16],
                src: pld.DistributedTensor[[32], pl.FP16],
            ):
                ctx = pld.system.get_comm_ctx(src)
                session = pld.system.make_session(ctx)
                next_dst, _event = pld.tile.get_async(dst, 1, src, session)
                _out, _another_event = pld.tensor.get_async_event(next_dst, 2, src, session=session)

        # Both requests write dst even if the author drops their completion handles.
        after = str(passes.simplify()(Before))
        assert after.count("pld.tile.get_async(") == 1
        assert after.count("pld.tensor.get_async_event(") == 1

    def test_keeps_put_and_wait_when_success_flag_is_unused(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                dst: pld.DistributedTensor[[32], pl.FP16],
                src: pld.DistributedTensor[[32], pl.FP16],
            ):
                ctx = pld.system.get_comm_ctx(dst)
                session = pld.system.make_session(ctx)
                _out, sent = pld.tile.put_async(dst, 1, src, session)
                _done = pld.system.wait_event(sent, session)

        # Observing completion is an effect even if the BOOL result has no SSA uses.
        after = str(passes.simplify()(Before))
        assert after.count("pld.tile.put_async(") == 1
        assert after.count("pld.system.wait_event(") == 1

    def test_keeps_used_scalar(self):
        """A scalar referenced downstream is preserved even after the
        upstream binding's LHS gets constant-folded away."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INDEX]):
                for i in pl.range(8):
                    y: pl.Scalar[pl.INDEX] = i + 1
                    pl.tensor.write(out, [i], y)

        after = passes.simplify()(Before)
        # y is referenced by the write — scalar DCE leaves it alone.
        ir.assert_structural_equal(after, Before)

    def test_keeps_scalar_assign_with_direct_call_rhs(self):
        """A scalar LHS whose RHS is a direct Call must be preserved even
        when the LHS has no further uses — the Call may have side effects.

        A cross-function call returning a scalar is a real ``ir.Call`` that
        the DSL expresses directly, so this stays a style-A ``@pl.program``
        test (no synthetic Op / roundtrip-free PassContext needed).
        """

        @pl.program
        class Before:
            @pl.function
            def helper(self):
                pl.const(0, pl.INT64)

            @pl.function
            def main(self):
                self.helper()  # noqa: F841

        # y is scalar-typed and unused, but the direct-Call RHS keeps it.
        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Before)

    def test_keeps_scalar_assign_with_nested_call_rhs(self):
        """A scalar LHS whose RHS contains a Call nested inside an arithmetic
        expression must be preserved — any expression containing a Call may
        have side effects, not just a top-level Call."""

        @pl.program
        class Before:
            @pl.function
            def helper(self) -> pl.Scalar[pl.INT64]:
                return pl.const(0, pl.INT64)

            @pl.function
            def main(self):
                y: pl.Scalar[pl.INT64] = self.helper() + pl.const(1, pl.INT64)  # noqa: F841

        # Nested Call must still block removal.
        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Before)

    def test_drops_dead_scalar_inside_scope(self):
        """An unused scalar inside a ScopeStmt body is removed — DCE recurses
        into scope bodies, not just For/If/While.

        A Call-backed ``tensor.create`` anchors the scope so its body stays
        non-empty after DCE (an empty scope body is not representable in the
        DSL).
        """

        @pl.program
        class Before:
            @pl.function
            def main(self):
                with pl.at(level=pl.Level.CORE_GROUP):
                    dead: pl.Scalar[pl.INDEX] = 7  # noqa: F841
                    _t: pl.Tensor[[4], pl.FP32] = pl.tensor.create([4], dtype=pl.FP32)

        @pl.program
        class Expected:
            @pl.function
            def main(self):
                with pl.at(level=pl.Level.CORE_GROUP):
                    _t: pl.Tensor[[4], pl.FP32] = pl.tensor.create([4], dtype=pl.FP32)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)


# ============================================================================
# Fold A: collapse IfStmt when the analyzer can prove the condition.
# ============================================================================


class TestUnreachableBranchArithmetic:
    @pytest.mark.parametrize("ssa", [False, True])
    def test_inlined_zero_width_skips_division(self, ssa):
        """Issue #3114: inlining exposes a zero divisor in an unreachable branch."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.Inline)
            def lookup(self, query: pl.Scalar[pl.INDEX], width: pl.Scalar[pl.INDEX]) -> pl.Scalar[pl.INDEX]:
                owner = pl.cast(pl.const(-1, pl.INT64), pl.INDEX)
                if width > 0:
                    owner = query // width
                else:
                    owner = pl.cast(pl.const(0, pl.INT64), pl.INDEX)
                return owner

            @pl.function
            def main(self, query: pl.Scalar[pl.INDEX], destination: pl.Out[pl.Tensor[[1], pl.INDEX]]):
                width = pl.cast(pl.const(0, pl.INT64), pl.INDEX)
                owner = self.lookup(query, width)
                return pl.write(destination, [0], owner)

        if ssa:

            @pl.program
            class Expected:
                @pl.function
                def main(self, query: pl.Scalar[pl.INDEX], destination: pl.Out[pl.Tensor[[1], pl.INDEX]]):
                    return pl.write(destination, [0], pl.const(0, pl.INDEX))

        else:

            @pl.program
            class Expected:
                @pl.function
                def main(self, query: pl.Scalar[pl.INDEX], destination: pl.Out[pl.Tensor[[1], pl.INDEX]]):
                    # Pre-SSA multi-assignment bindings are deliberately not propagated.
                    value: pl.Scalar[pl.INDEX] = -1
                    value = 0
                    owner: pl.Scalar[pl.INDEX] = value
                    return pl.write(destination, [0], owner)

        before = passes.inline_functions()(Before)
        if ssa:
            before = passes.convert_to_ssa()(before)
        after = passes.simplify()(before)
        ir.assert_structural_equal(after, Expected)

    @pytest.mark.parametrize("ssa", [False, True])
    def test_true_condition_skips_else_division(self, ssa):
        """The unreachable else-body must be skipped just like an unreachable then-body."""

        @pl.program
        class Before:
            @pl.function
            def main(self, query: pl.Scalar[pl.INDEX], destination: pl.Out[pl.Tensor[[1], pl.INDEX]]):
                if True:
                    owner: pl.Scalar[pl.INDEX] = query
                else:
                    owner = query // pl.const(0, pl.INDEX)
                return pl.write(destination, [0], owner)

        @pl.program
        class Expected:
            @pl.function
            def main(self, query: pl.Scalar[pl.INDEX], destination: pl.Out[pl.Tensor[[1], pl.INDEX]]):
                owner: pl.Scalar[pl.INDEX] = query
                return pl.write(destination, [0], owner)

        before = passes.convert_to_ssa()(Before) if ssa else Before
        after = passes.simplify()(before)
        ir.assert_structural_equal(after, Expected)

    def test_false_condition_without_else_skips_modulo(self):
        """An unreachable expression must not be folded even when it has no users."""

        @pl.program
        class Before:
            @pl.function
            def main(self, query: pl.Scalar[pl.INDEX], destination: pl.Out[pl.Tensor[[1], pl.INDEX]]):
                if False:
                    _unused: pl.Scalar[pl.INDEX] = query % pl.const(0, pl.INDEX)
                return pl.write(destination, [0], query)

        @pl.program
        class Expected:
            @pl.function
            def main(self, query: pl.Scalar[pl.INDEX], destination: pl.Out[pl.Tensor[[1], pl.INDEX]]):
                return pl.write(destination, [0], query)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_loop_bounds_prove_division_unreachable(self):
        """Reachability includes analyzer proofs, not just literal boolean conditions."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INDEX]):
                for i in pl.range(8):
                    if i < 0:
                        bad: pl.Scalar[pl.INDEX] = i // pl.const(0, pl.INDEX)
                        pl.tensor.write(out, [i], bad)
                    pl.tensor.write(out, [i], i)

        @pl.program
        class Expected:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INDEX]):
                for i in pl.range(8):
                    pl.tensor.write(out, [i], i)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_outer_constraint_skips_nested_division(self):
        """An unknown outer condition can still prove its inner branch unreachable."""

        @pl.program
        class Before:
            @pl.function
            def main(self, query: pl.Scalar[pl.INDEX], out: pl.Tensor[[1], pl.INDEX]):
                if query > 0:
                    if query <= 0:
                        bad: pl.Scalar[pl.INDEX] = query // pl.const(0, pl.INDEX)
                        pl.tensor.write(out, [0], bad)
                    else:
                        pl.tensor.write(out, [0], query)
                else:
                    pl.tensor.write(out, [0], pl.const(0, pl.INDEX))

        @pl.program
        class Expected:
            @pl.function
            def main(self, query: pl.Scalar[pl.INDEX], out: pl.Tensor[[1], pl.INDEX]):
                if 0 < query:
                    pl.tensor.write(out, [0], query)
                else:
                    pl.tensor.write(out, [0], pl.const(0, pl.INDEX))

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    @pytest.mark.parametrize("take_then", [False, True])
    def test_reachable_zero_divisor_still_raises(self, take_then):
        """Skipping a dead branch must not suppress errors in the surviving branch."""

        @pl.program
        class Before:
            @pl.function
            def main(self, query: pl.Scalar[pl.INDEX], destination: pl.Out[pl.Tensor[[1], pl.INDEX]]):
                if take_then:
                    owner: pl.Scalar[pl.INDEX] = query // pl.const(0, pl.INDEX)
                else:
                    owner = query % pl.const(0, pl.INDEX)
                return pl.write(destination, [0], owner)

        message = "Floor division by zero" if take_then else "Floor modulo by zero"
        with pytest.raises(ValueError, match=message):
            passes.simplify()(Before)

    @pytest.mark.parametrize("take_then", [False, True])
    def test_effectful_yield_preserves_unvisited_branch(self, take_then):
        """A retained IfStmt must keep both bodies even when only one is visited."""
        if take_then:

            @pl.program
            class Before:
                @pl.function
                def main(self, query: pl.Scalar[pl.INDEX], t: pl.Tensor[[1], pl.INDEX]):
                    if True:
                        value = pl.yield_(pl.tensor.read(t, [0]))
                    else:
                        value = pl.yield_(query // pl.const(0, pl.INDEX))
                    return value

        else:

            @pl.program
            class Before:
                @pl.function
                def main(self, query: pl.Scalar[pl.INDEX], t: pl.Tensor[[1], pl.INDEX]):
                    if False:
                        value = pl.yield_(query // pl.const(0, pl.INDEX))
                    else:
                        value = pl.yield_(pl.tensor.read(t, [0]))
                    return value

        # Lifting the call would move its evaluation. Keep the IfStmt and leave
        # the unreachable zero division untouched, rather than folding it.
        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Before)

    @pytest.mark.parametrize("take_then", [False, True])
    @pytest.mark.parametrize("constant_alias", [False, True])
    def test_retained_dead_branch_preserves_pre_ssa_assignment(self, take_then, constant_alias):
        """Dead local definitions shadow enclosing aliases without folding arithmetic."""
        select_constant = constant_alias if take_then else not constant_alias

        @pl.program
        class Before:
            @pl.function
            def main(self, x: pl.Tensor[[1], pl.INDEX], q: pl.Scalar[pl.INDEX]):
                if select_constant:
                    alias = pl.yield_(pl.const(3, pl.INDEX))
                else:
                    alias = pl.yield_(q)
                if take_then:
                    result = pl.yield_(pl.tensor.read(x, [0]))
                else:
                    alias: pl.Scalar[pl.INDEX] = alias // pl.const(0, pl.INDEX)
                    pl.tensor.write(x, [0], alias)
                    result = pl.yield_(alias)
                return result

        # Swapping both IfStmts keeps the selected alias and effectful yield.
        before = Before if take_then else _swap_if_branches(Before)
        original = next(iter(before.functions.values()))
        first = ir.flatten_to_stmts(original.body)[0]
        assert isinstance(first, ir.IfStmt)
        target = first.return_vars[0]
        after = passes.simplify()(before)
        func = next(iter(after.functions.values()))
        branch = next(stmt for stmt in ir.flatten_to_stmts(func.body) if isinstance(stmt, ir.IfStmt))
        dead_body = branch.else_body if take_then else branch.then_body
        assert dead_body is not None
        statements = dead_body.stmts.stmts
        assignment = statements[0]
        assert isinstance(assignment, ir.AssignStmt)
        assert assignment.var is target
        assert isinstance(assignment.value, ir.FloorDiv)
        if constant_alias:
            assert isinstance(assignment.value.left, ir.ConstInt)
            assert assignment.value.left.value == 3
        else:
            assert assignment.value.left is func.params[1]
        assert isinstance(assignment.value.right, ir.ConstInt)
        assert assignment.value.right.value == 0
        write = statements[1]
        assert isinstance(write, ir.EvalStmt)
        assert isinstance(write.expr, ir.Call)
        assert write.expr.args[-1] is target
        yielded = dead_body
        assert yielded.yield_values[0] is target

    @pytest.mark.parametrize("take_then", [False, True])
    @pytest.mark.parametrize("constant_alias", [False, True])
    def test_retained_dead_branch_scopes_nested_definitions(self, take_then, constant_alias):
        """A nested branch definition cannot shadow the enclosing alias in its sibling."""
        select_constant = constant_alias if take_then else not constant_alias

        @pl.program
        class Before:
            @pl.function
            def main(self, x: pl.Tensor[[1], pl.INDEX], q: pl.Scalar[pl.INDEX], cond: pl.Scalar[pl.BOOL]):
                if select_constant:
                    alias = pl.yield_(pl.const(3, pl.INDEX))
                else:
                    alias = pl.yield_(q)
                if take_then:
                    result = pl.yield_(pl.tensor.read(x, [0]))
                else:
                    if cond:
                        alias = pl.const(5, pl.INDEX)
                        pl.tensor.write(x, [0], alias)
                    else:
                        pl.tensor.write(x, [0], alias)
                    result = pl.yield_(pl.const(0, pl.INDEX))
                return result

        before = Before if take_then else _swap_if_branches(Before)
        properties = passes.IRPropertySet()
        properties.insert(passes.IRProperty.UseAfterDef)
        assert not passes.PropertyVerifierRegistry.verify(properties, before)
        after = passes.simplify()(before)
        diagnostics = passes.PropertyVerifierRegistry.verify(properties, after)
        assert not diagnostics, [diagnostic.message for diagnostic in diagnostics]
        func = next(iter(after.functions.values()))
        outer = next(stmt for stmt in ir.flatten_to_stmts(func.body) if isinstance(stmt, ir.IfStmt))
        dead_body = outer.else_body if take_then else outer.then_body
        assert dead_body is not None
        inner = next(stmt for stmt in dead_body.stmts.stmts if isinstance(stmt, ir.IfStmt))
        sibling = inner.else_body
        assert sibling is not None
        write = sibling.stmts.stmts[0]
        assert isinstance(write, ir.EvalStmt)
        assert isinstance(write.expr, ir.Call)
        value = write.expr.args[-1]
        if constant_alias:
            assert isinstance(value, ir.ConstInt) and value.value == 3
        else:
            assert value is func.params[1]

    @pytest.mark.parametrize("take_then", [False, True])
    def test_retained_dead_branch_preserves_nested_return_definition(self, take_then):
        """Merged branch results shadow outer aliases only after both bodies are visited."""

        @pl.program
        class Before:
            @pl.function
            def main(self, x: pl.Tensor[[1], pl.INDEX], cond: pl.Scalar[pl.BOOL]):
                if take_then:
                    alias = pl.yield_(pl.const(3, pl.INDEX))
                else:
                    alias = pl.yield_(pl.const(4, pl.INDEX))
                if take_then:
                    result = pl.yield_(pl.tensor.read(x, [0]))
                else:
                    if cond:
                        alias = pl.yield_(pl.const(5, pl.INDEX))
                    else:
                        alias = pl.yield_(alias)
                    pl.tensor.write(x, [0], alias)
                    result = pl.yield_(alias)
                return result

        before = Before if take_then else _swap_if_branches(Before)
        properties = passes.IRPropertySet()
        properties.insert(passes.IRProperty.UseAfterDef)
        assert not passes.PropertyVerifierRegistry.verify(properties, before)
        after = passes.simplify()(before)
        diagnostics = passes.PropertyVerifierRegistry.verify(properties, after)
        assert not diagnostics, [diagnostic.message for diagnostic in diagnostics]
        func = next(iter(after.functions.values()))
        outer = next(stmt for stmt in ir.flatten_to_stmts(func.body) if isinstance(stmt, ir.IfStmt))
        dead_body = outer.else_body if take_then else outer.then_body
        assert dead_body is not None
        statements = dead_body.stmts.stmts
        inner, write = statements
        yielded = dead_body
        assert isinstance(inner, ir.IfStmt)
        assert isinstance(write, ir.EvalStmt) and isinstance(write.expr, ir.Call)
        assert isinstance(yielded, ir.ControlFlowBody)
        assert write.expr.args[-1] is inner.return_vars[0]
        assert yielded.yield_values[0] is inner.return_vars[0]

    @pytest.mark.parametrize("loop_kind", ["for", "while"])
    @pytest.mark.parametrize("take_then", [False, True])
    @pytest.mark.parametrize("constant_alias", [False, True])
    @pytest.mark.parametrize("return_alias", [False, True])
    def test_retained_dead_branch_scopes_loop_definitions(
        self, loop_kind, take_then, constant_alias, return_alias
    ):
        """Loop-body shadows expire before result definitions become visible."""
        select_constant = constant_alias if take_then else not constant_alias
        header = (
            "for i, (carry,) in pl.range(2, init_values=(alias,)):"
            if loop_kind == "for"
            else "for (carry,) in pl.while_(init_values=(alias,)):"
        )
        condition = "                pl.cond(carry < 5)\n" if loop_kind == "while" else ""
        result_name = "alias" if return_alias else "loop_result"
        Before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function
    def main(self, x: pl.Tensor[[1], pl.INDEX], q: pl.Scalar[pl.INDEX]):
        if {select_constant}:
            alias = pl.yield_(pl.const(3, pl.INDEX))
        else:
            alias = pl.yield_(q)
        if {take_then}:
            result = pl.yield_(pl.tensor.read(x, [0]))
        else:
            {header}
{condition}                alias = pl.const(5, pl.INDEX)
                pl.tensor.write(x, [0], alias)
                {result_name} = pl.yield_(carry + 1)
            pl.tensor.write(x, [0], alias)
            result = pl.yield_({result_name})
        return result
""")
        before = Before if take_then else _swap_if_branches(Before)
        properties = passes.IRPropertySet()
        properties.insert(passes.IRProperty.UseAfterDef)
        assert not passes.PropertyVerifierRegistry.verify(properties, before)
        after = passes.simplify()(before)
        diagnostics = passes.PropertyVerifierRegistry.verify(properties, after)
        assert not diagnostics, [diagnostic.message for diagnostic in diagnostics]
        func = next(iter(after.functions.values()))
        outer = next(stmt for stmt in ir.flatten_to_stmts(func.body) if isinstance(stmt, ir.IfStmt))
        dead_body = outer.else_body if take_then else outer.then_body
        assert dead_body is not None
        loop, write = dead_body.stmts.stmts
        yielded = dead_body
        assert isinstance(loop, (ir.ForStmt, ir.WhileStmt))
        assert isinstance(write, ir.EvalStmt) and isinstance(write.expr, ir.Call)
        assert isinstance(yielded, ir.ControlFlowBody)
        assert yielded.yield_values[0] is loop.return_vars[0]
        initial = loop.iter_args[0].initValue
        if constant_alias:
            assert isinstance(initial, ir.ConstInt) and initial.value == 3
        else:
            assert initial is func.params[1]
        value = write.expr.args[-1]
        if return_alias:
            assert value is loop.return_vars[0]
        elif constant_alias:
            assert isinstance(value, ir.ConstInt) and value.value == 3
        else:
            assert value is func.params[1]

    @pytest.mark.parametrize("loop_kind", ["for", "while"])
    def test_retained_dead_branch_preserves_loop_leak_mode(self, loop_kind):
        """Pre-SSA loops without result variables keep body definitions visible afterward."""
        header = "for i in pl.range(2):" if loop_kind == "for" else "while flag:"
        Before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function
    def main(self, x: pl.Tensor[[1], pl.INDEX], flag: pl.Scalar[pl.BOOL]):
        if True:
            alias = pl.yield_(pl.const(3, pl.INDEX))
        else:
            alias = pl.yield_(pl.const(4, pl.INDEX))
        if True:
            result = pl.yield_(pl.tensor.read(x, [0]))
        else:
            {header}
                alias = pl.const(5, pl.INDEX)
                pl.tensor.write(x, [0], alias)
            result = pl.yield_(alias)
        return result
""")
        properties = passes.IRPropertySet()
        properties.insert(passes.IRProperty.UseAfterDef)
        assert not passes.PropertyVerifierRegistry.verify(properties, Before)
        after = passes.simplify()(Before)
        diagnostics = passes.PropertyVerifierRegistry.verify(properties, after)
        assert not diagnostics, [diagnostic.message for diagnostic in diagnostics]
        func = next(iter(after.functions.values()))
        outer = next(stmt for stmt in ir.flatten_to_stmts(func.body) if isinstance(stmt, ir.IfStmt))
        assert outer.has_else()
        (loop,) = outer.else_body.stmts.stmts
        yielded = outer.else_body
        assert isinstance(loop, (ir.ForStmt, ir.WhileStmt))
        assert not loop.return_vars
        assignment = loop.body.stmts.stmts[0]
        assert isinstance(assignment, ir.AssignStmt)
        assert isinstance(yielded, ir.ControlFlowBody)
        assert yielded.yield_values[0] is assignment.var

    @pytest.mark.parametrize("take_then", [False, True])
    @pytest.mark.parametrize("depth", [1, 8])
    def test_retained_dead_branch_preserves_escaping_retyped_binder(self, take_then, depth):
        """Result-free nested ifs expose rebuilt identities without exporting value aliases."""
        nested = "\n".join(f"{' ' * (12 + 4 * i)}if True:" for i in range(depth))
        assignment = f"{' ' * (12 + 4 * depth)}alias = view"
        Before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function
    def main(self, x: pl.Tensor[[8, 4], pl.FP32]):
        view = pl.tensor.view(x, layout=pl.TensorLayout.ND)
        if {take_then}:
            value = pl.yield_(pl.tensor.read(x, [0, 0]))
        else:
{nested}
{assignment}
            value = pl.yield_(pl.tensor.read(alias, [0, 0]))
        return value
""")
        before = Before if take_then else _swap_if_branches(Before)
        properties = passes.IRPropertySet()
        properties.insert(passes.IRProperty.UseAfterDef)
        properties.insert(passes.IRProperty.AssignTypeSymmetry)
        assert not passes.PropertyVerifierRegistry.verify(properties, before)
        after = passes.simplify()(before)
        diagnostics = passes.PropertyVerifierRegistry.verify(properties, after)
        assert not diagnostics, [diagnostic.message for diagnostic in diagnostics]
        func = next(iter(after.functions.values()))
        outer = next(stmt for stmt in ir.flatten_to_stmts(func.body) if isinstance(stmt, ir.IfStmt))
        dead_body = outer.else_body if take_then else outer.then_body
        assert dead_body is not None
        (nested_if,) = dead_body.stmts.stmts
        yielded = dead_body
        body = nested_if
        for _ in range(depth):
            assert isinstance(body, ir.IfStmt)
            body = body.then_body.stmts.stmts[0]
        assert isinstance(body, ir.AssignStmt)
        assert isinstance(yielded, ir.ControlFlowBody) and isinstance(yielded.yield_values[0], ir.Call)
        assert yielded.yield_values[0].args[0] is body.var
        ir.assert_structural_equal(body.var.type, func.params[0].type)

    @pytest.mark.parametrize("take_then", [False, True])
    @pytest.mark.parametrize("prior_definition", ["folded_constant", "folded_variable", "assignment"])
    def test_retained_if_result_shadows_pre_ssa_value(self, take_then, prior_definition):
        """A retained result definition replaces earlier aliases and analyzer bindings."""
        old_value = "q" if prior_definition == "folded_variable" else "pl.const(3, pl.INDEX)"
        prefix = (
            "        result = pl.const(3, pl.INDEX)"
            if prior_definition == "assignment"
            else f"""        if {take_then}:
            result = pl.yield_({old_value})
        else:
            result = pl.yield_(pl.const(4, pl.INDEX))"""
        )
        Before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function
    def main(self, x: pl.Tensor[[1], pl.INDEX], q: pl.Scalar[pl.INDEX]):
{prefix}
        if {take_then}:
            result = pl.yield_(pl.tensor.read(x, [0]))
        else:
            result = pl.yield_(q // pl.const(0, pl.INDEX))
        return result
""")
        before = Before if take_then else _swap_if_branches(Before)
        func = next(iter(before.functions.values()))
        first, second, _ = ir.flatten_to_stmts(func.body)
        assert isinstance(first, (ir.IfStmt, ir.AssignStmt))
        assert isinstance(second, ir.IfStmt)
        original = first.var if isinstance(first, ir.AssignStmt) else first.return_vars[0]
        reused = second.return_vars[0]

        class ReuseResult(ir.IRMutator):
            def visit_var(self, op):
                return original if op is reused else op

        # Yield syntax normally creates distinct result identities; explicitly
        # share one to exercise legal pre-SSA rebinding.
        before = ReuseResult().visit_program(before)
        properties = passes.IRPropertySet()
        properties.insert(passes.IRProperty.UseAfterDef)
        assert not passes.PropertyVerifierRegistry.verify(properties, before)
        # The DSL parser creates a fresh result Var for each yield, so this
        # deliberately shared pre-SSA identity cannot roundtrip through text.
        # Keep property verification enabled for the actual transform.
        with passes.PassContext([passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)]):
            after = passes.simplify()(before)
        diagnostics = passes.PropertyVerifierRegistry.verify(properties, after)
        assert not diagnostics, [diagnostic.message for diagnostic in diagnostics]
        func = next(iter(after.functions.values()))
        statements = ir.flatten_to_stmts(func.body)
        retained = next(stmt for stmt in statements if isinstance(stmt, ir.IfStmt))
        returned = statements[-1]
        assert isinstance(returned, ir.ReturnStmt)
        assert returned.value[0] is retained.return_vars[0]
        assert retained.return_vars[0] is not func.params[1]

    @pytest.mark.parametrize("take_then", [False, True])
    def test_retained_dead_multi_assignment_verifies_after_ssa(self, take_then):
        """Shared pre-SSA binders are exempt from type symmetry until SSA splits them."""

        @pl.program
        class Before:
            @pl.function
            def main(self, x: pl.Tensor[[8, 4], pl.FP32], q: pl.Scalar[pl.INDEX]):
                view = pl.tensor.view(x, layout=pl.TensorLayout.ND)
                if take_then:
                    result = pl.yield_(pl.tensor.read(x, [0, 0]))
                else:
                    alias = view
                    pl.tensor.read(alias, [0, 0])
                    alias = view
                    bad = q // pl.const(0, pl.INDEX)
                    result = pl.yield_(pl.tensor.read(alias, [bad, 0]))
                return result

        before = Before if take_then else _swap_if_branches(Before)
        func = next(iter(before.functions.values()))
        outer = next(stmt for stmt in ir.flatten_to_stmts(func.body) if isinstance(stmt, ir.IfStmt))
        dead_body = outer.else_body if take_then else outer.then_body
        assert dead_body is not None
        definitions = [
            stmt.var
            for stmt in dead_body.stmts.stmts
            if isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint == "alias"
        ]
        assert len(definitions) == 2

        class ReuseAlias(ir.IRMutator):
            def visit_var(self, op):
                return definitions[0] if op is definitions[1] else op

        before = ReuseAlias().visit_program(before)
        properties = passes.IRPropertySet()
        properties.insert(passes.IRProperty.UseAfterDef)
        properties.insert(passes.IRProperty.AssignTypeSymmetry)
        assert not passes.PropertyVerifierRegistry.verify(properties, before)
        after = passes.simplify()(before)
        assert not passes.PropertyVerifierRegistry.verify(properties, after)
        converted = passes.convert_to_ssa()(after)
        properties.insert(passes.IRProperty.SSAForm)
        diagnostics = passes.PropertyVerifierRegistry.verify(properties, converted)
        assert not diagnostics, [diagnostic.message for diagnostic in diagnostics]

    @pytest.mark.parametrize("take_then", [False, True])
    def test_retained_dead_branch_parameter_rebind_keeps_sibling_identity(self, take_then):
        """A parameter's entry definition prevents branch-local RHS retyping."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                x: pl.Tensor[[8, 4], pl.FP32],
                p: pl.Tensor[[8, 4], pl.FP32, pl.TensorView(stride=[4, 1], layout=pl.TensorLayout.ND)],
                q: pl.Scalar[pl.INDEX],
            ):
                view = pl.tensor.view(x, layout=pl.TensorLayout.ND)
                if take_then:
                    result = pl.yield_(pl.tensor.read(x, [0, 0]))
                else:
                    if q > 0:
                        p = view
                    else:
                        pl.tensor.read(p, [0, 0])
                    result = pl.yield_(pl.tensor.read(p, [0, 0]))
                return result

        before = Before if take_then else _swap_if_branches(Before)
        func = next(iter(before.functions.values()))
        outer = next(stmt for stmt in ir.flatten_to_stmts(func.body) if isinstance(stmt, ir.IfStmt))
        dead_body = outer.else_body if take_then else outer.then_body
        assert dead_body is not None
        nested = dead_body.stmts.stmts[0]
        assert isinstance(nested, ir.IfStmt)
        assignment = nested.then_body.stmts.stmts[0]
        assert isinstance(assignment, ir.AssignStmt)
        assert assignment.var is func.params[1]
        properties = passes.IRPropertySet()
        properties.insert(passes.IRProperty.UseAfterDef)
        properties.insert(passes.IRProperty.AssignTypeSymmetry)
        assert not passes.PropertyVerifierRegistry.verify(properties, before)
        after = passes.simplify()(before)
        diagnostics = passes.PropertyVerifierRegistry.verify(properties, after)
        assert not diagnostics, [diagnostic.message for diagnostic in diagnostics]
        func = next(iter(after.functions.values()))
        outer = next(stmt for stmt in ir.flatten_to_stmts(func.body) if isinstance(stmt, ir.IfStmt))
        dead_body = outer.else_body if take_then else outer.then_body
        assert dead_body is not None
        nested = dead_body.stmts.stmts[0]
        assert isinstance(nested, ir.IfStmt) and nested.has_else()
        assignment = nested.then_body.stmts.stmts[0]
        assert isinstance(assignment, ir.AssignStmt) and assignment.var is func.params[1]
        read = nested.else_body.stmts.stmts[0]
        assert isinstance(read, ir.EvalStmt) and isinstance(read.expr, ir.Call)
        assert read.expr.args[0] is func.params[1]

    @pytest.mark.parametrize("take_then", [False, True])
    def test_retained_dead_branch_remaps_rebuilt_loop_carry(self, take_then):
        """Skipped arithmetic and dependent types must use the rebuilt loop binder."""

        @pl.program
        class Before:
            @pl.function
            def main(self, t: pl.Tensor[[2], pl.INDEX]):
                for i, (carry,) in pl.range(2, init_values=(pl.const(1, pl.INDEX) + pl.const(1, pl.INDEX),)):
                    if take_then:
                        value = pl.yield_(pl.tensor.read(t, [i]))
                    else:
                        dead: pl.Tensor[[carry], pl.INDEX] = pl.tensor.create([carry], dtype=pl.INDEX)
                        pl.tensor.read(dead, [0])
                        value = pl.yield_(carry // pl.const(0, pl.INDEX))
                    result = pl.yield_(value)
                return result

        # Swap the bodies for false so the selected yield always contains a call.
        before = Before if take_then else _swap_if_branches(Before)

        properties = passes.IRPropertySet()
        properties.insert(passes.IRProperty.SSAForm)
        properties.insert(passes.IRProperty.UseAfterDef)
        assert not passes.PropertyVerifierRegistry.verify(properties, before)
        after = passes.simplify()(before)
        diagnostics = passes.PropertyVerifierRegistry.verify(properties, after)
        assert not diagnostics, [diagnostic.message for diagnostic in diagnostics]
        reparsed = pl.parse_program(ir.python_print(after))
        ir.assert_structural_equal(reparsed, after)

        func = next(iter(after.functions.values()))
        loop = next(stmt for stmt in ir.flatten_to_stmts(func.body) if isinstance(stmt, ir.ForStmt))
        branch = next(stmt for stmt in loop.body.stmts.stmts if isinstance(stmt, ir.IfStmt))
        dead_body = branch.else_body if take_then else branch.then_body
        assert dead_body is not None
        statements = dead_body.stmts.stmts
        allocation = next(stmt for stmt in statements if isinstance(stmt, ir.AssignStmt))
        assert isinstance(allocation.var.type, ir.TensorType)
        assert allocation.var.type.shape[0].same_as(loop.iter_args[0])
        yielded = dead_body
        assert isinstance(yielded.yield_values[0], ir.FloorDiv)
        assert yielded.yield_values[0].left.same_as(loop.iter_args[0])
        assert (
            isinstance(yielded.yield_values[0].right, ir.ConstInt)
            and yielded.yield_values[0].right.value == 0
        )

    @pytest.mark.parametrize("take_then", [False, True])
    def test_retained_dead_branch_propagates_retyped_aliases(self, take_then):
        """An outer identity view changes the types of dead-branch alias chains."""

        @pl.program
        class Before:
            @pl.function
            def main(self, x: pl.Tensor[[8, 4], pl.FP32]):
                view = pl.tensor.view(x, layout=pl.TensorLayout.ND)
                if take_then:
                    value = pl.yield_(pl.tensor.read(x, [0, 0]))
                else:
                    alias = view
                    second = alias
                    value = pl.yield_(pl.tensor.read(second, [0, 0]))
                return value

        @pl.program
        class Expected:
            @pl.function
            def main(self, x: pl.Tensor[[8, 4], pl.FP32]):
                view: pl.Tensor[[8, 4], pl.FP32] = x
                if take_then:
                    value = pl.yield_(pl.tensor.read(x, [0, 0]))
                else:
                    alias: pl.Tensor[[8, 4], pl.FP32] = view
                    second: pl.Tensor[[8, 4], pl.FP32] = alias
                    value = pl.yield_(pl.tensor.read(second, [0, 0]))
                return value

        before = Before if take_then else _swap_if_branches(Before)
        expected = Expected if take_then else _swap_if_branches(Expected)
        after = passes.simplify()(before)
        ir.assert_structural_equal(after, expected)
        properties = passes.IRPropertySet()
        for prop in (
            passes.IRProperty.AssignTypeSymmetry,
            passes.IRProperty.SSAForm,
            passes.IRProperty.UseAfterDef,
        ):
            properties.insert(prop)
        diagnostics = passes.PropertyVerifierRegistry.verify(properties, after)
        assert not diagnostics, [diagnostic.message for diagnostic in diagnostics]
        ir.assert_structural_equal(pl.parse_program(ir.python_print(after)), after)

    @pytest.mark.parametrize("take_then", [False, True])
    def test_retained_dead_branch_remaps_distributed_window(self, take_then):
        """A dead view must name the domain's rebuilt slot in its Var and Call types."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.Orchestration)
            def chip(self, data: pld.DistributedTensor[[64], pl.FP32]):
                return data

            @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
            def host(self, x: pl.Tensor[[1], pl.INDEX]):
                buffer = pld.alloc_window_buffer(pl.const(128, pl.INDEX) + pl.const(128, pl.INDEX))
                if take_then:
                    value = pl.yield_(pl.tensor.read(x, [0]))
                else:
                    view = pld.window(buffer, [64], dtype=pl.FP32)
                    self.chip(view, device=0)
                    value = pl.yield_(pl.const(0, pl.INDEX))
                return value

        before = Before if take_then else _swap_if_branches(Before)
        # Materialization adds WindowBuffer identities shared by domain slots and
        # view types. Simplify folds the size and must preserve that sharing even
        # in a branch whose arithmetic is deliberately not visited.
        instruments: list[passes.PassInstrument] = [
            passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)
        ]
        with passes.PassContext(instruments):
            materialized = passes.materialize_comm_domain_scopes()(before)
            after = passes.simplify()(materialized)
        host = next(func for func in after.functions.values() if func.name == "host")
        scope = next(
            stmt for stmt in ir.flatten_to_stmts(host.body) if isinstance(stmt, ir.CommDomainScopeStmt)
        )
        branch = next(stmt for stmt in ir.flatten_to_stmts(scope.body) if isinstance(stmt, ir.IfStmt))
        dead_body = branch.else_body if take_then else branch.then_body
        assert dead_body is not None
        view = next(stmt for stmt in dead_body.stmts.stmts if isinstance(stmt, ir.AssignStmt))
        assert len(scope.slots) == 1
        assert isinstance(scope.slots[0].size, ir.ConstInt) and scope.slots[0].size.value == 256
        for view_type in (view.var.type, view.value.type):
            assert isinstance(view_type, ir.DistributedTensorType)
            assert view_type.window_buffer is scope.slots[0]

    def test_unknown_condition_still_checks_else(self):
        """An unproven branch remains potentially reachable and must be simplified."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                query: pl.Scalar[pl.INDEX],
                cond: pl.Scalar[pl.BOOL],
                destination: pl.Out[pl.Tensor[[1], pl.INDEX]],
            ):
                if cond:
                    owner: pl.Scalar[pl.INDEX] = query
                else:
                    owner = query // pl.const(0, pl.INDEX)
                return pl.write(destination, [0], owner)

        with pytest.raises(ValueError, match="Floor division by zero"):
            passes.simplify()(Before)


class TestConstantIfCollapse:
    def test_always_true_keeps_then_drops_else(self):
        """`if i < 100` with i ∈ [0, 8): analyzer proves true, then-body lifted."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INDEX]):
                for i in pl.range(8):
                    if i < 100:
                        y: pl.Scalar[pl.INDEX] = i + 1
                        pl.tensor.write(out, [i], y)
                    else:
                        z: pl.Scalar[pl.INDEX] = 99
                        pl.tensor.write(out, [i], z)

        @pl.program
        class Expected:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INDEX]):
                for i in pl.range(8):
                    y: pl.Scalar[pl.INDEX] = i + 1
                    pl.tensor.write(out, [i], y)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_always_false_keeps_else(self):
        """`if i == -1` with i ∈ [0, 8): analyzer proves false, else-body lifted.

        Mirrors the qwen3 paged-attention pattern where a chunked-loop guard
        becomes statically dead after constant propagation.
        """

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INDEX]):
                for i in pl.range(0, 8, 2):
                    if i == -1:
                        y: pl.Scalar[pl.INDEX] = 99
                        pl.tensor.write(out, [i], y)
                    else:
                        y2: pl.Scalar[pl.INDEX] = i + 1
                        pl.tensor.write(out, [i], y2)

        @pl.program
        class Expected:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INDEX]):
                for i in pl.range(0, 8, 2):
                    y2: pl.Scalar[pl.INDEX] = i + 1
                    pl.tensor.write(out, [i], y2)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_always_false_no_else_drops_if_entirely(self):
        """`if i == -1` with no else and i ∈ [0, 8): the whole IfStmt vanishes.

        Fold A's always-false / no-else / empty-return_vars edge case
        (simplify_pass.cpp:462-469): when the condition is provably false and
        there is no else branch, the kept branch is an empty body
        (``loop_repair::MakeBody({})``) — the IfStmt is dropped entirely rather
        than collapsed to a branch. The surrounding loop keeps only its other
        statement (here the trailing unconditional write), since an empty
        for-body is not representable in the DSL.
        """

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INDEX]):
                for i in pl.range(0, 8, 2):
                    if i == -1:
                        y: pl.Scalar[pl.INDEX] = 99
                        pl.tensor.write(out, [i], y)
                    pl.tensor.write(out, [i], i)

        @pl.program
        class Expected:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INDEX]):
                for i in pl.range(0, 8, 2):
                    pl.tensor.write(out, [i], i)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_always_false_via_loop_affine_scalar(self):
        """A dead `if` guarded by a scalar bound to a loop-affine expression folds.

        `off = i * 256 + 256` with i ∈ [0, 8) gives off ∈ [256, ...], so
        `off == 0` is statically false and the else branch is kept.

        Regression for the qwen3 down_proj chunk guard `if o0__ssa_v2_1 == 0`
        that survived Simplify: the pass only registered *constant* scalar
        bindings (so a symbolic affine RHS was never analyzed), and
        MultiAssignCollector flagged every loop-body assignment as unsafe.
        `off` is bound for ConstIntBound analysis only — not substituted — so
        a surviving use of it would still print as `off`.
        """

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INDEX]):
                for i in pl.range(0, 8, 2):
                    off: pl.Scalar[pl.INDEX] = i * 256 + 256
                    if off == 0:
                        y: pl.Scalar[pl.INDEX] = 99
                        pl.tensor.write(out, [i], y)
                    else:
                        y2: pl.Scalar[pl.INDEX] = i + 1
                        pl.tensor.write(out, [i], y2)

        # `off` becomes dead once the always-false branch is dropped, so scalar
        # DCE removes it. `y2 = i + 1` is symbolic and inside the loop, so it is
        # bound for analysis only and kept as a scalar (not inlined).
        @pl.program
        class Expected:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INDEX]):
                for i in pl.range(0, 8, 2):
                    y2: pl.Scalar[pl.INDEX] = i + 1
                    pl.tensor.write(out, [i], y2)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_materialized_subblock_index_preserves_result_bound(self):
        """A call's result range still simplifies the ragged split-AIV extent."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[1], pl.INDEX]):
                lane: pl.Scalar[pl.INDEX] = pl.tile.get_subblock_idx()
                extent: pl.Scalar[pl.INDEX] = pl.min(pl.max(5 - lane * 8, 0), 8)
                pl.tensor.write(out, [0], extent)

        @pl.program
        class Expected:
            @pl.function
            def main(self, out: pl.Tensor[[1], pl.INDEX]):
                lane: pl.Scalar[pl.INDEX] = pl.tile.get_subblock_idx()
                extent: pl.Scalar[pl.INDEX] = pl.max(5 - lane * 8, 0)
                pl.tensor.write(out, [0], extent)

        # The query stays at its original site. Only the later expression uses
        # its nonnegative result contract to remove the redundant upper clamp.
        ir.assert_structural_equal(passes.simplify()(Before), Expected)

    def test_leaf_index_parameter_keeps_its_guard(self):
        """A leaf INDEX *parameter* is not non-negative, so its guard survives.

        Nothing here proves `a >= 0`. `a` is a runtime scalar the caller
        supplies, `INDEX` is a signed type — codegen emits `arith.cmpi slt` for
        it — and being unassigned only means the analyzer never saw a value, not
        that the value is non-negative. Folding `if a < 0` away would silently
        change what the kernel computes for `a = -1`: the program writes `b`,
        the folded one writes `a`.

        Non-negativity has to come from somewhere real — an explicit binding, a
        loop's constant start, or the extent rule the shape proofs opt into —
        never from the dtype.
        """

        @pl.program
        class Before:
            @pl.function
            def main(self, a: pl.Scalar[pl.INDEX], b: pl.Scalar[pl.INDEX], out: pl.Tensor[[1], pl.INDEX]):
                if a < 0:
                    pl.tensor.write(out, [0], b)
                else:
                    pl.tensor.write(out, [0], a)

        after = passes.simplify()(Before)
        # Unchanged: both arms, and the guard between them, are still reachable.
        ir.assert_structural_equal(after, Before)

    def test_derived_index_scalar_keeps_negative_range_guard(self):
        """A *derived* INDEX scalar takes its range from its RHS, not the dtype default.

        `idx = a - b` is negative whenever `b > a`, so `if idx < 0` is a live
        guard. `BindScalarBound` must record the derived range instead of
        intersecting it with the INDEX default `[0, +inf)` — that intersection
        deletes a reachable negative range and folds the guard away as
        statically false (issue #2500).
        """

        @pl.program
        class Before:
            @pl.function
            def main(self, a: pl.Scalar[pl.INDEX], b: pl.Scalar[pl.INDEX], out: pl.Tensor[[1], pl.INDEX]):
                idx: pl.Scalar[pl.INDEX] = a - b
                if idx < 0:
                    pl.tensor.write(out, [0], a)
                else:
                    pl.tensor.write(out, [0], idx)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Before)

    def test_nested_guard_on_derived_index_scalar_is_preserved(self):
        """Nested `if pos >= 0: if pos < N:` keeps both guards (issue #2500).

        The outer guard is the only thing keeping a negative offset out of the
        inner body. Proving it statically true left the upper-bound check
        standing alone, which a negative `pos` passes — the read then went
        ahead against a clamped offset and the kernel silently returned wrong
        data. Both `IfStmt`s must survive.
        """

        @pl.program
        class Before:
            @pl.function
            def main(self, base: pl.Scalar[pl.INDEX], out: pl.Tensor[[1], pl.INDEX]):
                pos: pl.Scalar[pl.INDEX] = base - 1
                if pos >= 0:
                    if pos < 8:
                        pl.tensor.write(out, [0], pos)

        # Both guards survive; the outer one is only canonicalized `Ge` -> `Le`.
        @pl.program
        class Expected:
            @pl.function
            def main(self, base: pl.Scalar[pl.INDEX], out: pl.Tensor[[1], pl.INDEX]):
                pos: pl.Scalar[pl.INDEX] = base - 1
                if 0 <= pos:
                    if pos < 8:
                        pl.tensor.write(out, [0], pos)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_narrow_floormod_keeps_reachable_negative_branch(self):
        """INT8 253 is -3 at runtime, so x=1 reaches the negative-remainder arm.

        IntSet must not use the raw positive literal to prove the remainder
        non-negative and discard the observable write in the else branch.
        """

        @pl.program
        class Before:
            @pl.function
            def main(self, x: pl.Scalar[pl.INT8], out: pl.Tensor[[1], pl.INT8]):
                if x % pl.const(253, pl.INT8) >= pl.const(0, pl.INT8):
                    pl.tensor.write(out, [0], pl.const(11, pl.INT8))
                else:
                    pl.tensor.write(out, [0], pl.const(22, pl.INT8))

        @pl.program
        class Expected:
            @pl.function
            def main(self, x: pl.Scalar[pl.INT8], out: pl.Tensor[[1], pl.INT8]):
                if pl.const(0, pl.INT8) <= x % pl.const(253, pl.INT8):
                    pl.tensor.write(out, [0], pl.const(11, pl.INT8))
                else:
                    pl.tensor.write(out, [0], pl.const(22, pl.INT8))

        after = passes.simplify()(Before)
        # Preserve the FloorMod condition and both writes, allowing Ge -> Le.
        ir.assert_structural_equal(after, Expected)

    def test_keeps_unprovable_condition(self):
        """`if i == 0` with i ∈ [0, 8): polarity unknown — IfStmt preserved."""

        @pl.program
        class Before:
            @pl.function
            def main(self, out: pl.Tensor[[8], pl.INDEX]):
                for i in pl.range(8):
                    if i == 0:
                        a: pl.Scalar[pl.INDEX] = i + 1
                        pl.tensor.write(out, [i], a)
                    else:
                        b: pl.Scalar[pl.INDEX] = i + 2
                        pl.tensor.write(out, [i], b)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Before)


# ============================================================================
# Fold B: collapse a pure ForStmt with provable trip count 0 or 1.
# ============================================================================


class TestSingleTripLoopCollapse:
    def test_single_iteration_preserves_enclosing_loop_carry(self):
        """Lifting sibling inner loops must keep the outer tensor carry bound (#2955)."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, source: pl.Tensor[[8], pl.FP32], destination: pl.Out[pl.Tensor[[8], pl.FP32]]
            ) -> pl.Tensor[[8], pl.FP32]:
                for layer, (x,) in pl.range(2, init_values=(source,)):
                    for c, (first_iter,) in pl.range(0, 8, 16, init_values=(x,)):
                        first_value = pl.add(x, x)
                        first = pl.yield_(first_value)
                    for c, (second_iter,) in pl.range(0, 8, 16, init_values=(first,)):
                        second_value = pl.add(x, second_iter)
                        second = pl.yield_(second_value)
                    result = pl.yield_(second)
                return pl.assemble(destination, result, [0])

        @pl.program
        class Expected:
            @pl.function
            def main(
                self, source: pl.Tensor[[8], pl.FP32], destination: pl.Out[pl.Tensor[[8], pl.FP32]]
            ) -> pl.Tensor[[8], pl.FP32]:
                for layer, (x,) in pl.range(2, init_values=(source,)):
                    first = pl.add(x, x)
                    second = pl.add(x, first)
                    result = pl.yield_(second)
                return pl.assemble(destination, result, [0])

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_single_iteration_lifts_body(self):
        """`for _i in pl.range(1)`: trip 1, body lifted to function level.

        Body holds a tensor.create so a Call-backed AssignStmt anchors the
        lifted body — DCE preserves Call assignments, which keeps the body's
        only stmt observable for structural equality.
        """

        @pl.program
        class Before:
            @pl.function
            def main(self):
                for _i in pl.range(1):
                    _t: pl.Tensor[[16], pl.FP32] = pl.tensor.create([16], dtype=pl.FP32)

        @pl.program
        class Expected:
            @pl.function
            def main(self):
                _t: pl.Tensor[[16], pl.FP32] = pl.tensor.create([16], dtype=pl.FP32)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_zero_trip_loop_drops_body_no_return_vars(self):
        """`for _i in pl.range(0, 0)`: trip 0 with no return vars collapses to
        an empty body.

        Fold B's zero-trip branch (simplify_pass.cpp:272-281) proves
        ``stop <= start`` for ``pl.range(0, 0)`` (step 1, so ``CanProveGreaterEqual
        (step, 1)`` holds), then emits one ``AssignStmt(return_vars[i], init)``
        per return var and drops the body. With an empty ``return_vars_`` the
        emitted vector is empty, so ``loop_repair::MakeBody({})`` yields an
        empty body and the whole loop vanishes — leaving the function body
        empty (the Call-backed ``tensor.create`` inside the dead loop is
        discarded with the body, since the body never executes).
        """

        @pl.program
        class Before:
            @pl.function
            def main(self):
                for _i in pl.range(0, 0):
                    _t: pl.Tensor[[16], pl.FP32] = pl.tensor.create([16], dtype=pl.FP32)

        @pl.program
        class Expected:
            @pl.function
            def main(self):
                pass

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_zero_trip_return_var_keeps_the_unfolded_init_type(self):
        """The zero-trip fold emits ``acc_next = x``. Folding ``N + 0`` in the
        return var's type would leave it unequal to the parameter, whose type
        Simplify does not rebuild; the return var keeps the parameter's type."""
        n = pl.dynamic("N")

        @pl.program
        class Before:
            @pl.function
            def main(self, x: pl.Tensor[[n + 0, 4], pl.FP32]) -> pl.Tensor[[n, 4], pl.FP32]:
                for _i, (acc,) in pl.range(0, init_values=(x,)):
                    acc_next = pl.yield_(acc)
                return acc_next

        @pl.program
        class Expected:
            @pl.function
            def main(self, x: pl.Tensor[[n + 0, 4], pl.FP32]) -> pl.Tensor[[n, 4], pl.FP32]:
                acc_next: pl.Tensor[[n + 0, 4], pl.FP32] = x
                return acc_next

        after = passes.simplify()(passes.convert_to_ssa()(Before))
        ir.assert_structural_equal(after, passes.convert_to_ssa()(Expected))

    def test_keeps_multi_iteration_loop(self):
        """Trip > 1: ForStmt preserved (control test)."""

        @pl.program
        class Before:
            @pl.function
            def main(self):
                for _i in pl.range(4):
                    _t: pl.Tensor[[8], pl.FP32] = pl.tensor.create([8], dtype=pl.FP32)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Before)

    def test_keeps_parallel_loop_purity_guard(self):
        """Single-trip Parallel loop: purity guard refuses to collapse Parallel kind."""

        @pl.program
        class Before:
            @pl.function
            def main(self):
                for _i in pl.parallel(1):
                    _t: pl.Tensor[[8], pl.FP32] = pl.tensor.create([8], dtype=pl.FP32)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Before)


# ============================================================================
# Fold B's substitution-depth cap (kMaxNestedSingleTripFolds in
# simplify_pass.cpp). Fold B lifts a one-trip body by DeepCloning it and
# re-visiting the clone; an unbounded chain of nested one-trip loops therefore
# clones the remaining nest once per level, which is O(N^2) in the nest depth
# and over the ceiling `.claude/rules/pass-complexity.md` sets. The cap bounds
# one run to a fixed number of levels; the surplus stays a well-formed ForStmt
# that the next Simplify run collapses.
#
# Built with raw ``ir.*`` rather than the DSL: CPython's compiler rejects more
# than 20 statically nested blocks, so a nest past the cap has no @pl.program
# spelling.
# ============================================================================

_FOLD_B_MAX_NESTED_SINGLE_TRIP_FOLDS = 16


def _one_trip_nest(depth: int) -> ir.Program:
    """A ``depth``-level nest of pure one-trip loops around a scalar assign."""
    span = ir.Span.unknown()
    index_ty = ir.ScalarType(DataType.INDEX)

    def const(value: int) -> ir.Expr:
        return ir.ConstInt(value, DataType.INDEX, span)

    body: ir.Stmt = ir.SeqStmts([ir.AssignStmt(ir.Var("inner", index_ty, span), const(0), span)], span)
    for level in reversed(range(depth)):
        loop = ir.ForStmt(
            ir.Var(f"k{level}", index_ty, span),
            const(0),
            const(1),
            const(1),
            [],
            ir.ControlFlowBody(body, [], span),
            [],
            span,
        )
        body = ir.SeqStmts([loop], span)
    func = ir.Function("main", [], [], body, span)
    return ir.Program([func], "one_trip_nest", span)


def _main_body(program: ir.Program) -> ir.Stmt:
    main = program.get_function("main")
    assert main is not None
    return main.body


def _count_for_stmts(stmt: ir.Stmt) -> int:
    """Number of ForStmt nodes in the ``_one_trip_nest`` shape (For / SeqStmts only)."""
    if isinstance(stmt, ir.ForStmt):
        return 1 + _count_for_stmts(stmt.body.stmts)
    if isinstance(stmt, ir.SeqStmts):
        return sum(_count_for_stmts(inner) for inner in stmt.stmts)
    return 0


class TestSingleTripFoldDepthCap:
    def test_nest_at_the_cap_collapses_fully(self):
        """A nest exactly ``kMaxNestedSingleTripFolds`` deep folds in one run."""
        before = _one_trip_nest(_FOLD_B_MAX_NESTED_SINGLE_TRIP_FOLDS)
        assert _count_for_stmts(_main_body(before)) == _FOLD_B_MAX_NESTED_SINGLE_TRIP_FOLDS

        with passes.PassContext([], passes.VerificationLevel.NONE):
            after = passes.simplify()(before)
        assert _count_for_stmts(_main_body(after)) == 0

    def test_nest_past_the_cap_keeps_the_surplus_and_folds_it_next_run(self):
        """One run past the cap leaves the surplus loops; the next run takes them.

        Declining is sound rather than a missed obligation: the survivors are
        ordinary single-trip ``ForStmt``s, so re-running Simplify collapses the
        next ``kMaxNestedSingleTripFolds`` levels.
        """
        surplus = 3
        depth = _FOLD_B_MAX_NESTED_SINGLE_TRIP_FOLDS + surplus
        before = _one_trip_nest(depth)

        with passes.PassContext([], passes.VerificationLevel.NONE):
            after = passes.simplify()(before)
        assert _count_for_stmts(_main_body(after)) == surplus

        with passes.PassContext([], passes.VerificationLevel.NONE):
            after_twice = passes.simplify()(after)
        assert _count_for_stmts(_main_body(after_twice)) == 0


# ============================================================================
# Fold A composes with Fold B in a single Simplify run: Fold B substitutes
# loop_var with a literal, exposing always-true/always-false predicates that
# Fold A then collapses, all in one traversal.
# ============================================================================


class TestFoldComposition:
    def test_single_trip_loop_then_constant_if(self):
        """`for ko in pl.range(0, 128, 128): if ko == 0:` collapses fully.

        After Fold B substitutes ko → 0, the inner `0 == 0` reduces to
        ConstBool(true) and Fold A drops the IfStmt, leaving only the
        then-body's contents.
        """

        @pl.program
        class Before:
            @pl.function
            def main(self):
                for ko in pl.range(0, 128, 128):
                    if ko == 0:
                        _t: pl.Tensor[[16], pl.FP32] = pl.tensor.create([16], dtype=pl.FP32)
                    else:
                        _t2: pl.Tensor[[32], pl.FP32] = pl.tensor.create([32], dtype=pl.FP32)

        @pl.program
        class Expected:
            @pl.function
            def main(self):
                _t: pl.Tensor[[16], pl.FP32] = pl.tensor.create([16], dtype=pl.FP32)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_two_sibling_single_trip_loops_no_var_alias(self):
        """Regression: Fold B trips=1 must not leak body-internal var_remap_
        entries into sibling scope.

        ``MaybeRebuildVar`` and inner Fold A's ``LiftBodyToReturnVars`` write
        entries keyed by raw ``Var*`` of the cloned-body locals. After the
        Fold returns, those clones can be released (their AssignStmts were
        rebuilt or lifted), and ``make_shared<Var>`` in a subsequent sibling
        Fold B can recycle the same heap address — the stale remap then
        substitutes the new Var with an unrelated value, producing IR where
        an AssignStmt's LHS Var has the wrong type for its RHS.

        Mirrors the qwen3_decode q_proj pattern (two peeled K-loops at the
        same scope, each with two unrolled iterations gated by ``ko == 0`` /
        ``ko + 64 == 0``) where the second loop's ``tile.extract`` LHS got
        aliased onto the first loop's matmul Acc accumulator (see e67e1488
        regression).
        """

        @pl.program
        class Before:
            @pl.function
            def main(self):
                for ko in pl.range(0, 128, 128):
                    if ko == 0:
                        _t1: pl.Tensor[[16], pl.FP32] = pl.tensor.create([16], dtype=pl.FP32)
                    else:
                        _t2: pl.Tensor[[16], pl.FP32] = pl.tensor.create([16], dtype=pl.FP32)
                    if ko + 64 == 0:
                        _t3: pl.Tensor[[16], pl.FP32] = pl.tensor.create([16], dtype=pl.FP32)
                    else:
                        _t4: pl.Tensor[[16], pl.FP32] = pl.tensor.create([16], dtype=pl.FP32)
                for ko_1 in pl.range(0, 128, 128):
                    if ko_1 == 0:
                        _t5: pl.Tensor[[32], pl.FP32] = pl.tensor.create([32], dtype=pl.FP32)
                    else:
                        _t6: pl.Tensor[[32], pl.FP32] = pl.tensor.create([32], dtype=pl.FP32)
                    if ko_1 + 64 == 0:
                        _t7: pl.Tensor[[32], pl.FP32] = pl.tensor.create([32], dtype=pl.FP32)
                    else:
                        _t8: pl.Tensor[[32], pl.FP32] = pl.tensor.create([32], dtype=pl.FP32)

        @pl.program
        class Expected:
            @pl.function
            def main(self):
                _t1: pl.Tensor[[16], pl.FP32] = pl.tensor.create([16], dtype=pl.FP32)
                _t4: pl.Tensor[[16], pl.FP32] = pl.tensor.create([16], dtype=pl.FP32)
                _t5: pl.Tensor[[32], pl.FP32] = pl.tensor.create([32], dtype=pl.FP32)
                _t8: pl.Tensor[[32], pl.FP32] = pl.tensor.create([32], dtype=pl.FP32)

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)


# ============================================================================
# tensor.view folding (RFC #1300 P4-b)
# ============================================================================


class TestTensorViewFolding:
    """Simplify drops identity ``tensor.view`` reinterprets per RFC §3.3.

    ``pl.tensor.view`` is a thin DSL wrapper over the internal
    ``tensor.view`` IR op — a recognised attribute of the ``pl.tensor``
    namespace — and the op round-trips through print→parse, so these stay
    style-A (Before/Expected ``@pl.program``) tests.

    Layout encoding refresher (RFC §4.2): row-major ``[a, b]`` ND describes
    the same physical buffer as ``[b, a]`` DN-packed. The trailing-dim swap
    is the canonical pair the validity check accepts.

    Note on chain folding: folding ``view(view(x, ...), ...)`` →
    ``view(x, ...)`` is intentionally not implemented at this layer.
    After SSA the outer Call references its inner via a Var, not inline,
    so naive pointer inspection cannot see across the binding. A dedicated
    SSA-aware chain optimizer can be added if a real pipeline produces such
    chains.
    """

    def test_eliminates_identity_view(self):
        """``view(x, x.layout)`` simplifies to ``x``: target layout
        matches source layout, so the call is a no-op."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[8, 4], pl.FP32], destination: pl.Out[pl.Tensor[[8, 4], pl.FP32]]
            ) -> pl.Tensor[[8, 4], pl.FP32]:
                # x is bare ND [8, 4]; flipping to ND is identity.
                same: pl.Tensor[[8, 4], pl.FP32] = pl.tensor.view(x, layout=pl.TensorLayout.ND)
                return pl.assemble(destination, same, [0, 0])

        @pl.program
        class Expected:
            @pl.function
            def main(
                self, x: pl.Tensor[[8, 4], pl.FP32], destination: pl.Out[pl.Tensor[[8, 4], pl.FP32]]
            ) -> pl.Tensor[[8, 4], pl.FP32]:
                # 21f11ecb dropped the alias-fold: the view Call still folds
                # to ``x``, but the ``same = x`` residual is no longer removed.
                # ``same`` takes ``x``'s type so the assignment stays symmetric.
                same: pl.Tensor[[8, 4], pl.FP32] = x
                return pl.assemble(destination, same, [0, 0])

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_identity_view_inside_tuple_retypes_the_tuple(self):
        """A folded view nested in a tuple changes the tuple's element type;
        the tuple Var, and the projection read from it, follow."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[8, 4], pl.FP32], destination: pl.Out[pl.Tensor[[8, 4], pl.FP32]]
            ) -> pl.Tensor[[8, 4], pl.FP32]:
                pair = (pl.tensor.view(x, layout=pl.TensorLayout.ND), x)
                first = pair[0]
                return pl.assemble(destination, first, [0, 0])

        @pl.program
        class Expected:
            @pl.function
            def main(
                self, x: pl.Tensor[[8, 4], pl.FP32], destination: pl.Out[pl.Tensor[[8, 4], pl.FP32]]
            ) -> pl.Tensor[[8, 4], pl.FP32]:
                pair: pl.Tuple[pl.Tensor[[8, 4], pl.FP32], pl.Tensor[[8, 4], pl.FP32]] = (x, x)
                first: pl.Tensor[[8, 4], pl.FP32] = pair[0]
                return pl.assemble(destination, first, [0, 0])

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_preserves_substantive_layout_flip(self):
        """Genuine ND → DN flip (with the auto trailing-pair swap) survives —
        Simplify only drops layout-tag identities."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                x: pl.Tensor[[8, 4], pl.FP32],
                destination: pl.Out[
                    pl.Tensor[[4, 8], pl.FP32, pl.TensorView(stride=[1, 4], layout=pl.TensorLayout.DN)]
                ],
            ) -> pl.Tensor[[4, 8], pl.FP32, pl.TensorView(stride=[1, 4], layout=pl.TensorLayout.DN)]:
                y: pl.Tensor[[4, 8], pl.FP32, pl.TensorView(stride=[1, 4], layout=pl.TensorLayout.DN)] = (
                    pl.tensor.view(x, layout=pl.TensorLayout.DN)
                )
                return pl.assemble(destination, y, [0, 0])

        after = passes.simplify()(Before)
        # Substantive flip is not a layout-tag identity, so it is preserved.
        ir.assert_structural_equal(after, Before)


# ============================================================================
# SpmdScope core_num folding
# ============================================================================


class TestSpmdScopeCoreNum:
    """Simplify folds the ``core_num_`` expression of a pre-outline
    ``SpmdScopeStmt`` (simplify_pass.cpp:383-395, doc §Algorithm step 2 last
    bullet). Closure arithmetic such as ``MAX // TILE`` arrives as an un-folded
    ``FloorDiv`` after parsing; one Simplify pass reduces it to a literal so
    later outlining records a concrete ``core_num`` attr.

    ``pl.spmd(pl.const(8, ...) // pl.const(2, ...))`` reaches the parser as an
    un-folded ``FloorDiv`` (two distinct ``ConstInt`` nodes — Python never sees
    two bare literals to pre-fold), so this stays a style-A ``@pl.program``
    test. The with-form body is a single InCore kernel call, the historical
    ``SpmdScopeStmt(<call>)`` shape the parser preserves when no optimizations
    are passed.
    """

    def test_spmd_core_num_floordiv_folds(self):
        """`with pl.spmd(8 // 2)` → `with pl.spmd(4)`: only core_num_ changes."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                x_tile: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                out: pl.Tensor[[64], pl.FP32] = pl.store(x_tile, [0], out)
                return out

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.spmd(pl.const(8, pl.INDEX) // pl.const(2, pl.INDEX)):
                    out = self.kernel(x, out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                x_tile: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                out: pl.Tensor[[64], pl.FP32] = pl.store(x_tile, [0], out)
                return out

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.spmd(pl.const(4, pl.INDEX)):
                    out = self.kernel(x, out)
                return out

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)


# ============================================================================
# Submit-awareness: Simplify walks Submit args and deps (see
# .claude/rules/pass-submit-awareness.md). A pl.submit inside pl.manual_scope
# is a first-class Submit; folding must reach its args/types and its dep edges
# must keep TaskId scalars live.
# ============================================================================


class TestManualScopeSubmit:
    @pytest.mark.parametrize("normalization", ["simplify", "init_mem_ref"])
    @pytest.mark.parametrize("loop_kind", ["for", "while"])
    def test_rebuilt_carry_keeps_spmd_scope_dependency_in_scope(self, normalization: str, loop_kind: str):
        """Pre-outline dependencies and runtime predicates must follow rebuilt loop carries."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self, t: pl.Tensor[[4, 8], pl.FP32], out: pl.Out[pl.Tensor[[4, 8], pl.FP32]]
            ) -> pl.Tensor[[4, 8], pl.FP32]:
                return pl.assemble(out, t, [0, 0])

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                t: pl.Tensor[[4, 8], pl.FP32],
                gates: pl.Tensor[[4, 8], pl.INT32],
                destination: pl.Out[pl.Tensor[[4, 8], pl.FP32]],
            ) -> pl.Tensor[[4, 8], pl.FP32]:
                initial: pl.Scalar[pl.INDEX] = 0
                seed: pl.Scalar[pl.INDEX] = initial
                with pl.manual_scope():
                    first_tid = pl.system.task_dummy(deps=[])
                    dependency_seed: pl.Scalar[pl.TASK_ID] = first_tid
                    for _i, (count, dependency) in pl.range(2, init_values=(seed, dependency_seed)):
                        with pl.spmd(4, deps=[dependency], predicate=(gates[count, 0] > 0)) as next_tid:
                            kernel_out = pl.create_tensor([4, 8], dtype=pl.FP32)
                            self.kernel(t, kernel_out)
                        final_count, _final_tid = pl.yield_(count + 1, next_tid)
                pl.tensor.write(t, [final_count, 0], pl.const(1.0, pl.FP32))
                return pl.assemble(destination, t, [0, 0])

        properties = passes.IRPropertySet()
        properties.insert(passes.IRProperty.SSAForm)
        properties.insert(passes.IRProperty.UseAfterDef)

        def verify(program: ir.Program):
            diagnostics = passes.PropertyVerifierRegistry.verify(properties, program)
            assert not diagnostics, [diagnostic.message for diagnostic in diagnostics]

        def collect(program: ir.Program):
            loops: list[ir.ForStmt | ir.WhileStmt] = []
            scopes: list[ir.SpmdScopeStmt] = []

            class Collector(ir.IRVisitor):
                def visit_for_stmt(self, op):
                    loops.append(op)
                    super().visit_for_stmt(op)

                def visit_while_stmt(self, op):
                    loops.append(op)
                    super().visit_while_stmt(op)

                def visit_spmd_scope_stmt(self, op):
                    scopes.append(op)
                    super().visit_spmd_scope_stmt(op)

            Collector().visit_program(program)
            return loops[0], scopes[0]

        program = passes.convert_to_ssa()(Before)
        if loop_kind == "while":
            # Reuse the exact SSA carry group and scope body, changing only the
            # loop kind and its condition so both carry-rebuilding paths are covered.
            class ToWhile(ir.IRMutator):
                def visit_for_stmt(self, op):
                    count = next(
                        carry
                        for carry in op.iter_args
                        if isinstance(carry.type, ir.ScalarType) and carry.type.dtype == DataType.INDEX
                    )
                    condition = ir.Lt(count, ir.ConstInt(2, DataType.INDEX, op.span), DataType.BOOL, op.span)
                    return ir.WhileStmt(condition, op.iter_args, op.body, op.return_vars, op.span)

            program = ToWhile().visit_program(program)
        verify(program)
        old_loop, old_scope = collect(program)
        old_count = next(
            carry
            for carry in old_loop.iter_args
            if isinstance(carry.type, ir.ScalarType) and carry.type.dtype == DataType.INDEX
        )
        old_dependency = next(
            carry
            for carry in old_loop.iter_args
            if isinstance(carry.type, ir.ScalarType) and carry.type.dtype == DataType.TASK_ID
        )
        # Keep semantic verification without print/reparse so a stale dependency
        # is reported as a use outside its binder, not an incidental text mismatch.
        with passes.PassContext([passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)]):
            program = getattr(passes, normalization)()(program)
        loop, scope = collect(program)
        count = next(
            carry
            for carry in loop.iter_args
            if isinstance(carry.type, ir.ScalarType) and carry.type.dtype == DataType.INDEX
        )
        dependency = next(
            carry
            for carry in loop.iter_args
            if isinstance(carry.type, ir.ScalarType) and carry.type.dtype == DataType.TASK_ID
        )
        assert not dependency.same_as(old_dependency), "the constant seed must rebuild the carry group"
        assert not count.same_as(old_count)
        assert scope.attrs["manual_dep_edges"][0].same_as(dependency)
        predicate = scope.attrs["predicate"]
        assert isinstance(predicate, (ir.Gt, ir.Lt)), "dispatch must still depend on a runtime tensor read"
        # Full Simplify canonicalizes read > 0 to 0 < read; constant-only
        # normalization retains the original comparison orientation.
        read = predicate.left if isinstance(predicate, ir.Gt) else predicate.right
        threshold = predicate.right if isinstance(predicate, ir.Gt) else predicate.left
        assert isinstance(threshold, ir.ConstInt) and threshold.value == 0
        while isinstance(read, ir.Cast):
            read = read.operand
        assert isinstance(read, ir.Call) and read.op.name == ir.get_op("tensor.read").name
        indices = read.args[1]
        assert isinstance(indices, ir.MakeTuple) and indices.elements[0].same_as(count)
        if isinstance(loop, ir.WhileStmt):
            assert isinstance(loop.condition, ir.Lt) and loop.condition.left.same_as(count)
        assert isinstance(scope.core_num, ir.ConstInt) and scope.core_num.value == 4
        if normalization == "simplify":
            assert scope.body.same_as(old_scope.body), "only dispatch attrs need rewriting"
            assert scope.core_num.same_as(old_scope.core_num)
        verify(program)

    def test_folds_shape_into_submit_arg_preserving_submit(self):
        """A top-level constant folds into a tensor shape that feeds a
        pl.submit inside pl.manual_scope.

        ``N = 4`` propagates into ``pl.tensor.create([N, 8], ...)`` and into the
        ``Submit``'s positional-arg type (the base IRMutator walks Submit args,
        mutator.cpp:407-415, so the leaf folds reach the rebuilt arg type). The
        dead ``N`` scalar binding is then dropped by scalar DCE, while the
        Submit-backed assignment is preserved — Submit is call-like, so DCE
        never prunes it. The single-LHS ``res = pl.submit(...)`` form keeps the
        body to one statement (no trailing unused TaskId projection to DCE).
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self, t: pl.Tensor[[4, 8], pl.FP32], out: pl.Out[pl.Tensor[[4, 8], pl.FP32]]
            ) -> pl.Tensor[[4, 8], pl.FP32]:
                return pl.assemble(out, t, [0, 0])

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self):
                N: pl.Scalar[pl.INDEX] = 4
                t: pl.Tensor[[N, 8], pl.FP32] = pl.tensor.create([N, 8], dtype=pl.FP32)
                with pl.manual_scope():
                    kernel_out = pl.create_tensor([4, 8], dtype=pl.FP32)
                    res = pl.submit(self.kernel, t, kernel_out)  # noqa: F841

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self, t: pl.Tensor[[4, 8], pl.FP32], out: pl.Out[pl.Tensor[[4, 8], pl.FP32]]
            ) -> pl.Tensor[[4, 8], pl.FP32]:
                return pl.assemble(out, t, [0, 0])

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self):
                t: pl.Tensor[[4, 8], pl.FP32] = pl.tensor.create([4, 8], dtype=pl.FP32)
                with pl.manual_scope():
                    kernel_out = pl.create_tensor([4, 8], dtype=pl.FP32)
                    res = pl.submit(self.kernel, t, kernel_out)  # noqa: F841

        after = passes.simplify()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_submit_dep_keeps_taskid_scalar_alive(self):
        """A TaskId scalar referenced by a later Submit's ``deps_`` is NOT
        dropped by scalar DCE — Simplify walks ``Submit.deps_`` as part of the
        use-def chain (pass-submit-awareness.md rule 2; mutator.cpp:417-429).

        ``a_tid`` is bound from ``_submit_tmp[1]`` (a scalar TASK_ID, non-Call
        RHS — normally a DCE candidate) but is consumed by the second submit's
        ``deps=[a_tid]``. Because the dep edge is a real SSA use that the
        traversal sees, ``a_tid`` survives and the program is unchanged. If
        Simplify ignored ``deps_``, ``a_tid`` would look dead and be pruned.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self, t: pl.Tensor[[4, 8], pl.FP32], out: pl.Out[pl.Tensor[[4, 8], pl.FP32]]
            ) -> pl.Tensor[[4, 8], pl.FP32]:
                return pl.assemble(out, t, [0, 0])

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self):
                t: pl.Tensor[[4, 8], pl.FP32] = pl.tensor.create([4, 8], dtype=pl.FP32)
                with pl.manual_scope():
                    kernel_out = pl.create_tensor([4, 8], dtype=pl.FP32)
                    a, a_tid = pl.submit(self.kernel, t, kernel_out)
                    kernel_out_2 = pl.create_tensor([4, 8], dtype=pl.FP32)
                    res2 = pl.submit(self.kernel, a, kernel_out_2, deps=[a_tid])  # noqa: F841

        after = passes.simplify()(Before)
        # No foldable exprs; a_tid is kept alive solely by the second Submit's
        # deps_ edge, so the program is structurally unchanged.
        ir.assert_structural_equal(after, Before)


# ============================================================================
# Dead IfStmt phi return_vars — issue #1603
# After ConvertToSSA, an if/else rebinding the same name in both arms produces
# IfStmt::return_vars_ (a phi). When that phi has no downstream consumer the
# outlining pass captures it as a spurious return on the outlined function and
# orchestration codegen miscompiles. Simplify must DCE the dead phi.
# ============================================================================


class TestDeadIfReturnVarsDCE:
    def test_drops_empty_synthetic_else_with_dead_phi(self):
        """Pruning the only synthetic else yield also removes the else branch.

        ConvertToSSA creates an else that yields the pre-if value when a
        source-level if has no else.  Once the unused phi is pruned, keeping an
        engaged empty else would print as ``else: pass`` and reparse as no
        else, breaking structural round-trip verification.
        """

        @pl.program
        class Before:
            @pl.function
            def main(self, cond: pl.Scalar[pl.BOOL], out: pl.Tensor[[1], pl.INDEX]):
                value: pl.Scalar[pl.INDEX] = 0
                if cond:
                    value = 1
                    pl.tensor.write(out, [0], value)

        ssa_form = passes.convert_to_ssa()(Before)
        ssa_func = next(iter(ssa_form.functions.values()))
        ssa_if_stmts = [s for s in ir.flatten_to_stmts(ssa_func.body) if isinstance(s, ir.IfStmt)]
        assert len(ssa_if_stmts) == 1
        ssa_if = ssa_if_stmts[0]
        assert len(ssa_if.return_vars) == 1
        assert ssa_if.has_else()

        after = passes.simplify()(ssa_form)
        func_after = next(iter(after.functions.values()))
        if_stmts = [s for s in ir.flatten_to_stmts(func_after.body) if isinstance(s, ir.IfStmt)]
        assert len(if_stmts) == 1
        assert len(if_stmts[0].return_vars) == 0
        assert not if_stmts[0].has_else()

    def test_drops_dead_scalar_phi_from_unused_if_else_rebind(self):
        """Issue #1603 minimal repro: a Scalar[INDEX] rebound in both arms of
        an if/else with no downstream use. After convert_to_ssa() + simplify()
        the IfStmt carries no phi return_vars, and the dead branch-body
        scalar assigns are gone — but the side-effecting in-branch writes
        (which actually use the per-branch SSA names) survive.
        """

        @pl.program
        class Before:
            @pl.function
            def main(self, cond: pl.Scalar[pl.BOOL], out: pl.Tensor[[1], pl.INDEX]):
                if cond:
                    t1: pl.Scalar[pl.INDEX] = 1
                    pl.tensor.write(out, [0], t1)
                else:
                    t1: pl.Scalar[pl.INDEX] = 2
                    pl.tensor.write(out, [0], t1)

        @pl.program
        class Expected:
            @pl.function(strict_ssa=True)
            def main(self, cond: pl.Scalar[pl.BOOL], out: pl.Tensor[[1], pl.INDEX]):
                if cond:
                    pl.tensor.write(out, [0], pl.const(1, pl.INDEX))
                else:
                    pl.tensor.write(out, [0], pl.const(2, pl.INDEX))

        ssa_form = passes.convert_to_ssa()(Before)
        after = passes.simplify()(ssa_form)
        ir.assert_structural_equal(after, Expected)

    def test_keeps_scalar_phi_with_downstream_use(self):
        """Same if/else rebinding shape, but with a downstream consumer of t1
        after the if/else. The phi must survive because the consumer reads it.
        """

        @pl.program
        class Before:
            @pl.function
            def main(self, cond: pl.Scalar[pl.BOOL], out: pl.Tensor[[1], pl.INDEX]):
                if cond:
                    t1: pl.Scalar[pl.INDEX] = 1
                else:
                    t1: pl.Scalar[pl.INDEX] = 2
                pl.tensor.write(out, [0], t1)

        ssa_form = passes.convert_to_ssa()(Before)
        after = passes.simplify()(ssa_form)
        func_after = next(iter(after.functions.values()))
        if_stmts = [s for s in ir.flatten_to_stmts(func_after.body) if isinstance(s, ir.IfStmt)]
        assert len(if_stmts) == 1
        assert len(if_stmts[0].return_vars) == 1, (
            "phi return_var must survive when t1 has a downstream user; "
            f"got return_vars={if_stmts[0].return_vars}"
        )

    def test_drops_dead_tensor_phi_keeping_side_effect_ops(self):
        """Tensor-typed dead phi: both branches do a tensor.write (side-effect
        op preserved by DCE) and rebind t. With no downstream use of t, the
        phi return_var is dropped, but the in-branch writes survive.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                cond: pl.Scalar[pl.BOOL],
                a: pl.Scalar[pl.INDEX],
                b: pl.Scalar[pl.INDEX],
                out: pl.Tensor[[1], pl.INDEX],
            ):
                if cond:
                    t: pl.Tensor[[1], pl.INDEX] = pl.tensor.create([1], dtype=pl.INDEX)
                    pl.tensor.write(out, [0], a)
                    pl.tensor.write(t, [0], a)
                else:
                    t: pl.Tensor[[1], pl.INDEX] = pl.tensor.create([1], dtype=pl.INDEX)
                    pl.tensor.write(out, [0], b)
                    pl.tensor.write(t, [0], b)

        ssa_form = passes.convert_to_ssa()(Before)
        after = passes.simplify()(ssa_form)
        func_after = next(iter(after.functions.values()))
        if_stmts = [s for s in ir.flatten_to_stmts(func_after.body) if isinstance(s, ir.IfStmt)]
        assert len(if_stmts) == 1
        assert len(if_stmts[0].return_vars) == 0, (
            "Tensor phi return_var must be dropped when t has no downstream user; "
            f"got return_vars={if_stmts[0].return_vars}"
        )
        # Side-effecting tensor.write to `out` must be preserved in both arms.
        then_stmts = if_stmts[0].then_body.stmts.stmts
        else_body = if_stmts[0].else_body
        assert if_stmts[0].has_else()
        else_stmts = else_body.stmts.stmts

        def has_tensor_write(stmts):
            for s in stmts:
                expr = getattr(s, "expr", None) or getattr(s, "value", None)
                op = getattr(expr, "op", None) if expr is not None else None
                if op is not None and getattr(op, "name", "") == "tensor.write":
                    return True
            return False

        assert has_tensor_write(then_stmts), "tensor.write side-effect in then branch must survive phi-prune"
        assert has_tensor_write(else_stmts), "tensor.write side-effect in else branch must survive phi-prune"

    def test_keeps_dead_phi_whose_branches_yield_a_call(self):
        """Same guard on the phi side: dropping slot `i` deletes the expression
        each branch yields into it, and before `FlattenCallExpr` that can be a
        call. The phi stays even though nothing reads it.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                t: pl.Tensor[[1], pl.INDEX],
                cond: pl.Scalar[pl.BOOL],
                destination: pl.Out[pl.Tensor[[1], pl.INDEX]],
            ) -> pl.Tensor[[1], pl.INDEX]:
                if cond:
                    c: pl.Scalar[pl.INDEX] = pl.yield_(pl.tensor.read(t, [0]))  # noqa: F841
                else:
                    c: pl.Scalar[pl.INDEX] = pl.yield_(pl.tensor.read(t, [0]))  # noqa: F841
                return pl.assemble(destination, t, [0])

        after = passes.simplify()(Before)
        func_after = next(iter(after.functions.values()))
        if_stmts = [s for s in ir.flatten_to_stmts(func_after.body) if isinstance(s, ir.IfStmt)]
        assert len(if_stmts) == 1
        assert len(if_stmts[0].return_vars) == 1, (
            "a phi nobody reads must still survive when a branch yields a Call; "
            f"got return_vars={if_stmts[0].return_vars}"
        )


class TestDeadLoopCarryDCE:
    """Loop-carried slots (``iter_args_[i]`` / ``return_vars_[i]``) with no
    reader on either end are dropped, together with the matching yield slot.

    This is the loop half of the dead-phi rule above. Reusing one Python local
    across two scopes is what produces the shape: SSA seeds the second loop
    with the first scope's value, the body overwrites it on every trip, and
    nobody reads either end. Left in place, the carry makes the *earlier*
    scope's value live-out, which for a device scope forces a Scalar into the
    outlined kernel's return set — a shape the runtime cannot carry at all.
    """

    @staticmethod
    def _only_for_stmt(program):
        func = next(iter(program.functions.values()))
        for_stmts = [s for s in ir.flatten_to_stmts(func.body) if isinstance(s, ir.ForStmt)]
        assert len(for_stmts) == 1
        return for_stmts[0]

    def test_drops_dead_carry_from_reused_scalar_name(self):
        """``t`` is bound before the loop and rebound in the body before any
        read, with no post-loop use: the carry is dead on both ends and the
        ForStmt keeps no iter_arg for it.
        """

        @pl.program
        class Before:
            @pl.function
            def main(self, n: pl.Scalar[pl.INDEX], out: pl.Tensor[[8], pl.INDEX]):
                t: pl.Scalar[pl.INDEX] = n * 2
                pl.tensor.write(out, [0], t)
                for i in pl.range(4):
                    t: pl.Scalar[pl.INDEX] = i * 2
                    pl.tensor.write(out, [1], t)

        after = passes.simplify()(passes.convert_to_ssa()(Before))
        for_stmt = self._only_for_stmt(after)
        assert len(for_stmt.iter_args) == 0, (
            "a carry the body overwrites before reading, with no post-loop "
            f"reader, must be dropped; got iter_args={for_stmt.iter_args}"
        )
        assert len(for_stmt.return_vars) == 0, (
            f"return_vars must be dropped in lockstep; got {for_stmt.return_vars}"
        )

    def test_keeps_carry_read_in_body(self):
        """An accumulator reads the incoming value each trip — the carry is
        live inside the body even though nothing reads it after the loop.
        """

        @pl.program
        class Before:
            @pl.function
            def main(self, n: pl.Scalar[pl.INDEX], out: pl.Tensor[[8], pl.INDEX]):
                acc: pl.Scalar[pl.INDEX] = n
                for i in pl.range(4):
                    acc: pl.Scalar[pl.INDEX] = acc + i
                    pl.tensor.write(out, [1], acc)

        after = passes.simplify()(passes.convert_to_ssa()(Before))
        for_stmt = self._only_for_stmt(after)
        assert len(for_stmt.iter_args) == 1, (
            f"an accumulator carry must survive; got iter_args={for_stmt.iter_args}"
        )

    def test_keeps_carry_whose_init_or_yield_is_a_call(self):
        """Dropping a slot deletes its `init_values` and yielded expressions.

        Before `FlattenCallExpr` either can still BE a call, so a slot nothing
        reads is kept when either side carries one — the IR has no purity
        annotations, exactly the reason scalar DCE never drops a call-backed
        assignment.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self, t: pl.Tensor[[1], pl.INDEX], destination: pl.Out[pl.Tensor[[1], pl.INDEX]]
            ) -> pl.Tensor[[1], pl.INDEX]:
                for _i, (c_1,) in pl.range(4, init_values=(pl.tensor.read(t, [0]),)):
                    c: pl.Scalar[pl.INDEX] = pl.yield_(pl.tensor.read(t, [0]))  # noqa: F841
                return pl.assemble(destination, t, [0])

        after = passes.simplify()(Before)
        for_stmt = self._only_for_stmt(after)
        assert len(for_stmt.iter_args) == 1, (
            "a carry nobody reads must still survive when its init / yield expression contains a "
            f"Call; got iter_args={for_stmt.iter_args}"
        )
        assert isinstance(for_stmt.iter_args[0].initValue, ir.Call)

    def test_keeps_carry_used_after_loop(self):
        """The body rebinds without reading, but the final value is read after
        the loop — the ``return_var`` end keeps the slot alive.
        """

        @pl.program
        class Before:
            @pl.function
            def main(self, n: pl.Scalar[pl.INDEX], out: pl.Tensor[[8], pl.INDEX]):
                t: pl.Scalar[pl.INDEX] = n * 2
                for i in pl.range(4):
                    t: pl.Scalar[pl.INDEX] = i * 2
                pl.tensor.write(out, [0], t)

        after = passes.simplify()(passes.convert_to_ssa()(Before))
        for_stmt = self._only_for_stmt(after)
        assert len(for_stmt.iter_args) == 1, (
            f"a carry read after the loop must survive; got iter_args={for_stmt.iter_args}"
        )
        assert len(for_stmt.return_vars) == 1, (
            f"return_vars must survive in lockstep; got {for_stmt.return_vars}"
        )


class TestDistributedWindowBufferRemap:
    @pytest.mark.parametrize("ssa", [False, True])
    def test_single_trip_view_preserves_enclosing_domain_slot(self, ssa):
        """Fold B clones the view's definition, but captures its enclosing slot."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.Orchestration)
            def chip(self, data: pld.DistributedTensor[[64], pl.FP32]):
                return data

            @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
            def host(self):
                buffer = pld.alloc_window_buffer(256)
                for i in pl.range(1):
                    view = pld.window(buffer, [64], dtype=pl.FP32)
                    self.chip(view, device=0)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.Orchestration)
            def chip(self, data: pld.DistributedTensor[[64], pl.FP32]):
                return data

            @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
            def host(self):
                buffer = pld.alloc_window_buffer(256)
                view = pld.window(buffer, [64], dtype=pl.FP32)
                self.chip(view, device=0)

        with passes.PassContext([passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)]):
            before = passes.convert_to_ssa()(Before) if ssa else Before
            before = passes.materialize_comm_domain_scopes()(before)
            expected = passes.materialize_comm_domain_scopes()(Expected)
            after = passes.simplify()(before)
        ir.assert_structural_equal(after, expected)
        host = after.get_function("host")
        assert host is not None
        scope = next(
            stmt for stmt in ir.flatten_to_stmts(host.body) if isinstance(stmt, ir.CommDomainScopeStmt)
        )
        view = next(
            stmt
            for stmt in ir.flatten_to_stmts(scope.body)
            if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.var.type, ir.DistributedTensorType)
        )
        for value in (view.var, view.value):
            assert isinstance(value.type, ir.DistributedTensorType)
            assert value.type.window_buffer is scope.slots[0]

    @pytest.mark.parametrize("ssa", [False, True])
    def test_slot_size_resolves_body_defined_constants(self, ssa):
        """Resolve scalar chains before DCE, including a view in a retained dead branch."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.Orchestration)
            def chip(self, data: pld.DistributedTensor[[64], pl.FP32]):
                return data

            @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
            def host(self, x: pl.Tensor[[1], pl.INDEX]):
                half: pl.Scalar[pl.INDEX] = 32
                n: pl.Scalar[pl.INDEX] = half * 2
                buffer = pld.alloc_window_buffer(n * 4)
                if True:
                    value = pl.yield_(pl.tensor.read(x, [0]))
                else:
                    view = pld.window(buffer, [64], dtype=pl.FP32)
                    self.chip(view, device=0)
                    value = pl.yield_(pl.const(0, pl.INDEX))
                return value

        with passes.PassContext([passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)]):
            before = passes.convert_to_ssa()(Before) if ssa else Before
            materialized = passes.materialize_comm_domain_scopes()(before)
            after = passes.simplify()(materialized)
        host = after.get_function("host")
        assert host is not None
        scope = next(
            stmt for stmt in ir.flatten_to_stmts(host.body) if isinstance(stmt, ir.CommDomainScopeStmt)
        )
        assert isinstance(scope.slots[0].size, ir.ConstInt)
        assert scope.slots[0].size.value == 256
        statements = ir.flatten_to_stmts(scope.body)
        assert not any(
            isinstance(stmt, ir.AssignStmt) and isinstance(stmt.var.type, ir.ScalarType)
            for stmt in statements
        )
        branch = next(stmt for stmt in statements if isinstance(stmt, ir.IfStmt))
        assert branch.has_else()
        view = next(stmt for stmt in branch.else_body.stmts.stmts if isinstance(stmt, ir.AssignStmt))
        for value in (view.var, view.value):
            assert isinstance(value.type, ir.DistributedTensorType)
            assert value.type.window_buffer is scope.slots[0]

    def test_symbolic_slot_size_keeps_its_scalar_definition(self):
        """A domain slot is a live use even when its size has no body users."""
        span = ir.Span.unknown()
        scalar = ir.ScalarType(DataType.INDEX)
        count = ir.Var("count", scalar, span)
        size = ir.Var("size", scalar, span)
        base = ir.Var("buffer", ir.PtrType(), span)
        definition = ir.AssignStmt(
            size, ir.Mul(count, ir.ConstInt(4, DataType.INDEX, span), DataType.INDEX, span), span
        )
        slot = ir.WindowBuffer(base, size)
        scope = ir.CommDomainScopeStmt([0], [slot], "domain", body=definition, span=span)
        before = ir.Program([ir.Function("host", [base, count], [], scope, span)], "P", span)
        with passes.PassContext([passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)]):
            after = passes.simplify()(before)
        ir.assert_structural_equal(after, before)

    def test_window_buffer_remapped_in_lockstep_with_scope_slot(self):
        """Simplify folding a synthesized signal's window-buffer size
        (``world_size * 1 * 4`` → ``world_size * 4``) must remap the
        ``DistributedTensorType.window_buffer_`` back-reference in lockstep
        with the ``CommDomainScopeStmt`` slot — both must point at the SAME
        post-fold ``WindowBuffer``. Regression: the type rebuild left
        ``window_buffer_`` on the pre-fold object, so
        ``DistributedCodegen::ScopeForWindowBuffer``'s pointer-identity scan
        failed with "not a slot of any open CommDomainScopeStmt".
        """

        @pl.program
        class P:
            @pl.function(type=pl.FunctionType.Orchestration)
            def chip_orch(self, data: pld.DistributedTensor[[256], pl.FP32]):
                return data

            @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
            def host_orch(self):
                data_buf = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
                data = pld.window(data_buf, [256], dtype=pl.FP32)
                for r in pl.range(pld.world_size()):
                    self.chip_orch(data, device=r)
                data = pld.tensor.allreduce(data, op=pld.ReduceOp.Sum)
                return data

        # NOTE: run under a BEFORE_AND_AFTER-only context (no print/parse
        # roundtrip) — the materialize pass's output wraps the body in
        # CommDomainScopeStmt and stamps window_buffer_ back-references on
        # view Vars, neither of which the printer/parser pair roundtrips
        # (same override the materialize test file applies to all its passes).
        # The in-memory structural check below is the point of this test.
        instruments: list[passes.PassInstrument] = [
            passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)
        ]
        with passes.PassContext(instruments):
            materialized = passes.materialize_comm_domain_scopes()(passes.synthesize_allreduce_signals()(P))
            simplified = passes.simplify()(materialized)
        host = next(f for f in simplified.functions.values() if f.name == "host_orch")

        # `ir.flatten_to_stmts` does not descend into CommDomainScopeStmt
        # bodies, so walk recursively (the materialize test file uses the same
        # shape for the same reason).
        def walk(stmt):
            out = [stmt]
            if isinstance(stmt, ir.SeqStmts):
                for child in stmt.stmts:
                    out.extend(walk(child))
            if isinstance(stmt, ir.ScopeStmt):
                out.extend(walk(stmt.body))
            if isinstance(stmt, ir.ForStmt):
                out.extend(walk(stmt.body))
            if isinstance(stmt, ir.WhileStmt):
                out.extend(walk(stmt.body))
            return out

        stmts = walk(host.body)

        scopes = [s for s in stmts if isinstance(s, ir.CommDomainScopeStmt)]
        assert len(scopes) == 1
        signal_slots = [
            slot for slot in scopes[0].slots if slot.base.name_hint.startswith("__allreduce_signal_buf_")
        ]
        assert len(signal_slots) == 1

        allreduce_assigns = [
            s
            for s in stmts
            if isinstance(s, ir.AssignStmt)
            and isinstance(s.value, ir.Call)
            and s.value.op.name == _OP_PLD_TENSOR_ALLREDUCE
        ]
        assert len(allreduce_assigns) == 1
        allreduce_call = allreduce_assigns[0].value
        assert isinstance(allreduce_call, ir.Call)
        signal_var = allreduce_call.args[1]
        assert isinstance(signal_var, ir.Var)
        signal_type = signal_var.type
        assert isinstance(signal_type, ir.DistributedTensorType)

        # The view Var's window_buffer back-reference must be the SAME object
        # as the scope slot (both post-fold).
        assert signal_type.window_buffer is signal_slots[0]


class TestScopeWrappedYields:
    """Control-flow results cross runtime wrappers without moving their contents."""

    @pytest.mark.parametrize("mode", ["AUTO", "MANUAL"])
    @pytest.mark.parametrize("select_then", [False, True])
    def test_constant_branch_preserves_scope(self, mode, select_then):
        # Enum literals are syntactic DSL constructs, so specialize the source.
        amount = 1.0 if select_then else 2.0
        Before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
    def main(self, x: pl.Tensor[[16], pl.FP32]) -> pl.Tensor[[16], pl.FP32]:
        if pl.const({1 if select_then else 2}, pl.INDEX) == pl.const(1, pl.INDEX):
            with pl.scope(mode=pl.ScopeMode.{mode}, name_hint="producer"):
                a = pl.tensor.add(x, 1.0)
                result = pl.yield_(a)
        else:
            with pl.scope(mode=pl.ScopeMode.{mode}, name_hint="producer"):
                b = pl.tensor.add(x, 2.0)
                result = pl.yield_(b)
        return result
""")
        Expected = pl.parse_program(f"""
@pl.program
class Expected:
    @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
    def main(self, x: pl.Tensor[[16], pl.FP32]) -> pl.Tensor[[16], pl.FP32]:
        with pl.scope(mode=pl.ScopeMode.{mode}, name_hint="producer"):
            result = pl.tensor.add(x, {amount})
        return result
""")
        After = passes.simplify()(Before)
        ir.assert_structural_equal(After, Expected)
        ir.assert_structural_equal(After, pl.parse(str(After)))

    @pytest.mark.parametrize("mode", ["AUTO", "MANUAL"])
    def test_fold_yield_only_scope_preserves_empty_wrapper(self, mode):
        Before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
    def main(self, x: pl.Tensor[[16], pl.FP32]) -> pl.Tensor[[16], pl.FP32]:
        if True:
            with pl.scope(mode=pl.ScopeMode.{mode}, name_hint="empty"):
                result = pl.yield_(x)
        else:
            result = pl.yield_(x)
        return result
""")
        Expected = pl.parse_program(f"""
@pl.program
class Expected:
    @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
    def main(self, x: pl.Tensor[[16], pl.FP32]) -> pl.Tensor[[16], pl.FP32]:
        with pl.scope(mode=pl.ScopeMode.{mode}, name_hint="empty"):
            pass
        return x
""")
        After = passes.simplify()(Before)
        ir.assert_structural_equal(After, Expected)
        ir.assert_structural_equal(After, pl.parse(str(After)))

    def test_runtime_phi_prunes_wrapped_yield_slots(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
            def main(self, flag: pl.Scalar[pl.BOOL], x: pl.Tensor[[16], pl.FP32]):
                if flag:
                    with pl.scope(name_hint="outer"):
                        with pl.manual_scope(name_hint="inner"):
                            result, _unused = pl.yield_(x, x)
                else:
                    with pl.manual_scope(name_hint="else"):
                        result, _unused = pl.yield_(x, x)
                return result

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
            def main(self, flag: pl.Scalar[pl.BOOL], x: pl.Tensor[[16], pl.FP32]):
                if flag:
                    with pl.scope(name_hint="outer"):
                        with pl.manual_scope(name_hint="inner"):
                            result = pl.yield_(x)
                else:
                    with pl.manual_scope(name_hint="else"):
                        result = pl.yield_(x)
                return result

        After = passes.simplify()(Before)
        ir.assert_structural_equal(After, Expected)
        ir.assert_structural_equal(After, pl.parse(str(After)))

    def test_runtime_phi_removes_all_slots_without_removing_scopes(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
            def main(self, flag: pl.Scalar[pl.BOOL], x: pl.Tensor[[16], pl.FP32]):
                if flag:
                    with pl.manual_scope(name_hint="then"):
                        _unused = pl.yield_(x)
                else:
                    with pl.manual_scope(name_hint="else"):
                        _unused = pl.yield_(x)
                return x

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
            def main(self, flag: pl.Scalar[pl.BOOL], x: pl.Tensor[[16], pl.FP32]):
                if flag:
                    with pl.manual_scope(name_hint="then"):
                        pass
                else:
                    with pl.manual_scope(name_hint="else"):
                        pass
                return x

        After = passes.simplify()(Before)
        ir.assert_structural_equal(After, Expected)
        ir.assert_structural_equal(After, pl.parse(str(After)))

    def test_for_carry_prunes_wrapped_yield_slots(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
            def main(self, x: pl.Tensor[[16], pl.FP32]):
                for i, (acc, dead) in pl.range(4, init_values=(x, x)):
                    with pl.manual_scope():
                        result, _unused = pl.yield_(x, x)
                return result

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
            def main(self, x: pl.Tensor[[16], pl.FP32]):
                for i, (acc,) in pl.range(4, init_values=(x,)):
                    with pl.manual_scope():
                        result = pl.yield_(x)
                return result

        After = passes.simplify()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_while_carry_prunes_wrapped_yield_slots(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
            def main(self, flag: pl.Scalar[pl.BOOL], x: pl.Tensor[[16], pl.FP32]):
                for acc, dead in pl.while_(init_values=(x, x)):
                    pl.cond(flag)
                    with pl.manual_scope():
                        result, _unused = pl.yield_(x, x)
                return result

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
            def main(self, flag: pl.Scalar[pl.BOOL], x: pl.Tensor[[16], pl.FP32]):
                for (acc,) in pl.while_(init_values=(x,)):
                    pl.cond(flag)
                    with pl.manual_scope():
                        result = pl.yield_(x)
                return result

        After = passes.simplify()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_prunes_unused_slots_from_nested_for_and_while(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
            def main(self, flag: pl.Scalar[pl.BOOL], x: pl.Tensor[[16], pl.FP32]):
                for acc, dead in pl.while_(init_values=(x, x)):
                    pl.cond(flag)
                    for i, (inner, spare) in pl.range(4, init_values=(acc, x)):
                        updated = pl.tensor.add(inner, 1.0)
                        current, _unused_inner = pl.yield_(updated, x)
                    result, _unused_outer = pl.yield_(current, x)
                return result

        after = passes.simplify()(Before)
        function = next(iter(after.functions.values()))
        outer, result = ir.flatten_to_stmts(function.body)
        assert isinstance(outer, ir.WhileStmt)
        assert isinstance(result, ir.ReturnStmt)
        (inner,) = outer.body.stmts.stmts
        assert isinstance(inner, ir.ForStmt)
        # Pruning each dead slot must keep the surviving chain from the outer
        # carry through the inner loop's result to the function return.
        (outer_carry,) = outer.iter_args
        (inner_carry,) = inner.iter_args
        (inner_result,) = inner.return_vars
        (outer_result,) = outer.return_vars
        assert inner_carry.initValue is outer_carry
        assert len(inner.body.yield_values) == 1
        (inner_yield,) = outer.body.yield_values
        (returned_value,) = result.value
        assert inner_yield is inner_result
        assert returned_value is outer_result

    def test_single_trip_loop_preserves_scope(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
            def main(self, x: pl.Tensor[[16], pl.FP32]):
                for i, (acc,) in pl.range(1, init_values=(x,)):
                    with pl.manual_scope():
                        updated = pl.tensor.add(acc, 1.0)
                        result = pl.yield_(updated)
                return result

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
            def main(self, x: pl.Tensor[[16], pl.FP32]):
                with pl.manual_scope():
                    result = pl.tensor.add(x, 1.0)
                return result

        After = passes.simplify()(Before)
        ir.assert_structural_equal(After, Expected)

    @pytest.mark.parametrize("loop_kind", ["for", "while"])
    def test_loop_removes_all_slots_preserving_empty_scope(self, loop_kind):
        header = (
            "for i, (dead,) in pl.range(4, init_values=(x,)):"
            if loop_kind == "for"
            else "for (dead,) in pl.while_(init_values=(x,)):"
        )
        condition = "            pl.cond(flag)\n" if loop_kind == "while" else ""
        expected_header = "for i in pl.range(4):" if loop_kind == "for" else "while flag:"
        Before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
    def main(self, flag: pl.Scalar[pl.BOOL], x: pl.Tensor[[16], pl.FP32]):
        {header}
{condition}            with pl.manual_scope(name_hint="iteration"):
                _unused = pl.yield_(x)
        return x
""")
        Expected = pl.parse_program(f"""
@pl.program
class Expected:
    @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
    def main(self, flag: pl.Scalar[pl.BOOL], x: pl.Tensor[[16], pl.FP32]):
        {expected_header}
            with pl.manual_scope(name_hint="iteration"):
                pass
        return x
""")
        After = passes.simplify()(Before)
        ir.assert_structural_equal(After, Expected)
        ir.assert_structural_equal(After, pl.parse(str(After)))

    def test_constant_if_preserves_split_scope(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(self, x: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec]):
                if True:
                    for lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                        result = pl.yield_(x)
                else:
                    result = pl.yield_(x)
                return result

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main(self, x: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec]):
                for lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                    pass
                return x

        After = passes.simplify()(Before)
        ir.assert_structural_equal(After, Expected)
        ir.assert_structural_equal(After, pl.parse(str(After)))


class TestEffectfulYieldsKeepControlFlow:
    """A call in a yield must stay at its evaluation site, even with no readers."""

    def test_constant_if_keeps_nested_call_yield(self):
        @pl.program
        class Before:
            @pl.function
            def main(self, t: pl.Tensor[[1], pl.INDEX], destination: pl.Out[pl.Tensor[[1], pl.INDEX]]):
                if True:
                    value = pl.yield_(pl.tensor.read(t, [0]) + 1)
                else:
                    value = pl.yield_(pl.const(0, pl.INDEX))
                return pl.write(destination, [0], value + value)

        @pl.program
        class Expected:
            @pl.function
            def main(self, t: pl.Tensor[[1], pl.INDEX], destination: pl.Out[pl.Tensor[[1], pl.INDEX]]):
                if True:
                    value = pl.yield_(pl.tensor.read(t, [0]) + 1)
                else:
                    value = pl.yield_(pl.const(0, pl.INDEX))
                return pl.write(destination, [0], value * 2)

        # Reusing an expression would duplicate the read; the whole IfStmt stays.
        After = passes.simplify()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_single_trip_loop_keeps_unused_call_yield(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
            def main(self, t: pl.Tensor[[1], pl.INDEX]):
                for i, (acc,) in pl.range(1, init_values=(pl.const(0, pl.INDEX),)):
                    with pl.manual_scope():
                        _result = pl.yield_(pl.tensor.read(t, [0]))
                return t

        # Both the folding guard and DCE must preserve this otherwise-unused call.
        After = passes.simplify()(Before)
        ir.assert_structural_equal(After, Before)

    def test_bound_submit_result_can_fold_inside_manual_scope(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self, x: pl.Tensor[[16], pl.FP32], out: pl.Out[pl.Tensor[[16], pl.FP32]]
            ) -> pl.Tensor[[16], pl.FP32]:
                return pl.assemble(out, x, [0])

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self, x: pl.Tensor[[16], pl.FP32], dep: pl.Scalar[pl.TASK_ID]):
                with pl.manual_scope():
                    if True:
                        kernel_out = pl.create_tensor([16], dtype=pl.FP32)
                        out, tid = pl.submit(self.kernel, x, kernel_out, deps=[dep])
                        result, ready = pl.yield_(out, tid)
                    else:
                        kernel_out_2 = pl.create_tensor([16], dtype=pl.FP32)
                        other, other_tid = pl.submit(self.kernel, x, kernel_out_2, deps=[dep])
                        result, ready = pl.yield_(other, other_tid)
                    return result, ready

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self, x: pl.Tensor[[16], pl.FP32], out: pl.Out[pl.Tensor[[16], pl.FP32]]
            ) -> pl.Tensor[[16], pl.FP32]:
                return pl.assemble(out, x, [0])

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self, x: pl.Tensor[[16], pl.FP32], dep: pl.Scalar[pl.TASK_ID]):
                with pl.manual_scope():
                    kernel_out = pl.create_tensor([16], dtype=pl.FP32)
                    out, tid = pl.submit(self.kernel, x, kernel_out, deps=[dep])
                    return out, tid

        # The launch has already been evaluated: folding reuses its two values,
        # preserving exactly one Submit, its dependency, and its runtime scope.
        After = passes.simplify()(Before)
        ir.assert_structural_equal(After, Expected)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
