# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for Python IRVisitor and IRMutator."""

import pypto.language as pl
import pytest
from pypto import ir, passes


def _submit_program() -> ir.Program:
    """Program with two ``pl.submit`` launches (the second depends on the first)."""

    @pl.program
    class Prog:
        @pl.function
        def kernel(self) -> pl.Scalar[pl.TASK_ID]:
            return pl.system.task_invalid()

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self) -> pl.Scalar[pl.TASK_ID]:
            with pl.manual_scope():
                a, atid = pl.submit(self.kernel)
                b, btid = pl.submit(self.kernel, deps=[atid])
            return pl.system.task_invalid()

    return Prog


class TestIRVisitor:
    """Tests for the Python IRVisitor base class."""

    def test_count_for_stmts(self):
        """Visitor subclass counts ForStmt nodes."""

        @pl.program
        class Prog:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                for i in pl.range(0, 64):
                    x = pl.add(x, 1.0)
                return pl.assemble(destination, x, [0])

        class Counter(ir.IRVisitor):
            def __init__(self):
                super().__init__()
                self.count = 0

            def visit_for_stmt(self, op):
                self.count += 1
                super().visit_for_stmt(op)

        counter = Counter()
        counter.visit_program(Prog)
        assert counter.count == 1

    def test_collect_call_op_names(self):
        """Visitor can collect all Call op names."""

        @pl.program
        class Prog:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                y = pl.add(x, 1.0)
                z = pl.mul(y, 2.0)
                return pl.assemble(destination, z, [0])

        class CallCollector(ir.IRVisitor):
            def __init__(self):
                super().__init__()
                self.op_names: list[str] = []

            def visit_call(self, op):
                self.op_names.append(op.op.name)
                super().visit_call(op)

        collector = CallCollector()
        collector.visit_program(Prog)
        assert "tensor.adds" in collector.op_names
        assert "tensor.muls" in collector.op_names

    def test_super_delegation_recurses(self):
        """super().visit_for_stmt() correctly recurses into children."""

        @pl.program
        class Prog:
            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                for i in pl.range(0, 64):
                    x = pl.add(x, 1.0)
                return x

        class ForAndCallCounter(ir.IRVisitor):
            def __init__(self):
                super().__init__()
                self.for_count = 0
                self.call_count = 0

            def visit_for_stmt(self, op):
                self.for_count += 1
                super().visit_for_stmt(op)  # Must recurse to find calls inside

            def visit_call(self, op):
                self.call_count += 1
                super().visit_call(op)

        counter = ForAndCallCounter()
        counter.visit_program(Prog)
        assert counter.for_count == 1
        assert counter.call_count == 1  # add call inside loop body

    def test_visit_binary_expr_grouped(self):
        """visit_binary_expr handles all binary expression types."""
        span = ir.Span("test", 0, 0)
        a = ir.ConstInt(1, ir.DataType.INT32, span)
        b = ir.ConstInt(2, ir.DataType.INT32, span)
        add = ir.Add(a, b, ir.DataType.INT32, span)

        class BinaryCounter(ir.IRVisitor):
            def __init__(self):
                super().__init__()
                self.binary_count = 0

            def visit_binary_expr(self, op):
                self.binary_count += 1
                super().visit_binary_expr(op)

        counter = BinaryCounter()
        counter.visit_expr(add)
        assert counter.binary_count == 1

    def test_visit_submit_hook_fires_and_recurses(self):
        """visit_submit fires per Submit; super() recurses into args and deps."""

        prog = _submit_program()

        class SubmitCollector(ir.IRVisitor):
            def __init__(self):
                super().__init__()
                self.submits: list[ir.Submit] = []
                self.dep_counts: list[int] = []

            def visit_submit(self, op):
                self.submits.append(op)
                self.dep_counts.append(len(op.deps))
                super().visit_submit(op)

        collector = SubmitCollector()
        collector.visit_program(prog)
        assert len(collector.submits) == 2
        assert sorted(collector.dep_counts) == [0, 1]

    def test_default_visitor_no_crash(self):
        """Default IRVisitor traverses without crashing."""

        @pl.program
        class Prog:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                for i in pl.range(0, 64):
                    x = pl.add(x, 1.0)
                return pl.assemble(destination, x, [0])

        visitor = ir.IRVisitor()
        visitor.visit_program(Prog)  # Should not raise


class TestIRMutator:
    """Tests for the Python IRMutator base class."""

    def test_identity_returns_same_object(self):
        """Default mutator returns the exact same program (identity transform)."""

        @pl.program
        class Prog:
            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                y = pl.add(x, 1.0)
                return y

        mutator = ir.IRMutator()
        result = mutator.visit_program(Prog)
        assert result is Prog

    def test_visit_submit_identity_preserves_kind(self):
        """visit_submit fires in the mutator; super() preserves Submit-ness and deps."""

        prog = _submit_program()

        class SubmitTracer(ir.IRMutator):
            def __init__(self):
                super().__init__()
                self.count = 0

            def visit_submit(self, op):
                self.count += 1
                result = super().visit_submit(op)
                assert isinstance(result, ir.Submit)
                assert len(result.deps) == len(op.deps)
                return result

        tracer = SubmitTracer()
        result = tracer.visit_program(prog)
        assert tracer.count == 2
        assert result is prog

    def test_default_mutator_no_crash(self):
        """Default IRMutator traverses complex IR without crashing."""

        @pl.program
        class Prog:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                for i in pl.range(0, 64):
                    x = pl.add(x, 1.0)
                return pl.assemble(destination, x, [0])

        mutator = ir.IRMutator()
        result = mutator.visit_program(Prog)
        assert result is Prog
        ir.assert_structural_equal(result, Prog)


class TestPipelineIntegration:
    """Tests for integrating Python visitors/mutators with the C++ pass pipeline."""

    def test_python_pass_in_pipeline(self):
        """Python mutator works as a C++ pass via create_program_pass."""

        @pl.program
        class Prog:
            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32]):
                _y = pl.add(x, 1.0)

        # Identity mutator wrapped as a pass
        my_pass = passes.create_program_pass(
            lambda prog: ir.IRMutator().visit_program(prog),
            "IdentityPythonPass",
        )
        pipeline = passes.PassPipeline()
        pipeline.add_pass(my_pass)
        result = pipeline.run(Prog)
        assert result is not None
        ir.assert_structural_equal(result, Prog)

    def test_analysis_pass_via_callback(self):
        """Python visitor can be used as analysis via create_program_pass."""

        call_count_holder = [0]

        def analysis_transform(prog):
            class Counter(ir.IRVisitor):
                def __init__(self):
                    super().__init__()
                    self.count = 0

                def visit_call(self, op):
                    self.count += 1
                    super().visit_call(op)

            counter = Counter()
            counter.visit_program(prog)
            call_count_holder[0] = counter.count
            return prog  # analysis only, return unchanged

        @pl.program
        class Prog:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                y = pl.add(x, 1.0)
                z = pl.mul(y, 2.0)
                return pl.assemble(destination, z, [0])

        my_pass = passes.create_program_pass(analysis_transform, "AnalysisPass")
        my_pass(Prog)
        assert call_count_holder[0] >= 2  # at least add and mul


@pytest.mark.parametrize("base", [ir.IRVisitor, ir.IRMutator])
def test_all_trampoline_handlers_fit_one_instance(base):
    """A Python subclass must have enough nanobind slots for every node handler."""

    class Walker(base):  # pyright: ignore[reportUntypedBaseClass]
        pass

    def forward(name):
        def visit(self, node):
            return getattr(super(Walker, self), name)(node)

        return visit

    for name in dir(base):
        if name.startswith("visit_"):
            setattr(Walker, name, forward(name))

    walker = Walker()
    span = ir.Span.unknown()
    scalar = ir.ScalarType(pl.INT32)
    var = ir.Var("x", scalar, span)
    one = ir.ConstInt(1, pl.INT32, span)
    two = ir.ConstInt(2, pl.INT32, span)
    condition = ir.ConstBool(True, span)
    tup = ir.MakeTuple([one], span)
    expressions: list[ir.Expr] = [
        var,
        ir.IterArg("carry", scalar, one, span),
        ir.MemRef("mem", 0, 64, span),
        ir.WindowBuffer(ir.Var("ptr", ir.PtrType(), span), two),
        one,
        ir.ConstFloat(1.0, pl.FP32, span),
        condition,
        ir.Call(ir.Op("opaque"), [], {}, scalar, span),
        ir.Submit(ir.GlobalVar("task"), [], [], ir.ScalarType(pl.TASK_ID), span),
        tup,
        ir.TupleGetItemExpr(tup, 0, span),
        ir.Cast(one, pl.INT64, span),
    ]
    for name in (
        "Add",
        "Sub",
        "Mul",
        "FloorDiv",
        "FloorMod",
        "FloatDiv",
        "Min",
        "Max",
        "Pow",
        "Eq",
        "Ne",
        "Lt",
        "Le",
        "Gt",
        "Ge",
        "BitAnd",
        "BitOr",
        "BitXor",
        "BitShiftLeft",
        "BitShiftRight",
    ):
        dtype = pl.BOOL if name in ("Eq", "Ne", "Lt", "Le", "Gt", "Ge") else pl.INT32
        expressions.append(getattr(ir, name)(one, two, dtype, span))
    for name in ("And", "Or", "Xor"):
        expressions.append(getattr(ir, name)(condition, condition, pl.BOOL, span))
    for name in ("Abs", "Neg", "BitNot"):
        expressions.append(getattr(ir, name)(one, pl.INT32, span))
    expressions.append(ir.Not(condition, pl.BOOL, span))
    for expr in expressions:
        walker.visit_expr(expr)

    body = ir.EvalStmt(one, span)
    statements = [
        ir.AssignStmt(var, one, span),
        ir.IfStmt(condition, ir.ControlFlowBody([body], [], span), ir.ControlFlowBody(span), [], span),
        ir.ForStmt(var, one, two, one, [], ir.ControlFlowBody([body], [], span), [], span),
        ir.WhileStmt(condition, [], ir.ControlFlowBody([body], [], span), [], span),
        ir.InCoreScopeStmt(body=body, span=span),
        ir.ClusterScopeStmt(body=body, span=span),
        ir.GraphScopeStmt("graph", body=body, span=span),
        ir.RegScopeStmt("reg", body, span),
        ir.HierarchyScopeStmt(ir.Level.CORE_GROUP, body=body, span=span),
        ir.SpmdScopeStmt(1, body=body, span=span),
        ir.SplitAivScopeStmt(ir.SplitMode.NONE, body=body, span=span),
        ir.RuntimeScopeStmt(body=body, span=span),
        ir.SeqStmts([body], span),
        ir.ReturnStmt([], span),
        body,
        ir.BreakStmt(span),
        ir.ContinueStmt(span),
    ]
    walker.visit_control_flow_body(ir.ControlFlowBody(span))
    for stmt in statements:
        walker.visit_stmt(stmt)
    walker.visit_program(ir.Program([ir.Function("f", [], [], body, span)], "AllHandlers", span))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
