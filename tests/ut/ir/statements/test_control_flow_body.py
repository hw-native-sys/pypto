# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Control-flow body representation, transformations, and code generation."""

import ast
import re

import pypto.language as pl
import pytest
from pypto import DataType, backend, codegen, ir, passes
from pypto.backend import BackendType


def test_flat_sequence_and_immutable_updates():
    span = ir.Span.unknown()
    yield_span = ir.Span("branch.py", 4, 0, 4, 12)
    value = ir.ConstInt(1, DataType.INDEX, span)
    first = ir.EvalStmt(value, span)
    second = ir.EvalStmt(value, span)
    empty = ir.ControlFlowBody(span)
    assert empty.is_empty()
    assert ir.python_print(empty) == "pass"
    assert "pl.yield_(" in ir.python_print(empty.with_yield_values([value]))
    assert isinstance(empty.stmts, ir.SeqStmts)
    assert empty.stmts.stmts == []
    nested = ir.SeqStmts([ir.SeqStmts([], span), ir.SeqStmts([first], span)], span)
    body = ir.ControlFlowBody(nested, [value], span, yield_span)
    assert isinstance(body, ir.IRNode)
    assert not isinstance(body, ir.Stmt)
    assert body.stmts.stmts == [first]
    assert body.append_stmt(second).stmts.stmts == [first, second]
    assert body.prepend_stmt(second).stmts.stmts == [second, first]
    assert body.with_stmts([nested, second]).stmts.stmts == [first, second]
    assert body.with_stmts(nested).stmts.stmts == [first]
    assert body.with_stmts([]).yield_values == [value]
    assert not body.with_stmts([]).is_empty()
    assert body.with_yield_values([]).yield_span.filename == "branch.py"
    assert body.with_yield_values([], span).yield_span.filename == span.filename
    assert body.yield_values == [value]
    assert body.stmts.stmts == [first]


def test_singleton_unwrapping_preserves_body_identity():
    class Unwrap(ir.IRMutator):
        def visit_seq_stmts(self, op):
            assert len(op.stmts) == 1
            return op.stmts[0]

    span = ir.Span.unknown()
    body = ir.ControlFlowBody([ir.EvalStmt(ir.ConstInt(1, DataType.INDEX, span), span)], [], span)
    assert Unwrap().visit_control_flow_body(body) is body

    class Nest(ir.IRMutator):
        def visit_seq_stmts(self, op):
            return ir.SeqStmts([ir.SeqStmts(op.stmts, op.span)], op.span)

    assert Nest().visit_control_flow_body(body) is body


@pytest.mark.parametrize("kind", ["if", "for", "while"])
def test_constructor_checks_and_serialization(kind, tmp_path):
    span = ir.Span.unknown()
    yield_span = ir.Span("region.py", 2, 0, 2, 12)
    one = ir.ConstInt(1, DataType.INDEX, span)
    cond = ir.ConstBool(True, span)
    rv = ir.Var("result", one.type, span)
    initial = ir.IterArg("carry", one.type, one, span)
    valid = ir.ControlFlowBody([], [one], span, yield_span)
    empty = ir.ControlFlowBody(span)

    def region(body):
        if kind == "if":
            return ir.IfStmt(cond, valid, body, [rv], span)
        if kind == "for":
            return ir.ForStmt(ir.Var("i", one.type, span), one, one, one, [initial], body, [rv], span)
        return ir.WhileStmt(cond, [initial], body, [rv], span)

    with pytest.raises(ValueError, match="yield"):
        region(empty)
    before = region(valid)
    path = str(tmp_path / f"{kind}.msgpack")
    ir.serialize_to_file(before, path)
    after = ir.deserialize_from_file(path)
    ir.assert_structural_equal(before, after, enable_auto_mapping=True)
    assert isinstance(after, (ir.IfStmt, ir.ForStmt, ir.WhileStmt))
    bodies = [after.then_body, after.else_body] if isinstance(after, ir.IfStmt) else [after.body]
    for body in bodies:
        assert not body.stmts.stmts
        assert len(body.yield_values) == 1
        assert body.yield_span.filename == "region.py"


def test_manual_scope_yield_prints_after_scope_and_reparses():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, n: pl.Scalar[pl.INDEX]) -> pl.Scalar[pl.INDEX]:
            if n > 0:
                with pl.scope(mode=pl.ScopeMode.MANUAL):
                    for i, (count,) in pl.range(n, init_values=(n,)):
                        loop_result = pl.yield_(count + i)
                    result = pl.yield_(loop_result)
            else:
                result = pl.yield_(n)
            return result

    program = passes.simplify()(passes.convert_to_ssa()(Before))
    source = ir.python_print(program)
    branch = next(node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.If))
    assert isinstance(branch.body[-2], ast.With)
    assert isinstance(branch.body[-1], (ast.AnnAssign, ast.Assign))
    assert "yield_(" in ast.unparse(branch.body[-1])
    ir.assert_structural_equal(program, pl.parse_program(source))


def test_duplicate_yield_in_transparent_scope_is_rejected():
    span = ir.Span.unknown()
    builder = ir.IRBuilder()
    with builder.function("main"):
        with builder.if_stmt(ir.ConstBool(True, span)):
            with builder.scope(ir.ScopeKind.Runtime, manual=True):
                builder.set_yield([], span)
            with pytest.raises(ValueError, match="Duplicate pl.yield_"):
                builder.set_yield([], span)


def test_append_before_yield_survives_simplify():
    span = ir.Span.unknown()
    typ = ir.ScalarType(DataType.INDEX)
    arg = ir.Var("arg", typ, span)
    result = ir.Var("result", typ, span)
    cond = ir.Var("cond", ir.ScalarType(DataType.BOOL), span)
    release = ir.EvalStmt(ir.create_op_call("system.bar_all", [], {}, span), span)
    body = ir.ControlFlowBody([], [arg], span).append_stmt(release)
    assert body.stmts.stmts == [release]
    assert body.yield_values == [arg]
    branch = ir.IfStmt(
        cond, body, ir.ControlFlowBody([], [ir.ConstInt(0, DataType.INDEX, span)], span), [result], span
    )
    func = ir.Function(
        "main", [cond, arg], [typ], ir.SeqStmts([branch, ir.ReturnStmt([result], span)], span), span
    )
    program = passes.simplify()(ir.Program([func], "P", span))
    text = ir.python_print(program)
    assert text.index("pl.system.barrier(") < text.index("yield_(")


def test_materialized_scope_contains_phi_assignment():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, n: pl.Scalar[pl.INDEX]):
            if n > 0:
                positive = n + 1
                result = pl.yield_(positive)
            else:
                negative = n - 1
                result = pl.yield_(negative)  # noqa: F841

    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    program = passes.derive_call_directions()(passes.normalize_return_order()(Before))
    program = passes.classify_iter_arg_carry()(passes.materialize_runtime_scopes()(program))
    func = program.get_function("main")
    assert func is not None
    cpp = codegen.generate_orchestration(program, func).code
    for local in ("positive", "negative"):
        assert re.search(
            r"SIMPLER_SCOPE\(\)\s*\{[^{}]*\b"
            + local
            + r"\s*=[^{};]+;[^{}]*\bresult\s*=\s*"
            + local
            + r"\s*;\s*\}",
            cpp,
        ), cpp
