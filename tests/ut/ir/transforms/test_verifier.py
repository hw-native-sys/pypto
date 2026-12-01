# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for PropertyVerifierRegistry-based verification."""

import time

import pypto
import pypto.language as pl
import pytest
from pypto import DataType, ir, passes
from pypto.ir import builder


def _make_ssa_violating_program() -> ir.Program:
    """Create a program with a genuine SSA violation (same Var assigned twice)."""
    span = ir.Span.unknown()
    scalar_type = ir.ScalarType(DataType.INT64)
    a = ir.Var("a", scalar_type, span)
    x = ir.Var("x", scalar_type, span)

    # Assign to the same Var pointer twice — genuine SSA violation
    assign1 = ir.AssignStmt(x, a, span)
    assign2 = ir.AssignStmt(x, a, span)
    return_stmt = ir.ReturnStmt([x], span)
    body = ir.SeqStmts([assign1, assign2, return_stmt], span)

    func = ir.Function("test_ssa_error", [a], [scalar_type], body, span)
    return ir.Program([func], "test_program", span)


def test_registry_verify_valid_program():
    """Test PropertyVerifierRegistry.verify on valid SSA program."""
    ib = builder.IRBuilder()

    with ib.function("test_valid") as f:
        a = f.param("a", ir.ScalarType(DataType.INT64))
        b = f.param("b", ir.ScalarType(DataType.INT64))
        f.return_type(ir.ScalarType(DataType.INT64))

        x = ib.let("x", a)
        ib.let("y", b)
        z = ib.let("z", x)

        ib.return_stmt(z)

    func = f.get_result()
    program = ir.Program([func], "test_program", ir.Span.unknown())

    props = passes.get_default_verify_properties()
    diagnostics = passes.PropertyVerifierRegistry.verify(props, program)
    assert len(diagnostics) == 0


def test_registry_verify_ssa_error():
    """Test PropertyVerifierRegistry.verify detects SSA errors."""
    program = _make_ssa_violating_program()

    props = passes.get_default_verify_properties()
    diagnostics = passes.PropertyVerifierRegistry.verify(props, program)

    assert len(diagnostics) > 0
    assert all(d.severity == passes.DiagnosticSeverity.Error for d in diagnostics)
    assert any(d.rule_name == "SSAVerify" for d in diagnostics)


def test_registry_verify_without_ssa():
    """Test disabling SSA verification by removing property from set."""
    program = _make_ssa_violating_program()

    props = passes.get_default_verify_properties()
    props.remove(passes.IRProperty.SSAForm)

    diagnostics = passes.PropertyVerifierRegistry.verify(props, program)
    assert all(d.rule_name != "SSAVerify" for d in diagnostics)


def test_registry_verify_or_throw_no_error():
    """Test verify_or_throw on valid program (should not throw)."""
    ib = builder.IRBuilder()

    with ib.function("test_no_throw") as f:
        a = f.param("a", ir.ScalarType(DataType.INT64))
        f.return_type(ir.ScalarType(DataType.INT64))

        x = ib.let("x", a)
        ib.return_stmt(x)

    func = f.get_result()
    program = ir.Program([func], "test_program", ir.Span.unknown())

    props = passes.get_default_verify_properties()
    passes.PropertyVerifierRegistry.verify_or_throw(props, program)


def test_registry_verify_or_throw_with_error():
    """Test verify_or_throw on invalid program (should throw)."""
    program = _make_ssa_violating_program()

    props = passes.get_default_verify_properties()
    with pytest.raises(pypto.Error, match="IR Verification Report"):
        passes.PropertyVerifierRegistry.verify_or_throw(props, program)


def test_registry_generate_report():
    """Test generating verification report."""
    program = _make_ssa_violating_program()

    props = passes.get_default_verify_properties()
    diagnostics = passes.PropertyVerifierRegistry.verify(props, program)

    report = passes.PropertyVerifierRegistry.generate_report(diagnostics)
    assert "IR Verification Report" in report
    assert "SSAVerify" in report
    assert len(report) > 0


def test_verifier_as_pass():
    """Test using verifier as a Pass."""
    ib = builder.IRBuilder()

    with ib.function("test_pass") as f:
        a = f.param("a", ir.ScalarType(DataType.INT64))
        f.return_type(ir.ScalarType(DataType.INT64))

        x = ib.let("x", a)
        ib.return_stmt(x)

    func = f.get_result()
    program = ir.Program([func], "test_program", ir.Span.unknown())

    # Create verifier pass (defaults to get_default_verify_properties())
    verify_pass = passes.run_verifier()
    result_program = verify_pass(program)

    assert result_program is not None


def test_verifier_pass_with_custom_properties():
    """Test verifier pass with custom property set (excluding SSA)."""
    program = _make_ssa_violating_program()

    # Create a property set without SSAForm
    props = passes.get_default_verify_properties()
    props.remove(passes.IRProperty.SSAForm)

    verify_pass = passes.run_verifier(properties=props)
    result_program = verify_pass(program)

    assert result_program is not None


def test_diagnostic_fields():
    """Test accessing Diagnostic fields."""
    program = _make_ssa_violating_program()

    props = passes.get_default_verify_properties()
    diagnostics = passes.PropertyVerifierRegistry.verify(props, program)

    assert len(diagnostics) > 0

    diag = diagnostics[0]
    assert diag.severity in [passes.DiagnosticSeverity.Error, passes.DiagnosticSeverity.Warning]
    assert isinstance(diag.rule_name, str)
    assert isinstance(diag.error_code, int)
    assert isinstance(diag.message, str)
    assert diag.span is not None


def test_get_default_verify_properties():
    """Test get_default_verify_properties returns expected set."""
    props = passes.get_default_verify_properties()
    assert props.contains(passes.IRProperty.SSAForm)
    assert props.contains(passes.IRProperty.TypeChecked)
    assert props.contains(passes.IRProperty.NoNestedCalls)
    assert props.contains(passes.IRProperty.BreakContinueValid)
    assert props.contains(passes.IRProperty.NoRedundantBlocks)
    assert props.contains(passes.IRProperty.OutParamNotShadowed)


def test_get_structural_properties():
    """Test get_structural_properties returns expected set."""
    props = passes.get_structural_properties()
    assert props.contains(passes.IRProperty.TypeChecked)
    assert props.contains(passes.IRProperty.BreakContinueValid)
    assert props.contains(passes.IRProperty.NoRedundantBlocks)
    assert props.contains(passes.IRProperty.OutParamNotShadowed)
    assert props.contains(passes.IRProperty.AssignTypeSymmetry)
    assert not props.contains(passes.IRProperty.SSAForm)


def test_verifier_if_condition_scalar_type_invalid():
    """Test TypeCheck detects non-scalar IfStmt condition."""
    # Create a tensor type for condition (invalid)
    tensor_type = ir.TensorType([ir.ConstInt(4, DataType.INT64, ir.Span.unknown())], DataType.INT64)
    scalar_type = ir.ScalarType(DataType.INT64)

    # Create variables
    cond_var = ir.Var("cond", tensor_type, ir.Span.unknown())
    a_var = ir.Var("a", scalar_type, ir.Span.unknown())
    b_var = ir.Var("b", scalar_type, ir.Span.unknown())
    x_var = ir.Var("x", scalar_type, ir.Span.unknown())
    y_var = ir.Var("y", scalar_type, ir.Span.unknown())
    return_var = ir.Var("return_var", scalar_type, ir.Span.unknown())

    # Create statements
    assign_cond = ir.AssignStmt(cond_var, a_var, ir.Span.unknown())
    assign_x = ir.AssignStmt(x_var, b_var, ir.Span.unknown())
    assign_y = ir.AssignStmt(y_var, a_var, ir.Span.unknown())
    yield_then = ir.ControlFlowBody([], [x_var], ir.Span.unknown(), ir.Span.unknown())
    yield_else = ir.ControlFlowBody([], [y_var], ir.Span.unknown(), ir.Span.unknown())

    then_body = ir.ControlFlowBody(
        [assign_x], yield_then.yield_values, ir.Span.unknown(), yield_then.yield_span
    )
    else_body = ir.ControlFlowBody(
        [assign_y], yield_else.yield_values, ir.Span.unknown(), yield_else.yield_span
    )

    # Create IfStmt with TensorType condition
    if_stmt = ir.IfStmt(cond_var, then_body, else_body, [return_var], ir.Span.unknown())

    return_stmt = ir.ReturnStmt([return_var], ir.Span.unknown())
    body = ir.SeqStmts([assign_cond, if_stmt, return_stmt], ir.Span.unknown())

    func = ir.Function("test_if_invalid", [a_var, b_var], [scalar_type], body, ir.Span.unknown())
    program = ir.Program([func], "test_program", ir.Span.unknown())

    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.TypeChecked)
    diagnostics = passes.PropertyVerifierRegistry.verify(props, program)

    # Should have TypeCheck error for condition with error code 106
    typecheck_diags = [d for d in diagnostics if d.rule_name == "TypeCheck" and d.error_code == 106]
    assert len(typecheck_diags) > 0
    assert "condition" in typecheck_diags[0].message.lower()
    assert "scalar" in typecheck_diags[0].message.lower()


def test_verifier_for_range_scalar_type_invalid():
    """Test TypeCheck detects non-scalar ForStmt range."""
    # Create types
    tensor_type = ir.TensorType([ir.ConstInt(4, DataType.INT64, ir.Span.unknown())], DataType.INT64)
    scalar_type = ir.ScalarType(DataType.INT64)

    # Create variables
    n_var = ir.Var("n", scalar_type, ir.Span.unknown())
    start_var = ir.Var("start", tensor_type, ir.Span.unknown())  # Invalid: TensorType
    stop_var = ir.Var("stop", tensor_type, ir.Span.unknown())  # Invalid: TensorType
    step_var = ir.Var("step", tensor_type, ir.Span.unknown())  # Invalid: TensorType
    i_var = ir.Var("i", scalar_type, ir.Span.unknown())
    sum_var = ir.Var("sum", scalar_type, ir.Span.unknown())
    iter_arg = ir.IterArg("iter_sum", scalar_type, sum_var, ir.Span.unknown())
    new_sum_var = ir.Var("new_sum", scalar_type, ir.Span.unknown())
    result_var = ir.Var("result", scalar_type, ir.Span.unknown())

    # Create statements
    assign_start = ir.AssignStmt(
        start_var, ir.ConstInt(0, DataType.INT64, ir.Span.unknown()), ir.Span.unknown()
    )
    assign_stop = ir.AssignStmt(stop_var, n_var, ir.Span.unknown())
    assign_step = ir.AssignStmt(
        step_var, ir.ConstInt(1, DataType.INT64, ir.Span.unknown()), ir.Span.unknown()
    )
    assign_sum = ir.AssignStmt(sum_var, ir.ConstInt(0, DataType.INT64, ir.Span.unknown()), ir.Span.unknown())

    assign_new_sum = ir.AssignStmt(new_sum_var, iter_arg, ir.Span.unknown())
    yield_stmt = ir.ControlFlowBody([], [new_sum_var], ir.Span.unknown(), ir.Span.unknown())
    loop_body = ir.ControlFlowBody(
        [assign_new_sum], yield_stmt.yield_values, ir.Span.unknown(), yield_stmt.yield_span
    )

    # Create ForStmt with TensorType range
    for_stmt = ir.ForStmt(
        i_var, start_var, stop_var, step_var, [iter_arg], loop_body, [result_var], ir.Span.unknown()
    )

    return_stmt = ir.ReturnStmt([result_var], ir.Span.unknown())
    body = ir.SeqStmts(
        [assign_start, assign_stop, assign_step, assign_sum, for_stmt, return_stmt], ir.Span.unknown()
    )

    func = ir.Function("test_for_invalid", [n_var], [scalar_type], body, ir.Span.unknown())
    program = ir.Program([func], "test_program", ir.Span.unknown())

    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.TypeChecked)
    diagnostics = passes.PropertyVerifierRegistry.verify(props, program)

    # Should have TypeCheck errors for range (start, stop, step) with error code 107
    typecheck_diags = [d for d in diagnostics if d.rule_name == "TypeCheck" and d.error_code == 107]
    assert len(typecheck_diags) >= 3  # At least one for each: start, stop, step
    # Check that error messages mention range-related terms
    for diag in typecheck_diags:
        assert any(keyword in diag.message.lower() for keyword in ["start", "stop", "step"])
        assert "scalar" in diag.message.lower()


def _make_nested_seq_stmt_program(nested: bool) -> ir.Program:
    """Create a program with or without nested SeqStmts.

    Args:
        nested: If True, wraps assign in an inner SeqStmts to create a violation.
    """
    span = ir.Span.unknown()
    scalar_type = ir.ScalarType(DataType.INT64)
    a = ir.Var("a", scalar_type, span)
    x = ir.Var("x", scalar_type, span)

    assign = ir.AssignStmt(x, a, span)
    return_stmt = ir.ReturnStmt([x], span)

    if nested:
        inner_seq = ir.SeqStmts([assign], span)
        body = ir.SeqStmts([inner_seq, return_stmt], span)
    else:
        body = ir.SeqStmts([assign, return_stmt], span)

    func = ir.Function("test_func", [a], [scalar_type], body, span)
    return ir.Program([func], "test_program", span)


def test_no_nested_seq_stmt_valid():
    """Test NoRedundantBlocks verifier passes on valid program (no nested SeqStmts)."""
    program = _make_nested_seq_stmt_program(nested=False)

    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.NoRedundantBlocks)
    diagnostics = passes.PropertyVerifierRegistry.verify(props, program)
    assert len(diagnostics) == 0


def test_no_nested_seq_stmt_invalid():
    """Test NoRedundantBlocks verifier detects SeqStmts nested inside SeqStmts."""
    program = _make_nested_seq_stmt_program(nested=True)

    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.NoRedundantBlocks)
    diagnostics = passes.PropertyVerifierRegistry.verify(props, program)

    assert len(diagnostics) > 0
    assert all(d.severity == passes.DiagnosticSeverity.Error for d in diagnostics)
    assert any(d.rule_name == "NoRedundantBlocks" for d in diagnostics)


def test_normalized_stmt_structure_diagnostics_keep_property_name():
    """NormalizedStmtStructure diagnostics should keep their own property name."""
    program = _make_nested_seq_stmt_program(nested=True)

    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.NormalizedStmtStructure)
    diagnostics = passes.PropertyVerifierRegistry.verify(props, program)

    assert len(diagnostics) > 0
    assert all(d.severity == passes.DiagnosticSeverity.Error for d in diagnostics)
    assert any(d.rule_name == "NormalizedStmtStructure" for d in diagnostics)
    assert all(d.rule_name != "NoRedundantBlocks" for d in diagnostics)


def test_verification_instrument_checks_structural_before_pass():
    """Test VerificationInstrument checks structural properties before a pass.

    Constructs IR that violates NoRedundantBlocks and verifies the instrument
    catches it before the pass even runs.
    """
    program = _make_nested_seq_stmt_program(nested=True)

    with pytest.raises(pypto.Error, match="Pre-verification failed"):
        with passes.PassContext([passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)]):
            passes.normalize_stmt_structure()(program)


def test_verification_instrument_checks_structural_after_pass():
    """Test VerificationInstrument checks structural properties after a pass.

    Runs a valid program through a pass and verifies no structural violation
    is raised — proving the after-pass check runs successfully.
    """
    ib = builder.IRBuilder()

    with ib.function("test_after") as f:
        a = f.param("a", ir.ScalarType(DataType.INT64))
        f.return_type(ir.ScalarType(DataType.INT64))
        x = ib.let("x", a)
        ib.return_stmt(x)

    func = f.get_result()
    program = ir.Program([func], "test_program", ir.Span.unknown())

    # Should not raise — structural properties hold after pass
    with passes.PassContext([passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)]):
        result = passes.convert_to_ssa()(program)
    assert result is not None


def _make_out_param_reassigned_program() -> ir.Program:
    """Create a program where an Out parameter is reassigned."""
    span = ir.Span.unknown()
    tensor_type = ir.TensorType([ir.ConstInt(64, DataType.INT64, span)], DataType.FP32)

    # Parameters: a (In), c (Out)
    a = ir.Var("a", tensor_type, span)
    c = ir.Var("c", tensor_type, span)

    # c = tensor.create([64], FP32) — reassigns Out param
    create_call = ir.create_op_call(
        "tensor.create",
        [ir.MakeTuple([ir.ConstInt(64, DataType.INT64, span)], span)],
        {"dtype": DataType.FP32},
        span,
    )
    assign_c = ir.AssignStmt(c, create_call, span)
    return_stmt = ir.ReturnStmt([c], span)
    body = ir.SeqStmts([assign_c, return_stmt], span)

    func = ir.Function(
        "test_out_shadow",
        [a, (c, ir.ParamDirection.Out)],
        [tensor_type],
        body,
        span,
    )
    return ir.Program([func], "test_program", span)


def test_out_param_reassigned_detected():
    """Test OutParamNotShadowed verifier detects reassignment of Out param."""
    program = _make_out_param_reassigned_program()

    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.OutParamNotShadowed)
    diagnostics = passes.PropertyVerifierRegistry.verify(props, program)

    assert len(diagnostics) > 0
    assert all(d.severity == passes.DiagnosticSeverity.Error for d in diagnostics)
    assert any(d.rule_name == "OutParamNotShadowed" for d in diagnostics)
    assert any("'c'" in d.message and "Out" in d.message for d in diagnostics)


def test_out_param_reassigned_by_tensor_full_detected():
    """Test OutParamNotShadowed verifier detects reassignment via tensor.full."""
    span = ir.Span.unknown()
    tensor_type = ir.TensorType([ir.ConstInt(64, DataType.INT64, span)], DataType.FP32)

    a = ir.Var("a", tensor_type, span)
    c = ir.Var("c", tensor_type, span)

    # c = tensor.full([64], 0.0, FP32) — reassigns Out param
    full_call = ir.create_op_call(
        "tensor.full",
        [
            ir.MakeTuple([ir.ConstInt(64, DataType.INT64, span)], span),
            ir.ConstFloat(0.0, DataType.FP32, span),
        ],
        {"dtype": DataType.FP32},
        span,
    )
    assign_c = ir.AssignStmt(c, full_call, span)
    return_stmt = ir.ReturnStmt([c], span)
    body = ir.SeqStmts([assign_c, return_stmt], span)

    func = ir.Function(
        "test_full_shadow",
        [a, (c, ir.ParamDirection.Out)],
        [tensor_type],
        body,
        span,
    )
    program = ir.Program([func], "test_program", span)

    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.OutParamNotShadowed)
    diagnostics = passes.PropertyVerifierRegistry.verify(props, program)

    assert len(diagnostics) > 0
    assert any(d.rule_name == "OutParamNotShadowed" for d in diagnostics)
    assert any("tensor.full" in d.message for d in diagnostics)


def test_out_param_non_creating_reassignment_ok():
    """Test OutParamNotShadowed allows non-creating reassignment of Out param."""
    span = ir.Span.unknown()
    tensor_type = ir.TensorType([ir.ConstInt(64, DataType.INT64, span)], DataType.FP32)

    a = ir.Var("a", tensor_type, span)
    out = ir.Var("out", tensor_type, span)

    # out = tensor.assemble(out, ...) — legitimate reassignment (not tensor.create)
    assemble_call = ir.create_op_call(
        "tensor.assemble",
        [out, a, ir.MakeTuple([ir.ConstInt(0, DataType.INT64, span)], span)],
        span,
    )
    assign_out = ir.AssignStmt(out, assemble_call, span)
    return_stmt = ir.ReturnStmt([out], span)
    body = ir.SeqStmts([assign_out, return_stmt], span)

    func = ir.Function(
        "test_assemble_ok",
        [a, (out, ir.ParamDirection.Out)],
        [tensor_type],
        body,
        span,
    )
    program = ir.Program([func], "test_program", span)

    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.OutParamNotShadowed)
    diagnostics = passes.PropertyVerifierRegistry.verify(props, program)

    assert len(diagnostics) == 0


@pytest.mark.parametrize(
    "function_kind", [ir.FunctionType.InCore, ir.FunctionType.Graph, ir.FunctionType.Orchestration]
)
def test_return_params_explicit_flags_aliased_param_return(function_kind):
    """ReturnParamsExplicit flags an InCore tensor return that aliases a param
    instead of referencing it directly, and accepts the param-identity form."""
    dim = ir.ConstInt(64, DataType.INT64, ir.Span.unknown())
    ttype = ir.TensorType([dim, dim], DataType.FP32)
    a = ir.Var("a", ttype, ir.Span.unknown())
    out = ir.Var("out", ttype, ir.Span.unknown())
    alias = ir.Var("alias", ttype, ir.Span.unknown())

    # Violating: return an SSA alias of the Out param.
    bad_body = ir.SeqStmts(
        [
            ir.AssignStmt(alias, out, ir.Span.unknown()),
            ir.ReturnStmt([alias], ir.Span.unknown()),
        ],
        ir.Span.unknown(),
    )
    bad = ir.Function(
        "bad",
        [(a, ir.ParamDirection.In), (out, ir.ParamDirection.Out)],
        [ttype],
        bad_body,
        ir.Span.unknown(),
        function_kind,
    )
    program = ir.Program([bad], "test_program", ir.Span.unknown())

    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.ReturnParamsExplicit)
    diags = passes.PropertyVerifierRegistry.verify(props, program)
    flagged = [d for d in diags if d.rule_name == "ReturnParamsExplicit"]
    assert len(flagged) == 1
    assert "alias" in flagged[0].message

    # Conforming: return the param itself.
    good_body = ir.SeqStmts([ir.ReturnStmt([out], ir.Span.unknown())], ir.Span.unknown())
    good = ir.Function(
        "good",
        [(a, ir.ParamDirection.In), (out, ir.ParamDirection.Out)],
        [ttype],
        good_body,
        ir.Span.unknown(),
        function_kind,
    )
    program_ok = ir.Program([good], "test_program", ir.Span.unknown())
    diags_ok = passes.PropertyVerifierRegistry.verify(props, program_ok)
    assert not [d for d in diags_ok if d.rule_name == "ReturnParamsExplicit"]


@pytest.mark.parametrize("normalized", [False, True])
def test_return_params_explicit_reuses_shared_helper_lineage(normalized):
    """One verifier traversal must reuse callee maps across orchestration entries."""
    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.ReturnParamsExplicit)
    timings = []
    for size in (128, 1024):
        helper_body = "\n".join(
            f"        value{i} = {'pl.add(x, x)' if i == 0 else f'value{i - 1}'}" for i in range(size)
        )
        entries = "\n".join(
            f"""    @pl.function(type=pl.FunctionType.Orchestration)
    def chip{i}(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
        result = self.graph(x)
        return result
"""
            for i in range(size)
        )
        program = pl.parse_program(f"""@pl.program
class SharedHelper:
    @pl.function(type=pl.FunctionType.Graph)
    def graph(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
{helper_body}
        return value{size - 1}

{entries}
""")
        if normalized:
            program = passes.normalize_return_order()(program)
        samples = []
        for _ in range(3):
            # Parsing/normalization is excluded. Repeated verification also
            # exercises cleanup of the invocation-scoped lineage cache.
            started = time.thread_time()
            diagnostics = passes.PropertyVerifierRegistry.verify(props, program)
            samples.append(time.thread_time() - started)
            assert not diagnostics
        timings.append(min(samples))
    # 8x more IR permits generous linear/logarithmic growth, while rejecting
    # the old per-entry retracing of the same linear-sized Graph helper.
    assert timings[1] < 24 * timings[0] + 0.005, timings


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
