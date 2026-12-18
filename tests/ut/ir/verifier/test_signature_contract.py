# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Signature and task-launch contracts on pipeline input and pass outputs."""

import pypto.language as pl
import pytest
from pypto import DataType, Error, ir, passes
from pypto.language.diagnostics import ParserTypeError
from pypto.pypto_core.ir import python_print_type

CONTRACT = passes.IRProperty.SignatureContractValid
RULES = {1005: "ParamDirectionOrder", 1006: "ReturnWritableContract", 1007: "SubmitOmittedOut"}
SPAN = ir.Span("contract.py", 10, 1)
PARAM_SPAN = ir.Span("contract.py", 12, 5)
TENSOR = ir.TensorType([16, 32], DataType.FP32)
DIST = ir.DistributedTensorType([16, 32], DataType.FP32)
SCALAR = ir.ScalarType(DataType.INT32)
D = ir.ParamDirection
F = ir.FunctionType


def _param(name: str, direction: ir.ParamDirection, ty: ir.Type = TENSOR, span: ir.Span = PARAM_SPAN):
    return ir.Var(name, ty, span), direction


def _function(params, returns=(), **kwargs):
    return ir.Function("kernel", params, returns, ir.ReturnStmt(SPAN), SPAN, **kwargs)


def _program(*functions: ir.Function):
    return ir.Program(list(functions), "program", SPAN)


def _properties():
    properties = passes.IRPropertySet()
    properties.insert(CONTRACT)
    return properties


def _diagnostics(program):
    diagnostics = passes.PropertyVerifierRegistry.verify(_properties(), program)
    for diag in diagnostics:
        assert diag.severity == passes.DiagnosticSeverity.Error
        assert diag.rule_name == RULES[diag.error_code]
        assert diag.hint_code == ""
    return diagnostics


@pytest.mark.parametrize("tensor", [TENSOR, DIST], ids=["tensor", "distributed"])
def test_order_ignores_all_non_tensors(tensor):
    params = [
        _param("count", D.In, SCALAR),
        _param("x", D.In, tensor),
        _param("state", D.InOut, tensor),
        _param("scale", D.In, SCALAR),
        _param("out", D.Out, tensor),
        _param("offset", D.In, SCALAR),
        _param("ctx", D.In, ir.CommCtxType.get()),
    ]
    assert _diagnostics(_program(_function(params))) == []


@pytest.mark.parametrize("higher,lower", [(D.Out, D.In), (D.Out, D.InOut), (D.InOut, D.In)])
@pytest.mark.parametrize("span", [PARAM_SPAN, ir.Span.unknown()], ids=["parameter-span", "fallback"])
def test_first_order_violation_names_both_tensors(higher, lower, span):
    params = [
        _param("previous", higher, DIST),
        _param("n", D.In, SCALAR),
        _param("misplaced", lower, span=span),
        _param("another_out", D.Out),
        _param("another_in", D.In),
    ]
    (diag,) = _diagnostics(_program(_function(params)))
    assert diag.message == (
        f"In function 'kernel', tensor parameter 'misplaced' ({lower.name}) "
        f"follows 'previous' ({higher.name}). "
        "Order tensor parameters In -> InOut -> Out. Scalar parameters may appear anywhere."
    )
    assert diag.span.begin_line == (PARAM_SPAN if span.is_valid() else SPAN).begin_line


@pytest.mark.parametrize(
    "kind", [F.Opaque, F.Orchestration, F.InCore, F.AIC, F.AIV, F.Group, F.Spmd, F.Graph]
)
def test_checked_function_types(kind):
    func = _function([_param("out", D.Out), _param("x", D.In)], [SCALAR], type=kind)
    assert [d.error_code for d in _diagnostics(_program(func))] == [1005, 1006]


@pytest.mark.parametrize("level", [ir.Level.HOST, ir.Level.CHIP])
def test_distributed_function_signatures(level):
    func = _function(
        [_param("out", D.Out, DIST), _param("x", D.In)], [TENSOR], level=level, role=ir.Role.Orchestrator
    )
    assert [d.error_code for d in _diagnostics(_program(func))] == [1005, 1006]


@pytest.mark.parametrize("kind", [F.Inline, F.SIMT, F.VF])
def test_exempt_signatures(kind):
    # SIMT constructors require a void signature independently of these checks.
    returns = [] if kind == F.SIMT else [SCALAR]
    func = _function([_param("out", D.Out), _param("x", D.In)], returns, type=kind)
    assert _diagnostics(_program(func)) == []


@pytest.mark.parametrize(
    "returns", [[], [SCALAR], [TENSOR, TENSOR]], ids=["void", "wrong-type", "wrong-count"]
)
def test_external_declaration(returns):
    params = [_param("out", D.Out), _param("x", D.In)]
    func = ir.Function(
        "external",
        params,
        returns,
        ir.SeqStmts([], SPAN),
        SPAN,
        F.AIV,
        attrs={"external_source": "external.cpp"},
    )
    found = _diagnostics(_program(func))
    assert [d.error_code for d in found] == ([1005, 1006] if returns else [1005])
    assert all("'external'" in d.message for d in found)


@pytest.mark.parametrize("as_tuple", [False, True], ids=["flat", "tuple"])
def test_canonical_return_order_even_when_parameters_are_misordered(as_tuple):
    # Different types distinguish the two groups and the order within each.
    params = [
        _param("o1", D.Out, DIST),
        _param("s1", D.InOut),
        _param("ignored", D.Out, SCALAR),
        _param("o2", D.Out),
        _param("s2", D.InOut, DIST),
    ]
    slots = [TENSOR, DIST, DIST, TENSOR]
    func = _function(params, [ir.TupleType(slots)] if as_tuple else slots)
    (diag,) = _diagnostics(_program(func))
    assert diag.error_code == 1005  # The return slots are in canonical order.


def test_void_and_single_tensor_returns():
    void = _function([_param("state", D.InOut), _param("out", D.Out)])
    assert _diagnostics(_program(void)) == []
    for ty in (TENSOR, DIST):
        assert _diagnostics(_program(_function([_param("out", D.Out, ty)], [ty]))) == []


@pytest.mark.parametrize("directions,inouts,outs", [([D.InOut, D.Out], 1, 1), ([D.In], 0, 0)])
def test_return_count_mismatch_stops_before_slot_checks(directions, inouts, outs):
    params = [_param(f"p{i}", direction) for i, direction in enumerate(directions)]
    (diag,) = _diagnostics(_program(_function(params, [TENSOR])))
    assert diag.message == (
        f"Function 'kernel' return slot count 1 differs from writable tensor parameter count {inouts + outs} "
        f"({inouts} InOut, {outs} Out). Match [InOut..., Out...] in count and per-slot type, or return None."
    )
    assert diag.span.begin_line == SPAN.begin_line


@pytest.mark.parametrize(
    "actual",
    [
        ir.TensorType([16, 32], DataType.FP16),
        ir.TensorType([32, 16], DataType.FP32),
        ir.TensorType([512], DataType.FP32),
        DIST,
        SCALAR,
        ir.TileType([16, 32], DataType.FP32),
        ir.TupleType([TENSOR]),
    ],
    ids=["dtype", "extents", "rank", "kind", "scalar", "tile", "nested-tuple"],
)
def test_slot_mismatch_names_types_and_writable_parameter(actual):
    func = _function(
        [_param("state", D.InOut), _param("dst", D.Out)],
        [ir.TupleType([TENSOR, actual])],
        type=F.Orchestration,
    )
    (diag,) = _diagnostics(_program(func))
    assert diag.message == (
        f"Function 'kernel' return slot 1 must match Out parameter 'dst'. "
        f"Expected {python_print_type(TENSOR)}, got {python_print_type(actual)}."
    )
    assert diag.span.begin_line == SPAN.begin_line


def test_symbolic_extents_require_proof_per_axis():
    m, n = [ir.Var(name, ir.ScalarType(DataType.INDEX), SPAN) for name in ("M", "N")]
    param = _param("state", D.InOut, ir.TensorType([m, n], DataType.FP32))
    matching = ir.TensorType([m, n], DataType.FP32)
    assert _diagnostics(_program(_function([param], [matching]))) == []
    # A structural comparison alone would reject M + 0 versus M.
    zero = ir.ConstInt(0, DataType.INDEX, SPAN)
    equivalent = ir.TensorType([ir.Add(m, zero, DataType.INDEX, SPAN), n], DataType.FP32)
    assert _diagnostics(_program(_function([param], [equivalent]))) == []
    swapped = ir.TensorType([n, m], DataType.FP32)
    (diag,) = _diagnostics(_program(_function([param], [swapped])))
    assert "return slot 0" in diag.message and "InOut parameter 'state'" in diag.message


def test_one_error_per_mismatched_slot():
    func = _function([_param("state", D.InOut), _param("dst", D.Out)], [SCALAR, DIST])
    first, second = _diagnostics(_program(func))
    assert "return slot 0" in first.message
    assert "return slot 1" in second.message


def test_matching_types_do_not_require_body_lineage():
    state, out = _param("state", D.InOut), _param("out", D.Out)
    func = ir.Function(
        "kernel", [state, out], [TENSOR, TENSOR], ir.ReturnStmt([out[0], state[0]], SPAN), SPAN
    )
    assert _diagnostics(_program(func)) == []


@pytest.mark.parametrize(
    "launch", ["pl.submit(self.kernel, x)", "pl.spmd_submit(self.kernel, x, core_num=2)"]
)
def test_parser_requires_trailing_out(launch):
    with pytest.raises(ParserTypeError, match="expects 2 argument.*got 1.*trailing Out"):
        pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[16], pl.FP32],
               out: pl.Out[pl.Tensor[[16], pl.FP32]]) -> pl.Tensor[[16], pl.FP32]:
        return out

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[16], pl.FP32]):
        with pl.manual_scope():
            out, tid = {launch}
""")


@pytest.mark.parametrize(
    "target", [F.AIV, F.Inline, F.SIMT, F.VF, None], ids=["ordinary", "inline", "simt", "vf", "missing"]
)
def test_omission_before_trailing_contexts_uses_callee_scope(target):
    params = [
        _param("x", D.In),
        _param("omitted", D.Out),
        _param("ctx0", D.In, ir.CommCtxType.get()),
        _param("ctx1", D.In, ir.CommCtxType.get()),
    ]
    args = [p for p, _ in (params[0], params[2], params[3])]
    submit = ir.Submit(
        ir.GlobalVar("kernel"), args, [], ir.TupleType([ir.ScalarType(DataType.TASK_ID)]), PARAM_SPAN
    )
    # Even an exempt caller can contain a launch whose callee has the contract.
    caller = ir.Function("caller", args, [], ir.EvalStmt(submit, SPAN), SPAN, F.Inline)
    program = _program(caller, _function(params, type=target)) if target is not None else _program(caller)
    found = _diagnostics(program)
    if target == F.AIV:
        (diag,) = found
        assert "3 of 4 arguments, omitting 'omitted'." in diag.message
        assert diag.span.begin_line == PARAM_SPAN.begin_line
    else:
        assert found == []


def test_submit_missing_output_and_trailing_context():
    x = _param("x", D.In)
    params = [x, _param("omitted", D.Out), _param("ctx0", D.In, ir.CommCtxType.get())]
    submit = ir.Submit(
        ir.GlobalVar("kernel"), [x[0]], [], ir.TupleType([ir.ScalarType(DataType.TASK_ID)]), PARAM_SPAN
    )
    caller = ir.Function("caller", [x], [], ir.EvalStmt(submit, SPAN), SPAN, F.Orchestration)
    (diag,) = _diagnostics(_program(caller, _function(params)))
    assert "1 of 3 arguments, omitting 'omitted', 'ctx0'." in diag.message


def _legacy_program():
    state, x, out = _param("state", D.InOut), _param("x", D.In), _param("out", D.Out)
    kernel = _function([state, x, out], [TENSOR], type=F.InCore)
    submit = ir.Submit(
        ir.GlobalVar("kernel"),
        [state[0], x[0]],
        [],
        ir.TupleType([TENSOR, ir.ScalarType(DataType.TASK_ID)]),
        SPAN,
    )
    caller = ir.Function("main", [x, state], [], ir.EvalStmt(submit, SPAN), SPAN, F.Orchestration)
    return _program(kernel, caller)


def test_explicit_property_verification_throws():
    with pytest.raises(Error, match="SignatureContractValid") as exc:
        passes.verify_properties(_properties(), _legacy_program(), "explicit_check")
    for rule in RULES.values():
        assert f"ERROR - {rule}" in str(exc.value)


def test_standalone_pass_accepts_existing_signature_violations():
    assert passes.get_verified_properties().contains(CONTRACT)
    assert not passes.get_structural_properties().contains(CONTRACT)
    # An instrumented standalone pass can receive an intermediate signature.
    instrument = passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)
    with passes.PassContext([instrument]):
        program = _program(_function([_param("out", D.Out), _param("input", D.In)]))
        assert passes.normalize_stmt_structure()(program).get_function("kernel") is not None


@pytest.mark.parametrize("standalone", [False, True])
@pytest.mark.parametrize("level", [passes.VerificationLevel.BASIC, passes.VerificationLevel.ROUNDTRIP])
def test_pass_breaking_a_valid_signature_is_named(standalone, level):
    valid = _program(_function([_param("x", D.In)]))
    broken = _legacy_program()
    corrupt = passes.create_program_pass(lambda _: broken, "BreakSignature")
    pipeline = passes.PassPipeline()
    pipeline.add_pass(passes.normalize_stmt_structure())
    pipeline.add_pass(corrupt)
    # A later repair must not hide which pass broke the contract.
    pipeline.add_pass(passes.create_program_pass(lambda _: valid, "RepairSignature"))
    with (
        passes.PassContext([], level),
        pytest.raises(Error, match="Verification failed after 'BreakSignature'") as exc,
    ):
        if standalone:
            corrupt(valid)
        else:
            pipeline.run(valid)
    for rule in RULES.values():
        assert f"ERROR - {rule}" in str(exc.value)


def test_standalone_pass_checks_resume_after_a_repair():
    valid = _program(_function([_param("x", D.In)]))
    partial = _program(_function([_param("out", D.Out)], [TENSOR, TENSOR]))
    repair = passes.create_program_pass(lambda _: valid, "RepairSignature")
    corrupt = passes.create_program_pass(lambda _: partial, "BreakSignature")
    with passes.PassContext([]):
        repaired = repair(partial)
        with pytest.raises(Error, match="ReturnWritableContract"):
            corrupt(repaired)


def test_none_disables_automatic_pass_signature_checks():
    valid = _program(_function([_param("x", D.In)]))
    corrupt = passes.create_program_pass(lambda _: _legacy_program(), "BreakSignature")
    pipeline = passes.PassPipeline()
    pipeline.add_pass(corrupt)
    with passes.PassContext([], passes.VerificationLevel.NONE):
        assert _diagnostics(pipeline.run(valid))
        assert _diagnostics(corrupt(valid))


def test_shared_submit_is_checked_once_per_caller():
    x = _param("x", D.In)
    kernel = _function([x, _param("out", D.Out)])
    submit = ir.Submit(
        ir.GlobalVar("kernel"), [x[0]], [], ir.TupleType([ir.ScalarType(DataType.TASK_ID)]), PARAM_SPAN
    )
    body = ir.SeqStmts([ir.EvalStmt(submit, SPAN), ir.EvalStmt(submit, SPAN)], SPAN)
    callers = [ir.Function(name, [x], [], body, SPAN, F.Orchestration) for name in ("first", "second")]
    diagnostics = _diagnostics(_program(kernel, *callers))
    assert len(diagnostics) == 2
    for name in ("first", "second"):
        assert any(f"Function '{name}' submits 'kernel'" in diag.message for diag in diagnostics)


@pytest.mark.parametrize("disable_diagnostics", [False, True])
def test_pipeline_rejects_contract_violations_before_first_pass(disable_diagnostics):
    ctx = (
        passes.PassContext([], disabled_diagnostics=passes.DiagnosticCheckRegistry.get_all_checks())
        if disable_diagnostics
        else passes.PassContext([])
    )
    # An empty pipeline isolates input verification. Python exposes VerificationError as pypto.Error.
    with ctx, pytest.raises(Error, match="Verification failed after 'pipeline_input'") as exc:
        passes.PassPipeline().run(_legacy_program())
    report = str(exc.value)
    for code, rule in RULES.items():
        assert f"ERROR - {rule}" in report
        assert f"Error Code: {code}" in report


def test_pipeline_accepts_valid_contract():
    @pl.program
    class Valid:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self, x: pl.Tensor[[16], pl.FP32], out: pl.Out[pl.Tensor[[16], pl.FP32]]
        ) -> pl.Tensor[[16], pl.FP32]:
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self, x: pl.Tensor[[16], pl.FP32], out: pl.Out[pl.Tensor[[16], pl.FP32]]
        ) -> pl.Tensor[[16], pl.FP32]:
            with pl.manual_scope():
                result, _ = pl.submit(self.kernel, x, out)
            return result

    with passes.PassContext([]):
        assert passes.PassPipeline().run(Valid).get_function("main") is not None
