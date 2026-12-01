# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Advisory signature and task-launch contracts on pipeline input."""

import pypto.language as pl
import pytest
from pypto import DataType, ir, passes
from pypto.pypto_core.ir import python_print_type

ORDER = passes.DiagnosticCheck.ParamDirectionOrder
RETURNS = passes.DiagnosticCheck.ReturnWritableContract
SUBMIT = passes.DiagnosticCheck.SubmitOmittedOut
CODES = {ORDER: 1005, RETURNS: 1006, SUBMIT: 1007}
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


def _diagnostics(program, *checks):
    enabled = passes.DiagnosticCheckSet()
    for check in checks:
        enabled.insert(check)
    diagnostics = passes.DiagnosticCheckRegistry.run_checks(
        enabled, passes.DiagnosticPhase.PRE_PIPELINE, program
    )
    for diag in diagnostics:
        assert diag.severity == passes.DiagnosticSeverity.Warning
        assert (diag.rule_name, diag.error_code) in [(check.name, CODES[check]) for check in checks]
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
    assert _diagnostics(_program(_function(params)), ORDER) == []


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
    (diag,) = _diagnostics(_program(_function(params)), ORDER)
    assert "'kernel'" in diag.message
    assert f"'previous' ({higher.name})" in diag.message
    assert f"'misplaced' ({lower.name})" in diag.message
    assert "In -> InOut -> Out" in diag.message and "Scalar" in diag.message
    assert diag.span.begin_line == (PARAM_SPAN if span.is_valid() else SPAN).begin_line


@pytest.mark.parametrize(
    "kind", [F.Opaque, F.Orchestration, F.InCore, F.AIC, F.AIV, F.Group, F.Spmd, F.Graph]
)
def test_checked_function_types(kind):
    func = _function([_param("out", D.Out), _param("x", D.In)], [SCALAR], type=kind)
    assert [d.error_code for d in _diagnostics(_program(func), ORDER, RETURNS)] == [1005, 1006]


@pytest.mark.parametrize("level", [ir.Level.HOST, ir.Level.CHIP])
def test_distributed_function_signatures(level):
    func = _function(
        [_param("out", D.Out, DIST), _param("x", D.In)], [TENSOR], level=level, role=ir.Role.Orchestrator
    )
    assert [d.error_code for d in _diagnostics(_program(func), ORDER, RETURNS)] == [1005, 1006]


@pytest.mark.parametrize("kind", [F.Inline, F.SIMT, F.VF])
def test_exempt_signatures(kind):
    # SIMT constructors require a void signature independently of these checks.
    returns = [] if kind == F.SIMT else [SCALAR]
    func = _function([_param("out", D.Out), _param("x", D.In)], returns, type=kind)
    assert _diagnostics(_program(func), ORDER, RETURNS) == []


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
    found = _diagnostics(_program(func), ORDER, RETURNS)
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
    assert _diagnostics(_program(func), RETURNS) == []


def test_void_and_single_tensor_returns():
    void = _function([_param("state", D.InOut), _param("out", D.Out)])
    assert _diagnostics(_program(void), RETURNS) == []
    for ty in (TENSOR, DIST):
        assert _diagnostics(_program(_function([_param("out", D.Out, ty)], [ty])), RETURNS) == []


@pytest.mark.parametrize("directions,inouts,outs", [([D.InOut, D.Out], 1, 1), ([D.In], 0, 0)])
def test_return_count_mismatch_stops_before_slot_checks(directions, inouts, outs):
    params = [_param(f"p{i}", direction) for i, direction in enumerate(directions)]
    (diag,) = _diagnostics(_program(_function(params, [TENSOR])), RETURNS)
    assert f"return slot count 1 differs from writable tensor parameter count {inouts + outs}" in diag.message
    assert f"({inouts} InOut, {outs} Out)" in diag.message
    assert "[InOut..., Out...]" in diag.message and "None" in diag.message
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
    (diag,) = _diagnostics(_program(func), RETURNS)
    assert "'kernel' return slot 1" in diag.message
    assert "Out parameter 'dst'" in diag.message
    assert f"Expected {python_print_type(TENSOR)}, got {python_print_type(actual)}" in diag.message
    assert diag.span.begin_line == SPAN.begin_line


def test_symbolic_extents_require_proof_per_axis():
    m, n = [ir.Var(name, ir.ScalarType(DataType.INDEX), SPAN) for name in ("M", "N")]
    param = _param("state", D.InOut, ir.TensorType([m, n], DataType.FP32))
    matching = ir.TensorType([m, n], DataType.FP32)
    assert _diagnostics(_program(_function([param], [matching])), RETURNS) == []
    # A structural comparison alone would reject M + 0 versus M.
    zero = ir.ConstInt(0, DataType.INDEX, SPAN)
    equivalent = ir.TensorType([ir.Add(m, zero, DataType.INDEX, SPAN), n], DataType.FP32)
    assert _diagnostics(_program(_function([param], [equivalent])), RETURNS) == []
    swapped = ir.TensorType([n, m], DataType.FP32)
    (diag,) = _diagnostics(_program(_function([param], [swapped])), RETURNS)
    assert "return slot 0" in diag.message and "InOut parameter 'state'" in diag.message


def test_one_warning_per_mismatched_slot():
    func = _function([_param("state", D.InOut), _param("dst", D.Out)], [SCALAR, DIST])
    first, second = _diagnostics(_program(func), RETURNS)
    assert "return slot 0" in first.message
    assert "return slot 1" in second.message


def test_matching_types_do_not_require_body_lineage():
    state, out = _param("state", D.InOut), _param("out", D.Out)
    func = ir.Function(
        "kernel", [state, out], [TENSOR, TENSOR], ir.ReturnStmt([out[0], state[0]], SPAN), SPAN
    )
    assert _diagnostics(_program(func), RETURNS) == []


def test_plain_and_spmd_submit_report_only_incomplete_launches():
    @pl.program
    class Launches:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            x: pl.Tensor[[16], pl.FP32],
            left: pl.Out[pl.Tensor[[16], pl.FP32]],
            right: pl.Out[pl.Tensor[[16], pl.FP32]],
        ) -> tuple[pl.Tensor[[16], pl.FP32], pl.Tensor[[16], pl.FP32]]:
            return left, right

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, x: pl.Tensor[[16], pl.FP32]):
            with pl.manual_scope():
                a = pl.create_tensor([16], dtype=pl.FP32)
                b = pl.create_tensor([16], dtype=pl.FP32)
                (_left, _right), _tid = pl.submit(self.kernel, x, a, b)
                (_left, _right), _tid = pl.spmd_submit(self.kernel, x, a, b, core_num=2)
                (_left, _right), _tid = pl.submit(self.kernel, x, a)
                (_left, _right), _tid = pl.submit(self.kernel, x)
                (_left, _right), _tid = pl.spmd_submit(self.kernel, x, a, core_num=2)

    one, two, spmd = _diagnostics(Launches, SUBMIT)
    for d in (one, two, spmd):
        assert "'main' submits 'kernel'" in d.message
        assert "pl.create_tensor(...)" in d.message and "pl.spmd_submit" in d.message
    assert "2 of 3 arguments, omitting 'right'." in one.message
    assert "1 of 3 arguments, omitting 'left', 'right'." in two.message
    assert spmd.message == one.message
    assert one.span.begin_line + 1 == two.span.begin_line == spmd.span.begin_line - 1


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
    found = _diagnostics(program, SUBMIT)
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
    (diag,) = _diagnostics(_program(caller, _function(params)), SUBMIT)
    assert "1 of 3 arguments, omitting 'omitted', 'ctx0'." in diag.message


def _legacy_program():
    @pl.program
    class LegacyKernel:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            state: pl.InOut[pl.Tensor[[16, 32], pl.FP32]],
            x: pl.Tensor[[16, 32], pl.FP32],
            out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
        ) -> pl.Tensor[[16, 32], pl.FP32]:
            t = pl.load(x, [0, 0], [16, 32])
            return pl.store(t, [0, 0], out)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self, x: pl.Tensor[[16, 32], pl.FP32], state: pl.InOut[pl.Tensor[[16, 32], pl.FP32]]
        ) -> pl.Tensor[[16, 32], pl.FP32]:
            with pl.manual_scope():
                result, _ = pl.submit(self.kernel, state, x)
            return result

    return LegacyKernel


@pytest.mark.parametrize("disabled_check", [None, ORDER, RETURNS, SUBMIT])
def test_legacy_default_pipeline_and_independent_suppression(disabled_check, ascend_backend, capfd):
    if disabled_check is None:
        ctx = passes.PassContext([])
    else:
        disabled = passes.DiagnosticCheckSet()
        disabled.insert(disabled_check)
        ctx = passes.PassContext([], disabled_diagnostics=disabled)
    with ctx:
        lowered = ir.PassManager.get_strategy().run_passes(_legacy_program())
    assert lowered.get_function("main") is not None
    captured = capfd.readouterr()
    output = captured.out + captured.err
    for check in CODES:
        assert (f"[{check.name}]" in output) == (check != disabled_check)


def test_registry_membership_and_phase():
    registry = passes.DiagnosticCheckRegistry
    checks = passes.DiagnosticCheckSet()
    for check in CODES:
        assert registry.get_all_checks().contains(check)
        assert registry.get_warning_checks().contains(check)
        assert not registry.get_perf_hint_checks().contains(check)
        checks.insert(check)
    assert registry.run_checks(checks, passes.DiagnosticPhase.POST_PIPELINE, _legacy_program()) == []
