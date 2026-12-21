# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Call-boundary layout checking in the TypeChecked verifier.

A layout annotation is a claim about byte order in global memory, so a call
argument and the callee parameter it binds must make the *same* claim. Nothing
else in the pipeline compares them: `InlineFunctions` substitutes the parameter
away, and a non-inline callee keeps its own claim while only the caller's base
pointer crosses the boundary. Either way the disagreement is silent, so it has
to be caught before the first pass runs.
"""

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import DataType, ir, passes
from pypto.language.parser.diagnostics import ParserSyntaxError

_SPAN = ir.Span.unknown()
_LAYOUT_MISMATCH = 113


def _verify(program: ir.Program) -> list[passes.Diagnostic]:
    properties = passes.IRPropertySet()
    properties.insert(passes.IRProperty.TypeChecked)
    return passes.PropertyVerifierRegistry.verify(properties, program)


def _tensor_type(shape: list[int], layout: ir.TensorLayout | None = None) -> ir.TensorType:
    view = None if layout is None else ir.TensorView([], layout)
    return ir.TensorType(shape, DataType.BF16, None, view)


def _callee(name: str, param_type: ir.Type) -> ir.Function:
    """A minimal callee: one tensor parameter, returned unchanged."""
    param = ir.Var("b", param_type, _SPAN)
    body = ir.SeqStmts([ir.ReturnStmt([param], _SPAN)], _SPAN)
    return ir.Function(name, [param], [param_type], body, _SPAN)


def _caller(callee: ir.Function, arg_type: ir.Type, *, name: str = "main") -> ir.Function:
    """A caller binding its own parameter straight into a call to `callee`."""
    arg = ir.Var("a", arg_type, _SPAN)
    call = ir.Call(ir.GlobalVar(callee.name), [arg], callee.return_types[0], _SPAN)
    out = ir.Var("out", callee.return_types[0], _SPAN)
    body = ir.SeqStmts([ir.AssignStmt(out, call, _SPAN), ir.ReturnStmt([out], _SPAN)], _SPAN)
    return ir.Function(name, [arg], [callee.return_types[0]], body, _SPAN)


def _program(callee: ir.Function, arg_type: ir.Type) -> ir.Program:
    return ir.Program([callee, _caller(callee, arg_type)], "test", _SPAN)


def test_call_rejects_an_implicit_rank_drop():
    callee = _callee("read_plane", _tensor_type([8, 64]))
    diagnostics = _verify(_program(callee, _tensor_type([1, 8, 64])))
    assert len(diagnostics) == 1
    assert "expects rank 2, got rank 3" in diagnostics[0].message
    assert "drop_dims" in diagnostics[0].message


def test_checks_each_tensor_extent_with_the_calls_shape_bindings():
    rows = ir.Var("rows", ir.ScalarType(DataType.INDEX), _SPAN)
    formal = ir.TensorType([rows, rows], DataType.BF16)
    callee = _callee("square", formal)
    assert _verify(_program(callee, _tensor_type([8, 8]))) == []
    diagnostics = _verify(_program(callee, _tensor_type([8, 16])))
    assert len(diagnostics) == 1
    assert "axis 1" in diagnostics[0].message


def test_shared_shape_symbol_requires_one_value_per_call():
    size = ir.Var("size", ir.ScalarType(DataType.INDEX), _SPAN)
    rows = ir.Var("rows", ir.ScalarType(DataType.INDEX), _SPAN)
    cols = ir.Var("cols", ir.ScalarType(DataType.INDEX), _SPAN)
    callee = _callee("square", ir.TensorType([size, size], DataType.BF16))
    assert _verify(_program(callee, ir.TensorType([rows, rows], DataType.BF16))) == []
    diagnostics = _verify(_program(callee, ir.TensorType([rows, cols], DataType.BF16)))
    assert len(diagnostics) == 1
    assert "conflicting bindings" in diagnostics[0].message


def test_affine_shape_symbol_requires_an_integer_binding():
    size = ir.Var("size", ir.ScalarType(DataType.INDEX), _SPAN)
    twice = ir.Mul(size, ir.ConstInt(2, DataType.INDEX, _SPAN), DataType.INDEX, _SPAN)
    callee = _callee("even", ir.TensorType([twice], DataType.BF16))
    assert _verify(_program(callee, _tensor_type([6]))) == []
    diagnostics = _verify(_program(callee, _tensor_type([3])))
    assert len(diagnostics) == 1
    assert "axis 0, got 3" in diagnostics[0].message


def test_unfolded_scalar_argument_binds_tensor_extent():
    program = pl.parse_program("""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def read(self, n: pl.Scalar[pl.INDEX], x: pl.Tensor[[n, 64], pl.FP32]):
        return

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[16, 64], pl.FP32]):
        rows = pl.tensor.dim(x, 0)
        self.read(rows, x)
        return
""")
    assert _verify(program) == []
    ir.assert_structural_equal(program, pl.parse_program(ir.python_print(program)))


def test_unfolded_slice_extent_binds_shared_shape_symbol():
    program = pl.parse_program("""
R = pl.dynamic("R")
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def read(self, a: pl.Tensor[[R, 64], pl.FP32], b: pl.Tensor[[R, 64], pl.FP32]):
        return

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[16, 64], pl.FP32], b: pl.Tensor[[8, 64], pl.FP32]):
        n: pl.Scalar[pl.INDEX] = 8
        plane = pl.slice(x, [n, 64], [0, 0])
        self.read(plane, b)
        return
""")
    assert _verify(program) == []
    ir.assert_structural_equal(program, pl.parse_program(ir.python_print(program)))


def test_tuple_argument_cannot_hide_a_rank_mismatch():
    callee = _callee("read_pair", ir.TupleType([_tensor_type([8, 64]), _tensor_type([16])]))
    actual = ir.TupleType([_tensor_type([1, 8, 64]), _tensor_type([16])])
    diagnostics = _verify(_program(callee, actual))
    assert len(diagnostics) == 1
    assert "b[0]" in diagnostics[0].message
    assert "expects rank 2, got rank 3" in diagnostics[0].message


def test_rejects_nd_argument_for_an_nz_parameter():
    """The reported bug: NZ-packed bytes addressed row-major, with nothing to warn."""
    callee = _callee("nz_helper", _tensor_type([512, 256], ir.TensorLayout.NZ))
    diagnostics = _verify(_program(callee, _tensor_type([512, 256])))

    assert len(diagnostics) == 1
    assert diagnostics[0].error_code == _LAYOUT_MISMATCH
    assert "argument 0 of call to 'nz_helper'" in diagnostics[0].message
    assert "parameter 'b' is declared NZ but the argument is ND" in diagnostics[0].message


def test_rejects_nd_argument_for_an_mx_parameter():
    """Not NZ-specific: every layout a parameter *can* declare is checked."""
    callee = _callee("mx_helper", _tensor_type([16, 32], ir.TensorLayout.MX_B_NN))
    diagnostics = _verify(_program(callee, _tensor_type([16, 32])))

    assert len(diagnostics) == 1
    assert diagnostics[0].error_code == _LAYOUT_MISMATCH
    assert "declared MX_B_NN but the argument is ND" in diagnostics[0].message


def test_accepts_a_dn_argument_for_an_nd_parameter():
    """DN is the carve-out: a parameter cannot declare it, so ND is not a rival claim.

    `pl.Tensor[..., pl.DN]` raises ParserTypeError -- DN is *derived* at the use
    site by `pl.transpose`, never annotated. An ND parameter is simply the only
    thing the author can write, and `OptimizeOrchTensors` materialises the
    strides that make the pattern lower correctly.
    """
    callee = _callee("nd_helper", _tensor_type([16, 32]))
    assert _verify(_program(callee, _tensor_type([16, 32], ir.TensorLayout.DN))) == []


def test_accepts_an_nd_argument_for_a_dn_parameter():
    """The carve-out is symmetric, for DN parameters that only printed IR can carry."""
    callee = _callee("dn_helper", _tensor_type([16, 32], ir.TensorLayout.DN))
    assert _verify(_program(callee, _tensor_type([16, 32]))) == []


def test_accepts_a_transposed_view_passed_to_an_nd_parameter():
    """The DSL form the carve-out exists for: `pl.transpose` produces a DN view."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def add_kernel(
            self,
            a: pl.Tensor[[32, 16], pl.FP32],
            c: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
        ) -> pl.Tensor[[32, 16], pl.FP32]:
            tile = pl.load(a, [0, 0], [32, 16], target_memory=pl.MemorySpace.Vec)
            return pl.store(pl.add(tile, tile), [0, 0], c)

        @pl.function(type=pl.FunctionType.Orchestration)
        def orchestrator(
            self,
            a: pl.Tensor[[16, 32], pl.FP32],
            c: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
        ) -> pl.Tensor[[32, 16], pl.FP32]:
            a_t: pl.Tensor[[32, 16], pl.FP32] = pl.transpose(a, axis1=0, axis2=1)
            return self.add_kernel(a_t, c)

    assert _verify(Prog) == []


def test_rejects_nz_argument_for_an_nd_parameter():
    """The mismatch is symmetric -- an NZ argument is just as wrong the other way."""
    callee = _callee("nd_helper", _tensor_type([512, 256]))
    diagnostics = _verify(_program(callee, _tensor_type([512, 256], ir.TensorLayout.NZ)))

    assert len(diagnostics) == 1
    assert "declared ND but the argument is NZ" in diagnostics[0].message


def test_accepts_matching_layouts():
    callee = _callee("nz_helper", _tensor_type([512, 256], ir.TensorLayout.NZ))
    assert _verify(_program(callee, _tensor_type([512, 256], ir.TensorLayout.NZ))) == []


def test_absent_view_and_explicit_nd_view_are_the_same_claim():
    """`TensorType` canonicalizes an ND-only view away, so the two spellings must agree."""
    explicit_nd = _tensor_type([16, 32], ir.TensorLayout.ND)
    assert explicit_nd.tensor_view is None

    callee = _callee("nd_helper", explicit_nd)
    assert _verify(_program(callee, _tensor_type([16, 32]))) == []


def test_ignores_a_callee_outside_the_program():
    """An opaque / external callee has no signature here; the check stays silent."""
    callee = _callee("nz_helper", _tensor_type([512, 256], ir.TensorLayout.NZ))
    caller = _caller(callee, _tensor_type([512, 256]))
    assert _verify(ir.Program([caller], "test", _SPAN)) == []


def test_ignores_non_tensor_arguments():
    """A scalar parameter carries no layout, so there is nothing to compare."""
    scalar = ir.ScalarType(DataType.INDEX)
    param = ir.Var("n", scalar, _SPAN)
    callee = ir.Function(
        "scalar_helper", [param], [scalar], ir.SeqStmts([ir.ReturnStmt([param], _SPAN)], _SPAN), _SPAN
    )
    assert _verify(_program(callee, scalar)) == []


def test_rejects_the_mismatch_through_an_inline_callee():
    """The DSL form that motivated this: the annotation would be erased by pass 01."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Inline)
        def nz_helper(
            self,
            b: pl.Tensor[[512, 256], pl.BF16, pl.TensorView(layout=pl.TensorLayout.NZ)],
        ) -> pl.Tensor[[512, 256], pl.BF16, pl.TensorView(layout=pl.TensorLayout.NZ)]:
            return b

        @pl.function
        def main(self, b: pl.Tensor[[512, 256], pl.BF16]) -> pl.Tensor[[512, 256], pl.BF16]:
            out = self.nz_helper(b)
            return out

    diagnostics = _verify(Prog)

    assert len(diagnostics) == 1
    assert diagnostics[0].error_code == _LAYOUT_MISMATCH
    assert "call to 'nz_helper'" in diagnostics[0].message


def test_rejects_the_mismatch_on_a_submit():
    """`Submit` is a call-like sibling of `Call` and gets the same check."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def nz_kernel(
            self,
            b: pl.Tensor[[512, 256], pl.BF16, pl.TensorView(layout=pl.TensorLayout.NZ)],
        ) -> pl.Tensor[[512, 256], pl.BF16, pl.TensorView(layout=pl.TensorLayout.NZ)]:
            return b

        @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
        def main(self, b: pl.Tensor[[512, 256], pl.BF16]) -> pl.Tensor[[512, 256], pl.BF16]:
            with pl.scope(mode=pl.ScopeMode.MANUAL):
                out, _tid = pl.submit(self.nz_kernel, b)
            return out

    diagnostics = _verify(Prog)

    assert len(diagnostics) == 1
    assert diagnostics[0].error_code == _LAYOUT_MISMATCH
    assert "call to 'nz_kernel'" in diagnostics[0].message


def test_a_leading_axis_slice_keeps_its_layout_across_the_call():
    """The shape a sharded driver needs: `b[r]` of an NZ weight stays NZ, so both ends agree.

    This is a check on the *call boundary* only. `BlockNzTensorViews` separately
    refuses to lower a slice of an NZ tensor today, so the full pipeline still
    rejects this program -- with its own diagnostic naming `tensor.slice`, not
    with silently mis-addressed bytes.
    """

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Inline)
        def nz_helper(
            self,
            b: pl.Tensor[[512, 256], pl.BF16, pl.TensorView(layout=pl.TensorLayout.NZ)],
        ) -> pl.Tensor[[512, 256], pl.BF16, pl.TensorView(layout=pl.TensorLayout.NZ)]:
            return b

        @pl.function
        def main(
            self,
            b: pl.Tensor[[2, 512, 256], pl.BF16, pl.TensorView(layout=pl.TensorLayout.NZ)],
        ):
            shard = b[1]
            _out = self.nz_helper(shard)

    assert _verify(Prog) == []


def test_the_same_slice_out_of_an_nd_driver_is_rejected():
    """The L3 shape that silently mis-addresses: ND driver, NZ per-shard callee."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Inline)
        def nz_helper(
            self,
            b: pl.Tensor[[512, 256], pl.BF16, pl.TensorView(layout=pl.TensorLayout.NZ)],
        ) -> pl.Tensor[[512, 256], pl.BF16, pl.TensorView(layout=pl.TensorLayout.NZ)]:
            return b

        @pl.function
        def main(self, b: pl.Tensor[[2, 512, 256], pl.BF16]) -> pl.Tensor[[512, 256], pl.BF16]:
            shard = b[1]
            out = self.nz_helper(shard)
            return out

    diagnostics = _verify(Prog)

    assert len(diagnostics) == 1
    assert diagnostics[0].error_code == _LAYOUT_MISMATCH


# A ``device=`` dispatch may bind an ND host buffer to an NZ parameter, but only
# as whole matrices: a window inside the last two axes of NZ-packed bytes is a
# contiguous run of the wrong fractals, which the device reads as one NZ matrix.


def test_shared_collective_verifies_and_roundtrips_each_calls_tensor_shapes():
    @pl.program
    class TwoExchanges:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            stage: pl.InOut[pld.DistributedTensor[[8, 64], pl.FP32]],
            data_a: pl.InOut[pld.DistributedTensor[[8, 64], pl.FP32]],
            signal_a: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
            counts_a: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
            recv_a: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
            stage_b: pl.InOut[pld.DistributedTensor[[8, 128], pl.FP32]],
            data_b: pl.InOut[pld.DistributedTensor[[8, 128], pl.FP32]],
            signal_b: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
            counts_b: pl.InOut[pld.DistributedTensor[[2], pl.INT32]],
            recv_b: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        ):
            data_a = pld.tensor.all_to_all_v(stage, data_a, signal_a, counts_a, recv_a)
            data_b = pld.tensor.all_to_all_v(stage_b, data_b, signal_b, counts_b, recv_b)

    result = passes.lower_l2_tensor_collectives()(TwoExchanges)

    assert len(result.functions) == 2  # Both exchanges share the same descriptor-driven builtin.
    assert _verify(result) == []
    ir.assert_structural_equal(result, pl.parse_program(ir.python_print(result)))


@pytest.mark.parametrize(
    "expression,valid", [("stack[r]", True), ("weights[r]", True), ("rows[:256, :]", False)]
)
def test_spmd_nz_requires_whole_matrices_before_and_after_outlining(expression, valid):
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.Orchestration)
    def chip(self, w: pl.Tensor[[256, 256], pl.BF16, pl.NZ]):
        pass

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host(self, stack: pl.Tensor[[2, 256, 256], pl.BF16],
             weights: pl.Array[2, pl.Tensor[[256, 256], pl.BF16]], rows: pl.Tensor[[512, 256], pl.BF16]):
        with pld.spmd(2):
            r = pld.rank_idx()
            self.chip({expression})
""")
    diagnostics = _verify(program)
    if valid:
        assert diagnostics == []
        outlined = passes.outline_cluster_scopes()(
            passes.flatten_call_expr()(passes.convert_to_ssa()(program))
        )
        assert _verify(outlined) == []
    else:
        assert len(diagnostics) == 1 and diagnostics[0].error_code == _LAYOUT_MISMATCH


def test_dispatch_accepts_a_leading_axis_shard_for_an_nz_parameter():
    """Each rank's plane of a per-shard-packed stack is itself NZ-packed."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, w: pl.Tensor[[256, 256], pl.BF16, pl.NZ]):
            pass

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, w: pl.Tensor[[2, 256, 256], pl.BF16]):
            for r in pl.range(2):
                self.chip(w[r], device=r)

    assert _verify(Prog) == []


@pytest.mark.parametrize(
    "shape",
    [[256, 256], [3, 256, 256], [2, 3, 256, 256], [2, 3, 4, 256, 256], [6, 16, 16, 16, 16]],
    ids=["matrix", "batch", "rank4", "rank5", "blocked"],
)
def test_dispatch_accepts_a_leading_axis_shard_bound_to_a_variable(shape):
    """A shard keeps its logical matrix grid as NZ blocking folds the CHIP batch axes."""
    Prog = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.Orchestration)
    def chip(self, w: pl.Tensor[{shape}, pl.BF16, pl.NZ]):
        pass

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host_orch(self, w: pl.Tensor[{[2, *shape]}, pl.BF16]):
        for r in pl.range(2):
            shard = w[r]
            self.chip(shard, worker=r)
""")
    assert _verify(Prog) == []
    blocked = passes.block_nz_tensor_views()(Prog)
    assert _verify(blocked) == []
    ir.assert_structural_equal(blocked, pl.parse_program(ir.python_print(blocked)))


@pytest.mark.parametrize(
    ("stamp", "host_shape", "error"),
    [
        ("", [256, 256], "expects rank 5, got rank 2"),
        (
            'pl.func_attr({"nz_tensor_views_blocked": True})',
            [2, 4, 256, 256],
            "expects extent 6 at axis 0, got 8",
        ),
    ],
    ids=["authored_rank", "blocked_batch"],
)
def test_dispatch_preserves_nz_rank_and_folded_batch_checks(stamp, host_shape, error):
    with pytest.raises(ParserSyntaxError, match=error):
        pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.Orchestration)
    def chip(self, w: pl.Tensor[[6, 16, 16, 16, 16], pl.BF16, pl.NZ]):
        {stamp}
        return

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host_orch(self, w: pl.Tensor[{host_shape}, pl.BF16]):
        self.chip(w, worker=0)
        return
""")


def test_dispatch_rejects_a_row_window_for_an_nz_parameter():
    """The silent case: rows of a once-packed weight are contiguous, but not NZ-packed."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, w: pl.Tensor[[256, 256], pl.BF16, pl.NZ]):
            pass

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, w: pl.Tensor[[512, 256], pl.BF16]):
            for r in pl.range(2):
                self.chip(w[r * 256 : (r + 1) * 256], device=r)

    diagnostics = _verify(Prog)

    assert len(diagnostics) == 1
    assert diagnostics[0].error_code == _LAYOUT_MISMATCH
    assert "argument 0 of dispatch to 'chip'" in diagnostics[0].message
    assert "Pack each shard separately" in diagnostics[0].message


def test_dispatch_rejects_a_row_window_bound_to_a_variable():
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, w: pl.Tensor[[256, 256], pl.BF16, pl.NZ]):
            pass

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, w: pl.Tensor[[512, 256], pl.BF16]):
            for r in pl.range(2):
                shard = w[r * 256 : (r + 1) * 256]
                self.chip(shard, device=r)

    diagnostics = _verify(Prog)

    assert len(diagnostics) == 1
    assert diagnostics[0].error_code == _LAYOUT_MISMATCH


def test_dispatch_rejects_a_column_window_of_a_leading_axis_shard():
    """Taking the leading axis first does not excuse a window on the trailing pair."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, w: pl.Tensor[[256, 128], pl.BF16, pl.NZ]):
            pass

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, w: pl.Tensor[[2, 256, 256], pl.BF16]):
            for r in pl.range(2):
                self.chip(w[r, :, 128:256], device=r)

    diagnostics = _verify(Prog)

    assert len(diagnostics) == 1
    assert diagnostics[0].error_code == _LAYOUT_MISMATCH


def test_dispatch_rejects_a_row_window_carried_through_a_loop():
    """A loop-carried value holds its initial value and every yield, so each is checked."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, w: pl.Tensor[[256, 256], pl.BF16, pl.NZ]):
            pass

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, w: pl.Tensor[[512, 256], pl.BF16]):
            first = w[0:256]
            for r, (shard,) in pl.range(2, init_values=(first,)):
                self.chip(shard, device=r)
                following = w[256:512]
                shard_out = pl.yield_(following)  # noqa: F841

    diagnostics = _verify(Prog)

    assert len(diagnostics) == 1
    assert diagnostics[0].error_code == _LAYOUT_MISMATCH
    assert "window inside the matrix" in diagnostics[0].message


def test_dispatch_accepts_leading_axis_shards_carried_through_a_loop():
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, w: pl.Tensor[[256, 256], pl.BF16, pl.NZ]):
            pass

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, w: pl.Tensor[[2, 256, 256], pl.BF16]):
            first = w[0]
            for r, (shard,) in pl.range(2, init_values=(first,)):
                self.chip(shard, device=r)
                following = w[1]
                shard_out = pl.yield_(following)  # noqa: F841

    assert _verify(Prog) == []


def test_dispatch_rejects_an_argument_it_cannot_trace_to_a_host_parameter():
    """A reshape re-associates the axes; the check does not follow it, so it refuses it."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, w: pl.Tensor[[256, 256], pl.BF16, pl.NZ]):
            pass

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, w: pl.Tensor[[512, 256], pl.BF16]):
            stacked = pl.reshape(w, [2, 256, 256])
            for r in pl.range(2):
                self.chip(stacked[r], device=r)

    diagnostics = _verify(Prog)

    assert len(diagnostics) == 1
    assert diagnostics[0].error_code == _LAYOUT_MISMATCH
    assert "produced some other way" in diagnostics[0].message


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
