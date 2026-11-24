# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: F722, F821

"""Tests for ``LowerL2TensorCollectives``.

The pass turns a managed collective written in a CHIP/L2 orchestration body
into a call to a synthesized AIV kernel whose implementation is the builtin
template source. The CCU cases specify the generated native and wrapper
functions and their caller in an independent expected program.
"""

from typing import TypeGuard

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto._function_attrs import REQUIRE_CONTIGUOUS_OPERANDS_ATTR
from pypto.language.parser.diagnostics import InvalidOperationError
from pypto.pypto_core import DataType, backend, ir, passes
from pypto.pypto_core.backend import BackendType

SIZE = 64
NR = 2
MAX_RECV = 4
TOTAL = NR * MAX_RECV

_KERNEL_NAME = "__builtin_all_to_all_v__fp32"
_ALL_TO_ALL_V = ir.get_op("pld.tensor.all_to_all_v").name
_AVAILABLE_AIV_COUNT = ir.get_op("system.available_aiv_count").name


def _build_program(core_num: int = 1):
    """A CHIP pipeline that stages, exchanges, then consumes."""

    @pl.program
    class L2AllToAllV:
        @pl.function(type=pl.FunctionType.InCore)
        def stage_step(
            self,
            inp: pl.Tensor[[TOTAL, SIZE], pl.FP32],
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
        ) -> pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]:
            for row in pl.range(TOTAL):
                chunk = pl.load(inp, [row, 0], [1, SIZE])
                stage = pl.store(chunk, [row, 0], stage)
            return stage

        @pl.function(type=pl.FunctionType.InCore)
        def consume_step(
            self,
            data: pld.DistributedTensor[[TOTAL, SIZE], pl.FP32],
            out: pl.Out[pl.Tensor[[TOTAL, SIZE], pl.FP32]],
        ) -> pl.Tensor[[TOTAL, SIZE], pl.FP32]:
            for row in pl.range(TOTAL):
                chunk = pl.load(data, [row, 0], [1, SIZE])
                out = pl.store(chunk, [row, 0], out)
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            inp: pl.Tensor[[TOTAL, SIZE], pl.FP32],
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            counts: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            out: pl.Out[pl.Tensor[[TOTAL, SIZE], pl.FP32]],
        ):
            stage = self.stage_step(inp, stage)
            data = pld.tensor.all_to_all_v(stage, data, signal, counts, recv, core_num=core_num)
            self.consume_step(data, out)

    return L2AllToAllV


def _get_func(program: ir.Program, name: str) -> ir.Function | None:
    gvar = program.get_global_var(name)
    return None if gvar is None else program.functions[gvar]


def _collect_calls(stmt: ir.Stmt) -> list[ir.Call]:
    found: list[ir.Call] = []

    class _Collector(ir.IRVisitor):
        def visit_call(self, op: ir.Call) -> None:
            found.append(op)

    _Collector().visit_stmt(stmt)
    return found


def _callee_names(func: ir.Function) -> list[str]:
    return [c.op.name for c in _collect_calls(func.body)]


def _assert_no_nested_call_like(stmt: ir.Stmt) -> None:
    """Fail if any Call/Submit argument or operand is itself a Call/Submit.

    ``LegalizeSpmdLaunches``'s ``NoNestedCalls`` prerequisite requires every
    Call/Submit to be a top-level statement value (an AssignStmt/EvalStmt RHS,
    or a ReturnStmt value bound to one first); this walks binary/unary operands
    and call-like arguments looking for a violation anywhere in ``stmt``.
    """
    nested: list[ir.Call | ir.Submit] = []

    def _is_call_like(value: object) -> TypeGuard[ir.Call | ir.Submit]:
        return isinstance(value, (ir.Call, ir.Submit))

    class _Walker(ir.IRVisitor):
        def visit_binary_expr(self, op: ir.BinaryExpr) -> None:
            nested.extend(o for o in (op.left, op.right) if _is_call_like(o))
            super().visit_binary_expr(op)

        def visit_unary_expr(self, op: ir.UnaryExpr) -> None:
            if _is_call_like(op.operand):
                nested.append(op.operand)
            super().visit_unary_expr(op)

        def visit_call(self, op: ir.Call) -> None:
            nested.extend(a for a in op.args if _is_call_like(a))
            super().visit_call(op)

        def visit_submit(self, op: ir.Submit) -> None:
            nested.extend(a for a in op.args if _is_call_like(a))
            super().visit_submit(op)

    _Walker().visit_stmt(stmt)
    assert not nested, [getattr(c, "op", c) for c in nested]


def test_collective_becomes_a_local_builtin_kernel_call():
    """The public collective is replaced by a call to the synthesized kernel."""
    result = passes.lower_l2_tensor_collectives()(_build_program())

    pipeline = _get_func(result, "chip_pipeline")
    assert pipeline is not None
    names = _callee_names(pipeline)
    assert _ALL_TO_ALL_V not in names
    assert names == ["stage_step", _KERNEL_NAME, "consume_step"], names


def test_synthesized_kernel_signature_and_directions():
    """The launch width stays outside the five tensor arguments and context suffix."""
    result = passes.lower_l2_tensor_collectives()(_build_program())

    kernel = _get_func(result, _KERNEL_NAME)
    assert kernel is not None
    assert kernel.func_type == pl.FunctionType.AIV
    assert [p.name_hint for p in kernel.params] == [
        "input",
        "send_counts",
        "target",
        "signal",
        "recv_counts",
    ]
    # Directions are what orders compute -> collective -> consume once
    # DeriveCallDirections and AutoDeriveTaskDependencies run over the call.
    assert kernel.param_directions == [ir.ParamDirection.In] * 2 + [ir.ParamDirection.InOut] * 3


def test_synthesized_kernel_carries_builtin_template_attrs():
    """The kernel names its source indirectly, for the backend to render."""
    result = passes.lower_l2_tensor_collectives()(_build_program())

    kernel = _get_func(result, _KERNEL_NAME)
    assert kernel is not None
    attrs = dict(kernel.attrs)
    assert attrs["builtin_template_dir"] == ":pypto.runtime.builtins.collectives.all_to_all_v"
    # dtype is the only substitution either rail makes: both reach the same
    # argument layout, so the rendered kernel source is byte-identical between
    # them (asserted end-to-end in the ST).
    template_vars = dict(item.split("=", 1) for item in attrs["builtin_template_vars"].split(","))
    assert template_vars == {"dtype_cpp": "float"}


def test_synthesized_kernel_requires_contiguous_operands():
    """The kernel opts in to the runtime contiguity check (RFC #2521 O1 criterion 7).

    The builtin kernel reads every operand as dense row-major; this attribute is
    what makes orchestration codegen check each operand's runtime
    ``is_contiguous`` flag before the submit.
    """
    result = passes.lower_l2_tensor_collectives()(_build_program())

    kernel = _get_func(result, _KERNEL_NAME)
    assert kernel is not None
    assert dict(kernel.attrs)[REQUIRE_CONTIGUOUS_OPERANDS_ATTR] is True


def _check_kernel_abi(*kernels):
    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.SignatureContractValid)
    passes.verify_properties(
        props, ir.Program(list(kernels), "Kernels", kernels[0].span), "LowerL2TensorCollectives"
    )


def test_synthesized_kernel_returns_all_writable_parameters():
    """Only the first of the three writebacks is visible to the public op."""
    result = passes.lower_l2_tensor_collectives()(_build_program())

    kernel = _get_func(result, _KERNEL_NAME)
    assert kernel is not None
    assert isinstance(kernel.body, ir.ReturnStmt)
    _check_kernel_abi(kernel)
    assert list(kernel.body.value) == list(kernel.params[2:])


def test_one_kernel_is_shared_by_repeated_calls():
    """Collectives with disjoint windows share the same dtype specialization."""

    @pl.program
    class TwoExchanges:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            data_a: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal_a: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            counts_a: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv_a: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            data_b: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal_b: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            counts_b: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv_b: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
        ):
            data_a = pld.tensor.all_to_all_v(stage, data_a, signal_a, counts_a, recv_a)
            data_b = pld.tensor.all_to_all_v(data_a, data_b, signal_b, counts_b, recv_b)

    result = passes.lower_l2_tensor_collectives()(TwoExchanges)

    pipeline = _get_func(result, "chip_pipeline")
    assert pipeline is not None
    assert _callee_names(pipeline) == [_KERNEL_NAME, _KERNEL_NAME]
    assert len(result.functions) == 2  # the pipeline plus one shared kernel


def test_discarded_exchange_forwards_all_live_writebacks():
    """A later exchange consumes the same buffers even if the public result was ignored."""

    @pl.program
    class Reuse:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            stage: pl.Tensor[[TOTAL, SIZE], pl.FP32],
            counts: pld.DistributedTensor[[NR, 1], pl.INT32],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
        ):
            pld.tensor.all_to_all_v(stage, data, signal, counts, recv)
            pld.tensor.all_to_all_v(stage, data, signal, counts, recv)

    result = passes.lower_l2_tensor_collectives()(Reuse)
    pipeline = _get_func(result, "chip_pipeline")
    assert pipeline is not None and isinstance(pipeline.body, ir.SeqStmts)
    first, *projections, last = pipeline.body.stmts
    assert isinstance(first, ir.AssignStmt)
    assert isinstance(last, ir.EvalStmt) and isinstance(last.expr, ir.Call)
    assert len(projections) == 3
    for slot, stmt in enumerate(projections):
        assert isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.TupleGetItemExpr)
        assert stmt.value.tuple is first.var and stmt.value.index == slot
        assert last.expr.args[slot + 2] is stmt.var


@pytest.mark.parametrize(
    ("op", "extra"), [("all_to_all_v", ""), ("indexed_all_to_all_v", ", index, core_num=2")]
)
def test_receive_counts_keep_their_window_across_local_writeback(op, extra):
    """A local-only kernel operand can supply a later task's remote window."""
    program = pl.parse_program(f"""
@pl.program
class ForwardCounts:
    @pl.function(type=pl.FunctionType.InCore)
    def consume(self, received: pld.DistributedTensor[[2, 1], pl.INT32],
                out: pl.Out[pl.Tensor[[2, 1], pl.INT32]]) -> pl.Tensor[[2, 1], pl.INT32]:
        tile = pl.load(received, [0, 0], [2, 1])
        out = pl.store(tile, [0, 0], out)
        return out

    @pl.function(type=pl.FunctionType.Orchestration)
    def chip(self, stage: pl.Tensor[[8, 64], pl.FP32],
             counts: pld.DistributedTensor[[2, 1], pl.INT32],
             index: pl.Tensor[[2, 4], pl.INT32],
             data: pl.InOut[pld.DistributedTensor[[8, 64], pl.FP32]],
             signal: pl.InOut[pld.DistributedTensor[[2, 2], pl.INT32]],
             recv: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
             other: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
             out: pl.Out[pl.Tensor[[2, 1], pl.INT32]]):
        pld.tensor.{op}(stage, data, signal, counts, recv{extra})
        self.consume(recv, out)
        pld.tensor.all_to_all_v(stage, data, signal, recv, other)
""")
    lowered = passes.lower_l2_tensor_collectives()(program)
    ir.assert_structural_equal(lowered, pl.parse_program(ir.python_print(lowered, format=False)))
    result = passes.materialize_dist_tensor_ctx()(passes.derive_call_directions()(lowered))
    chip = _get_func(result, "chip")
    assert chip is not None
    exchange, consume, again = _collect_calls(chip.body)
    kernel = _get_func(result, exchange.op.name)
    assert kernel is not None
    assert not isinstance(kernel.params[-4].type, ir.DistributedTensorType)
    assert sum(isinstance(p.type, ir.CommCtxType) for p in kernel.params) == 3
    assert isinstance(consume.args[0].type, ir.DistributedTensorType)
    assert again.args[1] is consume.args[0]
    recv_ctx = next(p for p in chip.params if p.name_hint == "recv_ctx")
    assert consume.args[-1] is recv_ctx
    assert again.args[-3] is recv_ctx
    assert all(arg is not recv_ctx for arg in exchange.args)


def test_collective_embedded_in_a_return_is_lowered():
    """``return pld.tensor.all_to_all_v(...)`` — no intermediate binding.

    The window-as-result shape makes this the shortest way to write a pipeline
    that is only the exchange, so the collective reaches the ReturnStmt without
    ever being bound to a Var.
    """

    @pl.program
    class ReturnedExchange:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            counts: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]:
            return pld.tensor.all_to_all_v(stage, data, signal, counts, recv)

    result = passes.lower_l2_tensor_collectives()(ReturnedExchange)

    pipeline = _get_func(result, "chip_pipeline")
    assert pipeline is not None
    assert _callee_names(pipeline) == [_KERNEL_NAME]
    assert _get_func(result, _KERNEL_NAME) is not None
    ir.assert_structural_equal(result, passes.lower_l2_tensor_collectives()(result))


def test_incore_collective_is_left_alone():
    """Only orchestration bodies are this rail's business."""

    @pl.program
    class InCoreExchange:
        @pl.function(type=pl.FunctionType.InCore)
        def exchange_step(
            self,
            inp: pl.Tensor[[TOTAL, SIZE], pl.FP32],
            counts: pl.Tensor[[NR, 1], pl.INT32],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
        ):
            pld.tensor.all_to_all_v(inp, data, signal, counts, recv)

    # The composite rail (LowerCompositeOps) owns this one, and it runs 25
    # passes earlier — so by this point in the pipeline an InCore collective is
    # already gone. Running this pass on one directly must not touch it, and
    # must not trip the residual check either.
    result = passes.lower_l2_tensor_collectives()(InCoreExchange)
    step = _get_func(result, "exchange_step")
    assert step is not None
    assert _callee_names(step) == [_ALL_TO_ALL_V]


def test_kernel_signature_is_canonical_not_call_site_typed():
    """`input` / `recv_counts` are declared plain Tensor whatever the call passes.

    Both are Tensor-like on the public op and indistinguishable to the kernel —
    each arrives as a flat `Tensor*`. Copying the first call's types would bake
    an accidental ABI into the one dtype-keyed variant: a later call passing the
    other kind would inherit a signature whose CommCtx parameter count no longer
    matches its arguments, since MaterializeDistTensorCtx appends one per
    DistributedTensor parameter.
    """

    @pl.program
    class DistributedInput:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            counts: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
        ):
            pld.tensor.all_to_all_v(stage, data, signal, counts, recv)

    kernel = _get_func(passes.lower_l2_tensor_collectives()(DistributedInput), _KERNEL_NAME)
    assert kernel is not None
    kinds = [type(p.type).__name__ for p in kernel.params]
    # Local input/receive counts need no context; remote target, signal and
    # send counts each get their own context in the canonical suffix.
    assert kinds == [
        "TensorType",
        "DistributedTensorType",
        "DistributedTensorType",
        "DistributedTensorType",
        "TensorType",
    ], kinds


def test_plain_tensor_send_counts_is_rejected():
    """`send_counts` must be a DistributedTensor on this rail.

    The hand-written kernel resolves each peer's copy through `CommRemotePtr`
    for the counts pull, so only a distributed operand — the one the managed
    rail materializes as a window — is usable. The public op's deducer accepts
    a plain Tensor for the InCore composite path, where counts are consumed
    locally; accepting it here would produce garbage peer reads.
    """

    @pl.program
    class PlainCounts:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            counts: pl.Tensor[[NR, 1], pl.INT32],
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
        ):
            pld.tensor.all_to_all_v(stage, data, signal, counts, recv)

    with pytest.raises(ValueError, match="send_counts must be a DistributedTensor"):
        passes.lower_l2_tensor_collectives()(PlainCounts)


_NOT_ROW_MAJOR = "{role} is derived from {op}, which is not provably row-major"


def _input_program(body: str, params: str = "", kernels: str = ""):
    """A CHIP pipeline whose collective input ``x`` is built by ``body`` (8-space indented)."""
    return pl.parse_program(f"""
import pypto.language as pl
import pypto.language.distributed as pld

@pl.program
class P:
{kernels}
    @pl.function(type=pl.FunctionType.Orchestration)
    def chip_pipeline(
        self,{params}
        data: pl.InOut[pld.DistributedTensor[[{TOTAL}, {SIZE}], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[{NR}, 1], pl.INT32]],
        counts: pl.InOut[pld.DistributedTensor[[{NR}, 1], pl.INT32]],
        recv: pl.InOut[pld.DistributedTensor[[{NR}, 1], pl.INT32]],
    ) -> pld.DistributedTensor[[{TOTAL}, {SIZE}], pl.FP32]:
{body}
        return pld.tensor.all_to_all_v(x, data, signal, counts, recv)
""")


_STRIDED = f"""        tmp = pl.create_tensor([{TOTAL}, {2 * SIZE}], dtype=pl.FP32)
        s = pl.slice(tmp, [{TOTAL}, {SIZE}], [0, 0])
"""
_INP = f"\n        inp: pl.Tensor[[{TOTAL}, {SIZE}], pl.FP32],"
_FILL_KERNEL = f"""    @pl.function(type=pl.FunctionType.InCore)
    def fill(self, inp: pl.Tensor[[{TOTAL}, {SIZE}], pl.FP32],
             out: pl.Out[pl.Tensor[[{TOTAL}, {SIZE}], pl.FP32]]) -> pl.Tensor[[{TOTAL}, {SIZE}], pl.FP32]:
        t = pl.load(inp, [0, 0], [{TOTAL}, {SIZE}])
        out = pl.store(t, [0, 0], out)
        return out
"""
_PAIR_KERNEL = f"""    @pl.function(type=pl.FunctionType.InCore)
    def fill_pair(self, inp: pl.Tensor[[{TOTAL}, {SIZE}], pl.FP32],
                  a: pl.Out[pl.Tensor[[{TOTAL}, {SIZE}], pl.FP32]],
                  b: pl.Out[pl.Tensor[[{TOTAL}, {SIZE}], pl.FP32]],
                  ) -> tuple[pl.Tensor[[{TOTAL}, {SIZE}], pl.FP32], pl.Tensor[[{TOTAL}, {SIZE}], pl.FP32]]:
        t = pl.load(inp, [0, 0], [{TOTAL}, {SIZE}])
        a = pl.store(t, [0, 0], a)
        b = pl.store(t, [0, 0], b)
        return a, b
"""
_FRESH = f"        f = pl.create_tensor([{TOTAL}, {SIZE}], dtype=pl.FP32)\n"

# One case per way a strided view can reach the operand. The trace is an allow-list,
# so each producer it looks through, and each place a value can come from (control
# flow), must lead it to the offending value.
_REJECTED = {
    # The per-rank divergence case: packed only where the runtime `width` equals 64.
    "runtime_width_slice": (
        f"""        tmp = pl.create_tensor([{TOTAL}, width], dtype=pl.FP32)
        x = pl.slice(tmp, [{TOTAL}, {SIZE}], [0, 0])
""",
        "\n        width: pl.Scalar[pl.INDEX],",
        "",
        "tensor.slice",
    ),
    # An implicit-stride parent requires tracing the slice back to its allocation.
    "static_strided_slice": (_STRIDED + "        x = s\n", "", "", "tensor.slice"),
    # A direct transpose has a non-ND type the deducer rejects; a reshape hides it.
    "transpose_behind_reshape": (
        f"""        tmp = pl.create_tensor([{SIZE}, {TOTAL}], dtype=pl.FP32)
        t = pl.transpose(tmp, 0, 1)
        x = pl.reshape(t, [{TOTAL}, {SIZE}])
""",
        "",
        "",
        "a DN-layout tensor.transpose",
    ),
    "behind_view": (
        _STRIDED + f"        x = pl.tensor.view(s, shape=[{TOTAL}, {SIZE}])\n",
        "",
        "",
        "tensor.slice",
    ),
    "behind_set_validshape": (
        _STRIDED + f"        x = pl.tensor.set_validshape(s, {TOTAL}, {SIZE})\n",
        "",
        "",
        "tensor.slice",
    ),
    # Narrowing the leading dimension keeps a row-major parent packed, but not a DN one.
    "dn_slice_behind_nd_view": (
        f"""        tmp = pl.create_tensor([{2 * SIZE}, {TOTAL}], dtype=pl.FP32, layout=pl.DN)
        s = pl.slice(tmp, [{SIZE}, {TOTAL}], [0, 0])
        x = pl.tensor.view(s, layout=pl.ND)
""",
        "",
        "",
        "a DN-layout tensor.slice",
    ),
    # An ND view of a DN parameter lowers to a runtime transpose, which is not contiguous.
    "dn_parameter_behind_nd_view": (
        "        x = pl.tensor.view(dn, layout=pl.ND)\n",
        f"\n        dn: pl.Tensor[[{SIZE}, {TOTAL}], pl.FP32,"
        f" pl.TensorView(stride=[1, {SIZE}], layout=pl.TensorLayout.DN)],",
        "",
        "a DN-layout parameter 'dn'",
    ),
    "assemble_into_slice": (_STRIDED + "        x = pl.assemble(s, inp, [0, 0])\n", _INP, "", "tensor.slice"),
    # A kernel returns its Out argument, which here is the strided slice.
    "kernel_out_result": (_STRIDED + "        x = self.fill(inp, s)\n", _INP, _FILL_KERNEL, "tensor.slice"),
    # A tuple element of a kernel result is the argument returned at that position.
    "tuple_kernel_result": (
        _STRIDED + _FRESH + "        y, x = self.fill_pair(inp, f, s)\n",
        _INP,
        _PAIR_KERNEL,
        "tensor.slice",
    ),
    "submit_out_result": (
        _STRIDED
        + """        with pl.manual_scope():
            x, tid = pl.submit(self.fill, inp, s)
""",
        _INP,
        _FILL_KERNEL,
        "tensor.slice",
    ),
    "if_yield": (
        _STRIDED
        + f"""        if flag > 0:
            x = pl.yield_(s)
        else:
            x = pl.yield_(pl.create_tensor([{TOTAL}, {SIZE}], dtype=pl.FP32))
""",
        "\n        flag: pl.Scalar[pl.INDEX],",
        "",
        "tensor.slice",
    ),
    "loop_carry": (
        _STRIDED
        + """        for _, (c,) in pl.range(2, init_values=(s,)):
            x = pl.yield_(c)
""",
        "",
        "",
        "tensor.slice",
    ),
    # Zero trips return the initializer; the trip count may differ per rank.
    "zero_trip_initializer": (
        _STRIDED
        + f"""        for _, (c,) in pl.range(n, init_values=(s,)):
            x = pl.yield_(pl.create_tensor([{TOTAL}, {SIZE}], dtype=pl.FP32))
""",
        "\n        n: pl.Scalar[pl.INDEX],",
        "",
        "tensor.slice",
    ),
}


@pytest.mark.parametrize("case", list(_REJECTED))
def test_operand_not_provably_row_major_is_rejected(case):
    """The kernel reads operands as dense row-major and a runtime verdict would be per rank
    (a one-sided rejection hangs the peers), so the lowering rejects any operand it cannot
    prove row-major, wherever the strided view enters."""
    body, params, kernels, op = _REJECTED[case]
    with pytest.raises(ValueError, match=_NOT_ROW_MAJOR.format(role="input", op=op)):
        passes.lower_l2_tensor_collectives()(_input_program(body, params, kernels))


def test_slice_of_padded_stride_parameter_is_rejected_at_type_deduction():
    # The slice retains the physical pitch, so the collective can validate its
    # packing as soon as the call is constructed.
    body = f"        x = pl.slice(w, [{TOTAL}, {SIZE}], [0, 0])\n"
    params = (
        f"\n        w: pl.Tensor[[{2 * TOTAL}, {SIZE}], pl.FP32,"
        f" pl.TensorView(stride=[{2 * SIZE}, 1], layout=pl.TensorLayout.ND)],"
    )
    with pytest.raises(InvalidOperationError, match=rf"dim 0 has stride {2 * SIZE}, expected {SIZE}"):
        _input_program(body, params)


_ACCEPTED = {
    # Narrowing only the leading dimension of a static tensor keeps packed strides.
    "leading_dimension_slice": (
        f"""        tmp = pl.create_tensor([{2 * TOTAL}, {SIZE}], dtype=pl.FP32)
        x = pl.slice(tmp, [{TOTAL}, {SIZE}], [{TOTAL}, 0])
""",
        "",
        "",
    ),
    # An explicit stride that is the packed one proves the parent row-major.
    "slice_of_packed_stride_parameter": (
        f"        x = pl.slice(w, [{TOTAL}, {SIZE}], [0, 0])\n",
        f"\n        w: pl.Tensor[[{2 * TOTAL}, {SIZE}], pl.FP32,"
        f" pl.TensorView(stride=[{SIZE}, 1], layout=pl.TensorLayout.ND)],",
        "",
    ),
    # The tuple element traces to a fresh allocation, as #3123's benchmark relies on.
    "tuple_kernel_result": (_FRESH + "        y, x = self.fill_pair(inp, f, f)\n", _INP, _PAIR_KERNEL),
    # A submitted kernel's result is the argument it returns, like a called one's.
    "submit_result": (
        _FRESH
        + """        with pl.manual_scope():
            x, tid = pl.submit(self.fill, inp, f)
""",
        _INP,
        _FILL_KERNEL,
    ),
}


@pytest.mark.parametrize("case", list(_ACCEPTED))
def test_provably_row_major_operand_is_accepted(case):
    body, params, kernels = _ACCEPTED[case]
    pipeline = _get_func(
        passes.lower_l2_tensor_collectives()(_input_program(body, params, kernels)), "chip_pipeline"
    )
    assert pipeline is not None
    assert _KERNEL_NAME in _callee_names(pipeline)


def test_operand_carried_from_an_earlier_collective_is_traced():
    """The check reads the call as written. Lowering the first collective rebuilds the
    loop around the second, and those rebuilt Vars are not in the source index, so a
    trace of the rewritten operand would stop there and miss the yielded slice."""

    @pl.program
    class Carried:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            inp: pl.Tensor[[TOTAL, SIZE], pl.FP32],
            wide: pl.InOut[pld.DistributedTensor[[TOTAL, 2 * SIZE], pl.FP32]],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            data2: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            counts: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
        ):
            r = pld.tensor.all_to_all_v(inp, data, signal, counts, recv)
            for _, (c,) in pl.range(2, init_values=(r,)):
                d = pld.tensor.all_to_all_v(c, data2, signal, counts, recv)  # noqa: F841
                _ = pl.yield_(pl.slice(wide, [TOTAL, SIZE], [0, 0]))

    # The loop reuses its windows without carrying them, which the property verifier
    # would flag after the pass; run without it so the rejection is the operand check's.
    with (
        passes.PassContext([]),
        pytest.raises(ValueError, match=_NOT_ROW_MAJOR.format(role="input", op="tensor.slice")),
    ):
        passes.lower_l2_tensor_collectives()(Carried)


def test_collective_in_a_graph_body_is_lowered():
    """A `Graph` body is orchestration-like and lands on this rail too.

    `FunctionType::Graph` derives `Role::Orchestrator` and `Level::CHIP`, so
    LowerCompositeOps already defers a collective written there. Matching only
    `FunctionType::Orchestration` here would leave it unlowered and the
    post-condition check would then reject a legal program.
    """

    @pl.program
    class GraphBody:
        @pl.function(type=pl.FunctionType.Graph)
        def chip_graph(
            self,
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            counts: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
        ):
            pld.tensor.all_to_all_v(stage, data, signal, counts, recv)

    result = passes.lower_l2_tensor_collectives()(GraphBody)
    graph = _get_func(result, "chip_graph")
    assert graph is not None
    assert _callee_names(graph) == [_KERNEL_NAME]
    assert _get_func(result, _KERNEL_NAME) is not None


def _build_chip_allreduce(signal_shape, cores=1, mode="mesh", dtype=pl.FP32, op=pld.ReduceOp.Sum):
    @pl.program
    class ChipAllReduce:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            data: pl.InOut[pld.DistributedTensor[[1, SIZE], dtype]],
            signal: pl.InOut[pld.DistributedTensor[signal_shape, pl.INT32]],
        ):
            pld.tensor.allreduce(data, signal, op=op, core_num=cores, mode=mode)

    return ChipAllReduce


@pytest.mark.parametrize(
    ("signal_shape", "cores"),
    [([NR], 1), ([NR, 1], 1), ([NR, 3], 3), ([NR, 6], 4)],
)
def test_chip_allreduce_launch_and_alias(signal_shape, cores):
    # Unlike AllToAllV, mesh launches the exact width even for an odd number
    # of blocks on two ranks. Each block owns an independent signal lane.
    program = passes.lower_l2_tensor_collectives()(_build_chip_allreduce(signal_shape, cores))
    kernel = _get_func(program, "__builtin_allreduce__sum__fp32")
    assert kernel is not None and kernel.func_type == pl.FunctionType.AIV
    assert kernel.param_directions == [ir.ParamDirection.InOut, ir.ParamDirection.InOut]
    assert all(isinstance(p.type, ir.DistributedTensorType) for p in kernel.params)
    assert isinstance(kernel.body, ir.ReturnStmt)
    _check_kernel_abi(kernel)
    assert list(kernel.body.value) == list(kernel.params)
    assert dict(kernel.attrs)[REQUIRE_CONTIGUOUS_OPERANDS_ATTR] is True
    pipeline = _get_func(program, "chip_pipeline")
    assert pipeline is not None
    (call,) = _collect_calls(pipeline.body)
    assert call.op.name == kernel.name
    assert list(call.args) == list(pipeline.params)
    if cores == 1:
        assert "core_num" not in call.attrs and "sync_start" not in call.attrs
    else:
        assert call.attrs["core_num"].value == cores
        assert call.attrs["sync_start"] is True


@pytest.mark.parametrize(
    ("signal_shape", "cores", "mode", "error"),
    [
        ([NR, 2], 3, "mesh", "required lane count"),
        ([NR], 2, "mesh", "rank-1 signal"),
        ([NR, 1, 1], 1, "mesh", "signal must be rank-1"),
        ([NR, 2], 1, "ring", "signal rows"),
        ([3], 1, "ring", "rank-2 signal"),
        ([3, 3], 1, "ring", "positive multiple"),
        ([3, 4], 3, "ring", "at least core_num"),
        ([33, 17], 1, "ring", "2..16 ranks"),
        ([NR, 2], 1, "unknown", "mode must be"),
    ],
)
def test_chip_allreduce_rejects_invalid_launch(signal_shape, cores, mode, error):
    with pytest.raises(ValueError, match=error):
        passes.lower_l2_tensor_collectives()(_build_chip_allreduce(signal_shape, cores, mode))


@pytest.mark.parametrize(("ranks", "width", "lanes"), [(2, 1, 1), (4, 3, 4), (16, 4, 4)])
def test_chip_ring_allreduce_launch(ranks, width, lanes):
    program = _build_chip_allreduce([2 * ranks - 1, ranks * lanes], width, "ring")
    result = passes.lower_l2_tensor_collectives()(program)
    pipeline = _get_func(result, "chip_pipeline")
    assert pipeline is not None
    (call,) = _collect_calls(pipeline.body)
    assert call.op.name == "__builtin_allreduce_ring__sum__fp32"
    assert len(call.args) == 2
    if width == 1:
        assert "core_num" not in call.attrs
    else:
        assert call.attrs["core_num"].value == width
        assert call.attrs["sync_start"] is True


@pytest.mark.parametrize(("dtype", "op"), [(pl.FP16, pld.ReduceOp.Sum), (pl.FP32, pld.ReduceOp.Max)])
def test_chip_ring_allreduce_rejects_unsupported_variants(dtype, op):
    with pytest.raises(ValueError, match="supports only FP32 ReduceOp.Sum"):
        passes.lower_l2_tensor_collectives()(_build_chip_allreduce([3, 4], 2, "ring", dtype, op))


def test_chip_allreduce_respects_vector_capacity(ascend_backend):
    cores = backend.get_backend_instance(ascend_backend).get_core_count(ir.CoreType.VECTOR)
    passes.lower_l2_tensor_collectives()(_build_chip_allreduce([NR, cores], cores))
    with pytest.raises(ValueError, match="exceeds the backend AIV core count"):
        passes.lower_l2_tensor_collectives()(_build_chip_allreduce([NR, cores + 1], cores + 1))


@pytest.mark.parametrize(
    ("mode", "signal_shape"),
    [("mesh", [2]), ("mesh", [2, 4]), ("ring", [3, 12]), ("ring", [7, 1024])],
)
def test_dynamic_allreduce_uses_spmd_launch_attributes(mode, signal_shape):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            data: pl.InOut[pld.DistributedTensor[[SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[signal_shape, pl.INT32]],
            width: pl.Scalar[pl.INT16],
        ):
            data = pld.tensor.allreduce(data, signal, mode=mode, core_num=width)

    # The DSL spelling stays keyword-only, even though width is now an operand.
    ir.assert_structural_equal(Before, pl.parse_program(ir.python_print(Before)))
    after = passes.lower_l2_tensor_collectives()(Before)
    after = passes.legalize_spmd_launches()(after)
    pipeline = _get_func(after, "chip_pipeline")
    assert pipeline is not None
    (call,) = _collect_calls(pipeline.body)
    assert call.attrs["core_num"] is pipeline.params[2]
    assert call.attrs["sync_start"] is True
    assert set(call.attrs) == {"core_num", "sync_start"}
    assert list(call.args) == list(pipeline.params[:2])
    ir.assert_structural_equal(after, ir.deserialize(ir.serialize(after)))
    ir.assert_structural_equal(after, pl.parse_program(ir.python_print(after)))


def test_runtime_allreduce_width_is_chip_only():
    @pl.program
    class InCore:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[pld.DistributedTensor[[SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[2, 4], pl.INT32]],
            width: pl.Scalar[pl.INT16],
        ):
            data = pld.tensor.allreduce(data, signal, core_num=width)

    @pl.program
    class Host:
        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(
            self,
            data: pl.InOut[pld.DistributedTensor[[SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[2, 4], pl.INT32]],
            width: pl.Scalar[pl.INT16],
        ):
            data = pld.tensor.allreduce(data, signal, core_num=width)

    with pytest.raises(ValueError, match="InCore .*requires core_num=1"):
        passes.lower_composite_ops()(InCore)
    with pytest.raises(ValueError, match="HOST .*requires a static core_num"):
        passes.synthesize_allreduce_signals()(Host)


def test_chip_allreduce_requires_explicit_signal():
    @pl.program
    class ImplicitSignal:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(self, data: pl.InOut[pld.DistributedTensor[[SIZE], pl.FP32]]):
            data = pld.tensor.allreduce(data)

    with pytest.raises(ValueError, match="requires an explicit signal"):
        passes.lower_l2_tensor_collectives()(ImplicitSignal)


def test_chip_allreduce_reuses_kernel_across_launch_widths():
    @pl.program
    class Repeated:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            data: pl.InOut[pld.DistributedTensor[[SIZE], pl.FP16]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 4], pl.INT32]],
        ) -> pld.DistributedTensor[[SIZE], pl.FP16]:
            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Max, core_num=2)
            return pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Max, core_num=4)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV, level=pl.Level.AIV, role=pl.Role.SubWorker)
        def __builtin_allreduce__max__fp16(
            self,
            target: pl.InOut[pld.DistributedTensor[[SIZE], pl.FP16]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 4], pl.INT32]],
        ) -> tuple[pld.DistributedTensor[[SIZE], pl.FP16], pld.DistributedTensor[[NR, 4], pl.INT32]]:
            pl.func_attr(
                {
                    "builtin_template_dir": ":pypto.runtime.builtins.collectives.allreduce",
                    "builtin_template_vars": "dtype_cpp=half,reduce_inst=TMAX",
                    "require_contiguous_operands": True,
                }
            )
            return target, signal

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            data: pl.InOut[pld.DistributedTensor[[SIZE], pl.FP16]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 4], pl.INT32]],
        ) -> pld.DistributedTensor[[SIZE], pl.FP16]:
            first = self.__builtin_allreduce__max__fp16(
                data, signal, attrs={"core_num": pl.const(2, pl.INDEX), "sync_start": True}
            )
            data = first[0]
            next_signal = first[1]
            self.__builtin_allreduce__max__fp16(
                data, next_signal, attrs={"core_num": pl.const(4, pl.INDEX), "sync_start": True}
            )
            return data

    result = passes.lower_l2_tensor_collectives()(Repeated)
    ir.assert_structural_equal(result, Expected)
    ir.assert_structural_equal(result, passes.lower_l2_tensor_collectives()(result))
    ir.assert_structural_equal(result, ir.deserialize(ir.serialize(result)))


@pytest.mark.parametrize(
    ("view", "error"),
    [
        ("valid_shape=[1, 32], stride=[]", "partial valid_shape"),
        ("stride=[80, 1]", "not provably row-major"),
    ],
)
def test_chip_allreduce_rejects_non_dense_data(view, error):
    program = pl.parse_program(f"""
@pl.program
class InvalidView:
    @pl.function(type=pl.FunctionType.Orchestration)
    def chip_pipeline(
        self,
        data: pl.InOut[
            pld.DistributedTensor[[2, 64], pl.FP32, pl.TensorView({view}, layout=pl.TensorLayout.ND)]
        ],
        signal: pl.InOut[pld.DistributedTensor[[2, 4], pl.INT32]],
    ):
        data = pld.tensor.allreduce(data, signal, core_num=4)
""")
    with pytest.raises(ValueError, match=error):
        passes.lower_l2_tensor_collectives()(program)


def test_unsupported_collective_in_a_chip_body_is_named():
    """A collective this rail cannot lower is reported here, by name.

    The orchestration-reference verifier exempts this operator family (a
    managed collective is an operator, not a function reference, so the Program
    is not expected to define it) and answers nothing beyond that, so this pass
    is the only place that answers "may this collective appear in this body". An
    unsupported one must fail here rather than ride that exemption to codegen
    and surface as an unknown operator.
    """

    @pl.program
    class ChipReduceScatter:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
        ):
            pld.tensor.reduce_scatter(data, signal, op=pld.ReduceOp.Sum)

    with pytest.raises(ValueError, match=r"pld.tensor.reduce_scatter .*was not lowered"):
        passes.lower_l2_tensor_collectives()(ChipReduceScatter)


def test_nested_supported_collective_names_the_real_cause():
    """A supported collective nested in an expression must not look unsupported.

    This pass rewrites a collective only when it is a statement value. A nested
    one is legal IR -- the normal pipeline's FlattenCallExpr hoists calls before
    this pass -- so a standalone run has to name that precondition instead of
    reporting the operator as unsupported.
    """

    @pl.program
    class NestedCollective:
        @pl.function(type=pl.FunctionType.InCore)
        def consume_step(
            self,
            data: pld.DistributedTensor[[TOTAL, SIZE], pl.FP32],
            out: pl.Out[pl.Tensor[[TOTAL, SIZE], pl.FP32]],
        ) -> pl.Tensor[[TOTAL, SIZE], pl.FP32]:
            chunk = pl.load(data, [0, 0], [TOTAL, SIZE])
            out = pl.store(chunk, [0, 0], out)
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 4], pl.INT32]],
            counts: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            out: pl.Out[pl.Tensor[[TOTAL, SIZE], pl.FP32]],
        ) -> pl.Tensor[[TOTAL, SIZE], pl.FP32]:
            return self.consume_step(
                pld.tensor.all_to_all_v(stage, data, signal, counts, recv, core_num=2), out
            )

    with pytest.raises(ValueError, match="direct value of an AssignStmt"):
        passes.lower_l2_tensor_collectives()(NestedCollective)


def _build_exchange(nr: int, signal_stride: int, core_num):
    """One CHIP exchange over ``nr`` ranks with a ``[nr, signal_stride]`` signal."""
    total = nr * MAX_RECV

    @pl.program
    class Exchange:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            stage: pl.InOut[pld.DistributedTensor[[total, SIZE], pl.FP32]],
            data: pl.InOut[pld.DistributedTensor[[total, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, signal_stride], pl.INT32]],
            counts: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ):
            pld.tensor.all_to_all_v(stage, data, signal, counts, recv, core_num=core_num)

    return Exchange


def _kernel_call(program: ir.Program) -> ir.Call:
    """The single call to the synthesized builtin kernel in ``chip_pipeline``."""
    pipeline = _get_func(program, "chip_pipeline")
    assert pipeline is not None
    calls = [c for c in _collect_calls(pipeline.body) if c.op.name == _KERNEL_NAME]
    assert len(calls) == 1, [c.op.name for c in _collect_calls(pipeline.body)]
    return calls[0]


def test_single_block_request_attaches_no_launch_spec():
    """``core_num=1`` keeps the rail exactly as it was: no launch-spec attrs.

    ``B == 1`` needs no gang launch, and leaving the call untouched keeps the
    emitted orchestration byte-identical to what shipped before multi-AIV.
    """
    call = _kernel_call(passes.lower_l2_tensor_collectives()(_build_exchange(NR, 1, 1)))
    assert "core_num" not in call.attrs
    assert "sync_start" not in call.attrs


# RFC #2521 worked-example table, run through the *compiler's* fold. The HOST
# rail's entry has its own, independently-compiled copy of the formula (pinned
# in test_host_orch_distributed.py); asserting both against the same table is
# what keeps the two implementation sites from drifting. Each row is
# (P, requested L, admitted B).
_RFC_2521_BLOCK_TABLE = (
    (8, 1, 1),
    (8, 7, 7),
    (8, 8, 8),
    (8, 10, 8),
    (8, 15, 8),
    (8, 16, 16),
    (16, 7, 7),
    (16, 16, 16),
)


@pytest.mark.parametrize(("p", "requested", "blocks"), _RFC_2521_BLOCK_TABLE)
def test_launch_spec_carries_the_folded_block_count(p, requested, blocks):
    """The call asks the runtime for ``B = CalAllToAllVBlocks(P, L)``, never ``L``.

    ``(8, 10) -> 8`` is the row that distinguishes the two: the request is not a
    multiple of P, so the gang is rounded down to whole peers.
    """
    program = passes.lower_l2_tensor_collectives()(_build_exchange(p, max(blocks, 1), requested))
    call = _kernel_call(program)
    if blocks == 1:
        assert "core_num" not in call.attrs
        return
    core_num = call.attrs["core_num"]
    assert isinstance(core_num, ir.ConstInt), type(core_num).__name__
    assert core_num.value == blocks
    # The block-aware barrier needs every admitted block to start together; the
    # runtime rejects an over-capacity sync-start launch instead of part-starting it.
    assert call.attrs["sync_start"] is True


def test_launch_spec_does_not_change_the_kernel_abi():
    """Five operands + the CommCtx suffix, whatever ``core_num`` is.

    The launch spec rides the call's attrs, which are not parameters. Making
    ``core_num`` a kernel parameter once shifted the CommContext off the shared
    kernel's fixed ``args[5]`` and parked a block in ``ExchangeBarrier`` until
    the watchdog fired, so the signature must not depend on the request.
    """
    single = passes.lower_l2_tensor_collectives()(_build_exchange(4, 4, 1))
    multi = passes.lower_l2_tensor_collectives()(_build_exchange(4, 4, 4))
    expected = ["input", "send_counts", "target", "signal", "recv_counts"]
    for program in (single, multi):
        kernel = _get_func(program, _KERNEL_NAME)
        assert kernel is not None
        assert [p.name_hint for p in kernel.params] == expected
        assert len(_kernel_call(program).args) == len(expected)


def test_capacity_check_uses_the_folded_block_count_not_the_request():
    """``L=10, P=8, S=8`` is legal: ``B`` folds to 8, so a stride of 8 suffices.

    Comparing the stride against the raw request would reject this request even
    though only eight blocks launch.
    """
    call = _kernel_call(passes.lower_l2_tensor_collectives()(_build_exchange(8, 8, 10)))
    assert call.attrs["core_num"].value == 8


def test_signal_stride_below_the_launched_blocks_is_rejected():
    """``S < B`` is a defect, not something the kernel should silently clamp.

    Same condition, and the same wording, as the HOST rail's entry check.
    """
    with pytest.raises(
        ValueError, match=r"signal stride \(1\) is smaller than the admitted block count \(2\)"
    ):
        passes.lower_l2_tensor_collectives()(_build_exchange(2, 1, 2))


@pytest.mark.parametrize("requested", [2**31, 2**40])
def test_core_num_above_int32_is_rejected(requested):
    """A static request past ``INT32_MAX`` can never be honoured, so it is rejected up front.

    The launch width is a 32-bit count and the HOST entry bounds ``core_num`` to
    ``[1, INT32_MAX]`` the same way; folding it instead would overflow ``B``.
    """
    with pytest.raises(ValueError, match=r"core_num must be in \[1, 2147483647\]"):
        passes.lower_l2_tensor_collectives()(_build_exchange(NR, 1, requested))


def _build_dynamic_request(signal_stride: int = 4):
    """A CHIP pipeline whose ``core_num`` is a runtime scalar, not a literal."""

    @pl.program
    class DynamicRequest:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, signal_stride], pl.INT32]],
            counts: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            n: pl.Scalar[pl.INDEX],
        ) -> pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]:
            return pld.tensor.all_to_all_v(stage, data, signal, counts, recv, core_num=n)

    return DynamicRequest


def test_dynamic_core_num_lowers_to_an_emitted_launch_width():
    """A runtime ``core_num`` is admitted and its width becomes IR, not a fold.

    This rail rejected a runtime ``core_num`` until RFC #2521 O2: the width has
    to be computed somewhere, and the compiler cannot do it when ``L`` is only
    known at run time. The replacement is orchestration arithmetic over the
    signal's static ``NR``, so the attr carries an expression rather than a
    ``ConstInt``.
    """
    after = passes.lower_l2_tensor_collectives()(_build_dynamic_request())
    call = _kernel_call(after)
    width = call.attrs["core_num"]
    assert not isinstance(width, ir.ConstInt), width
    # The width is the ``a2av_blocks_`` prelude Var, attached as computed. No
    # positivity clamp: LegalizeSpmdLaunches owns the non-positive case.
    assert isinstance(width, ir.Var), width
    assert call.attrs["sync_start"] is True


def test_dynamic_core_num_uses_the_static_rank_count():
    """``P`` is the signal's static ``NR``, never a host CommCtx dereference.

    Route B (RFC #2521 O2): the width arithmetic still emits a prelude, but it
    is over the static ``NR`` the signal shape already carries. A CHIP
    orchestration receives the per-rank *device* CommCtx pointer, so a
    ``pld.system.nranks`` read here would fault on real hardware.
    """
    after = passes.lower_l2_tensor_collectives()(_build_dynamic_request())
    pipeline = _get_func(after, "chip_pipeline")
    assert pipeline is not None
    names = _callee_names(pipeline)
    assert "pld.system.get_comm_ctx" not in names, names
    assert "pld.system.nranks" not in names, names
    # The prelude is still emitted: the launch width is a bound arithmetic Var.
    call = _kernel_call(after)
    width = call.attrs["core_num"]
    assert isinstance(width, ir.Var), width
    assert width.name_hint.startswith("a2av_blocks_"), width.name_hint


def _build_call_valued_width():
    """A CHIP pipeline whose ``core_num`` is a scalar *call*, not a Var."""

    @pl.program
    class CallWidth:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 4], pl.INT32]],
            counts: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]:
            return pld.tensor.all_to_all_v(
                stage, data, signal, counts, recv, core_num=pl.system.available_aiv_count()
            )

    return CallWidth


def test_call_valued_core_num_is_bound_once():
    """A call-valued request is bound before it is expanded into ``B``.

    Splicing the call into the remainder, comparison and subtraction would
    nest a Call under arithmetic (rejected by ``LegalizeSpmdLaunches``'s
    ``NoNestedCalls`` prerequisite) and ``FlattenCallExpr`` would evaluate the
    call three times instead.
    """
    after = passes.lower_l2_tensor_collectives()(_build_call_valued_width())
    pipeline = _get_func(after, "chip_pipeline")
    assert pipeline is not None
    calls = [c.op.name for c in _collect_calls(pipeline.body)]
    assert calls.count(_AVAILABLE_AIV_COUNT) == 1, calls
    width = _kernel_call(after).attrs["core_num"]
    assert isinstance(width, ir.Var), width
    # The bound prelude leaves no Call nested under the width arithmetic.
    passes.legalize_spmd_launches()(after)


def _build_compound_call_valued_width():
    """A CHIP pipeline whose ``core_num`` is arithmetic over a scalar call."""

    @pl.program
    class CompoundCallWidth:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 4], pl.INT32]],
            counts: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            n: pl.Scalar[pl.INDEX],
        ) -> pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]:
            return pld.tensor.all_to_all_v(
                stage,
                data,
                signal,
                counts,
                recv,
                core_num=n + pl.system.available_aiv_count(),
            )

    return CompoundCallWidth


def test_compound_call_valued_core_num_hoists_the_call():
    """``core_num = n + call()`` must bind the call out of the arithmetic.

    Binding the whole ``Add`` would leave the Call nested in the assignment RHS:
    ``LegalizeSpmdLaunches``'s ``NoNestedCalls`` prerequisite rejects it and
    expression codegen cannot render it. Every Call subexpression is hoisted
    first, in source order, and evaluated exactly once.
    """
    after = passes.lower_l2_tensor_collectives()(_build_compound_call_valued_width())
    pipeline = _get_func(after, "chip_pipeline")
    assert pipeline is not None
    calls = [c.op.name for c in _collect_calls(pipeline.body)]
    assert calls.count(_AVAILABLE_AIV_COUNT) == 1, calls
    width = _kernel_call(after).attrs["core_num"]
    assert isinstance(width, ir.Var), width
    assert width.name_hint.startswith("a2av_blocks_"), width.name_hint

    _assert_no_nested_call_like(pipeline.body)
    # End-to-end gate: the launch legalizer requires NoNestedCalls.
    passes.legalize_spmd_launches()(after)


def test_dynamic_shape_param_keeps_its_identity_when_lifted():
    """Hoisting must not rewrite a Var type that carries a ``tensor.dim`` call.

    The lifted ``y`` param's type shape contains ``tensor.dim(x, 0)``. A naive
    mutator rewrites that type and returns a fresh Var, so the lifted assignment
    reads an undefined ``y_N`` instead of the param.
    """
    base = _build_dynamic_request()
    pipeline = _get_func(base, "chip_pipeline")
    assert pipeline is not None
    span = ir.Span.unknown()
    x = ir.Var("x", ir.TensorType([TOTAL, SIZE], DataType.FP32), span)
    dim = ir.create_op_call("tensor.dim", [x, ir.ConstInt(0, DataType.INDEX, span)], {}, span)
    flat_type = ir.TensorType([dim, ir.ConstInt(SIZE, DataType.INDEX, span)], DataType.FP32)
    y = ir.Var("y", flat_type, span)
    ret = pipeline.body
    assert isinstance(ret, ir.ReturnStmt)
    collective = ret.value[0]
    body = ir.ReturnStmt([y, collective], span)
    rewritten = ir.Function(
        pipeline.name,
        list(
            zip(
                [*pipeline.params, x, y],
                [*pipeline.param_directions, ir.ParamDirection.In, ir.ParamDirection.In],
            )
        ),
        [flat_type, collective.type],
        body,
        pipeline.span,
        type=ir.FunctionType.Orchestration,
    )
    before = ir.Program([rewritten], base.name, base.span)

    after = passes.lower_l2_tensor_collectives()(before)
    result = _get_func(after, "chip_pipeline")
    assert result is not None

    assigned = []

    class _Assigns(ir.IRVisitor):
        def visit_assign_stmt(self, op: ir.AssignStmt) -> None:
            assigned.append(op)
            super().visit_assign_stmt(op)

    _Assigns().visit_stmt(result.body)
    # The lifted copy must use the original `y` param, not a fresh `y_N` whose
    # defining assignment does not exist.
    assert any(isinstance(op.value, ir.Var) and op.value.name_hint == "y" for op in assigned), [
        (op.var.name_hint, type(op.value).__name__) for op in assigned
    ]
    assert not any(op.var.name_hint.startswith("y_") for op in assigned), assigned


def test_literal_core_num_needs_no_runtime_prelude():
    """A literal request folds ``B`` at compile time and emits no rank read.

    Keeping the static path free of the prelude is what keeps its generated
    orchestration byte-identical to the pre-O2 output.
    """
    after = passes.lower_l2_tensor_collectives()(_build_exchange(NR, 8, 8))
    call = _kernel_call(after)
    assert isinstance(call.attrs["core_num"], ir.ConstInt), call.attrs
    pipeline = _get_func(after, "chip_pipeline")
    assert pipeline is not None
    names = _callee_names(pipeline)
    assert "pld.system.get_comm_ctx" not in names, names
    assert "pld.system.nranks" not in names, names


def test_two_returned_collectives_keep_their_source_order():
    """A runtime width must not hoist its dispatch ahead of an earlier one.

    One runtime ``core_num`` forces its dispatch into the prelude. If a literal
    dispatch returned alongside it were left inline, the runtime one would be
    submitted first — reversing the order the author wrote and the task edges
    derived from it. Both are lifted, in source order.
    """

    @pl.program
    class TwoCollectives:
        @pl.function(type=pl.FunctionType.Orchestration)
        # Two dispatches x the collective's five-operand ABI. The windows cannot
        # be shared: InOutUseDiscipline rejects a second call reading the
        # pre-call variable, so the count is fixed by the op, not by the test.
        def chip_pipeline(  # noqa: PLR0913
            self,
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 4], pl.INT32]],
            counts: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            stage2: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            data2: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal2: pl.InOut[pld.DistributedTensor[[NR, 4], pl.INT32]],
            counts2: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv2: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            n: pl.Scalar[pl.INDEX],
        ) -> tuple[
            pld.DistributedTensor[[TOTAL, SIZE], pl.FP32],
            pld.DistributedTensor[[TOTAL, SIZE], pl.FP32],
        ]:
            # Returned inline, not bound first: binding them would route through
            # the AssignStmt visitor and leave this branch untested.
            # Literal first, runtime second — the order under test.
            return (
                pld.tensor.all_to_all_v(stage, data, signal, counts, recv, core_num=2),
                pld.tensor.all_to_all_v(stage2, data2, signal2, counts2, recv2, core_num=n),
            )

    after = passes.lower_l2_tensor_collectives()(TwoCollectives)
    pipeline = _get_func(after, "chip_pipeline")
    assert pipeline is not None
    calls = [c for c in _collect_calls(pipeline.body) if c.op.name == _KERNEL_NAME]
    assert len(calls) == 2, [c.op.name for c in _collect_calls(pipeline.body)]
    # The literal dispatch was written first and must submit first; the runtime
    # one follows it, with its width prelude attached immediately before it.
    assert isinstance(calls[0].attrs["core_num"], ir.ConstInt), calls[0].attrs
    assert isinstance(calls[1].attrs["core_num"], ir.Var), calls[1].attrs
    assert calls[1].attrs["core_num"].name_hint.startswith("a2av_blocks_")


@pytest.mark.parametrize("runtime_width", [False, True])
@pytest.mark.parametrize("use_submit", [False, True])
def test_ordinary_return_call_keeps_its_order_before_a_collective(runtime_width, use_submit):
    """A read written before an exchange must still read the original data.

    Return the calls inline so the pass sees the unflattened ReturnStmt that
    used to hoist only the collective. The literal case pins the path that
    needs no prelude and must keep both calls inline.
    """

    @pl.program
    class ReadThenExchange:
        @pl.function(type=pl.FunctionType.InCore)
        def consume_step(
            self,
            data: pld.DistributedTensor[[TOTAL, SIZE], pl.FP32],
            out: pl.Out[pl.Tensor[[TOTAL, SIZE], pl.FP32]],
        ) -> pl.Tensor[[TOTAL, SIZE], pl.FP32]:
            chunk = pl.load(data, [0, 0], [TOTAL, SIZE])
            out = pl.store(chunk, [0, 0], out)
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            out: pl.Out[pl.Tensor[[TOTAL, SIZE], pl.FP32]],
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 4], pl.INT32]],
            counts: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            n: pl.Scalar[pl.INDEX],
        ) -> tuple[pl.Tensor[[TOTAL, SIZE], pl.FP32], pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]]:
            return (
                self.consume_step(data, out),
                pld.tensor.all_to_all_v(stage, data, signal, counts, recv, core_num=n),
            )

    before = ReadThenExchange
    if not runtime_width:

        class LiteralWidth(ir.IRMutator):
            def visit_call(self, op):
                if op.op.name != _ALL_TO_ALL_V:
                    return super().visit_call(op)
                return ir.Call(
                    op.op,
                    [*list(op.args)[:5], ir.ConstInt(2, pl.INDEX, op.span)],
                    kwargs=op.kwargs,
                    attrs=op.attrs,
                    type=op.type,
                    span=op.span,
                )

        before = LiteralWidth().visit_program(before)
    if use_submit:
        # Submit has a distinct IR kind and a trailing TaskId in its result.
        # Build that unflattened return directly: the DSL normally binds the
        # submit's tuple before returning its elements, hiding this edge case.
        pipeline = _get_func(before, "chip_pipeline")
        assert pipeline is not None
        returned = pipeline.body
        assert isinstance(returned, ir.ReturnStmt)
        call, collective = returned.value
        assert isinstance(call, ir.Call)
        submit_type = ir.TupleType([call.type, ir.ScalarType(pl.TASK_ID)])
        submit = ir.Submit(call.op, list(call.args), [], submit_type, call.span)
        body = ir.RuntimeScopeStmt(
            manual=True, body=ir.ReturnStmt([submit, collective], returned.span), span=returned.span
        )
        rewritten = ir.Function(
            pipeline.name,
            list(zip(pipeline.params, pipeline.param_directions)),
            [submit_type, collective.type],
            body,
            pipeline.span,
            type=ir.FunctionType.Orchestration,
        )
        consumer = _get_func(before, "consume_step")
        assert consumer is not None
        before = ir.Program([consumer, rewritten], before.name, before.span)

    if use_submit:
        # An inline returned Submit is valid IR, but the text parser requires
        # submit tuple unpacking. Keep property verification and use the binary
        # roundtrip for this direct-IR case, including the unchanged literal path.
        with passes.PassContext([passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)]):
            after = passes.lower_l2_tensor_collectives()(before)
        ir.assert_structural_equal(after, ir.deserialize(ir.serialize(after)))
    else:
        after = passes.lower_l2_tensor_collectives()(before)
    pipeline = _get_func(after, "chip_pipeline")
    assert pipeline is not None
    names = []

    class CallLikeCollector(ir.IRVisitor):
        def visit_call(self, op):
            names.append(op.op.name)

        def visit_submit(self, op):
            names.append(op.op.name)

    CallLikeCollector().visit_stmt(pipeline.body)
    assert names.index("consume_step") < names.index(_KERNEL_NAME), names
    if runtime_width:
        assert names.count(_KERNEL_NAME) == 1, names
    else:
        assert names == ["consume_step", _KERNEL_NAME], names


def test_tuple_projected_call_is_lifted_before_a_runtime_collective():
    """A call nested in a returned expression is lifted too.

    ``return self.consume_pair(...)[0], all_to_all_v(..., core_num=n)`` has a
    ``TupleGetItemExpr`` on the first value, not a direct ``Call``. If that
    value stayed inline while the collective was lifted, the consumer would run
    after the exchange it was written before.
    """

    @pl.program
    class ProjectedCall:
        @pl.function(type=pl.FunctionType.InCore)
        def consume_pair(
            self,
            data: pld.DistributedTensor[[TOTAL, SIZE], pl.FP32],
            out: pl.Out[pl.Tensor[[TOTAL, SIZE], pl.FP32]],
        ) -> tuple[pl.Tensor[[TOTAL, SIZE], pl.FP32], pl.Tensor[[TOTAL, SIZE], pl.FP32]]:
            chunk = pl.load(data, [0, 0], [TOTAL, SIZE])
            out = pl.store(chunk, [0, 0], out)
            return out, out

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            out: pl.Out[pl.Tensor[[TOTAL, SIZE], pl.FP32]],
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 4], pl.INT32]],
            counts: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            n: pl.Scalar[pl.INDEX],
        ) -> tuple[pl.Tensor[[TOTAL, SIZE], pl.FP32], pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]]:
            return (
                self.consume_pair(data, out)[0],
                pld.tensor.all_to_all_v(stage, data, signal, counts, recv, core_num=n),
            )

    after = passes.lower_l2_tensor_collectives()(ProjectedCall)
    pipeline = _get_func(after, "chip_pipeline")
    assert pipeline is not None
    names = _callee_names(pipeline)
    assert names.index("consume_pair") < names.index(_KERNEL_NAME), names
    body = pipeline.body
    assert isinstance(body, ir.SeqStmts), body
    returned = body.stmts[-1]
    assert isinstance(returned, ir.ReturnStmt), returned
    assert all(isinstance(value, ir.Var) for value in returned.value), returned.value
    # The lifted projection must not leave a Call under the TupleGetItemExpr;
    # the launch legalizer requires NoNestedCalls.
    passes.legalize_spmd_launches()(after)


def test_nested_call_under_a_lifted_direct_call_is_hoisted_too():
    """A direct-Call return value's OWN argument may itself be a call.

    ``return self.outer(self.inner(...)), all_to_all_v(..., core_num=n)`` has a
    direct ``Call`` as its first returned value, so the lift logic must not
    skip it outright (that would double-bind it) -- but ``inner`` is nested
    inside ``outer``'s own argument and still needs hoisting on its own.
    Leaving it inline would carry a Call under the generated AssignStmt's RHS,
    which ``LegalizeSpmdLaunches``'s ``NoNestedCalls`` prerequisite rejects.
    """

    @pl.program
    class NestedDirectCall:
        @pl.function(type=pl.FunctionType.InCore)
        def inner_step(
            self,
            data: pld.DistributedTensor[[TOTAL, SIZE], pl.FP32],
            tmp: pl.Out[pl.Tensor[[TOTAL, SIZE], pl.FP32]],
        ) -> pl.Tensor[[TOTAL, SIZE], pl.FP32]:
            chunk = pl.load(data, [0, 0], [TOTAL, SIZE])
            tmp = pl.store(chunk, [0, 0], tmp)
            return tmp

        @pl.function(type=pl.FunctionType.InCore)
        def outer_step(
            self,
            x: pl.Tensor[[TOTAL, SIZE], pl.FP32],
            out: pl.Out[pl.Tensor[[TOTAL, SIZE], pl.FP32]],
        ) -> pl.Tensor[[TOTAL, SIZE], pl.FP32]:
            chunk = pl.load(x, [0, 0], [TOTAL, SIZE])
            out = pl.store(chunk, [0, 0], out)
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            out: pl.Out[pl.Tensor[[TOTAL, SIZE], pl.FP32]],
            tmp: pl.Out[pl.Tensor[[TOTAL, SIZE], pl.FP32]],
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 4], pl.INT32]],
            counts: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            n: pl.Scalar[pl.INDEX],
        ) -> tuple[pl.Tensor[[TOTAL, SIZE], pl.FP32], pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]]:
            # Written inline, not pre-bound: the first value is a direct Call
            # (outer_step) whose own argument is another direct Call
            # (inner_step) -- the unflattened shape the lift logic must handle.
            return (
                self.outer_step(self.inner_step(data, tmp), out),
                pld.tensor.all_to_all_v(stage, data, signal, counts, recv, core_num=n),
            )

    after = passes.lower_l2_tensor_collectives()(NestedDirectCall)
    pipeline = _get_func(after, "chip_pipeline")
    assert pipeline is not None
    names = _callee_names(pipeline)
    # Source order preserved: both ordinary calls run before the exchange.
    assert names.index("inner_step") < names.index("outer_step") < names.index(_KERNEL_NAME), names
    _assert_no_nested_call_like(pipeline.body)
    # End-to-end gate: the launch legalizer requires NoNestedCalls.
    passes.legalize_spmd_launches()(after)


def test_call_like_collective_operand_is_hoisted_before_the_width_prelude():
    """A collective operand that is itself a call must be hoisted too.

    ``all_to_all_v(self.make_input(...), ..., core_num=n)`` with a runtime
    width emits an arithmetic prelude for ``core_num`` -- but the ``input``
    operand is ALSO, independently, a direct call that was left untouched by
    that prelude logic. Leaving it inline carries a Call under the kernel
    call's own argument list, which ``LegalizeSpmdLaunches``'s
    ``NoNestedCalls`` prerequisite rejects.
    """

    @pl.program
    class CallLikeOperand:
        @pl.function(type=pl.FunctionType.InCore)
        def stage_step(
            self,
            inp: pl.Tensor[[TOTAL, SIZE], pl.FP32],
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
        ) -> pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]:
            for row in pl.range(TOTAL):
                chunk = pl.load(inp, [row, 0], [1, SIZE])
                stage = pl.store(chunk, [row, 0], stage)
            return stage

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            inp: pl.Tensor[[TOTAL, SIZE], pl.FP32],
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 4], pl.INT32]],
            counts: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            n: pl.Scalar[pl.INDEX],
        ) -> pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]:
            # The ``input`` operand is written inline as a direct call, not
            # pre-bound to a Var -- the unflattened shape the operand-hoist
            # logic in LowerCollective must handle, alongside the runtime
            # ``core_num`` width prelude.
            return pld.tensor.all_to_all_v(
                self.stage_step(inp, stage), data, signal, counts, recv, core_num=n
            )

    after = passes.lower_l2_tensor_collectives()(CallLikeOperand)
    pipeline = _get_func(after, "chip_pipeline")
    assert pipeline is not None
    names = _callee_names(pipeline)
    # The operand's own producer must run before the kernel it feeds.
    assert names.index("stage_step") < names.index(_KERNEL_NAME), names
    _assert_no_nested_call_like(pipeline.body)
    kernel_args = list(_kernel_call(after).args)
    assert isinstance(kernel_args[0], ir.Var), kernel_args[0]
    # End-to-end gate: the launch legalizer requires NoNestedCalls.
    passes.legalize_spmd_launches()(after)


def test_submit_predicate_is_preserved_when_hoisting_a_collective_operand():
    """A Submit's dispatch predicate must not be hoisted like an operand.

    ``predicate_`` is a declarative field the scheduler reads at dispatch
    time, not an SSA operand to extract eagerly. The inherited Submit mutator
    also remaps it, so hoisting a Submit nested in a collective operand would
    otherwise extract its own ``tensor.read`` guard into a prefix assignment,
    turning a deferred read into an eager one and changing the predicate's
    structure -- ``EmitPredicateHint`` requires the original expression shape.

    The DSL always destructures a submit's result into vars (``out, tid =
    pl.spmd_submit(...)``), so it cannot write the unflattened shape directly.
    Parse a normal, flattened program and manually inline the submit's 0th
    projection back into the collective operand -- the shape a caller
    invoking this pass directly on hand-built IR could still produce.
    """

    @pl.program
    class PredicatedSubmitOperand:
        @pl.function(type=pl.FunctionType.InCore)
        def stage_step(
            self,
            inp: pl.Tensor[[TOTAL, SIZE], pl.FP32],
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
        ) -> pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]:
            for row in pl.range(TOTAL):
                chunk = pl.load(inp, [row, 0], [1, SIZE])
                stage = pl.store(chunk, [row, 0], stage)
            return stage

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            inp: pl.Tensor[[TOTAL, SIZE], pl.FP32],
            rc: pl.Tensor[[1, 1], pl.INT32],
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 4], pl.INT32]],
            counts: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            n: pl.Scalar[pl.INDEX],
        ) -> pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]:
            with pl.manual_scope():
                staged, tid = pl.spmd_submit(
                    self.stage_step, inp, stage, core_num=1, predicate=(rc[0, 0] > 0)
                )
            return pld.tensor.all_to_all_v(staged, data, signal, counts, recv, core_num=n)

    before = PredicatedSubmitOperand
    pipeline = _get_func(before, "chip_pipeline")
    assert pipeline is not None

    submits: list[ir.Submit] = []

    class _SubmitCollector(ir.IRVisitor):
        def visit_submit(self, op: ir.Submit) -> None:
            submits.append(op)
            super().visit_submit(op)

    _SubmitCollector().visit_stmt(pipeline.body)
    assert len(submits) == 1, submits
    submit = submits[0]
    assert submit.predicate is not None, submit
    original_predicate = submit.predicate

    returns: list[ir.ReturnStmt] = []

    class _ReturnCollector(ir.IRVisitor):
        def visit_return_stmt(self, op: ir.ReturnStmt) -> None:
            returns.append(op)

    _ReturnCollector().visit_stmt(pipeline.body)
    assert len(returns) == 1, returns
    collective = returns[0].value[0]
    assert isinstance(collective, ir.Call), collective

    # Inline the submit's 0th projection directly as the collective's first
    # operand, dropping the manual-scope assignment -- an unflattened return
    # with the Submit itself (predicate intact) nested in a collective operand.
    projected = ir.TupleGetItemExpr(submit, 0, submit.span)
    new_args = [projected, *list(collective.args)[1:]]
    new_collective = ir.Call(
        collective.op,
        new_args,
        kwargs=collective.kwargs,
        attrs=collective.attrs,
        type=collective.type,
        span=collective.span,
    )
    new_body = ir.ReturnStmt([new_collective], returns[0].span)
    rewritten = ir.Function(
        pipeline.name,
        list(zip(pipeline.params, pipeline.param_directions)),
        pipeline.return_types,
        new_body,
        pipeline.span,
        type=ir.FunctionType.Orchestration,
    )
    stage_fn = _get_func(before, "stage_step")
    assert stage_fn is not None
    before = ir.Program([stage_fn, rewritten], before.name, before.span)

    after = passes.lower_l2_tensor_collectives()(before)
    pipeline = _get_func(after, "chip_pipeline")
    assert pipeline is not None
    submits_after: list[ir.Submit] = []

    class _SubmitCollectorAfter(ir.IRVisitor):
        def visit_submit(self, op: ir.Submit) -> None:
            submits_after.append(op)
            super().visit_submit(op)

    _SubmitCollectorAfter().visit_stmt(pipeline.body)
    assert len(submits_after) == 1, submits_after
    assert submits_after[0].predicate is not None, submits_after[0]
    # Structurally unchanged -- hoisting must not have replaced any Call
    # inside the predicate (e.g. its tensor.read) with a bound Var.
    ir.assert_structural_equal(submits_after[0].predicate, original_predicate)
    # End-to-end gate: the launch legalizer's NoNestedCalls check deliberately
    # does not consult predicate_ (it is declarative, not an operand), so this
    # must still succeed with the predicate's own Call intact.
    passes.legalize_spmd_launches()(after)


def _build_indexed_runtime_return():
    @pl.program
    class IndexedRuntime:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            inp: pl.Tensor[[13, SIZE], pl.FP32],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 4], pl.INT32]],
            counts: pld.DistributedTensor[[NR, 1], pl.INT32],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            index: pl.Tensor[[NR, MAX_RECV], pl.INT32],
            n: pl.Scalar[pl.INDEX],
        ) -> pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]:
            return pld.tensor.indexed_all_to_all_v(inp, data, signal, counts, recv, index, core_num=n)

    return IndexedRuntime


def test_runtime_indexed_return_is_lifted_for_the_launch_legalizer():
    """An indexed runtime width needs an assignment, not just a prelude.

    The indexed variant's width is the request itself, so no arithmetic prelude
    is emitted. It still has to leave the ``ReturnStmt``: ``LegalizeSpmdLaunches``
    can only wrap an assignment in ``if (B > 0)``.
    """
    after = passes.lower_l2_tensor_collectives()(_build_indexed_runtime_return())
    pipeline = _get_func(after, "chip_pipeline")
    assert pipeline is not None
    body = pipeline.body
    assert isinstance(body, ir.SeqStmts), body
    returned = body.stmts[-1]
    assert isinstance(returned, ir.ReturnStmt), returned
    assert isinstance(returned.value[0], ir.Var), returned.value[0]

    legalized = passes.legalize_spmd_launches()(after)
    pipeline = _get_func(legalized, "chip_pipeline")
    assert pipeline is not None
    assert isinstance(pipeline.body, ir.SeqStmts), pipeline.body
    guarded = [stmt for stmt in pipeline.body.stmts if isinstance(stmt, ir.IfStmt)]
    assert guarded, pipeline.body


def test_collective_in_a_manual_scope_still_lowers():
    """A ``pl.manual_scope`` body is not a blind spot for this pass.

    ``pass-submit-awareness.md``: a pass that matches only ``Call`` silently
    skips manual-scope bodies, where ``Submit`` appears. That does not apply
    here — ``Submit`` carries a *function* callee while a managed collective is
    an op, so the collective stays a ``Call`` inside the scope — but the rule
    is easy to violate later, so pin the behaviour rather than the reasoning.
    """

    @pl.program
    class InManualScope:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 4], pl.INT32]],
            counts: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            n: pl.Scalar[pl.INDEX],
        ) -> pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]:
            with pl.manual_scope():
                pld.tensor.all_to_all_v(stage, data, signal, counts, recv, core_num=n)
            # Return the writeback param directly (ReturnParamsExplicit); the
            # collective still writes it inside the manual scope.
            return data

    after = passes.lower_l2_tensor_collectives()(InManualScope)
    pipeline = _get_func(after, "chip_pipeline")
    assert pipeline is not None
    names = _callee_names(pipeline)
    assert _KERNEL_NAME in names, names
    assert _ALL_TO_ALL_V not in names, names


def test_dynamic_core_num_keeps_the_kernel_abi():
    """A runtime width changes the launch spec, never the operand list.

    RFC #2521 frozen item #11: the kernel consumes ``block_num`` and must not
    recompute it, so the five-operand + CommCtx-suffix ABI is what the width
    must not disturb.
    """
    after = passes.lower_l2_tensor_collectives()(_build_dynamic_request())
    call = _kernel_call(after)
    assert len(call.args) == 5, [str(a) for a in call.args]


def test_forwarded_tuple_return_keeps_its_arity():
    """Canonicalizing returns must not pair a position map with a tuple value.

    ``ReturnedParamIndices`` expands one forwarded tuple value
    (``res = self.inner(...); return res``) into one entry per declared return
    position. ``NormalizeReturnOrder`` leaves this shape alone when a position
    is not a tensor param (here a scalar), so it reaches this pass with one
    value and a two-entry map. Pairing ``returned[0]`` with ``values[0]``
    replaced the whole tuple with the scalar param and dropped the tensor
    return -- corrupting the declared arity.
    """

    @pl.program
    class ForwardedTuple:
        # An orchestration callee: a device kernel cannot return a scalar
        # (NoScalarKernelReturn), and the forwarded map needs a scalar slot.
        @pl.function(type=pl.FunctionType.Orchestration)
        def inner(
            self,
            n: pl.Scalar[pl.INDEX],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
        ) -> tuple[pl.Scalar[pl.INDEX], pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]]:
            return n, data

        @pl.function(type=pl.FunctionType.Orchestration)
        def forwarded(
            self,
            n: pl.Scalar[pl.INDEX],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
        ) -> tuple[pl.Scalar[pl.INDEX], pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]]:
            res = self.inner(n, data)
            return res

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 4], pl.INT32]],
            counts: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            n: pl.Scalar[pl.INDEX],
        ):
            pld.tensor.all_to_all_v(stage, data, signal, counts, recv, core_num=n)

    # The pipeline runs NormalizeReturnOrder before this pass; it leaves this
    # shape unchanged because slot 0 is a scalar, which is what put the
    # one-value/two-position mismatch in front of the canonicalizer.
    normalized = passes.normalize_return_order()(ForwardedTuple)
    after = passes.lower_l2_tensor_collectives()(normalized)

    forwarded = _get_func(after, "forwarded")
    assert forwarded is not None
    assert len(forwarded.return_types) == 2, forwarded.return_types
    returns: list[ir.ReturnStmt] = []

    class _Returns(ir.IRVisitor):
        def visit_return_stmt(self, op: ir.ReturnStmt) -> None:
            returns.append(op)

    _Returns().visit_stmt(forwarded.body)
    assert len(returns) == 1, returns
    # The forwarded tuple stays one value; it must not collapse to one param.
    assert len(returns[0].value) == 1, returns[0].value
    assert isinstance(returns[0].value[0], ir.Var), returns[0].value
    assert returns[0].value[0].name_hint == "res", returns[0].value


def test_scalar_return_alias_is_not_canonicalized():
    """A scalar return alias must not be rewritten to the scalar param.

    ``NormalizeReturnOrder`` skips non-tensor params so codegen does not treat
    an ``int64_t`` return as a tensor writeback (issue #1580). The same guard
    applies here: this pass canonicalizes returns in every CHIP orchestration
    once any collective is lowered, and it must not rewrite a scalar alias.
    """

    @pl.program
    class ScalarAlias:
        @pl.function(type=pl.FunctionType.Orchestration)
        def scalar_alias(self, n: pl.Scalar[pl.INDEX]) -> pl.Scalar[pl.INDEX]:
            m: pl.Scalar[pl.INDEX] = n
            return m

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 4], pl.INT32]],
            counts: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            n: pl.Scalar[pl.INDEX],
        ) -> pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]:
            return pld.tensor.all_to_all_v(stage, data, signal, counts, recv, core_num=n)

    after = passes.lower_l2_tensor_collectives()(ScalarAlias)
    func = _get_func(after, "scalar_alias")
    assert func is not None
    returns: list[ir.ReturnStmt] = []

    class _Returns(ir.IRVisitor):
        def visit_return_stmt(self, op: ir.ReturnStmt) -> None:
            returns.append(op)

    _Returns().visit_stmt(func.body)
    assert len(returns) == 1, returns
    assert len(returns[0].value) == 1, returns[0].value
    assert isinstance(returns[0].value[0], ir.Var), returns[0].value
    assert returns[0].value[0].name_hint == "m", returns[0].value


def test_int8_synthesizes_int8_variant():
    """INT8 is the RFC #2521 A1 canonical payload and must share the CHIP rail."""

    @pl.program
    class Int8Exchange:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.INT8]],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.INT8]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            counts: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
        ):
            pld.tensor.all_to_all_v(stage, data, signal, counts, recv)

    result = passes.lower_l2_tensor_collectives()(Int8Exchange)
    kernel = _get_func(result, "__builtin_all_to_all_v__int8")
    assert kernel is not None
    attrs = dict(kernel.attrs)
    template_vars = dict(item.split("=", 1) for item in attrs["builtin_template_vars"].split(","))
    assert template_vars == {"dtype_cpp": "int8_t"}


def _build_indexed_program(*, incore=False, cores=NR):
    @pl.program
    class Indexed:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            inp: pl.Tensor[[13, SIZE], pl.FP32],
            counts: pld.DistributedTensor[[NR, 1], pl.INT32],
            index: pl.Tensor[[NR, MAX_RECV], pl.INT32],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, cores], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]:
            return pld.tensor.indexed_all_to_all_v(inp, data, signal, counts, recv, index, core_num=cores)

    if incore:
        return pl.parse_program(
            ir.python_print(Indexed, format=False).replace(
                "type=pl.FunctionType.Orchestration, level=pl.Level.CHIP, role=pl.Role.Orchestrator",
                "type=pl.FunctionType.InCore",
            )
        )
    return Indexed


def test_indexed_collective_l2_abi_and_dependency_directions():
    result = passes.lower_l2_tensor_collectives()(_build_indexed_program())
    name = "__builtin_indexed_all_to_all_v__fp32"
    kernel = _get_func(result, name)
    assert kernel is not None
    assert [p.name_hint for p in kernel.params] == [
        "input",
        "send_counts",
        "index",
        "target",
        "signal",
        "recv_counts",
    ]
    assert kernel.param_directions == [ir.ParamDirection.In] * 3 + [ir.ParamDirection.InOut] * 3
    assert isinstance(kernel.params[0].type, ir.TensorType)
    _check_kernel_abi(kernel)
    assert isinstance(kernel.params[2].type, ir.TensorType)
    assert kernel.attrs["builtin_template_dir"] == (
        ":pypto.runtime.builtins.collectives.indexed_all_to_all_v"
    )
    main = _get_func(result, "main")
    assert main is not None
    calls = [c for c in _collect_calls(main.body) if c.op.name == name]
    assert len(calls) == 1
    arg_names = []
    for arg in calls[0].args:
        assert isinstance(arg, ir.Var)
        arg_names.append(arg.name_hint)
    assert arg_names == [
        "inp",
        "counts",
        "index",
        "data",
        "signal",
        "recv",
    ]
    # The public API must also survive printer/parser roundtrip before lowering.
    before = _build_indexed_program()
    reparsed = pl.parse_program(ir.python_print(before, format=False))
    ir.assert_structural_equal(before, reparsed)


def test_indexed_collective_rejects_incore_lowering():
    with pytest.raises(ValueError, match="InCore is unsupported"):
        passes.lower_composite_ops()(_build_indexed_program(incore=True))


def test_indexed_collective_lowers_local_receive_counts():
    source = ir.python_print(_build_indexed_program(), format=False)
    source = source.replace("recv: pl.InOut[pld.DistributedTensor", "recv: pl.InOut[pl.Tensor")
    result = passes.lower_l2_tensor_collectives()(pl.parse_program(source))
    kernel = _get_func(result, "__builtin_indexed_all_to_all_v__fp32")
    assert kernel is not None
    assert isinstance(kernel.params[5].type, ir.TensorType)
    assert kernel.param_directions[5] == ir.ParamDirection.InOut
    assert sum(isinstance(p.type, ir.DistributedTensorType) for p in kernel.params) == 3


@pytest.mark.parametrize("cores", [3, 5])
def test_indexed_collective_launches_exact_extra_local_aivs(cores):
    result = passes.lower_l2_tensor_collectives()(_build_indexed_program(cores=cores))
    main = _get_func(result, "main")
    assert main is not None
    name = "__builtin_indexed_all_to_all_v__fp32"
    calls = [c for c in _collect_calls(main.body) if c.op.name == name]
    assert len(calls) == 1
    launch_width = calls[0].attrs["core_num"]
    assert isinstance(launch_width, ir.ConstInt)
    assert launch_width.value == cores
    assert calls[0].attrs["sync_start"] is True


def test_indexed_strided_index_is_rejected():
    """The indexed kernel reads its third operand, `index`, as dense row-major too, so the
    check covers every kernel operand, not only the five the plain op has."""

    @pl.program
    class StridedIndex:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            inp: pl.Tensor[[13, SIZE], pl.FP32],
            counts: pld.DistributedTensor[[NR, 1], pl.INT32],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, NR], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]:
            wide = pl.create_tensor([NR, 2 * MAX_RECV], dtype=pl.INT32)
            index = pl.slice(wide, [NR, MAX_RECV], [0, 0])
            return pld.tensor.indexed_all_to_all_v(inp, data, signal, counts, recv, index, core_num=NR)

    with pytest.raises(ValueError, match=_NOT_ROW_MAJOR.format(role="index", op="tensor.slice")):
        passes.lower_l2_tensor_collectives()(StridedIndex)


def _require_ccu_func(program: ir.Program, name: str) -> ir.Function:
    func = _get_func(program, name)
    assert func is not None
    return func


def _ccu_allgather_program(dtype="BF16", size="64", ranks=2, input_kind="pld.DistributedTensor", body=None):
    body = body or "target = pld.tensor.allgather(data, target, signal, engine=pld.CommEngine.CCU_SCHED)"
    dynamic = "n: pl.Scalar[pl.INDEX], " if size == "n" else ""
    return pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.Orchestration)
    def chip(self, {dynamic}
             data: {input_kind}[[1, {size}], pl.{dtype}],
             target: pl.InOut[pld.DistributedTensor[[{ranks}, {size}], pl.{dtype}]],
             signal: pl.InOut[pld.DistributedTensor[[{ranks}, 1], pl.INT32]]
    ) -> pld.DistributedTensor[[{ranks}, {size}], pl.{dtype}]:
        {body}
        return target
""")


def _expected_ccu_allgather(ranks, *, calls=1, pitch=None):
    """Spell out the generated functions, token lifetime and argument forwarding."""
    native = f"__ccu_allgather_bf16_p{ranks}_{ranks}_64_sched"
    wrapper = f"__builtin_allgather_ccu__bf16_p{ranks}_{ranks}_64_sched"
    row = "pld.DistributedTensor[[1, 64], pl.BF16]"
    target = f"pld.DistributedTensor[[{ranks}, 64], pl.BF16]"
    signal = f"pld.DistributedTensor[[{ranks}, 1], pl.INT32]"
    if pitch is None:
        params = f"data: {row}, target: pl.InOut[{target}], signal: pl.InOut[{signal}]"
        result = f" -> {target}"
        slice_stmt = ""
    else:
        params = (
            f"n: pl.Scalar[pl.INDEX], data: {row}, "
            f"backing: pl.InOut[pld.DistributedTensor[[{ranks}, {pitch}], pl.BF16]], "
            f"signal: pl.InOut[{signal}]"
        )
        result = ""
        slice_stmt = f"        target = pl.slice(backing, [{ranks}, 64], [0, 0])\n"
    invoke = ""
    for i in range(calls):
        signal_arg = "signal" if not i else f"signal_{i}"
        order_arg = "order" if not i else f"order_{i}"
        invoke += (
            f"        results_{i} = self.{wrapper}(data, target, {signal_arg}, {order_arg}, "
            'attrs={"core_num": pl.const(1, pl.INDEX)})\n'
            f"        target = results_{i}[0]\n"
        )
        if i + 1 < calls:
            invoke += f"        signal_{i + 1} = results_{i}[1]\n"
            invoke += f"        order_{i + 1} = results_{i}[2]\n"
    return pl.parse_program(f"""
@pl.program
class Expected:
    @pl.function(type=pl.FunctionType.CCU)
    def {native}(self, data: {row}, target: pl.InOut[{target}]) -> {target}:
        pl.func_attr({{"builtin_template_dir": ":pypto.runtime.builtins.ccu.allgather",
                      "builtin_template_vars": "dtype_cpp=bfloat16_t,nranks_cpp={ranks},ccu_mode=sched"}})
        return target

    @pl.function(type=pl.FunctionType.AIV, level=pl.Level.AIV, role=pl.Role.SubWorker)
    def {wrapper}(self, data: {row}, target: pl.InOut[{target}], signal: pl.InOut[{signal}],
                  order: pl.InOut[pl.Tensor[[1], pl.UINT8]]
    ) -> tuple[{target}, {signal}, pl.Tensor[[1], pl.UINT8]]:
        pl.func_attr({{"builtin_template_dir": ":pypto.runtime.builtins.ccu.allgather",
                      "buffer_ir_selected": False}})
        self.{native}(data, target)
        return target, signal, order

    @pl.function(type=pl.FunctionType.Orchestration)
    def chip(self, {params}){result}:
        order = pl.tensor.create([1], dtype=pl.UINT8, layout=pl.TensorLayout.ND)
{slice_stmt}{invoke}        return target
""")


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("ranks", [2, 3, 4, 8, 17, 64])
def test_ccu_allgather_signature_alias_order_ctx(ascend_backend, ranks):
    before = _ccu_allgather_program(
        ranks=ranks,
        body=(
            "target = pld.tensor.allgather(data, target, signal, engine=pld.CommEngine.CCU_SCHED)\n"
            "        target = pld.tensor.allgather(data, target, signal, engine=pld.CommEngine.CCU_SCHED)"
        ),
    )
    ir.assert_structural_equal(before, pl.parse_program(ir.python_print(before)))
    after = passes.lower_l2_tensor_collectives()(before)
    ir.assert_structural_equal(after, _expected_ccu_allgather(ranks, calls=2))
    ir.assert_structural_equal(after, ir.deserialize(ir.serialize(after)))
    ir.assert_structural_equal(after, passes.lower_l2_tensor_collectives()(after))
    kernels = [
        f
        for f in after.functions.values()
        if f.func_type == ir.FunctionType.AIV
        and f.attrs.get("builtin_template_dir") == ":pypto.runtime.builtins.ccu.allgather"
    ]
    assert len(kernels) == 1
    kernel = kernels[0]
    definition = next(f for f in after.functions.values() if f.func_type == ir.FunctionType.CCU)
    _check_kernel_abi(kernel, definition)
    assert f"nranks_cpp={ranks},ccu_mode=sched" in definition.attrs["builtin_template_vars"]
    assert kernel.param_directions == [ir.ParamDirection.In] + [ir.ParamDirection.InOut] * 3
    assert all(isinstance(p.type, ir.DistributedTensorType) for p in kernel.params[:3])
    assert isinstance(definition.body, ir.ReturnStmt)
    assert definition.body.value[0] is definition.params[1]
    request = next(c for c in _collect_calls(kernel.body) if c.op.name == definition.name)
    assert "ccu_slot" not in request.attrs
    assert len(kernel.params) == 4
    calls = [c for c in _collect_calls(_require_ccu_func(after, "chip").body) if c.op.name == kernel.name]
    assert len(calls) == 2
    assert calls[0].args[3] is not calls[1].args[3]
    assert all(len(c.args) == 4 for c in calls)
    assert calls[0].attrs["core_num"].value == 1
    after = passes.materialize_dist_tensor_ctx()(passes.derive_call_directions()(after))
    kernel = _require_ccu_func(after, kernel.name)
    assert len(kernel.params) == 7
    assert all(isinstance(p.type, ir.CommCtxType) for p in kernel.params[4:])
    calls = [c for c in _collect_calls(_require_ccu_func(after, "chip").body) if c.op.name == kernel.name]
    assert all(len(c.args) == 7 for c in calls)
    assert (
        list(calls[0].arg_directions)
        == [ir.ArgDirection.Input] + [ir.ArgDirection.InOut] * 3 + [ir.ArgDirection.Scalar] * 3
    )


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"dtype": "FP32"}, "only BF16"),
        ({"input_kind": "pl.Tensor"}, "DistributedTensor window"),
        ({"ranks": 1}, "2..64 ranks"),
        ({"ranks": 65}, "2..64 ranks"),
        ({"size": "0"}, "static positive"),
        ({"size": "n"}, "static positive"),
        (
            {
                "body": "for i in pl.range(2):\n"
                "            target = pld.tensor.allgather(data, target, signal, "
                "engine=pld.CommEngine.CCU_SCHED)"
            },
            "straight-line",
        ),
    ],
)
def test_ccu_allgather_capability_diagnostics(ascend_backend, options, message):
    with pytest.raises(ValueError, match=message):
        passes.lower_l2_tensor_collectives()(_ccu_allgather_program(**options))


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("pitch", ["64", "128", "n"])
def test_ccu_slice_checks_only_known_row_stride(ascend_backend, pitch):
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.Orchestration)
    def chip(self, n: pl.Scalar[pl.INDEX], data: pld.DistributedTensor[[1, 64], pl.BF16],
             backing: pl.InOut[pld.DistributedTensor[[2, {pitch}], pl.BF16]],
             signal: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]]):
        target = pl.slice(backing, [2, 64], [0, 0])
        target = pld.tensor.allgather(data, target, signal, engine=pld.CommEngine.CCU_SCHED)
        return target
""")
    if pitch == "128":
        with pytest.raises(ValueError, match="contiguous ND strides"):
            passes.lower_l2_tensor_collectives()(program)
    else:
        after = passes.lower_l2_tensor_collectives()(program)
        ir.assert_structural_equal(after, _expected_ccu_allgather(2, pitch=pitch))


class TestStandaloneCcuLowering:
    @pytest.fixture(autouse=True)
    def pass_verification_context(self):
        """Exercise the public standalone pass entry point outside the usual test context."""
        yield

    @pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910, BackendType.Ascend950], indirect=True)
    def test_uses_configured_backend(self, ascend_backend):
        assert passes.PassContext.current() is None
        backend = passes.PassContext.current_backend()
        with passes.PassContext([]) as ctx:
            assert passes.PassContext.current_backend() is ctx.get_backend() is backend

        assert passes.PassContext.current() is None
        program = _ccu_allgather_program()
        lower = passes.lower_l2_tensor_collectives()
        if ascend_backend == BackendType.Ascend910:
            with pytest.raises(ValueError, match="unsupported by this backend"):
                lower(program)
        else:
            ir.assert_structural_equal(lower(program), _expected_ccu_allgather(2))


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910], indirect=True)
def test_ccu_allgather_unsupported_backend(ascend_backend):
    with pytest.raises(ValueError, match="unsupported by this backend"):
        passes.lower_l2_tensor_collectives()(_ccu_allgather_program())


@pytest.mark.parametrize("location", ["InCore", "HOST"])
def test_ccu_allgather_rejects_other_rails(location):
    source = ir.python_print(_ccu_allgather_program())
    if location == "InCore":
        source = source.replace("pl.FunctionType.Orchestration", "pl.FunctionType.InCore")
        source = source.replace("pl.Level.CHIP", "pl.Level.CHIP_DIE").replace(
            "pl.Role.Orchestrator", "pl.Role.SubWorker"
        )
        transform = passes.lower_composite_ops()
    else:
        source = source.replace("pl.Level.CHIP", "pl.Level.HOST").replace(
            "pl.FunctionType.Orchestration", "pl.FunctionType.Opaque"
        )
        transform = passes.lower_host_tensor_collectives()
    with pytest.raises(ValueError, match="supported only in CHIP"):
        transform(pl.parse_program(source))


def test_allreduce_typed_launch_count_roundtrip():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            data: pl.InOut[pld.DistributedTensor[[SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[2, 4], pl.INT32]],
        ):
            pld.tensor.allreduce(data, signal, core_num=pl.const(3, pl.INT16))

    ir.assert_structural_equal(Before, pl.parse_program(ir.python_print(Before)))
    pipeline = _get_func(passes.lower_l2_tensor_collectives()(Before), "chip_pipeline")
    assert pipeline is not None
    (call,) = _collect_calls(pipeline.body)
    assert call.attrs["core_num"].value == 3
    assert set(call.attrs) == {"core_num", "sync_start"}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
