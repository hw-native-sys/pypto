# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: F722, F821

"""Tests for the ``MaterializeCommDomainScopes`` pass.

The pass walks each ``host_orch`` function, traces
``pld.tensor.alloc_window_buffer → pld.tensor.window → dispatch(device=r)``
chains, and:

* constructs one :class:`ir.WindowBuffer` per alloc,
* rewrites every ``pld.tensor.window`` result Var so its
  :class:`ir.DistributedTensorType` carries a ``window_buffer`` back-reference,
* clusters allocs with the same device descriptor into a single comm domain and
  wraps the host_orch body in nested :class:`ir.CommDomainScopeStmt` nodes
  (outer = first declared domain, inner = last).

The tests exercise SSA conversion, signal synthesis, and communication-domain
materialization. Complete programs round-trip through the private dump syntax;
slot identity assertions additionally check that views share their scope's
WindowBuffer objects. Per-slot structural expectations cover device inference
independently of the printer and parser.

"""

import ast
import textwrap
from typing import cast

import pypto
import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto.ir import IRBuilder
from pypto.ir.op.distributed import tensor_ops as dist_tensor_ops
from pypto.language.parser.diagnostics import ParserTypeError
from pypto.pypto_core import DataType, ir, passes
from pypto.pypto_core.backend import BackendType

_OP_PLD_TENSOR_ALLOC_WINDOW_BUFFER = ir.get_op("pld.tensor.alloc_window_buffer").name
_OP_PLD_TENSOR_ALLREDUCE = ir.get_op("pld.tensor.allreduce").name
_OP_PLD_TENSOR_WINDOW = ir.get_op("pld.tensor.window").name


def _get_func(program: ir.Program, name: str) -> ir.Function:
    gvar = program.get_global_var(name)
    assert gvar is not None
    return program.functions[gvar]


def _as_call(expr: ir.Expr) -> ir.Call:
    assert isinstance(expr, ir.Call)
    return expr


def _as_var(expr: ir.Expr) -> ir.Var:
    assert isinstance(expr, ir.Var)
    return expr


def _find_window_calls(func: ir.Function) -> list[ir.AssignStmt]:
    """Return all ``AssignStmt``s whose RHS is a ``pld.tensor.window`` Call."""

    found: list[ir.AssignStmt] = []

    def walk(stmt: ir.Stmt) -> None:
        if isinstance(stmt, ir.AssignStmt):
            if isinstance(stmt.value, ir.Call) and stmt.value.op.name == _OP_PLD_TENSOR_WINDOW:
                found.append(stmt)
        if isinstance(stmt, ir.SeqStmts):
            for s in stmt.stmts:
                walk(s)
        if isinstance(stmt, ir.ForStmt):
            walk(stmt.body.stmts)
        if isinstance(stmt, ir.ScopeStmt):
            walk(stmt.body)

    walk(func.body)
    return found


def _view_var_types(func: ir.Function) -> list[ir.DistributedTensorType]:
    """Return the type of each pld.tensor.window result Var, in source order."""
    return [
        stmt.var.type
        for stmt in _find_window_calls(func)
        if isinstance(stmt.var.type, ir.DistributedTensorType)
    ]


def _get_comm_domain_scopes(func: ir.Function) -> list[ir.CommDomainScopeStmt]:
    """Walk ``func.body`` and return every ``CommDomainScopeStmt`` it carries,
    in nesting order (outermost first, innermost last)."""
    scopes: list[ir.CommDomainScopeStmt] = []

    def walk(stmt: ir.Stmt) -> None:
        if isinstance(stmt, ir.CommDomainScopeStmt):
            scopes.append(stmt)
        if isinstance(stmt, ir.SeqStmts):
            for s in stmt.stmts:
                walk(s)
        if isinstance(stmt, ir.ForStmt):
            walk(stmt.body.stmts)
        if isinstance(stmt, ir.ScopeStmt):
            walk(stmt.body)

    walk(func.body)
    return scopes


def _flatten_stmts(stmt: ir.Stmt) -> list[ir.Stmt]:
    result = [stmt]
    if isinstance(stmt, ir.SeqStmts):
        for child in stmt.stmts:
            result.extend(_flatten_stmts(child))
    if isinstance(stmt, ir.ScopeStmt):
        result.extend(_flatten_stmts(stmt.body))
    if isinstance(stmt, ir.ForStmt):
        result.extend(_flatten_stmts(stmt.body.stmts))
    if isinstance(stmt, ir.WhileStmt):
        result.extend(_flatten_stmts(stmt.body.stmts))
    return result


def _apply(program: ir.Program) -> ir.Program:
    # Run ConvertToSSA first, matching the real pipeline (pass_manager.py runs
    # it before these passes): loop-carried data becomes an IterArg, the exact
    # shape the passes must handle — without this the loop tests assert against
    # IR the compiler never produces (review #2504).
    program = cast(ir.Program, passes.convert_to_ssa()(program))
    return cast(ir.Program, passes.materialize_comm_domain_scopes()(_synthesize(program)))


def _synthesize(program: ir.Program) -> ir.Program:
    return cast(ir.Program, passes.synthesize_allreduce_signals()(program))


def _mul(left: int, right: int) -> ir.Expr:
    """Build ``Mul(ConstInt(left, INDEX), ConstInt(right, INDEX))``.

    Matches the expression the parser produces when a ``@pl.program`` body
    contains ``N * pl.<DType>.get_byte()`` (e.g. ``256 * pl.FP32.get_byte()``
    → ``256 * 4``, a ``Mul`` of two ``ConstInt`` with dtype ``INDEX``).
    """
    span = ir.Span.unknown()
    return ir.Mul(
        ir.ConstInt(left, DataType.INDEX, span),
        ir.ConstInt(right, DataType.INDEX, span),
        DataType.INDEX,
        span,
    )


def _expected_slot(name: str, size: ir.Expr) -> ir.WindowBuffer:
    """Hand-build the WindowBuffer the pass should mint for one alloc.

    Each ``pld.alloc_window_buffer(size, *, name)`` materialises
    ``WindowBuffer(base=Var(name, PtrType), size=size, load_from_host=False,
    store_to_host=False)`` with ``name_hint`` inherited from the base Ptr Var.
    The ``size`` is the alloc's first arg passed through unchanged — the DSL
    emits it as a ``ConstInt`` (bare literal) or a ``Mul`` of two ``ConstInt``
    (``N * dtype.get_byte()`` form), always with dtype ``index``.
    """
    base = ir.Var(name, ir.PtrType(), ir.Span.unknown())
    return ir.WindowBuffer(base, size)


def _assert_scope_fields(
    actual: ir.CommDomainScopeStmt,
    expected_devices: list[int],
    expected_slots: list[ir.WindowBuffer],
) -> None:
    """Compare a produced ``CommDomainScopeStmt`` against hand-derived fields.

    ``enable_auto_mapping=True`` lets the freshly-built slot Vars in
    ``expected_slots`` match the pass-produced ones by structural isomorphism
    (name_hint + size + flags) rather than by ``shared_ptr`` identity.
    """
    assert list(actual.devices) == expected_devices
    assert len(actual.slots) == len(expected_slots)
    for actual_slot, expected_slot in zip(actual.slots, expected_slots, strict=True):
        ir.assert_structural_equal(actual_slot, expected_slot, enable_auto_mapping=True)


def _assert_rank2_signal_type(value: ir.Expr, world_size_name: str) -> None:
    signal_type = value.type
    assert isinstance(signal_type, ir.DistributedTensorType)
    assert len(signal_type.shape) == 2
    assert isinstance(signal_type.shape[0], ir.Var)
    assert signal_type.shape[0].name_hint == world_size_name
    assert isinstance(signal_type.shape[1], ir.ConstInt)
    assert signal_type.shape[1].value == 1


# ---------------------------------------------------------------------------
# Single alloc / ALL devices
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("pre_materialized", [False, True])
@pytest.mark.parametrize("uses_urma", [False, True])
@pytest.mark.parametrize("uses_ccu", [False, True])
def test_uncalled_collective_does_not_provision_domains(
    ascend_backend, uses_urma, uses_ccu, pre_materialized
):
    """Only uses reaching an allocation contribute its engine requirements."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, data: pld.DistributedTensor[[16], pl.FP32]):
            return data

        @pl.function(type=pl.FunctionType.Orchestration)
        def unused(
            self,
            inp: pld.DistributedTensor[[4, 16], pl.FP32],
            counts: pld.DistributedTensor[[2, 1], pl.INT32],
            index: pld.DistributedTensor[[2, 4], pl.INT32],
            data: pl.InOut[pld.DistributedTensor[[8, 16], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[2, 2], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[8, 16], pl.FP32]:
            pld.tensor.indexed_all_to_all_v(inp, data, signal, counts, recv, index, core_num=2)
            return data

        @pl.function(type=pl.FunctionType.Orchestration)
        def unused_ccu(
            self,
            inp: pld.DistributedTensor[[1, 16], pl.BF16],
            target: pl.InOut[pld.DistributedTensor[[2, 16], pl.BF16]],
            signal: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[2, 16], pl.BF16]:
            return pld.tensor.allgather(inp, target, signal, engine=pld.CommEngine.CCU_SCHED)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            a = pld.alloc_window_buffer(64)
            b = pld.alloc_window_buffer(64)
            x = pld.window(a, [16], dtype=pl.FP32)
            y = pld.window(b, [16], dtype=pl.FP32)
            self.chip(x, device=0)
            self.chip(y, device=1)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, data: pld.DistributedTensor[[16], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            with pl._dump.comm_domain(
                name="comm_d0", devices=[0], slots=[pl._dump.window_buffer("a_window", base="a", size=64)]
            ):
                with pl._dump.comm_domain(
                    name="comm_d1", devices=[1], slots=[pl._dump.window_buffer("b_window", base="b", size=64)]
                ):
                    a = pl._dump.alloc_window_buffer(64, name="a")
                    b = pl._dump.alloc_window_buffer(64, name="b")
                    x = pl._dump.call(
                        "pld.tensor.window",
                        [a, [16]],
                        pld.DistributedTensor[[16], pl.FP32, pl._dump.window_ref("a_window")],
                        kwargs={"dtype": pl.FP32},
                    )
                    y = pl._dump.call(
                        "pld.tensor.window",
                        [b, [16]],
                        pld.DistributedTensor[[16], pl.FP32, pl._dump.window_ref("b_window")],
                        kwargs={"dtype": pl.FP32},
                    )
                    pl._dump.call(
                        self.chip,
                        [x],
                        pld.DistributedTensor[[16], pl.FP32],
                        attrs={"worker": pl.const(0, pl.INDEX)},
                    )
                    pl._dump.call(
                        self.chip,
                        [y],
                        pld.DistributedTensor[[16], pl.FP32],
                        attrs={"worker": pl.const(1, pl.INDEX)},
                    )

    functions = [f for f in Before.functions.values() if f.name not in {"unused", "unused_ccu"}]
    if pre_materialized:
        initial = passes.materialize_comm_domain_scopes()(
            ir.Program(functions, "engine_scan", ir.Span.unknown())
        )
        functions = list(initial.functions.values())
    if uses_urma:
        functions.append(_get_func(Before, "unused"))
    if uses_ccu:
        functions.append(_get_func(Before, "unused_ccu"))
    program = ir.Program(functions, "engine_scan", ir.Span.unknown())
    # Match the pipeline: CHIP collectives become builtin calls before domain analysis.
    program = passes.lower_l2_tensor_collectives()(program)
    after = passes.materialize_comm_domain_scopes()(program)
    # Uncalled functions and their builtins are unchanged by domain materialization.
    uncalled = [f for f in program.functions.values() if f.name not in {"chip", "host_orch"}]
    expected = ir.Program([*Expected.functions.values(), *uncalled], program.name, program.span)
    ir.assert_structural_equal(after, expected)
    ir.assert_structural_equal(after, passes.materialize_comm_domain_scopes()(after))


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("mode", ["sched", "ms"])
@pytest.mark.parametrize(("transfer", "workspace"), [("put_async", "urma"), ("put", "mte")])
@pytest.mark.parametrize("shared", [False, True], ids=["independent", "shared"])
def test_ccu_and_transfer_require_dedicated_domains(ascend_backend, mode, transfer, workspace, shared):
    # All four windows have identical device coverage. The transfer reads the CCU
    # input locally; only its remote destination imposes a transfer-engine requirement.
    submit = (
        "session = pld.system.make_session(ctx)\n"
        "        _, event = pld.tensor.put_async(dst, peer, src, session)\n"
        "        pld.system.defer_wait_event(event)"
        if transfer == "put_async"
        else "pld.tensor.put(dst, peer, src)"
    )
    program = pl.parse_program(f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def put(self, dst: pld.DistributedTensor[[1, 64], pl.BF16], src: pld.DistributedTensor[[1, 64], pl.BF16]):
        ctx = pld.get_comm_ctx(dst)
        rank = pld.rank(ctx)
        peer = 1 - rank
        {submit}

    @pl.function(type=pl.FunctionType.Orchestration)
    def chip(self, x: pld.DistributedTensor[[1, 64], pl.BF16],
             remote: pld.DistributedTensor[[1, 64], pl.BF16],
             y: pl.InOut[pld.DistributedTensor[[2, 64], pl.BF16]],
             sig: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]]):
        y = pld.tensor.allgather(x, y, sig, engine=pld.CommEngine.CCU_{mode.upper()})
        self.put(remote, x)

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host(self):
        x_buf = pld.alloc_window_buffer(128)
        y_buf = pld.alloc_window_buffer(256)
        sig_buf = pld.alloc_window_buffer(8)
        remote_buf = pld.alloc_window_buffer(128)
        for r in pl.range(2):
            x = pld.window(x_buf, [1, 64], dtype=pl.BF16)
            remote = pld.window({"x_buf" if shared else "remote_buf"}, [1, 64], dtype=pl.BF16)
            y = pld.window(y_buf, [2, 64], dtype=pl.BF16)
            sig = pld.window(sig_buf, [2, 1], dtype=pl.INT32)
            self.chip(x, remote, y, sig, worker=r)
""")
    lowered = passes.lower_l2_tensor_collectives()(passes.convert_to_ssa()(program))
    materialize = passes.materialize_comm_domain_scopes()
    if shared:
        with pytest.raises(
            ValueError, match=f"x_buf.*cannot combine {workspace.upper()} and CCU_{mode.upper()}"
        ):
            materialize(lowered)
        return
    after = materialize(lowered)
    ccu, other = _get_comm_domain_scopes(_get_func(after, "host"))
    assert list(ccu.devices) == list(other.devices) == [0, 1]
    assert list(ccu.engines) == ["ccu"] and ccu.attrs["ccu_mode"] == mode
    assert [slot.base.name_hint.split("__ssa")[0] for slot in ccu.slots] == ["x_buf", "y_buf", "sig_buf"]
    assert list(other.engines) == (["urma"] if workspace == "urma" else [])
    assert "ccu_mode" not in other.attrs
    assert [slot.base.name_hint.split("__ssa")[0] for slot in other.slots] == ["remote_buf"]
    ir.assert_structural_equal(after, materialize(after))

    # Saved IR may already have registrations and a single CCU scope containing
    # both sets of slots. Repartitioning must retain the registrations and keep
    # the CCU workspace and mode off the transfer-only scope.
    def merge_scopes(workspaces):
        host = _get_func(after, "host")
        scope = ir.CommDomainScopeStmt(
            ccu.devices,
            [*ccu.slots, *other.slots],
            ccu.name_hint,
            body=other.body,
            span=ccu.span,
            engines=workspaces,
        )
        merged_host = ir.Function(
            host.name,
            host.params,
            host.return_types,
            scope,
            host.span,
            type=host.func_type,
            level=host.level,
            role=host.role,
        )
        return ir.Program(
            [merged_host if f.name == host.name else f for f in after.functions.values()],
            after.name,
            after.span,
        )

    restored = materialize(merge_scopes(["ccu"]))
    split = _get_comm_domain_scopes(_get_func(restored, "host"))
    assert [(s.engines, s.attrs.get("ccu_mode")) for s in split] == [
        (ccu.engines, mode),
        (other.engines, None),
    ]

    # An explicit workspace for an opaque operation cannot be associated with a
    # particular slot. Binding must reject the unresolved mix before codegen.
    with pytest.raises(ValueError, match="requires a dedicated CCU workspace"):
        materialize(merge_scopes(["sdma", "ccu"]))


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_ccu_workspace_follows_the_dispatched_domain(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.Orchestration)
        def gather(
            self,
            src: pld.DistributedTensor[[1, 16], pl.BF16],
            dst: pl.InOut[pld.DistributedTensor[[2, 16], pl.BF16]],
            sig: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        ):
            dst = pld.tensor.allgather(src, dst, sig, engine=pld.CommEngine.CCU_SCHED)

        @pl.function(type=pl.FunctionType.Orchestration)
        def transfer(self, dst: pld.DistributedTensor[[1, 16], pl.BF16], src: pl.Tensor[[1, 16], pl.BF16]):
            ctx = pld.get_comm_ctx(dst)
            session = pld.system.make_session(ctx)
            _transferred, event = pld.tensor.put_async(dst, 0, src, session)
            pld.system.defer_wait_event(event)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, local: pl.Tensor[[1, 16], pl.BF16]):
            a = pld.alloc_window_buffer(32)
            b = pld.alloc_window_buffer(64)
            c = pld.alloc_window_buffer(8)
            d = pld.alloc_window_buffer(32)
            for r in pl.range(2):
                src = pld.window(a, [1, 16], dtype=pl.BF16)
                dst = pld.window(b, [2, 16], dtype=pl.BF16)
                sig = pld.window(c, [2, 1], dtype=pl.INT32)
                self.gather(src, dst, sig, device=r)
            remote = pld.window(d, [1, 16], dtype=pl.BF16)
            self.transfer(remote, local, device=2)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.CCU)
        def __ccu_allgather_bf16_p2_2_16_sched(
            self,
            data: pld.DistributedTensor[[1, 16], pl.BF16],
            dst: pl.InOut[pld.DistributedTensor[[2, 16], pl.BF16]],
        ) -> pld.DistributedTensor[[2, 16], pl.BF16]:
            pl.func_attr(
                {
                    "builtin_template_dir": ":pypto.runtime.builtins.ccu.allgather",
                    "builtin_template_vars": "dtype_cpp=bfloat16_t,nranks_cpp=2,ccu_mode=sched",
                }
            )
            return dst

        @pl.function(type=pl.FunctionType.AIV, level=pl.Level.AIV, role=pl.Role.SubWorker)
        def __builtin_allgather_ccu__bf16_p2_2_16_sched(
            self,
            data: pld.DistributedTensor[[1, 16], pl.BF16],
            dst: pl.InOut[pld.DistributedTensor[[2, 16], pl.BF16]],
            sig: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
            order: pl.InOut[pl.Tensor[[1], pl.UINT8]],
        ) -> tuple[
            pld.DistributedTensor[[2, 16], pl.BF16],
            pld.DistributedTensor[[2, 1], pl.INT32],
            pl.Tensor[[1], pl.UINT8],
        ]:
            pl.func_attr(
                {
                    "builtin_template_dir": ":pypto.runtime.builtins.ccu.allgather",
                    "buffer_ir_selected": False,
                    "deferred_completion_waiter": True,
                }
            )
            self.__ccu_allgather_bf16_p2_2_16_sched(data, dst)
            return dst, sig, order

        @pl.function(type=pl.FunctionType.Orchestration)
        def gather(
            self,
            src: pld.DistributedTensor[[1, 16], pl.BF16],
            dst: pl.InOut[pld.DistributedTensor[[2, 16], pl.BF16]],
            sig: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        ):
            order = pl.tensor.create([1], dtype=pl.UINT8, layout=pl.TensorLayout.ND)
            results = self.__builtin_allgather_ccu__bf16_p2_2_16_sched(
                src, dst, sig, order, attrs={"core_num": pl.const(1, pl.INDEX)}
            )
            _gathered = results[0]

        @pl.function(type=pl.FunctionType.Orchestration)
        def transfer(self, dst: pld.DistributedTensor[[1, 16], pl.BF16], src: pl.Tensor[[1, 16], pl.BF16]):
            ctx = pld.get_comm_ctx(dst)
            session = pld.system.make_session(ctx)
            _transferred, event = pld.tensor.put_async(dst, 0, src, session)
            pld.system.defer_wait_event(event)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, local: pl.Tensor[[1, 16], pl.BF16]):
            with pl._dump.comm_domain(
                name="comm_d0",
                devices=[0, 1],
                engines=["ccu"],
                attrs={"ccu_mode": "sched"},
                slots=[
                    pl._dump.window_buffer("a__ssa_v0_window", base="a", size=32),
                    pl._dump.window_buffer("b__ssa_v0_window", base="b", size=64),
                    pl._dump.window_buffer("c__ssa_v0_window", base="c", size=8),
                ],
            ):
                with pl._dump.comm_domain(
                    name="comm_d1",
                    devices=[2],
                    engines=["urma"],
                    slots=[pl._dump.window_buffer("d__ssa_v0_window", base="d", size=32)],
                ):
                    a = pl._dump.alloc_window_buffer(32, name="a")
                    reg0 = pl._dump.call(
                        "pld.system.register_ccu",
                        [a],
                        pl._dump.CcuRegistration,
                        kwargs={"callee": "__ccu_allgather_bf16_p2_2_16_sched", "chip_callee": "gather"},
                        attrs={"worker": pl.const(0, pl.INDEX)},
                    )
                    reg1 = pl._dump.call(
                        "pld.system.register_ccu",
                        [a],
                        pl._dump.CcuRegistration,
                        kwargs={"callee": "__ccu_allgather_bf16_p2_2_16_sched", "chip_callee": "gather"},
                        attrs={"worker": pl.const(1, pl.INDEX)},
                    )
                    b = pl._dump.alloc_window_buffer(64, name="b")
                    c = pl._dump.alloc_window_buffer(8, name="c")
                    d = pl._dump.alloc_window_buffer(32, name="d")
                    for r in pl.range(2):
                        src = pl._dump.call(
                            "pld.tensor.window",
                            [a, [1, 16]],
                            pld.DistributedTensor[[1, 16], pl.BF16, pl._dump.window_ref("a__ssa_v0_window")],
                            kwargs={"dtype": pl.BF16},
                        )
                        dst = pl._dump.call(
                            "pld.tensor.window",
                            [b, [2, 16]],
                            pld.DistributedTensor[[2, 16], pl.BF16, pl._dump.window_ref("b__ssa_v0_window")],
                            kwargs={"dtype": pl.BF16},
                        )
                        sig = pl._dump.call(
                            "pld.tensor.window",
                            [c, [2, 1]],
                            pld.DistributedTensor[[2, 1], pl.INT32, pl._dump.window_ref("c__ssa_v0_window")],
                            kwargs={"dtype": pl.INT32},
                        )
                        self.gather(src, dst, sig, device=r, attrs={"ccu_bindings_by_worker": [reg0, reg1]})
                    remote = pl._dump.call(
                        "pld.tensor.window",
                        [d, [1, 16]],
                        pld.DistributedTensor[[1, 16], pl.BF16, pl._dump.window_ref("d__ssa_v0_window")],
                        kwargs={"dtype": pl.BF16},
                    )
                    self.transfer(remote, local, device=2)

    lowered = passes.lower_l2_tensor_collectives()(passes.convert_to_ssa()(Before))
    materialize = passes.materialize_comm_domain_scopes()
    after = materialize(lowered)
    ir.assert_structural_equal(after, Expected)
    ir.assert_structural_equal(after, materialize(after))
    ir.assert_structural_equal(after, ir.deserialize(ir.serialize(after)))
    ir.assert_structural_equal(after, pl.parse_program(ir.python_print(after)))

    class LegacyRankSelection(ir.IRMutator):
        """Reconstruct the explicit SSA selection in previously saved HOST IR."""

        def visit_eval_stmt(self, op):
            call = op.expr
            if not isinstance(call, ir.Call) or call.op.name != "gather":
                return super().visit_eval_stmt(op)
            attrs = dict(call.attrs)
            reg0, reg1 = attrs.pop("ccu_bindings_by_worker")
            span = op.span
            result = ir.Var("binding", reg0.type, span)
            condition = ir.Eq(attrs["worker"], ir.ConstInt(0, pl.INDEX, span), pl.BOOL, span)
            select = ir.IfStmt(
                condition,
                ir.ControlFlowBody([], [reg0], span, span),
                ir.ControlFlowBody([], [reg1], span, span),
                [result],
                span,
            )
            attrs["ccu_bindings"] = [result]
            dispatch = ir.Call(call.op, call.args, call.kwargs, attrs, call.type, span)
            return ir.SeqStmts([select, ir.EvalStmt(dispatch, span)], span)

    legacy = LegacyRankSelection().visit_program(after)
    assert "ccu_bindings_by_worker" not in ir.python_print(legacy)
    ir.assert_structural_equal(legacy, materialize(legacy))


def test_uncalled_put_async_does_not_request_engines():
    """An uncalled async transfer has no allocation to provision."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, data: pld.DistributedTensor[[16], pl.FP32]):
            return data

        @pl.function(type=pl.FunctionType.Orchestration)
        def unused(
            self,
            dst: pld.DistributedTensor[[16], pl.FP32],
            src: pld.DistributedTensor[[16], pl.FP32],
        ) -> pld.DistributedTensor[[16], pl.FP32]:
            session = pld.system.make_session(pld.get_comm_ctx(dst))
            out, event = pld.tensor.put_async(dst, 1, src, session)
            pld.system.defer_wait_event(event)
            return out

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            a = pld.alloc_window_buffer(64)
            b = pld.alloc_window_buffer(64)
            x = pld.window(a, [16], dtype=pl.FP32)
            y = pld.window(b, [16], dtype=pl.FP32)
            self.chip(x, device=0)
            self.chip(y, device=1)

    program = ir.Program(list(Before.functions.values()), "async_engine_scan", ir.Span.unknown())
    after = passes.materialize_comm_domain_scopes()(program)
    scopes = _get_comm_domain_scopes(_get_func(after, "host_orch"))
    assert len(scopes) == 2
    assert all(list(scope.engines) == [] for scope in scopes)


def test_uncalled_get_async_does_not_request_engines():
    """GET is the second async op the engine scan must recognise."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, data: pld.DistributedTensor[[16], pl.FP32]):
            return data

        @pl.function(type=pl.FunctionType.Orchestration)
        def unused(
            self,
            dst: pld.DistributedTensor[[16], pl.FP32],
            src: pld.DistributedTensor[[16], pl.FP32],
        ) -> pld.DistributedTensor[[16], pl.FP32]:
            session = pld.system.make_session(pld.get_comm_ctx(src))
            out, event = pld.tensor.get_async(dst, 1, src, session)
            pld.system.defer_wait_event(event)
            return out

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            a = pld.alloc_window_buffer(64)
            b = pld.alloc_window_buffer(64)
            x = pld.window(a, [16], dtype=pl.FP32)
            y = pld.window(b, [16], dtype=pl.FP32)
            self.chip(x, device=0)
            self.chip(y, device=1)

    program = ir.Program(list(Before.functions.values()), "async_engine_scan_get", ir.Span.unknown())
    after = passes.materialize_comm_domain_scopes()(program)
    scopes = _get_comm_domain_scopes(_get_func(after, "host_orch"))
    assert len(scopes) == 2
    assert all(list(scope.engines) == [] for scope in scopes)


def test_single_alloc_all_devices_world_size_loop():
    """``for r in pl.range(pld.world_size())`` + ``device=r`` ⇒ kAll."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[256], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            buf = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            data = pld.window(buf, [256], dtype=pl.FP32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, device=r)
            return 0

    result = _apply(P)
    host = _get_func(result, "host_orch")

    # The world_size loop bound resolves the device descriptor to kAll, encoded
    # on the wire as an empty ``devices`` list, with a single slot for ``buf``.
    scopes = _get_comm_domain_scopes(host)
    assert len(scopes) == 1
    _assert_scope_fields(scopes[0], [], [_expected_slot("buf", _mul(256, 4))])

    # The view's window_buffer back-reference now points to the (same) slot.
    # Pointer-identity between the scope's slot and the view type's
    # window_buffer is a load-bearing invariant that structural comparison
    # alone cannot express.
    wb = scopes[0].slots[0]
    view_types = _view_var_types(host)
    assert len(view_types) == 1
    assert view_types[0].window_buffer is wb


def test_defining_call_type_carries_the_window_buffer_back_reference():
    """The re-typed view Var and the Call that defines it must agree (#1285).

    Phase 7 substitutes Var *references*, so without an explicit re-mint the
    ``pld.tensor.window`` Call keeps the deducer's ``window_buffer``-less
    ``DistributedTensorType`` while its LHS Var carries the back-reference —
    an asymmetric AssignStmt that ``AssignTypeSymmetry`` rejects. The same
    holds for a collective result Var that inherits the window's lineage.
    """

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[256], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            data = pld.window(data_buf, [256], dtype=pl.FP32)
            signal = pld.window(signal_buf, [4], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, device=r)
            pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            return 0

    result = _apply(P)
    host = _get_func(result, "host_orch")

    # Both sides of every window assignment point at the SAME WindowBuffer
    # object the scope slot holds — structural equality alone cannot state this.
    window_assigns = _find_window_calls(host)
    assert len(window_assigns) == 2
    for stmt in window_assigns:
        assert isinstance(stmt.var.type, ir.DistributedTensorType)
        assert isinstance(stmt.value.type, ir.DistributedTensorType)
        assert stmt.value.type.window_buffer is stmt.var.type.window_buffer
        assert stmt.value.type.window_buffer is not None

    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.AssignTypeSymmetry)
    assert passes.PropertyVerifierRegistry.verify(props, result) == []


def test_allreduce_signal_inherits_data_comm_domain():
    """Signal buffers used only by pld.tensor.allreduce still become scope slots."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[256], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            data = pld.window(data_buf, [256], dtype=pl.FP32)
            signal = pld.window(signal_buf, [4], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, device=r)
            pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            return 0

    result = _apply(P)
    host = _get_func(result, "host_orch")
    scopes = _get_comm_domain_scopes(host)
    assert len(scopes) == 1
    _assert_scope_fields(
        scopes[0], [], [_expected_slot("data_buf", _mul(256, 4)), _expected_slot("signal_buf", _mul(4, 4))]
    )


def test_explicit_allreduce_assignment_keeps_user_signal():
    """Direct explicit-signal assignments stay explicit and join the data domain."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[256], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            data = pld.window(data_buf, [256], dtype=pl.FP32)
            signal = pld.window(signal_buf, [pld.world_size(), 1], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, device=r)
            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            return data

    result = _apply(P)
    host = _get_func(result, "host_orch")
    stmts = _flatten_stmts(host.body)
    synthetic_assigns = [
        stmt
        for stmt in stmts
        if isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint.startswith("__allreduce_signal_")
    ]
    allreduces = [
        stmt.value
        for stmt in stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _OP_PLD_TENSOR_ALLREDUCE
    ]

    assert synthetic_assigns == []
    assert len(allreduces) == 1
    assert len(allreduces[0].args) == 2
    assert _as_var(allreduces[0].args[1]).name_hint == "signal__ssa_v0"

    scopes = _get_comm_domain_scopes(host)
    assert len(scopes) == 1
    assert [slot.base.name_hint for slot in scopes[0].slots] == ["data_buf__ssa_v0", "signal_buf__ssa_v0"]


def test_implicit_allreduce_signal_is_materialized_in_data_comm_domain():
    """A host allreduce without signal gets a private signal slot in the data domain."""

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

    result = _apply(P)
    host = _get_func(result, "host_orch")
    stmts = _flatten_stmts(host.body)
    signal_windows = [
        stmt
        for stmt in stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _OP_PLD_TENSOR_WINDOW
        and stmt.var.name_hint.startswith("__allreduce_signal_")
    ]
    allreduces = [
        stmt.value
        for stmt in stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _OP_PLD_TENSOR_ALLREDUCE
    ]

    assert len(signal_windows) == 1
    assert len(allreduces) == 1
    assert len(allreduces[0].args) == 2
    assert _as_var(allreduces[0].args[1]).name_hint == signal_windows[0].var.name_hint

    _assert_rank2_signal_type(signal_windows[0].var, "__allreduce_signal_world_size_0")

    scopes = _get_comm_domain_scopes(host)
    assert len(scopes) == 1
    # Shared signal binding is hoisted to the top of the body, so its slot precedes data_buf.
    assert [slot.base.name_hint for slot in scopes[0].slots] == [
        "__allreduce_signal_buf_0",
        "data_buf__ssa_v0",
    ]


def test_implicit_allreduce_over_distinct_subsets_gets_distinct_signals():
    """One shared signal per data-buffer lineage, not per function.

    Two data buffers dispatched to disjoint device subsets ({0,1} and {2,3}),
    each reduced implicitly, must each get its own synthesized signal. A single
    per-function shared signal would merge both subsets into the signal's
    coverage while each data buffer keeps its own domain, so
    LowerHostTensorCollectives would reject every call (data and signal in
    different comm-domain scopes).
    """

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[256], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            buf_a = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            buf_b = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            data_a = pld.window(buf_a, [256], dtype=pl.FP32)
            data_b = pld.window(buf_b, [256], dtype=pl.FP32)
            self.chip_orch(data_a, device=0)
            self.chip_orch(data_a, device=1)
            self.chip_orch(data_b, device=2)
            self.chip_orch(data_b, device=3)
            data_a = pld.tensor.allreduce(data_a, op=pld.ReduceOp.Sum)
            data_b = pld.tensor.allreduce(data_b, op=pld.ReduceOp.Sum)
            return data_a

    result = _apply(P)
    host = _get_func(result, "host_orch")
    stmts = _flatten_stmts(host.body)
    signal_windows = [
        stmt
        for stmt in stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _OP_PLD_TENSOR_WINDOW
        and stmt.var.name_hint.startswith("__allreduce_signal_")
    ]
    allreduces = [
        stmt.value
        for stmt in stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _OP_PLD_TENSOR_ALLREDUCE
    ]

    # Two distinct data lineages -> two distinct synthesized signals.
    assert len(signal_windows) == 2
    assert len(allreduces) == 2
    signal_names = {stmt.var.name_hint for stmt in signal_windows}
    assert len(signal_names) == 2
    for ar in allreduces:
        assert len(ar.args) == 2
        assert _as_var(ar.args[1]).name_hint in signal_names

    # After materialization, each (data, signal) pair lands in its own
    # comm-domain scope: {0,1} for buf_a and {2,3} for buf_b.
    scopes = _get_comm_domain_scopes(host)
    assert len(scopes) == 2
    assert list(scopes[0].devices) == [0, 1]
    assert [slot.base.name_hint for slot in scopes[0].slots] == ["__allreduce_signal_buf_0", "buf_a__ssa_v0"]
    assert list(scopes[1].devices) == [2, 3]
    assert [slot.base.name_hint for slot in scopes[1].slots] == ["__allreduce_signal_buf_1", "buf_b__ssa_v0"]


def test_optional_signal_allreduce_round_trips_before_materialization():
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

    printed = P.as_python()
    reparsed = cast(ir.Program, pl.parse(printed))
    host = _get_func(reparsed, "host_orch")
    allreduces = [
        stmt.value
        for stmt in _flatten_stmts(host.body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _OP_PLD_TENSOR_ALLREDUCE
    ]

    assert "pld.tensor.allreduce(" in printed
    assert "op=" in printed
    assert "__allreduce_signal_" not in printed
    assert len(allreduces) == 1
    allreduce = _as_call(allreduces[0])
    assert len(allreduce.args) == 1
    assert allreduce.kwargs["op"] == int(pld.ReduceOp.Sum)


def test_synthesize_allreduce_signals_normalizes_host_allreduce():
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

    synthesized = _synthesize(P)
    host = _get_func(synthesized, "host_orch")
    stmts = _flatten_stmts(host.body)
    allreduces = [
        stmt.value
        for stmt in stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _OP_PLD_TENSOR_ALLREDUCE
    ]
    signal_windows = [
        stmt
        for stmt in stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _OP_PLD_TENSOR_WINDOW
        and stmt.var.name_hint.startswith("__allreduce_signal_")
    ]

    assert len(allreduces) == 1
    assert len(allreduces[0].args) == 2
    assert len(signal_windows) == 1
    assert _as_var(allreduces[0].args[1]).name_hint == signal_windows[0].var.name_hint


def test_synthesize_multicore_allreduce_signal_uses_core_lanes_and_bytes():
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
            data = pld.tensor.allreduce(data, core_num=4)
            return data

    synthesized = _synthesize(P)
    host = _get_func(synthesized, "host_orch")
    stmts = _flatten_stmts(host.body)
    window_stmt = next(
        stmt
        for stmt in stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _OP_PLD_TENSOR_WINDOW
        and stmt.var.name_hint.startswith("__allreduce_signal_")
    )
    alloc_stmt = next(
        stmt
        for stmt in stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _OP_PLD_TENSOR_ALLOC_WINDOW_BUFFER
        and stmt.var.name_hint.startswith("__allreduce_signal_buf_")
    )
    allreduce = next(
        stmt.value
        for stmt in stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _OP_PLD_TENSOR_ALLREDUCE
    )

    signal_type = window_stmt.var.type
    assert isinstance(signal_type, ir.DistributedTensorType)
    assert isinstance(signal_type.shape[1], ir.ConstInt)
    assert signal_type.shape[1].value == 4
    assert allreduce.kwargs["core_num"] == 4

    assert isinstance(alloc_stmt.value, ir.Call)
    alloc_size = alloc_stmt.value.args[0]
    assert isinstance(alloc_size, ir.Mul)
    assert isinstance(alloc_size.right, ir.ConstInt)
    assert alloc_size.right.value == pl.INT32.get_byte()
    assert isinstance(alloc_size.left, ir.Mul)
    assert isinstance(alloc_size.left.left, ir.Var)
    assert alloc_size.left.left.name_hint.startswith("__allreduce_signal_world_size_")
    assert isinstance(alloc_size.left.right, ir.ConstInt)
    assert alloc_size.left.right.value == 4


def test_implicit_allreduce_core_num_widening_sizes_signal_to_max():
    """Two implicit allreduces over the same data buffer with different
    core_num share ONE synthesized signal, sized to the widest core_num (the
    allow_wider_lanes contract in LowerHostTensorCollectives)."""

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
            a = pld.tensor.allreduce(data, core_num=1)
            b = pld.tensor.allreduce(data, core_num=4)
            return a, b

    result = _apply(P)
    host = _get_func(result, "host_orch")
    stmts = _flatten_stmts(host.body)
    signal_windows = [
        stmt
        for stmt in stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _OP_PLD_TENSOR_WINDOW
        and stmt.var.name_hint.startswith("__allreduce_signal_")
    ]
    allreduces = [
        stmt
        for stmt in stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _OP_PLD_TENSOR_ALLREDUCE
    ]
    assert len(signal_windows) == 1
    assert len(allreduces) == 2
    signal_type = signal_windows[0].var.type
    assert isinstance(signal_type, ir.DistributedTensorType)
    assert isinstance(signal_type.shape[1], ir.ConstInt)
    assert signal_type.shape[1].value == 4  # widened to the max core_num
    # Both calls reuse the one shared signal.
    signals = {_as_var(_as_call(stmt.value).args[1]).name_hint for stmt in allreduces}
    assert signals == {signal_windows[0].var.name_hint}


def test_synthesized_allreduce_signal_round_trips_after_materialization():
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

    materialized = _apply(P)
    printed = materialized.as_python()
    reparsed = cast(ir.Program, pl.parse(printed))
    host = _get_func(reparsed, "host_orch")
    stmts = _flatten_stmts(host.body)
    allocs = [
        stmt
        for stmt in stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _OP_PLD_TENSOR_ALLOC_WINDOW_BUFFER
        and stmt.var.name_hint.startswith("__allreduce_signal_buf_")
    ]
    windows = [
        stmt
        for stmt in stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _OP_PLD_TENSOR_WINDOW
        and stmt.var.name_hint.startswith("__allreduce_signal_")
    ]
    allreduces = [
        stmt.value
        for stmt in stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _OP_PLD_TENSOR_ALLREDUCE
    ]

    printed_ast = ast.parse(printed)
    alloc_call_nodes = [
        node
        for node in ast.walk(printed_ast)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "alloc_window_buffer"
    ]
    assert alloc_call_nodes
    for node in alloc_call_nodes:
        assert "name" in {keyword.arg for keyword in node.keywords}
    assert len(allocs) == 1
    alloc_call = _as_call(allocs[0].value)
    assert alloc_call.kwargs["name"] == allocs[0].var.name_hint
    assert len(windows) == 1
    window_call = _as_call(windows[0].value)
    assert _as_var(window_call.args[0]).name_hint == allocs[0].var.name_hint
    signal_type = windows[0].var.type
    assert isinstance(signal_type, ir.DistributedTensorType)
    assert len(signal_type.shape) == 2
    assert isinstance(signal_type.shape[0], ir.Var)
    assert signal_type.shape[0].name_hint.startswith("__allreduce_signal_world_size_")
    assert isinstance(signal_type.shape[1], ir.ConstInt)
    assert signal_type.shape[1].value == 1
    assert len(allreduces) == 1
    assert len(allreduces[0].args) == 2
    assert _as_var(allreduces[0].args[1]).name_hint == windows[0].var.name_hint


def test_implicit_allreduce_signal_names_are_program_unique():
    program = cast(
        ir.Program,
        pl.parse(
            textwrap.dedent(
                """
            @pl.program
            class P:
                @pl.function(type=pl.FunctionType.Orchestration)
                def chip_orch(self, data: pld.DistributedTensor[[256], pl.FP32]):
                    return data

                @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
                def host_orch_a(self):
                    data_buf = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
                    __allreduce_signal_world_size_0 = pld.world_size()
                    __allreduce_signal_buf_0 = pld.alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())
                    __allreduce_signal_0 = pld.window(
                        __allreduce_signal_buf_0,
                        [pld.world_size(), 1],
                        dtype=pl.INT32,
                    )
                    __allreduce_result_0 = pld.window(data_buf, [256], dtype=pl.FP32)
                    data = pld.window(data_buf, [256], dtype=pl.FP32)
                    for r in pl.range(pld.world_size()):
                        self.chip_orch(data, device=r)
                    data = pld.tensor.allreduce(data, __allreduce_signal_0, op=pld.ReduceOp.Sum)
                    data = pld.tensor.allreduce(data, op=pld.ReduceOp.Sum)
                    return data

                @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
                def host_orch_b(self):
                    data_buf_b = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
                    data = pld.window(data_buf_b, [256], dtype=pl.FP32)
                    for r in pl.range(pld.world_size()):
                        self.chip_orch(data, device=r)
                    data = pld.tensor.allreduce(data, op=pld.ReduceOp.Sum)
                    return data
            """
            )
        ),
    )

    # NOTE: deliberately NOT `_apply` (which runs ConvertToSSA first) — this
    # test pre-defines user vars named `__allreduce_*`, which SSA cannot rename
    # (reserved `__` delimiter in auto-name bases) and which are exactly what
    # the synthesized-name-uniqueness contract must dodge.
    result = cast(ir.Program, passes.materialize_comm_domain_scopes()(_synthesize(program)))
    hosts = [_get_func(result, "host_orch_a"), _get_func(result, "host_orch_b")]
    allreduce_signal_args = [
        _as_var(_as_call(stmt.value).args[1]).name_hint
        for host in hosts
        for stmt in _flatten_stmts(host.body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _OP_PLD_TENSOR_ALLREDUCE
    ]
    world_size_vars = [
        stmt.var.name_hint
        for host in hosts
        for stmt in _flatten_stmts(host.body)
        if isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint.startswith("__allreduce_signal_world_size_")
    ]
    signal_slots = [
        slot.base.name_hint
        for host in hosts
        for scope in _get_comm_domain_scopes(host)
        for slot in scope.slots
        if slot.base.name_hint.startswith("__allreduce_signal_buf_")
    ]

    assert allreduce_signal_args == [
        "__allreduce_signal_0",
        "__allreduce_signal_1",
        "__allreduce_signal_2",
    ]
    # One shared signal per data-buffer lineage (one per function here, since
    # each reduces a single buffer), hoisted to the top of the body:
    # host_orch_a's shared binding is __allreduce_signal_1 (skipping the
    # user-pre-used _0 names) and precedes the user's hand-written signal.
    assert world_size_vars == [
        "__allreduce_signal_world_size_1",
        "__allreduce_signal_world_size_0",
        "__allreduce_signal_world_size_2",
    ]
    assert signal_slots == [
        "__allreduce_signal_buf_1",
        "__allreduce_signal_buf_0",
        "__allreduce_signal_buf_2",
    ]
    assert len(signal_slots) == len(set(signal_slots))


def test_consecutive_implicit_allreduces_share_one_signal_slot():
    """Consecutive implicit allreduces over the same buffer share ONE
    synthesized signal slot (safe since the host builtin kernels self-clear
    their barrier cells after each call)."""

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
            data = pld.tensor.allreduce(data, op=pld.ReduceOp.Sum)
            return data

    result = _apply(P)
    host = _get_func(result, "host_orch")
    scopes = _get_comm_domain_scopes(host)
    assert len(scopes) == 1
    # Shared binding is hoisted to the top, so the signal buffer slot precedes data_buf.
    assert [slot.base.name_hint for slot in scopes[0].slots] == [
        "__allreduce_signal_buf_0",
        "data_buf__ssa_v0",
    ]
    allreduces = [
        _as_call(stmt.value)
        for stmt in _flatten_stmts(host.body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _OP_PLD_TENSOR_ALLREDUCE
    ]
    assert len(allreduces) == 2
    assert _as_var(allreduces[0].args[1]).name_hint == "__allreduce_signal_0"
    assert _as_var(allreduces[1].args[1]).name_hint == "__allreduce_signal_0"


def test_implicit_allreduce_inside_loop_uses_shared_signal():
    """An implicit-signal allreduce inside a for loop is accepted (previously
    rejected as a single-use signal) and reuses the buffer's one shared
    signal, hoisted outside the loop."""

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
            for it in pl.range(2):
                data = pld.tensor.allreduce(data, op=pld.ReduceOp.Sum)
            return data

    result = _apply(P)
    host = _get_func(result, "host_orch")
    signal_windows = [
        stmt
        for stmt in _flatten_stmts(host.body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _OP_PLD_TENSOR_WINDOW
        and stmt.var.name_hint.startswith("__allreduce_signal_")
    ]
    allreduces = [
        stmt
        for stmt in _flatten_stmts(host.body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _OP_PLD_TENSOR_ALLREDUCE
    ]
    # One shared signal hoisted to the top; the (single) in-loop allreduce reuses it.
    assert len(signal_windows) == 1
    assert len(allreduces) == 1
    assert _as_var(_as_call(allreduces[0].value).args[1]).name_hint == signal_windows[0].var.name_hint


def test_synthesize_allreduce_signals_reserves_existing_alloc_names():
    span = ir.Span.unknown()
    existing_alloc = dist_tensor_ops.alloc_window_buffer(
        16,
        name="__allreduce_signal_buf_0",
        span=span,
    )
    existing_buf = ir.Var("user_named_buf", existing_alloc.type, span)
    existing_assign = ir.AssignStmt(existing_buf, existing_alloc, span)

    data_type = ir.DistributedTensorType([ir.ConstInt(256, DataType.INT64, span)], DataType.FP32)
    data = ir.Var("data", data_type, span)
    allreduce = dist_tensor_ops.allreduce(data, op=ir.ReduceOp.Sum, span=span)
    allreduce_assign = ir.AssignStmt(ir.Var("data_out", allreduce.type, span), allreduce, span)

    host = ir.Function(
        "host_orch",
        [data],
        [],
        ir.SeqStmts([existing_assign, allreduce_assign], span),
        span,
        ir.FunctionType.Opaque,
        ir.Level.HOST,
        ir.Role.Orchestrator,
    )
    synthesized = _synthesize(ir.Program([host], "P", span))
    alloc_names = [
        stmt.value.kwargs["name"]
        for stmt in _flatten_stmts(_get_func(synthesized, "host_orch").body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _OP_PLD_TENSOR_ALLOC_WINDOW_BUFFER
    ]

    # Shared binding is hoisted to the top, so the synthesized alloc precedes the
    # user's pre-existing __allreduce_signal_buf_0 alloc.
    assert alloc_names == ["__allreduce_signal_buf_1", "__allreduce_signal_buf_0"]


def test_ssa_allreduce_result_keeps_source_window_lineage():
    """Post-SSA allreduce result Vars still resolve to the original data window."""

    program = cast(
        ir.Program,
        pl.parse(
            textwrap.dedent(
                """
                @pl.program
                class P:
                    @pl.function(type=pl.FunctionType.Orchestration)
                    def chip_orch(self, data: pld.DistributedTensor[[256], pl.FP32]):
                        return data

                    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
                    def host_orch(self):
                        data_buf = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
                        signal_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
                        data = pld.window(data_buf, [256], dtype=pl.FP32)
                        signal = pld.window(signal_buf, [pld.world_size(), 1], dtype=pl.INT32)
                        for r in pl.range(pld.world_size()):
                            self.chip_orch(data, device=r)
                        data_1 = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
                        data_2 = pld.tensor.allreduce(data_1, op=pld.ReduceOp.Sum)
                        return data_2
                """
            )
        ),
    )

    result = _apply(program)
    host = _get_func(result, "host_orch")
    scopes = _get_comm_domain_scopes(host)

    assert len(scopes) == 1
    # Shared signal binding is hoisted to the top of the body, so its slot precedes data_buf.
    assert [slot.base.name_hint for slot in scopes[0].slots] == [
        "__allreduce_signal_buf_0",
        "data_buf__ssa_v0",
        "signal_buf__ssa_v0",
    ]


def test_return_implicit_allreduce_is_lifted_for_host_lowering():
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
            return pld.tensor.allreduce(data, op=pld.ReduceOp.Sum)

    result = _apply(P)
    host = _get_func(result, "host_orch")
    stmts = _flatten_stmts(host.body)
    allreduce_assigns = [
        stmt
        for stmt in stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _OP_PLD_TENSOR_ALLREDUCE
    ]
    returns = [stmt for stmt in stmts if isinstance(stmt, ir.ReturnStmt)]

    assert len(allreduce_assigns) == 1
    assert allreduce_assigns[0].var.name_hint.startswith("__allreduce_result_")
    allreduce_call = _as_call(allreduce_assigns[0].value)
    assert len(allreduce_call.args) == 2
    assert _as_var(allreduce_call.args[1]).name_hint == "__allreduce_signal_0"
    _assert_rank2_signal_type(allreduce_call.args[1], "__allreduce_signal_world_size_0")
    assert len(returns) == 1
    assert isinstance(returns[0].value[0], ir.Var)
    assert returns[0].value[0] is allreduce_assigns[0].var

    scopes = _get_comm_domain_scopes(host)
    assert len(scopes) == 1
    # Shared signal binding is hoisted to the top of the body, so its slot precedes data_buf.
    assert [slot.base.name_hint for slot in scopes[0].slots] == [
        "__allreduce_signal_buf_0",
        "data_buf__ssa_v0",
    ]


def test_return_explicit_allreduce_is_lifted_for_host_lowering():
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[256], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            data = pld.window(data_buf, [256], dtype=pl.FP32)
            signal = pld.window(signal_buf, [pld.world_size(), 1], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, device=r)
            return pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)

    result = _apply(P)
    host = _get_func(result, "host_orch")
    stmts = _flatten_stmts(host.body)
    synthetic_assigns = [
        stmt
        for stmt in stmts
        if isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint.startswith("__allreduce_signal_")
    ]
    allreduce_assigns = [
        stmt
        for stmt in stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _OP_PLD_TENSOR_ALLREDUCE
    ]
    returns = [stmt for stmt in stmts if isinstance(stmt, ir.ReturnStmt)]

    assert synthetic_assigns == []
    assert len(allreduce_assigns) == 1
    assert allreduce_assigns[0].var.name_hint.startswith("__allreduce_result_")
    assert _as_var(_as_call(allreduce_assigns[0].value).args[1]).name_hint == "signal__ssa_v0"
    assert len(returns) == 1
    assert isinstance(returns[0].value[0], ir.Var)
    assert returns[0].value[0] is allreduce_assigns[0].var


def test_implicit_allreduce_eval_stmt_gets_signal():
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
            pld.tensor.allreduce(data, op=pld.ReduceOp.Sum)
            return 0

    result = _apply(P)
    host = _get_func(result, "host_orch")
    stmts = _flatten_stmts(host.body)
    allreduces = [
        stmt.expr
        for stmt in stmts
        if isinstance(stmt, ir.EvalStmt)
        and isinstance(stmt.expr, ir.Call)
        and stmt.expr.op.name == _OP_PLD_TENSOR_ALLREDUCE
    ]

    assert len(allreduces) == 1
    assert len(allreduces[0].args) == 2
    assert _as_var(allreduces[0].args[1]).name_hint == "__allreduce_signal_0"
    _assert_rank2_signal_type(allreduces[0].args[1], "__allreduce_signal_world_size_0")

    scopes = _get_comm_domain_scopes(host)
    assert len(scopes) == 1
    # Shared signal binding is hoisted to the top of the body, so its slot precedes data_buf.
    assert [slot.base.name_hint for slot in scopes[0].slots] == [
        "__allreduce_signal_buf_0",
        "data_buf__ssa_v0",
    ]


def test_explicit_allreduce_eval_stmt_keeps_user_signal():
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[256], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            data = pld.window(data_buf, [256], dtype=pl.FP32)
            signal = pld.window(signal_buf, [pld.world_size(), 1], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, device=r)
            pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            return 0

    result = _apply(P)
    host = _get_func(result, "host_orch")
    stmts = _flatten_stmts(host.body)
    synthetic_assigns = [
        stmt
        for stmt in stmts
        if isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint.startswith("__allreduce_signal_")
    ]
    allreduces = [
        stmt.expr
        for stmt in stmts
        if isinstance(stmt, ir.EvalStmt)
        and isinstance(stmt.expr, ir.Call)
        and stmt.expr.op.name == _OP_PLD_TENSOR_ALLREDUCE
    ]

    assert synthetic_assigns == []
    assert len(allreduces) == 1
    assert _as_var(allreduces[0].args[1]).name_hint == "signal__ssa_v0"


def test_implicit_allreduce_in_while_loop_uses_shared_signal():
    """An implicit-signal allreduce inside a while loop is accepted: ONE shared
    signal is synthesized (hoisted before the loop) and the in-loop call reuses
    it — safe because the host builtin kernels self-clear their barrier cells
    after each call."""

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
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, device=r)
            while True:
                data = pld.tensor.allreduce(data, op=pld.ReduceOp.Sum)
            return data

    synthesized = _synthesize(P)
    host = _get_func(synthesized, "host_orch")
    signal_windows = [
        stmt
        for stmt in _flatten_stmts(host.body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _OP_PLD_TENSOR_WINDOW
        and stmt.var.name_hint.startswith("__allreduce_signal_")
    ]
    allreduces = [
        stmt
        for stmt in _flatten_stmts(host.body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _OP_PLD_TENSOR_ALLREDUCE
    ]
    assert len(signal_windows) == 1
    assert len(allreduces) == 1
    assert _as_var(_as_call(allreduces[0].value).args[1]).name_hint == signal_windows[0].var.name_hint


def test_explicit_allreduce_in_loop_is_accepted():
    """An explicit signal is reusable across iterations, so a `for` loop is allowed."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[256], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            data = pld.window(data_buf, [256], dtype=pl.FP32)
            signal = pld.window(signal_buf, [pld.world_size(), 1], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, device=r)
            for _ in pl.range(2):
                data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            return data

    # An explicit signal needs no synthesis, and the lowered kernel restores its
    # cells to zero before returning, so carrying it across iterations is safe.
    _apply(P)


def test_explicit_allreduce_in_while_loop_is_accepted():
    """Same as the `for` case: only a synthesized signal is loop-bound."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[256], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            data = pld.window(data_buf, [256], dtype=pl.FP32)
            signal = pld.window(signal_buf, [pld.world_size(), 1], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, device=r)
            while True:
                data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            return data

    # An explicit signal needs no synthesis, and the lowered kernel restores its
    # cells to zero before returning, so carrying it across iterations is safe.
    _apply(P)


def test_all_to_all_v_signal_and_recv_counts_inherit_data_comm_domain():
    """signal and recv_counts (both device-descriptor-less) each register their
    own CollectiveConsumer entry sharing all_to_all_v's target alloc, so both
    inherit target's device coverage — send_counts does not (its coverage comes
    from its own dispatch site, like symmetric all_to_all's `input`).

    chip_orch deliberately does NOT take `signal`/`recv` as params (unlike the
    lowering-rule tests) — if it did, the per-rank dispatch loop would give
    them their own device descriptors directly, and this test would pass even
    with the two new CollectiveConsumer entries removed. Matches
    test_allreduce_signal_inherits_data_comm_domain's discipline of leaving
    the signal-like arg out of the dispatch site so only the collective's own
    inheritance mechanism can supply its coverage.
    """

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            inp: pld.DistributedTensor[[8, 64], pl.FP32],
            data: pld.DistributedTensor[[8, 64], pl.FP32],
            counts: pld.DistributedTensor[[4, 1], pl.INT32],
        ):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            input_buf = pld.alloc_window_buffer(8 * 64 * pl.FP32.get_byte())
            data_buf = pld.alloc_window_buffer(8 * 64 * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            counts_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            recv_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            inp = pld.window(input_buf, [8, 64], dtype=pl.FP32)
            data = pld.window(data_buf, [8, 64], dtype=pl.FP32)
            counts = pld.window(counts_buf, [4, 1], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(inp, data, counts, device=r)
            signal = pld.window(signal_buf, [4, 1], dtype=pl.INT32)
            recv = pld.window(recv_buf, [4, 1], dtype=pl.INT32)
            pld.tensor.all_to_all_v(inp, data, signal, counts, recv)
            return 0

    result = _apply(P)
    host = _get_func(result, "host_orch")
    scopes = _get_comm_domain_scopes(host)
    assert len(scopes) == 1
    _assert_scope_fields(
        scopes[0],
        [],
        [
            _expected_slot("input_buf", _mul(8 * 64, 4)),
            _expected_slot("data_buf", _mul(8 * 64, 4)),
            _expected_slot("signal_buf", _mul(4, 4)),
            _expected_slot("counts_buf", _mul(4, 4)),
            _expected_slot("recv_buf", _mul(4, 4)),
        ],
    )


def test_all_to_all_v_in_loop_is_rejected():
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            inp: pld.DistributedTensor[[8, 64], pl.FP32],
            data: pld.DistributedTensor[[8, 64], pl.FP32],
            sig: pld.DistributedTensor[[4, 1], pl.INT32],
            counts: pld.DistributedTensor[[4, 1], pl.INT32],
            recv: pld.DistributedTensor[[4, 1], pl.INT32],
        ):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            input_buf = pld.alloc_window_buffer(8 * 64 * pl.FP32.get_byte())
            data_buf = pld.alloc_window_buffer(8 * 64 * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            counts_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            recv_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            inp = pld.window(input_buf, [8, 64], dtype=pl.FP32)
            data = pld.window(data_buf, [8, 64], dtype=pl.FP32)
            signal = pld.window(signal_buf, [4, 1], dtype=pl.INT32)
            counts = pld.window(counts_buf, [4, 1], dtype=pl.INT32)
            recv = pld.window(recv_buf, [4, 1], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(inp, data, signal, counts, recv, device=r)
            for _ in pl.range(2):
                data = pld.tensor.all_to_all_v(inp, data, signal, counts, recv)
            return 0

    with pytest.raises(ValueError, match="all_to_all_v is not supported inside a for/while loop"):
        _apply(P)


def test_all_to_all_v_in_while_loop_is_rejected():
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            inp: pld.DistributedTensor[[8, 64], pl.FP32],
            data: pld.DistributedTensor[[8, 64], pl.FP32],
            sig: pld.DistributedTensor[[4, 1], pl.INT32],
            counts: pld.DistributedTensor[[4, 1], pl.INT32],
            recv: pld.DistributedTensor[[4, 1], pl.INT32],
        ):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            input_buf = pld.alloc_window_buffer(8 * 64 * pl.FP32.get_byte())
            data_buf = pld.alloc_window_buffer(8 * 64 * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            counts_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            recv_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            inp = pld.window(input_buf, [8, 64], dtype=pl.FP32)
            data = pld.window(data_buf, [8, 64], dtype=pl.FP32)
            signal = pld.window(signal_buf, [4, 1], dtype=pl.INT32)
            counts = pld.window(counts_buf, [4, 1], dtype=pl.INT32)
            recv = pld.window(recv_buf, [4, 1], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(inp, data, signal, counts, recv, device=r)
            while True:
                data = pld.tensor.all_to_all_v(inp, data, signal, counts, recv)
            return 0

    with pytest.raises(ValueError, match="all_to_all_v is not supported inside a for/while loop"):
        _apply(P)


def test_nested_explicit_allreduce_expression_is_rejected():
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[256], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            data = pld.window(data_buf, [256], dtype=pl.FP32)
            signal = pld.window(signal_buf, [4], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, device=r)
            wrapped = (pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum),)
            return wrapped

    with pytest.raises(ValueError, match="must be a direct assignment"):
        _apply(P)


def test_nested_implicit_allreduce_expression_is_rejected():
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
            wrapped = (pld.tensor.allreduce(data, op=pld.ReduceOp.Sum),)
            return wrapped

    with pytest.raises(ValueError, match="must be a direct assignment"):
        _apply(P)


# ---------------------------------------------------------------------------
# Single alloc / explicit ConstInt subset
# ---------------------------------------------------------------------------


def test_single_alloc_subset_const_int_devices():
    """Two separate ``device=0`` / ``device=1`` dispatches ⇒ subset {0,1}."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[256], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            buf = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            data = pld.window(buf, [256], dtype=pl.FP32)
            self.chip_orch(data, device=0)
            self.chip_orch(data, device=1)
            return 0

    result = _apply(P)
    host = _get_func(result, "host_orch")
    # Two ConstInt dispatches contribute {0} and {1}; merged into subset {0,1}
    # over a single ``buf`` slot.
    scopes = _get_comm_domain_scopes(host)
    assert len(scopes) == 1
    _assert_scope_fields(scopes[0], [0, 1], [_expected_slot("buf", _mul(256, 4))])


# ---------------------------------------------------------------------------
# Single alloc / bounded loop
# ---------------------------------------------------------------------------


def test_single_alloc_bounded_loop_devices():
    """``for r in pl.range(2)`` + ``device=r`` ⇒ subset {0, 1}."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[256], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            buf = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            data = pld.window(buf, [256], dtype=pl.FP32)
            for r in pl.range(2):
                self.chip_orch(data, device=r)
            return 0

    result = _apply(P)
    host = _get_func(result, "host_orch")
    # ``pl.range(2)`` expands the induction-var descriptor to subset {0, 1}.
    scopes = _get_comm_domain_scopes(host)
    assert len(scopes) == 1
    _assert_scope_fields(scopes[0], [0, 1], [_expected_slot("buf", _mul(256, 4))])


# ---------------------------------------------------------------------------
# Two allocs / same descriptor → one scope, two slots in alloc order
# ---------------------------------------------------------------------------


def test_two_allocs_same_descriptor_one_group():
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            data: pld.DistributedTensor[[256], pl.FP32],
            signal: pld.DistributedTensor[[8], pl.INT32],
        ):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            buf_data = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            buf_signal = pld.alloc_window_buffer(8 * pl.INT32.get_byte())
            data = pld.window(buf_data, [256], dtype=pl.FP32)
            signal = pld.window(buf_signal, [8], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, signal, device=r)
            return 0

    result = _apply(P)
    host = _get_func(result, "host_orch")
    # Both allocs are dispatched over the same world_size loop ⇒ identical kAll
    # descriptor ⇒ a single scope whose slots follow source/alloc order
    # (buf_data, then buf_signal) per Phase-6 clustering.
    scopes = _get_comm_domain_scopes(host)
    assert len(scopes) == 1
    _assert_scope_fields(
        scopes[0],
        [],  # kAll
        [_expected_slot("buf_data", _mul(256, 4)), _expected_slot("buf_signal", _mul(8, 4))],
    )


# ---------------------------------------------------------------------------
# Two allocs / different descriptors → two nested scopes
# ---------------------------------------------------------------------------


def test_two_allocs_different_descriptors_two_groups():
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch_a(self, a: pld.DistributedTensor[[256], pl.FP32]):
            return a

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch_b(self, b: pld.DistributedTensor[[256], pl.FP32]):
            return b

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            buf_a = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            buf_b = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            a = pld.window(buf_a, [256], dtype=pl.FP32)
            b = pld.window(buf_b, [256], dtype=pl.FP32)
            self.chip_orch_a(a, device=0)
            self.chip_orch_a(a, device=1)
            self.chip_orch_b(b, device=2)
            self.chip_orch_b(b, device=3)
            return 0

    result = _apply(P)
    host = _get_func(result, "host_orch")
    # buf_a is dispatched to {0,1}; buf_b to {2,3}. Distinct descriptors ⇒ two
    # nested scopes. The pass walks allocs in source order and opens a domain
    # on first descriptor mismatch, so scope order follows alloc order:
    # outermost = buf_a, innermost = buf_b.
    scopes = _get_comm_domain_scopes(host)
    assert len(scopes) == 2
    _assert_scope_fields(scopes[0], [0, 1], [_expected_slot("buf_a", _mul(256, 4))])
    _assert_scope_fields(scopes[1], [2, 3], [_expected_slot("buf_b", _mul(256, 4))])


def test_four_allocs_three_descriptors_three_groups():
    """Regression for the Phase-6 clustering fix: a linear scan of `pending`
    per alloc would still pass with two groups, but a third distinct
    descriptor exercises the third `pending` slot the map-based lookup must
    also resolve correctly (not just append-and-never-find). `buf_d` reuses
    `buf_c`'s descriptor ({4, 5}) so `desc_to_index.find` must also succeed on
    a *nonzero* index (index 2, not just index 0 as the two-group test above
    already covers) and route `buf_d` into `pending[2]` instead of appending a
    fourth, spurious domain."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch_a(self, a: pld.DistributedTensor[[256], pl.FP32]):
            return a

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch_b(self, b: pld.DistributedTensor[[256], pl.FP32]):
            return b

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch_c(
            self, c: pld.DistributedTensor[[256], pl.FP32], d: pld.DistributedTensor[[256], pl.FP32]
        ):
            return c

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            buf_a = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            buf_b = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            buf_c = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            buf_d = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            a = pld.window(buf_a, [256], dtype=pl.FP32)
            b = pld.window(buf_b, [256], dtype=pl.FP32)
            c = pld.window(buf_c, [256], dtype=pl.FP32)
            d = pld.window(buf_d, [256], dtype=pl.FP32)
            self.chip_orch_a(a, device=0)
            self.chip_orch_a(a, device=1)
            self.chip_orch_b(b, device=2)
            self.chip_orch_b(b, device=3)
            self.chip_orch_c(c, d, device=4)
            self.chip_orch_c(c, d, device=5)
            return 0

    result = _apply(P)
    host = _get_func(result, "host_orch")
    scopes = _get_comm_domain_scopes(host)
    assert len(scopes) == 3
    _assert_scope_fields(scopes[0], [0, 1], [_expected_slot("buf_a", _mul(256, 4))])
    _assert_scope_fields(scopes[1], [2, 3], [_expected_slot("buf_b", _mul(256, 4))])
    _assert_scope_fields(
        scopes[2],
        [4, 5],
        [_expected_slot("buf_c", _mul(256, 4)), _expected_slot("buf_d", _mul(256, 4))],
    )


# ---------------------------------------------------------------------------
# Single alloc / multiple views share the same WindowBuffer instance
# ---------------------------------------------------------------------------


def test_multi_view_per_alloc_shares_wb_instance():
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            v1: pld.DistributedTensor[[256], pl.FP32],
            v2: pld.DistributedTensor[[256], pl.FP32],
        ):
            return v1

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            buf = pld.alloc_window_buffer(512 * pl.FP32.get_byte())
            view_a = pld.window(buf, [256], dtype=pl.FP32)
            view_b = pld.window(buf, [256], dtype=pl.FP32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(view_a, view_b, device=r)
            return 0

    result = _apply(P)
    host = _get_func(result, "host_orch")
    types = _view_var_types(host)
    assert len(types) == 2
    wb_a = types[0].window_buffer
    wb_b = types[1].window_buffer
    assert wb_a is not None and wb_b is not None
    # Both views materialise the same alloc → identical WindowBuffer shared_ptr.
    assert wb_a is wb_b
    # And that same WindowBuffer is the (single) slot of the (single) scope.
    scopes = _get_comm_domain_scopes(host)
    assert len(scopes) == 1
    assert len(scopes[0].slots) == 1
    assert scopes[0].slots[0] is wb_a


# ---------------------------------------------------------------------------
# chip_orch param types remain nullopt (host_orch only is rewritten)
# ---------------------------------------------------------------------------


def test_chip_orch_param_types_keep_window_buffer_nullopt():
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[256], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            buf = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            data = pld.window(buf, [256], dtype=pl.FP32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, device=r)
            return 0

    result = _apply(P)
    chip = _get_func(result, "chip_orch")
    # The param annotation came from the user; its DistributedTensorType
    # should carry no window_buffer back-reference even after the pass runs.
    assert len(chip.params) == 1
    pt = chip.params[0].type
    assert isinstance(pt, ir.DistributedTensorType)
    assert pt.window_buffer is None


# ---------------------------------------------------------------------------
# Dead alloc — alloc with no pld.tensor.window materialisation
# ---------------------------------------------------------------------------


def test_dead_alloc_no_window_materialisation_raises():
    """An alloc with no ``pld.tensor.window`` view is a dead allocation.

    Phase-3 sanity check (source ``CHECK(!allocs_with_windows[...].empty())``,
    doc "Sanity checks" bullet 1): downstream codegen would have nothing to
    point a comm-domain buffer slot at, so the pass rejects it. This is a
    distinct branch from ``test_dead_alloc_no_dispatch_raises`` (which has a
    view but no consuming dispatch).
    """

    @pl.program
    class P:
        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            buf = pld.alloc_window_buffer(256 * pl.FP32.get_byte())  # noqa: F841  # never windowed
            return 0

    with pytest.raises(pypto.InternalError, match=r"no pld\.tensor\.window materialisation"):
        _apply(P)


# ---------------------------------------------------------------------------
# Dead alloc — alloc + window but no dispatch consumer
# ---------------------------------------------------------------------------


def test_dead_alloc_no_dispatch_raises():
    @pl.program
    class P:
        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            buf = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            _ = pld.window(buf, [256], dtype=pl.FP32)
            return 0

    with pytest.raises(pypto.InternalError, match="not consumed by any chip_orch dispatch"):
        _apply(P)


# ---------------------------------------------------------------------------
# Unsupported device= — induction var over a non-unit-step loop
# ---------------------------------------------------------------------------


def test_non_unit_step_device_loop_raises():
    """``device=r`` over ``pl.range(0, 4, 2)`` is rejected.

    The device resolver only supports unit-step ``pl.range`` induction vars
    (source ``CHECK(step == 1)``, doc device-descriptor table "other ⇒
    ValueError"). A stride-2 loop has no well-defined contiguous coverage, so
    the pass raises rather than guessing.
    """

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[256], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            buf = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            data = pld.window(buf, [256], dtype=pl.FP32)
            for r in pl.range(0, 4, 2):
                self.chip_orch(data, device=r)
            return 0

    with pytest.raises(pypto.InternalError, match="non-unit-step loop is not supported"):
        _apply(P)


# ---------------------------------------------------------------------------
# Idempotence — running the pass twice produces an equivalent program
# ---------------------------------------------------------------------------


def test_idempotent():
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[256], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            buf = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            data = pld.window(buf, [256], dtype=pl.FP32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, device=r)
            return 0

    first = _apply(P)
    second = passes.materialize_comm_domain_scopes()(first)
    ir.assert_structural_equal(first, second)
    first_host = _get_func(first, "host_orch")
    second_host = _get_func(second, "host_orch")
    first_scopes = _get_comm_domain_scopes(first_host)
    second_scopes = _get_comm_domain_scopes(second_host)
    assert len(first_scopes) == 1
    assert len(second_scopes) == 1
    # Same device coverage; same number of slots.
    assert list(first_scopes[0].devices) == list(second_scopes[0].devices)
    assert len(first_scopes[0].slots) == len(second_scopes[0].slots)


# ---------------------------------------------------------------------------
# Programs without any pld.tensor.alloc_window_buffer pass straight through
# ---------------------------------------------------------------------------


def test_no_alloc_window_buffer_no_op():
    @pl.program
    class Before:
        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, x: pl.Tensor[[64], pl.FP32]):
            return x

    After = _apply(Before)
    # No alloc_window_buffer chains ⇒ the pass emits no scope wrapping and
    # rewrites nothing, so the program is unchanged.
    ir.assert_structural_equal(After, Before)


# ---------------------------------------------------------------------------
# Loop-bound through SSA temp (regression for the second N4 bug)
# ---------------------------------------------------------------------------


def test_loop_bound_via_assigned_temp_world_size():
    """``n = pld.world_size(); for r in pl.range(n): ... device=r`` ⇒ kAll.

    Mirrors the post-ConvertToSSA / NormalizeStmtStructure shape where
    ``pl.range(pld.world_size())`` has been CSE-hoisted into a named temp.
    The pass must follow the AssignStmt def chain back to the
    ``pld.system.world_size`` Call, otherwise the dispatch is rejected.
    """

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[256], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            buf = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            data = pld.window(buf, [256], dtype=pl.FP32)
            n = pld.world_size()
            for r in pl.range(n):
                self.chip_orch(data, device=r)
            return 0

    result = _apply(P)
    host = _get_func(result, "host_orch")
    scopes = _get_comm_domain_scopes(host)
    assert len(scopes) == 1
    assert list(scopes[0].devices) == [], "world_size loop bound must resolve to kAll"


def test_loop_bound_via_assigned_temp_const_int():
    """``n = 2; for r in pl.range(n): ... device=r`` ⇒ subset {0, 1}.

    Same indirection as the world_size case but with a ConstInt at the
    end of the def chain — exercises the integer-bound branch of
    ``UnwrapStopExpr``.
    """

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[256], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            buf = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            data = pld.window(buf, [256], dtype=pl.FP32)
            n = 2
            for r in pl.range(n):
                self.chip_orch(data, device=r)
            return 0

    result = _apply(P)
    host = _get_func(result, "host_orch")
    scopes = _get_comm_domain_scopes(host)
    assert len(scopes) == 1
    assert list(scopes[0].devices) == [0, 1]


# ---------------------------------------------------------------------------
# CommDomainScopesMaterialized property verifier
# ---------------------------------------------------------------------------


def _build_pass_output_with_two_groups() -> ir.Program:
    """Run the pass on a 2-domain program; return its (uniqueness-correct) output."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[256], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            buf_a = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            buf_b = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
            data_a = pld.window(buf_a, [256], dtype=pl.FP32)
            data_b = pld.window(buf_b, [256], dtype=pl.FP32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data_a, device=r)
            self.chip_orch(data_b, device=0)
            return 0

    return _apply(P)


def test_verifier_passes_on_pass_output():
    """Verifier emits no errors on the pass's own output (slot-uniqueness holds)."""
    program = _build_pass_output_with_two_groups()
    host = _get_func(program, "host_orch")
    assert len(_get_comm_domain_scopes(host)) == 2

    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.CommDomainScopesMaterialized)
    diagnostics = passes.PropertyVerifierRegistry.verify(props, program)
    errors = [d for d in diagnostics if d.severity == passes.DiagnosticSeverity.Error]
    assert errors == []


def test_verifier_flags_duplicate_slot_across_scopes():
    """A WindowBuffer reused across two CommDomainScopeStmts is rejected with a clear error."""
    program = _build_pass_output_with_two_groups()
    host = _get_func(program, "host_orch")
    outer, inner = _get_comm_domain_scopes(host)

    # Build a sibling scope that reuses the outer scope's slot while the outer
    # still owns it. The body is the original (substituted) body lifted out
    # from under ``inner`` — it's only present to satisfy the ScopeStmt ctor;
    # the verifier only inspects ``slots_``.
    duplicated = ir.CommDomainScopeStmt(
        list(outer.devices),
        [outer.slots[0]],
        "comm_d_dup",
        body=inner.body,
        span=outer.span,
    )

    # Splice the duplicate into the function body in place of the original
    # scope chain so the IR carries both ``outer`` (with the slot) and
    # ``duplicated`` (reusing it).
    bad_body = ir.SeqStmts([outer, duplicated], outer.span)
    bad_host_func = ir.Function(
        host.name,
        list(host.params),
        list(host.return_types),
        bad_body,
        host.span,
        type=host.func_type,
        level=host.level,
        role=host.role,
    )
    new_functions = [bad_host_func if f.name == host.name else f for f in program.functions.values()]
    bad_program = ir.Program(new_functions, program.name, program.span)

    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.CommDomainScopesMaterialized)
    diagnostics = passes.PropertyVerifierRegistry.verify(props, bad_program)
    errors = [d for d in diagnostics if d.severity == passes.DiagnosticSeverity.Error]
    assert len(errors) == 1
    assert "appears in multiple CommDomainScopeStmts" in errors[0].message
    assert errors[0].rule_name == "CommDomainScopesMaterialized"


# ---------------------------------------------------------------------------
# Window declaration capacity checks
# ---------------------------------------------------------------------------


def _comm_domain_errors(program: ir.Program) -> list:
    """Run the property verifier and return its error diagnostics."""
    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.CommDomainScopesMaterialized)
    diagnostics = passes.PropertyVerifierRegistry.verify(props, program)
    return [d for d in diagnostics if d.severity == passes.DiagnosticSeverity.Error]


@pytest.mark.parametrize("op_name", ["put_async", "get_async"])
def test_rdma_event_requests_one_registered_device_domain(op_name):
    # Text keeps the operator parameterized; both programs are independently
    # authored @pl.program classes, with no expected IR derived from the result.
    Before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, dst: pld.DistributedTensor[[16], pl.FP32],
               src: pld.DistributedTensor[[16], pl.FP32], peer: pl.Scalar[pl.INT32]):
        s = pld.system.make_session(pld.get_comm_ctx(src), engine=pld.CommEngine.RDMA)
        out, event = pld.tensor.{op_name}(dst, peer, src, s)
        pld.system.defer_wait_event(event, s)

    @pl.function(type=pl.FunctionType.Orchestration)
    def chip(self, dst: pld.DistributedTensor[[16], pl.FP32],
             src: pld.DistributedTensor[[16], pl.FP32]):
        self.kernel(dst, src, 1)

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host_orch(self):
        a = pld.alloc_window_buffer(64)
        b = pld.alloc_window_buffer(64)
        x = pld.window(a, [16], dtype=pl.FP32)
        y = pld.window(b, [16], dtype=pl.FP32)
        self.chip(x, y, device=0)
""")
    Expected = pl.parse_program(f"""
@pl.program
class Expected:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, dst: pld.DistributedTensor[[16], pl.FP32],
               src: pld.DistributedTensor[[16], pl.FP32], peer: pl.Scalar[pl.INT32]):
        s = pld.system.make_session(pld.get_comm_ctx(src), engine=pld.CommEngine.RDMA)
        out, event = pld.tensor.{op_name}(dst, peer, src, s)
        pld.system.defer_wait_event(event, s)

    @pl.function(type=pl.FunctionType.Orchestration)
    def chip(self, dst: pld.DistributedTensor[[16], pl.FP32],
             src: pld.DistributedTensor[[16], pl.FP32]):
        self.kernel(dst, src, 1)

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host_orch(self):
        with pl._dump.comm_domain(
            name="comm_d0", devices=[0], engines=["rdma"],
            slots=[
                pl._dump.window_buffer("a__ssa_v0_window", base="a__ssa_v0", size=64,
                                       memory_source="device"),
                pl._dump.window_buffer("b__ssa_v0_window", base="b__ssa_v0", size=64,
                                       memory_source="device"),
            ],
        ):
            a__ssa_v0: pl.Ptr = pl._dump.alloc_window_buffer(64, name="a")
            b__ssa_v0: pl.Ptr = pl._dump.alloc_window_buffer(64, name="b")
            x = pl._dump.call(
                "pld.tensor.window", [a__ssa_v0, [16]],
                pld.DistributedTensor[[16], pl.FP32, pl._dump.window_ref("a__ssa_v0_window")],
                kwargs={{"dtype": pl.FP32}},
            )
            y = pl._dump.call(
                "pld.tensor.window", [b__ssa_v0, [16]],
                pld.DistributedTensor[[16], pl.FP32, pl._dump.window_ref("b__ssa_v0_window")],
                kwargs={{"dtype": pl.FP32}},
            )
            self.chip(x, y, worker=0)
""")
    After = _apply(Before)
    ir.assert_structural_equal(After, Expected)


def _build_async_window_program(
    op_name: str,
    dst_window_bytes: int,
    src_window_bytes: int,
    engine: str = "URMA",
) -> ir.Program:
    """``host_orch -> chip_orch -> InCore kernel`` with two window views.

    The parsed source lets the op name and byte counts be parameters. The
    window-view capacity invariant is checked at materialization, independent of
    which op (sync or async) consumes the views.
    """
    call = f"pld.tensor.{op_name}(dst, peer, src)"
    if op_name.endswith("_async"):
        remote = "dst" if op_name == "put_async" else "src"
        call = (
            f"s = pld.system.make_session(pld.get_comm_ctx({remote}), engine=pld.CommEngine.{engine})\n"
            f"                    out, event = pld.tensor.{op_name}(dst, peer, src, s)\n"
            "                    pld.system.defer_wait_event(event, s)"
        )
    return pl.parse_program(
        textwrap.dedent(
            f"""
            @pl.program
            class P:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    dst: pld.DistributedTensor[[16], pl.FP32],
                    src: pld.DistributedTensor[[16], pl.FP32],
                    peer: pl.Scalar[pl.INT32],
                ):
                    {call}

                @pl.function(type=pl.FunctionType.Orchestration)
                def chip(
                    self,
                    dst: pld.DistributedTensor[[16], pl.FP32],
                    src: pld.DistributedTensor[[16], pl.FP32],
                ):
                    self.kernel(dst, src, 1)

                @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
                def host_orch(self):
                    a = pld.alloc_window_buffer({dst_window_bytes})
                    b = pld.alloc_window_buffer({src_window_bytes})
                    x = pld.window(a, [16], dtype=pl.FP32)
                    y = pld.window(b, [16], dtype=pl.FP32)
                    self.chip(x, y, device=0)
            """
        )
    )


@pytest.mark.parametrize("explicit_layout", [False, True])
def test_materialized_program_text_roundtrip(explicit_layout):
    """Print and parse a complete program without re-running any lowering pass."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, x: pld.DistributedTensor[[4], pl.FP32]):
            return x

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, n: pl.Scalar[pl.INDEX]):
            size = n * 4
            buf = pld.alloc_window_buffer(size)
            other_buf = pld.alloc_window_buffer(16)
            x = pld.window(buf, [4], dtype=pl.FP32)
            alias = pld.window(buf, [4], dtype=pl.FP32)
            other = pld.window(other_buf, [4], dtype=pl.FP32)
            for r in pl.range(2):
                self.chip(x, device=r)
                self.chip(alias, device=r)
            self.chip(other, device=2)
            return 0

    ir.assert_structural_equal(P, pl.parse(ir.python_print(P, format=False)))
    original = _apply(P)
    printed = ir.python_print(original, format=False, explicit_layout=explicit_layout)
    restored = pl.parse_program(printed)
    ir.assert_structural_equal(original, restored)
    assert ir.structural_hash(original) == ir.structural_hash(restored)
    scopes = _get_comm_domain_scopes(_get_func(restored, "host"))
    views = _view_var_types(_get_func(restored, "host"))
    assert [list(scope.devices) for scope in scopes] == [[0, 1], [2]]
    assert views[0].window_buffer is views[1].window_buffer is scopes[0].slots[0]
    assert views[2].window_buffer is scopes[1].slots[0]
    assert views[0].window_buffer is not views[2].window_buffer


def test_explicit_comm_domain_metadata_roundtrip():
    """Restore explicitly recorded metadata, including values not inferred by the pass."""
    original = pl.parse_program("""
import pypto.language as pl
import pypto.language.distributed as pld

@pl.program
class P:
    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host(self):
        with pl._dump.comm_domain(
            name="saved_domain", devices=[],
            slots=[pl._dump.window_buffer(7, "buf", 16, load_from_host=True, store_to_host=True)],
            attrs={"saved_metadata": True},
        ):
            buf: pl.Ptr = pld.alloc_window_buffer(16)
            x: pld.DistributedTensor[
                [4], pl.FP32, pl._dump.window_ref(7)
            ] = pld.window(buf, [4], dtype=pl.FP32)
            return x
""")
    restored = pl.parse_program(ir.python_print(original, format=False))
    ir.assert_structural_equal(original, restored)
    assert ir.structural_hash(original) == ir.structural_hash(restored)
    scope = _get_comm_domain_scopes(_get_func(restored, "host"))[0]
    assert scope.name_hint == "saved_domain"
    assert list(scope.devices) == []
    assert scope.attrs == {"saved_metadata": True}
    assert scope.slots[0].load_from_host is True
    assert scope.slots[0].store_to_host is True
    assert _view_var_types(_get_func(restored, "host"))[0].window_buffer is scope.slots[0]


def test_signature_window_reference_resolves_body_allocation():
    """The complete function supplies definitions referenced by its signature."""
    original = pl.parse_program("""
@pl.program
class P:
    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host(self, x: pld.DistributedTensor[
        [4], pl.FP32, pl.TensorView(stride=[2]), pl._dump.window_ref("input_window")
    ]):
        with pl._dump.comm_domain(name="saved", devices=[0], slots=[
            pl._dump.window_buffer("input_window", base="buf", size=32)
        ]):
            buf: pl.Ptr = pld.alloc_window_buffer(32)
            return x
""")
    restored = pl.parse_program(ir.python_print(original, format=False))
    ir.assert_structural_equal(original, restored)
    host = _get_func(restored, "host")
    scope = _get_comm_domain_scopes(host)[0]
    param_type = host.params[0].type
    assert isinstance(param_type, ir.DistributedTensorType)
    assert param_type.window_buffer is scope.slots[0]
    assert param_type.tensor_view is not None
    stride = param_type.tensor_view.stride[0]
    assert isinstance(stride, ir.ConstInt)
    assert stride.value == 2
    assert isinstance(scope.body, ir.SeqStmts)
    assert isinstance(scope.body.stmts[0], ir.AssignStmt)
    assert scope.slots[0].base is scope.body.stmts[0].var


def test_unused_window_slot_and_body_local_scope_attr_roundtrip():
    """Slots define window identities independently of whether a tensor uses them."""
    original = pl.parse_program("""
@pl.program
class P:
    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host(self):
        with pl._dump.comm_domain(
            name="saved", devices=[0], slots=[pl._dump.window_buffer(0, "buf", size)],
            attrs={"saved_size": size},
        ):
            size: pl.Scalar[pl.INDEX] = 16
            buf: pl.Ptr = pld.alloc_window_buffer(size)
            return 0
""")
    restored = pl.parse_program(ir.python_print(original, format=False))
    ir.assert_structural_equal(original, restored)
    assert ir.structural_hash(original) == ir.structural_hash(restored)
    scope = _get_comm_domain_scopes(_get_func(restored, "host"))[0]
    assert scope.attrs["saved_size"] is scope.slots[0].size


def test_undefined_window_reference_is_rejected():
    """An absent definition cannot be repaired by silently rerunning a pass."""
    with pytest.raises(ParserTypeError, match="Undefined window_buffer ID 9"):
        pl.parse_program("""
@pl.program
class P:
    @pl.function
    def f(self, x: pld.DistributedTensor[[4], pl.FP32, pl._dump.window_ref(9)]):
        return x
""")


def test_named_windows_preserve_distinct_identity_with_shared_base():
    """Window labels identify objects, not their base allocation or slot index."""
    original = pl.parse_program("""
@pl.program
class P:
    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host(self):
        with pl._dump.comm_domain(name="saved", devices=[0], slots=[
            pl._dump.window_buffer("first", base="buf", size=16),
            pl._dump.window_buffer("second", base="buf", size=16),
        ]):
            buf: pl.Ptr = pl._dump.alloc_window_buffer(16, name="buf")
            x = pl._dump.call("pld.tensor.window", [buf, [4]],
                pld.DistributedTensor[[4], pl.FP32, pl._dump.window_ref("first")],
                kwargs={"dtype": pl.FP32})
            y = pl._dump.call("pld.tensor.window", [buf, [4]],
                pld.DistributedTensor[[4], pl.FP32, pl._dump.window_ref("second")],
                kwargs={"dtype": pl.FP32})
            return x, y
""")
    printed = ir.python_print(original, format=False)
    assert 'window_buffer("buf_window", base="buf", size=16' in printed
    assert 'window_buffer("buf_window_1", base="buf", size=16' in printed
    restored = pl.parse_program(printed)
    ir.assert_structural_equal(original, restored)
    assert ir.structural_hash(original) == ir.structural_hash(restored)
    assert ir.python_print(restored, format=False) == printed
    host = _get_func(restored, "host")
    first, second = _get_comm_domain_scopes(host)[0].slots
    assert first is not second
    assert first.base is second.base
    x_type, y_type = _view_var_types(host)
    assert x_type.window_buffer is first
    assert y_type.window_buffer is second


@pytest.mark.parametrize(
    ("slots", "reference", "message"),
    [
        ('pl._dump.window_buffer("known", base="buf", size=16)', '"missing"', "Undefined window_buffer"),
        (
            'pl._dump.window_buffer("same", base="buf", size=16), '
            'pl._dump.window_buffer("same", base="buf", size=32)',
            '"same"',
            "Conflicting window_buffer descriptors",
        ),
        ('pl._dump.window_buffer("", base="buf", size=16)', '""', "non-empty string"),
        ('pl._dump.window_buffer(True, base="buf", size=16)', "True", "non-empty string"),
        ('pl._dump.window_buffer("w", "buf", base="buf", size=16)', '"w"', "Duplicate window_buffer"),
    ],
)
def test_named_window_reference_diagnostics(slots, reference, message):
    """Missing or ambiguous identity must fail instead of binding a different window."""
    with pytest.raises(ParserTypeError, match=message):
        pl.parse_program(f"""
@pl.program
class P:
    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host(self):
        with pl._dump.comm_domain(name="saved", devices=[0], slots=[{slots}]):
            buf: pl.Ptr = pl._dump.alloc_window_buffer(16, name="buf")
            x = pl._dump.call("pld.tensor.window", [buf, [4]],
                pld.DistributedTensor[[4], pl.FP32, pl._dump.window_ref({reference})],
                kwargs={{"dtype": pl.FP32}})
            return x
""")


@pytest.mark.parametrize("trailing_return", [False, True])
def test_empty_comm_domain_scope_roundtrip(trailing_return):
    """An empty scope needs a pass statement, including before a following sibling."""
    suffix = "\n        return 0" if trailing_return else ""
    original = pl.parse_program(
        """
@pl.program
class P:
    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host(self):
        with pl._dump.comm_domain(name="empty", devices=[], slots=[]):
            pass
"""
        + suffix
    )
    restored = pl.parse_program(ir.python_print(original, format=False))
    ir.assert_structural_equal(original, restored)
    assert ir.structural_hash(original) == ir.structural_hash(restored)
    scope = _get_comm_domain_scopes(_get_func(restored, "host"))[0]
    assert isinstance(scope.body, ir.SeqStmts)
    assert not scope.body.stmts


@pytest.mark.parametrize("value", [-1, -2.5, -0.0])
def test_signed_scope_attribute_roundtrip(value):
    """A negative scalar attribute remains distinct from a typed IR constant."""
    span = ir.Span.unknown()
    builder = IRBuilder()
    index_expr = ir.ConstInt(-1, DataType.INDEX, span)
    with builder.function("host", span, level=ir.Level.HOST, role=ir.Role.Orchestrator) as fn:
        with builder.comm_domain_scope(
            [], [], "saved", span, attrs=[("saved", value), ("index_expr", index_expr)]
        ):
            builder.return_stmt(0, span)
    original = ir.Program([fn.get_result()], "P", span)
    restored = pl.parse_program(ir.python_print(original, format=False))
    ir.assert_structural_equal(original, restored)
    assert ir.structural_hash(original) == ir.structural_hash(restored)
    scope = _get_comm_domain_scopes(_get_func(restored, "host"))[0]
    assert type(scope.attrs["saved"]) is type(value)
    assert scope.attrs["saved"] == value
    assert isinstance(scope.attrs["index_expr"], ir.ConstInt)
    assert scope.attrs["index_expr"].value == -1


@pytest.mark.parametrize(
    "source,init", [("device", ""), ("host", ""), ("host", "engram_l1"), ("host", 'table"\\\nkey')]
)
def test_window_memory_source_roundtrip(source, init):
    base = ir.Var("table", ir.PtrType(), ir.Span.unknown())
    window = ir.WindowBuffer(
        base, ir.ConstInt(256, DataType.INT64, ir.Span.unknown()), memory_source=source, init=init
    )
    assert window.memory_source == source
    restored = ir.deserialize(ir.serialize(window))
    ir.assert_structural_equal(window, restored, enable_auto_mapping=True)


def test_host_and_device_windows_have_separate_domains():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, x: pld.DistributedTensor[[64], pl.FP32]) -> pld.DistributedTensor[[64], pl.FP32]:
            return x

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self) -> pld.DistributedTensor[[64], pl.FP32]:
            h = pld.alloc_window_buffer([64], dtype=pl.FP32, memory_source="host", init="engram_l1")
            d = pld.alloc_window_buffer(256)
            h2 = pld.alloc_window_buffer(256, memory_source="host")
            ht = pld.window(h, [64], dtype=pl.FP32)
            dt = pld.window(d, [64], dtype=pl.FP32)
            ht2 = pld.window(h2, [64], dtype=pl.FP32)
            for r in pl.range(pld.world_size()):
                self.chip(ht, device=r)
                self.chip(dt, device=r)
                self.chip(ht2, device=r)
            return ht

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.Orchestration, level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(
            self, x__ssa_v0: pld.DistributedTensor[[64], pl.FP32]
        ) -> pld.DistributedTensor[[64], pl.FP32]:
            return x__ssa_v0

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self) -> pld.DistributedTensor[[64], pl.FP32]:
            with pl._dump.comm_domain(
                name="comm_d0",
                devices=[],
                slots=[
                    pl._dump.window_buffer(
                        "h__ssa_v0_window",
                        base="h__ssa_v0",
                        size=pl.const(256, pl.INT64),
                        load_from_host=False,
                        store_to_host=False,
                        memory_source="host",
                        init="engram_l1",
                    ),
                    pl._dump.window_buffer(
                        "h2__ssa_v0_window",
                        base="h2__ssa_v0",
                        size=256,
                        load_from_host=False,
                        store_to_host=False,
                        memory_source="host",
                    ),
                ],
            ):
                with pl._dump.comm_domain(
                    name="comm_d1",
                    devices=[],
                    slots=[
                        pl._dump.window_buffer(
                            "d__ssa_v0_window",
                            base="d__ssa_v0",
                            size=256,
                            load_from_host=False,
                            store_to_host=False,
                        )
                    ],
                ):
                    h__ssa_v0: pl.Ptr = pl._dump.alloc_window_buffer(
                        pl.const(256, pl.INT64), name="h", init="engram_l1", memory_source="host"
                    )
                    d__ssa_v0: pl.Ptr = pl._dump.alloc_window_buffer(256, name="d")
                    h2__ssa_v0: pl.Ptr = pl._dump.alloc_window_buffer(256, name="h2", memory_source="host")
                    ht__ssa_v0: pld.DistributedTensor[
                        [64], pl.FP32, pl._dump.window_ref("h__ssa_v0_window")
                    ] = pl._dump.call(
                        "pld.tensor.window",
                        [h__ssa_v0, [64]],
                        pld.DistributedTensor[[64], pl.FP32, pl._dump.window_ref("h__ssa_v0_window")],
                        kwargs={"dtype": pl.FP32},
                    )
                    dt__ssa_v0: pld.DistributedTensor[
                        [64], pl.FP32, pl._dump.window_ref("d__ssa_v0_window")
                    ] = pl._dump.call(
                        "pld.tensor.window",
                        [d__ssa_v0, [64]],
                        pld.DistributedTensor[[64], pl.FP32, pl._dump.window_ref("d__ssa_v0_window")],
                        kwargs={"dtype": pl.FP32},
                    )
                    ht2__ssa_v0: pld.DistributedTensor[
                        [64], pl.FP32, pl._dump.window_ref("h2__ssa_v0_window")
                    ] = pl._dump.call(
                        "pld.tensor.window",
                        [h2__ssa_v0, [64]],
                        pld.DistributedTensor[[64], pl.FP32, pl._dump.window_ref("h2__ssa_v0_window")],
                        kwargs={"dtype": pl.FP32},
                    )
                    for r__idx_v0 in pl.range(pld.system.world_size()):
                        self.chip(ht__ssa_v0, device=r__idx_v0)
                        self.chip(dt__ssa_v0, device=r__idx_v0)
                        self.chip(ht2__ssa_v0, device=r__idx_v0)
                    return ht__ssa_v0

    after = _apply(Before)
    ir.assert_structural_equal(after, Expected)
    scope = _get_func(after, "host").body
    assert isinstance(scope, ir.CommDomainScopeStmt)
    assert [slot.memory_source for slot in scope.slots] == ["host", "host"]
    assert list(scope.engines) == []
    assert scope.slots[0].init == "engram_l1"
    ir.assert_structural_equal(
        scope.slots[0], ir.deserialize(ir.serialize(scope.slots[0])), enable_auto_mapping=True
    )
    assert isinstance(scope.body, ir.CommDomainScopeStmt)
    assert [slot.memory_source for slot in scope.body.slots] == ["device"]
    assert list(scope.body.engines) == []
    ir.assert_structural_equal(after, passes.materialize_comm_domain_scopes()(after))
    restored = pl.parse(ir.python_print(after))
    ir.assert_structural_equal(after, restored)
    assert ir.structural_hash(after) == ir.structural_hash(restored)


@pytest.mark.parametrize("source", ["cpu", "HOST", "", 1])
def test_invalid_window_memory_source(source):
    with pytest.raises((ValueError, TypeError), match="memory_source"):
        dist_tensor_ops.alloc_window_buffer(256, name="table", memory_source=source)


@pytest.mark.parametrize("init,source", [("", "host"), (3, "host"), ("table", "device")])
def test_invalid_window_init(init, source):
    with pytest.raises((ValueError, TypeError), match="init"):
        dist_tensor_ops.alloc_window_buffer(256, name="table", memory_source=source, init=init)


@pytest.mark.parametrize("op_name", ["put_async", "get_async"])
@pytest.mark.parametrize("engine", ["URMA", "RDMA"])
def test_materialize_rejects_window_view_exceeding_slot(op_name, engine):
    """A 64-byte view in a 60-byte logical slot is rejected at materialization."""
    with pytest.raises(
        ValueError, match=r"window view .* of 64 bytes exceeds backing window slot .* of 60 bytes"
    ):
        _apply(_build_async_window_program(op_name, 60, 64, engine))


def test_materialize_accepts_exact_and_overallocated_slot():
    program = _apply(_build_async_window_program("put_async", 64, 128))
    assert _comm_domain_errors(program) == []


def test_materialize_rejects_alignment_padding_as_capacity():
    """The 64-byte physical alignment of a 60-byte slot is not addressable."""
    with pytest.raises(
        ValueError, match=r"window view .* of 64 bytes exceeds backing window slot .* of 60 bytes"
    ):
        _apply(_build_async_window_program("put_async", 64, 60))


def test_materialize_rejects_sync_only_oversized_window():
    """The capacity invariant applies to synchronous transfers too."""
    with pytest.raises(ValueError, match=r"window view .* of 64 bytes exceeds backing window slot"):
        _apply(_build_async_window_program("put", 60, 64))


def test_materialize_rejects_non_positive_window_extent():
    """A zero static extent is invalid, not merely unverifiable."""
    program = pl.parse_program(
        textwrap.dedent(
            """
            @pl.program
            class P:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(self, dst: pld.DistributedTensor[[16], pl.FP32], peer: pl.Scalar[pl.INT32]):
                    return dst

                @pl.function(type=pl.FunctionType.Orchestration)
                def chip(self, dst: pld.DistributedTensor[[16], pl.FP32]):
                    self.kernel(dst, 1)

                @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
                def host_orch(self):
                    buf = pld.alloc_window_buffer(64)
                    live = pld.window(buf, [16], dtype=pl.FP32)
                    bad = pld.window(buf, [0], dtype=pl.FP32)
                    self.chip(live, device=0)
            """
        )
    )
    with pytest.raises(ValueError, match="non-positive static extent"):
        _apply(program)


def test_materialize_rejects_negative_window_slot():
    """A negative allocation size is invalid, not merely unverifiable."""
    program = pl.parse_program(
        textwrap.dedent(
            """
            @pl.program
            class P:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(self, dst: pld.DistributedTensor[[16], pl.FP32], peer: pl.Scalar[pl.INT32]):
                    return dst

                @pl.function(type=pl.FunctionType.Orchestration)
                def chip(self, dst: pld.DistributedTensor[[16], pl.FP32]):
                    self.kernel(dst, 1)

                @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
                def host_orch(self):
                    buf = pld.alloc_window_buffer(-64)
                    data = pld.window(buf, [16], dtype=pl.FP32)
                    self.chip(data, device=0)
            """
        )
    )
    with pytest.raises(ValueError, match="negative backing window slot"):
        _apply(program)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
