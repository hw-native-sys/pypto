# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: F722, F821

"""Compatibility and canonical worker-placement tests for hierarchical dispatch.

``self.<orch>(..., device=r)`` is the deprecated spelling for a logical child
dispatch. The kwarg is only legal when the callee is an orchestrator. The parser is intentionally
permissive about the value form — any IR expression is parsed and stashed
on ``call.attrs['worker']``. Downstream passes (simplify, comm-collection)
inspect the resolved expression to derive the per-dispatch device subset:

* ``ConstInt`` → fixed-device dispatch
* IR Var that's a ``for``-loop induction variable → subset / kAll
* Anything else → rejected by the comm-collection pass with full
  def-use context
"""

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto.language.parser.diagnostics import ParserTypeError
from pypto.pypto_core import ir


def _get_func(program: ir.Program, name: str) -> ir.Function:
    gvar = program.get_global_var(name)
    assert gvar is not None
    return program.functions[gvar]


def _find_callee_call(func: ir.Function, callee_name: str) -> ir.Call:
    found: list[ir.Call] = []

    def maybe_record(expr: ir.Expr | None) -> None:
        if isinstance(expr, ir.Call) and expr.op.name == callee_name:
            found.append(expr)

    def walk(stmt: ir.Stmt) -> None:
        if isinstance(stmt, ir.AssignStmt):
            maybe_record(stmt.value)
        if isinstance(stmt, ir.EvalStmt):
            maybe_record(stmt.expr)
        if isinstance(stmt, ir.SeqStmts):
            for s in stmt.stmts:
                walk(s)
        if isinstance(stmt, ir.ForStmt):
            walk(stmt.body.stmts)

    walk(func.body)
    assert found, f"no call to '{callee_name}' found in function body"
    return found[0]


# ---------------------------------------------------------------------------
# Placement checks — parser stashes the IR expression on ``call.attrs['worker']``
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("caller", "target"), [("HOST", "CHIP"), ("NODE", "UMA")])
@pytest.mark.parametrize(
    "dispatch",
    [
        "self.chip(x)",
        "result, tid = pl.submit(self.chip, x)",
        "with pl.at(level=pl.Level.{target}, role=pl.Role.Orchestrator):\n            pass",
    ],
)
def test_host_to_chip_requires_worker(caller, target, dispatch):
    # Even a single-chip program must select its logical worker explicitly.
    with pytest.raises(ParserTypeError, match="requires an explicit worker="):
        pl.parse(f"""
@pl.program
class Program:
    @pl.function(level=pl.Level.{caller}, role=pl.Role.Orchestrator)
    def host(self, x: pl.Tensor[[4], pl.FP32]):
        {dispatch.format(target=target)}

    @pl.function(level=pl.Level.{target}, role=pl.Role.Orchestrator)
    def chip(self, x: pl.Tensor[[4], pl.FP32]) -> pl.Tensor[[4], pl.FP32]:
        return x
""")


def test_external_chip_placement_matches_method_calls():
    # Standalone functions use a separate parser path from self.chip(...).
    @pl.function(type=pl.FunctionType.Orchestration)
    def chip(x: pl.Tensor[[4], pl.FP32]):
        pass

    @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
    def other(x: pl.Tensor[[4], pl.FP32]):
        pass

    with pytest.warns(DeprecationWarning, match="device= is deprecated"):

        @pl.program
        class Program:
            @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
            def host(self, x: pl.Tensor[[4], pl.FP32]):
                for r in pl.range(2):
                    chip(x, worker=r, outer_calendar_hash=r)
                other(x, device=0)

    host = _get_func(Program, "host")
    dispatch = _find_callee_call(host, "chip")
    worker = dispatch.attrs["worker"]
    assert isinstance(worker, ir.Var) and worker.name_hint == "r"
    assert dispatch.attrs["outer_calendar_hash"] is worker
    legacy = _find_callee_call(host, "other").attrs["worker"]
    assert isinstance(legacy, ir.ConstInt) and legacy.value == 0


def test_outer_calendar_hash_preserves_high_bit_uint64_constants():
    """Both captured and inline UINT64 constants use signed int64 storage."""
    high_bit = ir.ConstInt(-(1 << 63), pl.UINT64, ir.Span.unknown())

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, x: pl.Tensor[[4], pl.FP32]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, x: pl.Tensor[[4], pl.FP32]):
            self.chip(x, worker=0, outer_calendar_hash=high_bit)
            _tid = pl.submit(self.chip, x, worker=0, outer_calendar_hash=pl.const(-1, pl.UINT64))

    printed = ir.python_print(Program, format=False)
    assert f"outer_calendar_hash={1 << 63}" in printed
    assert f"outer_calendar_hash={2**64 - 1}" in printed
    ir.assert_structural_equal(Program, pl.parse_program(printed))


def test_external_chip_requires_one_explicit_worker():
    @pl.function(type=pl.FunctionType.Orchestration)
    def chip(x: pl.Tensor[[4], pl.FP32]):
        pass

    with pytest.raises(ParserTypeError, match="requires an explicit worker="):

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def missing(x: pl.Tensor[[4], pl.FP32]):
            chip(x)

    with pytest.raises(ParserTypeError, match="only one worker or device"):

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def duplicate(x: pl.Tensor[[4], pl.FP32]):
            chip(x, worker=0, device=0)


def test_worker_rejected_on_incore_scope():
    with pytest.raises(ParserTypeError, match="requires a HOST-to-CHIP Orchestrator scope"):

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip():
            with pl.at(level=pl.Level.CORE_GROUP, worker=0):
                pass


def test_forward_dispatch_accepts_printed_placement_attrs():
    @pl.program
    class P:
        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self):
            self.chip(attrs={"worker": 0})

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self):
            return

    placement = _find_callee_call(_get_func(P, "host"), "chip").attrs["worker"]
    assert placement.value == 0


def test_forward_placement_rejects_non_orchestrator():
    with pytest.raises(ParserTypeError, match="Placement.* an Orchestrator callee"):

        @pl.program
        class P:
            @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
            def host(self):
                self.kernel(attrs={"worker": 0})

            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self):
                return


def test_integer_calendar_attrs_roundtrip_on_call_and_submit():
    """Raw integer metadata must survive even when the keyword codec expects an Expr."""

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, x: pl.Tensor[[4], pl.FP32]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, x: pl.Tensor[[4], pl.FP32]):
            self.chip(x, worker=0, attrs={"outer_calendar_hash": 7})
            _tid = pl.submit(self.chip, x, worker=0, attrs={"outer_calendar_hash": 9})

    printed = ir.python_print(Program, format=False)
    assert '"outer_calendar_hash": 7' in printed
    assert '"outer_calendar_hash": 9' in printed
    ir.assert_structural_equal(Program, pl.parse_program(printed))


def test_device_int_literal():
    """``device=0`` lifts to a ConstInt stored on call.attrs['worker']."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, x: pl.Tensor[[64], pl.FP32]):
            return x

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, x: pl.Tensor[[64], pl.FP32]):
            self.chip_orch(x, device=0)
            return 0

    func = _get_func(P, "host_orch")
    call = _find_callee_call(func, "chip_orch")
    device = call.attrs["worker"]
    assert isinstance(device, ir.ConstInt)
    assert device.value == 0


def test_device_uses_for_loop_induction_var():
    """``device=r`` parses to the IR Var of the enclosing ``for r in pl.range(...)``."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, x: pl.Tensor[[64], pl.FP32]):
            return x

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, x: pl.Tensor[[64], pl.FP32]):
            for r in pl.range(pld.world_size()):  # type: ignore[arg-type]
                self.chip_orch(x, device=r)
            return 0

    func = _get_func(P, "host_orch")
    call = _find_callee_call(func, "chip_orch")
    device = call.attrs["worker"]
    assert isinstance(device, ir.Var)
    assert device.name_hint == "r"
    assert isinstance(device.type, ir.ScalarType)


def test_device_accepts_locally_bound_constant():
    """``other = 3; self.chip_orch(..., device=other)`` is accepted — ``other``
    parses to a Var bound to ConstInt(3); the comm-collection pass folds it
    via simplify before deriving the device subset."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, x: pl.Tensor[[64], pl.FP32]):
            return x

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, x: pl.Tensor[[64], pl.FP32]):
            other = 3
            self.chip_orch(x, device=other)
            return 0

    func = _get_func(P, "host_orch")
    call = _find_callee_call(func, "chip_orch")
    device = call.attrs["worker"]
    # The parser hands back the Var; downstream simplify can fold it to
    # ConstInt(3) when the comm-collection pass needs a literal.
    assert isinstance(device, ir.Var)
    assert device.name_hint == "other"


def test_device_accepts_arithmetic_expression():
    """``device=r + 1`` parses to an arithmetic IR expression. The
    comm-collection pass is responsible for any further validation."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, x: pl.Tensor[[64], pl.FP32]):
            return x

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, x: pl.Tensor[[64], pl.FP32]):
            for r in pl.range(pld.world_size()):  # type: ignore[arg-type]
                self.chip_orch(x, device=r + 1)
            return 0

    func = _get_func(P, "host_orch")
    call = _find_callee_call(func, "chip_orch")
    device = call.attrs["worker"]
    # Parser does not constrain shape — comm-collection pass will validate.
    assert isinstance(device, ir.Expr)


def test_device_accepts_explicit_level_role_orchestrator():
    """``FunctionType.Orchestration`` and ``level=..., role=Orchestrator`` are
    two ways to declare the same role. Both must accept ``device=`` on
    dispatch sites — the parser predicate is on ``role``, not ``func_type``."""

    @pl.program
    class P:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip_orch(self, x: pl.Tensor[[64], pl.FP32]):
            return x

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, x: pl.Tensor[[64], pl.FP32]):
            self.chip_orch(x, device=2)
            return 0

    func = _get_func(P, "host_orch")
    call = _find_callee_call(func, "chip_orch")
    device = call.attrs["worker"]
    assert isinstance(device, ir.ConstInt)
    assert device.value == 2


# ---------------------------------------------------------------------------
# Negative cases — only the callee-type check stays in the parser
# ---------------------------------------------------------------------------


def test_device_rejected_on_non_orchestrator_callee():
    """A callee that is not an Orchestrator (default ``Opaque`` /
    ``SubWorker``) does not accept ``device=``. Predicate is on ``role``,
    not ``func_type``."""
    with pytest.raises(ParserTypeError, match="'device'"):

        @pl.program
        class P:  # noqa: F841
            @pl.function
            def kernel(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                return x

            @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
            def host_orch(self, x: pl.Tensor[[64], pl.FP32]):
                self.kernel(x, device=0)
                return 0


@pytest.mark.parametrize("level", ["HOST", "NODE", "CLUSTER_0", "POD"])
@pytest.mark.parametrize("qualified", [False, True])
def test_topology_queries_and_window_allocation_parse_at_both_levels(level, qualified):
    system = "pld.system" if qualified else "pld"
    tensor = "pld.tensor" if qualified else "pld"
    program = pl.parse_program(f"""
@pl.program
class P:
    @pl.function(level=pl.Level.{level}, role=pl.Role.Orchestrator)
    def orch(self):
        ranks = {system}.world_size()
        workers = {system}.num_workers()
        buf = {tensor}.alloc_window_buffer(ranks * workers)
        return buf
""")
    orch = _get_func(program, "orch")
    for name in ("pld.system.world_size", "pld.system.num_workers", "pld.tensor.alloc_window_buffer"):
        _find_callee_call(orch, ir.get_op(name).name)


@pytest.mark.parametrize("op", ["put", "get"])
def test_pod_parser_builds_tensor_transfer(op):
    source = f"""
@pl.program
class P:
    @pl.function(level=pl.Level.POD, role=pl.Role.Orchestrator)
    def pod(
        self,
        dst: pld.DistributedTensor[[16, 64], pl.FP16],
        src: pld.DistributedTensor[[16, 64], pl.FP16],
        peer: pl.Scalar[pl.INT32],
    ):
        pld.tensor.{op}(dst, peer=peer, src=src)
"""
    func = _get_func(pl.parse_program(source), "pod")
    call = _find_callee_call(func, ir.get_op(f"pld.tensor.{op}").name)
    assert len(call.args) == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@pytest.mark.parametrize("target", ["node", "chip"])
def test_pod_worker_dispatch_requires_immediate_host_child(target):
    source = f"""
@pl.program
class P:
    @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
    def chip(self, x: pl.Tensor[[4], pl.FP32]):
        return x

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def node(self, x: pl.Tensor[[4], pl.FP32]):
        for chip_id in pl.range(pld.world_size()):
            self.chip(x, worker=chip_id)
        return 0

    @pl.function(level=pl.Level.POD, role=pl.Role.Orchestrator)
    def pod(self, x: pl.Tensor[[4], pl.FP32]):
        for node_id in pl.range(pld.num_workers()):
            self.{target}(x, worker=node_id)
        return 0
"""
    if target == "chip":
        with pytest.raises(ParserTypeError, match="CLUSTER_0 worker dispatch requires a HOST Orchestrator"):
            pl.parse_program(source)
        return

    program = pl.parse_program(source)
    for caller, callee, selector in (("pod", "node", "node_id"), ("node", "chip", "chip_id")):
        call = _find_callee_call(_get_func(program, caller), callee)
        assert call.attrs["worker"].name_hint == selector
    _ = pl.parse_program(ir.python_print(program, format=False))
