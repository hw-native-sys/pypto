# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: F722, F821
"""Explicit A3 RDMA Tensor submission and deferred completion contracts."""

import re
from pathlib import Path

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import Error, backend, codegen, ir, passes
from pypto.backend import BackendType, pto_backend
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend._rdma_adapter import generate_rdma_adapter
from pypto.backend.pto_backend import _generate_kernel_wrapper, _get_kernel_output_path, _run_ptoas
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.language.diagnostics import InvalidOperationError


@pytest.fixture(autouse=True)
def a3_backend():
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)


def _program_source(direction="get", completion="defer", extra="", form="unpack", *, explicit_scratch=True):
    allocation = (
        "scratch = pl.tile.create([1, 512], pl.UINT8, target_memory=pl.Mem.Vec)" if explicit_scratch else ""
    )
    operand = "scratch, " if explicit_scratch else ""
    call = f"pld.tensor.{direction}_async_event(dst, peer, src, session)"
    if completion == "wait":
        submit = f"dst, event = {call}\n        ok = pld.system.wait_event(event, session)"
    elif form == "unpack":
        submit = f"dst, event = {call}\n        pld.system.defer_wait_event(event, session)"
    elif form == "named":
        submit = (
            f"pair = {call}\n        event = pair[1]\n        pld.system.defer_wait_event(event, session)"
        )
    elif form == "direct":
        submit = f"pair = {call}\n        pld.system.defer_wait_event(pair[1], session)"
    else:
        submit = f"pair = {call}\n        pld.system.defer_wait_event(pair[1])"
    return f"""@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, dst: pld.DistributedTensor[[1, 64], pl.FP32],
               src: pld.DistributedTensor[[1, 64], pl.FP32], peer: pl.Scalar[pl.INT32]):
        {allocation}
        session = pld.system.make_session(pld.system.get_comm_ctx(src), {operand}engine=pld.CommEngine.RDMA)
        {submit}
        {extra}
"""


def program(direction="get", completion="defer", extra="", form="unpack"):
    return pl.parse_program(_program_source(direction, completion, extra, form))


def test_rdma_engine_value():
    assert int(pld.CommEngine.RDMA) == 4
    assert len({int(value) for value in pld.CommEngine}) == len(pld.CommEngine)


@pytest.mark.parametrize(
    "scratch",
    [
        "pl.tile.create([1, 256], pl.UINT8, target_memory=pl.Mem.Vec)",
        "pl.tile.create([2, 256], pl.UINT8, target_memory=pl.Mem.Vec)",
        "pl.tile.create([1, 512], pl.FP32, target_memory=pl.Mem.Vec)",
        "pl.tile.create([1, 512], pl.UINT8, target_memory=pl.Mem.Mat)",
    ],
)
def test_rdma_requires_compatible_explicit_scratch_at_construction(scratch):
    source = _program_source().replace(
        "pl.tile.create([1, 512], pl.UINT8, target_memory=pl.Mem.Vec)", scratch
    )
    with pytest.raises((ValueError, InvalidOperationError), match="scratch"):
        PassManager.get_strategy(OptimizationStrategy.Default).run_passes(pl.parse_program(source))


@pytest.mark.parametrize("direction", ["get", "put"])
@pytest.mark.parametrize("offset", [1, 32])
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
def test_rdma_rejects_slice_scratch_before_codegen(direction, offset, planner):
    # CanonicalizeTileSlice materializes the unaligned slice separately at each use.
    # The aligned slice remains a view. Neither is a stable session allocation.
    source = _program_source(direction).replace(
        "scratch = pl.tile.create([1, 512], pl.UINT8, target_memory=pl.Mem.Vec)",
        "buf = pl.tile.create([1, 1024], pl.UINT8)\n"
        f"        scratch = pl.tile.slice(buf, [1, 512], [0, {offset}])",
    )
    with passes.PassContext([], memory_planner=planner):
        with pytest.raises(ValueError, match=r"make_session scratch.*directly.*tile\.create"):
            PassManager.get_strategy(OptimizationStrategy.Default).run_passes(pl.parse_program(source))


@pytest.mark.parametrize("size", [512, 2048])
def test_urma_rejects_explicit_ub_scratch(size):
    # Even a correctly sized tile belongs to the physical queue selected later.
    source = _program_source().replace("pld.CommEngine.RDMA", "pld.CommEngine.URMA").replace("512", str(size))
    with pytest.raises(InvalidOperationError, match="URMA scratch is compiler-managed"):
        pl.parse_program(source)


def _calls(program, name):
    calls = []
    op_name = ir.get_op(name).name

    class Calls(ir.IRVisitor):
        def visit_call(self, op):
            if op.op.name == op_name:
                calls.append(op)
            super().visit_call(op)

    kernel = program.get_function("kernel")
    assert kernel is not None
    Calls().visit_stmt(kernel.body)
    return calls


@pytest.mark.parametrize(
    "engine, explicit_scratch, size", [("RDMA", False, 512), ("RDMA", True, 512), ("URMA", False, 2048)]
)
def test_materialize_async_sessions_binds_scratch_after_op_conversion(engine, explicit_scratch, size):
    if engine == "URMA":
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)
    text = _program_source(
        explicit_scratch=explicit_scratch,
        extra="alias = session\n"
        "        pair = pld.tensor.put_async_event(src, peer, dst, session=alias)\n"
        "        pld.system.defer_wait_event(pair[1], session)",
    ).replace("pld.CommEngine.RDMA", f"pld.CommEngine.{engine}")
    before = passes.flatten_call_expr()(passes.convert_to_ssa()(pl.parse_program(text)))
    converted = passes.convert_tensor_to_tile_ops()(before)
    # Conversion preserves the authored constructor, including optional RDMA
    # scratch. Neither Tile transfer has acquired a workspace operand yet.
    assert len(_calls(converted, "tile.create")) == int(explicit_scratch)
    (constructor,) = _calls(converted, "pld.system.make_session")
    assert len(constructor.args) == (2 if explicit_scratch else 1)
    for direction in ("get", "put"):
        assert not _calls(converted, f"pld.tensor.{direction}_async_event")
        (transfer,) = _calls(converted, f"pld.tile.{direction}_async")
        assert len(transfer.args) == 4
    after = passes.materialize_async_sessions()(passes.materialize_comm_domain_scopes()(converted))
    assert len(_calls(after, "tile.create")) == 1
    scratch = _calls(after, "pld.system.make_session")[0].args[1]
    if explicit_scratch:
        assert scratch.same_as(constructor.args[1])
    assert scratch.type.dtype == pl.UINT8
    assert [dim.value for dim in scratch.type.shape] == [1, size]
    for direction in ("get", "put"):
        (transfer,) = _calls(after, f"pld.tile.{direction}_async")
        assert transfer.args[4].same_as(scratch)
        assert transfer.attrs["completion_mode"] == "defer"
    ir.assert_structural_equal(after, pl.parse_program(str(after)))
    ir.assert_structural_equal(passes.materialize_async_sessions()(after), after)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_rdma_independent_sessions_get_distinct_scratch(planner, pass_verification_instruments):
    text = _program_source(
        explicit_scratch=False,
        extra="other = pld.system.make_session(pld.get_comm_ctx(src), engine=pld.CommEngine.RDMA)\n"
        "        later = pld.tensor.get_async_event(dst, peer, src, other)\n"
        "        pld.system.defer_wait_event(later[1])",
    )
    with passes.PassContext(pass_verification_instruments, memory_planner=planner):
        optimized = PassManager.get_strategy().run_passes(pl.parse_program(text))
    first, second = _calls(optimized, "pld.system.make_session")
    assert not first.args[1].same_as(second.args[1])
    get, later = _calls(optimized, "pld.tile.get_async")
    assert get.args[4].same_as(first.args[1])
    assert later.args[4].same_as(second.args[1])
    # Address assignment rebuilds both transfers to point at their planned
    # scratch tiles. The mode stamped before InitMemRef must survive that rewrite.
    assert get.attrs["completion_mode"] == later.attrs["completion_mode"] == "defer"


def test_rdma_branch_local_session_keeps_workspace_in_branch():
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[1, 64], pl.FP32],
            src: pld.DistributedTensor[[1, 64], pl.FP32],
            peer: pl.Scalar[pl.INT32],
        ):
            if peer > 0:
                session = pld.system.make_session(pld.get_comm_ctx(src), engine=pld.CommEngine.RDMA)
                pair = pld.tensor.get_async_event(dst, peer, src, session)
                pld.system.defer_wait_event(pair[1])

    before = passes.flatten_call_expr()(passes.convert_to_ssa()(P))
    converted = passes.convert_tensor_to_tile_ops()(before)
    assert not _calls(converted, "tile.create")
    after = passes.materialize_async_sessions()(passes.materialize_comm_domain_scopes()(converted))
    (constructor,) = _calls(after, "pld.system.make_session")
    (transfer,) = _calls(after, "pld.tile.get_async")
    assert transfer.args[4].same_as(constructor.args[1])
    kernel = after.get_function("kernel")
    assert kernel is not None and isinstance(kernel.body, ir.SeqStmts)
    (branch,) = (stmt for stmt in kernel.body.stmts if isinstance(stmt, ir.IfStmt))
    (create,) = _calls(after, "tile.create")
    assert any(
        isinstance(stmt, ir.AssignStmt) and stmt.value.same_as(create) for stmt in branch.then_body.stmts
    )
    ir.assert_structural_equal(after, pl.parse_program(str(after)))


@pytest.mark.parametrize(
    "planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP, passes.MemoryPlanner.PTOAS]
)
def test_urma_merged_sessions_share_planned_ub(planner):
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    text = _program_source(
        explicit_scratch=False,
        extra="other = pld.system.make_session(pld.get_comm_ctx(src), engine=pld.CommEngine.URMA)\n"
        "        later = pld.tensor.get_async_event(dst, peer, src, other)\n"
        "        pld.system.defer_wait_event(later[1])",
    ).replace("pld.CommEngine.RDMA", "pld.CommEngine.URMA")
    with passes.PassContext([], memory_planner=planner):
        optimized = PassManager.get_strategy().run_passes(pl.parse_program(text))
        mlir = codegen.PTOCodegen().generate(optimized, emit_tile_addr=planner != passes.MemoryPlanner.PTOAS)
    (constructor,) = _calls(optimized, "pld.system.make_session")
    scratch = constructor.args[1]
    assert scratch.type.dtype == pl.UINT8
    assert [dim.value for dim in scratch.type.shape] == [1, 2048]
    first, second = _calls(optimized, "pld.tile.get_async")
    assert first.args[4].same_as(scratch) and second.args[4].same_as(scratch)
    assert first.args[3].same_as(second.args[3])
    assert mlir.count("pto.comm.build_urma_session") == 1
    assert "pypto_urma_deferred_get" in mlir
    assert "pypto_rdma_get" not in mlir


@pytest.mark.parametrize(
    "planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP, passes.MemoryPlanner.PTOAS]
)
def test_urma_live_queues_get_independent_wqe_tiles(planner, pass_verification_instruments):
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[32], pl.FP32],
            src: pld.DistributedTensor[[32], pl.FP32],
            local: pl.Tensor[[32], pl.FP32],
            buf: pl.Tensor[[32], pl.FP32],
        ):
            first = pld.system.make_session(pld.get_comm_ctx(dst))
            first.set_config(
                cqe_policy=pld.UrmaCqePolicy.NoCqe, submit_mode=pld.AsyncSubmitMode.Defer, batch_size=8
            )
            pld.tensor.put_async_event(dst, 1, local, first)
            second = pld.system.make_session(pld.get_comm_ctx(src))
            read = pld.tensor.get_async_event(buf, 1, src, second)[1]
            pld.system.wait_event(read, second)
            first.set_config(
                cqe_policy=pld.UrmaCqePolicy.Final, submit_mode=pld.AsyncSubmitMode.DeferAndSubmit
            )
            done = pld.tensor.put_async_event(dst, 1, local, first)[1]
            pld.system.wait_event(done, first)

    with passes.PassContext(pass_verification_instruments, memory_planner=planner):
        optimized = PassManager.get_strategy().run_passes(P)
        mlir = codegen.PTOCodegen().generate(optimized, emit_tile_addr=planner != passes.MemoryPlanner.PTOAS)
    first, second = (call.args[1] for call in _calls(optimized, "pld.system.make_session"))
    assert not first.same_as(second)
    prefix, final = _calls(optimized, "pld.tile.put_async")
    (get,) = _calls(optimized, "pld.tile.get_async")
    assert prefix.args[4].same_as(first) and final.args[4].same_as(first)
    assert get.args[4].same_as(second)
    if planner != passes.MemoryPlanner.PTOAS:
        offsets = [tile.type.memref.byte_offset_.value for tile in (first, second)]
        assert abs(offsets[0] - offsets[1]) >= 2048
    assert mlir.count("pto.comm.build_urma_session") == 2


@pytest.mark.parametrize("direction", ["put", "get"])
@pytest.mark.parametrize("form", ["unpack", "named", "direct", "omit"])
def test_rdma_explicit_defer_codegen(direction, form):
    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(
        program(direction, form=form)
    )
    mlir = codegen.PTOCodegen().generate(optimized)
    assert "@pypto_rdma_make_session" in mlir
    assert f"@pypto_rdma_{direction}_f32" in mlir
    # Like URMA, submit records the verified defer exactly once. Projection
    # syntax therefore cannot produce a dangling event SSA operand.
    assert "pypto_rdma_defer" not in mlir
    assert "pypto_rdma_wait" not in mlir
    ir.assert_structural_equal(optimized, pl.parse_program(str(optimized)))
    functions = [
        f
        for f in optimized.functions.values()
        if f.func_type in (ir.FunctionType.InCore, ir.FunctionType.AIV)
    ]
    assert f"submit<{str(direction == 'put').lower()}>" in generate_rdma_adapter(*functions)


def test_rdma_double_defer_rejected():
    source = program(extra="pld.system.defer_wait_event(event, session)")
    with pytest.raises(Error, match="unconsumed|exactly one"):
        PassManager.get_strategy(OptimizationStrategy.Default).run_passes(source)


def test_rdma_requires_defer():
    source = pl.parse_program(_program_source().replace("pld.system.defer_wait_event(event, session)", ""))
    with pytest.raises(Error, match="event|completion"):
        PassManager.get_strategy(OptimizationStrategy.Default).run_passes(source)


def test_rdma_wait_is_followup_scope():
    with pytest.raises((ValueError, Error), match="RDMA wait_event.*defer_wait_event"):
        PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program(completion="wait"))


@pytest.mark.parametrize(
    "control",
    ["", "cqe_policy=pld.UrmaCqePolicy.OneCqe", "submit_mode=pld.AsyncSubmitMode.Immediate", "batch_size=8"],
)
def test_rdma_rejects_urma_session_config_through_alias(control):
    # Even an empty setter writes policy. An alias retains its original engine.
    source = program(extra=f"alias = session\n        alias.set_config({control})")
    with pytest.raises((ValueError, Error), match="set_session_config requires an URMA session"):
        PassManager.get_strategy(OptimizationStrategy.Default).run_passes(source)


@pytest.mark.parametrize("direction", ["get", "put"])
@pytest.mark.parametrize(
    "control",
    ["cqe_policy=pld.UrmaCqePolicy.OneCqe", "submit_mode=pld.AsyncSubmitMode.Immediate", "batch_size=1"],
)
def test_tensor_transfer_rejects_per_call_controls(direction, control):
    source = _program_source(direction).replace("src, session)", f"src, session, {control})")
    with pytest.raises(InvalidOperationError, match=control.split("=")[0]):
        pl.parse_program(source)


@pytest.mark.parametrize("direction", ["get", "put"])
def test_v1_tensor_rejects_rdma(direction):
    text = (
        _program_source(direction)
        .replace(
            f"pld.tensor.{direction}_async_event(dst, peer, src, session)",
            f"pld.tensor.{direction}_async(dst, peer, src, engine=pld.CommEngine.RDMA)",
        )
        .replace("dst, event =", "dst =")
        .replace("pld.system.defer_wait_event(event, session)", "")
    )
    with pytest.raises(InvalidOperationError, match="URMA|engine"):
        PassManager.get_strategy(OptimizationStrategy.Default).run_passes(pl.parse_program(text))


@pytest.mark.parametrize(
    "scope",
    [
        "level=pl.Level.HOST, role=pl.Role.Orchestrator",
        "level=pl.Level.CHIP, role=pl.Role.Orchestrator",
        "type=pl.FunctionType.Spmd",
    ],
)
def test_rdma_rejects_orchestration_submission(scope):
    source = pl.parse_program(_program_source().replace("type=pl.FunctionType.InCore", scope))
    with pytest.raises(ValueError, match="InCore"):
        PassManager.get_strategy(OptimizationStrategy.Default).run_passes(source)


@pytest.mark.parametrize("direction,local", [("get", "dst"), ("put", "src")])
def test_rdma_rejects_plain_local_tensor(direction, local):
    text = _program_source(direction).replace(f"{local}: pld.DistributedTensor", f"{local}: pl.Tensor")
    if direction == "put":
        text = text.replace("get_comm_ctx(src)", "get_comm_ctx(dst)")
    with pytest.raises(
        (ValueError, Error, InvalidOperationError), match="RDMA.*registered.*DistributedTensor"
    ):
        PassManager.get_strategy(OptimizationStrategy.Default).run_passes(pl.parse_program(text))


@pytest.mark.parametrize("direction", ["get", "put"])
def test_tensor_event_accepts_keyword_rdma_session(direction):
    text = _program_source(direction).replace(
        f"pld.tensor.{direction}_async_event(dst, peer, src, session)",
        f"pld.tensor.{direction}_async_event(dst, peer, src, session=session)",
    )
    if direction == "put":
        text = text.replace("get_comm_ctx(src)", "get_comm_ctx(dst)")
    lowered = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(pl.parse_program(text))
    assert f"func.call @pypto_rdma_{direction}_f32" in codegen.PTOCodegen().generate(lowered)


def test_rdma_rejects_wrong_explicit_session():
    text = _program_source().replace(
        "pld.system.defer_wait_event(event, session)",
        "other = pld.system.make_session(pld.system.get_comm_ctx(src), scratch, engine=pld.CommEngine.RDMA)\n"
        "        pld.system.defer_wait_event(event, other)",
    )
    with pytest.raises(Error, match="same session"):
        PassManager.get_strategy(OptimizationStrategy.Default).run_passes(pl.parse_program(text))


def test_rdma_reuses_explicit_session():
    text = _program_source(
        extra="dst, later = pld.tensor.get_async_event(dst, peer, src, session)\n"
        "        pld.system.defer_wait_event(later)"
    )
    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(pl.parse_program(text))
    mlir = codegen.PTOCodegen().generate(optimized)
    assert mlir.count("= func.call @pypto_rdma_make_session(") == 1
    assert mlir.count("func.call @pypto_rdma_get_f32(") == 2
    (constructor,) = _calls(optimized, "pld.system.make_session")
    transfers = _calls(optimized, "pld.tile.get_async")
    assert len(transfers) == 2
    assert all(op.args[4].same_as(constructor.args[1]) for op in transfers)


@pytest.mark.parametrize("direction", ["put", "get"])
def test_rdma_contiguous_window_view_preserves_offset(direction):
    text = _program_source(direction).replace(
        "session = pld.system.make_session",
        "target = pl.tensor.view(dst, [1, 16], offsets=[0, 16])\n"
        "        source = pl.tensor.view(src, [1, 16], offsets=[0, 16])\n"
        "        session = pld.system.make_session",
    )
    text = text.replace(
        f"pld.tensor.{direction}_async_event(dst, peer, src, session)",
        f"pld.tensor.{direction}_async_event(target, peer, source, session)",
    )
    text = text.replace("dst, event =", "target, event =")
    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(pl.parse_program(text))
    mlir = codegen.PTOCodegen().generate(optimized)
    call = next(line for line in mlir.splitlines() if f"func.call @pypto_rdma_{direction}_f32(" in line)
    offsets = dict(re.findall(r"(%\w+) = arith.constant (\d+) : (?:i64|index)", mlir))
    pointers = re.findall(r"(%\w+) = pto.addptr [^,]+, (%\w+)", mlir)
    # Verify actual call operands, not merely unrelated addptr presence.
    assert len(pointers) >= 2
    for ptr, offset in pointers[-2:]:
        assert ptr in call
        assert offsets[offset] == "16"


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("discard_result", [False, True])
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
def test_rdma_constructor_without_transfers_compiles(tmp_path, discard_result, planner):
    if not find_ptoas_binary():
        pytest.skip("PTOAS is required for session constructor compilation")
    text = (
        _program_source(explicit_scratch=False)
        .replace("dst, event = pld.tensor.get_async_event(dst, peer, src, session)", "")
        .replace("pld.system.defer_wait_event(event, session)", "")
    )
    if discard_result:
        text = text.replace("session = pld.system.make_session", "pld.system.make_session")
    with passes.PassContext([], memory_planner=planner):
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(pl.parse_program(text))
    source, output = tmp_path / "constructor.pto", tmp_path / "constructor.cpp"
    addressed = planner == passes.MemoryPlanner.PYPTO
    mlir = codegen.PTOCodegen().generate(optimized, emit_tile_addr=addressed)
    source.write_text(mlir)
    assert mlir.count("= func.call @pypto_rdma_make_session(") == 1
    assert re.search(r'%\w+ = "emitc.variable"', mlir)
    _run_ptoas(
        str(source), str(output), ["--pto-arch=a3", f"--pto-level={'level3' if addressed else 'level2'}"]
    )
    func = next(f for f in optimized.functions.values() if f.name == "kernel")
    wrapper = _generate_kernel_wrapper(func, output.read_text())
    assert "pto::comm::AsyncSession pypto_rdma_make_session" in wrapper
    assert "if (!pto::comm::BuildAsyncSession<pto::comm::DmaEngine::RDMA>(" in wrapper
    assert "simpler::rdma::make_session" not in wrapper
    assert "send_request_entry(ctx, request, session)" in wrapper
    assert "simpler::rdma::Session" not in wrapper
    assert "simpler::rdma::submit<" not in wrapper
    assert "pypto_rdma_make_session" in output.read_text()
    kernel = tmp_path / "constructor_kernel.cpp"
    kernel.write_text(wrapper)


@pytest.mark.parametrize("direction", ["put", "get"])
@pytest.mark.parametrize("rows", [1, 2])
def test_rdma_dynamic_view_requires_dense_non_singleton_rows(direction, rows):
    text = _program_source(direction).replace("[1, 64]", f"[{rows}, 64]")
    text = text.replace("peer: pl.Scalar[pl.INT32]", "peer: pl.Scalar[pl.INT32], count: pl.Scalar[pl.INDEX]")
    text = text.replace(
        "session = pld.system.make_session",
        f"target = pl.tensor.view(dst, [{rows}, count], offsets=[0, 0])\n"
        f"        source = pl.tensor.view(src, [{rows}, count], offsets=[0, 0])\n"
        "        session = pld.system.make_session",
    ).replace(
        f"pld.tensor.{direction}_async_event(dst, peer, src, session)",
        f"pld.tensor.{direction}_async_event(target, peer, source, session)",
    )
    text = text.replace("dst, event =", "target, event =")
    strategy = PassManager.get_strategy(OptimizationStrategy.Default)
    if rows == 1:
        optimized = strategy.run_passes(pl.parse_program(text))
        mlir = codegen.PTOCodegen().generate(optimized)
        assert f"func.call @pypto_rdma_{direction}_f32(" in mlir
        assert "arith.minui" in mlir
    else:
        with pytest.raises(
            (ValueError, Error, InvalidOperationError), match="static bounded inner|not dense"
        ):
            strategy.run_passes(pl.parse_program(text))


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("direction", ["get", "put", "get_then_put"])
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
@pytest.mark.parametrize("explicit_scratch", [False, True])
def test_rdma_native_adapter_ptoas(tmp_path, direction, planner, explicit_scratch):
    if not find_ptoas_binary():
        pytest.skip("PTOAS is required for native adapter compilation")
    directions = direction.split("_then_")
    extra = ""
    if len(directions) == 2:
        extra = (
            "second = pld.tensor.put_async_event(dst, peer, src, session)\n"
            "        pld.system.defer_wait_event(second[1])"
        )
    with passes.PassContext([], memory_planner=planner):
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(
            pl.parse_program(
                _program_source(directions[0], extra=extra, form="direct", explicit_scratch=explicit_scratch)
            )
        )
    source, output = tmp_path / "rdma.pto", tmp_path / "rdma.cpp"
    addressed = planner == passes.MemoryPlanner.PYPTO
    mlir = codegen.PTOCodegen().generate(optimized, emit_tile_addr=addressed)
    assert mlir.count("= func.call @pypto_rdma_make_session(") == 1
    # Keep the constructor's tile live for both memory planners, without rebinding it at submission.
    constructor = next(line for line in mlir.splitlines() if "func.call @pypto_rdma_make_session(" in line)
    scratch = constructor.split("(", 1)[1].split(")", 1)[0].split(",")[-1].strip()
    for op in directions:
        submit = next(line for line in mlir.splitlines() if f"func.call @pypto_rdma_{op}_f32(" in line)
        assert submit.split("(", 1)[1].split(",")[2].strip() == scratch
    source.write_text(mlir)
    _run_ptoas(
        str(source), str(output), ["--pto-arch=a3", f"--pto-level={'level3' if addressed else 'level2'}"]
    )
    generated = output.read_text()
    for op in directions:
        assert f"pypto_rdma_{op}_f32" in generated
    func = next(f for f in optimized.functions.values() if f.name == "kernel")
    wrapper = _generate_kernel_wrapper(func, generated)
    assert wrapper.count("pypto_rdma_native_scratch(storage)") == 1
    assert wrapper.count("BuildAsyncSession<pto::comm::DmaEngine::RDMA>") == 1
    assert "session.syncId" not in wrapper
    assert wrapper.count('#include "backend/rdma/rdma_completion_kernel.h"') == 1
    assert "const pto::comm::AsyncSession& session" in wrapper
    assert "if (!send_request_entry(ctx, request, session)) simpler::rdma::fail_request(ctx);" in wrapper
    kernel = tmp_path / "rdma_kernel.cpp"
    kernel.write_text(wrapper)


@pytest.mark.ptoas_compile
def test_rdma_mixed_wrappers_generate_both_cores(tmp_path):
    if not find_ptoas_binary():
        pytest.skip("PTOAS is required for mixed RDMA wrapper compilation")
    source = pl.parse_program("""@pl.program
class Mixed:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[16, 16], pl.FP16], b: pl.Tensor[[16, 16], pl.FP16],
               dst: pld.DistributedTensor[[1, 64], pl.FP32],
               src: pld.DistributedTensor[[1, 64], pl.FP32],
               out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        acc = pl.matmul(a, b, out_dtype=pl.FP32)
        out[0:16, 0:16] = acc
        scratch = pl.tile.create([1, 512], pl.UINT8, target_memory=pl.Mem.Vec)
        session = pld.system.make_session(pld.get_comm_ctx(src), scratch, engine=pld.CommEngine.RDMA)
        pair = pld.tensor.get_async_event(dst, 1, src, session)
        pld.system.defer_wait_event(pair[1], session)
""")
    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(source)
    files = pto_backend.generate(optimized, str(tmp_path))
    for path, contents in files.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(contents)
    kernels = [
        {
            "source": str(tmp_path / _get_kernel_output_path(func, "cpp")),
            "core_type": "aic" if func.func_type == ir.FunctionType.AIC else "aiv",
        }
        for func in optimized.functions.values()
        if func.func_type in (ir.FunctionType.AIC, ir.FunctionType.AIV)
    ]
    assert {kernel["core_type"] for kernel in kernels} == {"aic", "aiv"}
    for kernel in kernels:
        wrapper = Path(kernel["source"]).read_text()
        assert '"backend/rdma/rdma_completion_kernel.h"' in wrapper
        assert '"backend/urma/urma_completion_kernel.h"' not in wrapper


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
