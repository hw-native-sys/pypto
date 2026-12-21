# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: F722, F821
"""Explicit A3 RDMA Tile submission and deferred completion contracts."""

import re
import runpy
import shutil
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


def _has_rdma_compiler() -> bool:
    if not shutil.which("ccec"):
        return False
    from simpler_setup import KernelCompiler as SdkCompiler  # noqa: PLC0415

    flags = SdkCompiler("a2a3").incore_compile_cache_token("aiv")["flags"]
    return isinstance(flags, list) and "-DPTO_RDMA_BACKEND_IN_DIE_SUPPORTED" in flags


def _disable_rdma_compiler(monkeypatch: pytest.MonkeyPatch) -> None:
    from simpler_setup import KernelCompiler as SdkCompiler  # noqa: PLC0415

    # A3 capability is described by the SDK's effective flags. Model an SDK
    # without that capability to test stale-object and persistent-cache rejection.
    monkeypatch.setattr(SdkCompiler, "_incore_feature_defines", lambda self: [])
    assert not _has_rdma_compiler()


@pytest.fixture(autouse=True)
def a3_backend():
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)


def _program_source(direction="get", completion="defer", tensor=False, extra="", form="unpack"):
    assert not tensor, "Tensor RDMA is a later phase"
    call = f"pld.tile.{direction}_async(dst, peer, src, session)"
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
        scratch = pl.tile.create([1, 512], pl.UINT8, target_memory=pl.Mem.Vec)
        session = pld.system.make_session(pld.system.get_comm_ctx(src), scratch, engine=pld.CommEngine.RDMA)
        {submit}
        {extra}
"""


def program(direction="get", completion="defer", tensor=False, extra="", form="unpack"):
    return pl.parse_program(_program_source(direction, completion, tensor, extra, form))


def test_rdma_engine_value():
    assert int(pld.CommEngine.RDMA) == 4
    assert len({int(value) for value in pld.CommEngine}) == len(pld.CommEngine)


@pytest.mark.parametrize(
    "scratch",
    [
        None,
        "pl.tile.create([1, 256], pl.UINT8, target_memory=pl.Mem.Vec)",
        "pl.tile.create([2, 256], pl.UINT8, target_memory=pl.Mem.Vec)",
        "pl.tile.create([1, 512], pl.FP32, target_memory=pl.Mem.Vec)",
        "pl.tile.create([1, 512], pl.UINT8, target_memory=pl.Mem.Mat)",
    ],
)
def test_rdma_requires_compatible_explicit_scratch_at_construction(scratch):
    source = _program_source()
    if scratch is None:
        source = source.replace(", scratch, engine=", ", engine=")
    else:
        source = source.replace("pl.tile.create([1, 512], pl.UINT8, target_memory=pl.Mem.Vec)", scratch)
    with pytest.raises((ValueError, InvalidOperationError), match="scratch"):
        PassManager.get_strategy(OptimizationStrategy.Default).run_passes(pl.parse_program(source))


@pytest.mark.parametrize("engine", ["RDMA", "URMA"])
@pytest.mark.parametrize("with_transfer_scratch", [False, True])
def test_rdma_adapter_uses_session_engine_not_transfer_arity(engine, with_transfer_scratch):
    text = _program_source().replace(
        "src, session)", "src, session, scratch)" if with_transfer_scratch else "src, session)"
    )
    if engine == "URMA":
        text = text.replace(", scratch, engine=pld.CommEngine.RDMA", ", engine=pld.CommEngine.URMA")
    func = next(iter(pl.parse_program(text).functions.values()))
    adapter = generate_rdma_adapter(func)
    assert ("pypto_rdma_get_f32" in adapter) == (engine == "RDMA")


def test_urma_codegen_and_gm_scratch_follow_session_with_fifth_operand():
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    text = (
        _program_source()
        .replace(", scratch, engine=pld.CommEngine.RDMA", ", engine=pld.CommEngine.URMA")
        .replace("src, session)", "src, session, scratch)")
    )
    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(pl.parse_program(text))
    mlir = codegen.PTOCodegen().generate(optimized)
    assert "pto.comm.build_urma_session" in mlir
    assert "pypto_urma_scatter_get" in mlir
    assert "pypto_rdma_get" not in mlir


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
    ["cqe_policy=pld.UrmaCqePolicy.OneCqe", "submit_mode=pld.AsyncSubmitMode.Immediate", "batch_size=1"],
)
def test_rdma_does_not_silently_accept_urma_submission_controls(control):
    source = _program_source().replace("src, session)", f"src, session, {control})")
    with pytest.raises((ValueError, Error), match="RDMA Tile transfers do not support URMA"):
        PassManager.get_strategy(OptimizationStrategy.Default).run_passes(pl.parse_program(source))


@pytest.mark.parametrize("direction", ["get", "put"])
def test_tensor_rdma_is_followup_scope(direction):
    text = (
        _program_source(direction)
        .replace(
            f"pld.tile.{direction}_async(dst, peer, src, session)",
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
        extra="dst, later = pld.tile.get_async(dst, peer, src, session)\n"
        "        pld.system.defer_wait_event(later)"
    )
    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(pl.parse_program(text))
    mlir = codegen.PTOCodegen().generate(optimized)
    assert mlir.count("= func.call @pypto_rdma_make_session(") == 1
    assert mlir.count("func.call @pypto_rdma_get_f32(") == 2
    calls = []

    class Calls(ir.IRVisitor):
        def visit_call(self, op):
            calls.append(op)
            super().visit_call(op)

    func = next(f for f in optimized.functions.values() if f.name == "kernel")
    Calls().visit_stmt(func.body)
    constructor = next(op for op in calls if op.op.name == ir.get_op("pld.system.make_session").name)
    transfers = [op for op in calls if op.op.name == ir.get_op("pld.tile.get_async").name]
    assert len(transfers) == 2
    assert all(op.args[4].same_as(constructor.args[1]) for op in transfers)


@pytest.mark.ptoas_compile
def test_rdma_public_reload_rejects_disabled_sdk_with_stale_sidecar(tmp_path, monkeypatch):
    if not _has_rdma_compiler():
        pytest.skip("requires the RDMA-enabled A3 compiler, without allocating NPU devices")
    from pypto.ir.compiled_program import CompiledProgram  # noqa: PLC0415
    from pypto.runtime import ExecutionMode, pto_isa_include_dir  # noqa: PLC0415
    from pypto.runtime.device_runner import _compile_single_kernel  # noqa: PLC0415
    from pypto.runtime.kernel_compiler import KernelCompiler  # noqa: PLC0415

    source = pl.parse_program("""@pl.program
class Reload:
    @pl.function(type=pl.FunctionType.InCore)
    def transfer(self, src: pld.DistributedTensor[[1, 64], pl.FP32],
                 dst: pl.InOut[pld.DistributedTensor[[1, 64], pl.FP32]], peer: pl.Scalar[pl.INT32]):
        scratch = pl.tile.create([1, 512], pl.UINT8, target_memory=pl.Mem.Vec)
        session = pld.system.make_session(pld.get_comm_ctx(src), scratch, engine=pld.CommEngine.RDMA)
        pair = pld.tile.get_async(dst, peer, src, session)
        pld.system.defer_wait_event(pair[1], session)
        return pair[0]
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, src: pld.DistributedTensor[[1, 64], pl.FP32],
             dst: pl.InOut[pld.DistributedTensor[[1, 64], pl.FP32]], peer: pl.Scalar[pl.INT32]):
        return self.transfer(src, dst, peer)
""")
    replay, cold = tmp_path / "replay", tmp_path / "cold"
    for directory in (replay, cold):
        ir.compile(
            source,
            output_dir=str(directory),
            backend_type=BackendType.Ascend910,
            execution_mode=ExecutionMode.ONBOARD,
            dump_passes=False,
        )
    CompiledProgram.from_dir(replay).load()
    kernels = runpy.run_path(str(replay / "kernel_config.py"))["KERNELS"]
    assert len(kernels) == 1 and kernels[0]["core_type"] == "aiv"
    # Normal loading retains the linked ELF in the final cache. Prepare a real
    # source-adjacent ELF through the supported uncached compilation path.
    _compile_single_kernel(
        kernels[0],
        KernelCompiler("a2a3"),
        "a2a3",
        str(Path(pto_isa_include_dir()).parent),
        "tensormap_and_ringbuffer",
    )
    sidecars = list(replay.rglob("*.o"))
    assert sidecars, "the capable SDK must leave real ELFs for the replay regression"
    # Include an unkeyed object as well as the capability-keyed object to prove
    # neither can bypass the compiler's current SDK contract.
    # PTOAS emits intermediate C++ beside the compiled wrapper. Directory
    # iteration order must not choose that intermediate as the sidecar owner.
    generated = Path(kernels[0]["source"])
    matching = next(
        path
        for path in sidecars
        if path.parent == generated.parent and path.name.startswith(generated.stem + "_")
    )
    generated.with_suffix(".o").write_bytes(matching.read_bytes())
    _disable_rdma_compiler(monkeypatch)
    for directory in (replay, cold):
        with pytest.raises(RuntimeError, match="IN_DIE backend"):
            CompiledProgram.from_dir(directory).load()


@pytest.mark.ptoas_compile
def test_rdma_persistent_jit_ready_rejects_disabled_sdk(tmp_path, monkeypatch):
    if not _has_rdma_compiler():
        pytest.skip("requires the RDMA-enabled A3 compiler, without allocating NPU devices")
    from pypto import CacheConfig, cache_stats  # noqa: PLC0415
    from pypto.jit._toolchain import capture_toolchain  # noqa: PLC0415
    from pypto.runtime import ExecutionMode, RunConfig  # noqa: PLC0415

    @pl.jit.incore
    def transfer(
        src: pld.DistributedTensor[[1, 64], pl.FP32],
        dst: pl.InOut[pld.DistributedTensor[[1, 64], pl.FP32]],
        peer: pl.Scalar[pl.INT32],
    ):
        scratch = pl.tile.create([1, 512], pl.UINT8, target_memory=pl.Mem.Vec)
        session = pld.system.make_session(pld.get_comm_ctx(src), scratch, engine=pld.CommEngine.RDMA)
        pair = pld.tile.get_async(dst, peer, src, session)
        pld.system.defer_wait_event(pair[1], session)
        return pair[0]

    @pl.jit
    def entry(
        src: pld.DistributedTensor[[1, 64], pl.FP32],
        dst: pl.InOut[pld.DistributedTensor[[1, 64], pl.FP32]],
        peer: pl.Scalar[pl.INT32],
    ):
        return transfer(src, dst, peer)

    config = RunConfig(
        backend_type=BackendType.Ascend910,
        execution_mode=ExecutionMode.ONBOARD,
        cache_config=CacheConfig(enabled=True, root=tmp_path / "cache"),
    )
    # The unit harness installs pass-dump hooks, which deliberately bypass
    # persistence. Use the ordinary no-diagnostics context for this cache test.
    with passes.PassContext([]):
        identity = capture_toolchain("a2a3", "tensormap_and_ringbuffer")
        assert identity.usable, identity.failures
        compiled = entry.compile(config=config)
        compiled.load()  # Compiles/publishes READY ELFs; does not execute on devices.
        before = cache_stats()
        entry._artifact_objects.clear()
        entry.compile(config=config).load()
        assert cache_stats().ready_hits == before.ready_hits + 1, "must exercise an actual disk READY hit"
        # Keep the in-memory object and persistent READY files. SDK capability
        # removal must change identity before either path can return these ELFs.
        _disable_rdma_compiler(monkeypatch)
        with pytest.raises(RuntimeError, match="IN_DIE backend"):
            entry.compile(config=config).load()
        assert cache_stats().ready_hits == before.ready_hits + 1


@pytest.mark.parametrize("direction", ["put", "get"])
def test_rdma_contiguous_window_view_preserves_offset(direction):
    text = _program_source(direction).replace(
        "session = pld.system.make_session",
        "target = pl.tensor.view(dst, [1, 16], offsets=[0, 16])\n"
        "        source = pl.tensor.view(src, [1, 16], offsets=[0, 16])\n"
        "        session = pld.system.make_session",
    )
    text = text.replace(
        f"pld.tile.{direction}_async(dst, peer, src, session)",
        f"pld.tile.{direction}_async(target, peer, source, session)",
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


@pytest.mark.parametrize("discard_result", [False, True])
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
def test_rdma_constructor_without_transfers_compiles(tmp_path, discard_result, planner):
    if not find_ptoas_binary():
        pytest.skip("PTOAS is required for session constructor compilation")
    text = (
        _program_source()
        .replace("dst, event = pld.tile.get_async(dst, peer, src, session)", "")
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
    if _has_rdma_compiler():
        from pypto.runtime import pto_isa_include_dir  # noqa: PLC0415
        from pypto.runtime.kernel_compiler import KernelCompiler  # noqa: PLC0415

        binary = KernelCompiler("a2a3").compile_incore(
            str(kernel),
            core_type="aiv",
            pto_isa_root=str(Path(pto_isa_include_dir()).parent),
            runtime_name="tensormap_and_ringbuffer",
        )
        assert binary.startswith(b"\x7fELF")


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
        f"pld.tile.{direction}_async(dst, peer, src, session)",
        f"pld.tile.{direction}_async(target, peer, source, session)",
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


@pytest.mark.parametrize("direction", ["get", "put", "get_then_put"])
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
def test_rdma_native_adapter_ptoas(tmp_path, direction, planner):
    if not find_ptoas_binary():
        pytest.skip("PTOAS is required for native adapter compilation")
    directions = direction.split("_then_")
    extra = ""
    if len(directions) == 2:
        extra = (
            "second = pld.tile.put_async(dst, peer, src, session)\n"
            "        pld.system.defer_wait_event(second[1])"
        )
    with passes.PassContext([], memory_planner=planner):
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(
            program(directions[0], extra=extra, form="direct")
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
    if _has_rdma_compiler():
        from pypto.runtime import pto_isa_include_dir  # noqa: PLC0415
        from pypto.runtime.kernel_compiler import KernelCompiler  # noqa: PLC0415

        binary = KernelCompiler("a2a3").compile_incore(
            str(kernel),
            core_type="aiv",
            pto_isa_root=str(Path(pto_isa_include_dir()).parent),
            runtime_name="tensormap_and_ringbuffer",
        )
        assert binary.startswith(b"\x7fELF")


@pytest.mark.ptoas_compile
def test_rdma_mixed_wrappers_compile_both_core_artifacts(tmp_path):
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
        pair = pld.tile.get_async(dst, 1, src, session)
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
    # Ordinary unit checks verify both wrappers/PTOAS. Dedicated RDMA
    # validation additionally compiles both complete device ELFs, without NPU use.
    if _has_rdma_compiler():
        from pypto.runtime import pto_isa_include_dir  # noqa: PLC0415
        from pypto.runtime.kernel_compiler import KernelCompiler  # noqa: PLC0415

        compiler = KernelCompiler("a2a3")
        for kernel in kernels:
            binary = compiler.compile_incore(
                kernel["source"],
                core_type=kernel["core_type"],
                pto_isa_root=str(Path(pto_isa_include_dir()).parent),
                runtime_name="tensormap_and_ringbuffer",
            )
            assert binary.startswith(b"\x7fELF")
            (tmp_path / f"{kernel['core_type']}-{Path(kernel['source']).stem}.elf").write_bytes(binary)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
