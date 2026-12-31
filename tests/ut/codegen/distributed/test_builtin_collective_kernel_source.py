# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: F722, F821

"""The HOST and CHIP rails must render one shared builtin collective kernel.

``pld.tensor.all_to_all_v`` has two managed lowering rails. Both render their
AIV kernel from the *same* template
(``pypto/runtime/builtins/collectives/all_to_all_v/templates/kernel.cpp.in``):

- HOST/L3 — ``LowerHostTensorCollectives`` emits ``builtin.tensor.all_to_all_v``
  and the distributed codegen renders the template into
  ``next_levels/builtin.tensor.all_to_all_v__fp32/``.
- CHIP/L2 — ``LowerL2TensorCollectives`` synthesizes an AIV function carrying
  ``builtin_template_dir`` / ``builtin_template_vars``, and the PTO backend
  renders the same template into the chip sub-build.

``dtype_cpp`` is the only substitution either rail makes and both give it the
same value, so the rendered sources must be **byte-identical**. That is the
property under test: it is what makes "one transport implementation, two rails"
true rather than aspirational. A change that reintroduces a per-rail difference
in the kernel body — an extra template variable, a rail-specific ``#ifdef`` —
fails here, instead of silently forking the transport into two implementations
that can drift apart on the wire.

This is a compile-only check: no device is dispatched and ptoas is skipped, so
it belongs here rather than in the hardware ST. (It lived in the ST briefly;
compiling a second distributed program inside a test that then dispatches its
own destabilised the run and cost device force-resets.)
"""

import re
import shutil
import subprocess
from pathlib import Path

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import codegen, ir
from pypto._artifact_contract import ArtifactExecutionMode
from pypto.backend import pto_backend
from pypto.backend.pto_backend import (
    _render_builtin_kernel_sources,
    _render_builtin_template,
    _resolve_builtin_template_dir,
)
from pypto.ir import DistributedConfig
from pypto.ir.compile import _compile_to_files
from pypto.pypto_core import passes
from pypto.pypto_core.backend import BackendType


@pytest.fixture(autouse=True)
def _property_verification_only():
    """Property verification without the print -> parse roundtrip check.

    These tests assert rendered kernel artifacts. Complete distributed IR text
    roundtrips are checked with the default instrument in the materialization
    and host-collective transform tests.
    """
    with passes.PassContext([passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)]):
        yield


SIZE = 64
NR = 2
MAX_RECV = 4
TOTAL = NR * MAX_RECV


def _dtype_of(name: str):
    return {"fp32": pl.FP32, "int8": pl.INT8}[name]


def _variant_of(name: str) -> str:
    return f"builtin.tensor.all_to_all_v__{name}"


def _l2_kernel_of(name: str) -> str:
    return f"__builtin_all_to_all_v__{name}.cpp"


def _build_chip_rail_program(dtype_name: str = "fp32", core_num: int = 1, signal_stride: int = 1):
    """CHIP/L2 rail: the collective written in a CHIP orchestration body.

    Identical to the HOST program below except for *where* the collective is
    written — same five windows, same host allocation, same comm domain. That
    one difference is the whole point of the comparison.

    ``core_num`` / ``signal_stride`` choose the requested block limit and the
    signal's per-block lane count ``S`` (the signal is ``[NR, S]``).
    """
    dtype = _dtype_of(dtype_name)
    payload_bytes = TOTAL * SIZE * dtype.get_byte()
    i32_bytes = NR * pl.INT32.get_byte()
    signal_bytes = NR * signal_stride * pl.INT32.get_byte()

    @pl.program
    class ChipRail:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], dtype]],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], dtype]],
            signal: pl.InOut[pld.DistributedTensor[[NR, signal_stride], pl.INT32]],
            counts: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
        ):
            pld.tensor.all_to_all_v(stage, data, signal, counts, recv, core_num=core_num)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            stage_buf = pld.alloc_window_buffer(payload_bytes)
            data_buf = pld.alloc_window_buffer(payload_bytes)
            signal_buf = pld.alloc_window_buffer(signal_bytes)
            counts_buf = pld.alloc_window_buffer(i32_bytes)
            recv_buf = pld.alloc_window_buffer(i32_bytes)

            for r in pl.range(pld.world_size()):
                stage = pld.window(stage_buf, [TOTAL, SIZE], dtype=dtype)
                data = pld.window(data_buf, [TOTAL, SIZE], dtype=dtype)
                sig = pld.window(signal_buf, [NR, signal_stride], dtype=pl.INT32)
                counts = pld.window(counts_buf, [NR, 1], dtype=pl.INT32)
                recv = pld.window(recv_buf, [NR, 1], dtype=pl.INT32)
                self.chip_pipeline(stage, data, sig, counts, recv, device=r)

    return ChipRail


def _build_runtime_core_num_program(signal_stride: int = 8):
    """CHIP rail with ``core_num`` as a runtime scalar rather than a literal.

    Same five windows as ``_build_chip_rail_program``; the only difference is
    that the block limit arrives at run time, which is what RFC #2521 O2 adds.
    """
    dtype = pl.FP32
    payload_bytes = TOTAL * SIZE * dtype.get_byte()
    i32_bytes = NR * pl.INT32.get_byte()
    signal_bytes = NR * signal_stride * pl.INT32.get_byte()

    @pl.program
    class RuntimeCoreNum:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], dtype]],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], dtype]],
            signal: pl.InOut[pld.DistributedTensor[[NR, signal_stride], pl.INT32]],
            counts: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            core_num: pl.Scalar[pl.INDEX],
        ):
            pld.tensor.all_to_all_v(stage, data, signal, counts, recv, core_num=core_num)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, core_num: pl.Scalar[pl.INDEX]):
            stage_buf = pld.alloc_window_buffer(payload_bytes)
            data_buf = pld.alloc_window_buffer(payload_bytes)
            signal_buf = pld.alloc_window_buffer(signal_bytes)
            counts_buf = pld.alloc_window_buffer(i32_bytes)
            recv_buf = pld.alloc_window_buffer(i32_bytes)

            for r in pl.range(pld.world_size()):
                stage = pld.window(stage_buf, [TOTAL, SIZE], dtype=dtype)
                data = pld.window(data_buf, [TOTAL, SIZE], dtype=dtype)
                sig = pld.window(signal_buf, [NR, signal_stride], dtype=pl.INT32)
                counts = pld.window(counts_buf, [NR, 1], dtype=pl.INT32)
                recv = pld.window(recv_buf, [NR, 1], dtype=pl.INT32)
                self.chip_pipeline(stage, data, sig, counts, recv, core_num, device=r)

    return RuntimeCoreNum


def _build_host_rail_program(dtype_name: str = "fp32"):
    """HOST/L3 rail: the collective written in the host orchestrator.

    Mirrors the CHIP program: same five windows, same one dispatch per rank.
    The dispatched orchestration here does *not* hold the collective — that is
    the single difference under test — but it must still exist, because
    ``MaterializeCommDomainScopes`` infers a window's comm domain from the
    dispatches that consume it.
    """
    dtype = _dtype_of(dtype_name)
    payload_bytes = TOTAL * SIZE * dtype.get_byte()
    i32_bytes = NR * pl.INT32.get_byte()

    @pl.program
    class HostRail:
        @pl.function(type=pl.FunctionType.InCore)
        def touch_step(
            self,
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], dtype]],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], dtype]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            counts: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
        ):
            """Touch every window, so each one has an inferable comm domain."""
            row = pl.load(stage, [0, 0], [1, SIZE])
            data = pl.store(row, [0, 0], data)
            # Read-back-and-write rather than a constant: the point is only to
            # give each window a consuming dispatch, and a scalar constant would
            # need a dtype-matched Scalar the DSL does not mint from a literal.
            for d in pl.range(NR):
                pl.write(counts, [d, 0], pl.read(counts, [d, 0]))
                pl.write(recv, [d, 0], pl.read(recv, [d, 0]))
                pl.write(signal, [d, 0], pl.read(signal, [d, 0]))

        @pl.function(type=pl.FunctionType.Orchestration)
        def touch_orch(
            self,
            stage: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], dtype]],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], dtype]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            counts: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
        ):
            self.touch_step(stage, data, signal, counts, recv)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            stage_buf = pld.alloc_window_buffer(payload_bytes)
            data_buf = pld.alloc_window_buffer(payload_bytes)
            signal_buf = pld.alloc_window_buffer(i32_bytes)
            counts_buf = pld.alloc_window_buffer(i32_bytes)
            recv_buf = pld.alloc_window_buffer(i32_bytes)

            stage = pld.window(stage_buf, [TOTAL, SIZE], dtype=dtype)
            data = pld.window(data_buf, [TOTAL, SIZE], dtype=dtype)
            sig = pld.window(signal_buf, [NR, 1], dtype=pl.INT32)
            counts = pld.window(counts_buf, [NR, 1], dtype=pl.INT32)
            recv = pld.window(recv_buf, [NR, 1], dtype=pl.INT32)

            for r in pl.range(pld.world_size()):
                r_stage = pld.window(stage_buf, [TOTAL, SIZE], dtype=dtype)
                r_data = pld.window(data_buf, [TOTAL, SIZE], dtype=dtype)
                r_sig = pld.window(signal_buf, [NR, 1], dtype=pl.INT32)
                r_counts = pld.window(counts_buf, [NR, 1], dtype=pl.INT32)
                r_recv = pld.window(recv_buf, [NR, 1], dtype=pl.INT32)
                self.touch_orch(r_stage, r_data, r_sig, r_counts, r_recv, device=r)

            pld.tensor.all_to_all_v(stage, data, sig, counts, recv)

    return HostRail


def _compile(program, tmp_path, name):
    return ir.compile(
        program,
        output_dir=str(tmp_path / name),
        platform="a2a3",
        skip_ptoas=True,
        dump_passes=False,
        distributed_config=DistributedConfig(device_ids=list(range(NR)), num_sub_workers=0),
    )


def _sole_file(directory, pattern):
    matches = sorted(directory.glob(pattern))
    assert len(matches) == 1, f"expected exactly one {pattern} under {directory}, got {matches}"
    return matches[0]


_OPERANDS = ("input", "send_counts", "target", "signal", "recv_counts")
_INDEXED_OPERANDS = ("input", "send_counts", "index", "target", "signal", "recv_counts")


def _assert_exchange_abi(kernel, orchestration, *, indexed=False):
    operands = _INDEXED_OPERANDS if indexed else _OPERANDS
    slots = [f"{name}_tensor" for name in operands] + ["counts_ctx", "comm_ctx", "signal_ctx"]
    reads = re.findall(r"(\w+) = reinterpret_cast<.*?>\(args\[(\d+)\]\);", kernel)
    assert reads == [(name, str(i)) for i, name in enumerate(slots)]
    inputs = ["ext_inp", "ext_counts", "ext_index"] if indexed else ["ext_stage", "ext_counts"]
    packed = re.findall(r"\.add_(input|inout|scalar)\((\w+)\)", orchestration)
    assert packed == [
        *(("input", name) for name in inputs),
        ("inout", "ext_data"),
        ("inout", "ext_signal"),
        ("inout", "ext_recv"),
        ("scalar", "counts_ctx"),
        ("scalar", "data_ctx"),
        ("scalar", "signal_ctx"),
    ]


@pytest.mark.parametrize("dtype_name", ["fp32", "int8"])
def test_both_rails_render_a_byte_identical_builtin_kernel(tmp_path, dtype_name):
    """The two rails' rendered kernel sources must match exactly."""
    chip = _compile(_build_chip_rail_program(dtype_name), tmp_path, f"chip_{dtype_name}")
    host = _compile(_build_host_rail_program(dtype_name), tmp_path, f"host_{dtype_name}")

    chip_kernel = (
        chip.output_dir / "next_levels" / "chip_pipeline" / "kernels" / "aiv" / _l2_kernel_of(dtype_name)
    )
    assert chip_kernel.is_file(), f"expected the rendered CHIP kernel at {chip_kernel}"
    host_kernel = _sole_file(
        host.output_dir / "next_levels" / _variant_of(dtype_name) / "kernels" / "aiv", "*.cpp"
    )

    assert host_kernel.read_text() == chip_kernel.read_text(), (
        "HOST and CHIP rails must render the same builtin kernel source; a difference means "
        "the two rails no longer share one transport implementation"
    )

    _assert_exchange_abi(chip_kernel.read_text(), _chip_orchestration_sources(chip.output_dir))
    host_dir = host.output_dir / "next_levels" / _variant_of(dtype_name)
    entry = _sole_file(host_dir / "orchestration", "*.cpp").read_text()
    assert re.findall(r"params.add_(?:input|inout)\((\w+)\)", entry) == list(_OPERANDS)
    assert re.findall(r"params.add_scalar\(orch_args.scalar\((\d+)\)", entry) == ["3", "1", "2"]
    config = (host_dir / "kernel_config.py").read_text()
    assert '"signature": [_D.IN, _D.IN, _D.INOUT, _D.INOUT, _D.INOUT]' in config
    assert 'ORCHESTRATION["signature"].extend(' not in config


def _chip_orchestration_sources(output_dir) -> str:
    """Every emitted CHIP-orchestration C++ source of ``chip_pipeline``, concatenated."""
    sources = sorted((output_dir / "next_levels" / "chip_pipeline").rglob("*.cpp"))
    orchestration = [s for s in sources if "orchestration" in s.parts]
    assert orchestration, f"expected an emitted orchestration source under {output_dir}"
    return "\n".join(s.read_text() for s in orchestration)


def _assert_mesh_read_done_order(source: str) -> None:
    # MTE2/V flags cannot delay the scalar notification that lets peers overwrite the chunk.
    load = source.index("TLOAD(recv_tile, remote_g);")
    reduced = source.index("wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);", load)
    wait = source.index("TWAIT(sig, read_done_expected,", reduced)
    before_notify, notify = source[reduced:wait].split("for (int peer = 0;", 1)
    assert "pipe_barrier(PIPE_ALL);" in [line.strip() for line in before_notify.splitlines()]
    assert "pto::comm::TNOTIFY(sig, static_cast<int32_t>(1), pto::comm::NotifyOp::AtomicAdd);" in notify


@pytest.mark.parametrize(
    ("mode", "dtype", "op", "suffix", "instruction"),
    [
        ("mesh", dtype, op, suffix, instruction)
        for dtype in (pl.FP16, pl.FP32)
        for op, suffix, instruction in (
            (pld.ReduceOp.Sum, "sum", "TADD"),
            (pld.ReduceOp.Max, "max", "TMAX"),
            (pld.ReduceOp.Min, "min", "TMIN"),
            (pld.ReduceOp.Prod, "prod", "TMUL"),
        )
    ]
    + [("ring", pl.FP32, pld.ReduceOp.Sum, "sum", "TPUT<pto::AtomicType::AtomicAdd>")],
)
def test_allreduce_shared_kernel_and_context_order(tmp_path, mode, dtype, op, suffix, instruction):
    """Compile both paths together and check the exact ABI at the AIV boundary."""
    width = 3
    data_bytes = SIZE * dtype.get_byte()
    rows, cols = (2 * NR - 1, NR * width) if mode == "ring" else (NR, width)

    @pl.program
    class AllReduce:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            data: pl.InOut[pld.DistributedTensor[[SIZE], dtype]],
            signal: pl.InOut[pld.DistributedTensor[[rows, cols], pl.INT32]],
        ):
            pld.tensor.allreduce(data, signal, op=op, mode=mode, core_num=width)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(data_bytes)
            signal_buf = pld.alloc_window_buffer(rows * cols * pl.INT32.get_byte())
            data = pld.window(data_buf, [SIZE], dtype=dtype)
            signal = pld.window(signal_buf, [rows, cols], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                rank_data = pld.window(data_buf, [SIZE], dtype=dtype)
                rank_signal = pld.window(signal_buf, [rows, cols], dtype=pl.INT32)
                self.chip_pipeline(rank_data, rank_signal, worker=r)
            pld.tensor.allreduce(data, signal, op=op, mode=mode, core_num=width)

    result = _compile(AllReduce, tmp_path, mode)
    name = "allreduce_ring" if mode == "ring" else "allreduce"
    variant = f"{suffix}__{'fp16' if dtype == pl.FP16 else 'fp32'}"
    root = result.output_dir / "next_levels"
    chip = root / "chip_pipeline" / "kernels" / "aiv" / f"__builtin_{name}__{variant}.cpp"
    host = root / f"builtin.tensor.{name}__{variant}"
    source = chip.read_text()
    assert source == _sole_file(host / "kernels" / "aiv", "*.cpp").read_text()
    assert f"{instruction}(" in source
    if mode == "mesh":
        _assert_mesh_read_done_order(source)
    assert "comm_ctx = reinterpret_cast<__gm__ CommContext *>(args[2])" in source
    assert "signal_ctx = reinterpret_cast<__gm__ CommContext *>(args[3])" in source
    assert "static_cast<int>(comm_ctx->rankNum)" in source
    entry = _sole_file(host / "orchestration", "*.cpp").read_text()
    assert "orch_args.scalar<int16_t>(3)" in entry
    assert "rt_set_outer_calendar_hash(static_cast<uint64_t>(core_num));" in entry
    assert ".launch_spec.set_block_num(core_num)" in entry
    assert ".launch_spec.set_require_sync_start(true)" in entry
    assert ".expected_arg_count = 6" in entry
    assert ".add_scalar(3)" in (result.output_dir / "orchestration" / "host_orch.py").read_text()
    assert re.findall(r"params.add_scalar\(orch_args.scalar\((\d+)\)", entry) == ["1", "2"]
    orch = _chip_orchestration_sources(result.output_dir)
    assert orch.count("rt_submit_aiv_task(") == 1
    assert re.findall(r"\.add_inout\((\w+)\)", orch) == ["ext_data", "ext_signal"]
    assert re.findall(r"\.add_scalar\((\w+)\)", orch) == ["data_ctx", "signal_ctx"]
    assert ".launch_spec.set_block_num(3)" in orch
    assert ".launch_spec.set_require_sync_start(true)" in orch


@pytest.mark.parametrize(("mode", "rows", "cols"), [("mesh", 2, 4), ("ring", 3, 8)])
def test_dynamic_allreduce_uses_spmd_guard(tmp_path, mode, rows, cols):
    @pl.program
    class DynamicLaunch:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            data: pl.InOut[pld.DistributedTensor[[SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[rows, cols], pl.INT32]],
            width: pl.Scalar[pl.INT64],
        ):
            data = pld.tensor.allreduce(data, signal, mode=mode, core_num=pl.cast(width + 1, pl.INT16))

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, requested: pl.Tensor[[1], pl.INT64]):
            width = pl.read(requested, [0])
            data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(rows * cols * pl.INT32.get_byte())
            for r in pl.range(pld.world_size()):
                data = pld.window(data_buf, [SIZE], dtype=pl.FP32)
                signal = pld.window(signal_buf, [rows, cols], dtype=pl.INT32)
                self.chip_pipeline(data, signal, width, worker=r)

    result = _compile(DynamicLaunch, tmp_path, mode)
    orch = _chip_orchestration_sources(result.output_dir)
    # LegalizeSpmdLaunches evaluates a compound width once, then guards
    # and submits the same SSA value as for an ordinary dynamic SPMD call.
    assert orch.count("(width + 1)") == 1
    assert "int16_t spmd_core_num" in orch
    guard = orch.index("if ((0 < spmd_core_num))")
    launch = orch.index(".launch_spec.set_block_num(spmd_core_num)")
    sync = orch.index(".launch_spec.set_require_sync_start(true)")
    assert guard < launch < sync < orch.index("rt_submit_aiv_task(")
    assert re.findall(r"\.add_scalar\((\w+)\)", orch) == ["data_ctx", "signal_ctx"]


def test_allreduce_rejects_width_folded_to_zero(tmp_path):
    # Simplify proves that the requested width is a static zero before the
    # launch guard is built. Only an unknown runtime width can skip a task.
    @pl.program
    class Folded:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(
            self,
            data: pl.InOut[pld.DistributedTensor[[SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[2, 4], pl.INT32]],
            w: pl.Scalar[pl.INT16],
        ):
            data = pld.tensor.allreduce(data, signal, core_num=w - w)

    with pytest.raises(ValueError, match="CHIP allreduce core_num must be positive, got 0"):
        ir.compile(Folded, platform="a5sim", output_dir=str(tmp_path), skip_ptoas=True)


@pytest.mark.parametrize("limit", [2, 3])
def test_chip_rail_multi_block_request_emits_the_launch_spec(tmp_path, limit):
    """Limits 2 and 3 over two ranks both launch a two-block, sync-start gang.

    The four signal columns provide capacity. The two rows determine the rank count.
    """
    chip = _compile(_build_chip_rail_program(core_num=limit, signal_stride=4), tmp_path, "chip_multi")
    source = _chip_orchestration_sources(chip.output_dir)
    assert re.search(r"\.launch_spec\.\w+\(2\);", source), source
    assert ".launch_spec.set_require_sync_start(true);" in source, source


def test_runtime_core_num_launch_width_is_the_admitted_width(tmp_path):
    """The launch spec carries ``B`` itself, and LegalizeSpmdLaunches wraps it.

    A runtime width is opaque to range analysis, so the launch is emitted inside
    ``if (B > 0)`` with a preserved empty path. That wrapper is the correct
    handling for a non-positive request; clamping the width to ``max(B, 1)``
    would instead launch one block for a malformed call.
    """
    chip = _compile(_build_runtime_core_num_program(), tmp_path, "chip_runtime_width")
    source = _chip_orchestration_sources(chip.output_dir)
    launch = re.search(r"\.launch_spec\.set_block_num\((\w+)\);", source)
    assert launch, source
    blocks = launch.group(1)
    assert not re.search(r"\.launch_spec\.set_block_num\(std::max", source), source
    assert ".launch_spec.set_require_sync_start(true);" in source, source
    # LegalizeSpmdLaunches owns the non-positive case; it emits the comparison
    # with the constant on the left.
    assert re.search(rf"if \(\(?0 < {re.escape(blocks)}\)", source), source
    assert source.count("rt_submit_aiv_task(") == 1, source
    assert "rt_available_aiv_count" not in source, source


def test_host_build_graph_dynamic_limit_uses_original_scalar_slot(tmp_path):
    @pl.program
    class ExternalDomains:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            stage: pl.Tensor[[TOTAL, SIZE], pl.FP32],
            counts: pld.DistributedTensor[[NR, 1], pl.INT32],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 8], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            limit: pl.Scalar[pl.INDEX],
        ):
            pld.tensor.all_to_all_v(stage, data, signal, counts, recv, core_num=limit)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(
            self,
            stage: pl.Tensor[[TOTAL, SIZE], pl.FP32],
            counts: pld.DistributedTensor[[NR, 1], pl.INT32],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[NR, 8], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
            limit: pl.Scalar[pl.INDEX],
        ):
            self.chip_pipeline(stage, counts, data, signal, recv, limit, device=1)

    with passes.PassContext(
        [passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)],
        runtime=passes.RuntimeKind.HOST_BUILD_GRAPH,
    ):
        chip = _compile(ExternalDomains, tmp_path, "chip_host_domain_width")
    source = _chip_orchestration_sources(chip.output_dir)
    assert "int64_t limit = orch_args.scalar<int64_t>(0)" in source
    assert "->rankNum" not in source
    host = (chip.output_dir / "orchestration" / "host_orch.py").read_text()
    assert ".domain_size" not in host
    assert ".add_scalar(limit" in host


@pytest.mark.parametrize("width", ["3", "limit"], ids=["literal", "dynamic"])
def test_standalone_host_build_graph_exchange_width(tmp_path, width):
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.Graph)
    def exchange(
        self,
        stage: pl.Tensor[[8, 64], pl.FP32],
        counts: pld.DistributedTensor[[2, 1], pl.INT32],
        data: pl.InOut[pld.DistributedTensor[[8, 64], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[2, 2], pl.INT32]],
        recv: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        limit: pl.Scalar[pl.INDEX],
    ):
        pld.tensor.all_to_all_v(stage, data, signal, counts, recv, core_num={width})

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        stage: pl.Tensor[[8, 64], pl.FP32],
        counts: pld.DistributedTensor[[2, 1], pl.INT32],
        data: pl.InOut[pld.DistributedTensor[[8, 64], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[2, 2], pl.INT32]],
        recv: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        limit: pl.Scalar[pl.INDEX],
    ):
        self.exchange(stage, counts, data, signal, recv, limit)
""")
    with passes.PassContext(
        [passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)],
        runtime=passes.RuntimeKind.HOST_BUILD_GRAPH,
    ):
        ir.compile(program, output_dir=str(tmp_path), skip_ptoas=True)
    source = (tmp_path / "orchestration" / "main.cpp").read_text()
    if width == "limit":
        key = re.search(r"\b\w+_config\.(scalar_\d+) = to_u64\(a2av_blocks_\d+\);", source)
        assert key, source
        assert f".set_block_num(from_u64<int64_t>(_pypto_graph_config.{key.group(1)}));" in source
    else:
        assert ".launch_spec.set_block_num(2);" in source
    assert "_nranks" not in source


def test_literal_core_num_emits_no_runtime_prelude(tmp_path):
    """A literal request folds ``B`` at compile time and reads no rank count."""
    chip = _compile(_build_chip_rail_program(core_num=2, signal_stride=2), tmp_path, "chip_literal_prelude")
    source = _chip_orchestration_sources(chip.output_dir)
    assert "reinterpret_cast<const int32_t*>" not in source, source
    assert "a2av_blocks_" not in source, source
    assert "rt_available_aiv_count" not in source, source


def test_runtime_core_num_still_renders_the_shared_kernel(tmp_path):
    """One binary serves any runtime ``L`` (RFC #2521 §12.1).

    The width lives in the launch spec, so the kernel is the same bytes the
    literal rail renders -- which is also the tripwire for a change that tried
    to pass the width as a kernel argument.
    """
    runtime = _compile(_build_runtime_core_num_program(), tmp_path, "chip_runtime_kernel")
    literal = _compile(_build_chip_rail_program(core_num=2, signal_stride=2), tmp_path, "chip_literal_kernel")
    runtime_kernel = (
        runtime.output_dir / "next_levels" / "chip_pipeline" / "kernels" / "aiv" / _l2_kernel_of("fp32")
    )
    literal_kernel = (
        literal.output_dir / "next_levels" / "chip_pipeline" / "kernels" / "aiv" / _l2_kernel_of("fp32")
    )
    assert runtime_kernel.read_text() == literal_kernel.read_text()


def test_chip_rail_single_block_request_emits_no_launch_spec(tmp_path):
    """``core_num=1`` is unchanged: a plain single-block task, no gang launch."""
    chip = _compile(_build_chip_rail_program(core_num=1), tmp_path, "chip_single")
    assert ".launch_spec." not in _chip_orchestration_sources(chip.output_dir)


def test_hbg_chip_collective_anchors_native_peer_barriers(tmp_path):
    # The kernel template contains the peer barrier. The lowered IR only
    # carries a reference to the template, so an IR-only scan would miss it.
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        chip = _compile(_build_chip_rail_program(), tmp_path, "chip_hbg")
    source = _chip_orchestration_sources(chip.output_dir)
    assert source.index(".launch_spec.set_phase_anchor(true);") < source.index("rt_submit_aiv_task")
    # This synchronous exchange only needs the peer barrier anchor.
    assert "set_may_defer" not in source


def test_multi_block_chip_rail_still_renders_the_shared_kernel(tmp_path):
    """A multi-block request must not fork the kernel from the HOST rail's.

    The launch spec is a call attr, not a kernel parameter, so the rendered
    source stays byte-identical — the tripwire for a future "just pass it as an
    argument" change that would shift the CommContext off ``args[5]``.
    """
    chip = _compile(_build_chip_rail_program(core_num=2, signal_stride=2), tmp_path, "chip_multi_kernel")
    host = _compile(_build_host_rail_program(), tmp_path, "host_multi_kernel")
    chip_kernel = (
        chip.output_dir / "next_levels" / "chip_pipeline" / "kernels" / "aiv" / _l2_kernel_of("fp32")
    )
    host_kernel = _sole_file(
        host.output_dir / "next_levels" / _variant_of("fp32") / "kernels" / "aiv", "*.cpp"
    )
    assert chip_kernel.is_file(), f"expected the rendered CHIP kernel at {chip_kernel}"
    assert host_kernel.read_text() == chip_kernel.read_text()


def test_chip_rail_emits_no_builtin_chip_dispatch(tmp_path):
    """The CHIP rail keeps the collective inside the caller's own pipeline.

    A ``next_levels/builtin.tensor.*`` directory would mean the HOST fan-out
    rail ran, i.e. the collective became a nested L2 orchestration task instead
    of one AIV task of ``chip_pipeline``.
    """
    chip = _compile(_build_chip_rail_program(), tmp_path, "chip")

    next_levels = sorted(p.name for p in (chip.output_dir / "next_levels").iterdir())
    assert next_levels == ["chip_pipeline"], next_levels


def test_host_rail_still_emits_its_builtin_chip_dispatch(tmp_path):
    """The HOST rail is unchanged — the fan-out dispatch is still its shape.

    Pins the contrast the CHIP rail is defined against, so a regression that
    silently routed HOST calls through the CHIP rail would not pass unnoticed.
    """
    host = _compile(_build_host_rail_program(), tmp_path, "host")

    next_levels = sorted(p.name for p in (host.output_dir / "next_levels").iterdir())
    assert _variant_of("fp32") in next_levels, next_levels
    entry = _sole_file(host.output_dir / "next_levels" / _variant_of("fp32") / "orchestration", "*.cpp")
    assert "rt_set_outer_calendar_hash(static_cast<uint64_t>(admitted_blocks));" in entry.read_text()


def _build_indexed_rail_program(*, host: bool, dtype_name: str):
    dtype = _dtype_of(dtype_name)
    input_bytes = 13 * SIZE * dtype.get_byte()
    target_bytes = TOTAL * SIZE * dtype.get_byte()

    @pl.program
    class IndexedRail:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            inp: pld.DistributedTensor[[13, SIZE], dtype],
            counts: pld.DistributedTensor[[NR, 1], pl.INT32],
            index: pld.DistributedTensor[[NR, MAX_RECV], pl.INT32],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], dtype]],
            signal: pl.InOut[pld.DistributedTensor[[NR, NR], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
        ):
            pld.tensor.indexed_all_to_all_v(inp, data, signal, counts, recv, index, core_num=NR)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            inp_buf = pld.alloc_window_buffer(input_bytes)
            data_buf = pld.alloc_window_buffer(target_bytes)
            sig_buf = pld.alloc_window_buffer(NR * NR * 4)
            counts_buf = pld.alloc_window_buffer(NR * 4)
            recv_buf = pld.alloc_window_buffer(NR * 4)
            index_buf = pld.alloc_window_buffer(NR * MAX_RECV * 4)
            for r in pl.range(pld.world_size()):
                inp = pld.window(inp_buf, [13, SIZE], dtype=dtype)
                data = pld.window(data_buf, [TOTAL, SIZE], dtype=dtype)
                sig = pld.window(sig_buf, [NR, NR], dtype=pl.INT32)
                counts = pld.window(counts_buf, [NR, 1], dtype=pl.INT32)
                recv = pld.window(recv_buf, [NR, 1], dtype=pl.INT32)
                index = pld.window(index_buf, [NR, MAX_RECV], dtype=pl.INT32)
                self.chip_pipeline(inp, counts, index, data, sig, recv, device=r)

    if not host:
        return IndexedRail
    # Keep the same windows/domain registration while moving the exchange to HOST.
    source = ir.python_print(IndexedRail, format=False)
    source, replacements = re.subn(
        r"pld\.tensor\.indexed_all_to_all_v\(inp, data, signal, counts, recv, index, core_num=2\)",
        "return",
        source,
    )
    assert replacements == 1, source
    # This registration dispatch only reads its windows after moving the exchange.
    source = re.sub(r"pl\.InOut\[(pld\.DistributedTensor\[\[[^]]+\], pl\.\w+\])\]", r"\1", source)
    # HOST windows must be defined outside the registration loop to stay in scope.
    lines = source.splitlines()
    windows = [
        line[4:] for line in lines if line.startswith("            ") and " = pld.tensor.window(" in line
    ]
    lines = [
        line for line in lines if not (line.startswith("            ") and " = pld.tensor.window(" in line)
    ]
    loop = next(i for i, line in enumerate(lines) if line.startswith("        for r in "))
    lines[loop:loop] = windows
    source = "\n".join(lines)
    # The HOST call belongs inside host_orch, after its dispatch loop.
    source = source.rstrip() + (
        "\n        pld.tensor.indexed_all_to_all_v(inp, data, sig, counts, recv, index, core_num=2)\n"
    )
    return pl.parse_program(source)


@pytest.mark.parametrize("dtype_name", ["fp32", "int8"])
def test_indexed_l2_compiles_six_operand_kernel(tmp_path, dtype_name):
    result = ir.compile(
        _build_indexed_rail_program(host=False, dtype_name=dtype_name),
        output_dir=str(tmp_path / dtype_name),
        platform="a5",
        skip_ptoas=True,
        dump_passes=False,
        distributed_config=DistributedConfig(device_ids=list(range(NR)), num_sub_workers=0),
    )
    kernel = (
        result.output_dir
        / "next_levels"
        / "chip_pipeline"
        / "kernels"
        / "aiv"
        / f"__builtin_indexed_all_to_all_v__{dtype_name}.cpp"
    )
    assert kernel.is_file()


@pytest.mark.parametrize("dtype_name", ["fp32", "int8"])
def test_indexed_rejects_host_call(tmp_path, dtype_name):
    with pytest.raises(ValueError, match="L2 orchestration.*HOST is unsupported"):
        ir.compile(
            _build_indexed_rail_program(host=True, dtype_name=dtype_name),
            output_dir=str(tmp_path / dtype_name),
            platform="a5",
            skip_ptoas=True,
            distributed_config=DistributedConfig(device_ids=list(range(NR)), num_sub_workers=0),
        )


def _assert_operand_guards(source: str, kernel: str, operands: tuple[str, ...]) -> None:
    """One chained ``is_contiguous`` check per operand, in order, ahead of the submit."""
    keywords = re.findall(r"(if|\} else if) \(!\w+\.is_contiguous\) \{", source)
    assert keywords == ["if"] + ["} else if"] * (len(operands) - 1), source
    for operand in operands:
        fatal = f"{kernel}: {operand} must be a contiguous row-major view"
        assert f'rt_report_fatal(SIMPLER_ERROR_INVALID_ARGS, "{fatal}");' in source, source
    assert source.rindex(".is_contiguous") < source.index("rt_submit_aiv_task"), source


def test_fixed_all_to_all_kernel_abi(tmp_path):
    """A local source with dynamic NR needs only the target and signal contexts."""
    nr = pl.dynamic("world_size")

    @pl.program
    class Chip:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            inp: pl.Tensor[[nr, SIZE], pl.FP32],
            data: pl.InOut[pld.DistributedTensor[[nr, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr], pl.INT32]],
        ):
            pld.tensor.all_to_all(inp, data, signal)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, inputs: pl.Tensor[[nr, nr, SIZE], pl.FP32]):
            data_buf = pld.alloc_window_buffer(pld.world_size() * SIZE * pl.FP32.get_byte())
            sig_buf = pld.alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())
            for r in pl.range(pld.world_size()):
                data = pld.window(data_buf, [pld.world_size(), SIZE], dtype=pl.FP32)
                sig = pld.window(sig_buf, [pld.world_size()], dtype=pl.INT32)
                self.chip_pipeline(inputs[r], data, sig, worker=r)

    chip = _compile(Chip, tmp_path, "fixed_chip")
    host = _compile(_host_collective_operands("all_to_all"), tmp_path, "fixed_host")
    kernel = "__builtin_all_to_all__fp32"
    chip_levels = chip.output_dir / "next_levels"
    assert not list(chip_levels.glob("builtin.tensor.*"))
    orch = _chip_orchestration_sources(chip.output_dir)
    _assert_operand_guards(orch, kernel, ("input", "target", "signal"))
    assert orch.count("rt_submit_aiv_task") == 1
    assert orch.count(".add_scalar(") == 2

    # A stray rank-count scalar would shift both context pointers by one slot.
    host_level = host.output_dir / "next_levels/builtin.tensor.all_to_all__fp32"
    host_entry = _sole_file(host_level / "orchestration", "*.cpp").read_text()
    assert host_entry.count(".add_scalar(") == 2
    assert ".expected_arg_count = 5" in host_entry
    source = (chip_levels / f"chip_pipeline/kernels/aiv/{kernel}.cpp").read_text()
    assert source == _sole_file(host_level / "kernels/aiv", "*.cpp").read_text()
    assert "comm_ctx->rankNum" in source
    assert "comm_ctx = reinterpret_cast<__gm__ CommContext *>(args[3])" in source
    assert "signal_ctx = reinterpret_cast<__gm__ CommContext *>(args[4])" in source
    # Readiness must precede the first remote write even when all ranks happen
    # to finish their consumers together in the numerical test.
    ready = source.index("ExchangeBarrier(signal_ctx, signal_base, my_rank, nranks, 1)")
    complete = source.index("ExchangeBarrier(signal_ctx, signal_base, my_rank, nranks, 2)")
    retire = source.index("TNOTIFY(self_sig, static_cast<int32_t>(-2), pto::comm::NotifyOp::AtomicAdd)")
    assert ready < source.index("pto::comm::TPUT(") < complete < retire


def test_chip_rail_checks_operand_contiguity_before_the_submit(tmp_path):
    """RFC #2521 O1 criterion 7: the runtime backstop. The orchestration checks each
    operand's ``is_contiguous`` flag ahead of the collective's submit, latching
    ``SIMPLER_ERROR_INVALID_ARGS`` on the first violation (which also turns the submit
    into a no-op). The compile-time proof lives in ``LowerL2TensorCollectives``."""
    chip = _compile(_build_chip_rail_program(), tmp_path, "chip_contig")
    _assert_operand_guards(
        _chip_orchestration_sources(chip.output_dir), "__builtin_all_to_all_v__fp32", _OPERANDS
    )


def test_indexed_rail_checks_all_six_operands_before_the_submit(tmp_path):
    """The indexed kernel reads `index` as dense row-major too, so it gets a sixth check."""
    result = ir.compile(
        _build_indexed_rail_program(host=False, dtype_name="fp32"),
        output_dir=str(tmp_path / "indexed_contig"),
        platform="a5",
        skip_ptoas=True,
        dump_passes=False,
        distributed_config=DistributedConfig(device_ids=list(range(NR)), num_sub_workers=0),
    )
    _assert_operand_guards(
        _chip_orchestration_sources(result.output_dir),
        "__builtin_indexed_all_to_all_v__fp32",
        _INDEXED_OPERANDS,
    )


def test_ordinary_chip_tasks_get_no_contiguity_check(tmp_path):
    """Only the builtin kernel opts in; an ordinary InCore task is emitted as before.

    The HOST rail's ``touch_orch`` dispatches a plain DSL kernel over the same
    five windows. Its orchestration must carry no operand checks — the attribute,
    not the operand types, is what decides.
    """
    host = _compile(_build_host_rail_program(), tmp_path, "host_no_contig")
    sources = sorted((host.output_dir / "next_levels" / "touch_orch").rglob("*.cpp"))
    orchestration = [s for s in sources if "orchestration" in s.parts]
    assert orchestration, f"expected touch_orch's orchestration source under {host.output_dir}"
    for path in orchestration:
        assert "is_contiguous" not in path.read_text(), path


def test_indexed_rail_requests_the_urma_workspace(tmp_path):
    """The domain must provision the URMA descriptor the kernel reads.

    After the runtime's per-engine workspace split, a domain that does not list
    ``urma`` gets a zero descriptor, and the indexed kernel aborts on the
    zero-workspace guard instead of falling back to another engine. The check is
    on the emitted host orchestration because the request is an allocation-time
    argument, not something the kernel can repair.
    """
    result = ir.compile(
        _build_indexed_rail_program(host=False, dtype_name="fp32"),
        output_dir=str(tmp_path / "indexed_workspace"),
        platform="a5",
        skip_ptoas=True,
        dump_passes=False,
        distributed_config=DistributedConfig(device_ids=list(range(NR)), num_sub_workers=0),
    )
    host_orch = (result.output_dir / "orchestration" / "host_orch.py").read_text()
    assert 'workspace_engines=("urma",)' in host_orch, host_orch


def test_indexed_use_requests_urma_only_for_its_buffers(tmp_path):
    """Trace URMA requirements to buffers, not every argument of a dispatch."""
    dtype = _dtype_of("fp32")
    dtype_bytes = dtype.get_byte()
    i32_bytes = pl.INT32.get_byte()
    input_bytes = 13 * SIZE * dtype_bytes
    target_bytes = TOTAL * SIZE * dtype_bytes
    signal_bytes = NR * NR * i32_bytes
    counts_bytes = NR * i32_bytes
    index_bytes = NR * MAX_RECV * i32_bytes
    plain_bytes = SIZE * pl.FP32.get_byte()

    @pl.program
    class TwoDomains:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_indexed(
            self,
            inp: pld.DistributedTensor[[13, SIZE], dtype],
            counts: pld.DistributedTensor[[NR, 1], pl.INT32],
            index: pld.DistributedTensor[[NR, MAX_RECV], pl.INT32],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], dtype]],
            signal: pl.InOut[pld.DistributedTensor[[NR, NR], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
        ):
            pld.tensor.indexed_all_to_all_v(inp, data, signal, counts, recv, index, core_num=NR)

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_plain(self, a: pld.DistributedTensor[[SIZE], pl.FP32]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            input_buf = pld.alloc_window_buffer(input_bytes)
            data_buf = pld.alloc_window_buffer(target_bytes)
            signal_buf = pld.alloc_window_buffer(signal_bytes)
            counts_buf = pld.alloc_window_buffer(counts_bytes)
            recv_buf = pld.alloc_window_buffer(counts_bytes)
            index_buf = pld.alloc_window_buffer(index_bytes)
            plain_buf = pld.alloc_window_buffer(plain_bytes)

            inp = pld.window(input_buf, [13, SIZE], dtype=dtype)
            data = pld.window(data_buf, [TOTAL, SIZE], dtype=dtype)
            sig = pld.window(signal_buf, [NR, NR], dtype=pl.INT32)
            counts = pld.window(counts_buf, [NR, 1], dtype=pl.INT32)
            recv = pld.window(recv_buf, [NR, 1], dtype=pl.INT32)
            index = pld.window(index_buf, [NR, MAX_RECV], dtype=pl.INT32)
            self.chip_indexed(inp, counts, index, data, sig, recv, device=0)

            plain = pld.window(plain_buf, [SIZE], dtype=pl.FP32)
            self.chip_plain(plain, device=1)
            return 0

    result = ir.compile(
        TwoDomains,
        output_dir=str(tmp_path / "two_domains"),
        platform="a5",
        skip_ptoas=True,
        dump_passes=False,
        distributed_config=DistributedConfig(device_ids=[0, 1], num_sub_workers=0),
    )
    host_orch = (result.output_dir / "orchestration" / "host_orch.py").read_text()

    assert host_orch.count('workspace_engines=("urma",)') == 1, host_orch
    domains = _buffer_domains(host_orch)
    assert domains["data_buf"][1] is True
    assert domains["signal_buf"][1] is False
    assert domains["counts_buf"][1] is False


def test_shared_dispatch_keeps_unrelated_domains_without_urma(tmp_path):
    """Trace URMA requirements to buffers, not every argument of a dispatch."""
    dtype = _dtype_of("fp32")
    dtype_bytes = dtype.get_byte()
    i32_bytes = pl.INT32.get_byte()
    input_bytes = 13 * SIZE * dtype_bytes
    target_bytes = TOTAL * SIZE * dtype_bytes
    signal_bytes = NR * NR * i32_bytes
    counts_bytes = NR * i32_bytes
    index_bytes = NR * MAX_RECV * i32_bytes
    plain_bytes = SIZE * pl.FP32.get_byte()

    @pl.program
    class SharedDispatch:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_plain(self, a: pld.DistributedTensor[[SIZE], pl.FP32]):
            return

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_mixed(
            self,
            plain: pld.DistributedTensor[[SIZE], pl.FP32],
            inp: pld.DistributedTensor[[13, SIZE], dtype],
            counts: pld.DistributedTensor[[NR, 1], pl.INT32],
            index: pld.DistributedTensor[[NR, MAX_RECV], pl.INT32],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], dtype]],
            signal: pl.InOut[pld.DistributedTensor[[NR, NR], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
        ):
            # ``plain`` links this dispatch to the sibling domain but carries no
            # part of the indexed exchange.
            pld.tensor.indexed_all_to_all_v(inp, data, signal, counts, recv, index, core_num=NR)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            input_buf = pld.alloc_window_buffer(input_bytes)
            data_buf = pld.alloc_window_buffer(target_bytes)
            signal_buf = pld.alloc_window_buffer(signal_bytes)
            counts_buf = pld.alloc_window_buffer(counts_bytes)
            recv_buf = pld.alloc_window_buffer(counts_bytes)
            index_buf = pld.alloc_window_buffer(index_bytes)
            plain_buf = pld.alloc_window_buffer(plain_bytes)

            inp = pld.window(input_buf, [13, SIZE], dtype=dtype)
            data = pld.window(data_buf, [TOTAL, SIZE], dtype=dtype)
            sig = pld.window(signal_buf, [NR, NR], dtype=pl.INT32)
            counts = pld.window(counts_buf, [NR, 1], dtype=pl.INT32)
            recv = pld.window(recv_buf, [NR, 1], dtype=pl.INT32)
            index = pld.window(index_buf, [NR, MAX_RECV], dtype=pl.INT32)
            plain = pld.window(plain_buf, [SIZE], dtype=pl.FP32)

            # Establishes the plain window's device coverage ({0, 1} after the
            # mixed dispatch below) independently of the indexed domain ({0}).
            self.chip_plain(plain, device=1)
            # One dispatch, two domains' windows; only ``inp``..``index`` reach
            # the indexed collective.
            self.chip_mixed(plain, inp, counts, index, data, sig, recv, device=0)

    result = ir.compile(
        SharedDispatch,
        output_dir=str(tmp_path / "shared_dispatch"),
        platform="a5",
        skip_ptoas=True,
        dump_passes=False,
        distributed_config=DistributedConfig(device_ids=[0, 1], num_sub_workers=0),
    )
    host_orch = (result.output_dir / "orchestration" / "host_orch.py").read_text()

    # The seven window arguments span two domains. Only the indexed buffers require URMA.
    mixed = host_orch.split('orch.submit_next_level(callables["chip_mixed"]', 1)[0]
    mixed = mixed[mixed.rindex("= TaskArgs()") :]
    domains = _buffer_domains(host_orch)
    for name in ("plain_buf", "input_buf", "data_buf"):
        handle = domains[name][0]
        assert f'{handle}.member({handle}_ranks[0]).buffers["{name}' in mixed, host_orch
    assert mixed.count(".add_tensor(") == 7, mixed

    assert host_orch.count('workspace_engines=("urma",)') == 1, host_orch
    domains = _buffer_domains(host_orch)
    assert domains["data_buf"][1] is True
    assert domains["signal_buf"][1] is False
    assert domains["counts_buf"][1] is False


def test_indexed_collective_fed_by_if_result_requests_urma(tmp_path):
    """A collective nested behind control flow still contributes program engines."""
    dtype = _dtype_of("fp32")
    dtype_bytes = dtype.get_byte()
    i32_bytes = pl.INT32.get_byte()
    input_bytes = 13 * SIZE * dtype_bytes
    target_bytes = TOTAL * SIZE * dtype_bytes
    signal_bytes = NR * NR * i32_bytes
    counts_bytes = NR * i32_bytes
    index_bytes = NR * MAX_RECV * i32_bytes

    @pl.program
    class IfResult:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            choose: pl.Scalar[pl.INT32],
            inp: pld.DistributedTensor[[13, SIZE], dtype],
            counts: pld.DistributedTensor[[NR, 1], pl.INT32],
            index: pld.DistributedTensor[[NR, MAX_RECV], pl.INT32],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], dtype]],
            signal: pl.InOut[pld.DistributedTensor[[NR, NR], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
        ):
            # Route operands through the merge before invoking the collective.
            if choose > 0:
                c_inp, c_data = inp, data
                c_signal, c_counts = signal, counts
                c_recv, c_index = recv, index
            else:
                c_inp, c_data = inp, data
                c_signal, c_counts = signal, counts
                c_recv, c_index = recv, index
            pld.tensor.indexed_all_to_all_v(c_inp, c_data, c_signal, c_counts, c_recv, c_index, core_num=NR)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            input_buf = pld.alloc_window_buffer(input_bytes)
            data_buf = pld.alloc_window_buffer(target_bytes)
            signal_buf = pld.alloc_window_buffer(signal_bytes)
            counts_buf = pld.alloc_window_buffer(counts_bytes)
            recv_buf = pld.alloc_window_buffer(counts_bytes)
            index_buf = pld.alloc_window_buffer(index_bytes)

            inp = pld.window(input_buf, [13, SIZE], dtype=dtype)
            data = pld.window(data_buf, [TOTAL, SIZE], dtype=dtype)
            sig = pld.window(signal_buf, [NR, NR], dtype=pl.INT32)
            counts = pld.window(counts_buf, [NR, 1], dtype=pl.INT32)
            recv = pld.window(recv_buf, [NR, 1], dtype=pl.INT32)
            index = pld.window(index_buf, [NR, MAX_RECV], dtype=pl.INT32)

            self.chip_pipeline(1, inp, counts, index, data, sig, recv, device=0)

    result = ir.compile(
        IfResult,
        output_dir=str(tmp_path / "if_result"),
        platform="a5",
        skip_ptoas=True,
        dump_passes=False,
        distributed_config=DistributedConfig(device_ids=[0], num_sub_workers=0),
    )
    host_orch = (result.output_dir / "orchestration" / "host_orch.py").read_text()
    assert 'workspace_engines=("urma",)' in host_orch, host_orch


def test_local_operand_domain_does_not_require_urma(tmp_path):
    """Trace URMA requirements to buffers, not every argument of a dispatch."""
    dtype = _dtype_of("fp32")
    dtype_bytes = dtype.get_byte()
    i32_bytes = pl.INT32.get_byte()
    input_bytes = 13 * SIZE * dtype_bytes
    target_bytes = TOTAL * SIZE * dtype_bytes
    signal_bytes = NR * NR * i32_bytes
    counts_bytes = NR * i32_bytes
    index_bytes = NR * MAX_RECV * i32_bytes

    @pl.program
    class LocalOperandDomain:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_indexed(
            self,
            inp: pld.DistributedTensor[[13, SIZE], dtype],
            counts: pld.DistributedTensor[[NR, 1], pl.INT32],
            index: pld.DistributedTensor[[NR, MAX_RECV], pl.INT32],
            data: pl.InOut[pld.DistributedTensor[[TOTAL, SIZE], dtype]],
            signal: pl.InOut[pld.DistributedTensor[[NR, NR], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
        ):
            pld.tensor.indexed_all_to_all_v(inp, data, signal, counts, recv, index, core_num=NR)

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_index_owner(self, index: pld.DistributedTensor[[NR, MAX_RECV], pl.INT32]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            input_buf = pld.alloc_window_buffer(input_bytes)
            data_buf = pld.alloc_window_buffer(target_bytes)
            signal_buf = pld.alloc_window_buffer(signal_bytes)
            counts_buf = pld.alloc_window_buffer(counts_bytes)
            recv_buf = pld.alloc_window_buffer(counts_bytes)
            index_buf = pld.alloc_window_buffer(index_bytes)

            inp = pld.window(input_buf, [13, SIZE], dtype=dtype)
            data = pld.window(data_buf, [TOTAL, SIZE], dtype=dtype)
            sig = pld.window(signal_buf, [NR, NR], dtype=pl.INT32)
            counts = pld.window(counts_buf, [NR, 1], dtype=pl.INT32)
            recv = pld.window(recv_buf, [NR, 1], dtype=pl.INT32)
            index = pld.window(index_buf, [NR, MAX_RECV], dtype=pl.INT32)

            self.chip_indexed(inp, counts, index, data, sig, recv, device=0)
            # Also dispatched on device 1, so the index window merges to a
            # different comm domain from the collective's context domain.
            self.chip_index_owner(index, device=1)

    result = ir.compile(
        LocalOperandDomain,
        output_dir=str(tmp_path / "local_operand_domain"),
        platform="a5",
        skip_ptoas=True,
        dump_passes=False,
        distributed_config=DistributedConfig(device_ids=[0, 1], num_sub_workers=0),
    )
    host_orch = (result.output_dir / "orchestration" / "host_orch.py").read_text()

    assert host_orch.count('workspace_engines=("urma",)') == 1, host_orch
    domains = _buffer_domains(host_orch)
    assert domains["data_buf"][1] is True
    assert domains["signal_buf"][1] is False
    assert domains["counts_buf"][1] is False


@pytest.mark.parametrize("engines", [[], ["sdma"], ["urma"], ["sdma", "urma"]])
def test_codegen_reads_explicit_domain_engines(engines):
    """Codegen emits IR requirements even when the body contains no collective."""
    span = ir.Span.unknown()
    buffer = ir.WindowBuffer(ir.Var("buf", ir.PtrType(), span), ir.ConstInt(64, pl.INT64, span))
    body = ir.CommDomainScopeStmt(
        [0], [buffer], "comm_d0", body=ir.SeqStmts([], span), span=span, engines=engines
    )
    host = ir.Function("host_orch", [], [], body, span, level=ir.Level.HOST, role=ir.Role.Orchestrator)
    program = ir.Program([host], "explicit_engines", span)
    source = codegen.DistributedCodegen().generate(program)
    if engines:
        expected = "workspace_engines=(" + "".join(f'"{engine}",' for engine in engines) + "),"
        assert expected in source
    else:
        assert "workspace_engines" not in source


def test_chip_rail_requests_no_async_workspace(tmp_path):
    """A domain whose body consumes no async engine provisions none."""
    chip = _compile(_build_chip_rail_program(), tmp_path, "chip_no_workspace")
    host_orch = (chip.output_dir / "orchestration" / "host_orch.py").read_text()
    assert "allocate_domain" in host_orch, host_orch
    assert "workspace_engines" not in host_orch, host_orch


@pytest.mark.parametrize("skip_ptoas", [True, False])
@pytest.mark.parametrize("memory_source", ["device", "host"])
def test_async_transfer_requests_the_urma_workspace(tmp_path, monkeypatch, skip_ptoas, memory_source):
    """Only the domain of the PUT destination needs a URMA workspace."""
    f32_bytes = pl.FP32.get_byte()
    window_bytes = SIZE * f32_bytes
    # Exercise both backend emission branches without requiring PTOAS. The
    # generated MLIR and wrapper ABI are checked independently below.
    emitted_mlir = []

    def capture_ptoas(pto_code, *args, **kwargs):
        emitted_mlir.append(pto_code)
        return "// PTOAS output omitted in this host-codegen unit test\n"

    monkeypatch.setattr(pto_backend, "_compile_pto_module", capture_ptoas)

    @pl.program
    class AsyncProgram:
        # The transfer is issued by the task that owns the destination, so the
        # op lives in the InCore body — exactly where the VECTOR placement puts
        # it. An Orchestration body would only dispatch this kernel.
        @pl.function(type=pl.FunctionType.InCore)
        def async_kernel(
            self,
            dst: pld.DistributedTensor[[SIZE], pl.FP32],
            src: pld.DistributedTensor[[SIZE], pl.FP32],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(dst))
            _, event = pld.tensor.put_async(dst, 1, src, session)
            pld.system.defer_wait_event(event)

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_async(
            self,
            dst: pld.DistributedTensor[[SIZE], pl.FP32],
            src: pld.DistributedTensor[[SIZE], pl.FP32],
        ):
            self.async_kernel(dst, src)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            dst_buf = pld.alloc_window_buffer(window_bytes, memory_source=memory_source)
            src_buf = pld.alloc_window_buffer(window_bytes)
            dst = pld.window(dst_buf, [SIZE], dtype=pl.FP32)
            src = pld.window(src_buf, [SIZE], dtype=pl.FP32)
            self.chip_async(dst, src, device=0)
            return 0

    result = ir.compile(
        AsyncProgram,
        output_dir=str(tmp_path / "async_workspace"),
        platform="a5",
        skip_ptoas=skip_ptoas,
        dump_passes=False,
        distributed_config=DistributedConfig(device_ids=list(range(NR)), num_sub_workers=0),
    )
    host_orch = (result.output_dir / "orchestration" / "host_orch.py").read_text()

    assert 'workspace_engines=("urma",)' in host_orch, host_orch
    # The local-only source does not require URMA on its own domain.
    assert host_orch.count('workspace_engines=("urma",)') == 1
    if memory_source == "host":
        assert "memory_source=AddressSpace.HOST" in host_orch
        assert ".add_domain_context(__comm_d0, __comm_d0_ranks[0])" in host_orch
    # No synchronous fallback may be introduced by the lowering.
    assert "DmaEngine" not in host_orch, host_orch
    if skip_ptoas:
        emitted_mlir = [p.read_text() for p in result.output_dir.rglob("*.pto")]
    else:
        wrappers = [p.read_text() for p in result.output_dir.rglob("*.cpp") if "kernels" in p.parts]
        assert any("pypto_urma_deferred_put_f32" in wrapper and ", args);" in wrapper for wrapper in wrappers)
    assert any("%__pypto_deferred_raw_args: !pto.ptr<i64>" in source for source in emitted_mlir)


def _buffer_domains(source):
    """Map source allocation names to generated domain handles and engine flags."""
    result = {}
    for handle, body in re.findall(
        r"(__comm_d\d+) = orch\.get_or_allocate_domain\((.*?)retain_after_run=", source, re.S
    ):
        for name in re.findall(r'CommBufferSpec\(name="([^"]+)"', body):
            # WindowBuffer names retain the source allocation prefix after SSA.
            result[name.split("__ssa_", 1)[0]] = (handle, 'workspace_engines=("urma",)' in body)
    return result


def _host_collective_operands(kind, *, async_operand=None, runtime_width=False):
    input_rows = 1 if kind == "allgather" else 2
    calls = {
        "barrier": "pld.tensor.barrier(sig)",
        "allreduce": "pld.tensor.allreduce(data, sig)",
        "allreduce_ring": 'pld.tensor.allreduce(data, sig, mode="ring")',
        "broadcast": "pld.tensor.broadcast(data, sig, root=0)",
        "reduce_scatter": "pld.tensor.reduce_scatter(data, sig)",
        "allgather": "pld.tensor.allgather(inp, data, sig)",
        "all_to_all": "pld.tensor.all_to_all(inp, data, sig)",
        "all_to_all_v": "pld.tensor.all_to_all_v(inp, data, sig, counts, recv)",
    }
    signal_shape = "[3, 2]" if kind == "allreduce_ring" else ("[2, 1]" if kind == "all_to_all_v" else "[2]")
    async_definition = ""
    async_call = ""
    chip_return_type = ""
    chip_return = "return"
    host_result = ""
    local_parameter = ""
    host_parameter = ""
    local_argument = ""
    if async_operand:
        shape, dtype = (f"[{input_rows}, 64]", "FP32") if async_operand == "inp" else (signal_shape, "INT32")
        async_definition = f"""
    @pl.function(type=pl.FunctionType.InCore)
    def async_touch(self, x: pld.DistributedTensor[{shape}, pl.{dtype}],
                    local: pl.InOut[pl.Tensor[{shape}, pl.{dtype}]]
    ) -> pl.Tensor[{shape}, pl.{dtype}]:
        session = pld.system.make_session(pld.get_comm_ctx(x))
        local, event = pld.tensor.get_async(local, 0, x, session)
        pld.system.defer_wait_event(event)
        return local
"""
        async_call = f"        local = self.async_touch({async_operand}, local)\n"
        chip_return_type = f" -> pl.Tensor[{shape}, pl.{dtype}]"
        chip_return = "return local"
        host_result = "local = "
        local_parameter = f", local: pl.InOut[pl.Tensor[{shape}, pl.{dtype}]]"
        host_parameter = local_parameter
        local_argument = ", local"
    if runtime_width:
        host_parameter += ", width: pl.Scalar[pl.INDEX]"
        calls["all_to_all_v"] = "pld.tensor.all_to_all_v(inp, data, sig, counts, recv, core_num=width)"
    return pl.parse_program(f"""
@pl.program
class OperandDomains:
{async_definition}
    @pl.function(type=pl.FunctionType.Orchestration)
    def chip(self, inp: pld.DistributedTensor[[{input_rows}, 64], pl.FP32],
             data: pld.DistributedTensor[[2, 64], pl.FP32],
             sig: pld.DistributedTensor[{signal_shape}, pl.INT32],
             counts: pld.DistributedTensor[[2, 1], pl.INT32],
             recv: pld.DistributedTensor[[2, 1], pl.INT32]{local_parameter}
    ){chip_return_type}:
{async_call}        {chip_return}

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host(self{host_parameter}):
        input_buf = pld.alloc_window_buffer(512)
        data_buf = pld.alloc_window_buffer(512)
        signal_buf = pld.alloc_window_buffer(64, memory_source="host")
        counts_buf = pld.alloc_window_buffer(8)
        recv_buf = pld.alloc_window_buffer(8)
        inp = pld.window(input_buf, [{input_rows}, 64], dtype=pl.FP32)
        data = pld.window(data_buf, [2, 64], dtype=pl.FP32)
        sig = pld.window(signal_buf, {signal_shape}, dtype=pl.INT32)
        counts = pld.window(counts_buf, [2, 1], dtype=pl.INT32)
        recv = pld.window(recv_buf, [2, 1], dtype=pl.INT32)
        for r in pl.range(2):
            {host_result}self.chip(inp, data, sig, counts, recv{local_argument}, device=r)
        {calls[kind]}
""")


def _collective_spmd_args(source: str, kind: str) -> str:
    # The SPMD argument helper precedes the HOST body. Match the submitted
    # variable so unrelated CHIP calls between its definition and use are excluded.
    submit = re.search(
        rf'orch\.submit_next_level_group\(callables\["builtin\.tensor\.{kind}__[^"]+"\], (\w+),', source
    )
    assert submit and 'orch.submit_next_level(callables["builtin.' not in source
    args = submit.group(1)
    _, start, body = source.partition(f"def {args}_spmd(")
    body, end, _ = body.partition(f"return {args}")
    assert start and end and f"{args} = GroupTaskArgs()" in body
    return body


def test_all_to_all_v_spmd_forwards_runtime_limit_after_contexts(ascend_backend):
    program = passes.materialize_comm_domain_scopes()(
        _host_collective_operands("all_to_all_v", runtime_width=True)
    )
    program = passes.lower_host_tensor_collectives()(program)
    program = passes.materialize_dist_tensor_ctx()(program)
    ir.assert_structural_equal(program, pl.parse_program(ir.python_print(program, format=False)))
    source = codegen.DistributedCodegen().generate(program)
    helper = _collective_spmd_args(source, "all_to_all_v")
    # send_counts moves before the writable parameters in the wrapper
    # signature. Both the tensors and contexts must retain kernel ABI order.
    # A missing tag is INPUT in GroupTaskArgs.add_tensor.
    assert re.findall(r'_DTYPE_\w+\)(?:, _TENSOR_(\w+))?, name="(\w+)"', helper) == [
        ("", "inp"),
        ("INOUT", "data"),
        ("INOUT", "sig"),
        ("", "counts"),
        ("INOUT", "recv"),
    ]
    _, width = helper.partition("):")[0].split(", ")
    domains = _buffer_domains(source)
    data = domains["data_buf"][0]
    assert re.search(r"_spmd\(\w+, width\)", source)
    assert re.findall(r"\.add_(scalar|domain_context)\((.*)\)", helper) == [
        ("scalar", f"builtins.len({data}.members)"),
        ("domain_context", data),
        ("domain_context", domains["signal_buf"][0]),
        ("domain_context", domains["counts_buf"][0]),
        ("scalar", width),
    ]


@pytest.mark.parametrize(
    "kind",
    [
        "barrier",
        "allreduce",
        "allreduce_ring",
        "broadcast",
        "reduce_scatter",
        "allgather",
        "all_to_all",
        "all_to_all_v",
    ],
)
def test_host_collective_uses_each_remote_operands_context(tmp_path, kind):
    # Data and signal have identical participants but different backing domains.
    result = ir.compile(
        _host_collective_operands(kind),
        output_dir=str(tmp_path / kind),
        platform="a5",
        skip_ptoas=True,
        distributed_config=DistributedConfig(device_ids=[0, 1], num_sub_workers=0),
    )
    source = (result.output_dir / "orchestration" / "host_orch.py").read_text()
    domains = _buffer_domains(source)
    data, signal = domains["data_buf"][0], domains["signal_buf"][0]
    assert data != signal
    assert not any(urma for _, urma in domains.values())
    dispatch = _collective_spmd_args(source, kind)
    contexts = re.findall(r"\.add_domain_context\((\w+)\)", dispatch)
    expected = [signal] if kind == "barrier" else [data, signal]
    if kind == "all_to_all_v":
        expected.append(domains["counts_buf"][0])
    assert contexts == expected
    assert ".domain_size" not in dispatch
    if kind == "all_to_all":
        assert ".members)" not in dispatch
    else:
        assert f".add_scalar(builtins.len({expected[0]}.members))" in dispatch
    # The builtin accepts only its window operands and declared scalars, even across domains.
    tensors = {"barrier": 1, "allgather": 3, "all_to_all": 3, "all_to_all_v": 5}.get(kind, 2)
    assert dispatch.count(".add_tensor(") == tensors, dispatch
    scalars = dispatch.count(".add_scalar(") + len(contexts)
    if kind == "all_to_all_v":
        assert scalars == 5, dispatch
    level = next((result.output_dir / "next_levels").glob(f"builtin.tensor.{kind}*"))
    entry = _sole_file(level / "orchestration", "*.cpp").read_text()
    assert f".expected_arg_count = {tensors + scalars}," in entry
    kernel = _sole_file(level / "kernels/aiv", "*.cpp")
    kernel_source = kernel.read_text()
    if kind != "barrier":
        assert "signal_ctx" in kernel_source
        assert "CommRemotePtr(comm_ctx, signal_base" not in kernel_source.split("void kernel_entry", 1)[1]


def test_host_allgather_accepts_urma_local_input(tmp_path):
    # The local allgather input can independently be an URMA remote operand in
    # another task. It must not dictate the allgather target or signal context.
    result = ir.compile(
        _host_collective_operands("allgather", async_operand="inp"),
        output_dir=str(tmp_path / "local_urma"),
        platform="a5",
        skip_ptoas=True,
        distributed_config=DistributedConfig(device_ids=[0, 1], num_sub_workers=0),
    )
    source = (result.output_dir / "orchestration" / "host_orch.py").read_text()
    domains = _buffer_domains(source)
    assert domains["input_buf"][1]
    assert not domains["data_buf"][1] and not domains["signal_buf"][1]
    dispatch = _collective_spmd_args(source, "allgather")
    assert dispatch.count(".add_tensor(") == 3
    for name in ("input_buf", "data_buf", "signal_buf"):
        assert f".add_tensor(window_members({domains[name][0]}, " in dispatch
        assert f'"{name}' in dispatch


@pytest.mark.parametrize("kind", ["barrier", "allreduce", "allgather", "all_to_all_v"])
def test_collective_signal_conflicts_with_urma(tmp_path, kind):
    with pytest.raises(ValueError, match="cannot combine URMA"):
        ir.compile(
            _host_collective_operands(kind, async_operand="sig"),
            output_dir=str(tmp_path / kind),
            platform="a5",
            skip_ptoas=True,
            distributed_config=DistributedConfig(device_ids=[0, 1], num_sub_workers=0),
        )


@pytest.mark.parametrize("mode", [None, "mesh", "ring"])
def test_chip_allreduce_domain_uses_template_identity(tmp_path, mode):
    # A similar name alone must not turn an ordinary URMA read into an MTE
    # collective. Only a real CHIP AllReduce conflicts on the signal window.
    collective = f'data = pld.tensor.allreduce(data, signal, mode="{mode}")' if mode else ""
    program = pl.parse_program(f"""
@pl.program
class Chip:
    @pl.function(type=pl.FunctionType.InCore)
    def __builtin_allreduce__read(
        self, signal: pld.DistributedTensor[[3, 2], pl.INT32], local: pl.InOut[pl.Tensor[[3, 2], pl.INT32]]
    ) -> pl.Tensor[[3, 2], pl.INT32]:
        session = pld.system.make_session(pld.get_comm_ctx(signal))
        local, event = pld.tensor.get_async(local, 0, signal, session)
        pld.system.defer_wait_event(event)
        return local

    @pl.function(type=pl.FunctionType.Orchestration)
    def chip_pipeline(self, data: pl.InOut[pld.DistributedTensor[[64], pl.FP32]],
                      signal: pl.InOut[pld.DistributedTensor[[3, 2], pl.INT32]],
                      local: pl.InOut[pl.Tensor[[3, 2], pl.INT32]]):
        local = self.__builtin_allreduce__read(signal, local)
        {collective}

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host(self, local: pl.InOut[pl.Tensor[[2, 3, 2], pl.INT32]]):
        data_buf = pld.alloc_window_buffer(256)
        signal_buf = pld.alloc_window_buffer(24)
        for r in pl.range(2):
            data = pld.window(data_buf, [64], dtype=pl.FP32)
            signal = pld.window(signal_buf, [3, 2], dtype=pl.INT32)
            self.chip_pipeline(data, signal, local[r], worker=r)
""")

    def compile_chip():
        return ir.compile(
            program,
            output_dir=str(tmp_path / "chip"),
            platform="a5",
            skip_ptoas=True,
            distributed_config=DistributedConfig(device_ids=[0, 1], num_sub_workers=0),
        )

    if mode is None:
        source = (compile_chip().output_dir / "orchestration" / "host_orch.py").read_text()
        assert _buffer_domains(source)["signal_buf"][1]
    else:
        with pytest.raises(ValueError, match="cannot combine URMA"):
            compile_chip()


def test_indexed_remote_operands_get_distinct_engine_contexts(tmp_path):
    result = ir.compile(
        _build_indexed_rail_program(host=False, dtype_name="fp32"),
        output_dir=str(tmp_path / "indexed_contexts"),
        platform="a5",
        skip_ptoas=True,
        distributed_config=DistributedConfig(device_ids=[0, 1], num_sub_workers=0),
    )
    source = (result.output_dir / "orchestration" / "host_orch.py").read_text()
    domains = _buffer_domains(source)
    assert domains["data_buf"][1]
    assert not domains["sig_buf"][1] and not domains["counts_buf"][1]
    assert domains["data_buf"][0] != domains["sig_buf"][0]
    kernel = next(
        (result.output_dir / "next_levels").glob("*/kernels/aiv/__builtin_indexed_all_to_all_v__fp32.cpp")
    )
    text = kernel.read_text()
    _assert_exchange_abi(text, _chip_orchestration_sources(result.output_dir), indexed=True)
    assert "ExchangeBarrier(signal_ctx, signal_base" in text
    assert "CommRemotePtr(counts_ctx, send_counts_base" in text


def _ccu_allgather_source_program(
    *, host=False, ranks: int = 2, dispatch_ranks: int | None = None, engine=pld.CommEngine.CCU_SCHED
):
    device_count = ranks if dispatch_ranks is None else dispatch_ranks

    @pl.program
    class Chip:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            data: pld.DistributedTensor[[1, 64], pl.BF16],
            target: pl.InOut[pld.DistributedTensor[[ranks, 64], pl.BF16]],
            signal: pl.InOut[pld.DistributedTensor[[ranks, 1], pl.INT32]],
        ):
            target = pld.tensor.allgather(data, target, signal, engine=engine)
            target = pld.tensor.allgather(data, target, signal, engine=engine)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            input_buf = pld.alloc_window_buffer(128)
            target_buf = pld.alloc_window_buffer(ranks * 128)
            signal_buf = pld.alloc_window_buffer(ranks * 4)
            for r in pl.range(device_count):
                data = pld.window(input_buf, [1, 64], dtype=pl.BF16)
                target = pld.window(target_buf, [ranks, 64], dtype=pl.BF16)
                signal = pld.window(signal_buf, [ranks, 1], dtype=pl.INT32)
                self.chip_pipeline(data, target, signal, device=r)

    if host:
        return Chip
    return ir.Program(
        [f for f in Chip.functions.values() if f.name == "chip_pipeline"], "Chip", ir.Span.unknown()
    )


@pytest.mark.parametrize("ranks", [2, 4, 8, 64])
@pytest.mark.parametrize("host", [False, True])
@pytest.mark.parametrize(
    "runtime", [passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER, passes.RuntimeKind.HOST_BUILD_GRAPH]
)
@pytest.mark.parametrize("ccu_mode", ["ms", "sched"])
def test_ccu_allgather_full_codegen(tmp_path, host, runtime, ranks, ccu_mode):
    output = tmp_path / "allgather"
    engine = pld.CommEngine.CCU_MS if ccu_mode == "ms" else pld.CommEngine.CCU_SCHED
    program = _ccu_allgather_source_program(host=host, ranks=ranks, engine=engine)
    with passes.PassContext(
        [passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)], runtime=runtime
    ):
        ir.compile(
            program,
            output_dir=str(output),
            backend_type=BackendType.Ascend950,
            skip_ptoas=True,
            dump_passes=False,
            distributed_config=DistributedConfig(device_ids=list(range(ranks))),
        )
    config_paths = list(output.rglob("kernel_config.py"))
    assert len(config_paths) == 1
    config = config_paths[0].read_text()
    assert "CCU_MODULES =" in config
    assert "'ccu_id': 0" in config
    assert f"'parameter_size': {8 * (10 + 3 * ranks)}" in config
    assert "'parameter_alignment': 64" in config
    assert "request_count" not in config
    assert "CCU_RUNTIME_SUPPORTED = True" in config
    root = config_paths[0].parent
    wrapper = _sole_file(root / "kernels" / "aiv", "*allgather*.cpp").read_text()
    assert "get_async_ctx(args)" in wrapper
    assert "CommContext *>(args[4])" in wrapper
    assert "submit_ccu_mission(ctx, comm, ccu_id, call_args)" in wrapper
    assert "{Arg::Kind::Window, rank, input_offset, bytes}" in wrapper
    assert "{Arg::Kind::Window, peer, target_offset, nranks * bytes}" in wrapper
    assert "{Arg::Kind::Scalar, 0, peer, 0}" in wrapper
    module = (root / "ccu/module_0.cpp").read_text()
    assert "CCU_WHILE(service != 0)" in module
    assert "SIMPLER_CCU_TASK_ARGUMENT_COUNT" in module
    assert "stable_input.addr = words[0]" in module and "stable_input.token = words[1]" in module
    assert "ccu::LoopGroup main_group" in module
    assert "ccu::LoopGroup remainder_group" in module
    schedule_name = f"allgather_schedule_{ccu_mode}.hpp"
    schedule = (root / "ccu" / schedule_name).read_text()
    assert f'#include "{schedule_name}"' in module
    assert f'#include "../../ccu/{schedule_name}"' in wrapper
    direct_hbm = "true" if ccu_mode == "sched" else "false"
    assert f"constexpr bool kDirectHbm = {direct_hbm};" in schedule
    assert "ccu::Write(binding_->channels[peer], destinations[peer], stable_input, bytes" in module
    assert f"constexpr uint32_t kRanks = {ranks}" in module
    assert "stable_output[rank].addr += words[3]" in module
    assert "ccu::LocalCopy(local_[slot][peer], bank, length_[slot], event, bit)" in module
    assert "ccu::Write(binding_->channels[peer], remote_[slot][peer], bank," in module
    assert "remote_[slot][peer].addr = stable_output[peer].addr + offset" in module
    assert "NotifyWait(binding->channels[peer], kNotifyIndex, mask)" in module
    assert "CCU_IF(words[" not in module
    assert module.count("ccu::Load(") == 1
    assert "ccu::Load(launch[0], words, kWords)" in module
    assert "{{" not in wrapper + module
    orch = _sole_file(root / "orchestration", "*.cpp").read_text()
    assert orch.count("rt_submit_aiv_task") == 2
    if runtime == passes.RuntimeKind.HOST_BUILD_GRAPH:
        # Each launch registers CCU DONE after acquiring an async context.
        # The peer NotifyWait also requires an independent phase anchor.
        for task in ("params_t0", "params_t1"):
            submit = orch.index(f"rt_submit_aiv_task(0, {task})")
            assert orch.index(f"{task}.launch_spec.set_may_defer(true);") < submit
            assert orch.index(f"{task}.launch_spec.set_phase_anchor(true);") < submit
    else:
        assert "set_may_defer" not in orch
        assert "set_phase_anchor" not in orch
    if host:
        host_source = (output / "orchestration/host_orch.py").read_text()
        assert f'ccu=CcuConfig(mode="{ccu_mode}")' in host_source
        assert host_source.count(".add_domain_context(") == 3, host_source
        assert host_source.count(".get_or_register_ccu(") == ranks
        assert host_source.rindex(".get_or_register_ccu(") < host_source.index(
            "orch.submit_next_level(callables["
        )
        for rank in range(ranks):
            assert f"ccu_id=0, worker={rank})" in host_source
        assert host_source.count("ccu_bindings=") == 1
        assert host_source.rindex(".get_or_register_ccu(") < host_source.index("for r")


@pytest.mark.parametrize("dispatch_ranks", [3, 5])
def test_ccu_allgather_host_rank_count_mismatch(tmp_path, dispatch_ranks):
    # Both undersized and enlarged domains would otherwise write wrong rows or
    # leave a native mission waiting for a rank that never participates.
    program = _ccu_allgather_source_program(host=True, ranks=4, dispatch_ranks=dispatch_ranks)
    with pytest.raises(ValueError, match="Host domain size must match target rank count 4"):
        ir.compile(
            program,
            output_dir=str(tmp_path),
            backend_type=BackendType.Ascend950,
            skip_ptoas=True,
        )


@pytest.mark.parametrize("ranks", [2, 3, 4, 8, 17, 64])
@pytest.mark.parametrize("native", [False, True], ids=["aiv-metadata", "native-hbm"])
@pytest.mark.parametrize("ccu_mode", ["ms", "sched"])
def test_ccu_allgather_generated_abi_and_data_path(tmp_path, native, ranks, ccu_mode):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler is required for the generated CCU contract test")
    templates = _resolve_builtin_template_dir(":pypto.runtime.builtins.ccu.allgather") / "templates"
    if native:
        template = "module.cpp.in"
        output = "ccu/generated_module.inc"
        variables = {"entry_symbol": "pypto_ccu_allgather_test"}
        headers = (
            "ccu_manifest_identity.h",
            "hcomm/ccu/ccu_primitives.hpp",
            "hcomm/ccu/ccu_res.h",
        )
        fixture = "ccu_allgather_native_test.cpp"
    else:
        template = "kernel.cpp.in"
        output = "kernels/aiv/generated_kernel.inc"
        variables = {"template_package": "ccu.allgather", "ccu_id": "7", "ctx_index": "4"}
        headers = ("pto/pto-inst.hpp", "async_kernel_api.h", "tensor.h")
        fixture = "ccu_allgather_wrapper_test.cpp"
    variables["nranks_cpp"] = str(ranks)
    variables["ccu_mode"] = ccu_mode
    schedule = f"ccu/allgather_schedule_{ccu_mode}.hpp"
    (tmp_path / output).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "ccu").mkdir(exist_ok=True)
    (tmp_path / schedule).write_text(
        _render_builtin_template(
            templates / "schedule.hpp.in",
            {"ccu_mode": ccu_mode, "ccu_direct_hbm": "true" if ccu_mode == "sched" else "false"},
        )
    )
    (tmp_path / output).write_text(_render_builtin_template(templates / template, variables))
    # CPU primitives execute the actual emitted source. They do not emulate
    # HCOMM instruction synthesis, device scheduling or cross-rank progress.
    for name in headers:
        header = tmp_path / name
        header.parent.mkdir(parents=True, exist_ok=True)
        header.write_text("")
    source = Path(__file__).with_name(fixture)
    runtime_src = Path(__file__).resolve().parents[4] / "runtime/src"
    binary = tmp_path / "contract_test"
    built = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wno-attributes",
            f"-DTEST_RANKS={ranks}",
            *([f'-DTEST_CCU_SCHEDULE="{schedule}"'] if native else ["-DSIMPLER_CCU_ABI_VERSION=2"]),
            *(["-I", str(runtime_src / "a5/platform/include")] if native else []),
            "-I",
            str(runtime_src / "common"),
            "-I",
            str(tmp_path),
            "-I",
            str(tmp_path / "ccu"),
            "-I",
            str(tmp_path / "kernels/aiv"),
            str(source),
            "-o",
            str(binary),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stdout + built.stderr
    run = subprocess.run([str(binary)], check=False, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr


def test_ccu_entry_ids_follow_first_use_and_are_submit_aware():
    # Synthetic specialization tags exercise two entries without claiming a
    # second hardware algorithm. Identity, not a function-name substring, selects CCU.
    span = ir.Span.unknown()
    kernels = []
    for name, variant in (("first", "b"), ("second", "a"), ("unused", "c")):
        definition = ir.Function(
            name + "_ccu",
            [],
            [],
            ir.ReturnStmt([], span),
            span,
            type=ir.FunctionType.CCU,
            attrs={
                "builtin_template_dir": ":pypto.runtime.builtins.ccu.allgather",
                "builtin_template_vars": f"fixture_variant={variant},nranks_cpp=2",
            },
        )
        params = [ir.Var(f"p{i}", ir.ScalarType(pl.UINT32), span) for i in range(4)]
        params += [ir.Var(f"ctx{i}", ir.CommCtxType.get(), span) for i in range(3)]
        request = ir.Call(ir.GlobalVar(definition.name), [], {}, {}, ir.TupleType([]), span)
        wrapper = ir.Function(
            name,
            params,
            [],
            ir.EvalStmt(request, span),
            span,
            type=ir.FunctionType.AIV,
            attrs={"builtin_template_dir": ":pypto.runtime.builtins.ccu.allgather"},
        )
        kernels.extend([definition, wrapper])
    # Ordinary AIV builtins and CCU wrappers use the same artifact contract.
    # An unreferenced ordinary definition must not produce an artifact either.
    kernels.extend(
        ir.Function(
            name,
            [],
            [],
            ir.ReturnStmt([], span),
            span,
            type=ir.FunctionType.AIV,
            attrs={
                "builtin_template_dir": ":pypto.runtime.builtins.collectives.all_to_all_v",
                "builtin_template_vars": "dtype_cpp=float",
            },
        )
        for name in ("ordinary", "unused_ordinary")
    )
    calls: list[ir.Stmt] = [
        ir.EvalStmt(ir.Call(ir.GlobalVar("ordinary"), [], ir.TupleType([]), span), span),
        ir.EvalStmt(
            ir.Call(ir.GlobalVar("first"), [ir.ConstInt(0, pl.UINT32, span)] * 7, ir.TupleType([]), span),
            span,
        ),
        ir.EvalStmt(
            ir.Submit(
                ir.GlobalVar("second"), [ir.ConstInt(0, pl.UINT32, span)] * 7, [], ir.TupleType([]), span
            ),
            span,
        ),
    ]
    chip = ir.Function("chip", [], [], ir.SeqStmts(calls, span), span, type=ir.FunctionType.Orchestration)
    # Another entry calls the otherwise-unused implementation. Its mission
    # must not leak into chip's descriptors, even in an unsplit Program.
    other = ir.Function(
        "other",
        [],
        [],
        ir.EvalStmt(
            ir.Call(ir.GlobalVar("unused"), [ir.ConstInt(0, pl.UINT32, span)] * 7, ir.TupleType([]), span),
            span,
        ),
        span,
        type=ir.FunctionType.Orchestration,
    )
    program = ir.Program([chip, other, *kernels], "ids", span)
    program = passes.derive_call_directions()(program)
    program = passes.materialize_runtime_scopes()(program)
    chip = next(f for f in program.functions.values() if f.name == "chip")
    result = codegen.generate_orchestration(program, chip)
    entries = result.ccu_modules
    assert [(e.ccu_id, e.wrappers) for e in entries] == [(0, ["first"]), (1, ["second"])]
    assert all(e.parameter_size == 8 * (10 + 3 * 2) and e.parameter_alignment == 64 for e in entries)
    specs = result.builtin_sources
    assert len({spec.output_path for spec in specs}) == len(specs) == 6
    sources = _render_builtin_kernel_sources(specs)
    assert "kernels/aiv/ordinary.cpp" in sources
    assert "kernels/aiv/unused_ordinary.cpp" not in sources
    assert "submit_ccu_mission(ctx, comm, ccu_id, call_args)" in sources["kernels/aiv/first.cpp"]
    assert "submit_ccu_mission(ctx, comm, ccu_id, call_args)" in sources["kernels/aiv/second.cpp"]
    assert "constexpr uint32_t ccu_id = 0;" in sources["kernels/aiv/first.cpp"]
    assert "constexpr uint32_t ccu_id = 1;" in sources["kernels/aiv/second.cpp"]
    assert "kernels/aiv/unused.cpp" not in sources
    assert set(p for p in sources if p.startswith("ccu/")) == {
        "ccu/module_0.cpp",
        "ccu/module_1.cpp",
        "ccu/allgather_schedule_sched.hpp",
    }
    reordered = ir.Program([*reversed(kernels), chip], "ids", span)
    reordered_result = codegen.generate_orchestration(reordered, chip)
    assert sources == _render_builtin_kernel_sources(reordered_result.builtin_sources)


def test_ccu_multi_callable_entries_and_shape_deduplication(tmp_path):
    @pl.program
    class Multi:
        @pl.function(type=pl.FunctionType.Orchestration)
        def first(
            self,
            data: pld.DistributedTensor[[1, 64], pl.BF16],
            target: pl.InOut[pld.DistributedTensor[[2, 64], pl.BF16]],
            signal: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        ):
            target = pld.tensor.allgather(data, target, signal, engine=pld.CommEngine.CCU_SCHED)
            return target

        @pl.function(type=pl.FunctionType.Orchestration)
        def second(
            self,
            data: pld.DistributedTensor[[1, 64], pl.BF16],
            data2: pld.DistributedTensor[[1, 32], pl.BF16],
            target: pl.InOut[pld.DistributedTensor[[2, 64], pl.BF16]],
            signal: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
            target2: pl.InOut[pld.DistributedTensor[[2, 32], pl.BF16]],
            signal2: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        ):
            target = pld.tensor.allgather(data, target, signal, engine=pld.CommEngine.CCU_SCHED)
            target2 = pld.tensor.allgather(data2, target2, signal2, engine=pld.CommEngine.CCU_SCHED)
            return target, target2

    _compile_to_files(
        Multi,
        contract=ArtifactExecutionMode.PROGRAM,
        output_dir=str(tmp_path),
        backend_type=BackendType.Ascend950,
        skip_ptoas=True,
    )
    # Native lifetime must not change with the number of static call sites.
    assert (tmp_path / "next_levels/first/ccu/module_0.cpp").read_text() == (
        tmp_path / "next_levels/second/ccu/module_0.cpp"
    ).read_text()
    for name, count in (("first", 1), ("second", 2)):
        root = tmp_path / "next_levels" / name
        config = (root / "kernel_config.py").read_text()
        assert "'ccu_id': 0" in config and "'ccu_id': 1" not in config
        assert "request_count" not in config
        assert len(list((root / "ccu").glob("*.cpp"))) == 1
        assert "CCU_WHILE(service != 0)" in (root / "ccu/module_0.cpp").read_text()
        wrappers = list((root / "kernels/aiv").glob("*.cpp"))
        assert len(wrappers) == count
        assert all("submit_ccu_mission(ctx, comm, ccu_id, call_args)" in p.read_text() for p in wrappers)
        source = _sole_file(root / "orchestration", "*.cpp").read_text()
        tokens = re.findall(r"\.add_inout\((_ccu_order_\w*)\)", source)
        assert len(tokens) == count and len(set(tokens)) == 1


def test_exchange_rejects_a_disagreeing_signal_domain_before_notifying(tmp_path):
    """Reject mismatched domains and row counts before any peer notification.

    Too few rows can put a barrier write outside the signal window. Extra rows
    let the writes fit but give the program and kernel different ``max_recv`` values.
    """
    chip = _compile(_build_chip_rail_program(), tmp_path, "chip_signal_domain_guard")
    kernel = (
        chip.output_dir / "next_levels" / "chip_pipeline" / "kernels" / "aiv" / _l2_kernel_of("fp32")
    ).read_text()

    # Ignore references in comments and helper definitions above kernel_entry.
    code = "\n".join(line for line in kernel.splitlines() if not line.lstrip().startswith("//"))
    entry_at = code.find("void kernel_entry")
    assert entry_at != -1, "expected a kernel_entry in the rendered exchange kernel"
    body = code[entry_at:]

    guard = body.find("signal_ctx->rankNum != comm_ctx->rankNum")
    assert guard != -1, "the exchange kernel must compare the signal and data communication domains"
    assert "signal_tensor->shapes[0]) != nranks" in body, (
        "the exchange kernel must require the signal row count to equal the domain size"
    )
    assert "SIMPLER_ERROR_INVALID_ARGS" in body, (
        "a rejected launch must surface an error, not return silently with the target unexchanged"
    )

    # Every signal write is reached through one of these two helpers, so
    # ordering the guard ahead of their call sites covers all of them. That
    # premise is asserted rather than assumed: a TNOTIFY issued straight from
    # the body would be a third path this test would otherwise not see.
    assert "TNOTIFY(" not in body, (
        "kernel_entry notifies a peer directly; the guard no longer covers every signal write"
    )
    for notifier in ("ExchangeBarrier(", "DropBarrierCredits("):
        where = body.find(notifier)
        assert where != -1, f"expected {notifier} to be called from kernel_entry"
        assert guard < where, f"the signal-domain guard must precede {notifier}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
