# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check the A3 fixed-address pipeline contract before PTOAS inserts synchronization."""

import re
from pathlib import Path

import pypto.language as pl
import pytest
from pypto import ir, passes
from pypto.backend import BackendType


def _target_supports_ring() -> bool:
    # The capability is a build-time promise about the target PTOAS, independent
    # of any compiler installed on the test host. The CMake default is OFF.
    cache = Path(__file__).resolve().parents[3] / "build" / "CMakeCache.txt"
    if not cache.is_file():
        return False
    option = re.search(r"^PYPTO_PTOAS_CONTINUOUS_RING:BOOL=(\S+)", cache.read_text(), re.MULTILINE)
    return bool(option and option[1].upper() in {"ON", "TRUE", "YES", "1"})


def _emit(kernel, output: Path, *, software: bool, has_input: bool = True) -> str:
    with passes.PassContext(
        [],
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_buffer_ir=False,
        enable_software_pipeline=software,
    ):
        ir.compile(
            kernel.specialize(),
            output_dir=str(output),
            backend_type=BackendType.Ascend910,
            skip_ptoas=True,
            dump_passes=False,
        )
    (source,) = (output / "kernels").rglob("*.pto")
    pto = source.read_text()
    assert "pto.tstore" in pto and ("pto.tload" in pto) == has_input
    # The frontend owns the schedule. No explicit intra-core events or fences
    # should bypass downstream dependency analysis.
    assert not re.search(r"pto\.(?:set_flag|wait_flag|barrier|sync_set|sync_wait)", pto)
    if not software or not _target_supports_ring():
        assert "pypto.ring_phase" not in pto
    # The prologue and drains select fixed lanes, including when the entire
    # subpipeline is nested inside a different loop. They have no phase.
    assert not re.search(r"pto\.multi_tile_get %\w+\[%c\d+_index\].*pypto\.ring_phase", pto)
    return pto


def _ring_spaces(pto: str, stage: int = 2) -> list[str]:
    allocations = [line for line in pto.splitlines() if "{pypto.continuous_ring}" in line]
    assert pto.count("pypto.continuous_ring") == len(allocations)
    spaces = []
    for line in allocations:
        assert "pto.alloc_multi_tile addr =" in line and f"count={stage}>" in line
        space = re.search(r"!pto\.tile_buf<loc=(\w+),", line)
        assert space
        spaces.append(space[1])
    return sorted(spaces)


@pytest.mark.parametrize(("software", "stage"), [(False, 2), (True, 2), (True, 3), (True, 4)])
def test_vector_pipeline_contract(tmp_path: Path, software: bool, stage: int):
    """A wrapping producer/consumer schedule needs both the target and frontend opt-ins."""

    @pl.jit
    def kernel(x: pl.Tensor[[9, 256], pl.FP32]) -> pl.Tensor[[9, 256], pl.FP32]:
        y = pl.create_tensor([9, 256], dtype=pl.FP32)
        with pl.at(level=pl.Level.CORE_GROUP):
            for i in pl.pipeline(9, stage=stage):
                tile = x[i : i + 1, :]
                y[i : i + 1, :] = pl.add(tile, 1.0)
        return y

    pto = _emit(kernel, tmp_path, software=software)
    assert "pto.tadds" in pto
    if software and _target_supports_ring():
        assert _ring_spaces(pto, stage) == ["vec"]
        assert "pto.multi_tile_get" in pto and "arith.remui" in pto
        # The phase is the logical distance, even when it exceeds one.
        phases = re.findall(r"pto\.multi_tile_get %\w+\[%\w+\] \{pypto\.ring_phase = (\d+) : i32\}", pto)
        assert phases == [str(stage - 1), "0"]
        loop = pto.index("scf.for")
        assert pto[:loop].count("pto.tload") == stage - 1
        assert loop < pto.index("pto.tload", loop) < pto.index("pto.tadds")
    else:
        assert _ring_spaces(pto) == []
        if software:
            assert "pto.subview" in pto


def _split_two_stage_loop(pto: str, trips: int, stride: int, producer: str, consumer: str) -> tuple[str, str]:
    """Verify one preload pair, alternating future/current slots and a final drain pair."""
    loop = re.search(
        rf"^( *)scf\.for (%\w+) = %c0_index to %c{trips - 1}_index step %c1_index \{{\n(.*?)^\1\}}",
        pto,
        re.MULTILINE | re.DOTALL,
    )
    assert loop
    before, body, after = pto[: loop.start()], loop[3], pto[loop.end() :]
    assert before.count(producer) == body.count(producer) == 2
    assert consumer not in before and producer not in after and consumer in after
    assert body.rindex(producer) < body.index(consumer)

    # The two operands share the same logical ordinal. Their GM or L1
    # offsets still advance by the original step in elements.
    iv = loop[2]
    assert f"arith.muli {iv}, %c{stride}_index" in body
    future = re.search(rf"(%\w+) = arith\.addi {iv}, %c1_index\b", body)
    assert future
    rings = set()
    for index, phase in ((future[1], 1), (iv, 0)):
        slot = re.search(rf"(%\w+) = arith\.remui {index}, %c2_index\b", body)
        assert slot
        rings.update(re.findall(rf"pto\.multi_tile_get (%\w+)\[{slot[1]}\]", body))
        assert len(rings) == 2
        for ring in rings:
            assert f"pto.multi_tile_get {ring}[{slot[1]}] {{pypto.ring_phase = {phase} : i32}}" in body
            assert f"pto.multi_tile_get {ring}[%c0_index]" in before
            assert f"pto.multi_tile_get {ring}[%c1_index]" in after
    return body, after


def test_stepped_matmul_rotates_both_k_levels(tmp_path: Path):
    """L1 loads and L0 extracts each count iterations, even for non-unit K steps."""

    @pl.jit
    def kernel(
        a: pl.Tensor[[128, 1024], pl.BF16], b: pl.Tensor[[1024, 256], pl.BF16]
    ) -> pl.Tensor[[128, 256], pl.FP32]:
        c = pl.create_tensor([128, 256], dtype=pl.FP32)
        with pl.at(level=pl.Level.CORE_GROUP):
            acc = pl.create_tensor([128, 256], dtype=pl.FP32)
            for k in pl.pipeline(0, 1024, 256, stage=2):
                lhs = a[:, k : k + 256]
                rhs = b[k : k + 256, :]
                acc = pl.matmul_acc(acc, lhs, rhs, init_cond=(k == 0))
            c = pl.assemble(c, acc, [0, 0])
        return c

    pto = _emit(kernel, tmp_path, software=True)
    assert "pto.tmatmul" in pto and "pto.textract" in pto
    if not _target_supports_ring():
        assert _ring_spaces(pto) == []
        return

    assert _ring_spaces(pto) == ["left", "mat", "mat", "right"]
    # Four 256-wide L1 tiles each feed eight 32-wide L0 slices. Both
    # the steady state and drain of L1 must run a complete L0 pipeline.
    steady, drain = _split_two_stage_loop(pto, 4, 256, "pto.tload ", "pto.textract ")
    for chunk in (steady, drain):
        _split_two_stage_loop(chunk, 8, 32, "pto.textract ", "pto.tmatmul")
    assert pto.count("pto.tmatmul ins") == 1, "only the first K slice may initialize the accumulator"


def test_full_tile_store_rotates_without_load(tmp_path: Path):
    """A direct vector producer can hand a rotating output to MTE3."""

    @pl.jit
    def kernel() -> pl.Tensor[[8, 512], pl.FP32]:
        y = pl.create_tensor([8, 512], dtype=pl.FP32)
        with pl.at(level=pl.Level.CORE_GROUP):
            for i in pl.pipeline(8, stage=2):
                tile = pl.full([1, 512], dtype=pl.FP32, value=1.0)
                y[i : i + 1, :] = tile
        return y

    pto = _emit(kernel, tmp_path, software=True, has_input=False)
    assert "pto.tload" not in pto
    assert "pto.texpands" in pto and "pto.tstore" in pto
    assert _ring_spaces(pto) == (["vec"] if _target_supports_ring() else [])
    if _target_supports_ring():
        (selected,) = re.findall(r"(%\w+) = pto.multi_tile_get", pto)
        assert pto.count("{pypto.ring_phase = 0 : i32}") == 1
        assert f"outs({selected} :" in pto and f"pto.tstore ins({selected} :" in pto


@pytest.mark.parametrize(("m", "n", "width"), [(128, 64, 384), (128, 64, 512), (64, 128, 256)])
def test_sibling_reductions_share_a_full_operand_bank(tmp_path: Path, m: int, n: int, width: int):
    """Consecutive reductions can reuse two 32 KiB slots on either operand bank."""

    @pl.jit
    def kernel(
        x: pl.Tensor[[m, 4 * width], pl.BF16],
        b: pl.Tensor[[n, 4 * width], pl.BF16],
        d: pl.Tensor[[n, 4 * width], pl.BF16],
    ) -> pl.Tensor[[m, 2 * n], pl.FP32]:
        out = pl.create_tensor([m, 2 * n], dtype=pl.FP32)
        with pl.at(level=pl.Level.CORE_GROUP):
            y = pl.create_tensor([m, n], dtype=pl.FP32)
            z = pl.create_tensor([m, n], dtype=pl.FP32)
            for k in pl.pipeline(0, 4 * width, width, stage=2):
                a = x[:, k : k + width]
                b0 = b[:, k : k + width]
                d0 = d[:, k : k + width]
                y = pl.matmul_acc(y, a, b0, b_trans=True, init_cond=(k == 0))
                z = pl.matmul_acc(z, a, d0, b_trans=True, init_cond=(k == 0))
            out = pl.assemble(out, y, [0, 0])
            out = pl.assemble(out, z, [0, n])
        return out

    # Without ring support the legacy planner replicates three K tiles
    # per reduction, exceeding the 64 KiB Left bank before code generation.
    if width == 384 and not _target_supports_ring():
        with pytest.raises(ValueError, match=r"Left buffer usage .* exceeds platform limit \(65536 bytes\)"):
            _emit(kernel, tmp_path, software=True)
        return

    pto = _emit(kernel, tmp_path, software=True)
    if not _target_supports_ring():
        assert not _ring_spaces(pto)
        return
    if width == 384:
        # Three K steps end on lane zero instead of completing a cycle.
        # Retain single-buffer transfers when a fresh ring would overflow.
        assert "left" not in _ring_spaces(pto)
        assert "right" in _ring_spaces(pto)
        return

    shared, other = ("left", "right") if m == 128 else ("right", "left")
    assert _ring_spaces(pto) == sorted([shared, other, other, "mat", "mat", "mat"])
    (ring,) = re.findall(rf"(%\w+) = pto.alloc_multi_tile .*loc={shared},", pto)
    # For a two-step K loop both the read and the write indices fold
    # to constants. Longer loops only have constant seeds and drains.
    fixed_uses = 8 if width == 256 else 4
    for slot in (0, 1):
        assert pto.count(f"pto.multi_tile_get {ring}[%c{slot}_index]") == fixed_uses
    assert not re.search(rf"pto.alloc_tile .*loc={shared},", pto)


def test_odd_reuse_of_a_retired_operand_falls_back(tmp_path: Path):
    """The first reduction can retire a full cycle, but its sibling cannot."""

    @pl.jit
    def kernel(
        a: pl.Tensor[[128, 2048], pl.BF16],
        b: pl.Tensor[[16, 2048], pl.BF16],
        c: pl.Tensor[[128, 1536], pl.BF16],
        d: pl.Tensor[[16, 1536], pl.BF16],
    ) -> pl.Tensor[[128, 32], pl.FP32]:
        out = pl.create_tensor([128, 32], dtype=pl.FP32)
        with pl.at(level=pl.Level.CORE_GROUP):
            y = pl.create_tensor([128, 16], dtype=pl.FP32)
            z = pl.create_tensor([128, 16], dtype=pl.FP32)
            for i in pl.pipeline(4, stage=2):
                a0 = a[:, i * 512 : i * 512 + 512]
                b0 = b[:, i * 512 : i * 512 + 512]
                c0 = c[:, i * 384 : i * 384 + 384]
                d0 = d[:, i * 384 : i * 384 + 384]
                y = pl.matmul_acc(y, a0, b0, b_trans=True, init_cond=(i == 0))
                z = pl.matmul_acc(z, c0, d0, b_trans=True, init_cond=(i == 0))
            out = pl.assemble(out, y, [0, 0])
            out = pl.assemble(out, z, [0, 16])
        return out

    if not _target_supports_ring():
        # The legacy schedule keeps independent allocations for the two
        # reductions. A single full bank cannot hold both allocations.
        with pytest.raises(ValueError, match=r"Left buffer usage .* exceeds platform limit \(65536 bytes\)"):
            _emit(kernel, tmp_path, software=True)
        return

    pto = _emit(kernel, tmp_path, software=True)
    assert "left" not in _ring_spaces(pto)
    assert _ring_spaces(pto).count("right") == 2
    assert "to %c4_index" in pto and "to %c3_index" in pto


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
