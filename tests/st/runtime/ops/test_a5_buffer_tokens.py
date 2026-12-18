# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Repeated A5 buffer-token handoffs across the M/FIX and MTE2/V/MTE3 pipes."""

import operator
import re

import pypto.language as pl
import pytest
import torch
from harness import st
from pypto.backend.pto_backend import _find_ptoas_function

_WIDTH = 16
_FRAMES = 12


def _token_case(slots: int, *, stage_l1: bool = False):
    @pl.jit
    def kernel(data: pl.Tensor, identity: pl.Tensor, out: pl.Out[pl.Tensor]):
        with pl.at(level=pl.Level.CORE_GROUP):
            acc = pl.tile.create([_WIDTH, slots * _WIDTH], pl.FP32, target_memory=pl.Mem.Acc)
            unit = pl.tile.load(identity, [0, 0], [_WIDTH, _WIDTH], target_memory=pl.Mem.Mat)
            if stage_l1:
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0)
            rhs = pl.tile.move(unit, target_memory=pl.Mem.Right)
            for frame in pl.range(_FRAMES):
                if stage_l1:
                    slot: pl.Scalar[pl.INDEX] = frame % slots
                    if slots == 1:
                        l1_token = 4
                    else:
                        l1_token = 4 + slot
                    # MTE2 writes this physical L1 slot and MTE1 reads it before reuse.
                    pl.system.get_buf(l1_token, pipe=pl.PipeType.MTE2)
                    staged: pl.Tile[
                        [_WIDTH, _WIDTH], pl.FP16, pl.MemRef("l1_input", slots=2)[slot], pl.Mem.Mat
                    ] = pl.tile.load(data, [frame * _WIDTH, 0], [_WIDTH, _WIDTH], target_memory=pl.Mem.Mat)
                    pl.system.rls_buf(l1_token, pipe=pl.PipeType.MTE2)
                    pl.system.get_buf(l1_token, pipe=pl.PipeType.MTE1)
                    # MTE1 writes the single L0A tile that M consumes each frame.
                    pl.system.get_buf(8, pipe=pl.PipeType.MTE1)
                    lhs = pl.tile.move(staged, target_memory=pl.Mem.Left)
                    pl.system.rls_buf(8, pipe=pl.PipeType.MTE1)
                    pl.system.rls_buf(l1_token, pipe=pl.PipeType.MTE1)
                else:
                    source = pl.tile.load(
                        data, [frame * _WIDTH, 0], [_WIDTH, _WIDTH], target_memory=pl.Mem.Mat
                    )
                    lhs = pl.tile.move(source, target_memory=pl.Mem.Left)
                # Each token always denotes the same L0C column window.  Both
                # the matrix write and the FIX read must finish before reuse.
                if slots == 1:
                    token = 14
                    window = acc
                else:
                    token = 14 + frame % 2
                    window = pl.tile.slice(acc, [_WIDTH, _WIDTH], [0, (frame % 2) * _WIDTH])
                if stage_l1:
                    pl.system.get_buf(8, pipe=pl.PipeType.M)
                pl.system.get_buf(token, pipe=pl.PipeType.M)
                product = pl.tile.matmul_acc(window, lhs, rhs, init_cond=True)
                pl.system.rls_buf(token, pipe=pl.PipeType.M)
                if stage_l1:
                    pl.system.rls_buf(8, pipe=pl.PipeType.M)
                pl.system.get_buf(token, pipe=pl.PipeType.FIX)
                pl.tile.store(product, [frame * _WIDTH, 0], out)
                pl.system.rls_buf(token, pipe=pl.PipeType.FIX)
            if stage_l1:
                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.S, 0)
                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.S, 0)
        return out

    # Distinct integer row and frame tags fit exactly in FP16 and survive
    # multiplication by identity. An early overwrite shows up in the old frame.
    data_shape = (_FRAMES * _WIDTH, _WIDTH)
    case_name = "static_id" if slots == 1 else "alternating_ids"
    return st.case(
        kernel,
        inputs={
            "data": st.tensor(
                data_shape,
                torch.float16,
                init=lambda: ((torch.arange(_FRAMES * _WIDTH * _WIDTH).reshape(data_shape) % 97) - 48).half(),
            ),
            "identity": st.tensor(
                (_WIDTH, _WIDTH), torch.float16, init=lambda: torch.eye(_WIDTH, dtype=torch.float16)
            ),
            "out": st.full(data_shape, float("nan"), torch.float32),
        },
        name=f"l1_{case_name}" if stage_l1 else case_name,
        golden=lambda tensors: tensors["data"].float(),
        rtol=0,
        atol=0,
    )


@pytest.mark.platforms("a5")
@st.cases(_token_case(1), _token_case(2))
def test_matrix_fix_slot_reuse(case_run):
    case_run.assert_passed()


@pytest.mark.platforms("a5")
@st.cases(_token_case(1, stage_l1=True), _token_case(2, stage_l1=True))
def test_l1_staging_slot_reuse(case_run, request):
    case_run.assert_passed()
    if (
        request.config.getoption("--precompile-workers") is None
        and request.config.getoption("--prepared-cases") is None
    ):
        return
    assert case_run.work_dir is not None
    (kernel,) = (case_run.work_dir / "kernels" / "aic").glob("*.cpp")
    source = kernel.read_text()
    _, _, start, end = _find_ptoas_function(kernel.stem, source)
    body = source[start:end]
    # Only the identity preload and the final store drain use events.
    assert body.count("set_flag(") == body.count("wait_flag(") == 2
    assert body.index("wait_flag(PIPE_MTE2, PIPE_MTE1,") < body.index("get_buf(PIPE_MTE2,")
    assert body.index("rls_buf(PIPE_FIX,") < body.index("set_flag(PIPE_FIX, PIPE_S,")


def _vector_token_case(slots: int):
    @pl.jit.aiv
    def kernel(
        data: pl.Tensor[[_FRAMES * _WIDTH, 32], pl.FP32],
        out: pl.Out[pl.Tensor[[_FRAMES * _WIDTH, 32], pl.FP32]],
    ) -> pl.Tensor[[_FRAMES * _WIDTH, 32], pl.FP32]:
        for frame in pl.range(_FRAMES):
            slot: pl.Scalar[pl.INDEX] = frame % slots
            if slots == 1:
                input_id = 0
                output_id = 2
            else:
                input_id = slot
                output_id = slot + 2
            pl.system.get_buf(input_id, pipe=pl.PipeType.MTE2)
            tile: pl.Tile[[_WIDTH, 32], pl.FP32, pl.MemRef("input_slots", slots=2)[slot], pl.Mem.Vec] = (
                pl.tile.load(data, [frame * _WIDTH, 0], [_WIDTH, 32])
            )
            pl.system.rls_buf(input_id, pipe=pl.PipeType.MTE2)
            pl.system.get_buf(input_id, pipe=pl.PipeType.V)
            pl.system.get_buf(output_id, pipe=pl.PipeType.V)
            result: pl.Tile[[_WIDTH, 32], pl.FP32, pl.MemRef("output_slots", slots=2)[slot], pl.Mem.Vec] = (
                pl.tile.add(tile, 1.0)
            )
            pl.system.rls_buf(input_id, pipe=pl.PipeType.V)
            pl.system.rls_buf(output_id, pipe=pl.PipeType.V)
            pl.system.get_buf(output_id, pipe=pl.PipeType.MTE3)
            pl.tile.store(result, [frame * _WIDTH, 0], out)
            pl.system.rls_buf(output_id, pipe=pl.PipeType.MTE3)
        # Drain the final store before returning. Authoring this pair also
        # suppresses PTOAS automatic events, leaving the loop handoffs manual.
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.S, 0)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.S, 0)
        return out

    @pl.jit
    def orchestrator(data: pl.Tensor, out: pl.Out[pl.Tensor]):
        out = kernel(data, out)
        return out

    vec_shape = (_FRAMES * _WIDTH, 32)
    return st.case(
        orchestrator,
        inputs={
            "data": st.arange(_FRAMES * _WIDTH * 32, dtype=torch.float32, shape=vec_shape),
            "out": st.full(vec_shape, float("nan"), torch.float32),
        },
        name="aiv_static_id" if slots == 1 else "aiv_alternating_ids",
        golden=lambda tensors: tensors["data"] + 1.0,
        rtol=0,
        atol=0,
    )


def _assert_alternating_ub_addresses(pto):
    # Follow the actual address SSA for the load and store. A numerical pass
    # can also occur if a schedule serializes frames through one physical slot.
    (frame,) = re.findall(r"scf\.for (%\w+) =", pto)
    (loaded,) = re.findall(r"pto\.tload [^\n]*? outs\((%\w+)", pto)
    (stored,) = re.findall(r"pto\.tstore ins\((%\w+)", pto)
    addresses = dict(re.findall(r"(%\w+) = pto\.alloc_tile addr = (%\w+)", pto))
    (input_id,) = re.findall(r'pto\.get_buf_dyn "TLOAD", (%\w+)', pto)
    (output_id,) = re.findall(r'pto\.get_buf_dyn "TSTORE_VEC", (%\w+)', pto)
    constants = {name: int(n) for name, n in re.findall(r"(%\w+) = arith\.constant (\d+) :", pto)}
    instructions = re.findall(r"(%\w+) = arith\.(addi|muli|rem[su]i|index_cast) (%\w+)(?:, (%\w+))?", pto)
    binary = {"addi": operator.add, "muli": operator.mul, "remsi": operator.mod, "remui": operator.mod}
    slot_bytes = _WIDTH * 32 * 4  # FP32 tile
    address_pairs = []
    for i in range(_FRAMES):
        values = {**constants, frame: i}
        for result, op, lhs, rhs in instructions:
            if op == "index_cast":
                values[result] = values[lhs]
            else:
                values[result] = binary[op](values[lhs], values[rhs])
        slot = i % 2
        assert (values[input_id], values[output_id]) == (slot, slot + 2)
        address_pairs.append((values[addresses[loaded]], values[addresses[stored]]))

    input_base, output_base = address_pairs[0]
    assert abs(output_base - input_base) >= 2 * slot_bytes
    assert address_pairs == [
        (input_base + (i % 2) * slot_bytes, output_base + (i % 2) * slot_bytes) for i in range(_FRAMES)
    ]


@pytest.mark.platforms("a5")
@st.cases(_vector_token_case(1), _vector_token_case(2))
def test_vector_slot_reuse(case_run, request):
    case_run.assert_passed()
    if (
        request.config.getoption("--precompile-workers") is None
        and request.config.getoption("--prepared-cases") is None
    ):
        return  # The inline harness does not publish a compiled artifact.
    assert case_run.work_dir is not None
    (kernel,) = (case_run.work_dir / "kernels" / "aiv").glob("*.cpp")
    source = kernel.read_text()
    _, _, start, end = _find_ptoas_function(kernel.stem, source)
    body = source[start:end]
    for pipe in ("MTE2", "V", "MTE3"):
        assert f"get_buf(PIPE_{pipe}," in body
        assert f"rls_buf(PIPE_{pipe}," in body
    # An inserted event between iterations could mask a broken token protocol.
    assert body.count("set_flag(") == body.count("wait_flag(") == 1
    assert body.index("rls_buf(PIPE_MTE3,") < body.index("set_flag(PIPE_MTE3, PIPE_S,")
    if (
        case_run.case.name == "aiv_alternating_ids"
        and request.config.getoption("--memory-planner") != "ptoas"
    ):
        # The in-tree planners bake UB addresses into PTO at level 3.
        _assert_alternating_ub_addresses((case_run.work_dir / "ptoas" / f"{kernel.stem}.pto").read_text())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
