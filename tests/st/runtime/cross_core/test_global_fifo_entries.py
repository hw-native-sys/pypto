# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A GM-only FIFO stages four BF16 micro-chunks into one caller-owned L1 tile."""

import pypto.language as pl
import pytest
import torch
from harness import st


@pl.jit.incore(level=pl.Level.AIV)
def publish(source: pl.Tensor, slots: pl.Tensor):
    pl.aiv_initialize_pipe(gm_slot_tensor=slots, dir_mask=2, slot_size=32768, slot_num=2, id=2)
    lane = pl.tile.get_subblock_idx()
    for chunk in pl.pipeline(4, stage=2):
        entry = pl.talloc_gm_entry_to_aic(shape=[16, 512], dtype=pl.BF16, split=1, id=2)
        data = pl.tile.load(source, [chunk * 32 + lane * 16, 0], [16, 512], target_memory=pl.Mem.Vec)
        pl.tile.store(data, [0, 0], entry)
        pl.tpush_gm_entry_to_aic(entry, split=1, id=2)


@pl.jit.incore(level=pl.Level.AIC)
def consume(slots: pl.Tensor, identity: pl.Tensor, output: pl.Out[pl.Tensor]):
    pl.aic_initialize_pipe(gm_slot_tensor=slots, dir_mask=2, slot_size=32768, slot_num=2, id=2)
    assembled = pl.tile.create([128, 512], pl.BF16, target_memory=pl.Mem.Mat)
    for chunk in pl.range(4):
        entry = pl.tpop_gm_entry_from_aiv(shape=[32, 512], dtype=pl.BF16, split=1, id=2)
        assembled = pl.tile.gather_row(assembled, entry, [chunk * 32, 0], [0, 0], [32, 512])
        pl.tfree_gm_entry_to_aiv(entry)

    # Read back every column of the assembled NZ tile through legal L1 -> L0
    # extracts. Each identity product fits L0A/B and is exact in FP32.
    unit = pl.tile.load(identity, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
    right = pl.tile.move(unit, target_memory=pl.Mem.Right)
    for col in pl.range(0, 512, 16):
        left = pl.tile.extract(assembled, 0, col, [128, 16], target_memory=pl.Mem.Left)
        product = pl.tile.matmul(left, right)
        pl.tile.store(product, [0, col], output)
    return output


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def transfer(source: pl.Tensor, slots: pl.Tensor, identity: pl.Tensor, output: pl.Out[pl.Tensor]):
    publish(source, slots)
    output = consume(slots, identity, output)
    return output


@pl.jit(auto_scope=False)
def assemble_from_fifo(source: pl.Tensor, slots: pl.Tensor, identity: pl.Tensor, output: pl.Out[pl.Tensor]):
    with pl.spmd(1):
        transfer(source, slots, identity, output)
    return output


def _source(rows: int, cols: int):
    return st.tensor(
        (rows, cols),
        torch.bfloat16,
        init=lambda: ((torch.arange(rows * cols).reshape(rows, cols) % 251) - 125).bfloat16(),
    )


def _v2c_case():
    # Two physical slots force wraparound on chunks 2 and 3. A stale half,
    # overwritten GM slot or misaligned L1 window changes the golden.
    return st.case(
        assemble_from_fifo,
        inputs={
            "source": _source(128, 512),
            "slots": st.zeros((64, 512), torch.bfloat16),
            "identity": st.tensor((16, 16), torch.bfloat16, init=lambda: torch.eye(16, dtype=torch.bfloat16)),
            "output": st.full((128, 512), float("nan"), torch.float32),
        },
        name="v2c_gm_entry_to_l1",
        golden=lambda tensors: tensors["source"].float(),
        rtol=0,
        atol=0,
    )


@pytest.mark.platforms("a2a3", "a5")
@st.cases(_v2c_case())
def test_global_fifo_l1_windows(case_run):
    case_run.assert_passed()


@pl.jit.incore(level=pl.Level.AIV)
def exchange_vector(source: pl.Tensor, v2c: pl.Tensor, c2v: pl.Tensor, out: pl.Out[pl.Tensor]):
    pl.func_attr({"split_aiv": True, "split": pl.SplitMode.NONE})
    pl.aiv_initialize_pipe(gm_slot_tensor=v2c, dir_mask=2, slot_size=2048, slot_num=2, id=2)
    pl.aiv_initialize_pipe(gm_slot_tensor=c2v, dir_mask=1, slot_size=4096, slot_num=2, id=4)
    lane = pl.tile.get_subblock_idx()
    for frame in pl.range(6):
        row = frame * 32 + lane * 16
        sent = pl.talloc_gm_entry_to_aic(shape=[16, 32], dtype=pl.BF16, split=1, id=2)
        value = pl.tile.load(source, [row, 0], [16, 32], target_memory=pl.Mem.Vec)
        pl.tile.store(value, [0, 0], sent)
        pl.tpush_gm_entry_to_aic(sent, split=1, id=2)
        received = pl.tpop_gm_entry_from_aic(shape=[16, 32], dtype=pl.FP32, split=1, id=4)
        result = pl.tile.load(received, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
        pl.tfree_gm_entry_to_aic(received)
        pl.tile.store(result, [row, 0], out)
    return out


@pl.jit.incore(level=pl.Level.AIC)
def exchange_cube(weights: pl.Tensor, v2c: pl.Tensor, c2v: pl.Tensor):
    pl.aic_initialize_pipe(gm_slot_tensor=v2c, dir_mask=2, slot_size=2048, slot_num=2, id=2)
    pl.aic_initialize_pipe(gm_slot_tensor=c2v, dir_mask=1, slot_size=4096, slot_num=2, id=4)
    scale = pl.tile.load(weights, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
    left = pl.tile.move(scale, target_memory=pl.Mem.Left)
    for _ in pl.range(6):
        received = pl.tpop_gm_entry_from_aiv(shape=[32, 32], dtype=pl.BF16, split=1, id=2)
        data = pl.tile.load(received, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        pl.tfree_gm_entry_to_aiv(received)
        result = pl.tile.matmul(left, pl.tile.move(data, target_memory=pl.Mem.Right))
        sent = pl.talloc_gm_entry_to_aiv(shape=[32, 32], dtype=pl.FP32, split=1, id=4)
        pl.tile.store(result, [0, 0], sent)
        pl.tpush_gm_entry_to_aiv(sent, split=1, id=4)


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def exchange_group(
    source: pl.Tensor, weights: pl.Tensor, v2c: pl.Tensor, c2v: pl.Tensor, out: pl.Out[pl.Tensor]
):
    out = exchange_vector(source, v2c, c2v, out)
    exchange_cube(weights, v2c, c2v)
    return out


@pl.jit(auto_scope=False)
def echo(source: pl.Tensor, weights: pl.Tensor, v2c: pl.Tensor, c2v: pl.Tensor, out: pl.Out[pl.Tensor]):
    with pl.spmd(1):
        exchange_group(source, weights, v2c, c2v, out)
    return out


def _echo_case():
    def weights():
        # The AIC doubles the lower 16 rows in every frame so that even swapping
        # the two AIV lanes in both directions changes the round-trip result.
        scales = torch.ones(32, dtype=torch.bfloat16)
        scales[16:] = 2
        return torch.diag(scales)

    return st.case(
        echo,
        inputs={
            "source": _source(192, 32),
            "weights": st.tensor((32, 32), torch.bfloat16, init=weights),
            "v2c": st.zeros((64, 32), torch.bfloat16),
            "c2v": st.zeros((64, 32), torch.float32),
            "out": st.full((192, 32), float("nan"), torch.float32),
        },
        name="gm_entry_two_pipe_echo",
        golden=lambda tensors: tensors["source"].float() * tensors["weights"].diagonal().repeat(6)[:, None],
        rtol=0,
        atol=0,
    )


@pytest.mark.platforms("a2a3", "a5")
@st.cases(_echo_case())
def test_two_gm_fifo_ids(case_run):
    case_run.assert_passed()
