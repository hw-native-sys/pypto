# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Two-stage A5 kernels that share caller-owned UB, L1 and L0C windows."""

import pypto.language as pl
import pytest
import torch
from harness import st


@pl.jit.inline(auto_scope=False)
def _read_ub(value: pl.Tile[[8, 16], pl.INT32, pl.Mem.Vec]) -> pl.Tile:
    return pl.add(value, 1)


@pl.jit
def _vector_stages(a: pl.Tensor[[8, 32], pl.FP32], out: pl.Out[pl.Tensor[[8, 16], pl.INT32]]):
    for _ in pl.spmd(1, name_hint="onchip_vec"):
        root: pl.Tile[[8, 32], pl.FP32, pl.MemRef("stage"), pl.Mem.Vec] = pl.load(a, [0, 0], [8, 32])
        window = pl.tile.storage_view(root, [8, 16], 512, dtype=pl.INT32)
        pl.store(_read_ub(window), [0, 0], out)


@pl.jit.inline(auto_scope=False)
def _multiply(
    a: pl.Tile[[32, 16], pl.FP16, pl.Mem.Mat], b: pl.Tile[[16, 32], pl.FP16, pl.Mem.Mat]
) -> pl.Tile:
    return pl.tile.matmul(a, b)


@pl.jit.inline(auto_scope=False)
def _drain(value: pl.Tile[[32, 16], pl.FP32, pl.Mem.Acc], out: pl.Tensor[[32, 16], pl.FP32]):
    pl.store(value, [0, 0], out)


@pl.jit
def _cube_stages(
    a: pl.Tensor[[32, 32], pl.FP16],
    b: pl.Tensor[[16, 32], pl.FP16],
    out: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
):
    for _ in pl.spmd(1, name_hint="onchip_cube"):
        a_l1 = pl.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        b_l1 = pl.load(b, [0, 0], [16, 32], target_memory=pl.Mem.Mat)
        # In NZ the right 16 columns start one column block later.
        tail = pl.tile.storage_view(a_l1, [32, 16], 1024, dtype=pl.FP16)
        acc: pl.Tile[[32, 32], pl.FP32, pl.MemRef("acc", slots=2)[1], pl.Mem.Acc] = _multiply(tail, b_l1)
        right = pl.tile.storage_view(acc, [32, 16], 2048, dtype=pl.FP32)
        _drain(right, out)


def _vector_inputs():
    return {
        "a": torch.arange(256, dtype=torch.float32).reshape(8, 32),
        "out": st.zeros((8, 16), torch.int32),
    }


def _cube_inputs():
    # Half-precision inputs and small integer products keep the comparison exact.
    return {
        "a": (torch.arange(1024).reshape(32, 32) % 7 - 3).to(torch.float16),
        "b": (torch.arange(512).reshape(16, 32) % 5 - 2).to(torch.float16),
        "out": torch.zeros((32, 16), dtype=torch.float32),
    }


@pytest.mark.platforms("a5")
@st.cases(
    st.case(
        _vector_stages,
        name="onchip_ub",
        inputs=_vector_inputs,
        golden=lambda tensors: tensors["a"].view(torch.int32).flatten()[128:].reshape(8, 16) + 1,
        rtol=0,
        atol=0,
    ),
    st.case(
        _cube_stages,
        name="onchip_l1_l0c",
        inputs=_cube_inputs,
        golden=lambda tensors: tensors["a"][:, 16:].float() @ tensors["b"][:, 16:].float(),
        rtol=0,
        atol=0,
    ),
)
def test_inline_storage_view(case_run):
    case_run.assert_passed()
