# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Repeated M/FIX ownership of one or two physical L0C windows on A5."""

import pypto.language as pl
import pytest
import torch
from harness import st

_WIDTH = 16
_FRAMES = 12


def _token_case(slots: int):
    @pl.jit
    def kernel(data: pl.Tensor, identity: pl.Tensor, out: pl.Out[pl.Tensor]):
        with pl.at(level=pl.Level.CORE_GROUP):
            acc = pl.tile.create([_WIDTH, slots * _WIDTH], pl.FP32, target_memory=pl.Mem.Acc)
            unit = pl.tile.load(identity, [0, 0], [_WIDTH, _WIDTH], target_memory=pl.Mem.Mat)
            rhs = pl.tile.move(unit, target_memory=pl.Mem.Right)
            for frame in pl.range(_FRAMES):
                source = pl.tile.load(data, [frame * _WIDTH, 0], [_WIDTH, _WIDTH], target_memory=pl.Mem.Mat)
                lhs = pl.tile.move(source, target_memory=pl.Mem.Left)
                # Each token always denotes the same L0C column window.  Both
                # the matrix write and the FIX read must finish before reuse.
                if slots == 1:
                    token = 14
                    window = acc
                else:
                    token = 14 + frame % 2
                    window = pl.tile.slice(acc, [_WIDTH, _WIDTH], [0, (frame % 2) * _WIDTH])
                pl.system.get_buf(token, pipe=pl.PipeType.M)
                product = pl.tile.matmul_acc(window, lhs, rhs, init_cond=True)
                pl.system.rls_buf(token, pipe=pl.PipeType.M)
                pl.system.get_buf(token, pipe=pl.PipeType.FIX)
                pl.tile.store(product, [frame * _WIDTH, 0], out)
                pl.system.rls_buf(token, pipe=pl.PipeType.FIX)
        return out

    # Distinct integer row and frame tags fit exactly in FP16 and survive
    # multiplication by identity. An early overwrite shows up in the old frame.
    values = torch.arange(_FRAMES * _WIDTH * _WIDTH).reshape(_FRAMES * _WIDTH, _WIDTH)
    data = ((values % 97) - 48).half()
    return st.case(
        kernel,
        data,
        torch.eye(_WIDTH, dtype=torch.float16),
        torch.full(data.shape, float("nan")),
        name="static_id" if slots == 1 else "alternating_ids",
        golden=lambda tensors: tensors["data"].float(),
        rtol=0,
        atol=0,
    )


@pytest.mark.platforms("a5")
@st.cases(_token_case(1), _token_case(2))
def test_matrix_fix_slot_reuse(case_run):
    case_run.assert_passed()
