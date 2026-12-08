# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Update an FP32 matrix in L1 on AIV and consume it directly on AIC."""

import pypto.language as pl
import pytest
import torch
from harness import st


@pl.jit
def update_resident_mat(
    base_x: pl.Tensor[[48, 64], pl.FP32],
    post_in: pl.Tensor[[32, 64], pl.BF16],
    w: pl.Tensor[[64, 64], pl.FP32],
    out: pl.Out[pl.Tensor[[48, 64], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="resident"):
        mat = pl.slice(base_x, [48, 64], [0, 0])
        for lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
            row = lane * 16
            patch = pl.slice(post_in, [16, 64], [row, 0])
            mat = pl.assemble(mat, pl.cast(patch, pl.FP32), [16 + row, 0])
        out[:, :] = pl.matmul(mat, w, out_dtype=pl.FP32)
    return out


def _resident_case():
    base = -1 - torch.arange(48 * 64, dtype=torch.float32).reshape(48, 64) % 97
    patch = (1 + torch.arange(32 * 64).reshape(32, 64) % 127).to(torch.bfloat16)
    weight = torch.eye(64).roll(7, dims=1)
    return st.case(
        update_resident_mat,
        base,
        patch,
        weight,
        torch.zeros_like(base),
        name="aiv_update_resident_mat",
        golden=lambda t: torch.cat((t["base_x"][:16], t["post_in"].float())) @ t["w"],
        rtol=0,
        atol=0,
    )


@pytest.mark.platforms("a5")
@st.cases(_resident_case())
def test_aiv_updates_resident_mat(case_run):
    case_run.assert_passed()
