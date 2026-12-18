# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Update a BF16 or FP32 matrix in L1 on AIV and consume it directly on AIC."""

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


@pl.jit
def update_carried_mat(
    base_x: pl.Tensor[[80, 64], pl.FP32],
    post_in: pl.Tensor[[64, 64], pl.BF16],
    w: pl.Tensor[[64, 64], pl.FP32],
    out: pl.Out[pl.Tensor[[80, 64], pl.FP32]],
    steps: pl.Scalar[pl.INDEX],
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="carried"):
        mat = pl.slice(base_x, [80, 64], [0, 0])
        for step, (carry,) in pl.range(steps, init_values=(mat,)):
            for lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                row = step * 32 + lane * 16
                patch = pl.slice(post_in, [16, 64], [row, 0])
                carry = pl.assemble(carry, pl.cast(patch, pl.FP32), [16 + row, 0])
            updated = pl.yield_(carry)
        out[:, :] = pl.matmul(updated, w, out_dtype=pl.FP32)
    return out


@pl.jit
def read_mat_each_iteration(
    base_x: pl.Tensor[[48, 64], pl.FP32],
    post_in: pl.Tensor[[64, 64], pl.BF16],
    w: pl.Tensor[[64, 64], pl.FP32],
    out: pl.Out[pl.Tensor[[96, 64], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="reuse"):
        mat = pl.slice(base_x, [48, 64], [0, 0])
        for step, (carry,) in pl.range(2, init_values=(mat,)):
            for lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                row = lane * 16
                patch = pl.slice(post_in, [16, 64], [step * 32 + row, 0])
                carry = pl.assemble(carry, pl.cast(patch, pl.FP32), [16 + row, 0])
            snapshot = pl.matmul(carry, w, out_dtype=pl.FP32)
            out = pl.assemble(out, snapshot, [step * 48, 0])
            _updated = pl.yield_(carry)
    return out


@pl.jit
def read_bf16_window_each_iteration(
    base: pl.Tensor[[48, 64], pl.BF16],
    patches: pl.Tensor[[64, 16], pl.BF16],
    weight: pl.Tensor[[64, 64], pl.BF16],
    out: pl.Out[pl.Tensor[[96, 64], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="bf16_window"):
        mat = pl.slice(base, [48, 64], [0, 0])
        for step, (carry,) in pl.range(2, init_values=(mat,)):
            for lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                row = lane * 16
                patch = pl.slice(patches, [16, 16], [step * 32 + row, 0])
                carry = pl.assemble(carry, patch, [16 + row, 16])
            snapshot = pl.matmul(carry, weight, out_dtype=pl.FP32)
            out = pl.assemble(out, snapshot, [step * 48, 0])
            _updated = pl.yield_(carry)
    return out


def _resident_inputs(rows, patch_rows):
    base = -1 - torch.arange(rows * 64, dtype=torch.float32).reshape(rows, 64) % 97
    patch = (1 + torch.arange(patch_rows * 64).reshape(patch_rows, 64) % 127).to(torch.bfloat16)
    return base, patch, torch.eye(64).roll(7, dims=1)


def _resident_case(kernel, rows, name, steps=None):
    def build_inputs():
        base, patch, weight = _resident_inputs(rows, rows - 16)
        result: dict[str, object] = {
            "base_x": base,
            "post_in": patch,
            "w": weight,
            "out": torch.zeros_like(base),
        }
        if steps is not None:
            result["steps"] = steps
        return result

    def golden(tensors):
        updated_rows = rows - 16 if steps is None else steps * 32
        expected = tensors["base_x"].clone()
        expected[16 : 16 + updated_rows] = tensors["post_in"][:updated_rows].float()
        return expected @ tensors["w"]

    return st.case(
        kernel,
        inputs=build_inputs,
        name=name,
        golden=golden,
        rtol=0,
        atol=0,
    )


def _read_each_iteration_case():
    def build_inputs():
        base, patch, weight = _resident_inputs(48, 64)
        return {
            "base_x": base,
            "post_in": patch,
            "w": weight,
            "out": torch.zeros((96, 64), dtype=torch.float32),
        }

    def golden(tensors):
        snapshots = [
            torch.cat((tensors["base_x"][:16], chunk.float())) for chunk in tensors["post_in"].split(32)
        ]
        return torch.cat(snapshots) @ tensors["w"]

    return st.case(
        read_mat_each_iteration,
        inputs=build_inputs,
        name="aiv_reuse_after_cube_read",
        golden=golden,
        rtol=0,
        atol=0,
    )


def _bf16_window_case():
    def build_inputs():
        base, patches, weight = _resident_inputs(48, 64)
        return {
            "base": base.bfloat16(),
            "patches": patches[:, :16].contiguous(),
            "weight": weight.bfloat16(),
            "out": torch.zeros((96, 64), dtype=torch.float32),
        }

    def golden(tensors):
        snapshots = []
        for window in tensors["patches"].split(32):
            updated = tensors["base"].float()
            updated[16:, 16:32] = window
            snapshots.append(updated @ tensors["weight"].float())
        return torch.cat(snapshots)

    return st.case(
        read_bf16_window_each_iteration,
        inputs=build_inputs,
        name="aiv_reuse_bf16_mat_window",
        golden=golden,
        rtol=0,
        atol=0,
    )


@pytest.mark.platforms("a5")
@st.cases(
    _resident_case(update_resident_mat, 48, "aiv_update_resident_mat"),
    _resident_case(update_carried_mat, 80, "aiv_update_carried_mat", steps=2),
    _resident_case(update_carried_mat, 80, "aiv_update_zero_trip_mat", steps=0),
    _read_each_iteration_case(),
    _bf16_window_case(),
)
def test_aiv_updates_resident_mat(case_run):
    case_run.assert_passed()
