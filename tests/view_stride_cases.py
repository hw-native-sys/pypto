# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Kernels shared by the orchestration stride codegen and numerical tests."""

import pypto.language as pl

W = pl.dynamic("W")


@pl.jit.inline
def add_one(x: pl.Tensor[[32, 4096], pl.FP32], out: pl.Tensor[[32, 4096], pl.FP32]):
    for r in pl.parallel(0, 32, 8):
        with pl.at(level=pl.Level.CORE_GROUP):
            for c in pl.range(0, 4096, 256):
                out = pl.assemble(out, pl.add(x[r : r + 8, c : c + 256], 1.0), [r, c])
    return out


def make_stride_views(first_packed: bool, second_packed: bool, direct: bool = False):
    @pl.jit
    def stride_views(
        backing: pl.Tensor[[32, 32768], pl.FP32],
        out1: pl.Out[pl.Tensor[[32, 4096], pl.FP32]],
        out2: pl.Out[pl.Tensor[[32, 4096], pl.FP32]],
    ):
        # Reshaping four full rows gives a packed [32, 4096] ND view with row stride 4096.
        # Slicing the first 4096 columns keeps the backing tensor's row stride of 32768.
        if first_packed:
            first = pl.reshape(backing[:4, :], [32, 4096])
        else:
            first = backing[:, :4096]
        if second_packed:
            second = pl.reshape(backing[:4, :], [32, 4096])
        else:
            second = backing[:, :4096]
        if direct:
            for r in pl.parallel(0, 32, 8):
                with pl.at(level=pl.Level.CORE_GROUP):
                    for c in pl.range(0, 4096, 256):
                        out1 = pl.assemble(out1, pl.add(first[r : r + 8, c : c + 256], 1.0), [r, c])
            for r in pl.parallel(0, 32, 8):
                with pl.at(level=pl.Level.CORE_GROUP):
                    for c in pl.range(0, 4096, 256):
                        out2 = pl.assemble(out2, pl.add(second[r : r + 8, c : c + 256], 1.0), [r, c])
        else:
            out1 = add_one(first, out1)
            out2 = add_one(second, out2)
        return out1, out2

    return stride_views


@pl.jit.incore
def copy_dynamic_width(x: pl.Tensor[[8, W], pl.FP32], out: pl.Out[pl.Tensor[[8, W], pl.FP32]]):
    for c in pl.range(0, pl.tensor.dim(x, 1), 64):
        block = pl.load(x, [0, c], [8, 64])
        out = pl.store(block, [0, c], out)
    return out


def make_dynamic_width_calls(wide_first: bool):
    @pl.jit
    def dynamic_width_calls(
        x: pl.Tensor[[8, 256], pl.FP32],
        y: pl.Tensor[[8, 320], pl.FP32],
        out_x: pl.Out[pl.Tensor[[8, 256], pl.FP32]],
        out_y: pl.Out[pl.Tensor[[8, 320], pl.FP32]],
    ):
        if wide_first:
            out_y = copy_dynamic_width(y, out_y)
            out_x = copy_dynamic_width(x, out_x)
        else:
            out_x = copy_dynamic_width(x, out_x)
            out_y = copy_dynamic_width(y, out_y)
        return out_x, out_y

    return dynamic_width_calls
