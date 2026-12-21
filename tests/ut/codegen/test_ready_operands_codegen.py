# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise the transfer order of a dynamic-row input and static weights before PTOAS."""

import re
from pathlib import Path

import pypto.language as pl
from test_continuous_ring_codegen import _emit, _ring_spaces, _target_supports_ring


def _transfer_order(pto: str) -> tuple[list[str], list[str]]:
    # A guarded load of X must retain its dynamic row count.
    assert re.search(r"scf\.if %\w+ \{[^}]*pto\.tload ins\(.*?partition_tensor_view<\?x512xbf16>", pto)
    loads = re.findall(r"pto\.tload ins\(.*?partition_tensor_view<([^>]+)>", pto)
    moves = re.findall(r"pto\.(?:tmov|textract) ins\(.*?outs\(.*?tile_buf<loc=(left|right),", pto)
    return loads, moves


def test_ready_weights_before_shared_dynamic_operand(tmp_path: Path):
    """Only the first local transfer needs to bypass the shared input's refill."""

    @pl.jit
    def kernel(
        x: pl.Tensor[[17, 1024], pl.BF16],
        b: pl.Tensor[[64, 1024], pl.BF16],
        d: pl.Tensor[[64, 1024], pl.BF16],
    ) -> pl.Tensor[[32, 128], pl.FP32]:
        out = pl.create_tensor([32, 128], dtype=pl.FP32)
        with pl.spmd(2):
            row = pl.tile.get_block_idx() * 16
            y = pl.create_tensor([16, 64], dtype=pl.FP32)
            z = pl.create_tensor([16, 64], dtype=pl.FP32)
            for i in pl.pipeline(2, stage=2):
                k = i * 512
                rows = pl.min(16, 17 - row)
                a = pl.slice(x, [16, 512], [row, k], valid_shape=[rows, 512])
                b0 = b[:, k : k + 512]
                d0 = d[:, k : k + 512]
                y = pl.matmul_acc(y, a, b0, b_trans=True, init_cond=(i == 0))
                z = pl.matmul_acc(z, a, d0, b_trans=True, init_cond=(i == 0))
            out = pl.assemble(out, y, [row, 0])
            out = pl.assemble(out, z, [row, 64])
        return out

    pto = _emit(kernel, tmp_path, software=True)
    if _target_supports_ring():
        assert _ring_spaces(pto).count("mat") == 2
        loads, moves = _transfer_order(pto)
        assert loads == ["64x512xbf16", "64x512xbf16", "?x512xbf16"]
        assert moves[:2] == ["right", "left"]
        assert moves[-2:] == ["left", "right"]


def test_single_reduction_preserves_dynamic_operand_order(tmp_path: Path):
    """An input used by just one reduction does not trigger this scheduling choice."""

    @pl.jit
    def kernel(
        x: pl.Tensor[[17, 1024], pl.BF16],
        b: pl.Tensor[[64, 1024], pl.BF16],
    ) -> pl.Tensor[[32, 64], pl.FP32]:
        out = pl.create_tensor([32, 64], dtype=pl.FP32)
        with pl.spmd(2):
            row = pl.tile.get_block_idx() * 16
            y = pl.create_tensor([16, 64], dtype=pl.FP32)
            for i in pl.pipeline(2, stage=2):
                k = i * 512
                rows = pl.min(16, 17 - row)
                a = pl.slice(x, [16, 512], [row, k], valid_shape=[rows, 512])
                b0 = b[:, k : k + 512]
                y = pl.matmul_acc(y, a, b0, b_trans=True, init_cond=(i == 0))
            out = pl.assemble(out, y, [row, 0])
        return out

    pto = _emit(kernel, tmp_path, software=True)
    if _target_supports_ring():
        assert _ring_spaces(pto).count("mat") == 1
        loads, moves = _transfer_order(pto)
        assert loads == ["?x512xbf16", "64x512xbf16"]
        assert moves[:2] == ["left", "right"]
