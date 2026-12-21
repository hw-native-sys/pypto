# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Scheduling a direct matmul with one rotating bank and one dynamic input."""

import re
from pathlib import Path

import pypto.language as pl
import pytest
from test_continuous_ring_codegen import _emit, _ring_spaces, _target_supports_ring


@pytest.mark.parametrize("software", [False, True])
def test_schedule_both_transfers_before_dynamic_refill(tmp_path: Path, software: bool):
    """Keep the guarded input single-buffered and preserve matmul argument order."""

    @pl.jit
    def kernel(
        x: pl.Tensor[[21, 512], pl.FP32],
        b: pl.Tensor[[32, 512], pl.FP32],
    ) -> pl.Tensor[[32, 32], pl.FP32]:
        out = pl.create_tensor([32, 32], dtype=pl.FP32)
        with pl.spmd(2):
            row = pl.tile.get_block_idx() * 16
            y = pl.create_tensor([16, 32], dtype=pl.FP32)
            for i in pl.pipeline(4, stage=2):
                k = i * 128
                rows = pl.min(16, 21 - row)
                a = pl.slice(x, [16, 128], [row, k], valid_shape=[rows, 128])
                b0 = b[:, k : k + 128]
                y = pl.matmul_acc(y, a, b0, b_trans=True, init_cond=(i == 0))
            out = pl.assemble(out, y, [row, 0])
        return out

    pto = _emit(kernel, tmp_path, software=software)
    assert re.search(r"scf\.if %\w+ \{[^}]*pto\.tload ins\(.*?partition_tensor_view<\?x128xf32>", pto)
    loads = re.findall(r"pto\.tload ins\(.*?partition_tensor_view<([^>]+)>", pto)
    moves = re.findall(r"pto\.tmov ins\(.*?outs\(.*?tile_buf<loc=(left|right),", pto)
    assert re.search(r"pto\.tmatmul ins\(.*?loc=left,.*?loc=right,", pto)
    if software and _target_supports_ring():
        assert _ring_spaces(pto) == ["mat", "right"]
        assert loads == ["32x128xf32", "?x128xf32"]
        assert moves == ["right", "left"]
    else:
        assert _ring_spaces(pto) == []
        # The legacy unrolled pipeline has two copies of the input pair.
        assert len(loads) in (2, 4)
        copies = len(loads) // 2
        assert loads == ["?x128xf32", "32x128xf32"] * copies
        assert moves == ["left", "right"] * copies
