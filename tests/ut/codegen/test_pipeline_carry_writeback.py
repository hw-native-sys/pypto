# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check a reshape between a vector producer and loop-carried storage."""

import re
from pathlib import Path

import pypto.language as pl
import pytest
from test_continuous_ring_codegen import _emit, _target_supports_ring


@pytest.mark.parametrize(("software", "read_late"), [(True, False), (True, True), (False, False)])
def test_full_vector_carry_destination(tmp_path: Path, software: bool, read_late: bool):
    """A last-use source can fold into the carry only after every old-value read."""

    @pl.jit
    def kernel(
        weights: pl.Tensor[[40, 1], pl.FP32], values: pl.Tensor[[40, 64], pl.FP32]
    ) -> pl.Tensor[[8, 64], pl.FP32]:
        out = pl.create_tensor([8, 64], dtype=pl.FP32)
        with pl.at(level=pl.Level.CORE_GROUP):
            total = weights[:8, :]
            acc = values[:8, :]
            for i in pl.pipeline(1, 5, stage=2):
                start = i * 8
                w = weights[start : start + 8, :]
                v = values[start : start + 8, :]
                before = total
                total = pl.add(pl.mul(before, w), pl.mul(w, w))
                if read_late:
                    acc = pl.add(acc, pl.row_expand_mul(v, before))
                else:
                    acc = pl.add(acc, v)
            out = pl.assemble(out, pl.row_expand_mul(acc, total), [0, 0])
        return out

    pto = _emit(kernel, tmp_path, software=software)
    copies = re.findall(r"pto\.tmov ins\(.*?rows=8, cols=1,", pto)
    if software and _target_supports_ring():
        assert "pypto.continuous_ring" in pto
        assert bool(copies) == read_late
    else:
        assert copies


@pytest.mark.parametrize(("software", "read_late"), [(True, False), (True, True), (False, False)])
def test_inplace_carry_broadcast(tmp_path: Path, software: bool, read_late: bool):
    """The old carry must stay intact when a sibling input still reads its value."""

    @pl.jit
    def kernel(
        weights: pl.Tensor[[40, 1], pl.FP32], values: pl.Tensor[[40, 64], pl.FP32]
    ) -> pl.Tensor[[8, 64], pl.FP32]:
        out = pl.create_tensor([8, 64], dtype=pl.FP32)
        with pl.at(level=pl.Level.CORE_GROUP):
            acc = values[:8, :]
            total = weights[:8, :]
            for i in pl.pipeline(1, 5, stage=2):
                start = i * 8
                w = weights[start : start + 8, :]
                v = values[start : start + 8, :]
                total = pl.add(pl.mul(total, w), pl.mul(w, w))
                updated = pl.row_expand_mul(acc, w)
                rhs = pl.row_expand_mul(v, total)
                if read_late:
                    rhs = pl.add(rhs, acc)
                acc = pl.add(updated, rhs)
            out = pl.assemble(out, acc, [0, 0])
        return out

    pto = _emit(kernel, tmp_path, software=software)
    buffers = dict(re.findall(r"(%\w+) = pto\.alloc_tile addr = (%\w+)", pto))
    op = re.search(r"pto\.trowexpandmul ins\((%\w+),.*?outs\((%\w+) :", pto)
    assert op
    inplace = buffers[op[1]] == buffers[op[2]]
    if software and _target_supports_ring():
        assert "pypto.continuous_ring" in pto
        assert inplace != read_late
    else:
        assert not inplace
