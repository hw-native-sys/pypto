# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check storage provenance of a dynamic row after folding a same-shape reshape."""

import re
from pathlib import Path

import pypto.language as pl
import pytest
from pypto import ir, passes
from pypto.backend import BackendType


@pytest.mark.parametrize(("software", "pitch"), [(True, 64), (True, 128), (False, 64)])
def test_dynamic_row_alias(tmp_path: Path, software: bool, pitch: int):
    """Only a full-width row in a supported software pipeline can use the packed descriptor."""

    @pl.jit
    def kernel(
        x: pl.Tensor[[8, 384], pl.FP32], weights: pl.Tensor[[1024], pl.FP32]
    ) -> pl.Tensor[[8, 384], pl.FP32]:
        y = pl.create_tensor([8, 384], dtype=pl.FP32)
        with pl.at(level=pl.Level.CORE_GROUP):
            values = pl.slice(weights, [6 * pitch], [64])
            cache = pl.reshape(values, [6, pitch])
            for i in pl.pipeline(6, stage=2):
                x_tile = x[:, i * 64 : i * 64 + 64]
                row = cache[i : i + 1, 0:64]
                scale = pl.reshape(row, [1, 64])
                y[:, i * 64 : i * 64 + 64] = pl.col_expand_mul(x_tile, scale)
        return y

    with passes.PassContext(
        [],
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_buffer_ir=False,
        enable_software_pipeline=software,
    ):
        ir.compile(
            kernel.specialize(),
            output_dir=str(tmp_path),
            backend_type=BackendType.Ascend910,
            skip_ptoas=True,
            dump_passes=False,
        )
    (source,) = (tmp_path / "kernels").rglob("*.pto")
    pto = source.read_text()
    # Check the operand of the steady-state consumer. The slice itself may
    # have a dead allocation reserved for lazy materialization.
    row = re.search(r"(%\w+) = pto\.subview %\w+\[(?!%c\d+_index)%\w+, %c0_index\] sizes \[1, 64\]", pto)
    assert row
    consumer = re.search(r"pto\.tcolexpandmul ins\(%\w+, (%\w+) :", pto[row.end() :])
    assert consumer
    alias = rf"{consumer[1]} = pto\.treshape {row[1]} :"
    if software and pitch == 64 and "pypto.continuous_ring" in pto:
        assert re.search(alias, pto)
        assert "pto.textract" not in pto
    else:
        assert not re.search(alias, pto)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
