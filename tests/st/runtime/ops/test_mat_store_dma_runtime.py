# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Numerical coverage of 910 L1-to-GM flat and boxed transfers."""

import pypto.language as pl
import pytest
import torch
from harness import st


@pl.jit
def _mat_row(src: pl.Tensor, out: pl.InOut[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        row = pl.tile.load(src, [1, 16], [1, 32], target_memory=pl.Mem.Mat)
        pl.tile.store(row, [2, 16], out)
    return out


@pl.jit
def _mat_column(src: pl.Tensor, out: pl.InOut[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        row = pl.tile.load(src, [1, 16], [1, 32], target_memory=pl.Mem.Mat)
        column = pl.tile.transpose_view(row)
        pl.tile.store(column, [16, 0], out)
    return out


@pl.jit
def _mat_dn(src: pl.Tensor, out: pl.InOut[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        row = pl.tile.load(src, [1, 16], [1, 32], target_memory=pl.Mem.Mat)
        column = pl.tile.transpose_view(row)
        dest = pl.tensor.view(out, [64, 4], layout=pl.TensorLayout.DN)
        pl.tile.store(column, [16, 2], dest)
    return out


def _dn_golden(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    expected = tensors["out"].clone()
    # The GM view makes column 2 start at physical element 128.
    expected.flatten()[144:176] = tensors["src"][1, 16:48]
    return expected


def _dn_case():
    return st.case(
        _mat_dn,
        inputs={
            "src": st.tensor(
                (2, 64),
                torch.float16,
                init=lambda: torch.arange(2 * 64, dtype=torch.float16).reshape(2, 64) - 64,
            ),
            "out": st.full((4, 64), -77.0, torch.float16),
        },
        name="mat_dma_dn",
        golden=_dn_golden,
        atol=0,
        rtol=0,
    )


@pl.jit
def _mat_nz(
    src: pl.Tensor[[32, 32], pl.FP16],
    out: pl.InOut[pl.Tensor[[64, 64], pl.FP16, pl.NZ]],
) -> pl.Tensor[[64, 64], pl.FP16, pl.NZ]:
    with pl.at(level=pl.Level.CORE_GROUP):
        panel = pl.tile.load(src, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        pl.tile.store(panel, [16, 16], out)
    return out


def _nz_golden(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    logical = tensors["out"].clone()
    logical[16:48, 16:48] = tensors["src"]
    return logical.reshape(4, 16, 4, 16).permute(2, 0, 1, 3).contiguous().reshape(64, 64)


def _nz_case():
    return st.case(
        _mat_nz,
        inputs={
            "src": st.tensor(
                (32, 32),
                torch.float16,
                init=lambda: (torch.arange(32 * 32) % 203 - 100).reshape(32, 32).half(),
            ),
            "out": st.full((64, 64), -77.0, torch.float16),
        },
        name="mat_dma_nz_panel",
        golden=_nz_golden,
        atol=0,
        rtol=0,
    )


def _row_col_golden(tensors: dict[str, torch.Tensor], column: bool) -> torch.Tensor:
    expected = tensors["out"].clone()
    if column:
        expected[16:48, 0] = tensors["src"][1, 16:48]
    else:
        expected[2, 16:48] = tensors["src"][1, 16:48]
    return expected


def _case(column: bool):
    return st.case(
        _mat_column if column else _mat_row,
        inputs={
            "src": st.tensor(
                (2, 64),
                torch.float16,
                init=lambda: torch.arange(2 * 64, dtype=torch.float16).reshape(2, 64) - 64,
            ),
            "out": st.full((64, 1) if column else (4, 64), -77.0, torch.float16),
        },
        name="mat_dma_column" if column else "mat_dma_row",
        golden=lambda tensors, col=column: _row_col_golden(tensors, col),
        atol=0,
        rtol=0,
    )


@pytest.mark.platforms("a2a3", "a2a3sim")
@st.cases(_case(False), _case(True), _dn_case(), _nz_case())
def test_mat_dma_store(case_run):
    case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
