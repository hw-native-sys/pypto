# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
Runtime tests for tile-based elementwise operations using the @pl.jit frontend.

Verifies that the migrated tile_add_64/tile_add_128/tile_mul_64/tile_mul_128 kernels
from ``examples.basics.elementwise`` produce results matching torch references.
"""

import pypto.language as pl
import pytest
import torch
from examples.basics.elementwise import (
    tile_add_64,
    tile_add_128,
    tile_mul_64,
    tile_mul_128,
)
from harness import st

_ADD_KERNELS = {64: tile_add_64, 128: tile_add_128}
_MUL_KERNELS = {64: tile_mul_64, 128: tile_mul_128}


def _add_case(size):
    """Tile addition: c = a + b at the given square size."""
    kernel = _ADD_KERNELS[size]
    p0, p1 = kernel.param_names[:2]
    return st.case(
        kernel,
        inputs=[
            st.full((size, size), 2.0, torch.float32),
            st.full((size, size), 3.0, torch.float32),
            st.zeros((size, size), torch.float32),
        ],
        name=f"tile_add_{size}",
        golden=lambda tensors, k0=p0, k1=p1: tensors[k0] + tensors[k1],
    )


def _mul_case(size):
    """Tile multiplication: c = a * b at the given square size."""
    kernel = _MUL_KERNELS[size]
    p0, p1 = kernel.param_names[:2]
    return st.case(
        kernel,
        inputs=[
            st.randn((size, size), torch.float32, seed=0),
            st.full((size, size), 3.0, torch.float32),
            st.zeros((size, size), torch.float32),
        ],
        name=f"tile_mul_{size}",
        golden=lambda tensors, k0=p0, k1=p1: tensors[k0] * tensors[k1],
    )


@st.cases(_add_case(64), _add_case(128))
def test_tile_add(case_run):
    """Elementwise add matches the torch reference at both sizes."""
    case_run.assert_passed()


@st.cases(_mul_case(64), _mul_case(128))
def test_tile_mul(case_run):
    """Elementwise multiply matches the torch reference at both sizes."""
    case_run.assert_passed()


@pl.jit
def _mul_column_coefficients(
    x: pl.Tensor[[8, 32], pl.FP32],
    c: pl.Tensor[[1, 32], pl.FP32],
    out: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        out = pl.assemble(out, pl.mul(x, c), [0, 0])
    return out


def _column_broadcast_case():
    # Every column has a distinct coefficient and every input row is different.
    return st.case(
        _mul_column_coefficients,
        inputs=[
            st.arange(1, 257, dtype=torch.float32, shape=(8, 32)),
            st.arange(1, 33, dtype=torch.float32, shape=(1, 32)),
            st.zeros((8, 32), torch.float32),
        ],
        golden=lambda tensors: tensors["x"] * tensors["c"],
        rtol=0,
        atol=0,
    )


@st.cases(_column_broadcast_case())
def test_tensor_mul_column_broadcast(case_run):
    case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
