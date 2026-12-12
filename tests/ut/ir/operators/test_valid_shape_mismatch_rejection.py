# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for tile valid_shape mismatch rejection on elementwise & row_expand ops."""

import pytest
from pypto import DataType, ir
from pypto.ir.op import tile


def _tile_var(name: str, shape: list[int], valid_shape: list[int], dtype: DataType = DataType.FP32) -> ir.Var:
    span = ir.Span.unknown()
    view = ir.TileView(valid_shape=[ir.ConstInt(v, DataType.INDEX, span) for v in valid_shape])
    ty = ir.TileType(
        [ir.ConstInt(d, DataType.INDEX, span) for d in shape],
        dtype,
        None,
        view,
    )
    return ir.Var(name, ty, span)


def test_tile_maximum_rejects_mismatched_valid_shape():
    """`tile.maximum` must reject [1, 8] (valid=[1, 8]) vs [1, 8] (valid=[1, 2])."""
    lhs = _tile_var("row_amax", [1, 8], [1, 8])
    rhs = _tile_var("chunk_amax", [1, 8], [1, 2])
    with pytest.raises(ValueError, match="matching valid_shape on identically shaped operands"):
        tile.maximum(lhs, rhs)


def test_tile_part_add_allows_mismatched_valid_shape():
    """Partial-combine `tile.part_add` intentionally allows differing source valid regions."""
    lhs = _tile_var("lhs", [1, 8], [1, 8])
    rhs = _tile_var("rhs", [1, 8], [1, 2])
    call = tile.part_add(lhs, rhs)
    assert isinstance(call.type, ir.TileType)


def test_tile_row_expand_mul_rejects_same_physical_mismatched_valid_rows():
    """`tile.row_expand_mul` must reject valid=[2, 64] vs valid=[8, 1] when both have physical rows=8."""
    src = _tile_var("h_fp32", [8, 64], [2, 64])
    row_vec = _tile_var("row_scale", [8, 1], [8, 1])
    with pytest.raises(ValueError, match="matching valid row extents"):
        tile.row_expand_mul(src, row_vec)


def test_tile_row_expand_div_valid_row_contract():
    """`tile.row_expand_div` allows tile_valid_row <= row_valid_row and rejects larger tile_valid_row."""
    narrow_src = _tile_var("h_narrow", [8, 64], [2, 64])
    full_row = _tile_var("row_full", [8, 1], [8, 1])
    call = tile.row_expand_div(narrow_src, full_row)
    assert isinstance(call.type, ir.TileType)

    full_src = _tile_var("h_full", [8, 64], [8, 64])
    narrow_row = _tile_var("row_narrow", [8, 1], [2, 1])
    with pytest.raises(ValueError, match="requires divisor valid rows to cover dividend valid rows"):
        tile.row_expand_div(full_src, narrow_row)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
