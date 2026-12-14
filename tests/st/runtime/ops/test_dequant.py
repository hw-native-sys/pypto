# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise per-row INT8 and INT16 dequantization on Ascend910 and Ascend950."""

import pypto.language as pl
import pytest
import torch
from harness import st


def _dequant_program(
    src_dtype, width, offset_rows, coeff_cols, valid_rows, wide_layout=None, spare_rows=False
):
    physical_width = width if spare_rows else (width + 63) // 64 * 64
    offset_cols = 16 if offset_rows == 1 else coeff_cols

    scale_shape = [coeff_cols, 16] if wide_layout == "dn" else [16, coeff_cols]
    offset_shape = [offset_cols, offset_rows] if wide_layout == "dn" else [offset_rows, offset_cols]

    @pl.jit.incore
    def kernel(
        src: pl.Tensor[[valid_rows, width], src_dtype],
        scale: pl.Tensor[scale_shape, pl.FP32],
        offset: pl.Tensor[offset_shape, pl.FP32],
        out: pl.Out[pl.Tensor[[valid_rows, width], pl.FP32]],
    ) -> pl.Tensor[[valid_rows, width], pl.FP32]:
        values = pl.tile.load(src, [0, 0], [16, physical_width], valid_shape=[valid_rows, width])
        if coeff_cols == 1:
            scales = pl.tile.load(scale, [0, 0], [16, 1], valid_shape=[valid_rows, 1])
            offsets = pl.tile.load(offset, [0, 0], [offset_rows, offset_cols])
            if spare_rows:
                offsets = pl.tile.set_validshape(offsets, valid_rows, 1)
            elif offset_rows == 1:
                offsets = pl.tile.reshape(offsets, [16, 1])
            elif offset_rows != 16:
                if valid_rows == 16:
                    offsets = pl.tile.slice(offsets, [16, 1], [0, 0])
                else:
                    offsets = pl.tile.slice(offsets, [16, 1], [0, 0], valid_shape=[valid_rows, 1])
        elif wide_layout == "dn":
            scales = pl.tile.transpose_view(pl.tile.load(scale, [0, 0], scale_shape))
            offsets = pl.tile.transpose_view(pl.tile.load(offset, [0, 0], offset_shape))
        elif wide_layout == "nd":
            scales = pl.tile.load(scale, [0, 0], [16, coeff_cols])
            offsets = pl.tile.load(offset, [0, 0], [offset_rows, coeff_cols])
        elif valid_rows == 16:
            scales = pl.tile.load(scale, [0, 0], [16, coeff_cols], valid_shape=[16, 1])
            offsets = pl.tile.load(offset, [0, 0], [offset_rows, coeff_cols], valid_shape=[16, 1])
            scales = pl.tile.slice(scales, [16, 1], [0, 0])
            offsets = pl.tile.slice(offsets, [16, 1], [0, 0])
        else:
            scales = pl.tile.load(scale, [0, 0], [16, coeff_cols])
            offsets = pl.tile.load(offset, [0, 0], [offset_rows, coeff_cols])
            scales = pl.tile.slice(scales, [valid_rows, 1], [1, 1])
            offsets = pl.tile.slice(offsets, [valid_rows, 1], [1, 1])
        return pl.tile.store(pl.tile.dequant(values, scales, offsets), [0, 0], out)

    @pl.jit
    def program(
        src: pl.Tensor[[valid_rows, width], src_dtype],
        scale: pl.Tensor[scale_shape, pl.FP32],
        offset: pl.Tensor[offset_shape, pl.FP32],
        out: pl.Out[pl.Tensor[[valid_rows, width], pl.FP32]],
    ) -> pl.Tensor[[valid_rows, width], pl.FP32]:
        return kernel(src, scale, offset, out)

    return program


def _make_dequant_inputs(torch_dtype, width, offset_rows, coeff_cols, valid_rows, wide_layout):
    scale = torch.tensor([0.25, -0.5, 2.0])[torch.arange(16) % 3].reshape(16, 1)
    scale = scale + torch.arange(coeff_cols)
    offset = (torch.arange(offset_rows, dtype=torch.float32) - 8.5).reshape(offset_rows, 1)
    offset = offset + torch.arange(coeff_cols)
    if offset_rows == 1:
        offset = (torch.arange(16, dtype=torch.float32) - 8.5).reshape(1, 16)
    bounds = torch.iinfo(torch_dtype)
    codes = torch.tensor([bounds.min, -83, -1, 0, 1, 77, bounds.max], dtype=torch_dtype)
    source = codes[torch.arange(valid_rows * width) % codes.numel()].reshape(valid_rows, width)
    return {
        "src": source,
        "scale": scale.T.contiguous() if wide_layout == "dn" else scale,
        "offset": offset.T.contiguous() if wide_layout == "dn" else offset,
        "out": torch.empty((valid_rows, width), dtype=torch.float32),
    }


def _dequant_cases():
    for src_dtype, torch_dtype, width, offset_rows, coeff_cols, valid_rows, suffix in (
        (pl.INT8, torch.int8, 32, 16, 1, 16, "columns"),
        (pl.INT8, torch.int8, 32, 16, 1, 15, "spare_rows"),
        (pl.INT16, torch.int16, 16, 16, 1, 13, "spare_rows"),
        (pl.INT16, torch.int16, 96, 16, 1, 16, "columns"),
        (pl.INT8, torch.int8, 64, 32, 1, 16, "column_view"),
        (pl.INT8, torch.int8, 64, 32, 1, 10, "explicit_valid_view"),
        (pl.INT8, torch.int8, 64, 16, 8, 16, "row_major_view"),
        (pl.INT16, torch.int16, 16, 16, 8, 16, "wide_coefficients_nd"),
        (pl.INT16, torch.int16, 16, 16, 8, 16, "wide_coefficients_dn"),
        (pl.INT8, torch.int8, 64, 16, 8, 9, "unaligned_odd_row_view"),
        (pl.INT8, torch.int8, 64, 1, 1, 16, "reshape_view"),
    ):
        start = 1 if coeff_cols > 1 and valid_rows != 16 else 0
        wide_layout = {"wide_coefficients_nd": "nd", "wide_coefficients_dn": "dn"}.get(suffix)
        yield st.case(
            _dequant_program(
                src_dtype,
                width,
                offset_rows,
                coeff_cols,
                valid_rows,
                wide_layout,
                spare_rows=suffix == "spare_rows",
            ),
            inputs=lambda td=torch_dtype,
            w=width,
            orows=offset_rows,
            ccols=coeff_cols,
            vrows=valid_rows,
            wl=wide_layout: (_make_dequant_inputs(td, w, orows, ccols, vrows, wl)),
            name=f"{src_dtype}_{width}_{suffix}",
            golden=lambda t,
            start=start,
            valid_rows=valid_rows,
            offset_rows=offset_rows,
            dn=wide_layout == "dn": (
                t["src"].float()
                - (
                    t["offset"].reshape(16, 1)
                    if offset_rows == 1
                    else (t["offset"].T if dn else t["offset"])[start : start + valid_rows, start : start + 1]
                )
            )
            * (t["scale"].T if dn else t["scale"])[start : start + valid_rows, start : start + 1],
            rtol=0,
            atol=0,
        )


def _dequant_transpose_program(base_rows, origin_row, origin_col, chained, window_rows):
    valid_cols = 2 if chained else 1

    @pl.jit.incore
    def kernel(
        src: pl.Tensor[[16, 64], pl.INT8],
        scale: pl.Tensor[[base_rows, base_rows], pl.FP32],
        offset: pl.Tensor[[base_rows, base_rows], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
    ) -> pl.Tensor[[16, 64], pl.FP32]:
        values = pl.tile.load(src, [0, 0], [16, 64])
        scale_parent = pl.tile.transpose_view(pl.tile.load(scale, [0, 0], [base_rows, base_rows]))
        offset_parent = pl.tile.transpose_view(pl.tile.load(offset, [0, 0], [base_rows, base_rows]))
        scale_window = pl.tile.slice(
            scale_parent, [window_rows, 16], [origin_row, origin_col], valid_shape=[valid_cols, 16]
        )
        offset_window = pl.tile.slice(
            offset_parent, [window_rows, 16], [origin_row, origin_col], valid_shape=[valid_cols, 16]
        )
        scales = pl.tile.transpose_view(scale_window)
        offsets = pl.tile.transpose_view(offset_window)
        if chained:
            scales = pl.tile.slice(scales, [16, 1], [0, 1])
            offsets = pl.tile.slice(offsets, [16, 1], [0, 1])
        return pl.tile.store(pl.tile.dequant(values, scales, offsets), [0, 0], out)

    @pl.jit
    def program(
        src: pl.Tensor[[16, 64], pl.INT8],
        scale: pl.Tensor[[base_rows, base_rows], pl.FP32],
        offset: pl.Tensor[[base_rows, base_rows], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
    ) -> pl.Tensor[[16, 64], pl.FP32]:
        return kernel(src, scale, offset, out)

    return program


def _make_dequant_transpose_inputs(base_rows: int) -> dict[str, torch.Tensor]:
    indices = torch.arange(base_rows, dtype=torch.float32)
    scale = indices[:, None] * 100 + indices[None, :] + 1
    offset = torch.zeros_like(scale) if base_rows == 16 else indices[:, None] * 2 + indices[None, :]
    return {
        "src": torch.ones((16, 64), dtype=torch.int8),
        "scale": scale,
        "offset": offset,
        "out": torch.empty((16, 64), dtype=torch.float32),
    }


def _dequant_transpose_cases():
    for base_rows, origin_row, origin_col, chained, window_rows in (
        (16, 0, 0, False, 16),
        (32, 3, 4, False, 16),
        (32, 8, 8, True, 16),
        (32, 3, 4, False, 1),
    ):
        column = origin_row + int(chained)
        yield st.case(
            _dequant_transpose_program(base_rows, origin_row, origin_col, chained, window_rows),
            inputs=lambda br=base_rows: _make_dequant_transpose_inputs(br),
            name=f"int8_transpose_view_{base_rows}_{origin_row}_{origin_col}_{chained}_{window_rows}",
            golden=lambda t, row=origin_col, col=column: (
                t["src"].float() - t["offset"][row : row + 16, col : col + 1]
            )
            * t["scale"][row : row + 16, col : col + 1],
            rtol=0,
            atol=0,
        )


def _dequant_vector_view_program(drop_axis):
    @pl.jit.incore
    def kernel(
        src: pl.Tensor[[16, 64], pl.INT8],
        scale: pl.Tensor[[32, 32], pl.FP32],
        offset: pl.Tensor[[32, 32], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
    ) -> pl.Tensor[[16, 64], pl.FP32]:
        values = pl.tile.load(src, [0, 0], [16, 64])
        scales = pl.tile.load(scale, [0, 0], [32, 32])
        offsets = pl.tile.load(offset, [0, 0], [32, 32])
        if drop_axis:
            scale_window = pl.tile.slice(scales, [16, 1], [4, 3], drop_dims=[1])
            offset_window = pl.tile.slice(offsets, [16, 1], [4, 3], drop_dims=[1])
            scales = pl.tile.transpose_view(scale_window)
            offsets = pl.tile.transpose_view(offset_window)
        else:
            scale_window = pl.tile.slice(scales, [1, 16], [3, 4])
            offset_window = pl.tile.slice(offsets, [1, 16], [3, 4])
            scales = pl.tile.reshape(scale_window, [16, 1])
            offsets = pl.tile.reshape(offset_window, [16, 1])
        return pl.tile.store(pl.tile.dequant(values, scales, offsets), [0, 0], out)

    @pl.jit
    def program(
        src: pl.Tensor[[16, 64], pl.INT8],
        scale: pl.Tensor[[32, 32], pl.FP32],
        offset: pl.Tensor[[32, 32], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
    ) -> pl.Tensor[[16, 64], pl.FP32]:
        return kernel(src, scale, offset, out)

    return program


def _make_vector_view_inputs() -> dict[str, torch.Tensor]:
    indices = torch.arange(32, dtype=torch.float32)
    scale = indices[:, None] * 100 + indices[None, :] + 1
    offset = indices[:, None] * 2 + indices[None, :]
    return {
        "src": torch.ones((16, 64), dtype=torch.int8),
        "scale": scale,
        "offset": offset,
        "out": torch.empty((16, 64), dtype=torch.float32),
    }


def _dequant_vector_view_cases():
    for drop_axis in (False, True):
        window = (slice(4, 20), slice(3, 4)) if drop_axis else (slice(3, 4), slice(4, 20))
        yield st.case(
            _dequant_vector_view_program(drop_axis),
            inputs=_make_vector_view_inputs,
            name=f"int8_vector_view_drop_axis_{drop_axis}",
            golden=lambda t, window=window: (t["src"].float() - t["offset"][window].reshape(16, 1))
            * t["scale"][window].reshape(16, 1),
            rtol=0,
            atol=0,
        )


@pl.jit.incore
def _dequant_loop_kernel(
    src: pl.Tensor[[16, 64], pl.INT8],
    scale: pl.Tensor[[32, 1], pl.FP32],
    offset: pl.Tensor[[16, 1], pl.FP32],
    out: pl.Out[pl.Tensor[[32, 64], pl.FP32]],
) -> pl.Tensor[[32, 64], pl.FP32]:
    values = pl.tile.load(src, [0, 0], [16, 64])
    initial = pl.tile.slice(pl.tile.load(scale, [0, 0], [32, 1]), [16, 1], [1, 0])
    offsets = pl.tile.load(offset, [0, 0], [16, 1])
    for step, (carried, out_iter) in pl.range(2, init_values=(initial, out)):
        result = pl.tile.dequant(values, carried, offsets)
        out_next = pl.tile.store(result, [step * 16, 0], out_iter)
        updated = pl.tile.adds(carried, 1.0)
        _, out_final = pl.yield_(updated, out_next)
    return out_final


@pl.jit
def _dequant_loop_program(
    src: pl.Tensor[[16, 64], pl.INT8],
    scale: pl.Tensor[[32, 1], pl.FP32],
    offset: pl.Tensor[[16, 1], pl.FP32],
    out: pl.Out[pl.Tensor[[32, 64], pl.FP32]],
) -> pl.Tensor[[32, 64], pl.FP32]:
    return _dequant_loop_kernel(src, scale, offset, out)


def _dequant_loop_case():
    return st.case(
        _dequant_loop_program,
        inputs={
            "src": st.ones((16, 64), torch.int8),
            "scale": st.ones((32, 1), torch.float32),
            "offset": st.zeros((16, 1), torch.float32),
            "out": st.empty((32, 64), torch.float32),
        },
        name="int8_loop_carried_coefficient",
        golden=lambda t: torch.cat((t["src"].float(), t["src"].float() * 2), dim=0),
        rtol=0,
        atol=0,
    )


def _make_tensor_dequant_inputs(torch_dtype: torch.dtype, rows: int) -> dict[str, torch.Tensor]:
    bounds = torch.iinfo(torch_dtype)
    codes = torch.tensor([bounds.min, -1, 0, 1, bounds.max], dtype=torch_dtype)
    row = torch.arange(rows, dtype=torch.float32).reshape(rows, 1)
    return {
        "src": codes[torch.arange(rows * 64) % codes.numel()].reshape(rows, 64),
        "scale": (row - 2.0) * 0.5,
        "offset": row + 1.5,
        "out": torch.empty((rows, 64), dtype=torch.float32),
    }


def _tensor_dequant_case(src_dtype, torch_dtype, rows):
    @pl.jit
    def program(
        src: pl.Tensor[[rows, 64], src_dtype],
        scale: pl.Tensor[[rows, 1], pl.FP32],
        offset: pl.Tensor[[rows, 1], pl.FP32],
        out: pl.Out[pl.Tensor[[rows, 64], pl.FP32]],
    ) -> pl.Tensor[[rows, 64], pl.FP32]:
        with pl.at(level=pl.Level.CORE_GROUP):
            out = pl.assemble(out, pl.dequant(src, scale, offset), [0, 0])
        return out

    return st.case(
        program,
        inputs=lambda td=torch_dtype, r=rows: _make_tensor_dequant_inputs(td, r),
        name=f"tensor_{src_dtype}_{rows}_rows",
        golden=lambda t: (t["src"].float() - t["offset"]) * t["scale"],
        rtol=0,
        atol=0,
    )


@pytest.mark.platforms("a2a3", "a2a3sim", "a5")
@st.cases(
    *_dequant_cases(),
    *_dequant_transpose_cases(),
    *_dequant_vector_view_cases(),
    _dequant_loop_case(),
    _tensor_dequant_case(pl.INT8, torch.int8, 1),
    _tensor_dequant_case(pl.INT16, torch.int16, 16),
)
def test_dequantization(case_run):
    case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--platform", "a5"])
