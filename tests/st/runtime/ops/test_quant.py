# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise A5 symmetric INT8 and asymmetric UINT8 quantization."""

import pypto.language as pl
import pytest
import torch
from harness import st


@pl.jit.incore
def _quant_sym_kernel(
    src: pl.Tensor[[16, 64], pl.FP32],
    scale: pl.Tensor[[16, 1], pl.FP32],
    out: pl.Out[pl.Tensor[[16, 64], pl.INT8]],
) -> pl.Tensor[[16, 64], pl.INT8]:
    values = pl.tile.load(src, [0, 0], [16, 64])
    scales = pl.tile.load(scale, [0, 0], [16, 1])
    return pl.tile.store(pl.tile.quant(values, scales), [0, 0], out)


@pl.jit.incore
def _quant_asym_kernel(
    src: pl.Tensor[[16, 64], pl.FP32],
    scale: pl.Tensor[[16, 1], pl.FP32],
    offset: pl.Tensor[[16, 1], pl.FP32],
    out: pl.Out[pl.Tensor[[16, 64], pl.UINT8]],
) -> pl.Tensor[[16, 64], pl.UINT8]:
    values = pl.tile.load(src, [0, 0], [16, 64])
    scales = pl.tile.load(scale, [0, 0], [16, 1])
    offsets = pl.tile.load(offset, [0, 0], [16, 1])
    return pl.tile.store(pl.tile.quant(values, scales, offsets), [0, 0], out)


@pl.jit
def _quant_sym(
    src: pl.Tensor[[16, 64], pl.FP32],
    scale: pl.Tensor[[16, 1], pl.FP32],
    out: pl.Out[pl.Tensor[[16, 64], pl.INT8]],
):
    return _quant_sym_kernel(src, scale, out)


@pl.jit
def _quant_asym(
    src: pl.Tensor[[16, 64], pl.FP32],
    scale: pl.Tensor[[16, 1], pl.FP32],
    offset: pl.Tensor[[16, 1], pl.FP32],
    out: pl.Out[pl.Tensor[[16, 64], pl.UINT8]],
):
    return _quant_asym_kernel(src, scale, offset, out)


@pl.jit
def _tensor_quant_dequant(
    src: pl.Tensor[[16, 64], pl.FP32],
    scale: pl.Tensor[[16, 1], pl.FP32],
    offset: pl.Tensor[[16, 1], pl.FP32],
    out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        quantized = pl.quant(src, scale)
        restored = pl.dequant(quantized, scale, offset)
        out = pl.assemble(out, restored, [0, 0])
    return out


@pl.jit
def _single_row_tensor_quant_dequant(
    src: pl.Tensor[[1, 64], pl.FP32],
    scale: pl.Tensor[[1, 1], pl.FP32],
    offset: pl.Tensor[[1, 1], pl.FP32],
    out: pl.Out[pl.Tensor[[1, 64], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        quantized = pl.quant(src, scale)
        out = pl.assemble(out, pl.dequant(quantized, scale, offset), [0, 0])
    return out


@pl.jit
def _single_coefficient_window(
    src: pl.Tensor[[1, 64], pl.FP32],
    table: pl.Tensor[[16, 1], pl.FP32],
    out: pl.Out[pl.Tensor[[1, 64], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        scale = pl.slice(table, [1, 1], [2, 0])
        offset = pl.fillpad(pl.full([1, 1], dtype=pl.FP32, value=7.0), pad_value=pl.PadValue.zero)
        quantized = pl.quant(src, scale)
        out = pl.assemble(out, pl.dequant(quantized, scale, offset), [0, 0])
    return out


@pl.jit
def _quant_strided_gm_column(
    src: pl.Tensor[[16, 64], pl.FP32],
    table: pl.Tensor[[16, 8], pl.FP32],
    out: pl.Out[pl.Tensor[[16, 64], pl.INT8]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        scale = pl.slice(table, [16, 1], [0, 1])
        out = pl.assemble(out, pl.quant(src, scale), [0, 0])
    return out


@pl.jit
def _computed_row_coefficients(
    src: pl.Tensor[[16, 64], pl.FP32],
    padded: pl.Tensor[[16, 8], pl.FP32],
    out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        computed = pl.mul(padded, 2.0)
        scales = pl.slice(computed, [16, 1], [0, 0])
        offsets = pl.fillpad(pl.full([16, 1], dtype=pl.FP32, value=7.0), pad_value=pl.PadValue.zero)
        quantized = pl.quant(src, scales)
        out = pl.assemble(out, pl.dequant(quantized, scales, offsets), [0, 0])
    return out


@pl.jit
def _dynamic_asymmetric_quant(
    src: pl.Tensor[[16, 64], pl.FP32],
    out: pl.Out[pl.Tensor[[16, 64], pl.UINT8]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        peaks = pl.row_max(pl.abs(src))
        scales = pl.div(pl.full([16, 1], dtype=pl.FP32, value=64.0), peaks)
        offsets = pl.full([16, 1], dtype=pl.FP32, value=128.0)
        out = pl.assemble(out, pl.quant(src, scales, offsets), [0, 0])
    return out


_TAIL_COLUMNS = 47
_TAIL_SENTINEL = 77


@pl.jit
def _quant_sym_padded_tail(
    src: pl.Tensor[[16, 64], pl.FP32],
    scale: pl.Tensor[[16, 1], pl.FP32],
    out: pl.InOut[pl.Tensor[[16, 64], pl.INT8]],
) -> pl.Tensor[[16, 64], pl.INT8]:
    with pl.at(level=pl.Level.CORE_GROUP):
        values = pl.tile.load(src, [0, 0], [16, 64], valid_shape=[16, _TAIL_COLUMNS])
        scales = pl.tile.load(scale, [0, 0], [16, 1])
        quantized = pl.tile.quant(values, scales)
        out = pl.tile.store(quantized, [0, 0], out)
    return out


def _padded_tail_golden(tensors):
    result = torch.full_like(tensors["out"], _TAIL_SENTINEL)
    valid = tensors["src"][:, :_TAIL_COLUMNS] * tensors["scale"]
    result[:, :_TAIL_COLUMNS] = valid.round().clamp(-128, 127).to(torch.int8)
    return result


def _quant_cases():
    # Exact half-integers exercise ties-to-even. Large magnitudes cover both
    # clamps, and varying the row coefficients checks the broadcast direction.
    values = torch.tensor([-640.0, -130.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 127.5, 253.5, 640.0])
    src = values[torch.arange(16 * 64) % values.numel()].reshape(16, 64)
    scale = torch.tensor([1.0, 0.5, 2.0])[torch.arange(16) % 3].reshape(16, 1)
    offset = torch.tensor([0.0, -7.0, 11.5])[torch.arange(16) % 3].reshape(16, 1)
    yield st.case(
        _quant_sym,
        src,
        scale,
        torch.empty_like(src, dtype=torch.int8),
        name="int8_symmetric",
        golden=lambda t: (t["src"] * t["scale"]).round().clamp(-128, 127).to(torch.int8),
        rtol=0,
        atol=0,
    )
    yield st.case(
        _quant_asym,
        src,
        scale,
        offset,
        torch.empty_like(src, dtype=torch.uint8),
        name="uint8_asymmetric",
        golden=lambda t: (t["src"] * t["scale"] + t["offset"]).round().clamp(0, 255).to(torch.uint8),
        rtol=0,
        atol=0,
    )

    yield st.case(
        _tensor_quant_dequant,
        src,
        scale,
        offset,
        torch.empty_like(src),
        name="tensor_quant_dequant",
        golden=lambda t: ((t["src"] * t["scale"]).round().clamp(-128, 127) - t["offset"]) * t["scale"],
        rtol=0,
        atol=0,
    )

    yield st.case(
        _single_row_tensor_quant_dequant,
        src[:1].clone(),
        torch.tensor([[0.5]]),
        torch.tensor([[-3.0]]),
        torch.empty_like(src[:1]),
        name="tensor_quant_dequant_single_row",
        golden=lambda t: ((t["src"] * t["scale"]).round().clamp(-128, 127) - t["offset"]) * t["scale"],
        rtol=0,
        atol=0,
    )
    yield st.case(
        _single_coefficient_window,
        src[:1].clone(),
        scale,
        torch.empty_like(src[:1]),
        name="single_coefficient_window",
        golden=lambda t: ((t["src"] * t["table"][2, 0]).round().clamp(-128, 127) - 7.0) * t["table"][2, 0],
        rtol=0,
        atol=0,
    )
    padded = torch.full((16, 8), 17.0)
    padded[:, :1] = scale * 0.5
    padded[:, 1:2] = scale
    yield st.case(
        _quant_strided_gm_column,
        src,
        padded,
        torch.empty_like(src, dtype=torch.int8),
        name="quant_strided_gm_column",
        golden=lambda t: (t["src"] * t["table"][:, 1:2]).round().clamp(-128, 127).to(torch.int8),
        rtol=0,
        atol=0,
    )
    yield st.case(
        _computed_row_coefficients,
        src,
        padded,
        torch.empty_like(src),
        name="quant_dequant_computed_row_coefficients",
        golden=lambda t: ((t["src"] * (2.0 * t["padded"][:, :1])).round().clamp(-128, 127) - 7.0)
        * (2.0 * t["padded"][:, :1]),
        rtol=0,
        atol=0,
    )

    # Each row has a different, power-of-two maximum and an exact quantization scale.
    dynamic_src = torch.linspace(-1.0, 1.0, 64).repeat(16, 1) * (2.0 ** (torch.arange(16) % 5)).reshape(16, 1)
    yield st.case(
        _dynamic_asymmetric_quant,
        dynamic_src,
        torch.empty_like(dynamic_src, dtype=torch.uint8),
        name="dynamic_asymmetric_quant",
        golden=lambda t: (t["src"] * (64.0 / t["src"].abs().amax(dim=1, keepdim=True)) + 128.0)
        .round()
        .clamp(0, 255)
        .to(torch.uint8),
        rtol=0,
        atol=0,
    )

    yield st.case(
        _quant_sym_padded_tail,
        src,
        scale,
        torch.full_like(src, _TAIL_SENTINEL, dtype=torch.int8),
        name="int8_symmetric_padded_tail",
        golden=_padded_tail_golden,
        rtol=0,
        atol=0,
    )


@pytest.mark.platforms("a5")
@st.cases(*_quant_cases())
def test_quant(case_run):
    case_run.assert_passed()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
