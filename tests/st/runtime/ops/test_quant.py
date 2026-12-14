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
        # Row two has a different scale from row zero.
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
    summed: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        # Consecutive row scales in column one are eight floats apart in GM.
        scale = pl.slice(table, [16, 1], [0, 1])
        doubled = pl.mul(scale, 2.0)
        out = pl.assemble(out, pl.quant(src, doubled), [0, 0])
        summed = pl.assemble(summed, pl.add(src, scale), [0, 0])
    return out, summed


@pl.jit
def _quant_and_mul_padded_column(
    src: pl.Tensor[[5, 64], pl.FP32],
    table: pl.Tensor[[5, 8], pl.FP32],
    codes: pl.Out[pl.Tensor[[5, 64], pl.INT8]],
    product: pl.Out[pl.Tensor[[5, 64], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        scale = pl.slice(table, [5, 1], [0, 1])
        codes = pl.assemble(codes, pl.quant(src, scale), [0, 0])
        product = pl.assemble(product, pl.mul(src, scale), [0, 0])
    return codes, product


@pl.jit
def boxed_matmul_row_scale(
    lhs: pl.Tensor[[5, 32], pl.FP16],
    rhs: pl.Tensor[[32, 64], pl.FP16],
    values: pl.Tensor[[5, 64], pl.FP32],
    factor: pl.Tensor[[5, 1], pl.FP32],
    codes: pl.Out[pl.Tensor[[5, 64], pl.INT8]],
    ordinary: pl.Out[pl.Tensor[[5, 64], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        scores = pl.matmul(lhs, rhs, out_dtype=pl.FP32)
        peaks = pl.row_max(scores)
        scales = pl.mul(peaks, factor)
        codes = pl.assemble(codes, pl.quant(values, scales), [0, 0])
        ordinary = pl.assemble(ordinary, pl.mul(values, peaks), [0, 0])
    return codes, ordinary


def _boxed_matmul_row_scale_case():
    def _inputs():
        lhs = torch.zeros(5, 32, dtype=torch.float16)
        rows = torch.arange(5)
        lhs[rows, rows] = torch.tensor([1, 2, 3, 5, 7], dtype=torch.float16)
        rhs = ((torch.arange(32 * 64).reshape(32, 64) % 13) - 6).half() / 4
        values = (((torch.arange(5 * 64).reshape(5, 64) % 61) - 30) / 2).float()
        factor = torch.tensor([[0.5], [-0.25], [1.5], [1.0], [-2.0]])
        return {
            "lhs": lhs,
            "rhs": rhs,
            "values": values,
            "factor": factor,
            "codes": torch.empty_like(values, dtype=torch.int8),
            "ordinary": torch.empty_like(values),
        }

    def golden(t):
        peaks = (t["lhs"].float() @ t["rhs"].float()).amax(dim=1, keepdim=True)
        products = t["values"] * peaks
        return {
            "ordinary": products,
            "codes": (products * t["factor"]).round().clamp(-128, 127).to(torch.int8),
        }

    return st.case(
        boxed_matmul_row_scale,
        inputs=_inputs,
        name="five_valid_matmul_rows_feed_row_quant_and_mul",
        golden=golden,
        rtol=0,
        atol=0,
    )


@pl.jit
def _cast_and_reshape_column(
    values: pl.Tensor[[5, 64], pl.FP32],
    factor: pl.Tensor[[5, 1], pl.FP32],
    half: pl.Tensor[[5, 1], pl.FP16],
    codes: pl.Out[pl.Tensor[[5, 64], pl.INT8]],
    row: pl.Out[pl.Tensor[[1, 5], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        scale = pl.add(pl.cast(half, pl.FP32), factor)
        codes = pl.assemble(codes, pl.quant(values, scale), [0, 0])
        row = pl.assemble(row, pl.reshape(factor, [1, 5]), [0, 0])
    return codes, row


def _rank_reduced_scale_case(strided):
    batches, cols = (2, 8) if strided else (1, 1)
    batch, col = (1, 2) if strided else (0, 0)

    @pl.jit
    def kernel(
        values: pl.Tensor[[5, 64], pl.FP32],
        table: pl.Tensor[[batches, 5, cols], pl.FP32],
        factor: pl.Tensor[[5, 1], pl.FP32],
        out: pl.Out[pl.Tensor[[5, 64], pl.INT8]],
    ):
        with pl.at(level=pl.Level.CORE_GROUP):
            column = pl.slice(table, [1, 5, 1], [batch, 0, col], drop_dims=[0])
            storage = pl.tensor.create([5, 1], dtype=pl.FP32)
            initialized = pl.assemble(storage, column, [0, 0])
            scales = pl.mul(initialized, factor)
            out = pl.assemble(out, pl.quant(values, scales), [0, 0])
        return out

    def _inputs():
        values = ((torch.arange(5 * 64).reshape(5, 64) % 65) - 32).float() / 2
        table = (47 + torch.arange(batches * 5 * cols)).float().reshape(batches, 5, cols)
        table[batch, :, col] = torch.tensor([1.0, -0.5, 3.0, -2.0, 0.25])
        factors = torch.tensor([[0.5], [-4.0], [2.0], [1.5], [-8.0]])
        return {
            "values": values,
            "table": table,
            "factor": factors,
            "out": torch.empty_like(values, dtype=torch.int8),
        }

    def golden(t):
        scales = t["table"][batch, :, col : col + 1] * t["factor"]
        return (t["values"] * scales).round().clamp(-128, 127).to(torch.int8)

    return st.case(
        kernel,
        inputs=_inputs,
        name="strided_gm_coefficients_drop_dims" if strided else "dense_gm_coefficients_drop_dims",
        golden=golden,
        rtol=0,
        atol=0,
    )


@pl.jit
def _quant_with_singleton_arithmetic(
    src: pl.Tensor[[1, 64], pl.FP32],
    input_scale: pl.Tensor[[1, 1], pl.FP16],
    table: pl.Tensor[[1, 8], pl.FP32],
    codes: pl.Out[pl.Tensor[[1, 64], pl.INT8]],
    returned_scale: pl.Out[pl.Tensor[[1, 1], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        value = pl.cast(input_scale, pl.FP32)
        selected = pl.slice(table, [1, 1], [0, 3])
        scale = pl.add(pl.mul(value, 2.0), selected)
        codes = pl.assemble(codes, pl.quant(src, scale), [0, 0])
        returned_scale = pl.assemble(returned_scale, scale, [0, 0])
    return codes, returned_scale


def _quant_with_pointwise_scale(mode):
    @pl.jit
    def kernel(
        src: pl.Tensor[[5, 64], pl.FP32],
        table: pl.Tensor[[5, 8], pl.FP32],
        factor: pl.Tensor[[5, 1], pl.FP32],
        codes: pl.Out[pl.Tensor[[5, 64], pl.INT8]],
        ordinary: pl.Out[pl.Tensor[[5, 1], pl.FP32]],
    ):
        with pl.at(level=pl.Level.CORE_GROUP):
            if mode == "onchip":
                raw = pl.slice(pl.mul(table, 2.0), [5, 1], [0, 1])
            elif mode == "nested":
                window = pl.slice(pl.mul(table, 2.0), [5, 4], [0, 1])
                raw = pl.slice(window, [5, 1], [0, 1])
            else:
                raw = pl.slice(table, [5, 1], [0, 1])
            if mode == "full":
                second = pl.full([5, 1], dtype=pl.FP32, value=2.0)
            elif mode == "reduction":
                second = pl.row_max(src)
            else:
                second = factor
            if mode == "lhs":
                combined = pl.mul(second, raw)
            else:
                combined = pl.mul(raw, second)
            if mode == "side":
                codes = pl.assemble(codes, pl.quant(src, raw), [0, 0])
                ordinary = pl.assemble(ordinary, combined, [0, 0])
            else:
                codes = pl.assemble(codes, pl.quant(src, combined), [0, 0])
                ordinary = pl.assemble(ordinary, pl.mul(second, 3.0), [0, 0])
        return codes, ordinary

    return kernel


@pl.jit
def _computed_row_coefficients(
    src: pl.Tensor[[16, 64], pl.FP32],
    padded: pl.Tensor[[16, 8], pl.FP32],
    out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        # The slice must read the doubled values from the computed tile.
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


def _returned_coefficient(rows, strided):
    padded_rows = ((rows + 7) // 8) * 8

    @pl.jit.incore
    def kernel(
        src: pl.Tensor[[rows, 64], pl.FP32],
        table: pl.Tensor[[rows, 8], pl.FP32],
        codes_out: pl.Out[pl.Tensor[[rows, 64], pl.INT8]],
        scale_out: pl.Out[pl.Tensor[[rows, 1], pl.FP32]],
    ) -> tuple[pl.Tensor[[rows, 64], pl.INT8], pl.Tensor[[rows, 1], pl.FP32]]:
        if strided:
            scale = pl.slice(pl.mul(table, 2.0), [rows, 1], [0, 1])
        else:
            scale = pl.full([rows, 1], dtype=pl.FP32, value=3.0)
        codes = pl.assemble(codes_out, pl.quant(src, scale), [0, 0])
        scale = pl.assemble(scale_out, scale, [0, 0])
        return codes, scale

    @pl.jit
    def program(
        src: pl.Tensor[[rows, 64], pl.FP32],
        table: pl.Tensor[[rows, 8], pl.FP32],
        out: pl.Out[pl.Tensor[[rows, 64], pl.INT8]],
        coefficient: pl.Out[pl.Tensor[[rows, 1], pl.FP32]],
    ):
        codes = pl.create_tensor([rows, 64], dtype=pl.INT8)
        scale = pl.create_tensor([rows, 1], dtype=pl.FP32)
        codes, scale = kernel(src, table, codes, scale)
        with pl.at(level=pl.Level.CORE_GROUP):
            values = pl.tile.load(codes, [0, 0], [rows, 64])
            column = pl.tile.load(scale, [0, 0], [padded_rows, 1], valid_shape=[rows, 1])
            out = pl.tile.store(values, [0, 0], out)
            coefficient = pl.tile.store(column, [0, 0], coefficient)
        return out, coefficient

    return program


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


def _make_base_quant_tensors():
    # Exact half-integers exercise ties-to-even. Large magnitudes cover both
    # clamps, and varying the row coefficients checks the broadcast direction.
    values = torch.tensor([-640.0, -130.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 127.5, 253.5, 640.0])
    src = values[torch.arange(16 * 64) % values.numel()].reshape(16, 64)
    scale = torch.tensor([1.0, 0.5, 2.0])[torch.arange(16) % 3].reshape(16, 1)
    offset = torch.tensor([0.0, -7.0, 11.5])[torch.arange(16) % 3].reshape(16, 1)
    padded = torch.full((16, 8), 17.0)
    # Distinct adjacent columns expose a dropped column offset in either kernel.
    padded[:, :1] = scale * 0.5
    padded[:, 1:2] = scale
    padded3 = padded.clone()
    padded3[:, 2:3] = -0.75 * scale
    return src, scale, offset, padded, padded3


def _quant_cases():
    yield st.case(
        _quant_sym,
        inputs=lambda: {
            "src": _make_base_quant_tensors()[0],
            "scale": _make_base_quant_tensors()[1],
            "out": torch.empty((16, 64), dtype=torch.int8),
        },
        name="int8_symmetric",
        golden=lambda t: (t["src"] * t["scale"]).round().clamp(-128, 127).to(torch.int8),
        rtol=0,
        atol=0,
    )
    yield st.case(
        _quant_asym,
        inputs=lambda: dict(
            zip(
                ("src", "scale", "offset", "out"),
                (*_make_base_quant_tensors()[:3], torch.empty((16, 64), dtype=torch.uint8)),
                strict=True,
            )
        ),
        name="uint8_asymmetric",
        golden=lambda t: (t["src"] * t["scale"] + t["offset"]).round().clamp(0, 255).to(torch.uint8),
        rtol=0,
        atol=0,
    )

    yield st.case(
        _tensor_quant_dequant,
        inputs=lambda: dict(
            zip(
                ("src", "scale", "offset", "out"),
                (*_make_base_quant_tensors()[:3], torch.empty((16, 64), dtype=torch.float32)),
                strict=True,
            )
        ),
        name="tensor_quant_dequant",
        golden=lambda t: ((t["src"] * t["scale"]).round().clamp(-128, 127) - t["offset"]) * t["scale"],
        rtol=0,
        atol=0,
    )
    yield st.case(
        _returned_coefficient(5, False),
        inputs=lambda: {
            "src": _make_base_quant_tensors()[0][:5].clone(),
            "table": torch.zeros(5, 8),
            "out": torch.empty((5, 64), dtype=torch.int8),
            "coefficient": torch.empty((5, 1), dtype=torch.float32),
        },
        name="returned_coefficient",
        golden=lambda t: {
            "out": (t["src"] * 3.0).round().clamp(-128, 127).to(torch.int8),
            "coefficient": torch.full_like(t["coefficient"], 3.0),
        },
        rtol=0,
        atol=0,
    )

    yield st.case(
        _quant_with_singleton_arithmetic,
        inputs=lambda: {
            "src": _make_base_quant_tensors()[0][:1].clone(),
            "input_scale": torch.tensor([[0.5]], dtype=torch.float16),
            "table": torch.tensor([[7.0, 8.0, 9.0, 0.25, 11.0, 12.0, 13.0, 14.0]]),
            "codes": torch.empty((1, 64), dtype=torch.int8),
            "returned_scale": torch.empty((1, 1), dtype=torch.float32),
        },
        name="singleton_coefficient_arithmetic",
        golden=lambda t: {
            "codes": (t["src"] * 1.25).round().clamp(-128, 127).to(torch.int8),
            "returned_scale": torch.full_like(t["returned_scale"], 1.25),
        },
        rtol=0,
        atol=0,
    )
    yield st.case(
        _single_row_tensor_quant_dequant,
        inputs=lambda: {
            "src": _make_base_quant_tensors()[0][:1].clone(),
            "scale": torch.tensor([[0.5]]),
            "offset": torch.tensor([[-3.0]]),
            "out": torch.empty((1, 64), dtype=torch.float32),
        },
        name="tensor_quant_dequant_single_row",
        golden=lambda t: ((t["src"] * t["scale"]).round().clamp(-128, 127) - t["offset"]) * t["scale"],
        rtol=0,
        atol=0,
    )
    yield st.case(
        _single_coefficient_window,
        inputs=lambda: {
            "src": _make_base_quant_tensors()[0][:1].clone(),
            "table": _make_base_quant_tensors()[1],
            "out": torch.empty((1, 64), dtype=torch.float32),
        },
        name="single_coefficient_window",
        golden=lambda t: ((t["src"] * t["table"][2, 0]).round().clamp(-128, 127) - 7.0) * t["table"][2, 0],
        rtol=0,
        atol=0,
    )
    yield st.case(
        _returned_coefficient(16, True),
        inputs=lambda: {
            "src": _make_base_quant_tensors()[0],
            "table": _make_base_quant_tensors()[3],
            "out": torch.empty((16, 64), dtype=torch.int8),
            "coefficient": torch.empty((16, 1), dtype=torch.float32),
        },
        name="returned_strided_coefficient",
        golden=lambda t: {
            "out": (t["src"] * (2.0 * t["table"][:, 1:2])).round().clamp(-128, 127).to(torch.int8),
            "coefficient": 2.0 * t["table"][:, 1:2],
        },
        rtol=0,
        atol=0,
    )
    yield st.case(
        _quant_strided_gm_column,
        inputs=lambda: {
            "src": _make_base_quant_tensors()[0],
            "table": _make_base_quant_tensors()[3],
            "out": torch.empty((16, 64), dtype=torch.int8),
            "summed": torch.empty((16, 64), dtype=torch.float32),
        },
        name="quant_strided_gm_column",
        golden=lambda t: {
            "out": (t["src"] * (2.0 * t["table"][:, 1:2])).round().clamp(-128, 127).to(torch.int8),
            "summed": t["src"] + t["table"][:, 1:2],
        },
        rtol=0,
        atol=0,
    )
    yield st.case(
        _quant_and_mul_padded_column,
        inputs=lambda: {
            "src": _make_base_quant_tensors()[0][:5].clone(),
            "table": _make_base_quant_tensors()[3][:5].clone(),
            "codes": torch.empty((5, 64), dtype=torch.int8),
            "product": torch.empty((5, 64), dtype=torch.float32),
        },
        name="quant_and_mul_padded_column",
        golden=lambda t: {
            "codes": (t["src"] * t["table"][:, 1:2]).round().clamp(-128, 127).to(torch.int8),
            "product": t["src"] * t["table"][:, 1:2],
        },
        rtol=0,
        atol=0,
    )
    yield _boxed_matmul_row_scale_case()
    yield _rank_reduced_scale_case(False)
    yield _rank_reduced_scale_case(True)
    yield st.case(
        _cast_and_reshape_column,
        inputs=lambda: {
            "values": _make_base_quant_tensors()[0][:5].clone(),
            "factor": _make_base_quant_tensors()[1][:5].clone(),
            "half": torch.tensor([[1.0], [-0.5], [0.25], [-2.0], [0.5]], dtype=torch.float16),
            "codes": torch.empty((5, 64), dtype=torch.int8),
            "row": torch.empty((1, 5)),
        },
        name="cast_and_reshape_shared_column",
        golden=lambda t: {
            "codes": (t["values"] * (t["half"].float() + t["factor"]))
            .round()
            .clamp(-128, 127)
            .to(torch.int8),
            "row": t["factor"].reshape(1, 5),
        },
        rtol=0,
        atol=0,
    )
    for mode in ("lhs", "rhs", "side", "full", "reduction", "onchip", "nested"):

        def pointwise_golden(t, mode=mode):
            raw = t["table"][:, 1:2]
            if mode == "onchip":
                raw = 2.0 * raw
            elif mode == "nested":
                raw = 2.0 * t["table"][:, 2:3]
            if mode == "full":
                second = torch.full_like(raw, 2.0)
            elif mode == "reduction":
                second = t["src"].amax(dim=1, keepdim=True)
            else:
                second = t["factor"]
            combined = raw * second
            codes = (t["src"] * (raw if mode == "side" else combined)).round().clamp(-128, 127).to(torch.int8)
            return {"codes": codes, "ordinary": combined if mode == "side" else 3.0 * second}

        yield st.case(
            _quant_with_pointwise_scale(mode),
            inputs=lambda: {
                "src": _make_base_quant_tensors()[0][:5].clone(),
                "table": _make_base_quant_tensors()[4][:5].clone(),
                "factor": torch.tensor([[0.5], [-1.0], [2.0], [0.25], [1.0]]),
                "codes": torch.empty((5, 64), dtype=torch.int8),
                "ordinary": torch.empty((5, 1)),
            },
            name=f"quant_with_pointwise_scale_{mode}",
            golden=pointwise_golden,
            rtol=0,
            atol=0,
        )
    yield st.case(
        _computed_row_coefficients,
        inputs=lambda: {
            "src": _make_base_quant_tensors()[0],
            "padded": _make_base_quant_tensors()[4],
            "out": torch.empty((16, 64), dtype=torch.float32),
        },
        name="quant_dequant_computed_row_coefficients",
        golden=lambda t: ((t["src"] * (2.0 * t["padded"][:, :1])).round().clamp(-128, 127) - 7.0)
        * (2.0 * t["padded"][:, :1]),
        rtol=0,
        atol=0,
    )

    # Each row has a different, power-of-two maximum and an exact quantization scale.
    yield st.case(
        _dynamic_asymmetric_quant,
        inputs=lambda: {
            "src": torch.linspace(-1.0, 1.0, 64).repeat(16, 1)
            * (2.0 ** (torch.arange(16) % 5)).reshape(16, 1),
            "out": torch.empty((16, 64), dtype=torch.uint8),
        },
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
        inputs=lambda: {
            "src": _make_base_quant_tensors()[0],
            "scale": _make_base_quant_tensors()[1],
            "out": torch.full((16, 64), _TAIL_SENTINEL, dtype=torch.int8),
        },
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
