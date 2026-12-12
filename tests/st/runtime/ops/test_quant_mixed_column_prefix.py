# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A5 coverage of normal Vec slices consumed alongside tensor quantization."""

import pypto.language as pl
import pytest
import torch
from harness import st


@pl.jit
def _ordinary_prefix(
    table: pl.Tensor[[8, 1], pl.FP32],
    factor: pl.Tensor[[5, 1], pl.FP32],
    data: pl.Tensor[[8, 64], pl.FP32],
    coeff: pl.Tensor[[8, 1], pl.FP32],
    result: pl.InOut[pl.Tensor[[8, 1], pl.FP32]],
    direct: pl.InOut[pl.Tensor[[8, 1], pl.FP32]],
    codes: pl.Out[pl.Tensor[[8, 64], pl.INT8]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        parent = pl.mul(table, 1.5)
        prefix = pl.slice(parent, [5, 1], [0, 0])
        bias = pl.full([5, 1], dtype=pl.FP32, value=2.0)
        scaled = pl.mul(pl.mul(prefix, factor), bias)
        result = pl.assemble(result, scaled, [0, 0])
        direct = pl.assemble(direct, prefix, [0, 0])
        codes = pl.assemble(codes, pl.quant(data, coeff), [0, 0])
    return result, direct, codes


def _case():
    def _inputs():
        table = torch.tensor([[3], [-2], [5], [7], [-3], [31], [41], [53]], dtype=torch.float32)
        factor = torch.tensor([[2.0], [0.5], [-1.5], [3.0], [0.25]])
        data = (torch.arange(8 * 64).reshape(8, 64).float() % 17) - 8
        coeff = torch.tensor([1.0, 0.5, 0.25, -1.5, 2.0, -2.0, 4.0, 1.5]).reshape(8, 1)
        sentinel = torch.arange(8, dtype=torch.float32).reshape(8, 1) - 701
        return {
            "table": table,
            "factor": factor,
            "data": data,
            "coeff": coeff,
            "result": sentinel.clone(),
            "direct": sentinel.clone(),
            "codes": torch.empty_like(data, dtype=torch.int8),
        }

    def golden(t):
        sentinel = torch.arange(8, dtype=torch.float32).reshape(8, 1) - 701
        prefix = 1.5 * t["table"][:5]
        result = sentinel.clone()
        direct = sentinel.clone()
        result[:5] = 2.0 * (prefix * t["factor"])
        direct[:5] = prefix
        codes = (t["data"] * t["coeff"]).round().clamp(-128, 127).to(torch.int8)
        return {"result": result, "direct": direct, "codes": codes}

    return st.case(
        _ordinary_prefix,
        inputs=_inputs,
        name="ordinary_padded_vec_prefix_and_row_quant",
        golden=golden,
        rtol=0,
        atol=0,
    )


@pytest.mark.platforms("a5")
@st.cases(_case())
def test_ordinary_column_prefix_preserves_valid_rows(case_run):
    case_run.assert_passed()
