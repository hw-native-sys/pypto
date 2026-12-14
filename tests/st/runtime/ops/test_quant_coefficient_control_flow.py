# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Numerical coverage of row scales carried through tensor control flow."""

import pypto.language as pl
import pytest
import torch
from harness import st


@pl.jit
def _quant_carried_column(
    src: pl.Tensor[[5, 64], pl.FP32],
    left: pl.Tensor[[5, 1], pl.FP32],
    right: pl.Tensor[[5, 1], pl.FP32],
    factor: pl.Tensor[[5, 1], pl.FP32],
    out: pl.Out[pl.Tensor[[5, 64], pl.INT8]],
    n: pl.Scalar[pl.INDEX],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        if n > 0:
            selected = pl.yield_(pl.mul(left, 2.0))
        else:
            selected = pl.yield_(right)
        for i, (carried,) in pl.range(n, init_values=(selected,)):
            for_result = pl.yield_(pl.mul(carried, right))
        for j, carried in pl.while_(init_values=(0, for_result)):
            pl.cond(j < n)
            _last, while_result = pl.yield_(j + 1, pl.mul(carried, factor))
        scale = pl.mul(while_result, factor)
        out = pl.assemble(out, pl.quant(src, scale), [0, 0])
    return out


def _cases():
    for n in (0, 2):

        def _inputs(n_val=n):
            src = (torch.arange(5 * 64, dtype=torch.float32).reshape(5, 64) % 11) - 5
            left = torch.tensor([[0.5], [-1.0], [1.0], [1.5], [2.0]])
            right = torch.tensor([[2.0], [1.0], [-2.0], [0.5], [0.25]])
            factor = torch.tensor([[0.5], [-1.0], [1.0], [2.0], [1.0]])
            return {
                "src": src,
                "left": left,
                "right": right,
                "factor": factor,
                "out": torch.empty_like(src, dtype=torch.int8),
                "n": n_val,
            }

        def _golden(t, n_val=n):
            selected = t["left"] * 2.0 if n_val else t["right"]
            return (
                (t["src"] * selected * t["right"].pow(n_val) * t["factor"].pow(n_val + 1))
                .round()
                .clamp(-128, 127)
                .to(torch.int8)
            )

        yield st.case(
            _quant_carried_column,
            inputs=_inputs,
            name=f"row_coefficient_loop_{n}_trips",
            golden=_golden,
            rtol=0,
            atol=0,
        )


@pytest.mark.platforms("a5")
@st.cases(*_cases())
def test_row_quant_coefficient_control_flow(case_run):
    case_run.assert_passed()


@pl.jit
def _quant_carried_window(
    src: pl.Tensor[[5, 64], pl.FP32],
    table: pl.Tensor[[8, 8], pl.FP32],
    fallback: pl.Tensor[[5, 1], pl.FP32],
    out: pl.Out[pl.Tensor[[5, 64], pl.INT8]],
    n: pl.Scalar[pl.INDEX],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        computed = pl.mul(table, 2.0)
        window = pl.slice(computed, [6, 4], [1, 2])
        column = pl.slice(window, [5, 1], [1, 1])
        if n > 0:
            selected = pl.yield_(column)
        else:
            selected = pl.yield_(fallback)
        for i, (carried,) in pl.range(n, init_values=(column,)):
            merged = pl.yield_(pl.mul(carried, selected))
        scale = pl.mul(merged, selected)
        out = pl.assemble(out, pl.quant(src, scale), [0, 0])
    return out


def _window_cases():
    for n in (0, 1):

        def _inputs(n_val=n):
            src = (torch.arange(5 * 64, dtype=torch.float32).reshape(5, 64) % 31) - 15
            table = ((torch.arange(64, dtype=torch.float32).reshape(8, 8) % 13) - 6) * 0.125
            fallback = torch.tensor([[2.0], [-1.0], [0.5], [1.0], [1.5]])
            return {
                "src": src,
                "table": table,
                "fallback": fallback,
                "out": torch.empty_like(src, dtype=torch.int8),
                "n": n_val,
            }

        def _golden(t, n_val=n):
            column = 2.0 * t["table"][2:7, 3:4]
            scale = column.pow(3) if n_val else column * t["fallback"]
            return (t["src"] * scale).round().clamp(-128, 127).to(torch.int8)

        yield st.case(
            _quant_carried_window,
            inputs=_inputs,
            name=f"computed_column_window_loop_{n}_trips",
            golden=_golden,
            rtol=0,
            atol=0,
        )


@pytest.mark.platforms("a5")
@st.cases(*_window_cases())
def test_quant_coefficient_nested_window_through_control_flow(case_run):
    case_run.assert_passed()
