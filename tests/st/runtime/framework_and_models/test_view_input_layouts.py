# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Numerical regressions for tensor views and dynamic packed input pitches."""

import pypto.language as pl
import pytest
import torch
from harness import st


@pl.jit.inline
def add_one(x: pl.Tensor, out: pl.Tensor):
    for r in pl.parallel(0, 32, 8):
        with pl.at(level=pl.Level.CORE_GROUP):
            for c in pl.range(0, 4096, 256):
                out = pl.assemble(out, pl.add(x[r : r + 8, c : c + 256], 1.0), [r, c])
    return out


@pl.jit
def stride_views(
    backing: pl.Tensor[[32, 32768], pl.FP32],
    dense_out: pl.Out[pl.Tensor[[32, 4096], pl.FP32]],
    strided_out: pl.Out[pl.Tensor[[32, 4096], pl.FP32]],
    reverse: pl.constexpr = False,
    same_layout: pl.constexpr = False,
):
    dense = pl.reshape(backing[:4, :], [32, 4096])
    if same_layout:
        second = pl.reshape(backing[:4, :], [32, 4096])
    else:
        second = backing[:, :4096]
    if reverse:
        strided_out = add_one(second, strided_out)
        dense_out = add_one(dense, dense_out)
    else:
        dense_out = add_one(dense, dense_out)
        strided_out = add_one(second, strided_out)
    return dense_out, strided_out


def _outlined_layout_case(reverse, same_layout):
    # The first rows match, but later rows select different elements under the
    # two pitches. These integers and their +1 results are exact in FP32.
    backing = torch.arange(32 * 32768, dtype=torch.float32).reshape(32, 32768)
    dense_out = torch.zeros((32, 4096), dtype=torch.float32)
    strided_out = torch.zeros_like(dense_out)
    order = "second_first" if reverse else "dense_first"
    layout = "matching_layouts" if same_layout else "different_layouts"

    def golden(tensors):
        dense = tensors["backing"][:4, :].reshape(32, 4096) + 1
        strided = tensors["backing"][:, :4096] + 1
        return {"dense_out": dense, "strided_out": dense if same_layout else strided}

    return pytest.param(
        st.case(
            stride_views,
            backing,
            dense_out,
            strided_out,
            inputs={"reverse": reverse, "same_layout": same_layout},
            name=f"view_inputs_{layout}_{order}",
            golden=golden,
            rtol=0,
            atol=0,
        ),
        id=f"{layout}-{order}",
    )


@st.cases(
    _outlined_layout_case(False, False),
    _outlined_layout_case(True, False),
    _outlined_layout_case(False, True),
)
def test_outlined_calls_execute_with_actual_input_layout(case_run):
    """Different layouts read their own rows in both orders; equal layouts deduplicate."""
    case_run.assert_passed()


_DYNAMIC_WIDTH = pl.dynamic("DYNAMIC_INPUT_WIDTH")


@pl.jit.incore
def copy_dynamic_width(
    x: pl.Tensor[[8, _DYNAMIC_WIDTH], pl.FP32],
    out: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
):
    value = pl.load(x, [1, 0], [1, 32])
    out = pl.store(value, [0, 0], out)
    return out


@pl.jit
def dynamic_width_calls(
    narrow: pl.Tensor[[8, 256], pl.FP32],
    wide: pl.Tensor[[8, 320], pl.FP32],
    narrow_out: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
    wide_out: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
    reverse: pl.constexpr = False,
):
    if reverse:
        wide_out = copy_dynamic_width(wide, wide_out)
        narrow_out = copy_dynamic_width(narrow, narrow_out)
    else:
        narrow_out = copy_dynamic_width(narrow, narrow_out)
        wide_out = copy_dynamic_width(wide, wide_out)
    return narrow_out, wide_out


def _dynamic_width_case(reverse):
    narrow = torch.arange(8 * 256, dtype=torch.float32).reshape(8, 256)
    wide = torch.arange(8 * 320, dtype=torch.float32).reshape(8, 320)
    narrow_out = torch.empty((1, 32), dtype=torch.float32)
    wide_out = torch.empty_like(narrow_out)
    order = "wide_first" if reverse else "narrow_first"

    def golden(tensors):
        # Every Out element is written. Row 1 starts at 256 or 320, so
        # swapping those input pitches changes the copied values.
        return {
            "narrow_out": tensors["narrow"][1:2, :32],
            "wide_out": tensors["wide"][1:2, :32],
        }

    return pytest.param(
        st.case(
            dynamic_width_calls,
            narrow,
            wide,
            narrow_out,
            wide_out,
            inputs={"reverse": reverse},
            name=f"view_inputs_packed_{order}",
            golden=golden,
            rtol=0,
            atol=0,
        ),
        id=order,
    )


@st.cases(_dynamic_width_case(False), _dynamic_width_case(True))
def test_packed_dynamic_dimensions_execute_with_each_call_pitch(case_run):
    """A shared dynamic-width kernel must recover each input's own row pitch."""
    case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
