# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Numerical coverage for equal logical shapes with different physical row pitches."""

import pytest
import torch

from tests.view_stride_cases import make_dynamic_width_calls, make_stride_views


@pytest.mark.parametrize(
    ("first_packed", "second_packed"),
    [(True, False), (False, True), (True, True)],
    ids=["different_layouts-dense_first", "different_layouts-second_first", "matching_layouts-dense_first"],
)
def test_stride_views(test_config, first_packed, second_packed):
    backing = torch.arange(32 * 32768, dtype=torch.float32).reshape(32, 32768)
    dense = backing[:4, :].reshape(32, 4096) + 1
    strided = backing[:, :4096] + 1
    first, second = torch.full_like(dense, -1), torch.full_like(dense, -1)
    args = (backing, first, second)
    kernel = make_stride_views(first_packed, second_packed).compile(*args, config=test_config)
    kernel(*args, config=test_config)
    torch.testing.assert_close(first, dense if first_packed else strided, rtol=0, atol=0)
    torch.testing.assert_close(second, dense if second_packed else strided, rtol=0, atol=0)


@pytest.mark.parametrize("wide_first", [False, True], ids=["narrow_first", "wide_first"])
def test_dynamic_width_calls(test_config, wide_first):
    x = torch.arange(8 * 256, dtype=torch.float32).reshape(8, 256)
    y = torch.arange(8 * 320, dtype=torch.float32).reshape(8, 320) + 4096
    args = (x, y, torch.full_like(x, -1), torch.full_like(y, -1))
    kernel = make_dynamic_width_calls(wide_first).compile(*args, config=test_config)
    kernel(*args, config=test_config)
    torch.testing.assert_close(args[2], x, rtol=0, atol=0)
    torch.testing.assert_close(args[3], y, rtol=0, atol=0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
