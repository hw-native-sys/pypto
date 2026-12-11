# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
Basic Fused Operations System Tests for PyPTO.

Exercises the @pl.jit kernels in examples.basics.scalar_ops,
examples.basics.activation, and examples.kernels.fused_linear.

Four fused operation patterns are demonstrated:
  1. fused_add_scale     — vector: c = (a + b) * 2.0
  2. fused_add_relu      — vector: c = relu(a + b)
  3. fused_matmul_bias   — cube + vector: c = matmul(a, b) + bias
  4. fused_linear_relu   — cube + vector: y = relu(matmul(x, w) + bias)

Verifies that fused kernels produce results matching PyTorch reference
implementations across three fusion patterns:
  - Vector-only fusion (add+scale, add+relu)
  - Cube+vector fusion (matmul+bias)
  - Full linear layer (matmul+bias+relu)
"""

import pytest
import torch
from examples.basics.activation import fused_add_relu
from examples.basics.scalar_ops import fused_add_scale
from examples.kernels.fused_linear import fused_linear_relu, fused_matmul_bias
from harness import st


def _add_scale_case():
    """Fused add and scale: c = (a + b) * 2.0."""
    p = fused_add_scale.param_names
    return st.case(
        fused_add_scale,
        inputs=[
            st.full((128, 128), 2.0, torch.float32),
            st.full((128, 128), 3.0, torch.float32),
            st.zeros((128, 128), torch.float32),
        ],
        name="fused_add_scale",
        golden=lambda t: (t[p[0]] + t[p[1]]) * 2.0,
    )


def _add_relu_case():
    """Fused add and relu: c = relu(a + b)."""
    p = fused_add_relu.param_names
    return st.case(
        fused_add_relu,
        inputs=[
            st.full((128, 128), 2.0, torch.float32),
            st.full((128, 128), 3.0, torch.float32),
            st.zeros((128, 128), torch.float32),
        ],
        name="fused_add_relu",
        golden=lambda t: torch.relu(t[p[0]] + t[p[1]]),
    )


def _matmul_bias_case():
    """Fused matmul and bias add: c = matmul(a, b) + bias."""
    p = fused_matmul_bias.param_names
    return st.case(
        fused_matmul_bias,
        inputs=[
            st.full((64, 64), 2.0, torch.float32),
            st.full((64, 64), 3.0, torch.float32),
            st.randn((64, 64), torch.float32, seed=0),
            st.zeros((64, 64), torch.float32),
        ],
        name="fused_matmul_bias",
        golden=lambda t: torch.matmul(t[p[0]], t[p[1]]) + t[p[2]],
        rtol=1e-3,
        atol=1e-3,
    )


def _linear_relu_case():
    """Fused linear layer with relu: y = relu(matmul(x, w) + bias)."""
    p = fused_linear_relu.param_names
    return st.case(
        fused_linear_relu,
        inputs=[
            st.full((64, 64), 2.0, torch.float32),
            st.full((64, 64), 3.0, torch.float32),
            st.randn((64, 64), torch.float32, seed=0),
            st.zeros((64, 64), torch.float32),
        ],
        name="fused_linear_relu",
        golden=lambda t: torch.relu(torch.matmul(t[p[0]], t[p[1]]) + t[p[2]]),
        rtol=1e-3,
        atol=1e-3,
    )


@st.cases(_add_scale_case(), _add_relu_case(), _matmul_bias_case(), _linear_relu_case())
def test_basic_fused_ops(case_run):
    """Each fused kernel matches its PyTorch reference."""
    case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
