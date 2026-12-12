# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
FFN Module System Tests for PyPTO.

Three FFN patterns are demonstrated (all on 64x64 tiles):
  1. FFN + GELU   — GELU(hidden @ gate_proj) @ down_proj
  2. FFN + SwiGLU — SwiGLU(hidden @ gate_proj, hidden @ up_proj) @ down_proj
  3. FFN + ReLU   — ReLU(hidden @ gate_proj) @ down_proj
"""

import pytest
import torch
from examples.models.ffn import ffn_gelu, ffn_relu, ffn_swiglu
from harness import st

SHAPE = (64, 64)
# Two chained matmuls in FP32 on 64x64 — looser than the 1e-5 an elementwise
# kernel gets, and unchanged from before the migration.
TOL = {"rtol": 3e-3, "atol": 3e-3}


def _seeded_randn_n(count: int) -> tuple[torch.Tensor, ...]:
    """Draw *count* ``SHAPE`` FP32 tensors sequentially from one seed-0 generator."""
    gen = torch.Generator().manual_seed(0)
    return tuple(torch.randn(SHAPE, dtype=torch.float32, generator=gen) for _ in range(count))


def _ungated_case(kernel, name, activation):
    """FFN whose gate projection feeds one activation: activation(hidden @ gate) @ down."""
    return st.case(
        kernel,
        inputs={
            "hidden_states": st.tensor(SHAPE, torch.float32),
            "gate_proj_weight": st.tensor(SHAPE, torch.float32),
            "down_proj_weight": st.tensor(SHAPE, torch.float32),
            ("hidden_states", "gate_proj_weight", "down_proj_weight"): lambda: _seeded_randn_n(3),
            "output": st.zeros(SHAPE, torch.float32),
        },
        name=name,
        golden=lambda t: activation(t["hidden_states"] @ t["gate_proj_weight"]) @ t["down_proj_weight"],
        **TOL,
    )


def _swiglu_case():
    """FFN + SwiGLU: (gate_out * sigmoid(gate_out) * up_out) @ down."""

    def golden(t):
        gate_out = t["hidden_states"] @ t["gate_proj_weight"]
        up_out = t["hidden_states"] @ t["up_proj_weight"]
        return (gate_out * torch.sigmoid(gate_out) * up_out) @ t["down_proj_weight"]

    return st.case(
        ffn_swiglu,
        inputs={
            "hidden_states": st.tensor(SHAPE, torch.float32),
            "gate_proj_weight": st.tensor(SHAPE, torch.float32),
            "up_proj_weight": st.tensor(SHAPE, torch.float32),
            "down_proj_weight": st.tensor(SHAPE, torch.float32),
            (
                "hidden_states",
                "gate_proj_weight",
                "up_proj_weight",
                "down_proj_weight",
            ): lambda: _seeded_randn_n(4),
            "output": st.zeros(SHAPE, torch.float32),
        },
        name="ffn_swiglu_64x64",
        golden=golden,
        **TOL,
    )


@st.cases(
    _ungated_case(ffn_gelu, "ffn_gelu_64x64", lambda h: h * torch.sigmoid(1.702 * h)),
    _swiglu_case(),
    _ungated_case(ffn_relu, "ffn_relu_64x64", torch.relu),
)
def test_ffn_activation(case_run):
    """Each FFN variant matches its torch reference."""
    case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
