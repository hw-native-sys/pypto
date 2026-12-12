# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
Activation Function System Tests for PyPTO.

Four activation patterns are demonstrated, all on 32x128 input:
  1. SiLU   — x * sigmoid(x)
  2. GELU   — x * sigmoid(1.702 * x)
  3. SwiGLU — gate * sigmoid(gate) * up
  4. GeGLU  — gate * sigmoid(1.702 * gate) * up
"""

import pytest
import torch
from examples.basics.activation import geglu, gelu, silu, swiglu
from harness import st

SHAPE = (32, 128)


def _seeded_gate_up() -> tuple[torch.Tensor, torch.Tensor]:
    """Draw ``gate`` then ``up`` sequentially from a single seed-0 generator."""
    gen = torch.Generator().manual_seed(0)
    return (
        torch.randn(SHAPE, dtype=torch.float32, generator=gen),
        torch.randn(SHAPE, dtype=torch.float32, generator=gen),
    )


def _unary_case(kernel, name, golden_of_x):
    """A one-input activation: output = f(x)."""
    return st.case(
        kernel,
        inputs={
            "x": st.randn(SHAPE, torch.float32, seed=0),
            "output": st.zeros(SHAPE, torch.float32),
        },
        name=name,
        golden=lambda t: golden_of_x(t["x"]),
    )


def _gated_case(kernel, name, golden_of_gate_up):
    """A gated activation: output = f(gate, up)."""
    return st.case(
        kernel,
        inputs={
            "gate": st.tensor(SHAPE, torch.float32),
            "up": st.tensor(SHAPE, torch.float32),
            ("gate", "up"): _seeded_gate_up,
            "output": st.zeros(SHAPE, torch.float32),
        },
        name=name,
        golden=lambda t: golden_of_gate_up(t["gate"], t["up"]),
    )


@st.cases(
    _unary_case(silu, "silu", lambda x: x * torch.sigmoid(x)),
    _unary_case(gelu, "gelu", lambda x: x * torch.sigmoid(1.702 * x)),
    _gated_case(swiglu, "swiglu", lambda gate, up: gate * torch.sigmoid(gate) * up),
    _gated_case(geglu, "geglu", lambda gate, up: gate * torch.sigmoid(1.702 * gate) * up),
)
def test_activation(case_run):
    """Each activation kernel matches its torch reference."""
    case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
