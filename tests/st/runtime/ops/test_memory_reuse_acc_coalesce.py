# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise L0C allocation on the original 512x192x512 BF16 regression.

This workload used to overflow L0C when a peeled K loop copied its accumulator
to a second buffer. The explicit split-K unit test in test_memory_reuse.py
covers that coalescing contract. With automatic full-K tiling, PyPTO can now
keep two smaller output tiles live and overlap their stores with computation.
Both schedules must compile without an Acc-to-Acc move and match the FP32 reference.
"""

import pytest

torch = pytest.importorskip("torch")

import pypto.language as pl  # noqa: E402
from harness import st  # noqa: E402

M, N, K = 512, 512, 192


@pl.jit
def matmul_512x512x192_bf16(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    """Store the full FP32 result directly to global memory."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="mm_512x512x192_acc_coalesce"):
        c = pl.matmul(a, b, out_dtype=pl.FP32)
        out = pl.assemble(out, c, [0, 0])
    return out


def _acc_coalesce_case():
    """Compare to FP32 accumulation over the same BF16 inputs using Frobenius relative error."""
    return st.case(
        matmul_512x512x192_bf16,
        inputs={
            "a": st.randn((M, K), torch.bfloat16, seed=0),
            "b": st.randn((K, N), torch.bfloat16, seed=1),
            "out": st.zeros((M, N), torch.float32),
        },
        name="matmul_512x512x192_bf16_acc_coalesce",
        golden=lambda tensors: tensors["a"].float() @ tensors["b"].float(),
        compare=st.rel_err_under(2e-2),
    )


@pytest.mark.platforms("a2a3", "a2a3sim", "a5", "a5sim")
@st.cases(_acc_coalesce_case())
def test_512x512x192_bf16_compiles_and_runs(case_run):
    """Check accumulator allocation and numerical accuracy on both targets."""
    case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
