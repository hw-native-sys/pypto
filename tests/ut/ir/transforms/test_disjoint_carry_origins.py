# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A changing loop carry can form an invocation-local GM group only with two proved roots."""

import pypto.language as pl
import pytest
from pypto import ir, passes

pytestmark = pytest.mark.usefixtures("ascend_backend")


@pytest.mark.parametrize(
    ("initial", "backedge", "peer", "extra_call", "disjoint"),
    [
        ("seed", "filled", "other", False, True),
        ("seed", "filled", "seed", False, False),
        # The previous and current executions of one create are not different sites.
        ("seed", "filled", "fresh", False, False),
        ("seed", "filled", "pl.slice(fresh, [16], [0])", False, False),
        ("external", "filled", "other", False, False),
        ("seed", "external", "other", False, False),
        ("seed", "filled", "other", True, False),
    ],
)
def test_leaf_carry_origin(initial, backedge, peer, extra_call, disjoint):
    second_call = "again = self.kernel(carry, other, external)" if extra_call else ""
    program = pl.parse(f"""
import pypto.language as pl
@pl.program
class Loop:
    @pl.function(type=pl.FunctionType.InCore)
    def fill(self, dst: pl.Out[pl.Tensor[[16], pl.FP32]]) -> pl.Tensor[[16], pl.FP32]:
        return dst

    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self, item: pl.Tensor[[16], pl.FP32], peer: pl.Tensor[[16], pl.FP32], ext: pl.Tensor[[16], pl.FP32],
    ) -> pl.Tensor[[16], pl.FP32]:
        return peer

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, external: pl.Tensor[[16], pl.FP32]) -> pl.Tensor[[16], pl.FP32]:
        seed = pl.create_tensor([16], dtype=pl.FP32)
        for i, (carry,) in pl.range(0, 4, init_values=({initial},)):
            other = pl.create_tensor([16], dtype=pl.FP32)
            fresh = pl.create_tensor([16], dtype=pl.FP32)
            consumed = self.kernel(carry, {peer}, external)
            {second_call}
            filled = self.fill(fresh)
            (result,) = pl.yield_({backedge})
        return result
""")
    assert isinstance(program, ir.Program)
    annotated = passes.annotate_gm_origins()(program)
    kernel = annotated.get_function("kernel")
    assert kernel is not None
    groups = {k: v for k, v in kernel.attrs.items() if k.startswith("gm_origin.")}
    expected = {"gm_origin.1": 1, "gm_origin.2": 0}
    if disjoint:
        expected["gm_origin.0"] = 2
    assert groups == expected
