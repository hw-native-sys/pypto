# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Logical coefficient columns crossing tensor control-flow boundaries."""

import pypto.language as pl
import pytest
from pypto import backend, codegen
from pypto.ir.pass_manager import OptimizationStrategy, PassManager


@pytest.mark.parametrize("control", ["if", "for", "while"])
def test_row_coefficient_merge_uses_compatible_storage(control):
    bodies = {
        "if": """        if n > 0:
            value = pl.mul(left, 2.0)
            merged = pl.yield_(value)
        else:
            merged = pl.yield_(right)""",
        "for": """        for i, (carried,) in pl.range(n, init_values=(left,)):
            value = pl.mul(carried, right)
            merged = pl.yield_(value)""",
        "while": """        for i, carried in pl.while_(init_values=(0, left)):
            pl.cond(i < n)
            value = pl.mul(carried, right)
            _last, merged = pl.yield_(i + 1, value)""",
    }
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, src: pl.Tensor[[5, 64], pl.FP32],
               left: pl.Tensor[[5, 1], pl.FP32], right: pl.Tensor[[5, 1], pl.FP32],
               factor: pl.Tensor[[5, 1], pl.FP32], n: pl.Scalar[pl.INDEX],
               out: pl.Out[pl.Tensor[[5, 64], pl.INT8]]) -> pl.Tensor[[5, 64], pl.INT8]:
{bodies[control]}
        scale = pl.mul(merged, factor)
        return pl.assemble(out, pl.quant(src, scale), [0, 0])
""")
    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend950)
    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
    mlir = codegen.PTOCodegen().generate(optimized)
    assert "pto.tquant " in mlir
    assert "partition_tensor_view<5x1xf32>" in mlir
    assert "partition_tensor_view<5x64xi8>" in mlir
