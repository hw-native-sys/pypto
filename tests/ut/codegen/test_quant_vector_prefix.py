# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Physical bounds of ordinary Vec prefixes sharing a function with row quantization."""

import pypto.language as pl
import pytest
from pypto import backend, codegen
from pypto.ir.pass_manager import OptimizationStrategy, PassManager


@pytest.mark.parametrize(
    ("producer", "materialized"),
    [
        ("pl.full([5, 1], dtype=pl.FP32, value=2.0)", False),
        ("pl.slice(parent, [5, 1], [0, 0])", False),
        # Only five elements remain at offset three. A full block would overrun the parent.
        ("pl.slice(parent, [5, 1], [3, 0])", True),
    ],
)
def test_ordinary_column_prefix_respects_backing_extent(producer, materialized):
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        table: pl.Tensor[[8, 1], pl.FP32],
        data: pl.Tensor[[8, 64], pl.FP32],
        coeff: pl.Tensor[[8, 1], pl.FP32],
        column_out: pl.Out[pl.Tensor[[5, 1], pl.FP32]],
        codes_out: pl.Out[pl.Tensor[[8, 64], pl.INT8]],
    ) -> tuple[pl.Tensor[[5, 1], pl.FP32], pl.Tensor[[8, 64], pl.INT8]]:
        parent = pl.mul(table, 1.5)
        bias = {producer}
        ordinary = pl.mul(bias, 3.0)
        column_out = pl.assemble(column_out, ordinary, [0, 0])
        codes_out = pl.assemble(codes_out, pl.quant(data, coeff), [0, 0])
        return column_out, codes_out
""")
    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend950)
    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
    mlir = codegen.PTOCodegen().generate(optimized)
    ordinary = next(line for line in mlir.splitlines() if "pto.tmuls ins(%ordinary" in line)
    source = ordinary.split(") outs(")[0]
    assert "rows=1, cols=8," in source
    # An interior slice gets its own physical block with only five valid rows.
    assert ("pto.textract " in mlir) == materialized
    if materialized:
        assert "%c3_index, %c0_index :" in mlir
        extract_dest = next(line for line in mlir.splitlines() if "_textract = pto.alloc_tile" in line)
        assert "valid_row = %c5_index" in extract_dest
    else:
        view = next(line for line in mlir.splitlines() if " = pto.subview " in line)
        assert "sizes [8, 1] valid [%c5_index, %c1_index]" in view
        assert "rows=8, cols=1, v_row=5, v_col=1," in view.split(" -> ")[1]
    assert "pto.tquant " in mlir
