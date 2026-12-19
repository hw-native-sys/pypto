# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Logical coefficient columns crossing tensor control-flow boundaries."""

import re

import pypto.language as pl
import pytest
from pypto import backend, codegen
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.pypto_core import passes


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
    program = _row_coefficient_program(bodies[control])
    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
    mlir = codegen.PTOCodegen().generate(optimized)
    assert "pto.tquant " in mlir
    assert "partition_tensor_view<5x1xf32>" in mlir
    assert "partition_tensor_view<5x64xi8>" in mlir


def _row_coefficient_program(body):
    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend950)
    return pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, src: pl.Tensor[[5, 64], pl.FP32],
               left: pl.Tensor[[5, 1], pl.FP32], right: pl.Tensor[[5, 1], pl.FP32],
               factor: pl.Tensor[[5, 1], pl.FP32], n: pl.Scalar[pl.INDEX],
               out: pl.Out[pl.Tensor[[5, 64], pl.INT8]]) -> pl.Tensor[[5, 64], pl.INT8]:
{body}
        scale = pl.mul(merged, factor)
        return pl.assemble(out, pl.quant(src, scale), [0, 0])
""")


@pytest.mark.parametrize(
    "then_value,else_value",
    [("pl.mul(left, 2.0)", "right"), ("right", "pl.mul(left, 2.0)")],
    ids=["computed_then", "computed_else"],
)
def test_ptoas_loop_writebacks_use_merged_coefficient(then_value, else_value):
    program = _row_coefficient_program(f"""        if n > 0:
            selected = pl.yield_({then_value})
        else:
            selected = pl.yield_({else_value})
        for i, (carried,) in pl.range(n, init_values=(selected,)):
            after_for = pl.yield_(pl.mul(carried, right))
        for j, carried in pl.while_(init_values=(0, after_for)):
            pl.cond(j < n)
            _last, merged = pl.yield_(j + 1, pl.mul(carried, factor))""")
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PTOAS, enable_buffer_ir=False):
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
    mlir = codegen.PTOCodegen().generate(optimized, emit_tile_addr=False)

    # Both arms initialize the same column. Each loop reads a row view of that
    # column and must write its updated value back to the same storage (#3793).
    head, branch = mlir.split("scf.if ", 1)
    branch, loops = branch.split("scf.for ", 1)
    for_body, while_loop = loops.split("scf.while ", 1)
    while_body, tail = while_loop.split("} do {", 1)[1].split("\n  }", 1)
    views = dict(re.findall(r"(%\w+) = pto\.treshape (%\w+)", mlir))

    def storage(handle):
        while handle in views:
            handle = views[handle]
        return handle

    def last_write(region):
        writes = re.findall(r"pto\.(?:tmuls?|tmov) [^\n]*?outs\((%\w+)", region)
        return storage(writes[-1])

    def multiply_inputs(region):
        match = re.search(r"pto\.tmul ins\((%\w+), (%\w+)", region)
        assert match
        return storage(match[1]), storage(match[2])

    then_arm, else_arm = branch.split("} else {")
    merged = last_write(then_arm)
    assert last_write(else_arm) == merged
    assert f"{merged} = pto.alloc_tile" in head
    for body in (for_body, while_body):
        carried, multiplier = multiply_inputs(body)
        assert carried == last_write(body) == merged
        assert multiplier != merged
    assert multiply_inputs(tail)[0] == merged
