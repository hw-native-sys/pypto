# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Parser assignment identities across scopes and printed mutable bindings."""

import pypto.language as pl
import pytest
from pypto import ir, passes
from pypto.language.parser.diagnostics import ParserSyntaxError


def test_reassigned_valid_shape_roundtrips_full_and_narrow_regions():
    program = pl.parse_program("""
@pl.program
class Program:
    @pl.function
    def main(self, x: pl.Tensor[[16, 16], pl.FP32]):
        v = pl.tensor.set_validshape(x, 8, 16)
        v = pl.tensor.set_validshape(v, 16, 16)
        v = pl.tensor.set_validshape(v, 4, 8)
        return v
""")
    restored = pl.parse_program(ir.python_print(program, format=False))
    ir.assert_structural_equal(program, restored)


def _verify_reg_scopes(program):
    properties = passes.IRPropertySet()
    properties.insert(passes.IRProperty.RegScopeValid)
    for candidate in (program, passes.convert_to_ssa()(program)):
        assert passes.PropertyVerifierRegistry.verify(properties, candidate) == []


def test_sibling_reg_scopes_share_tile_and_own_their_local_values():
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, rounded: pl.Tile[[64], pl.FP32, pl.Mem.Vec]):
            with pl.reg_scope(auto_sync=False):
                full = pl.reg.full_mask(lanes=64)
                offset = pl.const(0, pl.INDEX)
                value = pl.reg.load(rounded, offset, lanes=64)
                rounded = pl.reg.store(rounded, offset, value, full)
            with pl.reg_scope(auto_sync=False):
                full = pl.reg.full_mask(lanes=64)
                offset = pl.const(0, pl.INDEX)
                value = pl.reg.load(rounded, offset, lanes=64)
                rounded = pl.reg.store(rounded, offset, value, full)

    kernel = Program.get_function("kernel")
    assert kernel is not None
    regions = ir.flatten_to_stmts(kernel.body)
    assert len(regions) == 2
    definitions = []
    for region in regions:
        assert isinstance(region, ir.RegScopeStmt)
        writes = [s.var for s in ir.flatten_to_stmts(region.body) if isinstance(s, ir.AssignStmt)]
        assert writes[-1].same_as(kernel.params[0])
        definitions.append(writes[:-1])
    assert all(not left.same_as(right) for left, right in zip(*definitions, strict=True))
    _verify_reg_scopes(Program)


def test_scalar_reassignment_crossing_each_reg_boundary_has_a_fresh_identity():
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self):
            offset = pl.const(0, pl.INDEX)
            with pl.reg_scope():
                offset = pl.const(1, pl.INDEX)
                for i in pl.hardware_loop(2):
                    if i == 0:
                        offset = offset + 1
                    else:
                        offset = offset + 2
            offset = pl.const(3, pl.INDEX)
            return offset

    kernel = Program.get_function("kernel")
    assert kernel is not None
    initial, region, final, _ = ir.flatten_to_stmts(kernel.body)
    assert isinstance(initial, ir.AssignStmt) and isinstance(final, ir.AssignStmt)
    assert isinstance(region, ir.RegScopeStmt)
    inner, loop = ir.flatten_to_stmts(region.body)
    assert isinstance(inner, ir.AssignStmt) and isinstance(loop, ir.ForStmt)
    assert not initial.var.same_as(inner.var) and not inner.var.same_as(final.var)
    (branch,) = loop.body.stmts.stmts
    assert isinstance(branch, ir.IfStmt)
    for arm in (branch.then_body, branch.else_body):
        (write,) = arm.stmts.stmts
        assert isinstance(write, ir.AssignStmt) and write.var.same_as(inner.var)
    _verify_reg_scopes(Program)


@pytest.mark.parametrize("value", ["pl.reg.full_mask(lanes=64)", "pl.const(1, pl.INT32)"])
def test_leaked_reg_scope_locals_reach_escape_verifier(value):
    with pytest.raises(ParserSyntaxError, match="Reg/local Scalar cannot escape its RegScope"):
        pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self):
        with pl.reg_scope():
            local = {value}
        copy = local
""")
