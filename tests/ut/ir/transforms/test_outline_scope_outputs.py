# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Scope result bindings follow external uses, including when that set is empty."""

import pypto.language as pl
import pytest
from pypto import ir, passes


@pytest.mark.parametrize("graph", [True, False], ids=["graph", "hierarchy"])
@pytest.mark.parametrize("submit", [False, True], ids=["call", "submit"])
def test_outline_orchestration_writebacks(graph, submit):
    """Capture scratch first, then export out before state. All three have the same type."""
    scope = 'pl.graph("layer")' if graph else 'pl.at(level=pl.Level.HOST, name_hint="layer")'
    wrapper = "type=pl.FunctionType.Graph" if graph else "level=pl.Level.HOST"
    kernels = """
    @pl.function(type=pl.FunctionType.InCore)
    def write(self, dst: pl.Out[pl.Tensor[[8], pl.FP32]]) -> pl.Tensor[[8], pl.FP32]:
        return dst

    @pl.function(type=pl.FunctionType.InCore)
    def update(
        self, x: pl.Tensor[[8], pl.FP32], state: pl.InOut[pl.Tensor[[8], pl.FP32]]
    ) -> pl.Tensor[[8], pl.FP32]:
        return state
"""
    main = """
    @pl.function
    def main(
        self,
        x: pl.Tensor[[8], pl.FP32],
        state: pl.InOut[pl.Tensor[[8], pl.FP32]],
        out: pl.Out[pl.Tensor[[8], pl.FP32]],
    ) -> tuple[pl.Tensor[[8], pl.FP32], pl.Tensor[[8], pl.FP32]]:
        scratch = pl.create_tensor([8], dtype=pl.FP32)
"""
    before = pl.parse_program(f"""
@pl.program
class Before:
{kernels}
{main}
        with {scope}{" as done" if submit else ""}:
            scratch = self.write(scratch)
            out = self.write(out)
            state = self.update(x, state)
        return state, out
""")
    launch = (
        "pl.submit(self.layer, x, state, scratch, out)" if submit else "self.layer(x, state, scratch, out)"
    )
    expected = pl.parse_program(f"""
@pl.program
class Expected:
{kernels}
    @pl.function({wrapper})
    def layer(
        self,
        x: pl.Tensor[[8], pl.FP32],
        state: pl.InOut[pl.Tensor[[8], pl.FP32]],
        scratch: pl.Out[pl.Tensor[[8], pl.FP32]],
        out: pl.Out[pl.Tensor[[8], pl.FP32]],
    ) -> tuple[pl.Tensor[[8], pl.FP32], pl.Tensor[[8], pl.FP32], pl.Tensor[[8], pl.FP32]]:
        written = self.write(scratch)
        result = self.write(out)
        updated = self.update(x, state)
        return state, scratch, out
{main}
        results = {launch}
        state = results[0]
        out = results[2]
        {"done = results[3]" if submit else ""}
        return state, out
""")
    outline = passes.outline_graph_scopes() if graph else passes.outline_hierarchy_scopes()
    after = outline(passes.convert_to_ssa()(before))
    ir.assert_structural_equal(after, passes.convert_to_ssa()(expected))
    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.SignatureContractValid)
    passes.verify_properties(props, after, "OutlineGraphScopes" if graph else "OutlineHierarchyScopes")


def test_nested_scope_propagates_external_use():
    """A wrapper must pass the outer return's requirement to its direct child."""

    @pl.program
    class Before:
        @pl.function
        def main(
            self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
        ) -> pl.Tensor[[64], pl.FP32]:
            with pl.cluster():
                with pl.at(level=pl.Level.CORE_GROUP, name_hint="kernel"):
                    y = pl.add(x, x)
            return pl.assemble(destination, y, [0])

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
            y = pl.add(x, x)
            return y

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
        ) -> pl.Tensor[[64], pl.FP32]:
            with pl.cluster():
                y = self.kernel(x)
            return pl.assemble(destination, y, [0])

    after = passes.outline_incore_scopes()(passes.convert_to_ssa()(Before))
    ir.assert_structural_equal(after, passes.convert_to_ssa()(Expected))


@pytest.mark.parametrize("nested", [False, True], ids=["function-body", "spmd-body"])
def test_terminal_scope_does_not_export_local_tile_alias(nested):
    """A local in-place result is not an output just because it aliases a write.

    Both a terminal function-body scope and a direct child of an SPMD wrapper
    have known-empty external value uses. The caller-owned store target still
    escapes through the independent store-output path.
    """

    @pl.program
    class Before:
        @pl.function
        def main(
            self,
            x: pl.Tensor[[16, 32], pl.FP32],
            out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
        ):
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="kernel"):
                tile = pl.load(x, [0, 0], [16, 32])
                padded = pl.tile.fillpad_inplace(tile)
                pl.store(padded, [0, 0], out)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            x: pl.Tensor[[16, 32], pl.FP32],
            out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
        ) -> pl.Tensor[[16, 32], pl.FP32]:
            tile = pl.load(x, [0, 0], [16, 32])
            padded = pl.tile.fillpad_inplace(tile)
            _stored = pl.store(padded, [0, 0], out)
            return out

    class WrapScope(ir.IRMutator):
        def visit_in_core_scope_stmt(self, op):
            return ir.SpmdScopeStmt(1, body=op, span=op.span)

    before = passes.convert_to_ssa()(Before)
    if nested:
        before = WrapScope().visit_program(before)
    after = passes.outline_incore_scopes()(before)
    actual_kernel = after.get_function("kernel")
    expected_kernel = passes.convert_to_ssa()(Expected).get_function("kernel")
    assert actual_kernel is not None
    assert expected_kernel is not None
    ir.assert_structural_equal(actual_kernel, expected_kernel)
    # A Tile declared as an InCore return would fail here, even if unused.
    passes.convert_tensor_to_tile_ops()(passes.outline_cluster_scopes()(after))


def test_terminal_scope_does_not_export_loop_local_write_alias():
    """A post-write binding defined inside a loop stays inside that loop."""

    @pl.program
    class Before:
        @pl.function
        def main(self, x: pl.Tensor[[16, 32], pl.FP32]):
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="kernel"):
                work = pl.create_tensor([16, 32], dtype=pl.FP32)
                for _i in pl.range(2):
                    _updated = pl.assemble(work, x, [0, 0])

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, x: pl.Tensor[[16, 32], pl.FP32]):
            work = pl.create_tensor([16, 32], dtype=pl.FP32)
            for _i in pl.range(2):
                _updated = pl.assemble(work, x, [0, 0])

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, x: pl.Tensor[[16, 32], pl.FP32]):
            self.kernel(x)

    after = passes.outline_incore_scopes()(passes.convert_to_ssa()(Before))
    ir.assert_structural_equal(after, passes.convert_to_ssa()(Expected))


def test_live_write_alias_remains_an_output():
    """A real outer use selects an SSA writer's result without any fallback."""

    @pl.program
    class Before:
        @pl.function
        def main(
            self, x: pl.Tensor[[16, 32], pl.FP32], dst: pl.Out[pl.Tensor[[16, 32], pl.FP32]]
        ) -> pl.Tensor[[16, 32], pl.FP32]:
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="kernel"):
                updated = pl.assemble(dst, x, [0, 0])
            return updated

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self, x: pl.Tensor[[16, 32], pl.FP32], dst: pl.Out[pl.Tensor[[16, 32], pl.FP32]]
        ) -> pl.Tensor[[16, 32], pl.FP32]:
            _updated = pl.assemble(dst, x, [0, 0])
            return dst

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self, x: pl.Tensor[[16, 32], pl.FP32], dst: pl.Out[pl.Tensor[[16, 32], pl.FP32]]
        ) -> pl.Tensor[[16, 32], pl.FP32]:
            updated = self.kernel(x, dst)
            return updated

    after = passes.outline_incore_scopes()(passes.convert_to_ssa()(Before))
    ir.assert_structural_equal(after, passes.convert_to_ssa()(Expected))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
