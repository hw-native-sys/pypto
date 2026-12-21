# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Storage origin proofs survive the default pass pipeline and both PTO signatures."""

import re

import pypto.language as pl
import pytest
from pypto import codegen, ir, passes
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend.pto_backend import _run_ptoas
from pypto.ir.pass_manager import PassManager

pytestmark = pytest.mark.usefixtures("ascend_backend")


@pl.program
class GmOriginsProgram:
    @pl.function(type=pl.FunctionType.InCore)
    def copy(
        self, x: pl.Tensor[[16, 32], pl.FP32], dst: pl.Out[pl.Tensor[[16, 32], pl.FP32]]
    ) -> pl.Tensor[[16, 32], pl.FP32]:
        t = pl.load(x, [0, 0], [16, 32])
        return pl.store(t, [0, 0], dst)

    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        left: pl.Tensor[[16, 32], pl.FP32],
        row: pl.Scalar[pl.INDEX],
        right: pl.Tensor[[16, 32], pl.FP32],
        dst: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
    ) -> pl.Tensor[[16, 32], pl.FP32]:
        a = pl.load(left, [row, 0], [1, 32])
        b = pl.load(right, [row, 0], [1, 32])
        return pl.store(pl.add(a, b), [row, 0], dst)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        x: pl.Tensor[[16, 32], pl.FP32],
        row: pl.Scalar[pl.INDEX],
        dst: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
    ) -> pl.Tensor[[16, 32], pl.FP32]:
        first = pl.create_tensor([16, 32], dtype=pl.FP32)
        second = pl.create_tensor([16, 32], dtype=pl.FP32)
        first = self.copy(x, first)
        second = self.copy(x, second)
        return self.kernel(first, row, second, dst)


def _origins(kernel: ir.Function) -> dict[str, int]:
    return {k: v for k, v in kernel.attrs.items() if k.startswith("gm_origin.")}


def _kernel(program: ir.Program) -> ir.Function:
    kernel = program.get_function("kernel")
    assert kernel is not None
    return kernel


def _signature(program: ir.Program, planner, name: str = "kernel") -> str:
    kernel = program.get_function(name)
    assert kernel is not None
    single = ir.Program([kernel], kernel.name, kernel.span)
    return codegen.PTOCodegen().generate(
        single, emit_tile_addr=planner != passes.MemoryPlanner.PTOAS, emit_source_loc=False
    )


@pytest.mark.parametrize(
    "planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS, passes.MemoryPlanner.DSA_RP]
)
@pytest.mark.parametrize("buffer_ir", [False, True])
@pytest.mark.parametrize("pipelined", [False, True])
def test_default_pipeline_emits_groups_in_abi_order(planner, buffer_ir, pipelined):
    options = dict(memory_planner=planner, enable_buffer_ir=buffer_ir, enable_software_pipeline=pipelined)
    if pipelined and (planner != passes.MemoryPlanner.PYPTO or buffer_ir):
        with pytest.raises(ValueError, match="enable_software_pipeline (requires|does not support)"):
            passes.PassContext([], **options)
        return
    with passes.PassContext([], **options):
        program = PassManager.get_strategy().run_passes(GmOriginsProgram)
    kernel = _kernel(program)
    assert (kernel.ir_stage == ir.FunctionIRStage.Buffer) == buffer_ir
    assert _origins(kernel) == {"gm_origin.0": 1, "gm_origin.2": 2, "gm_origin.3": 0}
    signature = next(
        line for line in _signature(program, planner).splitlines() if "func.func @kernel(" in line
    )
    args = ", ".join(
        f"%arg{i}: !pto.ptr<f32> {{pypto.gm_origin = {group} : i64}}" for i, group in enumerate([1, 2, 0])
    )
    assert f"@kernel({args}, %arg3: index)" in signature
    # Each copy writes a different allocation. Its output must remain unannotated.
    copy = _signature(program, planner, "copy")
    assert "@copy(%arg0: !pto.ptr<f32> {pypto.gm_origin = 0 : i64}, %arg1: !pto.ptr<f32>)" in copy


@pytest.mark.parametrize("buffer_ir", [False, True])
def test_ptoas_compiles_annotated_signature(tmp_path, buffer_ir):
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")
    planner = passes.MemoryPlanner.PYPTO
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=buffer_ir):
        program = PassManager.get_strategy().run_passes(GmOriginsProgram)
    source = tmp_path / "kernel.pto"
    output = source.with_suffix(".cpp")
    text = _signature(program, planner)
    assert re.findall(r"pypto\.gm_origin = (\d+) : i64", text) == ["1", "2", "0"]
    source.write_text(text)
    _run_ptoas(str(source), str(output), ["--pto-level=level3", "--pto-arch=a2", "--enable-insert-sync"])
    assert output.stat().st_size > 0


def _two_calls(first: str, second: str) -> ir.Program:
    program = pl.parse(f"""
import pypto.language as pl
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self, x: pl.Tensor[[16], pl.FP32], dst: pl.Out[pl.Tensor[[16], pl.FP32]],
    ) -> pl.Tensor[[16], pl.FP32]:
        return dst

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, x: pl.Tensor[[16], pl.FP32], dst: pl.Out[pl.Tensor[[16], pl.FP32]],
    ) -> pl.Tensor[[16], pl.FP32]:
        a = pl.create_tensor([16], dtype=pl.FP32)
        b = pl.create_tensor([16], dtype=pl.FP32)
        c = pl.create_tensor([16], dtype=pl.FP32)
        r = self.kernel({first})
        with pl.manual_scope():
            s, task = pl.submit(self.kernel, {second})
        return s
""")
    assert isinstance(program, ir.Program)
    return program


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ("a, b", "r, a", {}),
        ("a, b", "a, c", {"gm_origin.0": 1}),
        ("x, dst", "x, r", {"gm_origin.0": 0, "gm_origin.1": 0}),
        ("a, a", "r, r", {"gm_origin.0": 1, "gm_origin.1": 1}),
        ("a, b", "pl.add(x, x), r", {"gm_origin.1": 1}),
        ("pl.slice(a, [16], [0]), x", "pl.slice(a, [16], [0]), r", {"gm_origin.0": 1, "gm_origin.1": 0}),
    ],
)
def test_every_call_and_submit_must_agree(first, second, expected):
    before = _two_calls(first, second)
    expected_program = pl.parse(f"""
import pypto.language as pl
@pl.program
class Expected:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self, x: pl.Tensor[[16], pl.FP32], dst: pl.Out[pl.Tensor[[16], pl.FP32]],
    ) -> pl.Tensor[[16], pl.FP32]:
        pl.func_attr({expected})
        return dst

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, x: pl.Tensor[[16], pl.FP32], dst: pl.Out[pl.Tensor[[16], pl.FP32]],
    ) -> pl.Tensor[[16], pl.FP32]:
        a = pl.create_tensor([16], dtype=pl.FP32)
        b = pl.create_tensor([16], dtype=pl.FP32)
        c = pl.create_tensor([16], dtype=pl.FP32)
        r = self.kernel({first})
        with pl.manual_scope():
            s, task = pl.submit(self.kernel, {second})
        return s
""")
    assert isinstance(expected_program, ir.Program)
    after = passes.annotate_gm_origins()(before)
    ir.assert_structural_equal(after, expected_program)
    assert _origins(_kernel(after)) == expected
    twice = passes.annotate_gm_origins()(after)
    assert twice.same_as(after)
    ir.assert_structural_equal(after, twice)


def test_duplicate_names_and_stale_attributes_are_resolved_by_index():
    original = _two_calls("a, x", "a, r")
    old = _kernel(original)
    params = [ir.Var("duplicate", p.type, p.span) for p in old.params]
    duplicate = ir.Function(
        old.name,
        list(zip(params, old.param_directions, strict=True)),
        old.return_types,
        ir.ReturnStmt([params[1]], old.span),
        old.span,
        type=old.func_type,
        attrs={"gm_origin.0": 99, "gm_origin.8": 99, "keep": 9},
    )
    caller = original.get_function("main")
    assert caller is not None
    after = passes.annotate_gm_origins()(ir.Program([caller, duplicate], original.name, original.span))
    kernel = _kernel(after)
    assert _origins(kernel) == {"gm_origin.0": 1, "gm_origin.1": 0}
    assert kernel.attrs["keep"] == 9
    assert (
        "@kernel(%arg0: !pto.ptr<f32> {pypto.gm_origin = 1 : i64}, "
        "%arg1: !pto.ptr<f32> {pypto.gm_origin = 0 : i64})"
    ) in _signature(after, passes.MemoryPlanner.PYPTO)


def test_tuple_return_tracks_selected_storage():
    @pl.program
    class Pair:
        @pl.function(type=pl.FunctionType.Graph)
        def reverse(
            self, x: pl.Tensor[[16], pl.FP32], y: pl.Tensor[[16], pl.FP32]
        ) -> tuple[pl.Tensor[[16], pl.FP32], pl.Tensor[[16], pl.FP32]]:
            return y, x

        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self, a: pl.Tensor[[16], pl.FP32], b: pl.Tensor[[16], pl.FP32]
        ) -> pl.Tensor[[16], pl.FP32]:
            return a

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, external: pl.Tensor[[16], pl.FP32]) -> pl.Tensor[[16], pl.FP32]:
            fresh = pl.create_tensor([16], dtype=pl.FP32)
            a, b = self.reverse(external, fresh)
            return self.kernel(a, b)

    after = passes.annotate_gm_origins()(Pair)
    assert _origins(_kernel(after)) == {"gm_origin.0": 1, "gm_origin.1": 0}


def test_standalone_kernel_only_tags_tensor_parameters():
    kernel = _kernel(GmOriginsProgram)
    standalone = ir.Program([kernel], "Standalone", kernel.span)
    after = passes.annotate_gm_origins()(standalone)
    assert _origins(_kernel(after)) == {"gm_origin.0": 0, "gm_origin.2": 0, "gm_origin.3": 0}


def test_shared_views_forwarded_through_graph_call():
    @pl.program
    class Views:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self, a: pl.Tensor[[16], pl.FP32], b: pl.Tensor[[16], pl.FP32]
        ) -> pl.Tensor[[16], pl.FP32]:
            return a

        @pl.function(type=pl.FunctionType.Graph)
        def helper(self, a: pl.Tensor[[32], pl.FP32]) -> pl.Tensor[[16], pl.FP32]:
            reshaped = pl.reshape(a, [2, 16])
            sliced = pl.slice(reshaped, [1, 16], [0, 0])
            low = pl.reshape(sliced, [16])
            high = pl.slice(a, [16], [16])
            return self.kernel(low, high)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self) -> pl.Tensor[[16], pl.FP32]:
            a = pl.create_tensor([32], dtype=pl.FP32)
            return self.helper(a)

    after = passes.annotate_gm_origins()(Views)
    assert _origins(_kernel(after)) == {"gm_origin.0": 1, "gm_origin.1": 1}


def test_recursive_edge_invalidates_stale_origin():
    span = ir.Span.unknown()
    tensor = ir.TensorType([16], pl.FP32)
    x = ir.Var("x", tensor, span)
    recursive_call = ir.Call(ir.GlobalVar("kernel"), [x], ir.UnknownType(), span)
    function = ir.Function(
        "kernel",
        [x],
        [tensor],
        ir.ReturnStmt([recursive_call], span),
        span,
        type=ir.FunctionType.InCore,
        attrs={"gm_origin.0": 0},
    )
    result = passes.annotate_gm_origins()(ir.Program([function], "Cycle", span))
    assert _origins(_kernel(result)) == {}


@pytest.mark.parametrize(
    ("carried", "expected"), [("carry", {"gm_origin.0": 1}), ("view", {"gm_origin.0": 1}), ("x", {})]
)
def test_view_of_loop_carry_requires_invariant_root(carried, expected):
    program = pl.parse(f"""
import pypto.language as pl
@pl.program
class Loop:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[16], pl.FP32]) -> pl.Tensor[[16], pl.FP32]:
        return x

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[16], pl.FP32]) -> pl.Tensor[[16], pl.FP32]:
        a = pl.create_tensor([16], dtype=pl.FP32)
        for i, (carry,) in pl.range(0, 4, init_values=(a,)):
            view = pl.slice(carry, [16], [0])
            used = self.kernel(view)
            (result,) = pl.yield_({carried})
        return result
""")
    assert isinstance(program, ir.Program)
    annotated = passes.annotate_gm_origins()(program)
    assert _origins(_kernel(annotated)) == expected


@pytest.mark.parametrize(
    ("inner_else", "outer_else", "expected"),
    [
        ("inner", "outer", {"gm_origin.0": 1}),
        ("x", "outer", {}),
        ("inner", "x", {}),
    ],
)
def test_guarded_submit_in_nested_carries_requires_both_backedges(inner_else, outer_else, expected):
    program = pl.parse(f"""
import pypto.language as pl
@pl.program
class Nested:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, arg: pl.Tensor[[16], pl.FP32]) -> pl.Tensor[[16], pl.FP32]:
        return arg

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, x: pl.Tensor[[16], pl.FP32], launch: pl.Scalar[pl.BOOL], keep: pl.Scalar[pl.BOOL],
    ) -> pl.Tensor[[16], pl.FP32]:
        a = pl.create_tensor([16], dtype=pl.FP32)
        with pl.manual_scope():
            for i, (outer,) in pl.range(0, 4, init_values=(a,)):
                for j, (inner,) in pl.range(0, 4, init_values=(outer,)):
                    if launch:
                        value, task = pl.submit(self.kernel, inner)
                        next_inner = pl.yield_(value)
                    else:
                        next_inner = pl.yield_({inner_else})
                    (result,) = pl.yield_(next_inner)
                if keep:
                    next_outer = pl.yield_(result)
                else:
                    next_outer = pl.yield_({outer_else})
                (final,) = pl.yield_(next_outer)
        return final
""")
    assert isinstance(program, ir.Program)
    annotated = passes.annotate_gm_origins()(program)
    assert _origins(_kernel(annotated)) == expected


@pytest.mark.parametrize(
    ("other", "expected"), [("a", {"gm_origin.0": 1}), ("same_storage", {"gm_origin.0": 1}), ("b", {})]
)
def test_both_branch_yields_must_have_the_same_root(other, expected):
    program = pl.parse(f"""
import pypto.language as pl
@pl.program
class Branch:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[16], pl.FP32]) -> pl.Tensor[[16], pl.FP32]:
        return x

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, cond: pl.Scalar[pl.BOOL]) -> pl.Tensor[[16], pl.FP32]:
        a = pl.create_tensor([16], dtype=pl.FP32)
        b = pl.create_tensor([16], dtype=pl.FP32)
        same_storage = pl.slice(a, [16], [0])
        if cond:
            low = pl.reshape(a, [16])
            arg = pl.yield_(low)
        else:
            arg = pl.yield_({other})
        return self.kernel(arg)
""")
    assert isinstance(program, ir.Program)
    assert _origins(_kernel(passes.annotate_gm_origins()(program))) == expected


@pytest.mark.parametrize(("argument", "expected"), [("left", {"gm_origin.0": 1}), ("other", {})])
def test_graph_join_uses_caller_storage_identities(argument, expected):
    program = pl.parse(f"""
import pypto.language as pl
@pl.program
class GraphJoin:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[16], pl.FP32]) -> pl.Tensor[[16], pl.FP32]:
        return x

    @pl.function(type=pl.FunctionType.Graph)
    def choose(
        self, a: pl.Tensor[[16], pl.FP32], b: pl.Tensor[[16], pl.FP32], cond: pl.Scalar[pl.BOOL],
    ) -> pl.Tensor[[16], pl.FP32]:
        if cond:
            arg = pl.yield_(a)
        else:
            arg = pl.yield_(b)
        return self.kernel(arg)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, cond: pl.Scalar[pl.BOOL]) -> pl.Tensor[[16], pl.FP32]:
        left = pl.create_tensor([16], dtype=pl.FP32)
        other = pl.create_tensor([16], dtype=pl.FP32)
        return self.choose(left, {argument}, cond)
""")
    assert isinstance(program, ir.Program)
    assert _origins(_kernel(passes.annotate_gm_origins()(program))) == expected


@pytest.mark.parametrize(("other", "expected"), [("a", [1, 0, 0]), ("b", [None, None, 0])])
def test_helper_returned_slices_preserve_only_proven_origins(other, expected):
    program = pl.parse(f"""
import pypto.language as pl
@pl.program
class Slices:
    @pl.function(type=pl.FunctionType.InCore)
    def copy(
        self, x: pl.Tensor[[32, 32], pl.FP32], dst: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
    ) -> pl.Tensor[[32, 32], pl.FP32]:
        return pl.store(pl.load(x, [0, 0], [32, 32]), [0, 0], dst)

    @pl.function(type=pl.FunctionType.Orchestration)
    def window(
        self, a: pl.Tensor[[32, 32], pl.FP32], b: pl.Tensor[[32, 32], pl.FP32], cond: pl.Scalar[pl.BOOL],
    ) -> pl.Tensor[[16, 32], pl.FP32]:
        if cond:
            low = pl.slice(a, [16, 32], [0, 0])
            sub = pl.yield_(low)
        else:
            high = pl.slice({other}, [16, 32], [16, 0])
            sub = pl.yield_(high)
        return sub

    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self, left: pl.Tensor[[16, 32], pl.FP32], right: pl.Tensor[[16, 32], pl.FP32],
        dst: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
    ) -> pl.Tensor[[16, 32], pl.FP32]:
        a = pl.load(left, [0, 0], [16, 32])
        b = pl.load(right, [0, 0], [16, 32])
        return pl.store(pl.add(a, b), [0, 0], dst)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, x: pl.Tensor[[32, 32], pl.FP32], dst: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
        cond: pl.Scalar[pl.BOOL],
    ) -> pl.Tensor[[16, 32], pl.FP32]:
        fresh = pl.create_tensor([32, 32], dtype=pl.FP32)
        filled = self.copy(x, fresh)
        first = self.window(filled, x, cond)
        second = self.window(x, filled, cond)
        return self.kernel(first, second, dst)
""")
    assert isinstance(program, ir.Program)
    after = PassManager.get_strategy().run_passes(program)
    assert _origins(_kernel(after)) == {
        f"gm_origin.{index}": group for index, group in enumerate(expected) if group is not None
    }


@pytest.mark.parametrize(
    ("alternative", "second", "swap", "expected"),
    [
        # Views of one helper result share an allocation. Separate helper calls create distinct ones.
        ("filled", "value", False, [1, 1, 0, 2]),
        ("x", "value", False, [None, None, 0, 1]),
        ("filled", "self.make(x, cond)", False, [1, 2, 0, 3]),
        # Swapping the two views across calls loses consensus for both. The caller's dst stays group 1.
        ("filled", "self.make(x, cond)", True, [None, None, 0, 1]),
    ],
)
def test_helper_created_storage_is_distinct_from_caller_allocations(alternative, second, swap, expected):
    finish = "return self.kernel(high, low, x, result)" if swap else "return result"
    program = pl.parse(f"""
import pypto.language as pl
@pl.program
class HelperAllocation:
    @pl.function(type=pl.FunctionType.InCore)
    def copy(
        self, x: pl.Tensor[[32, 32], pl.FP32], dst: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
    ) -> pl.Tensor[[32, 32], pl.FP32]:
        return pl.store(pl.load(x, [0, 0], [32, 32]), [0, 0], dst)

    @pl.function(type=pl.FunctionType.Orchestration)
    def make(self, x: pl.Tensor[[32, 32], pl.FP32], cond: pl.Scalar[pl.BOOL]) -> pl.Tensor[[32, 32], pl.FP32]:
        fresh = pl.create_tensor([32, 32], dtype=pl.FP32)
        filled = self.copy(x, fresh)
        if cond:
            value = pl.yield_(filled)
        else:
            value = pl.yield_({alternative})
        return value

    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self, low: pl.Tensor[[16, 32], pl.FP32], high: pl.Tensor[[16, 32], pl.FP32],
        x: pl.Tensor[[32, 32], pl.FP32], dst: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
    ) -> pl.Tensor[[16, 32], pl.FP32]:
        left = pl.load(low, [0, 0], [16, 32])
        right = pl.load(high, [0, 0], [16, 32])
        extra = pl.load(x, [0, 0], [16, 32])
        return pl.store(pl.add(pl.add(left, right), extra), [0, 0], dst)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[32, 32], pl.FP32], cond: pl.Scalar[pl.BOOL]) -> pl.Tensor[[16, 32], pl.FP32]:
        value = self.make(x, cond)
        second_value = {second}
        low = pl.slice(value, [16, 32], [0, 0])
        high = pl.slice(second_value, [16, 32], [16, 0])
        dst = pl.create_tensor([16, 32], dtype=pl.FP32)
        result = self.kernel(low, high, x, dst)
        {finish}
""")
    assert isinstance(program, ir.Program)
    after = PassManager.get_strategy().run_passes(program)
    assert _origins(_kernel(after)) == {
        f"gm_origin.{index}": group for index, group in enumerate(expected) if group is not None
    }


@pytest.mark.parametrize(
    ("helper_result", "groups"),
    [
        pytest.param("pl.create_tensor([8], dtype=pl.FP32)", [1, 1, 2, 3, 4], id="direct-create"),
        pytest.param("pl.slice(pl.slice(x, [16], [8]), [8], [4])", [1, 1, 1, 0, 1], id="nested-slice"),
    ],
)
def test_unflattened_helper_result_keeps_allocation_identity(helper_result, groups):
    # Reusing one return preserves identity. Two calls on the same input share a root only for a view.
    expected = {f"gm_origin.{i}": group for i, group in enumerate(groups)}
    before = pl.parse(f"""
import pypto.language as pl
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.Graph)
    def make(self, x: pl.Tensor[[32], pl.FP32]) -> pl.Tensor[[8], pl.FP32]:
        return {helper_result}

    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self, a: pl.Tensor[[8], pl.FP32], reused: pl.Tensor[[8], pl.FP32], sibling: pl.Tensor[[8], pl.FP32],
        external_result: pl.Tensor[[8], pl.FP32], caller_view: pl.Tensor[[8], pl.FP32],
    ) -> pl.Tensor[[8], pl.FP32]:
        return a

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[32], pl.FP32]) -> pl.Tensor[[8], pl.FP32]:
        local = pl.create_tensor([32], dtype=pl.FP32)
        caller_view = pl.slice(local, [8], [0])
        first = self.make(local)
        sibling = self.make(local)
        external_result = self.make(x)
        return self.kernel(first, first, sibling, external_result, caller_view)
""")
    expected_program = pl.parse(f"""
import pypto.language as pl
@pl.program
class Expected:
    @pl.function(type=pl.FunctionType.Graph)
    def make(self, x: pl.Tensor[[32], pl.FP32]) -> pl.Tensor[[8], pl.FP32]:
        return {helper_result}

    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self, a: pl.Tensor[[8], pl.FP32], reused: pl.Tensor[[8], pl.FP32], sibling: pl.Tensor[[8], pl.FP32],
        external_result: pl.Tensor[[8], pl.FP32], caller_view: pl.Tensor[[8], pl.FP32],
    ) -> pl.Tensor[[8], pl.FP32]:
        pl.func_attr({expected})
        return a

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[32], pl.FP32]) -> pl.Tensor[[8], pl.FP32]:
        local = pl.create_tensor([32], dtype=pl.FP32)
        caller_view = pl.slice(local, [8], [0])
        first = self.make(local)
        sibling = self.make(local)
        external_result = self.make(x)
        return self.kernel(first, first, sibling, external_result, caller_view)
""")
    assert isinstance(before, ir.Program) and isinstance(expected_program, ir.Program)
    after = passes.annotate_gm_origins()(before)
    ir.assert_structural_equal(after, expected_program)
    assert _origins(_kernel(after)) == expected


def test_nested_helper_preserves_aliases_between_fresh_tuple_results():
    @pl.program
    class Pair:
        @pl.function(type=pl.FunctionType.Orchestration)
        def make(self) -> tuple[pl.Tensor[[16], pl.FP32], pl.Tensor[[16], pl.FP32], pl.Tensor[[16], pl.FP32]]:
            shared = pl.create_tensor([32], dtype=pl.FP32)
            other = pl.create_tensor([16], dtype=pl.FP32)
            left = pl.slice(shared, [16], [0])
            right = pl.slice(shared, [16], [16])
            return left, right, other

        @pl.function(type=pl.FunctionType.Orchestration)
        def forward(
            self,
        ) -> tuple[pl.Tensor[[16], pl.FP32], pl.Tensor[[16], pl.FP32], pl.Tensor[[16], pl.FP32]]:
            x, y, z = self.make()
            return z, x, y

        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            a: pl.Tensor[[16], pl.FP32],
            b: pl.Tensor[[16], pl.FP32],
            c: pl.Tensor[[16], pl.FP32],
        ) -> pl.Tensor[[16], pl.FP32]:
            return a

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self) -> pl.Tensor[[16], pl.FP32]:
            a, b, c = self.forward()
            return self.kernel(a, b, c)

    after = passes.annotate_gm_origins()(Pair)
    assert _origins(_kernel(after)) == {"gm_origin.0": 1, "gm_origin.1": 2, "gm_origin.2": 2}


def test_recursive_helper_return_is_unknown_even_with_a_local_create():
    program = pl.parse("""
import pypto.language as pl
@pl.program
class Cycle:
    @pl.function(type=pl.FunctionType.Orchestration)
    def make(self, depth: pl.Scalar[pl.INDEX]) -> pl.Tensor[[16], pl.FP32]:
        if depth > 0:
            nested = self.make(depth - 1)
        local = pl.create_tensor([16], dtype=pl.FP32)
        return local

    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self, first: pl.Tensor[[16], pl.FP32], second: pl.Tensor[[16], pl.FP32],
    ) -> pl.Tensor[[16], pl.FP32]:
        return first

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[16], pl.FP32], n: pl.Scalar[pl.INDEX]) -> pl.Tensor[[16], pl.FP32]:
        item = self.make(n)
        return self.kernel(item, x)
""")
    assert isinstance(program, ir.Program)
    after = passes.annotate_gm_origins()(program)
    assert _origins(_kernel(after)) == {"gm_origin.1": 0}


def test_helper_local_and_returned_aliases_never_receive_distinct_groups():
    @pl.program
    class SharedCall:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            first: pl.Tensor[[16, 32], pl.FP32],
            x: pl.Tensor[[16, 32], pl.FP32],
            dst: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
        ) -> pl.Tensor[[16, 32], pl.FP32]:
            tile = pl.load(x, [0, 0], [16, 32])
            return pl.store(tile, [0, 0], dst)

        @pl.function(type=pl.FunctionType.Orchestration)
        def make(self, x: pl.Tensor[[16, 32], pl.FP32]) -> pl.Tensor[[16, 32], pl.FP32]:
            local = pl.create_tensor([16, 32], dtype=pl.FP32)
            return self.kernel(local, x, local)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, x: pl.Tensor[[16, 32], pl.FP32]) -> pl.Tensor[[16, 32], pl.FP32]:
            value = self.make(x)
            return self.kernel(value, x, value)

    after = PassManager.get_strategy().run_passes(SharedCall)
    origins = _origins(_kernel(after))
    assert origins["gm_origin.1"] == 0
    first, destination = origins.get("gm_origin.0"), origins.get("gm_origin.2")
    assert first is None or destination is None or first == destination


@pytest.mark.parametrize(
    ("kind", "expected"),
    [("Orchestration", {"gm_origin.1": 0}), ("Graph", {"gm_origin.0": 1, "gm_origin.1": 0})],
)
def test_public_orchestration_entry_contributes_external_arguments(kind, expected):
    program = pl.parse(f"""
import pypto.language as pl
@pl.program
class Entry:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self, first: pl.Tensor[[16], pl.FP32], second: pl.Tensor[[16], pl.FP32],
    ) -> pl.Tensor[[16], pl.FP32]:
        return first

    @pl.function(type=pl.FunctionType.{kind})
    def helper(
        self, left: pl.Tensor[[16], pl.FP32], right: pl.Tensor[[16], pl.FP32],
    ) -> pl.Tensor[[16], pl.FP32]:
        return self.kernel(left, right)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[16], pl.FP32]) -> pl.Tensor[[16], pl.FP32]:
        fresh = pl.create_tensor([16], dtype=pl.FP32)
        return self.helper(fresh, x)
""")
    assert isinstance(program, ir.Program)
    after = passes.annotate_gm_origins()(program)
    assert _origins(_kernel(after)) == expected


@pl.program
class MixedReturnSlots:
    @pl.function(type=pl.FunctionType.Orchestration)
    def make(
        self, x: pl.Tensor[[32, 32], pl.FP32], cond: pl.Scalar[pl.BOOL]
    ) -> tuple[pl.Tensor[[16, 32], pl.FP32], pl.Tensor[[16, 32], pl.FP32]]:
        local = pl.create_tensor([32, 32], dtype=pl.FP32)
        external = pl.slice(x, [16, 32], [0, 0])
        if cond:
            low = pl.slice(local, [16, 32], [0, 0])
            window = pl.yield_(low)
        else:
            high = pl.slice(local, [16, 32], [16, 0])
            window = pl.yield_(high)
        return external, window

    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self, x: pl.Tensor[[16, 32], pl.FP32], dst: pl.Out[pl.Tensor[[16, 32], pl.FP32]]
    ) -> pl.Tensor[[16, 32], pl.FP32]:
        return pl.store(pl.load(x, [0, 0], [16, 32]), [0, 0], dst)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[32, 32], pl.FP32], cond: pl.Scalar[pl.BOOL]) -> pl.Tensor[[16, 32], pl.FP32]:
        external, local = self.make(x, cond)
        return self.kernel(external, local)


@pytest.mark.parametrize("buffer_ir", [False, True])
def test_mixed_return_slots_keep_formal_and_fresh_views(buffer_ir):
    with passes.PassContext([], enable_buffer_ir=buffer_ir):
        lowered = PassManager.get_strategy().run_passes(MixedReturnSlots)
    kernel = _kernel(lowered)
    assert (kernel.ir_stage == ir.FunctionIRStage.Buffer) == buffer_ir
    assert _origins(kernel) == {"gm_origin.0": 0, "gm_origin.1": 1}
    assert (
        "@kernel(%arg0: !pto.ptr<f32> {pypto.gm_origin = 0 : i64}, "
        "%arg1: !pto.ptr<f32> {pypto.gm_origin = 1 : i64})"
    ) in _signature(lowered, passes.MemoryPlanner.PYPTO)


def test_repeated_pass_isolates_shared_functions_across_call_graphs():
    @pl.program
    class Helpers:
        @pl.function(type=pl.FunctionType.Orchestration)
        def leaf(self) -> pl.Tensor[[16], pl.FP32]:
            fresh = pl.create_tensor([16], dtype=pl.FP32)
            return fresh

        @pl.function(type=pl.FunctionType.Orchestration)
        def helper(self) -> pl.Tensor[[16], pl.FP32]:
            fresh = self.leaf()
            return fresh

        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, x: pl.Tensor[[16], pl.FP32]) -> pl.Tensor[[16], pl.FP32]:
            return x

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self) -> pl.Tensor[[16], pl.FP32]:
            x = self.helper()
            return self.kernel(x)

    # Both programs have the very same helper object. Only its callee changes,
    # closing a cycle in the second program.
    leaf = Helpers.get_function("leaf")
    assert leaf is not None
    recurse = ir.Call(ir.GlobalVar("helper"), [], leaf.return_types[0], leaf.span)
    back_edge = ir.Function(
        leaf.name, [], leaf.return_types, ir.ReturnStmt([recurse], leaf.span), leaf.span, type=leaf.func_type
    )
    functions = [back_edge if fn.name == leaf.name else fn for fn in Helpers.functions.values()]
    cyclic = ir.Program(functions, Helpers.name, Helpers.span)

    annotate = passes.annotate_gm_origins()
    for program, expected in ((Helpers, {"gm_origin.0": 1}), (cyclic, {}), (Helpers, {"gm_origin.0": 1})):
        assert _origins(_kernel(annotate(program))) == expected


def test_materialized_valid_extent_does_not_receive_tensor_origin():
    program = pl.parse("""
import pypto.language as pl
VALID = pl.dynamic("VALID")
@pl.program
class Symbols:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        x: pl.Tensor[[16], pl.FP32, pl.TensorView(valid_shape=[VALID], layout=pl.TensorLayout.ND)],
        out: pl.Out[pl.Tensor[[16], pl.FP32]],
    ) -> pl.Tensor[[16], pl.FP32]:
        return out

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[16], pl.FP32], n: pl.Scalar[pl.INDEX]) -> pl.Tensor[[16], pl.FP32]:
        view = pl.slice(x, [16], [0], valid_shape=[n])
        out = pl.create_tensor([16], dtype=pl.FP32)
        return self.kernel(view, out)
""")
    assert isinstance(program, ir.Program)
    materialized = passes.materialize_valid_shape_symbols()(program)
    annotated = passes.annotate_gm_origins()(materialized)
    kernel = _kernel(annotated)
    assert kernel.params[0].name_hint == "VALID" and isinstance(kernel.params[0].type, ir.ScalarType)
    assert _origins(kernel) == {"gm_origin.1": 0, "gm_origin.2": 1}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
