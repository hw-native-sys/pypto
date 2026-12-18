# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tests for the BlockMxScaleTensorViews pass."""

from collections.abc import Sequence

import pypto.language as pl
import pytest
from pypto import ir
from pypto.pypto_core import passes

_PREFIX = [
    passes.inline_functions,
    passes.unroll_loops,
    passes.ctrl_flow_transform,
    passes.convert_to_ssa,
    passes.simplify,
    passes.normalize_stmt_structure,
    passes.flatten_call_expr,
    passes.outline_hierarchy_scopes,
    passes.outline_incore_scopes,
    passes.outline_cluster_scopes,
    passes.convert_tensor_to_tile_ops,
    passes.optimize_orch_tensors,
    passes.lower_composite_ops,
    passes.flatten_tile_nd_to_2d,
    passes.block_nz_tensor_views,
    passes.block_mx_scale_tensor_views,
]


def _run(program: ir.Program, *, logical_views: bool = False) -> ir.Program:
    """Run the default pipeline prefix through BlockMxScaleTensorViews."""
    for factory in _PREFIX:
        if logical_views and factory is passes.block_mx_scale_tensor_views:
            factory = passes.legalize_mx_scale_tensor_views
        program = factory()(program)
    return program


def _const(expr: ir.Expr) -> int:
    assert isinstance(expr, ir.ConstInt), f"expected ConstInt, got {type(expr).__name__}"
    return expr.value


def _values(exprs: Sequence[ir.Expr]) -> list[int]:
    return [_const(expr) for expr in exprs]


def _elements(expr: ir.Expr) -> Sequence[ir.Expr]:
    assert isinstance(expr, ir.MakeTuple), f"expected MakeTuple, got {type(expr).__name__}"
    return expr.elements


def _calls_named(program: ir.Program, op_name: str) -> list[ir.Call]:
    registered_name = ir.get_op(op_name).name

    class Collector(ir.IRVisitor):
        def __init__(self):
            super().__init__()
            self.calls: list[ir.Call] = []

        def visit_call(self, op):
            if op.op.name == registered_name:
                self.calls.append(op)
            super().visit_call(op)

    collector = Collector()
    collector.visit_program(program)
    return collector.calls


def _function_calls_named(program: ir.Program, function_name: str) -> list[ir.Call]:
    class Collector(ir.IRVisitor):
        def __init__(self):
            super().__init__()
            self.calls: list[ir.Call] = []

        def visit_call(self, op):
            if isinstance(op.op, ir.GlobalVar) and op.op.name == function_name:
                self.calls.append(op)
            super().visit_call(op)

    collector = Collector()
    collector.visit_program(program)
    return collector.calls


def _mx_loads(program: ir.Program) -> list[ir.Call]:
    loads = []
    for call in _calls_named(program, "tile.load"):
        view = getattr(call.args[0].type, "tensor_view", None)
        if view is not None and view.layout in {
            ir.TensorLayout.MX_A_ZZ,
            ir.TensorLayout.MX_B_NN,
            ir.TensorLayout.MX_A_ND,
        }:
            loads.append(call)
    return loads


def _layout_param(program: ir.Program, layout: ir.TensorLayout) -> ir.TensorType:
    for function in program.functions.values():
        for param in function.params:
            param_type = param.type
            if not isinstance(param_type, ir.TensorType):
                continue
            view = param_type.tensor_view
            if view is not None and view.layout == layout:
                return param_type
    raise AssertionError(f"no {layout}-annotated param found")


def test_blocks_mx_a_and_b_shapes_and_load_windows():
    @pl.program
    class Input:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            a_s: pl.Tensor[[64, 4], pl.FP8E8M0, pl.MX_A_ZZ],
            b_s: pl.Tensor[[4, 64], pl.FP8E8M0, pl.MX_B_NN],
        ):
            _a_tile = pl.load(a_s, [16, 2], [16, 2], target_memory=pl.Mem.Mat)
            _b_tile = pl.load(b_s, [2, 16], [2, 16], target_memory=pl.Mem.Mat)

    result = _run(Input)
    expected_tensor_shape = [1, 4, 2, 16, 2]
    assert _values(_layout_param(result, ir.TensorLayout.MX_A_ZZ).shape) == expected_tensor_shape
    assert _values(_layout_param(result, ir.TensorLayout.MX_B_NN).shape) == expected_tensor_shape
    for load in _mx_loads(result):
        assert _values(_elements(load.args[1])) == [0, 1, 1, 0, 0]
        assert _values(_elements(load.args[2])) == [1, 1, 1, 16, 2]


def test_tensor_quant_mx_scale_return_materializes_a_blocked_store():
    @pl.program
    class Input:
        @pl.function(type=pl.FunctionType.InCore)
        def main(self, src: pl.Tensor[[16, 64], pl.FP16]) -> pl.Tensor[[16, 2], pl.FP8E8M0, pl.MX_A_ZZ]:
            _data, scale = pl.quant_mx(src, group_axis=1)
            return scale

    result = _run(Input)
    (store,) = _calls_named(result, "tile.store")
    assert isinstance(store.args[2].type, ir.TensorType)
    assert store.args[2].type.tensor_view is not None
    assert store.args[2].type.tensor_view.layout == ir.TensorLayout.MX_A_ZZ
    assert _values(store.args[2].type.shape) == [1, 1, 1, 16, 2]
    assert _values(_elements(store.args[1])) == [0, 0, 0, 0, 0]
    assert _values(_elements(store.args[3])) == [1, 1, 1, 16, 2]


def test_tensor_quant_mx_feeds_tensor_matmul_mx_as_tiles():
    @pl.program
    class Input:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            lhs: pl.Tensor[[16, 64], pl.FP16],
            rhs: pl.Tensor[[32, 64], pl.BF16],
            destination: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
        ) -> pl.Tensor[[16, 32], pl.FP32]:
            lhs_data, lhs_scale = pl.quant_mx(lhs, group_axis=1)
            rhs_data, rhs_scale = pl.quant_mx(rhs, group_axis=0)
            return pl.assemble(destination, pl.matmul_mx(lhs_data, lhs_scale, rhs_data, rhs_scale), [0, 0])

    result = _run(Input)
    (matmul,) = _calls_named(result, "tile.matmul_mx")
    assert len(matmul.args) == 4
    assert all(isinstance(arg.type, ir.TileType) for arg in matmul.args)


def test_remaps_dump_vars_when_blocking_mx_call_argument():
    @pl.program
    class Input:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, scale: pl.Tensor[[64, 4], pl.FP8E8M0, pl.MX_A_ZZ]):
            _ = pl.load(scale, [0, 0], [16, 2], target_memory=pl.Mem.Mat)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, scale: pl.Tensor[[64, 4], pl.FP8E8M0, pl.MX_A_ZZ]):
            pl.dump_tag(scale)
            self.kernel(scale)

    before_mx = Input
    for factory in _PREFIX[:-1]:
        before_mx = factory()(before_mx)
    before_main = before_mx.get_function("main")
    assert before_main is not None
    old_scale_id = before_main.params[0].unique_id

    result = passes.block_mx_scale_tensor_views()(before_mx)
    after_main = result.get_function("main")
    assert after_main is not None
    new_scale = after_main.params[0]
    assert new_scale.unique_id != old_scale_id

    (call,) = _function_calls_named(result, "kernel")
    assert isinstance(call.args[0], ir.Var)
    assert call.args[0].unique_id == new_scale.unique_id
    assert "dump_vars" in call.attrs
    dump_vars = call.attrs["dump_vars"]
    assert len(dump_vars) == 1
    assert dump_vars[0].unique_id == new_scale.unique_id

    structural = passes.IRPropertySet()
    structural.insert(passes.IRProperty.SSAForm)
    structural.insert(passes.IRProperty.UseAfterDef)
    passes.run_verifier(structural)(result)


def test_narrowed_valid_shape_keeps_complete_physical_window():
    @pl.program
    class Input:
        @pl.function(type=pl.FunctionType.InCore)
        def main(self, a_s: pl.Tensor[[64, 4], pl.FP8E8M0, pl.MX_A_ZZ]):
            _ = pl.load(a_s, [0, 0], [32, 2], valid_shape=[16, 2], target_memory=pl.Mem.Mat)

    (load,) = _mx_loads(_run(Input))
    assert _values(_elements(load.args[2])) == [1, 2, 1, 16, 2]
    assert _values(_elements(load.args[3])) == [1, 2, 1, 16, 2]
    assert isinstance(load.type, ir.TileType)
    assert load.type.tile_view is not None
    assert _values(load.type.tile_view.valid_shape) == [16, 2]


def test_rejects_unprovable_offset():
    @pl.program
    class Input:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            a_s: pl.Tensor[[64, 4], pl.FP8E8M0, pl.MX_A_ZZ],
            row_offset: pl.Scalar[pl.INDEX],
        ):
            _ = pl.load(a_s, [row_offset, 0], [16, 2], target_memory=pl.Mem.Mat)

    with pytest.raises(ValueError, match=r"cannot be proven|multiple of"):
        _run(Input)


def test_proves_floor_divided_loop_offset():
    @pl.program
    class Input:
        @pl.function(type=pl.FunctionType.InCore)
        def main(self, a_s: pl.Tensor[[16, 64], pl.FP8E8M0, pl.MX_A_ZZ]):
            for k0 in pl.pipeline(256, 2048, 256, stage=1):
                group_offset = k0 // 32
                _ = pl.load(a_s, [0, group_offset], [16, 8], target_memory=pl.Mem.Mat)

    (load,) = _mx_loads(_run(Input))
    offsets = _elements(load.args[1])
    assert _const(offsets[0]) == 0
    assert _const(offsets[3]) == 0
    assert _const(offsets[4]) == 0
    assert _values(_elements(load.args[2])) == [1, 1, 4, 16, 2]


def test_proves_offset_through_outlined_scalar_params():
    @pl.jit
    def outlined(a_s: pl.Tensor[[32, 2], pl.FP8E8M0, pl.MX_A_ZZ]):
        for mt in pl.parallel(2):
            row = mt * 16
            for block in pl.spmd(1, name_hint="mx_offset"):
                _ = pl.load(a_s, [row + block * 16, 0], [16, 2], target_memory=pl.Mem.Mat)

    _, _, tensor_map, scalar_dtypes, cx, dynamic_symbols = outlined._bind_args_from_signature({})
    program = outlined._compile_to_program(
        tensor_map,
        scalar_dtypes,
        cx,
        dynamic_symbols,
        pl,
    )
    (load,) = _mx_loads(_run(program))
    block_offset = _elements(load.args[1])[1]
    assert isinstance(block_offset, ir.FloorDiv)
    assert _const(block_offset.right) == 16


@pytest.mark.parametrize("logical_views", [False, True])
@pytest.mark.parametrize("clamped", [True, False], ids=["clamped", "unproven"])
def test_mx_runtime_stride_across_outlining(logical_views, clamped):
    @pl.jit
    def grid(
        scales: pl.Tensor[[128, 2], pl.FP8E8M0, pl.MX_A_ZZ], tasks: pl.Scalar[pl.INT32], safe: pl.constexpr
    ):
        if safe:
            workers = pl.max(1, pl.min(tasks, 8))
        else:
            workers = tasks
        for worker in pl.spmd(workers):
            for base in pl.range(0, tasks, workers):
                row = (base + worker) * 16
                _ = pl.load(scales, [row, 0], [16, 2], target_memory=pl.Mem.Mat)

    program = grid.specialize(safe=clamped)
    if not clamped:
        with pytest.raises(ValueError, match="non-negative"):
            _run(program, logical_views=logical_views)
        return
    (load,) = _mx_loads(_run(program, logical_views=logical_views))
    if logical_views:
        assert len(_elements(load.args[1])) == 2
    else:
        row_block = _elements(load.args[1])[1]
        assert isinstance(row_block, ir.FloorDiv) and _const(row_block.right) == 16


def test_rejects_param_offset_if_any_caller_is_unaligned():
    @pl.program
    class Input:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            a_s: pl.Tensor[[32, 2], pl.FP8E8M0, pl.MX_A_ZZ],
            row: pl.Scalar[pl.INDEX],
        ):
            _ = pl.load(a_s, [row, 0], [16, 2], target_memory=pl.Mem.Mat)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, a_s: pl.Tensor[[32, 2], pl.FP8E8M0, pl.MX_A_ZZ]):
            self.kernel(a_s, 0)
            self.kernel(a_s, 1)

    with pytest.raises(ValueError, match=r"cannot be proven|multiple of"):
        _run(Input)


def test_is_idempotent_via_function_stamp():
    @pl.program
    class Input:
        @pl.function(type=pl.FunctionType.InCore)
        def main(self, a_s: pl.Tensor[[64, 4], pl.FP8E8M0, pl.MX_A_ZZ]):
            _ = pl.load(a_s, [0, 0], [16, 2], target_memory=pl.Mem.Mat)

    once = passes.block_mx_scale_tensor_views()(Input)
    assert all(function.attrs["mx_tensor_views_blocked"] is True for function in once.functions.values())
    assert passes.block_mx_scale_tensor_views()(once) is once


def test_shaped_nd_mx_backing_aliases_are_rewritten():
    @pl.program
    class MxToNd:
        @pl.function(type=pl.FunctionType.InCore)
        def main(self, source: pl.Tensor[[32, 4], pl.FP8E8M0, pl.MX_A_ZZ]) -> pl.Tensor[[1, 128], pl.FP8E8M0]:
            return pl.tensor.view(source, [1, 128], layout=pl.ND)

    mx_to_nd = _run(MxToNd)
    assert _values(_layout_param(mx_to_nd, ir.TensorLayout.MX_A_ZZ).shape) == [1, 2, 2, 16, 2]
    (to_nd,) = _calls_named(mx_to_nd, "tensor.view")
    assert isinstance(to_nd.type, ir.TensorType)
    assert _values(to_nd.type.shape) == [1, 128]

    @pl.program
    class NdToMx:
        @pl.function(type=pl.FunctionType.InCore)
        def main(self, source: pl.Tensor[[1, 128], pl.FP8E8M0]) -> pl.Tensor[[4, 32], pl.FP8E8M0, pl.MX_B_NN]:
            return pl.tensor.view(source, [4, 32], layout=pl.MX_B_NN)

    nd_to_mx = _run(NdToMx)
    (to_mx,) = _calls_named(nd_to_mx, "tensor.view")
    assert isinstance(to_mx.type, ir.TensorType)
    assert _values(to_mx.type.shape) == [1, 2, 2, 16, 2]
    assert _values(_elements(to_mx.args[1])) == [1, 2, 2, 16, 2]


def test_submit_return_type_is_blocked_and_launch_fields_survive():
    span = ir.Span.unknown()
    mx_type = ir.TensorType(
        [ir.ConstInt(32, pl.INDEX, span), ir.ConstInt(4, pl.INDEX, span)],
        pl.FP8E8M0,
        tensor_view=ir.TensorView([], ir.TensorLayout.MX_A_ZZ),
    )
    submit_type = ir.TupleType([mx_type, ir.ScalarType(pl.TASK_ID)])
    dep = ir.Var("dep", ir.ScalarType(pl.TASK_ID), span)
    core_num = ir.ConstInt(4, pl.INDEX, span)
    submit = ir.Submit(
        ir.GlobalVar("kernel"),
        [],
        [dep],
        {"launch_tag": 3},
        {"test_marker": 7},
        submit_type,
        span,
        core_num=core_num,
        sync_start=True,
        allow_early_resolve=True,
    )
    result_var = ir.Var("result", submit_type, span)
    function = ir.Function("caller", [dep], [], ir.AssignStmt(result_var, submit, span), span)

    # The synthetic Submit intentionally carries opaque kwargs that the DSL
    # printer cannot represent, so inspect the pass result without roundtrip
    # instrumentation.
    with passes.PassContext([]):
        result = passes.block_mx_scale_tensor_views()(ir.Program([function], "submit_blocking", span))
    after_assign = next(iter(result.functions.values())).body
    assert isinstance(after_assign, ir.AssignStmt)
    after_submit = after_assign.value
    assert isinstance(after_submit, ir.Submit)
    assert isinstance(after_submit.type, ir.TupleType)
    ir.assert_structural_equal(after_assign.var.type, after_submit.type)
    blocked_mx, task_id = after_submit.type.types
    assert isinstance(blocked_mx, ir.TensorType)
    assert _values(blocked_mx.shape) == [1, 2, 2, 16, 2]
    assert isinstance(task_id, ir.ScalarType) and task_id.dtype == pl.TASK_ID
    assert after_submit.kwargs == {"launch_tag": 3}
    assert after_submit.attrs == {"test_marker": 7}
    assert after_submit.deps == [dep]
    assert after_submit.core_num is core_num
    assert after_submit.sync_start and after_submit.allow_early_resolve


@pytest.mark.parametrize("logical_views", [False, True])
@pytest.mark.parametrize("offsets", [[1, 0], [0, 1]])
def test_mx_modes_share_offset_safety_checks(logical_views, offsets):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(self, scale: pl.Tensor[[32, 4], pl.FP8E8M0, pl.MX_A_ZZ]):
            _ = pl.load(scale, offsets, [16, 2], target_memory=pl.Mem.Mat)

    with pytest.raises(ValueError, match="non-negative multiple of"):
        _run(Before, logical_views=logical_views)


@pytest.mark.parametrize("logical_views", [False, True])
def test_mx_modes_require_proven_non_negative_offset(logical_views):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(self, scale: pl.Tensor[[32, 4], pl.FP8E8M0, pl.MX_A_ZZ], block: pl.Scalar[pl.INDEX]):
            # Alignment is provable, but an unconstrained scalar can be negative.
            _ = pl.load(scale, [block * 16, 0], [16, 2], target_memory=pl.Mem.Mat)

    with pytest.raises(ValueError, match="non-negative, and this one cannot be proven"):
        _run(Before, logical_views=logical_views)


@pytest.mark.parametrize("logical_views", [False, True])
def test_mx_modes_accept_clamped_aligned_offset(logical_views):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(self, scale: pl.Tensor[[32, 4], pl.FP8E8M0, pl.MX_A_ZZ], block: pl.Scalar[pl.INDEX]):
            _ = pl.load(scale, [pl.max(block, 0) * 16, 0], [16, 2], target_memory=pl.Mem.Mat)

    after = _run(Before, logical_views=logical_views)
    assert len(_mx_loads(after)) == 1


@pytest.mark.parametrize("logical_views", [False, True])
def test_mx_modes_accept_aligned_floor_remainder(logical_views):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(self, scale: pl.Tensor[[4, 32], pl.FP8E8M0, pl.MX_B_NN], panel: pl.Scalar[pl.INDEX]):
            _ = pl.load(scale, [0, (panel % 2) * 16], [2, 16], target_memory=pl.Mem.Mat)

    after = _run(Before, logical_views=logical_views)
    assert len(_mx_loads(after)) == 1


def test_logical_mx_preserves_windows_and_narrowed_tile_valid_shape():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            a: pl.Tensor[[64, 4], pl.FP8E8M0, pl.MX_A_ZZ],
            b: pl.Tensor[[4, 64], pl.FP8E8M0, pl.MX_B_NN],
        ):
            _a = pl.load(a, [16, 2], [32, 2], valid_shape=[16, 2], target_memory=pl.Mem.Mat)
            _b = pl.load(b, [2, 16], [2, 32], target_memory=pl.Mem.Mat)

    result = _run(Before, logical_views=True)
    a, b = _mx_loads(result)
    assert isinstance(a.args[0].type, ir.TensorType)
    assert isinstance(b.args[0].type, ir.TensorType)
    assert _values(a.args[0].type.shape) == [64, 4]
    assert _values(b.args[0].type.shape) == [4, 64]
    assert _values(_elements(a.args[1])) == [16, 2]
    assert _values(_elements(b.args[1])) == [2, 16]
    # DMA covers a full aligned box; the tile's logical active region stays narrowed.
    assert _values(_elements(a.args[3])) == [32, 2]
    assert isinstance(a.type, ir.TileType)
    assert a.type.tile_view is not None
    assert _values(a.type.tile_view.valid_shape) == [16, 2]
    assert passes.legalize_mx_scale_tensor_views()(result) is result


@pytest.mark.parametrize(("source_n", "dma_n"), [(48, 16), (64, 32)])
def test_logical_mx_b_nn_padded_tail_loads_only_valid_boxes(source_n, dma_n):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(self, b: pl.Tensor[[4, source_n], pl.FP8E8M0, pl.MX_B_NN]):
            _ = pl.load(b, [0, 32], [4, 32], valid_shape=[4, 16], target_memory=pl.Mem.Mat)

    (load,) = _mx_loads(_run(Before, logical_views=True))
    assert _values(_elements(load.args[2])) == [4, 32]
    assert _values(_elements(load.args[3])) == [4, dma_n]
    assert isinstance(load.type, ir.TileType)
    assert _values(load.type.shape) == [4, 32]
    assert _values(load.type.get_effective_tile_view().valid_shape) == [4, 16]


@pytest.mark.parametrize("logical_views", [False, True])
def test_mx_a_nd_keeps_compact_rows_and_valid_row_tail(logical_views):
    """An unaligned expert base and a 7-row tail must not become 16-row boxes."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            scales: pl.Tensor[[37, 72], pl.FP8E8M0, pl.MX_A_ND],
            row_base: pl.Scalar[pl.INDEX],
        ):
            _ = pl.load(scales, [row_base, 2], [16, 70], valid_shape=[7, 70])

    result = _run(Before, logical_views=logical_views)
    scale_type = _layout_param(result, ir.TensorLayout.MX_A_ND)
    assert _values(scale_type.shape) == [37, 72]
    (load,) = _mx_loads(result)
    offsets = _elements(load.args[1])
    assert isinstance(offsets[0], ir.Var)
    assert _const(offsets[1]) == 2
    assert _values(_elements(load.args[2])) == [16, 70]
    assert _values(_elements(load.args[3])) == [7, 70]
    assert isinstance(load.type, ir.TileType)
    assert load.type.tile_view is not None
    assert load.type.memory_space == ir.MemorySpace.Mat
    assert load.type.tile_view.blayout == ir.TileLayout.row_major
    assert load.type.tile_view.slayout == ir.TileLayout.row_major
    assert load.type.tile_view.fractal == 32
    assert _values(load.type.tile_view.valid_shape) == [7, 70]


@pytest.mark.parametrize("logical_views", [False, True])
def test_mx_a_nd_accepts_dynamic_rows_and_materializes_row_major_strides(logical_views):
    rows = pl.dynamic("compact_rows")

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(self, scales: pl.Tensor[[rows, 72], pl.FP8E8M0, pl.MX_A_ND]):
            _ = pl.load(scales, [5, 0], [16, 72])

    result = passes.materialize_tensor_strides()(_run(Before, logical_views=logical_views))
    scale_type = _layout_param(result, ir.TensorLayout.MX_A_ND)
    assert len(scale_type.shape) == 2
    assert scale_type.tensor_view is not None
    assert _values(scale_type.tensor_view.stride) == [72, 1]
    restored = ir.deserialize(ir.serialize(result))
    ir.assert_structural_equal(result, restored)


@pytest.mark.parametrize("logical_views", [False, True])
@pytest.mark.parametrize("row_offset", [0, 5])
@pytest.mark.parametrize("explicit_valid", [False, True])
@pytest.mark.parametrize("physical_rows", [19, 37])
def test_mx_a_nd_clamps_dma_window_to_source_valid_rows(
    logical_views, row_offset, explicit_valid, physical_rows
):
    """Authored 32-row requests must not survive as out-of-bounds DMA windows."""
    requested_valid = [32, 72] if explicit_valid else None

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            scales: pl.Tensor[
                [physical_rows, 72],
                pl.FP8E8M0,
                pl.TensorView(layout=pl.MX_A_ND, valid_shape=[19, 72]),
            ],
        ):
            _ = pl.load(scales, [row_offset, 0], [32, 72], valid_shape=requested_valid, clamp=True)

    (load,) = _mx_loads(_run(Before, logical_views=logical_views))
    assert _values(_elements(load.args[2])) == [32, 72]
    assert _values(_elements(load.args[3])) == [19 - row_offset, 72]
    assert isinstance(load.type, ir.TileType)
    assert _values(load.type.shape) == [32, 72]
    assert load.type.tile_view is not None
    assert _values(load.type.tile_view.valid_shape) == [19 - row_offset, 72]


@pytest.mark.parametrize("logical_views", [False, True])
def test_mx_a_nd_rejects_incomplete_clamped_scale_pair(logical_views):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            scales: pl.Tensor[
                [19, 72],
                pl.FP8E8M0,
                pl.TensorView(layout=pl.MX_A_ND, valid_shape=[19, 71]),
            ],
        ):
            _ = pl.load(scales, [0, 0], [32, 72], clamp=True)

    # The request has 72 groups, but the valid GM source clips it to 71. Check
    # the effective DMA extent rather than accepting the aligned request alone.
    with pytest.raises(ValueError, match="MX_A_ND.*even group"):
        _run(Before, logical_views=logical_views)


@pytest.mark.parametrize("logical_views", [False, True])
@pytest.mark.parametrize("groups", [1, 71])
def test_mx_a_nd_rejects_incomplete_scale_pairs(groups, logical_views):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(self, scales: pl.Tensor[[37, groups], pl.FP8E8M0, pl.MX_A_ND]):
            _ = pl.load(scales, [5, 0], [16, groups])

    with pytest.raises(ValueError, match="MX_A_ND.*even group"):
        _run(Before, logical_views=logical_views)


@pytest.mark.parametrize("logical_views", [False, True])
def test_mx_a_nd_rejects_odd_group_offset(logical_views):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(self, scales: pl.Tensor[[37, 72], pl.FP8E8M0, pl.MX_A_ND]):
            _ = pl.load(scales, [5, 1], [16, 70])

    with pytest.raises(ValueError, match="MX_A_ND.*group.*multiple of 2"):
        _run(Before, logical_views=logical_views)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
