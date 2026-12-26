# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Backend inventory queries must reflect the selected target's actual registry."""

import pypto.language as pl
import pytest
from pypto import backend, ir


@pytest.mark.parametrize("target", [backend.BackendType.Ascend910, backend.BackendType.Ascend950])
def test_backend_inventory_is_a_snapshot_including_legacy_entries(target):
    selected = backend.get_backend_instance(target)
    names = selected.get_registered_op_names()
    assert names == sorted(set(names))
    for frontend in ("pld.tensor.get_async_event", "pld.tensor.put_async_event"):
        assert ir.is_op_registered(frontend)
        assert frontend not in names
    # The backend still contains historical spellings with no current IR
    # registration. The query must report these too, so an audit can distinguish
    # unreachable legacy emitters from operations that need conversion recipes.
    assert {name for name in names if not ir.is_op_registered(name)} == {
        "tile.assign",
        "tile.move_fp",
        "tile.partadd",
        "tile.partmax",
        "tile.partmin",
        "tile.print",
        "tile.selc",
        "tile.store_fp",
    }
    assert {"tile.load", "tile.store", "tile.matmul", "prefetch.wait", "pld.tile.remote_load"} <= set(names)

    names.clear()
    assert selected.get_registered_op_names()


def test_backend_inventory_preserves_architecture_exclusions():
    a2a3 = set(backend.get_backend_instance(backend.BackendType.Ascend910).get_registered_op_names())
    a5 = set(backend.get_backend_instance(backend.BackendType.Ascend950).get_registered_op_names())
    a5_only_ops = {
        ir.get_op(name).name
        for name in (
            "tile.matmul_mx",
            "tile.matmul_mx_acc",
            "tile.matmul_mx_bias",
            "tile.gemv_mx",
            "tile.gemv_mx_acc",
            "tile.gemv_mx_bias",
            "tile.bind_reserved_mat",
            "tile.bind_scale_addr",
            "tile.extract_into",
            "tile.quant",
            "system.get_buf",
            "system.rls_buf",
            "tile.tpush_to_aiv_direct",
            "tile.mark_remote_written",
            "pld.system.session_view",
            "pld.system.set_session_config",
            "pld.system.wait_event",
            "pld.tensor.put_async",
            "pld.tensor.get_async",
            "tile.tget_scale_addr",
            "tile.tquant_mx_raw",
            "tile.tmov_x2zz",
        )
    }
    assert a5_only_ops <= a5
    assert not a5_only_ops & a2a3
    assert a5 - a2a3 == a5_only_ops
    assert a2a3 <= a5
    assert {
        "pld.system.make_session",
        "pld.system.defer_wait_event",
        "pld.tile.get_async",
        "pld.tile.put_async",
    } <= a2a3


@pytest.mark.parametrize("target", [backend.BackendType.Ascend910, backend.BackendType.Ascend950])
def test_vec_layout_contracts(target):
    selected = backend.get_backend_instance(target)
    for name in (
        "tile.exp",
        "tile.sel",
        "tile.cast",
        "tile.mscatter",
        "tile.sort32",
        "tile.mgather",
        "tile.gather_compare",
        "tile.scatter",
        "tile.dequant",
        "tile.transpose_view",
        "tile.load",
        "tile.fillpad",
        "pld.tile.remote_load",
        "pld.system.make_session",
    ):
        assert selected.has_layout_contract(name), name
    assert selected.has_layout_contract("tile.quant") == (target == backend.BackendType.Ascend950)
    assert not selected.has_layout_contract("tile.matmul")
    assert not selected.has_layout_contract("unknown")

    span = ir.Span.unknown()
    vec = ir.MemorySpace.Vec
    matrix = ir.TileType([16, 32], pl.FP32, memory_space=vec)
    src = ir.Var("src", matrix, span)
    indices = ir.Var("idx", ir.TileType([16, 32], pl.INT32, memory_space=vec), span)
    tmp = ir.Var("tmp", indices.type, span)
    gather = ir.op.tile.gather(src, indices, tmp)
    (signature,) = selected.get_layout_contract(gather)
    assert all(slot.space == vec for slot, _ in signature)
    inputs = {slot.index: expr for slot, expr in signature if slot.is_input}
    assert selected.get_input_tile_layout("tile.gather", 0) is None
    assert selected.get_input_tile_layout("tile.gather", 1) == ir.TileLayout.row_major
    for i in (0, 1):
        expr = inputs[i]
        assert isinstance(expr, backend.LayoutOneOf)
        (pattern,) = expr.layouts
        assert pattern.blayout == ir.TileLayout.row_major
        assert pattern.slayout == ir.TileLayout.none_box
        assert pattern.fractal is None
    workspace = inputs[2]
    if target == backend.BackendType.Ascend950:
        assert isinstance(workspace, backend.LayoutAny) and workspace.reason.strip()
        assert selected.get_input_tile_layout("tile.gather", 2) is None
    else:
        assert isinstance(workspace, backend.LayoutOneOf)
        assert selected.get_input_tile_layout("tile.gather", 2) == ir.TileLayout.row_major

    # One physical row has no matrix pitch. A single valid row on a larger
    # allocation must retain the matrix requirement.
    for rows, orders in ((1, 2), (16, 1)):
        view = ir.TileView(valid_shape=[1, 32])
        tile = ir.Var("tile", ir.TileType([rows, 32], pl.FP32, tile_view=view, memory_space=vec), span)
        call = ir.op.tile.gather(tile, indices, tmp)
        (signature,) = selected.get_layout_contract(call)
        expr = next(expr for slot, expr in signature if slot.is_input and slot.index == 0)
        assert isinstance(expr, backend.LayoutOneOf) and len(expr.layouts) == orders

    transpose = ir.op.tile.transpose_view(src)
    (signature,) = selected.get_layout_contract(transpose)
    relation = next(expr for slot, expr in signature if not slot.is_input)
    assert isinstance(relation, backend.LayoutTransposeOf)
    assert relation.slot.is_input and relation.slot.index == 0
    quantized = ir.Var("quantized", ir.TileType([16, 32], pl.INT8, memory_space=vec), span)
    column = ir.TileType([16, 1], pl.FP32, memory_space=vec)
    scale = ir.Var("scale", column, span)
    dequant = ir.op.tile.dequant(quantized, scale, ir.Var("offset", column, span))
    (signature,) = selected.get_layout_contract(dequant)
    scale_order = next(expr for slot, expr in signature if slot.is_input and slot.index == 1)
    assert isinstance(scale_order, backend.LayoutOneOf)
    assert [(p.blayout, p.slayout, p.fractal) for p in scale_order.layouts] == [
        (ir.TileLayout.row_major, ir.TileLayout.none_box, None),
        (ir.TileLayout.col_major, ir.TileLayout.none_box, None),
    ]
    offset = next(expr for slot, expr in signature if slot.is_input and slot.index == 2)
    assert isinstance(offset, backend.LayoutSameAs) and offset.slot.index == 1
    assert selected.get_input_tile_layout("tile.dequant", 2) is None

    if target == backend.BackendType.Ascend950:
        data = ir.Var("data", ir.TileType([16, 64], pl.FP32, memory_space=vec), span)
        # Quant's offset must follow the DN scale. Dequant allows either order.
        assert selected.get_input_tile_layout("tile.quant", 2) == ir.TileLayout.col_major
        (signature,) = selected.get_layout_contract(ir.op.tile.quant(data, scale))
        assert {slot.index for slot, _ in signature if slot.is_input} == {0, 1}


@pytest.mark.parametrize("target", [backend.BackendType.Ascend910, backend.BackendType.Ascend950])
def test_scalar_positions_have_no_tile_order(target):
    selected = backend.get_backend_instance(target)
    span = ir.Span.unknown()
    matrix = ir.TileType([16, 32], pl.FP32, memory_space=ir.MemorySpace.Vec)
    src, carry = ir.Var("src", matrix, span), ir.Var("carry", matrix, span)
    for call, expected in ((ir.op.tile.adds(src, 1.0), {0}), (ir.op.tile.addsc(src, 1.0, carry), {0, 2})):
        (signature,) = selected.get_layout_contract(call)
        assert {slot.index for slot, _ in signature if slot.is_input} == expected
        for i in range(len(call.args)):
            order = ir.TileLayout.row_major if i in expected else None
            assert selected.get_input_tile_layout(call.op.name, i) == order


@pytest.mark.parametrize("target", [backend.BackendType.Ascend910, backend.BackendType.Ascend950])
def test_store_contract_uses_the_destination_order(target):
    selected = backend.get_backend_instance(target)
    span = ir.Span.unknown()
    src = ir.Var("src", ir.TileType([16, 32], pl.FP32, memory_space=ir.MemorySpace.Vec), span)
    assert selected.get_input_tile_layout("tile.store", 0) is None
    for layout, stride, expected in (
        (ir.TensorLayout.ND, [32, 1], ir.TileLayout.row_major),
        (ir.TensorLayout.DN, [1, 16], ir.TileLayout.col_major),
    ):
        view = ir.TensorView(stride=stride, layout=layout)
        dst = ir.Var("dst", ir.TensorType([16, 32], pl.FP32, tensor_view=view), span)
        (signature,) = selected.get_layout_contract(ir.op.tile.store(src, [0, 0], dst))
        ((slot, expr),) = signature
        assert slot.is_input and slot.index == 0 and slot.space == ir.MemorySpace.Vec
        assert isinstance(expr, backend.LayoutOneOf)
        (pattern,) = expr.layouts
        assert (pattern.blayout, pattern.slayout) == (expected, ir.TileLayout.none_box)


def test_cast_input_order_depends_on_fp4_geometry_only_on_a5():
    a2a3 = backend.get_backend_instance(backend.BackendType.Ascend910)
    a5 = backend.get_backend_instance(backend.BackendType.Ascend950)
    assert a2a3.get_input_tile_layout("tile.cast", 0) == ir.TileLayout.row_major
    assert a5.get_input_tile_layout("tile.cast", 0) is None
    for order in (ir.TileLayout.row_major, ir.TileLayout.col_major):
        view = ir.TileView(blayout=order, valid_shape=[32, 32])
        tile = ir.TileType([32, 32], pl.fp4e2m1x2, tile_view=view, memory_space=ir.MemorySpace.Vec)
        call = ir.op.tile.cast(ir.Var("src", tile, ir.Span.unknown()), pl.BF16)
        (signature,) = a5.get_layout_contract(call)
        assert {slot.is_input for slot, _ in signature} == {False, True}
        for _, expr in signature:
            assert isinstance(expr, backend.LayoutOneOf)
            (pattern,) = expr.layouts
            assert pattern.blayout == order


def test_mgather_mat_route_has_no_vec_slots():
    selected = backend.get_backend_instance(backend.BackendType.Ascend950)
    span = ir.Span.unknown()
    src = ir.Var("src", ir.TensorType([64, 32], pl.FP16), span)
    indices = ir.Var("idx", ir.TensorType([1, 16], pl.INT32), span)
    call = ir.op.tile.mgather(src, indices, target_memory=ir.MemorySpace.Mat)
    assert selected.has_layout_contract("tile.mgather")
    assert selected.get_layout_contract(call) == []


def test_a5_mx_scale_contract_requires_exact_fractal():
    selected = backend.get_backend_instance(backend.BackendType.Ascend950)
    span = ir.Span.unknown()
    src = ir.Var("src", ir.TileType([1, 32], pl.UINT8, memory_space=ir.MemorySpace.Vec), span)
    tmp = ir.Var("tmp", ir.TileType([1, 96], pl.UINT8, memory_space=ir.MemorySpace.Vec), span)
    call = ir.op.tile.tmov_x2zz(src, tmp, group_axis=1, dst_rows=16, dst_cols=2)
    (signature,) = selected.get_layout_contract(call)
    output = next(expr for slot, expr in signature if not slot.is_input)
    assert isinstance(output, backend.LayoutOneOf)
    (pattern,) = output.layouts
    assert (pattern.blayout, pattern.slayout) == (ir.TileLayout.row_major, ir.TileLayout.row_major)
    assert pattern.fractal == 32


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
