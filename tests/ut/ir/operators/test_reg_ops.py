# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""P0 register schemas validate independently of lowering and hardware."""

import pytest
from pypto import DataType, ir

SPAN = ir.Span.unknown()


def test_dynamic_active_mask_accepts_index_scalar():
    # Tail sizes arrive as scalar SSA values rather than compile-time constants.
    count = ir.Var("count", ir.ScalarType(DataType.INDEX), SPAN)
    result = call("active_mask", [count], lanes=64)
    assert reg_type(result).kind == ir.RegKind.MaskReg
    assert reg_type(result).lanes == 64


@pytest.mark.parametrize("active", [-1, 65])
def test_active_mask_rejects_out_of_range_constants(active):
    with pytest.raises(ValueError, match="active_lanes"):
        call("active_mask", [integer(active)], lanes=64)


@pytest.mark.parametrize("dtype", [DataType.INT32, DataType.UINT32, DataType.FP32])
def test_active_mask_rejects_non_index_scalar(dtype):
    count = ir.Var("count", ir.ScalarType(dtype), SPAN)
    with pytest.raises(ValueError, match="INDEX"):
        call("active_mask", [count], lanes=64)


def integer(value):
    return ir.ConstInt(value, DataType.INDEX, SPAN)


def typed_integer(value, dtype):
    return ir.ConstInt(value, dtype, SPAN)


def vec(lanes=64, dtype=DataType.FP32):
    return ir.Var("v", ir.RegType(lanes, dtype, ir.RegKind.VecReg), SPAN)


def mask(lanes=64):
    return ir.Var("m", ir.RegType(lanes, DataType.BOOL, ir.RegKind.MaskReg), SPAN)


def tile(size=128, memory=ir.MemorySpace.Vec, view=None):
    return ir.Var("t", ir.TileType([size], DataType.FP32, tile_view=view, memory_space=memory), SPAN)


def call(name, args=(), **kwargs):
    return ir.create_op_call(f"reg.{name}", list(args), kwargs, SPAN)


def reg_type(expr: ir.Expr) -> ir.RegType:
    assert isinstance(expr.type, ir.RegType)
    return expr.type


@pytest.mark.parametrize("dtype,lanes", [(DataType.UINT8, 256), (DataType.UINT16, 128), (DataType.INT32, 64)])
def test_duplicate_highest_preserves_vector(dtype, lanes):
    value = vec(lanes, dtype)
    for args in ([value], [value, mask(lanes)]):
        result = reg_type(call("duplicate_highest", args))
        assert result.dtype == dtype and result.lanes == lanes and result.kind == ir.RegKind.VecReg


def test_duplicate_highest_rejects_invalid_operands():
    with pytest.raises(ValueError, match="Expected VecReg"):
        call("duplicate_highest", [mask()])
    with pytest.raises(ValueError, match="Expected MaskReg"):
        call("duplicate_highest", [vec(), vec()])
    with pytest.raises(ValueError, match="Mask lane mismatch"):
        call("duplicate_highest", [vec(), mask(128)])
    for lanes in (1, 32, 128):
        with pytest.raises(ValueError, match="one full 256-byte register"):
            call("duplicate_highest", [vec(lanes)])


def test_mask_prefix_sum_returns_int32_vector():
    result = reg_type(call("mask_prefix_sum", [mask()]))
    assert result.dtype == DataType.INT32
    assert result.lanes == 64
    assert result.kind == ir.RegKind.VecReg


def test_mask_prefix_sum_rejects_wrong_lane_count():
    with pytest.raises(ValueError, match="64-lane mask"):
        call("mask_prefix_sum", [mask(128)])


def test_mask_prefix_sum_rejects_vector_input():
    with pytest.raises(ValueError, match="Expected MaskReg"):
        call("mask_prefix_sum", [vec(dtype=DataType.INT32)])


@pytest.mark.parametrize(
    "src,dst,attrs",
    [
        (DataType.FP32, DataType.BF16, {"rounding": "R", "saturate": False}),
        (DataType.BF16, DataType.FP32, {}),
    ],
)
def test_bf16_round_trip_conversion(src, dst, attrs):
    # Compressor pooling rounds before RMS, so FP16 is not a valid substitute.
    result = call("convert", [vec(dtype=src)], dtype=dst, **attrs)
    assert reg_type(result).dtype == dst
    assert reg_type(result).lanes == 64


@pytest.mark.parametrize("dtype", [DataType.FP4E2M1X2, DataType.FP4E1M2X2])
def test_packed_fp4_load_decode(dtype):
    src = ir.Var("src", ir.TileType([64], dtype, memory_space=ir.MemorySpace.Vec), SPAN)
    loaded = call("load", [src, integer(32)], lanes=32)
    assert reg_type(loaded).lanes == 32  # Packed byte carriers, not nibbles.
    assert reg_type(loaded).dtype == dtype
    decoded = call("convert", [loaded], dtype=DataType.BF16)
    assert reg_type(decoded).lanes == 64
    assert reg_type(decoded).dtype == DataType.BF16
    with pytest.raises(ValueError, match="capacity"):
        call("load", [src, integer(33)], lanes=32)
    with pytest.raises(ValueError, match="rounding"):
        call("convert", [loaded], dtype=DataType.BF16, rounding="R")


def test_e8m0_transfer_preserves_scale_type():
    scale = ir.Var("scale", ir.TileType([256], DataType.FP8E8M0, memory_space=ir.MemorySpace.Vec), SPAN)
    loaded = call("load", [scale, integer(0)], lanes=256)
    assert reg_type(loaded).dtype == DataType.FP8E8M0
    with pytest.raises(ValueError, match="Store dtype mismatch"):
        call("store", [scale, integer(0), vec(256, DataType.UINT8)])


def test_load_rejects_removed_dist():
    src = ir.Var("src", ir.TileType([64], DataType.FP4E2M1X2, memory_space=ir.MemorySpace.Vec), SPAN)
    with pytest.raises(ValueError, match="dist"):
        call("load", [src, integer(0)], lanes=64, dist="UNPK4_B8")


@pytest.mark.parametrize("shape", [[64], [1, 64]])
def test_hf8_load_and_conversion(shape):
    source = ir.Var("src", ir.TileType(shape, DataType.HF8, memory_space=ir.MemorySpace.Vec), SPAN)
    loaded = call("load", [source, integer(0)], lanes=64)
    converted = call("convert", [loaded, mask()], dtype=DataType.FP32)
    assert reg_type(converted).dtype == DataType.FP32


@pytest.mark.parametrize("rows,cols", [(16, 512), (32, 128)])
def test_row_plus_one_store_physical_bounds(rows, cols):
    view = ir.TileView(
        blayout=ir.TileLayout.col_major,
        slayout=ir.TileLayout.row_major,
        fractal=512,
        compact=ir.CompactMode.row_plus_one,
    )
    dst = ir.Var(
        "dst", ir.TileType([rows, cols], DataType.BF16, tile_view=view, memory_space=ir.MemorySpace.Vec), SPAN
    )
    # Final logical row, final eight panels: the extent exceeds the logical
    # element count, but fits in the padded allocation without touching padding.
    offset = (rows - 1) * 16 + (cols - 128) * (rows + 1)
    value = vec(128, dtype=DataType.BF16)
    stored = call("store", [dst, integer(offset), value], block_stride=rows + 1)
    stored_type = stored.type
    assert isinstance(stored_type, ir.TileType)
    assert stored_type.tile_view is not None
    assert stored_type.tile_view.compact == ir.CompactMode.row_plus_one
    with pytest.raises(ValueError, match="padding"):
        call("store", [dst, integer(0), value], block_stride=rows)
    with pytest.raises(ValueError, match="padding"):
        call("store", [dst, integer(rows * 16), value], block_stride=rows + 1)
    with pytest.raises(ValueError, match="capacity"):
        call("store", [dst, integer(offset + (rows + 1) * 16), value], block_stride=rows + 1)
    assert reg_type(call("load", [dst, integer(0)], lanes=64)).lanes == 64
    with pytest.raises(ValueError, match="padding"):
        call("load", [dst, integer((rows - 1) * 16)], lanes=64)


@pytest.mark.parametrize("dtype,block", [(DataType.FP8E4M3FN, 32), (DataType.BF16, 16), (DataType.FP32, 8)])
@pytest.mark.parametrize("padded", [False, True])
def test_physical_nz_access(dtype, block, padded):
    pitch = 17 if padded else 16
    view = ir.TileView(
        blayout=ir.TileLayout.col_major,
        slayout=ir.TileLayout.row_major,
        compact=ir.CompactMode.row_plus_one if padded else ir.CompactMode.null,
    )
    buf = ir.Var(
        "buf", ir.TileType([16, 8 * block], dtype, tile_view=view, memory_space=ir.MemorySpace.Vec), SPAN
    )
    lanes = block * 8
    value = vec(lanes, dtype)
    for row in range(16):
        offset = row * block
        load = call("load", [buf, integer(offset)], lanes=lanes, block_stride=pitch)
        store = call("store", [buf, integer(offset), value], block_stride=pitch)
        for op in (load, store):
            effect = ir.get_reg_memory_effect(op)
            assert effect["begin"] == offset
            assert effect["end"] == (row + 7 * pitch + 1) * block
    # A contiguous vector in the first panel is legal, even with a padded pitch.
    call("store", [buf, integer(0), value])
    with pytest.raises(ValueError, match="aligned"):
        call("store", [buf, integer(1), value], block_stride=pitch)
    with pytest.raises(ValueError, match="capacity"):
        call("store", [buf, integer(pitch * block), value], block_stride=pitch)
    if padded:
        for op in ("load", "store"):
            args = [buf, integer(0)] + ([value] if op == "store" else [])
            kwargs = {"lanes": lanes} if op == "load" else {}
            with pytest.raises(ValueError, match="padding"):
                call(op, args, block_stride=16, **kwargs)


@pytest.mark.parametrize("options", [{"start_offset": 16}, {"valid_shape": [15, 128]}, {"stride": [128, 1]}])
def test_physical_nz_rejects_unsupported_views(options):
    view = ir.TileView(blayout=ir.TileLayout.col_major, slayout=ir.TileLayout.row_major, **options)
    buf = ir.Var(
        "buf", ir.TileType([16, 128], DataType.BF16, tile_view=view, memory_space=ir.MemorySpace.Vec), SPAN
    )
    with pytest.raises(ValueError, match="full 2D"):
        call("load", [buf, integer(0)], lanes=128, block_stride=16)
    with pytest.raises(ValueError, match="full 2D"):
        call("store", [buf, integer(0), vec(128, DataType.BF16)], block_stride=16)


@pytest.mark.parametrize("start_offset", [None, 0])
def test_row_plus_one_panel_geometry(start_offset):
    view = ir.TileView(
        start_offset=start_offset,
        blayout=ir.TileLayout.col_major,
        slayout=ir.TileLayout.row_major,
        fractal=512,
        compact=ir.CompactMode.row_plus_one,
    )
    # Each NZ panel row occupies 32 bytes.
    assert ir.TileType([16, 8], DataType.FP32, tile_view=view, memory_space=ir.MemorySpace.Vec)
    assert ir.TileType([16, 16], DataType.BF16, tile_view=view, memory_space=ir.MemorySpace.Vec)
    for shape, dtype in (
        ([16, 7], DataType.FP32),
        ([15, 8], DataType.FP32),
        ([16, 15], DataType.BF16),
        ([15, 16], DataType.BF16),
        ([16, 16], DataType.FP8E4M3FN),
    ):
        with pytest.raises(ValueError, match="RowPlusOne"):
            ir.TileType(shape, dtype, tile_view=view, memory_space=ir.MemorySpace.Vec)
    with pytest.raises(ValueError, match="RowPlusOne"):
        ir.TileType([16, 16], DataType.BF16, tile_view=view, memory_space=ir.MemorySpace.Mat)


@pytest.mark.parametrize("dtype", [DataType.FP32, DataType.BF16, DataType.FP8E4M3FN])
@pytest.mark.parametrize("stride", [[128, 1], [256, 1]])
def test_row_plus_one_rejects_explicit_stride(dtype, stride):
    view = ir.TileView(
        stride=stride,
        blayout=ir.TileLayout.col_major,
        slayout=ir.TileLayout.row_major,
        fractal=512,
        compact=ir.CompactMode.row_plus_one,
    )
    with pytest.raises(ValueError, match="RowPlusOne.*stride"):
        ir.TileType([16, 128], dtype, tile_view=view, memory_space=ir.MemorySpace.Vec)


@pytest.mark.parametrize("start_offset", [1, 16, -1, "dynamic"])
@pytest.mark.parametrize("dtype", [DataType.BF16, DataType.FP32])
def test_row_plus_one_rejects_nonzero_view_origin(start_offset, dtype):
    if start_offset == "dynamic":
        start_offset = ir.Var("origin", ir.ScalarType(DataType.INDEX), SPAN)
    view = ir.TileView(
        start_offset=start_offset,
        blayout=ir.TileLayout.col_major,
        slayout=ir.TileLayout.row_major,
        fractal=512,
        compact=ir.CompactMode.row_plus_one,
    )
    # A nonzero origin would shift the logical rows relative to panel padding.
    with pytest.raises(ValueError, match="RowPlusOne.*start_offset"):
        ir.TileType([16, 16], dtype, tile_view=view, memory_space=ir.MemorySpace.Vec)


def test_broadcast_one_lane_register_reduction():
    reduced = call("reduce_sum", [vec(), mask()], reassoc=True)
    assert reg_type(reduced).lanes == 1
    result = call("broadcast", [reduced], lanes=64, dtype=DataType.FP32)
    assert reg_type(result).lanes == 64
    with pytest.raises(ValueError, match="one.lane|single.lane"):
        call("broadcast", [vec()], lanes=64, dtype=DataType.FP32)
    with pytest.raises(ValueError, match="dtype mismatch"):
        call("broadcast", [reduced], lanes=64, dtype=DataType.INT32)


def test_fp8_conversion_can_store_directly_or_reinterpret_as_bytes():
    fp8 = DataType.FP8E4M3FN
    converted = call("convert", [vec()], dtype=fp8, rounding="R", saturate=False)
    fp8_tile = ir.Var("fp8", ir.TileType([64], fp8, memory_space=ir.MemorySpace.Vec), SPAN)
    loaded = call("load", [fp8_tile, integer(0)], lanes=64)
    assert reg_type(loaded).dtype == fp8
    assert reg_type(call("convert", [loaded], dtype=DataType.FP32)).lanes == 64
    stored = call("store", [fp8_tile, integer(0), converted])
    ir.assert_structural_equal(stored.type, fp8_tile.type)
    as_bytes = call("interpret_cast", [converted], dtype=DataType.UINT8)
    assert reg_type(as_bytes).dtype == DataType.UINT8
    assert reg_type(as_bytes).lanes == 64


def test_load_store_type_alias_and_effect():
    src = tile()
    loaded = call("load", [src, integer(8)], lanes=64)
    assert reg_type(loaded).lanes == 64
    stored = call("store", [src, integer(8), loaded])
    ir.assert_structural_equal(stored.type, src.type)
    assert ir.get_reg_op_spec("reg.store")["output_reuses_input_arg"] == 0
    assert ir.get_op_arg_effect("reg.store", 0) == ir.ArgEffect.Write
    effect = ir.get_reg_memory_effect(stored)
    assert effect["target"] is src
    assert effect["begin"] == 8 and effect["end"] == 72
    assert effect["access"] == ir.ArgEffect.Write
    assert effect["mask"] is None


@pytest.mark.parametrize("name", ["add", "sub", "mul", "div", "minimum", "maximum"])
def test_binary_schema(name):
    result = call(name, [vec(), vec(), mask()], pmode="zero")
    assert reg_type(result).lanes == 64
    with pytest.raises(ValueError, match="lane|shape"):
        call(name, [vec(), vec(32)])
    with pytest.raises(ValueError, match="dtype"):
        call(name, [vec(), vec(dtype=DataType.INT32)])
    with pytest.raises(ValueError, match="VecReg"):
        call(name, [vec(), tile()])
    with pytest.raises(ValueError, match="pmode"):
        call(name, [vec(), vec()], pmode="merge")


def test_xor_merge_requires_explicit_mask_and_is_xor_only():
    x = vec(256, DataType.UINT8)
    args = [x, x, mask(256)]
    result = reg_type(call("bitwise_xor", args, pmode="merge"))
    assert result.lanes == 256 and result.dtype == DataType.UINT8
    with pytest.raises(ValueError, match="requires a mask"):
        call("bitwise_xor", [x, x], pmode="merge")
    with pytest.raises(ValueError, match="pmode"):
        call("bitwise_xor", args, pmode="unknown")
    for name in ("bitwise_and", "bitwise_or", "shift_left", "shift_right"):
        with pytest.raises(ValueError, match="pmode"):
            call(name, args, pmode="merge")


@pytest.mark.parametrize(
    "name,args,kwargs",
    [
        ("mask_not", [mask()], {}),
        ("mask_or", [mask(), mask()], {}),
        ("broadcast", [typed_integer(7, DataType.INT32)], {"lanes": 64, "dtype": DataType.INT32}),
    ],
)
def test_optional_control_mask_validation(name, args, kwargs):
    result = reg_type(call(name, [*args, mask()], **kwargs))
    assert result.lanes == 64
    assert result.kind == (ir.RegKind.VecReg if name == "broadcast" else ir.RegKind.MaskReg)
    with pytest.raises(ValueError, match="Expected MaskReg"):
        call(name, [*args, vec()], **kwargs)
    with pytest.raises(ValueError, match="lane"):
        call(name, [*args, mask(128)], **kwargs)
    with pytest.raises(ValueError, match="operand count"):
        call(name, [*args, mask(), mask()], **kwargs)


def test_mask_compare_select_convert_and_generators():
    full = call("full_mask", lanes=64)
    active = call("active_mask", [integer(32)], lanes=64)
    for name in ("mask_and", "mask_or", "mask_xor"):
        assert reg_type(call(name, [full, active])).kind == ir.RegKind.MaskReg
    assert reg_type(call("mask_not", [active])).kind == ir.RegKind.MaskReg
    compared = call("compare", [vec(), vec(), full], predicate="lt")
    assert reg_type(compared).kind == ir.RegKind.MaskReg
    assert reg_type(call("select", [compared, vec(), vec()])).dtype == DataType.FP32
    assert (
        reg_type(call("convert", [vec()], dtype=DataType.FP16, rounding="R", saturate=False)).dtype
        == DataType.FP16
    )
    assert (
        reg_type(call("broadcast", [typed_integer(2, DataType.INT32)], lanes=64, dtype=DataType.INT32)).lanes
        == 64
    )
    assert (
        reg_type(
            call(
                "index_gen",
                [typed_integer(0, DataType.INT32)],
                lanes=64,
                dtype=DataType.INT32,
                order="ascending",
            )
        ).lanes
        == 64
    )
    with pytest.raises(ValueError, match="dtype"):
        call("broadcast", [integer(2)], lanes=64, dtype=DataType.INT32)
    with pytest.raises(ValueError, match="dtype"):
        call(
            "index_gen",
            [ir.ConstFloat(0.5, DataType.FP32, SPAN)],
            lanes=64,
            dtype=DataType.INT32,
            order="ascending",
        )
    with pytest.raises(ValueError, match="active_lanes"):
        call("active_mask", [integer(65)], lanes=64)
    with pytest.raises(ValueError, match="predicate"):
        call("compare", [vec(), vec(), full], predicate="bad")


@pytest.mark.parametrize("offset,lanes", [(-1, 64), (100, 64), (0, 0)])
def test_access_bounds(offset, lanes):
    with pytest.raises(ValueError):
        call("load", [tile(), integer(offset)], lanes=lanes)


@pytest.mark.parametrize("dynamic_valid", [False, True])
def test_dynamic_memory_operands_pass_through(dynamic_valid):
    dynamic = ir.Var("dynamic", ir.ScalarType(DataType.INDEX), SPAN)
    view = ir.TileView([dynamic if dynamic_valid else 32], [1], integer(0))
    # Physical storage remains contiguous. Dynamic validity or access offsets
    # are user-managed; only fully static intervals are checked for bounds.
    target = tile(view=view)
    offset = integer(0) if dynamic_valid else dynamic
    call("load", [target, offset], lanes=64)
    call("store", [target, offset, vec()])


def test_reject_nonvec_and_noncontiguous_and_uninitialized():
    with pytest.raises(ValueError, match="Vec"):
        call("load", [tile(memory=ir.MemorySpace.Mat), integer(0)], lanes=64)
    view = ir.TileView([128], [2], integer(0))
    with pytest.raises(ValueError, match="contiguous"):
        call("load", [tile(view=view), integer(0)], lanes=64)
    view = ir.TileView([32], [1], integer(0))
    with pytest.raises(ValueError, match="initializ|valid"):
        call("load", [tile(view=view), integer(0)], lanes=64)
    # A mask never relaxes destination capacity.
    with pytest.raises(ValueError, match="capacity|bounds"):
        call("store", [tile(32), integer(0), vec(), mask()])


_COMPARE_DTYPES = {
    DataType.FP16,
    DataType.BF16,
    DataType.INT8,
    DataType.INT16,
    DataType.FP32,
    DataType.INT32,
    DataType.UINT8,
    DataType.UINT16,
    DataType.UINT32,
}


@pytest.mark.parametrize(
    "dtype",
    [
        DataType.FP16,
        DataType.BF16,
        DataType.FP32,
        DataType.INT8,
        DataType.UINT8,
        DataType.INT16,
        DataType.UINT16,
        DataType.INT32,
        DataType.UINT32,
        DataType.INT64,
        DataType.UINT64,
        DataType.INT4,
        DataType.FP8E4M3FN,
        DataType.INDEX,
    ],
)
@pytest.mark.parametrize("name", ["add", "sub", "mul", "div", "minimum", "maximum", "compare", "select"])
def test_dtype_matrix(name, dtype):
    v = vec(dtype=dtype)
    rejected = (
        dtype
        not in {
            DataType.FP16,
            DataType.BF16,
            DataType.FP32,
            DataType.INT8,
            DataType.UINT8,
            DataType.INT16,
            DataType.UINT16,
            DataType.INT32,
            DataType.UINT32,
        }
        or (name == "mul" and dtype in (DataType.INT8, DataType.UINT8))
        or (name == "div" and dtype in (DataType.BF16, DataType.INT8, DataType.UINT8))
        or (name == "compare" and dtype not in _COMPARE_DTYPES)
    )

    def construct():
        if name == "compare":
            return call(name, [v, v, mask()], predicate="eq")
        if name == "select":
            return call(name, [mask(), v, v])
        return call(name, [v, v])

    if rejected:
        with pytest.raises(ValueError, match="dtype|FP16|BF16"):
            construct()
    else:
        assert reg_type(construct()).lanes == 64


@pytest.mark.parametrize(
    "name,args",
    [
        ("mask_and", [mask(), vec()]),
        ("mask_or", [mask(), mask(32)]),
        ("mask_xor", [vec(), vec()]),
        ("mask_not", [vec()]),
        ("compare", [vec(), vec(), mask(32)]),
        ("select", [mask(32), vec(), vec()]),
        ("store", [tile(), integer(0), vec(), mask(32)]),
    ],
)
def test_mask_kind_lane_rejections(name, args):
    with pytest.raises(ValueError):
        call(name, args, **({"predicate": "eq"} if name == "compare" else {}))


@pytest.mark.parametrize(
    "src,dst,attrs",
    [
        (DataType.FP16, DataType.FP32, {}),
        (DataType.FP32, DataType.FP16, {"rounding": "R", "saturate": False}),
        (DataType.FP32, DataType.INT32, {"rounding": "Z", "saturate": True}),
        (DataType.INT32, DataType.FP32, {}),
        (DataType.INT8, DataType.FP16, {}),
        (DataType.INT8, DataType.INT16, {}),
        (DataType.INT16, DataType.INT32, {}),
        (DataType.UINT8, DataType.UINT16, {}),
        (DataType.UINT16, DataType.UINT32, {}),
        (DataType.INT32, DataType.INT8, {"saturate": False}),
    ],
)
def test_convert_whitelist(src, dst, attrs):
    assert reg_type(call("convert", [vec(dtype=src)], dtype=dst, **attrs)).dtype == dst


@pytest.mark.parametrize(
    "dst,rounding",
    [(DataType.FP16, "R"), (DataType.BF16, "R"), (DataType.INT16, "Z"), (DataType.INT32, "Z")],
)
def test_convert_with_source_mask(dst, rounding):
    result = call("convert", [vec(128), mask(128)], dtype=dst, rounding=rounding, saturate=True)
    assert reg_type(result).dtype == dst
    assert reg_type(result).lanes == 128


@pytest.mark.parametrize(
    "source,predicate,dst,diagnostic",
    [
        (vec(), vec(), DataType.INT32, "Expected MaskReg"),
        (vec(), mask(32), DataType.INT32, "Mask lane mismatch"),
        (vec(), mask(), DataType.UINT32, "Unsupported convert dtype pair"),
        (vec(dtype=DataType.FP4E2M1X2), mask(32), DataType.BF16, "Mask lane mismatch"),
    ],
)
def test_convert_rejects_invalid_masks(source, predicate, dst, diagnostic):
    with pytest.raises(ValueError, match=diagnostic):
        call("convert", [source, predicate], dtype=dst)


@pytest.mark.parametrize(
    "src,dst,attrs",
    [
        (DataType.BF16, DataType.FP32, {"rounding": "R"}),
        (DataType.UINT32, DataType.FP32, {}),
        (DataType.INT32, DataType.UINT32, {}),
        (DataType.FP32, DataType.FP16, {"rounding": "R"}),
        (DataType.FP32, DataType.FP16, {"rounding": "F", "saturate": False}),
        (DataType.FP16, DataType.FP32, {"rounding": "R"}),
        (DataType.INT32, DataType.INT8, {"saturate": True}),
        (DataType.INT16, DataType.INT8, {"saturate": True}),
        (DataType.INT32, DataType.FP32, {"saturate": False}),
        (DataType.FP16, DataType.INT32, {"rounding": "Z", "saturate": False}),
        (DataType.FP16, DataType.BF16, {"rounding": "R", "saturate": False}),
        (DataType.BF16, DataType.FP16, {"rounding": "R"}),
        (DataType.INT32, DataType.INT16, {}),
        (DataType.FP32, DataType.BF16, {"rounding": "H", "saturate": True}),
    ],
)
def test_convert_rejects_unapproved_pairs_and_attributes(src, dst, attrs):
    with pytest.raises(ValueError):
        call("convert", [vec(dtype=src)], dtype=dst, **attrs)


@pytest.mark.parametrize("name", ["compare", "compares"])
def test_integer_comparison_rejects_ordered_predicate(name):
    value = vec(dtype=DataType.INT16)
    rhs = value if name == "compare" else ir.ConstInt(1, DataType.INT16, SPAN)
    with pytest.raises(ValueError, match="Invalid compare predicate"):
        call(name, [value, rhs, mask()], predicate="one")


@pytest.mark.parametrize("name", ["reduce_sum", "reduce_max", "reduce_min"])
@pytest.mark.parametrize(("group_size", "groups"), [(8, 8), (16, 4), (32, 2), (64, 1)])
def test_grouped_reduction_result_lane_count(name, group_size, groups):
    # The result carries one lane per group; codegen turns that into PTOAS
    # `group = <count>`, which is the group COUNT and not its width.
    kwargs = {"group_size": group_size}
    if name == "reduce_sum":
        kwargs["reassoc"] = True
    result = reg_type(call(name, [vec(), mask()], **kwargs))
    assert result.lanes == groups
    assert result.dtype == DataType.FP32


@pytest.mark.parametrize("group_size", [0, -8, 4, 24, 128])
def test_grouped_reduction_rejects_unexecutable_group_geometry(group_size):
    # 4 asks for 16 groups, beyond the 1/2/4/8 A5 can lay out; 24 and 128 do
    # not divide 64 lanes; 0 and -8 are not group widths at all.
    with pytest.raises(ValueError):
        call("reduce_max", [vec(), mask()], group_size=group_size)


def test_group_broadcast_expands_group_slots():
    groups = vec(lanes=2)
    assert reg_type(call("group_broadcast", [groups], lanes=64)).lanes == 64


@pytest.mark.parametrize(("source_lanes", "lanes"), [(2, 63), (3, 64), (16, 64)])
def test_group_broadcast_rejects_mismatched_geometry(source_lanes, lanes):
    # The group count must divide the result width, and must itself be an
    # executable group count: 3 and 16 are neither.
    with pytest.raises(ValueError):
        call("group_broadcast", [vec(lanes=source_lanes)], lanes=lanes)


def test_effect_snapshot_view_root_mask_and_unknown_interval():
    base = ir.Var("base", ir.PtrType(), SPAN)
    memref = ir.MemRef(base, 64, 1024, SPAN)
    view = ir.TileView([128], [1], integer(16))
    target = ir.Var("dst", ir.TileType([128], DataType.FP32, memref, view, ir.MemorySpace.Vec), SPAN)
    m = mask()
    effect = ir.get_reg_memory_effect(call("store", [target, integer(8), vec(), m]))
    assert effect["root"] is base
    assert (effect["begin"], effect["end"]) == (40, 104)
    assert effect["mask"] is m
    dynamic = ir.Var("offset", ir.ScalarType(DataType.INDEX), SPAN)
    effect = ir.get_reg_memory_effect(call("load", [target, dynamic], lanes=64))
    assert effect["access"] == ir.ArgEffect.Read
    assert effect["begin"] is None and effect["end"] is None


@pytest.mark.parametrize("capacity,lanes", [(119, 64), (128, 63)])
def test_block_strided_load_requires_capacity_for_whole_blocks(capacity, lanes):
    src = ir.Var("src", ir.TileType([capacity], DataType.FP32, memory_space=ir.MemorySpace.Vec), SPAN)
    with pytest.raises(ValueError, match="capacity bounds|whole 32-byte blocks"):
        call("load", [src, integer(0)], lanes=lanes, block_stride=2)


def test_block_strided_load_checks_only_accessed_valid_shape():
    view = ir.TileView([8, 8], [16, 1], integer(0))
    src = ir.Var(
        "src", ir.TileType([8, 16], DataType.FP32, tile_view=view, memory_space=ir.MemorySpace.Vec), SPAN
    )
    assert reg_type(call("load", [src, integer(0)], lanes=64, block_stride=2)).lanes == 64
    with pytest.raises(ValueError, match="valid_shape"):
        call("load", [src, integer(1)], lanes=64, block_stride=2)


@pytest.mark.parametrize("dtype", [DataType.FP32, DataType.UINT32])
def test_repeat_block_reads_one_complete_block(dtype):
    src = ir.Var("src", ir.TileType([24], dtype, memory_space=ir.MemorySpace.Vec), SPAN)
    for offset in (8, 16):
        loaded = call("load", [src, integer(offset)], lanes=64, repeat_block=True)
        assert (reg_type(loaded).dtype, reg_type(loaded).lanes) == (dtype, 64)
        effect = ir.get_reg_memory_effect(loaded)
        assert effect["access"] == ir.ArgEffect.Read
        assert (effect["begin"], effect["end"]) == (offset, offset + 8)
    short = ir.Var("short", ir.TileType([23], dtype, memory_space=ir.MemorySpace.Vec), SPAN)
    with pytest.raises(ValueError, match="capacity bounds"):
        call("load", [short, integer(16)], lanes=64, repeat_block=True)
    with pytest.raises(ValueError, match="32-byte aligned"):
        call("load", [src, integer(9)], lanes=64, repeat_block=True)


def test_repeat_block_respects_view_and_allocation():
    base = ir.Var("base", ir.PtrType(), SPAN)

    def load(byte_offset=16, size=48, valid=10):
        memref = ir.MemRef(base, byte_offset, size, SPAN)
        view = ir.TileView([valid], [1], integer(2))
        src = ir.Var("src", ir.TileType([10], DataType.UINT32, memref, view, ir.MemorySpace.Vec), SPAN)
        return call("load", [src, integer(2)], lanes=64, repeat_block=True)

    # The first address is 16 bytes + (2 + 2) * 4 bytes. Only the final
    # address needs block alignment. The read ends at the allocation boundary.
    effect = ir.get_reg_memory_effect(load())
    assert effect["root"] is base
    assert (effect["begin"], effect["end"]) == (8, 16)
    with pytest.raises(ValueError, match="32-byte aligned"):
        load(byte_offset=12)
    with pytest.raises(ValueError, match="root capacity"):
        load(size=47)
    with pytest.raises(ValueError, match="valid_shape"):
        load(valid=9)


def test_repeat_block_rejects_invalid_load_modes():
    with pytest.raises(ValueError, match="block_stride"):
        call("load", [tile(), integer(0)], lanes=64, repeat_block=True, block_stride=1)
    with pytest.raises(ValueError, match="repeat_block"):
        call("load", [tile(), integer(0)], lanes=32, repeat_block=True)
    signed = ir.Var("signed", ir.TileType([64], DataType.INT32, memory_space=ir.MemorySpace.Vec), SPAN)
    with pytest.raises(ValueError, match="FP32 or UINT32"):
        call("load", [signed, integer(0)], lanes=64, repeat_block=True)
    dynamic = ir.Var("offset", ir.ScalarType(DataType.INDEX), SPAN)
    with pytest.raises(ValueError, match="static integer"):
        call("load", [tile(), dynamic], lanes=64, repeat_block=True)


@pytest.mark.parametrize("offset, end", [(256, 2304), (2560, 4608)])
def test_fp8_scale_load_bounds(offset, end):
    # Eight records have 256 payload bytes and 32 scale bytes each. Dependencies
    # span the intervening payloads up to the last byte of the eighth scale.
    def load(size, lanes=256):
        src = ir.Var("src", ir.TileType([size], DataType.FP8E4M3FN, memory_space=ir.MemorySpace.Vec), SPAN)
        return call("load", [src, integer(offset)], lanes=lanes, block_stride=9)

    loaded = load(end)
    assert (reg_type(loaded).dtype, reg_type(loaded).lanes) == (DataType.FP8E4M3FN, 256)
    effect = ir.get_reg_memory_effect(loaded)
    assert (effect["begin"], effect["end"]) == (offset, end)
    with pytest.raises(ValueError, match="capacity bounds"):
        load(end - 1)
    with pytest.raises(ValueError, match="256 lanes"):
        load(end, lanes=255)


@pytest.mark.parametrize("base, origin, offset", [(1, 0, 256), (0, 1, 256), (0, 0, 255)])
def test_fp8_scale_load_checks_effective_address(base, origin, offset):
    memref = ir.MemRef(ir.Var("base", ir.PtrType(), SPAN), base, 4608, SPAN)
    view = ir.TileView([2304], [1], integer(origin))
    src = ir.Var("src", ir.TileType([2304], DataType.FP8E4M3FN, memref, view, ir.MemorySpace.Vec), SPAN)
    with pytest.raises(ValueError, match="32-byte aligned"):
        call("load", [src, integer(offset)], lanes=256, block_stride=9)


@pytest.mark.parametrize("dtype", [DataType.FP8E5M2, DataType.FP4E2M1X2, DataType.FP4E1M2X2])
def test_encoded_loads_accept_block_stride(dtype):
    src = ir.Var("src", ir.TileType([2304], dtype, memory_space=ir.MemorySpace.Vec), SPAN)
    loaded = call("load", [src, integer(256)], lanes=256, block_stride=9)
    assert reg_type(loaded).dtype == dtype


def test_schema_fixture_declares_scope_and_future_emitter():
    for name in ("load", "store", "add", "full_mask", "mask_not", "convert"):
        spec = ir.get_reg_op_spec(f"reg.{name}")
        assert spec["requires_reg_scope"] is True
        assert spec["emitter"].startswith("pto.vmi.")


@pytest.mark.parametrize(
    "name,args",
    [("store", [tile(), integer(0), vec()]), ("mask_not", [mask()]), ("select", [mask(), vec(), vec()])],
)
def test_ops_without_attributes_reject_unknown_kwargs(name, args):
    with pytest.raises(ValueError, match="pmode|keyword|attribute"):
        call(name, args, pmode="zero")


def test_index_gen_rejects_bf16_during_type_deduction():
    # This must fail at construction, without a backend or PTOCodegen instance.
    with pytest.raises(ValueError, match="index_gen.*BF16|BF16.*VCI"):
        call("index_gen", [ir.ConstFloat(0.0, DataType.BF16, SPAN)], lanes=64, dtype=DataType.BF16)


_INTEGER_DTYPES = {
    DataType.INT8,
    DataType.UINT8,
    DataType.INT16,
    DataType.UINT16,
    DataType.INT32,
    DataType.UINT32,
}
_FLOAT_DTYPES = {DataType.FP16, DataType.FP32}
_ORDINARY_DTYPES = _INTEGER_DTYPES | _FLOAT_DTYPES
_WIDE_DTYPES = _ORDINARY_DTYPES - {DataType.INT8, DataType.UINT8}
_COMPUTE_DTYPES = {
    "abs": _FLOAT_DTYPES | {DataType.BF16, DataType.INT8, DataType.INT16, DataType.INT32},
    "neg": _ORDINARY_DTYPES,
    "relu": _FLOAT_DTYPES | {DataType.INT32},
    "exp": _FLOAT_DTYPES,
    "log": _FLOAT_DTYPES,
    "sqrt": _FLOAT_DTYPES,
    "bitwise_not": _ORDINARY_DTYPES,
    "bitwise_and": _INTEGER_DTYPES,
    "bitwise_or": _INTEGER_DTYPES,
    "bitwise_xor": _INTEGER_DTYPES,
    "shift_left": _INTEGER_DTYPES,
    "shift_right": _INTEGER_DTYPES,
    "adds": _ORDINARY_DTYPES | {DataType.BF16},
    "muls": _WIDE_DTYPES,
    "maximums": _ORDINARY_DTYPES | {DataType.BF16},
    "minimums": _ORDINARY_DTYPES | {DataType.BF16},
    "shift_lefts": _INTEGER_DTYPES,
    "shift_rights": _INTEGER_DTYPES,
    "compares": _COMPARE_DTYPES,
    "gather_lanes": _ORDINARY_DTYPES,
    "reduce_sum": _WIDE_DTYPES,
    "reduce_max": _WIDE_DTYPES,
    "reduce_min": _WIDE_DTYPES,
}
_DTYPE_CANDIDATES = [
    DataType.FP16,
    DataType.BF16,
    DataType.FP32,
    DataType.INT8,
    DataType.UINT8,
    DataType.INT16,
    DataType.UINT16,
    DataType.INT32,
    DataType.UINT32,
    DataType.INT64,
    DataType.UINT64,
    DataType.INT4,
    DataType.HF8,
    DataType.FP8E8M0,
    DataType.FP8E4M3FN,
    DataType.FP8E5M2,
    DataType.FP4E2M1X2,
    DataType.FP4E1M2X2,
    DataType.INDEX,
]


def _construct_compute(name, dtype):
    value = vec(dtype=dtype)
    m = mask()
    if name in ("abs", "neg", "relu", "exp", "log", "sqrt", "bitwise_not"):
        return call(name, [value, m])
    if name in ("bitwise_and", "bitwise_or", "bitwise_xor", "shift_left", "shift_right"):
        return call(name, [value, value, m])
    if name.startswith("reduce_"):
        return call(name, [value, m], **({"reassoc": True} if name == "reduce_sum" else {}))
    if name == "gather_lanes":
        index_dtype = {8: DataType.UINT8, 16: DataType.UINT16, 32: DataType.UINT32}.get(
            dtype.get_bit(), DataType.UINT32
        )
        return call(name, [value, vec(dtype=index_dtype)])
    scalar_dtype = DataType.INT16 if name in ("shift_lefts", "shift_rights") else dtype
    scalar = ir.Var("scalar", ir.ScalarType(scalar_dtype), SPAN)
    return call(name, [value, scalar, m], **({"predicate": "eq"} if name == "compares" else {}))


@pytest.mark.parametrize("dtype", _DTYPE_CANDIDATES)
@pytest.mark.parametrize("name", _COMPUTE_DTYPES)
def test_compute_dtype_matrix_before_codegen(name, dtype):
    # Exercise the registry directly: unsupported inputs must never need codegen.
    if dtype not in _COMPUTE_DTYPES[name]:
        with pytest.raises(ValueError, match="dtype|type|FP16|BF16"):
            _construct_compute(name, dtype)
    else:
        result = _construct_compute(name, dtype)
        expected_lanes = 1 if name.startswith("reduce_") else 64
        assert reg_type(result).lanes == expected_lanes
        assert reg_type(result).dtype == (DataType.BOOL if name == "compares" else dtype)


@pytest.mark.parametrize("name", ["load", "store", "broadcast", "index_gen"])
@pytest.mark.parametrize("dtype", _DTYPE_CANDIDATES)
def test_memory_generator_dtype_matrix_before_codegen(name, dtype):
    def construct():
        if name in ("load", "store"):
            target = ir.Var("tile", ir.TileType([128], dtype, memory_space=ir.MemorySpace.Vec), SPAN)
            args = [target, integer(0)]
            if name == "store":
                args.append(vec(dtype=dtype))
            return call(name, args, **({"lanes": 64} if name == "load" else {}))
        scalar = ir.Var("scalar", ir.ScalarType(dtype), SPAN)
        return call(name, [scalar], lanes=64, dtype=dtype)

    supported = _ORDINARY_DTYPES | ({DataType.BF16} if name != "index_gen" else set())
    if name in ("load", "store"):
        supported |= {
            DataType.FP8E4M3FN,
            DataType.FP8E5M2,
            DataType.FP8E8M0,
            DataType.HF8,
            DataType.FP4E2M1X2,
            DataType.FP4E1M2X2,
        }
    if dtype not in supported:
        with pytest.raises(ValueError, match="dtype|type|BF16"):
            construct()
    else:
        result_type = construct().type
        assert isinstance(result_type, (ir.RegType, ir.TileType))
        assert result_type.dtype == dtype


@pytest.mark.parametrize("stride", [0, -1, 32768])
def test_store_rejects_invalid_block_stride(stride):
    with pytest.raises(ValueError, match="block_stride"):
        call("store", [tile(4096), integer(0), vec()], block_stride=stride)


@pytest.mark.parametrize("offset,size", [(0, 119), (9, 128)])
def test_store_checks_strided_extent(offset, size):
    # 64 FP32 lanes occupy eight blocks: stride=2 reaches element 119.
    with pytest.raises(ValueError, match="capacity bounds"):
        call("store", [tile(size), integer(offset), vec()], block_stride=2)


def test_store_effect_includes_strided_tail():
    result = call("store", [tile(128), integer(3), vec()], block_stride=2)
    effect = ir.get_reg_memory_effect(result)
    assert (effect["begin"], effect["end"]) == (3, 123)


@pytest.mark.parametrize("root_elements,valid", [(143, False), (144, True)])
def test_strided_store_respects_view_and_root_offset(root_elements, valid):
    base = ir.Var("base", ir.PtrType(), SPAN)
    memref = ir.MemRef(base, 64, root_elements * 4, SPAN)
    view = ir.TileView([128], [1], integer(16))
    target = ir.Var("dst", ir.TileType([128], DataType.FP32, memref, view, ir.MemorySpace.Vec), SPAN)
    # Within the view, offset 8 + extent 120 fits. Relative to the MemRef,
    # the view origin makes the end 144; byte_offset belongs to the root effect.
    if not valid:
        with pytest.raises(ValueError, match="root capacity"):
            call("store", [target, integer(8), vec()], block_stride=2)
    else:
        effect = ir.get_reg_memory_effect(call("store", [target, integer(8), vec()], block_stride=2))
        assert effect["root"] is base
        assert (effect["begin"], effect["end"]) == (40, 160)


@pytest.mark.parametrize(
    "kind",
    [
        "VV_ALL",
        "VST_VLD",
        "VLD_VST",
        "VST_VST",
        "VS_ALL",
        "VST_LD",
        "VLD_ST",
        "VST_ST",
        "SV_ALL",
        "ST_VLD",
        "LD_VST",
        "ST_VST",
        "SS_ALL",
        "ST_LD",
        "LD_ST",
        "ST_ST",
    ],
)
def test_mem_bar_accepts_exact_pto_kinds(kind):
    barrier = call("mem_bar", kind=kind)
    assert isinstance(barrier.type, ir.UnknownType)


@pytest.mark.parametrize("kind", ["vv_all", "PIPE_ALL", "", "INVALID"])
def test_mem_bar_rejects_unknown_kind(kind):
    with pytest.raises(ValueError, match="kind"):
        call("mem_bar", kind=kind)


def test_mem_bar_rejects_operands():
    with pytest.raises(ValueError):
        call("mem_bar", [integer(0)], kind="VV_ALL")


@pytest.mark.parametrize("dtype,lanes", [(DataType.UINT16, 128), (DataType.UINT32, 64)])
def test_squeeze_store_ureg_effect_contract(dtype, lanes):
    value = vec(lanes, dtype)
    keep = mask(lanes)
    packed = call("squeeze", [value, keep])
    ir.assert_structural_equal(packed.type, value.type)
    dst = ir.Var("dst", ir.TileType([lanes * 4], dtype, memory_space=ir.MemorySpace.Vec), SPAN)
    initial = call("squeeze_store_init", [dst, integer(7)])
    assert isinstance(initial.type, ir.RegType)
    assert initial.type.kind == ir.RegKind.UReg
    curr_ureg = ir.Var("curr_ureg", initial.type, SPAN)
    step = call("squeeze_store_step", [curr_ureg, dst, value, keep])
    ir.assert_structural_equal(step.type, initial.type)
    effect = ir.get_reg_memory_effect(step)
    assert effect["target"] is dst
    assert effect["access"] == ir.ArgEffect.Write
    assert effect["begin"] is None and effect["end"] is None
    assert effect["mask"] is keep
    flushed = call("squeeze_store_flush", [curr_ureg, dst])
    ir.assert_structural_equal(flushed.type, dst.type)
    assert ir.get_reg_op_spec("reg.squeeze_store_flush")["output_reuses_input_arg"] == 1


def test_squeeze_status_writes_one_word_at_view_origin():
    payload = ir.Var("payload", ir.TileType([64], DataType.UINT16, memory_space=ir.MemorySpace.Vec), SPAN)
    status_type = ir.TileType(
        [8], DataType.UINT32, memory_space=ir.MemorySpace.Vec, tile_view=ir.TileView(start_offset=integer(3))
    )
    status = ir.Var("status", status_type, SPAN)
    op = call("squeeze_store_status", [payload, status])
    ir.assert_structural_equal(op.type, status_type)
    effect = ir.get_reg_memory_effect(op)
    assert effect["target"] is status
    assert (effect["access"], effect["begin"], effect["end"], effect["mask"]) == (
        ir.ArgEffect.Write,
        3,
        4,
        None,
    )
    assert ir.get_reg_op_spec("reg.squeeze_store_status")["output_reuses_input_arg"] == 1
    with pytest.raises(ValueError, match="UINT32 status"):
        call("squeeze_store_status", [payload, payload])


def test_ureg_cannot_be_used_as_a_vector_or_mask():
    state = ir.Var("state", ir.RegType.ureg(), SPAN)
    with pytest.raises(ValueError, match="Expected VecReg"):
        call("add", [state, vec()])
    with pytest.raises(ValueError, match="Expected MaskReg"):
        call("mask_not", [state])


@pytest.mark.parametrize(
    "dtype,lanes,message",
    [
        (DataType.INT32, 64, "UINT16/UINT32"),
        (DataType.FP32, 64, "UINT16/UINT32"),
        (DataType.UINT32, 32, "256-byte"),
        (DataType.UINT16, 64, "256-byte"),
    ],
)
def test_squeeze_rejects_unsupported_payloads(dtype, lanes, message):
    with pytest.raises(ValueError, match=message):
        call("squeeze", [vec(lanes, dtype), mask(lanes)])


@pytest.mark.parametrize("offset", [-1, 129])
def test_squeeze_store_initial_offset_bounds(offset):
    dst = ir.Var("dst", ir.TileType([128], DataType.UINT32, memory_space=ir.MemorySpace.Vec), SPAN)
    with pytest.raises(ValueError, match="capacity"):
        call("squeeze_store_init", [dst, integer(offset)])


def test_reg_copy_validation():
    assert reg_type(call("copy", [vec(), vec(), mask()])).dtype == DataType.FP32
    assert reg_type(call("copy_mask", [mask(), mask()])).kind == ir.RegKind.MaskReg
    with pytest.raises(ValueError, match="dtype mismatch"):
        call("copy", [vec(), vec(dtype=DataType.INT32), mask()])
    with pytest.raises(ValueError, match="lane shape mismatch"):
        call("copy_mask", [mask(), mask(32)])


def test_index_gen_rejects_unknown_order():
    with pytest.raises(ValueError, match="ascending or descending"):
        call(
            "index_gen",
            [typed_integer(10, DataType.INT32)],
            lanes=64,
            dtype=DataType.INT32,
            order="DESC",
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
