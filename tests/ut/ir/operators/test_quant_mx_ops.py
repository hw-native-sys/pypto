# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for MX quantization operators."""

import pypto.language as pl
import pytest
from pypto import ir


def _tile(name, shape, dtype, *, valid_shape=None, view=None):
    if view is None and valid_shape is not None:
        view = ir.TileView(valid_shape=valid_shape)
    if any(isinstance(dim, ir.Expr) for dim in shape):
        shape = [
            dim if isinstance(dim, ir.Expr) else ir.ConstInt(dim, pl.INDEX, ir.Span.unknown())
            for dim in shape
        ]
    return ir.Var(name, ir.TileType(shape, dtype, tile_view=view), ir.Span.unknown())


def _const_int(expr: ir.Expr) -> int:
    assert isinstance(expr, ir.ConstInt)
    return expr.value


def _shape_values(tile_type):
    return tuple(dim.value for dim in tile_type.shape)


class TestQuantMxTypes:
    @pytest.mark.parametrize(
        ("group_axis", "dtype", "src_shape", "quant_shape", "scale_shape"),
        [
            (1, pl.FP8E4M3FN, (16, 64), (16, 64), (16, 2)),
            (0, pl.FP8E4M3FN, (32, 64), (64, 32), (2, 32)),
            (1, pl.FP8E5M2, (16, 64), (16, 64), (16, 2)),
            (0, pl.FP8E5M2, (32, 64), (64, 32), (2, 32)),
            (1, pl.FP4E2M1X2, (16, 64), (16, 32), (16, 2)),
            (0, pl.FP4E2M1X2, (64, 64), (64, 32), (2, 64)),
        ],
    )
    def test_public_result_types(self, group_axis, dtype, src_shape, quant_shape, scale_shape):
        src = _tile("src", src_shape, pl.BF16)

        call = ir.op.tile.tquant_mx(src, group_axis=group_axis, dtype=dtype)

        assert isinstance(call.type, ir.TupleType)
        quant, scale = call.type.types
        assert isinstance(quant, ir.TileType) and quant.dtype == dtype
        assert isinstance(scale, ir.TileType) and scale.dtype == pl.FP8E8M0
        assert _shape_values(quant) == quant_shape
        assert _shape_values(scale) == scale_shape
        assert scale.tile_view is not None
        expected_layout = ir.TileLayout.col_major if group_axis == 0 else ir.TileLayout.row_major
        assert scale.tile_view.blayout == expected_layout
        assert scale.tile_view.slayout == expected_layout
        assert scale.tile_view.fractal == 32

    def test_public_quantized_view_matches_lowered_destination(self):
        src = _tile(
            "src",
            (32, 64),
            pl.BF16,
            view=ir.TileView(
                blayout=ir.TileLayout.col_major,
                slayout=ir.TileLayout.col_major,
            ),
        )

        result_type = ir.op.tile.tquant_mx(src, group_axis=0).type
        assert isinstance(result_type, ir.TupleType)
        quant, _scale = result_type.types

        assert isinstance(quant, ir.TileType)
        view = quant.get_effective_tile_view()
        assert view.blayout == ir.TileLayout.row_major
        assert view.slayout == ir.TileLayout.none_box

    def test_dtype_kwarg_round_trips_through_python_printer(self):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(self, src: pl.Tensor[[16, 64], pl.FP16]):
                _quant, _scale = pl.quant_mx(
                    pl.load(src, [0, 0], [16, 64]),
                    group_axis=1,
                    dtype=pl.FP8E4M3FN,
                )

        reparsed = pl.parse_program(str(Program))
        ir.assert_structural_equal(reparsed, Program)

    def test_public_rejects_missing_or_invalid_group_axis(self):
        src = pl.Tile(expr=_tile("src", (16, 64), pl.FP16))
        with pytest.raises(TypeError):
            pl.quant_mx(src)  # type: ignore[call-arg]
        with pytest.raises(ValueError, match="group_axis must be 0 or 1"):
            pl.quant_mx(src, group_axis=2)

    def test_public_rejects_unsupported_dtype(self):
        src = pl.Tile(expr=_tile("src", (16, 64), pl.FP16))
        with pytest.raises(ValueError, match="requires dtype FP8E4M3FN or FP4E2M1X2"):
            pl.quant_mx(src, group_axis=1, dtype=pl.FP4E1M2X2)

    def test_e5m2_requires_ocp(self):
        src = pl.Tile(expr=_tile("src", (16, 64), pl.FP32))
        with pytest.raises(ValueError, match="requires OCP for FP8E5M2"):
            pl.quant_mx(src, group_axis=1, dtype=pl.FP8E5M2, quant_scale_alg="nv")

    @pytest.mark.parametrize(
        ("source_dtype", "shape", "axis", "algorithm", "message"),
        [
            (pl.FP32, (16, 64), 1, "ocp", "requires FP16 or BF16 source"),
            (pl.FP16, (32, 64), 0, "ocp", "N divisible by 64"),
            (pl.BF16, (64, 64), 0, "invalid", "quant_scale_alg 'ocp' or 'nv'"),
        ],
    )
    def test_fp4_rejects_unsupported_source_or_algorithm(self, source_dtype, shape, axis, algorithm, message):
        with pytest.raises(ValueError, match=message):
            ir.op.tile.tquant_mx(
                _tile("src", shape, source_dtype),
                group_axis=axis,
                dtype=pl.FP4E2M1X2,
                quant_scale_alg=algorithm,
            )

    def test_fp4_raw_keeps_native_carrier_type(self):
        # Raw FP4 TQUANT writes native byte carriers; FP8's INT8 alias is inapplicable.
        call = ir.op.tile.tquant_mx_raw(
            _tile("src", (64, 64), pl.BF16),
            _tile("max", (2, 64), pl.BF16),
            _tile("scaling", (3, 64), pl.BF16),
            group_axis=0,
            dtype=pl.FP4E2M1X2,
            quant_scale_alg="nv",
        )
        assert isinstance(call.type, ir.TupleType)
        dst, exp = call.type.types
        assert isinstance(dst, ir.TileType) and dst.dtype == pl.FP4E2M1X2
        assert _shape_values(dst) == (64, 32)
        assert _shape_values(exp) == (2, 64)

    @pytest.mark.parametrize("rows", [1, 3])
    def test_fp4_raw_axis1_accepts_small_rows(self, rows):
        quant, exp = pl.tile.quant_mx_raw(
            pl.Tile(expr=_tile("src", (4, 64), pl.BF16, valid_shape=[rows, 64])),
            pl.Tile(expr=_tile("max", (1, 128), pl.BF16, valid_shape=[1, rows * 2])),
            pl.Tile(expr=_tile("scaling", (1, 128), pl.BF16, valid_shape=[1, rows * 2])),
            group_axis=1,
            dtype=pl.FP4E2M1X2,
        )
        quant_type = quant.unwrap().type
        assert isinstance(quant_type, ir.TileType)
        assert quant_type.tile_view is not None
        assert _shape_values(quant_type) == (4, 32)
        assert tuple(_const_int(dim) for dim in quant_type.tile_view.valid_shape) == (rows, 32)
        exp_type = exp.unwrap().type
        assert isinstance(exp_type, ir.TileType) and exp_type.tile_view is not None
        assert _shape_values(exp_type) == (1, 32)
        assert tuple(_const_int(dim) for dim in exp_type.tile_view.valid_shape) == (1, rows * 2)

    def test_canonical_axis1_keeps_the_padded_payload_stride(self):
        quant, exp = pl.tile.quant_mx_raw(
            pl.Tile(expr=_tile("src", (16, 128), pl.FP32, valid_shape=[8, 64])),
            pl.Tile(expr=_tile("amax", (1, 16), pl.FP32)),
            pl.Tile(expr=_tile("scaling", (1, 24), pl.FP32, valid_shape=[1, 16])),
            group_axis=1,
            canonical_axis1=True,
        )
        quant_type = quant.unwrap().type
        exp_type = exp.unwrap().type
        assert isinstance(quant_type, ir.TileType) and quant_type.tile_view is not None
        assert isinstance(exp_type, ir.TileType) and exp_type.tile_view is not None
        assert _shape_values(quant_type) == (16, 128)
        assert tuple(_const_int(dim) for dim in quant_type.tile_view.valid_shape) == (8, 64)
        assert exp_type.dtype == pl.UINT8
        assert _shape_values(exp_type) == (16, 32)
        assert tuple(_const_int(dim) for dim in exp_type.tile_view.valid_shape) == (8, 2)

    def test_canonical_axis1_accepts_aligned_grouped_scratch(self):
        call = ir.op.tile.tquant_mx_raw(
            _tile("src", (16, 512), pl.FP32, valid_shape=[16, 256]),
            _tile("amax", (16, 8), pl.FP32),
            _tile("scaling", (16, 8), pl.FP32),
            canonical_axis1=True,
        )
        assert isinstance(call.type, ir.TupleType)
        exp_type = call.type.types[1]
        assert isinstance(exp_type, ir.TileType) and exp_type.tile_view is not None
        assert tuple(_const_int(dim) for dim in exp_type.tile_view.valid_shape) == (16, 8)

    def test_canonical_axis1_requires_axis1(self):
        with pytest.raises(ValueError, match="canonical_axis1 requires group_axis=1"):
            ir.op.tile.tquant_mx_raw(
                _tile("src", (32, 64), pl.FP32),
                _tile("amax", (1, 64), pl.FP32),
                _tile("scaling", (1, 64), pl.FP32),
                group_axis=0,
                canonical_axis1=True,
            )

    def test_fp4_raw_axis0_preserves_padded_row_stride(self):
        call = ir.op.tile.tquant_mx_raw(
            _tile("src", (64, 64), pl.BF16, valid_shape=[32, 32]),
            _tile("max", (1, 128), pl.BF16, valid_shape=[1, 32]),
            _tile("scaling", (1, 128), pl.BF16, valid_shape=[1, 32]),
            group_axis=0,
            dtype=pl.FP4E2M1X2,
        )
        assert isinstance(call.type, ir.TupleType)
        quant, exp = call.type.types
        assert isinstance(quant, ir.TileType) and quant.tile_view is not None
        assert isinstance(exp, ir.TileType) and exp.tile_view is not None
        assert _shape_values(quant) == (64, 32)
        assert tuple(_const_int(dim) for dim in quant.tile_view.valid_shape) == (32, 16)
        assert _shape_values(exp) == (1, 64)
        assert tuple(_const_int(dim) for dim in exp.tile_view.valid_shape) == (1, 32)

    def test_fp4_raw_interleaved_exponent_shape(self):
        call = ir.op.tile.tquant_mx_raw(
            _tile("src", (128, 64), pl.BF16),
            _tile("max", (5, 64), pl.BF16),
            _tile("scaling", (5, 64), pl.BF16),
            group_axis=0,
            dtype=pl.FP4E2M1X2,
            interleave=True,
        )
        assert isinstance(call.type, ir.TupleType)
        assert _shape_values(call.type.types[1]) == (2, 128)

    def test_fp4_raw_interleave_rejects_one_row_group(self):
        with pytest.raises(ValueError, match="physical and valid rows divisible by 64"):
            ir.op.tile.tquant_mx_raw(
                _tile("src", (32, 64), pl.BF16),
                _tile("max", (1, 64), pl.BF16),
                _tile("scaling", (1, 64), pl.BF16),
                group_axis=0,
                dtype=pl.FP4E2M1X2,
                interleave=True,
            )

    @pytest.mark.parametrize(
        ("shape", "dtype", "group_axis", "message"),
        [
            ((16, 64), pl.INT8, 1, "requires src dtype in"),
            ((16, 64), pl.FP16, 0, "N divisible by 32"),
            ((16, 32), pl.FP16, 1, "K divisible by 64"),
        ],
    )
    def test_rejects_dtype_and_alignment_constraints(self, shape, dtype, group_axis, message):
        with pytest.raises(ValueError, match=message):
            ir.op.tile.tquant_mx(_tile("src", shape, dtype), group_axis=group_axis, dtype=pl.FP8E4M3FN)

    def test_rejects_dynamic_or_partial_source(self):
        dim = ir.Var("m", ir.ScalarType(pl.INDEX), ir.Span.unknown())
        with pytest.raises(ValueError, match="requires static M and K"):
            ir.op.tile.tquant_mx(_tile("src", (dim, 64), pl.FP16), group_axis=1)
        with pytest.raises(ValueError, match="partial src valid_shape"):
            ir.op.tile.tquant_mx(_tile("src", (16, 64), pl.FP16, valid_shape=[16, 32]), group_axis=1)

    def test_raw_is_value_returning(self):
        src = _tile("src", (16, 64), pl.FP16)
        call = ir.op.tile.tquant_mx_raw(
            src,
            _tile("max", (1, 128), pl.FP16),
            _tile("scaling", (1, 128), pl.FP16, valid_shape=[1, 32]),
            dtype=pl.FP8E4M3FN,
            group_axis=1,
        )
        assert isinstance(call.type, ir.TupleType)
        dst, exp = call.type.types
        assert isinstance(dst, ir.TileType) and dst.dtype == pl.INT8
        assert isinstance(exp, ir.TileType) and exp.dtype == pl.UINT8

    @pytest.mark.parametrize(
        ("dtype", "shape", "valid", "axis", "algorithm", "canonical", "max_size", "scale_size"),
        [
            # Flat B16 OCP loads scales in groups of eight. NV reads half a vector of maxima.
            (pl.FP16, (16, 64), [16, 64], 1, "ocp", False, 128, 32),
            (pl.BF16, (16, 64), [16, 64], 1, "ocp", False, 128, 32),
            (pl.FP16, (16, 64), [16, 64], 1, "nv", False, 64, 128),
            (pl.BF16, (16, 64), [16, 64], 1, "nv", False, 64, 128),
            (pl.BF16, (65, 64), [65, 64], 1, "nv", False, 192, 256),
            (pl.FP32, (16, 64), [16, 64], 1, "ocp", False, 64, 64),
            # FP32 unroll depends on the physical footprint and the valid rows.
            (pl.FP32, (32, 64), [20, 64], 1, "ocp", False, 64, 128),
            (pl.FP32, (32, 64), [25, 64], 1, "nv", False, 64, 64),
            # A raw buffer can end at the last vector boundary, partway through a row of pitch 96.
            (pl.BF16, (64, 96), [64, 32], 0, "ocp", False, 224, 224),
            (pl.BF16, (64, 96), [64, 32], 0, "nv", False, 192, 224),
            (pl.FP32, (64, 96), [64, 96], 0, "ocp", False, 224, 224),
            # Canonical FP32 needs one extra element for the final pair of an odd-width group row.
            (pl.FP32, (8, 128), [8, 96], 1, "ocp", True, 25, 25),
            # Canonical B16 max padding follows the valid width, independent of pitch.
            (pl.FP16, (16, 128), [16, 64], 1, "nv", True, 32, 32),
            (pl.FP16, (3, 320), [3, 256], 1, "nv", True, 32, 24),
            (pl.BF16, (2, 320), [2, 288], 1, "ocp", True, 18, 18),
            # A one-row exponent still selects the flat instruction variant.
            (pl.BF16, (1, 64), [1, 64], 1, "ocp", True, 128, 8),
            (pl.BF16, (1, 64), [1, 64], 1, "nv", True, 64, 128),
        ],
    )
    def test_raw_workspace_capacity(
        self, dtype, shape, valid, axis, algorithm, canonical, max_size, scale_size
    ):
        src = _tile("src", shape, dtype, valid_shape=valid)

        def quantize(maximum, scaling):
            return ir.op.tile.tquant_mx_raw(
                src,
                _tile("max", (1, maximum), dtype),
                _tile("scaling", (1, scaling), dtype),
                group_axis=axis,
                quant_scale_alg=algorithm,
                canonical_axis1=canonical,
            )

        assert isinstance(quantize(max_size, scale_size).type, ir.TupleType)
        with pytest.raises(ValueError, match=f"max scratch capacity for {max_size} elements"):
            quantize(max_size - 1, scale_size)
        with pytest.raises(ValueError, match=f"scaling scratch capacity for {scale_size} elements"):
            quantize(max_size, scale_size - 1)

    def test_canonical_axis1_rejects_one_valid_row_in_a_multirow_tile(self):
        with pytest.raises(ValueError, match="at least two valid rows"):
            ir.op.tile.tquant_mx_raw(
                _tile("src", (2, 64), pl.BF16, valid_shape=[1, 64]),
                _tile("max", (1, 128), pl.BF16),
                _tile("scaling", (1, 128), pl.BF16),
                canonical_axis1=True,
            )

    @pytest.mark.parametrize("source", [pl.FP16, pl.BF16])
    def test_canonical_axis1_padded_rows_must_fill_final_vector(self, source):
        def quantize(rows):
            return ir.op.tile.tquant_mx_raw(
                _tile("src", (4, 64), source, valid_shape=[rows, 32]),
                _tile("max", (1, 16), source),
                _tile("scaling", (1, 16), source),
                group_axis=1,
                canonical_axis1=True,
            )

        with pytest.raises(ValueError, match="valid rows divisible by 2"):
            quantize(3)
        quantize(4)

    def test_raw_requires_doubled_scaling_for_unrolled_fp32(self):
        """A large FP32 source takes the unrolled path, which doubles the scaling buffer."""
        # 64x256 FP32: 16,384 physical elements (> 1024 and a multiple of 256),
        # so 512 groups become 1024 elements = 4096 bytes.
        src = _tile("src", (64, 256), pl.FP32)
        max_ws = _tile("max", (1, 512), pl.FP32)
        with pytest.raises(ValueError, match="scaling scratch capacity for 1024 elements"):
            ir.op.tile.tquant_mx_raw(
                src, max_ws, _tile("scaling", (1, 512), pl.FP32, valid_shape=[1, 512]), group_axis=1
            )
        call = ir.op.tile.tquant_mx_raw(
            src, max_ws, _tile("scaling", (1, 1024), pl.FP32, valid_shape=[1, 512]), group_axis=1
        )
        assert isinstance(call.type, ir.TupleType)

    @pytest.mark.parametrize("bad_operand", ["src", "max", "scaling"])
    @pytest.mark.parametrize("layout", ["col_major", "boxed"])
    def test_raw_interprets_only_source_layout(self, bad_operand, layout):
        operands = []
        for name, shape, valid in [
            ("src", [16, 64], [16, 64]),
            ("max", [1, 128], [1, 32]),
            ("scaling", [1, 128], [1, 32]),
        ]:
            view = ir.TileView(valid_shape=valid)
            if name == bad_operand:
                view = (
                    ir.TileView(valid_shape=valid, blayout=ir.TileLayout.col_major)
                    if layout == "col_major"
                    else ir.TileView(valid_shape=valid, slayout=ir.TileLayout.row_major)
                )
            operands.append(_tile(name, shape, pl.BF16, view=view))
        src, amax, scaling = [pl.Tile(expr=operand) for operand in operands]
        if bad_operand != "src":
            quant, _ = pl.tile.quant_mx_raw(src, amax, scaling, group_axis=1)
            assert isinstance(quant.unwrap().type, ir.TileType)
        else:
            with pytest.raises(ValueError, match=f"unboxed {bad_operand}"):
                pl.tile.quant_mx_raw(src, amax, scaling, group_axis=1)

    def test_raw_rejects_invalid_workspace_descriptor(self):
        with pytest.raises(ValueError, match="max scratch valid extents to fit its physical shape"):
            ir.op.tile.tquant_mx_raw(
                _tile("src", (16, 64), pl.BF16),
                _tile("max", (8, 16), pl.BF16, valid_shape=[1, 32]),
                _tile("scaling", (1, 128), pl.BF16, valid_shape=[1, 32]),
                group_axis=1,
            )

    def test_raw_rejects_scaling_capacity_overflow(self):
        with pytest.raises(ValueError, match="scaling scratch capacity overflows int64 in bytes"):
            ir.op.tile.tquant_mx_raw(
                _tile("src", (16, 64), pl.FP16),
                _tile("max", (1, 128), pl.FP16),
                _tile("scaling", (1, 1 << 62), pl.FP16),
                group_axis=1,
            )

    @pytest.mark.parametrize(
        ("pitch", "max_shape", "capacity"),
        [(64, (1, 191), 192), (64, (2, 64), 192), (160, (1, 64), 320), (160, (2, 32), 320)],
    )
    def test_raw_axis0_checks_source_pitch_capacity(self, pitch, max_shape, capacity):
        with pytest.raises(ValueError, match=f"max scratch capacity for {capacity} elements"):
            ir.op.tile.tquant_mx_raw(
                _tile("src", (64, pitch), pl.BF16, valid_shape=[64, 32]),
                _tile("max", max_shape, pl.BF16),
                _tile("scaling", (capacity // pitch, pitch), pl.BF16, valid_shape=[2, 32]),
                group_axis=0,
            )

    def test_tmov_x2zz_value_return_and_axis0_tmp(self):
        # Axis1: legacy-flat src [1,32] -> ZZ [16,2]; tmp covers 64+ceil(16/16)*2.
        src = _tile("src", (1, 32), pl.UINT8)
        tmp = _tile("tmp", (1, 96), pl.UINT8)
        call = ir.op.tile.tmov_x2zz(src, tmp, group_axis=1, dst_rows=16, dst_cols=2)
        assert isinstance(call.type, ir.TileType)
        assert call.type.dtype == pl.UINT8
        assert _shape_values(call.type) == (16, 2)

        # Axis0: DN [2,16] -> ZZ [16,2]; minimal 32-byte Vec pad is required.
        src0 = _tile("src0", (2, 16), pl.UINT8)
        tmp0 = _tile("tmp0", (1, 32), pl.UINT8)
        call0 = ir.op.tile.tmov_x2zz(src0, tmp0, group_axis=0)
        assert _shape_values(call0.type) == (16, 2)
        with pytest.raises(ValueError, match="tmp capacity of at least 32"):
            ir.op.tile.tmov_x2zz(src0, _tile("tiny", (1, 16), pl.UINT8), group_axis=0)
        with pytest.raises(ValueError, match="requires dst_rows and dst_cols"):
            ir.op.tile.tmov_x2zz(src, tmp, group_axis=1)

    def test_tmov_x2zz_shaped_src_uses_padded_rows(self):
        """The documented shape for an unaligned row count: padded physical rows.

        A shaped axis1 source must be compact in its columns *and* carry
        capacity for ``align16(dst_rows) * dst_cols``, because the conversion
        zeroes the row padding in place. For ``dst_rows=17`` that is physically
        ``[32, 2]`` with valid ``[17, 2]``.
        """
        call = ir.op.tile.tmov_x2zz(
            _tile("src", (32, 2), pl.UINT8, valid_shape=[17, 2]),
            _tile("tmp", (1, 96), pl.UINT8),
            group_axis=1,
            dst_rows=17,
            dst_cols=2,
        )
        assert isinstance(call.type, ir.TileType)
        assert _shape_values(call.type) == (32, 2)
        # Unpadded physical rows cannot hold the zeroed padding.
        with pytest.raises(ValueError, match="src capacity for align16"):
            ir.op.tile.tmov_x2zz(
                _tile("src", (17, 2), pl.UINT8),
                _tile("tmp", (1, 96), pl.UINT8),
                group_axis=1,
                dst_rows=17,
                dst_cols=2,
            )

    def test_tmov_x2zz_rejects_noncompact_axis1_src(self):
        """A shaped multi-row source must have no row padding: PTOAS reads one run."""
        padded = _tile("src", (16, 4), pl.UINT8, valid_shape=[16, 2])
        with pytest.raises(ValueError, match="multi-row axis1 src to be compact"):
            ir.op.tile.tmov_x2zz(
                padded, _tile("tmp", (1, 96), pl.UINT8), group_axis=1, dst_rows=16, dst_cols=2
            )
        tight = _tile("src", (16, 2), pl.UINT8)
        call = ir.op.tile.tmov_x2zz(
            tight, _tile("tmp", (1, 96), pl.UINT8), group_axis=1, dst_rows=16, dst_cols=2
        )
        assert _shape_values(call.type) == (16, 2)


class TestTensorQuantMxTypes:
    @pytest.mark.parametrize(
        ("axis", "quant_shape", "scale_shape"), [(1, (64, 64), (64, 4)), (0, (128, 32), (4, 64))]
    )
    def test_fp4_tensor_carrier_shapes(self, axis, quant_shape, scale_shape):
        src = ir.Var("src", ir.TensorType([64, 128], pl.BF16), ir.Span.unknown())
        call = ir.op.tensor.quant_mx(src, group_axis=axis, dtype=pl.FP4E2M1X2)
        assert isinstance(call.type, ir.TupleType)
        quant, scale = call.type.types
        assert isinstance(quant, ir.TensorType) and quant.dtype == pl.FP4E2M1X2
        assert _shape_values(quant) == quant_shape
        assert _shape_values(scale) == scale_shape

    @pytest.mark.parametrize(
        ("group_axis", "src_shape", "quant_shape", "scale_shape", "layout"),
        [
            (1, (16, 64), (16, 64), (16, 2), ir.TensorLayout.MX_A_ZZ),
            (0, (32, 64), (64, 32), (2, 32), ir.TensorLayout.MX_B_NN),
        ],
    )
    def test_tensor_quant_mx_returns_oriented_data_and_mx_scale(
        self, group_axis, src_shape, quant_shape, scale_shape, layout
    ):
        span = ir.Span.unknown()
        src = ir.Var("src", ir.TensorType(src_shape, pl.BF16), span)

        call = ir.op.tensor.quant_mx(src, group_axis=group_axis)

        assert isinstance(call.type, ir.TupleType)
        quant, scale = call.type.types
        assert isinstance(quant, ir.TensorType) and quant.dtype == pl.FP8E4M3FN
        assert isinstance(scale, ir.TensorType) and scale.dtype == pl.FP8E8M0
        assert _shape_values(quant) == quant_shape
        assert _shape_values(scale) == scale_shape
        assert scale.tensor_view is not None and scale.tensor_view.layout == layout

    def test_tensor_quant_mx_rejects_misaligned_shapes(self):
        span = ir.Span.unknown()
        with pytest.raises(ValueError, match="N divisible by 32"):
            ir.op.tensor.quant_mx(ir.Var("src", ir.TensorType([16, 64], pl.FP16), span), group_axis=0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
