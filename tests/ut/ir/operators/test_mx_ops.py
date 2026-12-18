# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for MX scale layouts, matmul_mx, and internal scale-address binding."""

import pypto.language as pl
import pytest
from pypto import ir
from pypto.pypto_core import DataType


def _shaped(op_type: ir.Type) -> ir.ShapedType:
    """Narrow a deduced result type to its shaped form.

    ``Call.type`` / ``Var.type`` are statically ``Type``, which carries no
    ``shape`` / ``dtype`` / ``memory_space``; every operand and result asserted
    on below deduces a Tensor or Tile type, and the assert says so.
    """
    assert isinstance(op_type, ir.ShapedType), f"expected a ShapedType, got {type(op_type).__name__}"
    return op_type


def _extents(op_type: ir.Type) -> list[int]:
    """The static extents of a deduced shaped type."""
    dims: list[int] = []
    for dim in _shaped(op_type).shape:
        assert isinstance(dim, ir.ConstInt), f"expected a static extent, got {dim}"
        dims.append(dim.value)
    return dims


class TestMxLoad:
    def test_one_row_mx_a_nd_load_rejects_strided_source(self):
        span = ir.Span.unknown()
        t = ir.Var(
            "t", ir.TensorType([4, 4], pl.FP8E8M0, tensor_view=ir.TensorView([8, 1], pl.MX_A_ND)), span
        )
        with pytest.raises(ValueError, match="strided sources are not supported"):
            ir.op.tile.load(t, [1, 0], [1, 4], target_memory=pl.Mem.Mat)

    def test_mx_layout_sets_fractal(self):
        span = ir.Span.unknown()
        tensor = ir.Var(
            "t",
            ir.TensorType(
                [16, 2],
                DataType.FP8E8M0,
                tensor_view=ir.TensorView([], ir.TensorLayout.MX_A_ZZ),
            ),
            span,
        )
        call = ir.op.tile.load(
            tensor,
            [0, 0],
            [16, 2],
            target_memory=ir.MemorySpace.Mat,
            span=span,
        )
        tile_type = call.type
        assert isinstance(tile_type, ir.TileType)
        assert tile_type.dtype == DataType.FP8E8M0
        assert tile_type.tile_view is not None
        assert tile_type.tile_view.fractal == 32

    def test_regular_nd_load_does_not_select_mx_layout(self):
        span = ir.Span.unknown()
        tensor = ir.Var("t", ir.TensorType([16, 2], DataType.FP8E8M0), span)
        call = ir.op.tile.load(tensor, [0, 0], [16, 2], target_memory=ir.MemorySpace.Mat, span=span)
        tile_type = call.type
        assert isinstance(tile_type, ir.TileType)
        assert tile_type.tile_view is None or tile_type.tile_view.fractal != 32

    def test_rejects_vec_target_with_mx_layout(self):
        span = ir.Span.unknown()
        tensor = ir.Var(
            "t",
            ir.TensorType(
                [16, 2],
                DataType.FP8E8M0,
                tensor_view=ir.TensorView([], ir.TensorLayout.MX_A_ZZ),
            ),
            span,
        )
        with pytest.raises(ValueError, match="Mat|Vec"):
            ir.op.tile.load(
                tensor,
                [0, 0],
                [16, 2],
                target_memory=ir.MemorySpace.Vec,
                span=span,
            )

    def test_mx_layout_without_target_memory_is_rejected(self):
        span = ir.Span.unknown()
        tensor = ir.Var(
            "t",
            ir.TensorType(
                [16, 2],
                DataType.FP8E8M0,
                tensor_view=ir.TensorView([], ir.TensorLayout.MX_A_ZZ),
            ),
            span,
        )
        offsets = ir.MakeTuple(
            [ir.ConstInt(0, DataType.INDEX, span), ir.ConstInt(0, DataType.INDEX, span)], span
        )
        shapes = ir.MakeTuple(
            [ir.ConstInt(16, DataType.INDEX, span), ir.ConstInt(2, DataType.INDEX, span)], span
        )
        with pytest.raises(ValueError, match="requires target_memory=MemorySpace.Mat"):
            ir.create_op_call(
                "tile.load",
                [tensor, offsets, shapes, shapes],
                {},
                span,
            )


class TestDtypeAndMemorySpace:
    def test_fp8e8m0_exists(self):
        assert DataType.FP8E8M0.get_bit() == 8
        assert DataType.FP8E8M0.to_string() == "fp8e8m0"
        assert pl.FP8E8M0 == DataType.FP8E8M0

    def test_left_right_scale_spaces(self):
        assert ir.MemorySpace.LeftScale == pl.Mem.LeftScale
        assert ir.MemorySpace.RightScale == pl.Mem.RightScale

    def test_memory_space_serialized_values_are_stable(self):
        assert ir.MemorySpace.ScalarLocal.value == 7
        assert ir.MemorySpace.LeftScale.value == 8
        assert ir.MemorySpace.RightScale.value == 9


_MX_FP8_PAIRS = [
    pytest.param(DataType.FP8E4M3FN, DataType.FP8E4M3FN, id="e4m3-x-e4m3"),
    pytest.param(DataType.FP8E5M2, DataType.FP8E5M2, id="e5m2-x-e5m2"),
    pytest.param(DataType.FP8E4M3FN, DataType.FP8E5M2, id="e4m3-x-e5m2"),
    pytest.param(DataType.FP8E5M2, DataType.FP8E4M3FN, id="e5m2-x-e4m3"),
]


class TestTensorMatmulMx:
    @staticmethod
    def _mx_tensors(*, m=16, k=64, n=32, lhs_dtype=pl.FP8E4M3FN, rhs_dtype=pl.FP8E4M3FN):
        """Build a valid oriented Tensor MX operand set for ``[m, k] x [k, n]``."""
        span = ir.Span.unknown()
        groups = k // 32
        lhs = ir.Var("lhs", ir.TensorType([m, k], lhs_dtype), span)
        lhs_scale = ir.Var(
            "lhs_scale",
            ir.TensorType([m, groups], pl.FP8E8M0, tensor_view=ir.TensorView([], ir.TensorLayout.MX_A_ZZ)),
            span,
        )
        rhs = ir.Var("rhs", ir.TensorType([k, n], rhs_dtype), span)
        rhs_scale = ir.Var(
            "rhs_scale",
            ir.TensorType([groups, n], pl.FP8E8M0, tensor_view=ir.TensorView([], ir.TensorLayout.MX_B_NN)),
            span,
        )
        return lhs, lhs_scale, rhs, rhs_scale

    def test_tensor_matmul_mx_requires_oriented_scale_layouts(self):
        lhs, lhs_scale, rhs, rhs_scale = self._mx_tensors()

        call = ir.op.tensor.matmul_mx(lhs, lhs_scale, rhs, rhs_scale)
        assert isinstance(call.type, ir.TensorType)
        assert call.type.dtype == pl.FP32
        assert tuple(dim.value for dim in call.type.shape if isinstance(dim, ir.ConstInt)) == (16, 32)

        span = ir.Span.unknown()
        bad_scale = ir.Var("bad_scale", ir.TensorType([16, 2], pl.FP8E8M0), span)
        with pytest.raises(ValueError, match="lhs_scale layout MX_A_ZZ"):
            ir.op.tensor.matmul_mx(lhs, bad_scale, rhs, rhs_scale)

    @staticmethod
    def _packed_operands(
        lhs_dtype=pl.FP4E2M1X2,
        rhs_dtype=pl.FP4E2M1X2,
        lhs_layout=ir.TensorLayout.ND,
        rhs_layout=ir.TensorLayout.ND,
    ):
        span = ir.Span.unknown()

        def tensor(name, shape, dtype, layout):
            return ir.Var(name, ir.TensorType(shape, dtype, tensor_view=ir.TensorView([], layout)), span)

        # Logical [32, 128] @ [128, 192], independent of the carrier axis.
        lhs_shape = [16, 128] if lhs_layout == ir.TensorLayout.DN else [32, 64]
        rhs_shape = [64, 192] if rhs_layout == ir.TensorLayout.DN else [128, 96]
        return [
            tensor("lhs", lhs_shape, lhs_dtype, lhs_layout),
            tensor("sa", [32, 4], pl.FP8E8M0, ir.TensorLayout.MX_A_ZZ),
            tensor("rhs", rhs_shape, rhs_dtype, rhs_layout),
            tensor("sb", [4, 192], pl.FP8E8M0, ir.TensorLayout.MX_B_NN),
        ]

    @pytest.mark.parametrize("lhs_dtype", [pl.FP4E2M1X2, pl.FP4E1M2X2])
    @pytest.mark.parametrize("rhs_dtype", [pl.FP4E2M1X2, pl.FP4E1M2X2])
    @pytest.mark.parametrize("lhs_layout", [ir.TensorLayout.ND, ir.TensorLayout.DN])
    @pytest.mark.parametrize("rhs_layout", [ir.TensorLayout.ND, ir.TensorLayout.DN])
    def test_packed_logical_geometry(self, lhs_dtype, rhs_dtype, lhs_layout, rhs_layout):
        args = self._packed_operands(lhs_dtype, rhs_dtype, lhs_layout, rhs_layout)
        call = ir.op.tensor.matmul_mx(args[0], args[1], args[2], args[3])
        assert isinstance(call.type, ir.TensorType)
        assert call.type.dtype == pl.FP32
        assert [dim.value for dim in call.type.shape if isinstance(dim, ir.ConstInt)] == [32, 192]

    def test_packed_partial_rows_preserved(self):
        lhs, scale, rhs, rhs_scale = self._packed_operands(lhs_layout=ir.TensorLayout.DN)
        assert isinstance(lhs.type, ir.TensorType) and isinstance(scale.type, ir.TensorType)
        lhs_view = ir.TensorView(layout=ir.TensorLayout.DN, valid_shape=[8, 128])
        scale_view = ir.TensorView(layout=ir.TensorLayout.MX_A_ND, valid_shape=[16, 4])
        lhs = ir.Var("lhs", ir.TensorType(lhs.type.shape, lhs.type.dtype, tensor_view=lhs_view), lhs.span)
        scale = ir.Var(
            "sa", ir.TensorType(scale.type.shape, scale.type.dtype, tensor_view=scale_view), scale.span
        )
        result = ir.op.tensor.matmul_mx(lhs, scale, rhs, rhs_scale).type
        assert isinstance(result, ir.TensorType) and result.tensor_view is not None
        assert [dim.value for dim in result.tensor_view.valid_shape if isinstance(dim, ir.ConstInt)] == [
            16,
            192,
        ]

    def test_packed_valid_k_compares_logical_extents(self):
        lhs, lhs_scale, rhs, rhs_scale = self._packed_operands()
        assert isinstance(lhs.type, ir.TensorType) and isinstance(rhs.type, ir.TensorType)
        # ND halves the lhs contraction extent but leaves the rhs K in values.
        lhs = ir.Var(
            "lhs",
            ir.TensorType(
                lhs.type.shape, lhs.type.dtype, tensor_view=ir.TensorView(layout=pl.ND, valid_shape=[32, 63])
            ),
            lhs.span,
        )
        rhs_matching = ir.Var(
            "rhs",
            ir.TensorType(
                rhs.type.shape, rhs.type.dtype, tensor_view=ir.TensorView(layout=pl.ND, valid_shape=[126, 96])
            ),
            rhs.span,
        )
        with pytest.raises(ValueError, match="valid K divisible by 64"):
            ir.op.tensor.matmul_mx(lhs, lhs_scale, rhs_matching, rhs_scale)

        rhs_mismatched = ir.Var(
            "rhs",
            ir.TensorType(
                rhs.type.shape, rhs.type.dtype, tensor_view=ir.TensorView(layout=pl.ND, valid_shape=[124, 96])
            ),
            rhs.span,
        )
        with pytest.raises(ValueError, match="matching logical valid K.*lhs K=126 and rhs K=124"):
            ir.op.tensor.matmul_mx(lhs, lhs_scale, rhs_mismatched, rhs_scale)

    @staticmethod
    def _with_valid_shape(operand: ir.Var, layout, valid: list[int]) -> ir.Var:
        assert isinstance(operand.type, ir.TensorType)
        view = ir.TensorView(layout=layout, valid_shape=valid)
        return ir.Var(
            operand.name_hint,
            ir.TensorType(operand.type.shape, operand.type.dtype, tensor_view=view),
            operand.span,
        )

    @pytest.mark.parametrize(
        "valid_k,message",
        [(0, "requires positive logical valid K"), (64, "same scale-group count as physical K")],
    )
    def test_packed_rejects_invalid_scale_group_count(self, valid_k, message):
        lhs, lhs_scale, rhs, rhs_scale = self._packed_operands()
        lhs = self._with_valid_shape(lhs, pl.ND, [32, valid_k // 2])
        rhs = self._with_valid_shape(rhs, pl.ND, [valid_k, 96])
        with pytest.raises(ValueError, match=message):
            ir.op.tensor.matmul_mx(lhs, lhs_scale, rhs, rhs_scale)

    @pytest.mark.parametrize(
        "index,layout,valid,scale",
        [
            (0, pl.DN, [8, 128], "lhs_scale"),
            (2, pl.ND, [128, 64], "rhs_scale"),
        ],
    )
    def test_packed_rejects_partial_data_with_full_packed_scales(self, index, layout, valid, scale):
        operands = self._packed_operands(lhs_layout=pl.DN)
        operands[index] = self._with_valid_shape(operands[index], layout, valid)
        with pytest.raises(ValueError, match=f"requires {scale} valid shape to match logical data validity"):
            ir.op.tensor.matmul_mx(operands[0], operands[1], operands[2], operands[3])

    @pytest.mark.parametrize(
        "index,layout,valid,scale",
        [
            (1, pl.MX_A_ZZ, [16, 4], "lhs_scale"),
            (3, pl.MX_B_NN, [4, 128], "rhs_scale"),
        ],
    )
    def test_packed_rejects_partial_packed_scales(self, index, layout, valid, scale):
        operands = self._packed_operands()
        operands[index] = self._with_valid_shape(operands[index], layout, valid)
        with pytest.raises(ValueError, match=f"requires {scale} to be fully valid"):
            ir.op.tensor.matmul_mx(operands[0], operands[1], operands[2], operands[3])

    def test_packed_mx_a_nd_requires_all_scale_groups(self):
        lhs, lhs_scale, rhs, rhs_scale = self._packed_operands()
        lhs_scale = self._with_valid_shape(lhs_scale, pl.MX_A_ND, [32, 2])
        with pytest.raises(ValueError, match="requires lhs_scale valid shape to match logical data validity"):
            ir.op.tensor.matmul_mx(lhs, lhs_scale, rhs, rhs_scale)

    @pytest.mark.parametrize(
        "side,layout,valid,message",
        [
            (0, pl.ND, [15, 64], "even FP4 valid extent"),
            (0, pl.DN, [16, 127], "even FP4 valid extent"),
            (2, pl.ND, [127, 96], "even FP4 valid extent"),
            (2, pl.DN, [64, 191], "even FP4 valid extent"),
            (0, pl.ND, [32], "valid_shape rank"),
            (2, pl.DN, [64, 192, 1], "valid_shape rank"),
        ],
    )
    def test_rejects_invalid_data_valid_shape(self, side, layout, valid, message):
        args = self._packed_operands(lhs_layout=layout, rhs_layout=layout)
        operand = args[side]
        assert isinstance(operand.type, ir.TensorType)
        view = ir.TensorView(layout=layout, valid_shape=valid)
        args[side] = ir.Var(
            operand.name_hint,
            ir.TensorType(operand.type.shape, operand.type.dtype, tensor_view=view),
            operand.span,
        )
        with pytest.raises(ValueError, match=message):
            ir.op.tensor.matmul_mx(args[0], args[1], args[2], args[3])

    @pytest.mark.parametrize("side", [0, 2])
    def test_rejects_mixed_fp4_fp8(self, side):
        args = self._packed_operands()
        args[side] = ir.Var(
            "fp8", ir.TensorType([32, 128] if side == 0 else [128, 192], pl.FP8E4M3FN), ir.Span.unknown()
        )
        with pytest.raises(ValueError, match="mixed FP4/FP8"):
            ir.op.tensor.matmul_mx(args[0], args[1], args[2], args[3])

    @pytest.mark.parametrize(
        "operand,shape,message",
        [
            (2, [64, 96], "matching K"),
            (2, [128, 45], "N divisible by 16"),
            (1, [32, 2], "lhs_scale shape"),
            (3, [4, 96], "rhs_scale shape"),
            (0, [24, 64], "M divisible by 16"),
            (0, [16, 64], "lhs_scale shape"),
            (0, [32, 48], "matching K"),
        ],
    )
    def test_rejects_invalid_packed_geometry(self, operand, shape, message):
        args = self._packed_operands()
        old = args[operand]
        args[operand] = ir.Var(
            old.name_hint,
            ir.TensorType(shape, old.type.dtype, tensor_view=old.type.tensor_view),
            ir.Span.unknown(),
        )
        with pytest.raises(ValueError, match=message):
            ir.op.tensor.matmul_mx(args[0], args[1], args[2], args[3])

    @pytest.mark.parametrize(("lhs_dtype", "rhs_dtype"), _MX_FP8_PAIRS)
    @pytest.mark.parametrize("n", [16, 48, 96])
    def test_every_fp8_pair_deduces_an_fp32_result(self, lhs_dtype, rhs_dtype, n):
        """The Tensor op accepts the same four pairs as the Tile op it lowers to."""
        operands = self._mx_tensors(m=32, k=256, n=n, lhs_dtype=lhs_dtype, rhs_dtype=rhs_dtype)
        call = ir.op.tensor.matmul_mx(*operands)
        assert isinstance(call.type, ir.TensorType)
        assert call.type.dtype == pl.FP32
        assert _extents(call.type) == [32, n]
        # The operands keep their declared dtypes -- nothing coerces one side.
        assert _shaped(operands[0].type).dtype == lhs_dtype
        assert _shaped(operands[2].type).dtype == rhs_dtype

    def test_rejects_unaligned_fp8_n(self):
        with pytest.raises(ValueError, match="N divisible by 16"):
            ir.op.tensor.matmul_mx(*self._mx_tensors(n=8))

    @pytest.mark.parametrize(
        "valid_k,message",
        [
            (0, "requires positive logical valid K"),
            (64, "same scale-group count as physical K"),
            (96, "valid K divisible by 64"),
        ],
    )
    def test_fp8_valid_k_requires_aligned_physical_extent(self, valid_k, message):
        lhs, lhs_scale, rhs, rhs_scale = self._mx_tensors(k=128)
        lhs = self._with_valid_shape(lhs, pl.ND, [16, valid_k])
        rhs = self._with_valid_shape(rhs, pl.ND, [valid_k, 32])
        with pytest.raises(ValueError, match=message):
            ir.op.tensor.matmul_mx(lhs, lhs_scale, rhs, rhs_scale)

    @pytest.mark.parametrize(
        "shape,message",
        [
            ((4096, 64, 32), "valid M and N between 1 and 4095"),
            ((16, 64, 4096), "valid M and N between 1 and 4095"),
            ((16, 4096, 32), "valid K divisible by 64 and at most 4095"),
        ],
    )
    def test_fp8_valid_extents_instruction_range(self, shape, message):
        m, k, n = shape
        with pytest.raises(ValueError, match=message):
            ir.op.tensor.matmul_mx(*self._mx_tensors(m=m, k=k, n=n))

    @pytest.mark.parametrize(
        ("lhs_dtype", "rhs_dtype"),
        [
            # HF8 is an A5 Cube FP8 operand, but PTOAS gates MX through
            # isA5MxFp8InputType, which excludes HiF8 -- so it stays rejected here.
            pytest.param(DataType.HF8, DataType.HF8, id="hf8-x-hf8"),
            pytest.param(DataType.HF8, DataType.FP8E5M2, id="hf8-x-e5m2"),
            pytest.param(DataType.FP8E5M2, DataType.HF8, id="e5m2-x-hf8"),
            pytest.param(DataType.BF16, DataType.BF16, id="bf16-x-bf16"),
            pytest.param(DataType.FP16, DataType.FP16, id="fp16-x-fp16"),
            pytest.param(DataType.INT8, DataType.INT8, id="int8-x-int8"),
            pytest.param(DataType.FP8E5M2, DataType.BF16, id="e5m2-x-bf16"),
        ],
    )
    def test_rejects_unsupported_pairs(self, lhs_dtype, rhs_dtype):
        operands = self._mx_tensors(lhs_dtype=lhs_dtype, rhs_dtype=rhs_dtype)
        with pytest.raises(ValueError, match="requires FP8E4M3FN or FP8E5M2") as exc_info:
            ir.op.tensor.matmul_mx(*operands)
        message = str(exc_info.value)
        assert f"but got {lhs_dtype.to_string()} x {rhs_dtype.to_string()}" in message


class TestPackedFp4Shape:
    @pytest.mark.parametrize("dtype", [DataType.FP4E2M1X2, DataType.FP4E1M2X2])
    @pytest.mark.parametrize("type_constructor", [ir.TensorType, ir.TileType, ir.DistributedTensorType])
    def test_odd_carrier_dimensions_preserve_their_units(self, type_constructor, dtype):
        shaped_type = type_constructor([8, 15], dtype)
        assert shaped_type.dtype == dtype
        assert [dim.value for dim in shaped_type.shape if isinstance(dim, ir.ConstInt)] == [8, 15]

    @pytest.mark.parametrize("dtype", [DataType.FP4E2M1X2, DataType.FP4E1M2X2])
    def test_accepts_symbolic_carrier_last_dimension(self, dtype):
        span = ir.Span.unknown()
        carrier_width = ir.Var("carrier_width", ir.ScalarType(DataType.INDEX), span)
        tensor_type = ir.TensorType([ir.ConstInt(8, DataType.INDEX, span), carrier_width], dtype)
        assert tensor_type.dtype == dtype
        assert str(tensor_type.shape[1]) == "carrier_width"


def _tile(name, shape, dtype, *, valid_shape=None, memory=None):
    span = ir.Span.unknown()
    view = None
    if valid_shape is not None:
        view = ir.TileView(valid_shape=valid_shape, stride=[])
    return ir.Var(name, ir.TileType(shape, dtype, tile_view=view, memory_space=memory), span)


class TestMatmulMxRegistry:
    def test_memory_specs(self):
        assert not hasattr(pl, "tget_scale_addr")
        mx = ir.get_op_memory_spec("tile.matmul_mx")
        assert mx is not None
        assert mx["output_memory"] == ir.MemorySpace.Acc
        assert mx["input_constraints"] == [
            [ir.MemorySpace.Left],
            [ir.MemorySpace.LeftScale],
            [ir.MemorySpace.Right],
            [ir.MemorySpace.RightScale],
        ]
        acc = ir.get_op_memory_spec("tile.matmul_mx_acc")
        assert acc is not None
        assert acc["input_constraints"][0] == [ir.MemorySpace.Acc]
        bias = ir.get_op_memory_spec("tile.matmul_mx_bias")
        assert bias is not None
        assert bias["input_constraints"][4] == [ir.MemorySpace.Bias]
        tget = ir.get_op_memory_spec("tile.tget_scale_addr")
        assert tget is not None
        assert tget["input_constraints"] == []
        assert tget["output_memory"] == "inherit_from_input"


class TestMatmulMxTypes:
    @staticmethod
    def _mx_operands(span, *, m=16, k=64, n=32, valid=None, dtype=DataType.FP8E4M3FN):
        """Build a valid MX operand set; optional valid=(m_v, k_v, n_v)."""
        if valid is None:
            lhs = ir.Var("lhs", ir.TileType([m, k], dtype), span)
            lhs_scale = ir.Var("lhs_scale", ir.TileType([m, k // 32], DataType.FP8E8M0), span)
            rhs = ir.Var("rhs", ir.TileType([k, n], dtype), span)
            rhs_scale = ir.Var("rhs_scale", ir.TileType([k // 32, n], DataType.FP8E8M0), span)
            return lhs, lhs_scale, rhs, rhs_scale
        m_v, k_v, n_v = valid
        sk = (k + 31) // 32
        sk_v = (k_v + 31) // 32
        lhs = _tile("lhs", [m, k], dtype, valid_shape=[m_v, k_v])
        lhs_scale = _tile("lhs_scale", [m, sk], DataType.FP8E8M0, valid_shape=[m_v, sk_v])
        rhs = _tile("rhs", [k, n], dtype, valid_shape=[k_v, n_v])
        rhs_scale = _tile("rhs_scale", [sk, n], DataType.FP8E8M0, valid_shape=[sk_v, n_v])
        return lhs, lhs_scale, rhs, rhs_scale

    @pytest.mark.parametrize(("lhs_dtype", "rhs_dtype"), _MX_FP8_PAIRS)
    @pytest.mark.parametrize("n", [16, 32, 48])
    def test_type_deduction_and_variants(self, lhs_dtype, rhs_dtype, n):
        span = ir.Span.unknown()
        _, lhs_scale, _, rhs_scale = self._mx_operands(span, n=n)
        lhs = _tile("lhs", [16, 64], lhs_dtype)
        rhs = _tile("rhs", [64, n], rhs_dtype)
        call = ir.op.tile.matmul_mx(lhs, lhs_scale, rhs, rhs_scale, span)
        call_type = call.type
        assert isinstance(call_type, ir.TileType)
        assert call_type.dtype == DataType.FP32
        rows, cols = call_type.shape
        assert isinstance(rows, ir.ConstInt) and rows.value == 16
        assert isinstance(cols, ir.ConstInt) and cols.value == n

        acc = ir.Var("acc", ir.TileType([16, n], DataType.FP32), span)
        acc_call = ir.op.tile.matmul_mx_acc(acc, lhs, lhs_scale, rhs, rhs_scale, span)
        assert acc_call.op.name == ir.get_op("tile.matmul_mx_acc").name

        bias = ir.Var("bias", ir.TileType([1, n], DataType.FP32), span)
        bias_call = ir.op.tile.matmul_mx_bias(lhs, lhs_scale, rhs, rhs_scale, bias, span)
        assert bias_call.op.name == ir.get_op("tile.matmul_mx_bias").name

    @pytest.mark.parametrize("n", [16, 48])
    def test_fp8_rhs_boxed_n_alignment(self, n):
        span = ir.Span.unknown()
        lhs, lhs_scale, _, rhs_scale = self._mx_operands(span, n=n)
        row_box = ir.TileView(blayout=ir.TileLayout.col_major, slayout=ir.TileLayout.row_major, fractal=512)
        col_box = ir.TileView(blayout=ir.TileLayout.row_major, slayout=ir.TileLayout.col_major, fractal=512)
        rhs = ir.Var("rhs", ir.TileType([64, n], DataType.FP8E4M3FN, tile_view=row_box), span)
        with pytest.raises(ValueError, match="physical N divisible by 32"):
            ir.op.tile.matmul_mx(lhs, lhs_scale, rhs, rhs_scale, span)

        rhs = ir.Var("rhs", ir.TileType([64, n], DataType.FP8E4M3FN, tile_view=col_box), span)
        assert _extents(ir.op.tile.matmul_mx(lhs, lhs_scale, rhs, rhs_scale, span).type) == [16, n]

        padded_n = (n + 31) // 32 * 32
        lhs, lhs_scale, _, rhs_scale = self._mx_operands(span, n=padded_n, valid=(16, 64, n))
        row_box = ir.TileView(
            blayout=ir.TileLayout.col_major,
            slayout=ir.TileLayout.row_major,
            fractal=512,
            valid_shape=[64, n],
        )
        rhs = ir.Var("rhs", ir.TileType([64, padded_n], DataType.FP8E4M3FN, tile_view=row_box), span)
        call = ir.op.tile.matmul_mx(lhs, lhs_scale, rhs, rhs_scale, span)
        assert _extents(call.type) == [16, padded_n]
        assert isinstance(call.type, ir.TileType)
        assert [
            d.value for d in call.type.get_effective_tile_view().valid_shape if isinstance(d, ir.ConstInt)
        ] == [16, n]

    def test_rejects_reused_scale_between_operands(self):
        """A/B scales require distinct operand tiles and layouts."""
        span = ir.Span.unknown()
        lhs, scale, rhs, _ = self._mx_operands(span, m=32, k=1024, n=32)

        with pytest.raises(ValueError, match="requires distinct lhs_scale and rhs_scale tiles"):
            ir.op.tile.matmul_mx(lhs, scale, rhs, scale, span)

    @pytest.mark.parametrize("dtype", [DataType.FP4E2M1X2, DataType.FP4E1M2X2])
    @pytest.mark.parametrize("resident", [False, True])
    def test_native_mxfp4_uses_logical_geometry(self, dtype, resident):
        span = ir.Span.unknown()
        # ND A and DN B pack K; L0A/L0B instead pack M/N. Both describe
        # the same logical [32,128] x [128,64], with a [24,48] valid result.
        lhs_view = ir.TileView(
            blayout=ir.TileLayout.col_major if resident else ir.TileLayout.row_major,
            valid_shape=[12, 128] if resident else [24, 64],
        )
        rhs_view = ir.TileView(
            blayout=ir.TileLayout.row_major if resident else ir.TileLayout.col_major,
            valid_shape=[128, 24] if resident else [64, 48],
        )
        lhs = ir.Var("a", ir.TileType([16, 128] if resident else [32, 64], dtype, tile_view=lhs_view), span)
        rhs = ir.Var("b", ir.TileType([128, 32] if resident else [64, 64], dtype, tile_view=rhs_view), span)
        sa = _tile("sa", [32, 4], DataType.FP8E8M0, valid_shape=[24, 4])
        sb = _tile("sb", [4, 64], DataType.FP8E8M0, valid_shape=[4, 48])
        operands = (lhs, sa, rhs, sb)
        call = ir.op.tile.matmul_mx(*operands, span)
        assert isinstance(call.type, ir.TileType)
        assert call.type.tile_view is not None
        assert [d.value for d in call.type.shape if isinstance(d, ir.ConstInt)] == [32, 64]
        assert [d.value for d in call.type.tile_view.valid_shape if isinstance(d, ir.ConstInt)] == [24, 48]
        acc = ir.Var("acc", call.type, span)
        bias = _tile("bias", [1, 64], DataType.FP32, valid_shape=[1, 48])
        accumulated = ir.op.tile.matmul_mx_acc(acc, *operands, span)
        biased = ir.op.tile.matmul_mx_bias(*operands, bias, span)
        assert isinstance(accumulated.type, ir.TileType)
        assert isinstance(biased.type, ir.TileType)
        assert accumulated.type.dtype == DataType.FP32
        assert biased.type.dtype == DataType.FP32
        with pytest.raises(ValueError, match="lhs_scale physical rows"):
            ir.op.tile.matmul_mx(lhs, _tile("raw_scale", [16, 4], DataType.FP8E8M0), rhs, sb, span)

    @pytest.mark.parametrize("dtype", [DataType.FP4E2M1X2, DataType.FP4E1M2X2])
    def test_rejects_mixed_fp4_fp8(self, dtype):
        span = ir.Span.unknown()
        lhs, lhs_scale, _, rhs_scale = self._mx_operands(span, n=64)
        rhs = ir.Var("rhs", ir.TileType([64, 32], dtype), span)
        with pytest.raises(ValueError, match="mixed FP4 and FP8"):
            ir.op.tile.matmul_mx(lhs, lhs_scale, rhs, rhs_scale, span)

    def test_rejects_wrong_dtypes_and_alignment(self):
        span = ir.Span.unknown()
        lhs, lhs_scale, rhs, rhs_scale = self._mx_operands(span, dtype=DataType.FP8E5M2)
        with pytest.raises(ValueError, match="requires lhs dtype FP8E4M3FN, FP8E5M2, or packed FP4"):
            ir.op.tile.matmul_mx(_tile("lhs", [16, 64], DataType.HF8), lhs_scale, rhs, rhs_scale, span)
        with pytest.raises(ValueError, match="requires rhs dtype FP8E4M3FN, FP8E5M2, or packed FP4"):
            ir.op.tile.matmul_mx(lhs, lhs_scale, _tile("rhs", [64, 32], DataType.FP16), rhs_scale, span)

        # scale must be FP8E8M0
        lhs, _, rhs, rhs_scale = self._mx_operands(span)
        with pytest.raises(ValueError, match="FP8E8M0"):
            ir.op.tile.matmul_mx(
                lhs, ir.Var("ls", ir.TileType([16, 2], DataType.FP16), span), rhs, rhs_scale, span
            )
        # M%16 / K%64 / N%16 (FP8)
        with pytest.raises(ValueError, match="divisible by 16"):
            ir.op.tile.matmul_mx(*self._mx_operands(span, m=8), span)
        with pytest.raises(ValueError, match="divisible by 64"):
            ir.op.tile.matmul_mx(*self._mx_operands(span, k=96), span)
        with pytest.raises(ValueError, match=r"physical N divisible by 16 for fp8e4m3fn"):
            ir.op.tile.matmul_mx(*self._mx_operands(span, n=8), span)

    @pytest.mark.parametrize(
        ("rhs_k", "rhs_scale_groups", "error"),
        [
            pytest.param(96, 3, "rhs K", id="misaligned-rhs-k"),
            pytest.param(0, 1, "rhs K", id="non-positive-rhs-k"),
            pytest.param(128, 2, "rhs_scale physical rows=4", id="wrong-rhs-scale-groups"),
        ],
    )
    def test_rejects_invalid_constant_rhs_k_when_lhs_k_is_symbolic(self, rhs_k, rhs_scale_groups, error):
        """Constant RHS K and scale groups are validated independently of symbolic LHS K."""
        span = ir.Span.unknown()
        k_sym = ir.Var("K", ir.ScalarType(DataType.INDEX), span)
        m16 = ir.ConstInt(16, DataType.INDEX, span)
        n32 = ir.ConstInt(32, DataType.INDEX, span)
        lhs = ir.Var("lhs", ir.TileType([m16, k_sym], DataType.FP8E4M3FN), span)
        lhs_scale = ir.Var(
            "ls", ir.TileType([m16, ir.ConstInt(2, DataType.INDEX, span)], DataType.FP8E8M0), span
        )
        rhs = ir.Var(
            "rhs",
            ir.TileType([ir.ConstInt(rhs_k, DataType.INDEX, span), n32], DataType.FP8E4M3FN),
            span,
        )
        rhs_scale = ir.Var(
            "rs",
            ir.TileType([ir.ConstInt(rhs_scale_groups, DataType.INDEX, span), n32], DataType.FP8E8M0),
            span,
        )

        with pytest.raises(ValueError, match=error):
            ir.op.tile.matmul_mx(lhs, lhs_scale, rhs, rhs_scale, span)

    def test_valid_shape_contract(self):
        span = ir.Span.unknown()
        with pytest.raises(ValueError, match="valid K divisible by 64"):
            ir.op.tile.matmul_mx(*self._mx_operands(span, valid=(16, 48, 32)), span)

        # propagate contracted M/N valid into Acc output
        call = ir.op.tile.matmul_mx(*self._mx_operands(span, valid=(7, 64, 17)), span)
        call_type = call.type
        assert isinstance(call_type, ir.TileType)
        valid_rows, valid_cols = call_type.get_effective_tile_view().valid_shape
        assert isinstance(valid_rows, ir.ConstInt) and valid_rows.value == 7
        assert isinstance(valid_cols, ir.ConstInt) and valid_cols.value == 17

        with pytest.raises(ValueError, match="matching valid K"):
            lhs = _tile("lhs", [16, 64], DataType.FP8E4M3FN, valid_shape=[16, 48])
            lhs_scale = _tile("ls", [16, 2], DataType.FP8E8M0)
            rhs = _tile("rhs", [64, 32], DataType.FP8E4M3FN, valid_shape=[40, 32])
            rhs_scale = _tile("rs", [2, 32], DataType.FP8E8M0)
            ir.op.tile.matmul_mx(lhs, lhs_scale, rhs, rhs_scale, span)

        with pytest.raises(ValueError, match="physical cols"):
            lhs, _, rhs, rhs_scale = self._mx_operands(span)
            ir.op.tile.matmul_mx(
                lhs, ir.Var("ls", ir.TileType([16, 1], DataType.FP8E8M0), span), rhs, rhs_scale, span
            )

        with pytest.raises(ValueError, match="valid cols"):
            lhs = _tile("lhs", [16, 64], DataType.FP8E4M3FN, valid_shape=[16, 64])
            lhs_scale = _tile("ls", [16, 2], DataType.FP8E8M0, valid_shape=[16, 1])
            rhs = _tile("rhs", [64, 32], DataType.FP8E4M3FN, valid_shape=[64, 32])
            rhs_scale = _tile("rs", [2, 32], DataType.FP8E8M0, valid_shape=[2, 32])
            ir.op.tile.matmul_mx(lhs, lhs_scale, rhs, rhs_scale, span)

        with pytest.raises(ValueError, match="positive valid K"):
            ir.op.tile.matmul_mx(*self._mx_operands(span, valid=(16, 0, 32)), span)

        # ceil(validK/32) must equal ceil(physicalK/32) (PTOAS matmul_mx vs tget)
        with pytest.raises(ValueError, match="scale-group count"):
            ir.op.tile.matmul_mx(*self._mx_operands(span, k=128, valid=(16, 64, 32)), span)

        # acc valid_shape must match MX output valid M/N
        acc = _tile("acc", [16, 32], DataType.FP32, valid_shape=[16, 32])
        with pytest.raises(ValueError, match="acc valid rows"):
            ir.op.tile.matmul_mx_acc(acc, *self._mx_operands(span, valid=(8, 64, 16)), span)

    @pytest.mark.parametrize(
        "shape,valid,message",
        [
            ((16, 64, 32), (0, 64, 32), "valid M and N between 1 and 4095"),
            ((16, 64, 32), (16, 64, 0), "valid M and N between 1 and 4095"),
            ((4096, 64, 32), (4096, 64, 32), "valid M and N between 1 and 4095"),
            ((16, 64, 4096), (16, 64, 4096), "valid M and N between 1 and 4095"),
            ((16, 4096, 32), (16, 4096, 32), "valid K divisible by 64 and at most 4095"),
        ],
    )
    def test_valid_extents_instruction_range(self, shape, valid, message):
        m, k, n = shape
        with pytest.raises(ValueError, match=message):
            ir.op.tile.matmul_mx(*self._mx_operands(ir.Span.unknown(), m=m, k=k, n=n, valid=valid))

    def test_narrowed_rows_stamp_compact_and_full_rows_do_not(self):
        """Issue #2470: MX shares the L0C stride contract of the plain matmuls.

        ``mad`` takes M from the lhs *valid* rows and lays L0C out at
        ceil(M/16)*16, while the Acc readers key off the physical ``Rows``
        unless the tile is compact.  All three MX ops route their output type
        through the same deducer, so ``matmul_mx`` covers the family.
        """
        span = ir.Span.unknown()

        narrowed = ir.op.tile.matmul_mx(*self._mx_operands(span, valid=(8, 64, 16)), span).type
        assert isinstance(narrowed, ir.TileType)
        assert narrowed.get_effective_tile_view().compact == ir.CompactMode.normal

        full = ir.op.tile.matmul_mx(*self._mx_operands(span, valid=(16, 64, 32)), span).type
        assert isinstance(full, ir.TileType)
        assert full.get_effective_tile_view().compact == ir.CompactMode.null

    @pytest.mark.parametrize(
        ("index", "name", "shape", "dtype", "valid_shape"),
        [
            pytest.param(0, "lhs", [16, 64], DataType.FP8E4M3FN, [16], id="lhs"),
            pytest.param(1, "lhs_scale", [16, 2], DataType.FP8E8M0, [16], id="lhs-scale"),
            pytest.param(2, "rhs", [64, 32], DataType.FP8E4M3FN, [64], id="rhs"),
            pytest.param(3, "rhs_scale", [2, 32], DataType.FP8E8M0, [2], id="rhs-scale"),
        ],
    )
    def test_rejects_rank_mismatched_operand_valid_shape(self, index, name, shape, dtype, valid_shape):
        span = ir.Span.unknown()
        operands = list(self._mx_operands(span))
        operands[index] = _tile(name, shape, dtype, valid_shape=valid_shape)

        with pytest.raises(ValueError, match=r"valid_shape rank \(1\) must match.*rank \(2\)"):
            ir.op.tile.matmul_mx(*operands, span)

    def test_rejects_rank_mismatched_acc_and_bias_valid_shape(self):
        span = ir.Span.unknown()
        operands = self._mx_operands(span)

        with pytest.raises(ValueError, match=r"valid_shape rank \(1\) must match.*rank \(2\)"):
            ir.op.tile.matmul_mx_acc(_tile("acc", [16, 32], DataType.FP32, valid_shape=[16]), *operands, span)

        with pytest.raises(ValueError, match=r"valid_shape rank \(1\) must match.*rank \(2\)"):
            ir.op.tile.matmul_mx_bias(*operands, _tile("bias", [1, 32], DataType.FP32, valid_shape=[1]), span)

    def test_bias_row_covers_valid_output(self):
        span = ir.Span.unknown()
        lhs, lhs_scale, rhs, rhs_scale = self._mx_operands(span, valid=(8, 64, 16))
        wide = _tile("wide", [1, 64], DataType.FP32, valid_shape=[1, 48])
        assert isinstance(
            ir.op.tile.matmul_mx_bias(lhs, lhs_scale, rhs, rhs_scale, wide, span).type, ir.TileType
        )
        bias = _tile("bias", [1, 32], DataType.FP32, valid_shape=[1, 8])
        with pytest.raises(ValueError, match="bias valid N"):
            ir.op.tile.matmul_mx_bias(lhs, lhs_scale, rhs, rhs_scale, bias, span)


class TestTGetScaleAddr:
    @pytest.mark.parametrize("dtype", [DataType.FP8E4M3FN, DataType.FP8E5M2])
    def test_binds_and_rejects(self, dtype):
        span = ir.Span.unknown()
        dst = _tile("rbs", [2, 32], DataType.FP8E8M0, memory=ir.MemorySpace.RightScale)
        src = _tile("rb", [64, 32], dtype, memory=ir.MemorySpace.Right)
        call = ir.op.tile.tget_scale_addr(dst, src, span)
        call_type = call.type
        assert isinstance(call_type, ir.TileType)
        assert call_type.memory_space == ir.MemorySpace.RightScale

        fp4_src = _tile("fp4_rb", [64, 32], DataType.FP4E2M1X2, memory=ir.MemorySpace.Right)
        with pytest.raises(ValueError, match="dst_scale physical cols=64"):
            ir.op.tile.tget_scale_addr(dst, fp4_src, span)
        fp4_scale = _tile("fp4_scale", [2, 64], DataType.FP8E8M0, memory=ir.MemorySpace.RightScale)
        fp4_bound = ir.op.tile.tget_scale_addr(fp4_scale, fp4_src, span)
        assert isinstance(fp4_bound.type, ir.TileType)
        assert fp4_bound.type.memory_space == ir.MemorySpace.RightScale

        with pytest.raises(ValueError, match="LeftScale↔Left|RightScale↔Right"):
            ir.op.tile.tget_scale_addr(
                _tile("las", [16, 2], DataType.FP8E8M0, memory=ir.MemorySpace.LeftScale),
                _tile("rb", [64, 32], DataType.FP8E4M3FN, memory=ir.MemorySpace.Right),
                span,
            )
        with pytest.raises(ValueError, match="FP8E8M0"):
            ir.op.tile.tget_scale_addr(
                _tile("las", [16, 2], DataType.UINT8, memory=ir.MemorySpace.LeftScale),
                _tile("la", [16, 64], DataType.FP8E4M3FN, memory=ir.MemorySpace.Left),
                span,
            )
        with pytest.raises(ValueError, match="requires src dtype FP8E4M3FN"):
            ir.op.tile.tget_scale_addr(
                _tile("las", [16, 2], DataType.FP8E8M0, memory=ir.MemorySpace.LeftScale),
                _tile("la", [16, 64], DataType.FP16, memory=ir.MemorySpace.Left),
                span,
            )
        with pytest.raises(ValueError, match="physical cols|dst_scale shape"):
            ir.op.tile.tget_scale_addr(
                _tile("las", [16, 1], DataType.FP8E8M0, memory=ir.MemorySpace.LeftScale),
                _tile("la", [16, 64], DataType.FP8E4M3FN, memory=ir.MemorySpace.Left),
                span,
            )

    def test_requires_resolved_memory_spaces(self):
        span = ir.Span.unknown()
        with pytest.raises(ValueError, match="resolved dst_scale and src memory spaces"):
            ir.op.tile.tget_scale_addr(
                _tile("scale", [16, 2], DataType.FP8E8M0),
                _tile("data", [16, 64], DataType.FP8E4M3FN),
                span,
            )

    @pytest.mark.parametrize("malformed_operand", ["scale", "data"])
    def test_rejects_rank_mismatched_valid_shape(self, malformed_operand):
        span = ir.Span.unknown()
        dst = _tile(
            "las",
            [16, 2],
            DataType.FP8E8M0,
            valid_shape=[16] if malformed_operand == "scale" else [16, 2],
            memory=ir.MemorySpace.LeftScale,
        )
        src = _tile(
            "la",
            [16, 64],
            DataType.FP8E4M3FN,
            valid_shape=[16] if malformed_operand == "data" else [16, 64],
            memory=ir.MemorySpace.Left,
        )

        with pytest.raises(ValueError, match=r"valid_shape rank \(1\) must match.*rank \(2\)"):
            ir.op.tile.tget_scale_addr(dst, src, span)


def test_gemv_mx_uses_valid_k_for_scale_geometry():
    lhs = _tile("lhs", [1, 512], pl.FP8E4M3FN, valid_shape=[1, 128], memory=pl.Mem.Left)
    lhs_scale = _tile("lhs_scale", [1, 4], pl.FP8E8M0, memory=pl.Mem.LeftScale)
    rhs = _tile("rhs", [128, 32], pl.FP8E5M2, valid_shape=[128, 24], memory=pl.Mem.Right)
    rhs_scale = _tile("rhs_scale", [4, 32], pl.FP8E8M0, valid_shape=[4, 24], memory=pl.Mem.RightScale)

    call = ir.op.tile.gemv_mx(lhs, lhs_scale, rhs, rhs_scale)
    result_type = call.type
    assert isinstance(result_type, ir.TileType)
    assert result_type.dtype == pl.FP32
    assert [str(d) for d in result_type.shape] == ["16", "32"]
    assert result_type.tile_view is not None
    assert [str(d) for d in result_type.tile_view.valid_shape] == ["1", "24"]
    bound_scale_type = ir.op.tile.tget_scale_addr(lhs_scale, lhs).type
    assert isinstance(bound_scale_type, ir.TileType)
    assert [str(d) for d in bound_scale_type.shape] == ["1", "4"]

    extra_groups = _tile("extra_groups", [1, 8], pl.FP8E8M0)
    with pytest.raises(ValueError, match="requires lhs_scale physical cols=4"):
        ir.op.tile.gemv_mx(lhs, extra_groups, rhs, rhs_scale)


def test_gemv_mx_requires_aligned_valid_k():
    lhs = _tile("lhs", [1, 512], pl.FP8E4M3FN, valid_shape=[1, 96], memory=pl.Mem.Left)
    lhs_scale = _tile("lhs_scale", [1, 3], pl.FP8E8M0, memory=pl.Mem.LeftScale)
    rhs = _tile("rhs", [128, 32], pl.FP8E5M2, valid_shape=[96, 32], memory=pl.Mem.Right)
    rhs_scale = _tile("rhs_scale", [3, 32], pl.FP8E8M0, memory=pl.Mem.RightScale)
    with pytest.raises(ValueError, match="valid K divisible by 64"):
        ir.op.tile.gemv_mx(lhs, lhs_scale, rhs, rhs_scale)


def test_gemv_mx_rejects_matrix_lhs():
    lhs = _tile("lhs", [16, 128], pl.FP8E4M3FN)
    lhs_scale = _tile("lhs_scale", [16, 4], pl.FP8E8M0)
    rhs = _tile("rhs", [128, 32], pl.FP8E5M2)
    rhs_scale = _tile("rhs_scale", [4, 32], pl.FP8E8M0)
    with pytest.raises(ValueError, match="requires lhs physical and valid M to be 1"):
        ir.op.tile.gemv_mx(lhs, lhs_scale, rhs, rhs_scale)


def test_gemv_mx_accepts_unsigned_constant_valid_row():
    span = ir.Span.unknown()
    lhs = _tile("lhs", [1, 512], pl.FP8E4M3FN, memory=pl.Mem.Left)
    narrowed_lhs = ir.op.tile.set_validshape(lhs, ir.ConstInt(1, pl.UINT64, span), 128)
    lhs_scale = _tile("lhs_scale", [1, 4], pl.FP8E8M0, memory=pl.Mem.LeftScale)
    rhs = _tile("rhs", [128, 32], pl.FP8E5M2, memory=pl.Mem.Right)
    rhs_scale = _tile("rhs_scale", [4, 32], pl.FP8E8M0, memory=pl.Mem.RightScale)
    assert isinstance(ir.op.tile.gemv_mx(narrowed_lhs, lhs_scale, rhs, rhs_scale).type, ir.TileType)


@pytest.mark.parametrize("dtype", [pl.FP32, pl.FP16, pl.INT8, pl.FP8E4M3FN, pl.FP4E2M1X2])
def test_single_row_mat_to_left_checks_transfer_bytes(dtype):
    block = 512 // dtype.get_byte()
    row_view = ir.TileView(blayout=ir.TileLayout.row_major, slayout=ir.TileLayout.none_box)
    for width in (block // 2, block):
        mat = ir.Var("mat", ir.TileType([1, width], dtype, None, row_view, pl.Mem.Mat), ir.Span.unknown())
        if width < block:
            with pytest.raises(ValueError, match="padded to a multiple of 512 bytes"):
                ir.op.tile.move(mat, target_memory=pl.Mem.Left)
        else:
            assert isinstance(ir.op.tile.move(mat, target_memory=pl.Mem.Left).type, ir.TileType)


@pytest.mark.parametrize("dtype", [pl.FP4E2M1X2, pl.FP4E1M2X2])
def test_packed_fp4_left_one_row_reserved_for_gemv_vector(dtype):
    span = ir.Span.unknown()
    row_view = ir.TileView(blayout=ir.TileLayout.row_major, slayout=ir.TileLayout.none_box)
    mat = ir.Var("mat", ir.TileType([2, 512], dtype, None, row_view, pl.Mem.Mat), span)
    with pytest.raises(ValueError, match="cannot produce a one-row packed FP4 Left tile from a matrix"):
        ir.op.tile.move(mat, target_memory=pl.Mem.Left)
    # The source window has two logical rows, but ND-to-Left repacking
    # halves the carrier-row count. This must not become the GEMV encoding.
    with pytest.raises(ValueError, match="cannot produce a one-row packed FP4 Left tile from a matrix"):
        ir.op.tile.extract(mat, 0, 0, [2, 128], target_memory=pl.Mem.Left)

    boxed_view = ir.TileView(blayout=ir.TileLayout.col_major, slayout=ir.TileLayout.row_major)
    lhs = ir.Var("lhs", ir.TileType([32, 128], dtype, None, boxed_view, pl.Mem.Left), span)
    with pytest.raises(ValueError, match="cannot reduce a packed FP4 Left matrix to one carrier row"):
        ir.op.tile.slice(lhs, [1, 128], [16, 0])
    matrix = ir.Var("matrix", ir.TileType([32, 128], dtype, None, boxed_view, pl.Mem.Mat), span)
    with pytest.raises(ValueError, match="cannot produce a one-row packed FP4 Left tile from a matrix"):
        ir.op.tile.extract(matrix, 0, 0, [1, 128], target_memory=pl.Mem.Left)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
