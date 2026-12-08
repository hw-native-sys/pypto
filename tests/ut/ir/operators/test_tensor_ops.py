# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Comprehensive tests for tensor operations.

Tests cover:
- Memory operations (create, slice, assemble)
- Matrix multiplication (matmul)
- Reduction operations (row_max, row_sum)
- Unary operations (exp, cast)
- Binary operations (maximum)
- Python helper functions
"""

import math

import pypto.language as pl
import pytest
from pypto import DataType, ir
from pypto.ir.op import tensor

_OP_TENSOR_CREATE = ir.get_op("tensor.create").name
_OP_TENSOR_DIM = ir.get_op("tensor.dim").name
_OP_TENSOR_EXPAND_CLONE = ir.get_op("tensor.expand_clone").name
_OP_TENSOR_FMODS = ir.get_op("tensor.fmods").name
_OP_TENSOR_GATHER = ir.get_op("tensor.gather").name
_OP_TENSOR_GATHER_MASK = ir.get_op("tensor.gather_mask").name
_OP_TENSOR_MAXIMUM = ir.get_op("tensor.maximum").name
_OP_TENSOR_MINIMUM = ir.get_op("tensor.minimum").name
_OP_TENSOR_READ = ir.get_op("tensor.read").name
_OP_TENSOR_RESHAPE = ir.get_op("tensor.reshape").name
_OP_TENSOR_RSQRT = ir.get_op("tensor.rsqrt").name
_OP_TENSOR_SCATTER = ir.get_op("tensor.scatter").name
_OP_TENSOR_SCATTER_MASK = ir.get_op("tensor.scatter_mask").name
_OP_TENSOR_SCATTER_UPDATE = ir.get_op("tensor.scatter_update").name
_OP_TENSOR_SET_VALIDSHAPE = ir.get_op("tensor.set_validshape").name
_OP_TENSOR_SLICE = ir.get_op("tensor.slice").name
_OP_TENSOR_TRANSPOSE = ir.get_op("tensor.transpose").name
_OP_TENSOR_WRITE = ir.get_op("tensor.write").name


def _tensor_var(name: str, shape: list[int], dtype: DataType = DataType.FP16) -> ir.Var:
    """Build a Var of TensorType with the given static shape."""
    span = ir.Span.unknown()
    dims = [ir.ConstInt(d, DataType.INT32, span) for d in shape]
    return ir.Var(name, ir.TensorType(dims, dtype), span)


def _const_shape(call: ir.Call) -> list[int]:
    """Return the deduced output shape of a tensor op call, requiring every dim static."""
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    dims = []
    for dim in result_type.shape:
        assert isinstance(dim, ir.ConstInt)
        dims.append(dim.value)
    return dims


def test_tensor_create():
    """Test tensor.create operation."""
    # Create a 2D tensor [4, 8] with FP32
    call = ir.op.tensor.create([4, 8], DataType.FP32)

    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_CREATE

    # Check result type
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32
    assert len(result_type.shape) == 2


def test_tensor_slice():
    """Test tensor.slice operation."""
    span = ir.Span.unknown()

    # Create a tensor variable [16, 32]
    dim16 = ir.ConstInt(16, DataType.INT32, span)
    dim32 = ir.ConstInt(32, DataType.INT32, span)
    tensor_type = ir.TensorType([dim16, dim32], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)

    # Create a slice [8, 16]
    call = ir.op.tensor.slice(tensor_var, [8, 16], [0, 0])

    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_SLICE

    # Check result type
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP16


def test_tensor_matmul():
    """Test tensor.matmul operation."""
    span = ir.Span.unknown()

    # Create two tensors [4, 8] and [8, 16]
    dim4 = ir.ConstInt(4, DataType.INT32, span)
    dim8 = ir.ConstInt(8, DataType.INT32, span)
    dim16 = ir.ConstInt(16, DataType.INT32, span)

    lhs_type = ir.TensorType([dim4, dim8], DataType.FP32)
    rhs_type = ir.TensorType([dim8, dim16], DataType.FP32)

    lhs = ir.Var("lhs", lhs_type, span)
    rhs = ir.Var("rhs", rhs_type, span)

    # Perform matmul
    call = ir.op.tensor.matmul(lhs, rhs, out_dtype=DataType.FP32)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.matmul").name

    # Check result type - should be [4, 16]
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32
    assert len(result_type.shape) == 2


def test_tensor_matmul_with_transpose():
    """Test tensor.matmul with transpose flags."""
    span = ir.Span.unknown()

    # Create tensors
    dim4 = ir.ConstInt(4, DataType.INT32, span)
    dim8 = ir.ConstInt(8, DataType.INT32, span)

    lhs_type = ir.TensorType([dim8, dim4], DataType.FP16)  # [8, 4]
    rhs_type = ir.TensorType([dim8, dim4], DataType.FP16)  # [8, 4]

    lhs = ir.Var("lhs", lhs_type, span)
    rhs = ir.Var("rhs", rhs_type, span)

    # Transpose lhs: [8, 4]^T x [8, 4] -> [4, 4]
    call = ir.op.tensor.matmul(lhs, rhs, out_dtype=DataType.FP16, a_trans=True, b_trans=False)

    assert isinstance(call, ir.Call)
    assert _const_shape(call) == [4, 4]


@pytest.mark.parametrize("a_trans,b_trans", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("valid_m,valid_n", [(17, 32), (32, 24), (17, 24), (32, 32)])
def test_tensor_matmul_valid_shape(valid_m, valid_n, a_trans, b_trans):
    """Transpose maps physical and valid axes identically without shrinking storage."""
    lhs_shape, rhs_shape = [32, 128], [128, 32]
    lhs_valid, rhs_valid = [valid_m, 128], [128, valid_n]
    if a_trans:
        lhs_shape, lhs_valid = lhs_shape[::-1], lhs_valid[::-1]
    if b_trans:
        rhs_shape, rhs_valid = rhs_shape[::-1], rhs_valid[::-1]
    lhs = _partial_tensor_var(lhs_shape, lhs_valid, name="a", dtype=DataType.FP16)
    rhs = _partial_tensor_var(rhs_shape, rhs_valid, name="b", dtype=DataType.FP16)
    call = tensor.matmul(lhs, rhs, a_trans=a_trans, b_trans=b_trans, out_dtype=DataType.FP32)
    assert isinstance(call.type, ir.TensorType)
    assert _const_shape(call) == [32, 32]
    assert _valid_of(call.type) == [valid_m, valid_n]
    assert call.type.dtype == DataType.FP32
    if (valid_m, valid_n) == (32, 32):
        assert call.type.tensor_view is None


@pytest.mark.parametrize("explicit", [False, True])
def test_tensor_matmul_full_valid_shape_is_canonical(explicit):
    """Both omitted and explicit full valid shapes retain the original bare type."""
    make = _partial_tensor_var if explicit else lambda shape, valid: _tensor_var("t", shape)
    call = tensor.matmul(make([32, 128], [32, 128]), make([128, 32], [128, 32]))
    assert isinstance(call.type, ir.TensorType)
    assert _const_shape(call) == [32, 32]
    assert call.type.tensor_view is None


@pytest.mark.parametrize("a_trans,b_trans", [(False, False), (True, False), (False, True), (True, True)])
def test_tensor_matmul_symbolic_valid_shape(a_trans, b_trans):
    """Runtime M/N expressions survive inference verbatim."""
    span = ir.Span.unknown()
    m = ir.Var("m", ir.ScalarType(DataType.INDEX), span)
    n = ir.Var("n", ir.ScalarType(DataType.INDEX), span)
    valid_m = ir.Add(m, ir.ConstInt(1, DataType.INDEX, span), DataType.INDEX, span)
    lhs = _partial_tensor_var(
        [128, 32] if a_trans else [32, 128], [128, valid_m] if a_trans else [valid_m, 128]
    )
    rhs = _partial_tensor_var([32, 128] if b_trans else [128, 32], [n, 128] if b_trans else [128, n])
    result = tensor.matmul(lhs, rhs, a_trans=a_trans, b_trans=b_trans)
    assert _const_shape(result) == [32, 32]
    assert isinstance(result.type, ir.TensorType)
    assert result.type.tensor_view is not None
    ir.assert_structural_equal(result.type.tensor_view.valid_shape[0], valid_m)
    ir.assert_structural_equal(result.type.tensor_view.valid_shape[1], n)


def test_tensor_matmul_does_not_inherit_input_storage_view():
    """A product has fresh ND storage, independent of operand strides/layout/pad."""
    span = ir.Span.unknown()
    lhs = ir.Var(
        "a",
        ir.TensorType(
            [32, 128],
            DataType.FP16,
            memref=ir.MemRef("input_storage", 64, 16384, span),
            tensor_view=ir.TensorView([256, 1], ir.TensorLayout.NZ, [17, 128], ir.PadValue.zero),
        ),
        span,
    )
    rhs = _partial_tensor_var([128, 32], [128, 24], dtype=DataType.FP16)
    result = tensor.matmul(lhs, rhs).type
    assert isinstance(result, ir.TensorType)
    assert result.tensor_view is not None
    assert _valid_of(result) == [17, 24]
    assert result.memref is None
    assert result.tensor_view.stride == []
    assert result.tensor_view.layout == ir.TensorLayout.ND
    assert result.tensor_view.pad == ir.PadValue.null


@pytest.mark.parametrize("a_trans,b_trans", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("lhs_k,rhs_k", [(128, 128), (64, 128), (128, 64)])
def test_tensor_matmul_valid_k_matches_tile_contract(a_trans, b_trans, lhs_k, rhs_k):
    """RHS must cover LHS valid K; a smaller RHS is rejected instead of taking min."""
    lhs = _partial_tensor_var([128, 32] if a_trans else [32, 128], [lhs_k, 17] if a_trans else [17, lhs_k])
    rhs = _partial_tensor_var([32, 128] if b_trans else [128, 32], [24, rhs_k] if b_trans else [rhs_k, 24])
    if lhs_k > rhs_k:
        with pytest.raises(ValueError, match="rhs valid K to cover lhs valid K"):
            tensor.matmul(lhs, rhs, a_trans=a_trans, b_trans=b_trans)
    else:
        result = tensor.matmul(lhs, rhs, a_trans=a_trans, b_trans=b_trans)
        assert _const_shape(result) == [32, 32]
        assert _valid_of(result.type) == [17, 24]


def test_tensor_matmul_rejects_physical_k_mismatch_even_with_equal_valid_k():
    """Valid extents cannot make incompatible physical K boxes legal."""
    with pytest.raises(ValueError, match="matching inner dimensions"):
        tensor.matmul(_partial_tensor_var([32, 128], [17, 64]), _partial_tensor_var([64, 32], [64, 24]))


@pytest.mark.parametrize(
    "lhs_shape,lhs_valid,rhs_shape,rhs_valid,expected",
    [
        ([128], [64], [128], [64], []),
        ([32, 128], [17, 128], [128], [128], [32]),
        ([128], [128], [128, 32], [128, 24], [32]),
        ([2, 32, 128], [2, 17, 128], [2, 128, 32], [2, 128, 24], [2, 32, 32]),
    ],
)
def test_tensor_matmul_other_ranks_keep_existing_inference(
    lhs_shape, lhs_valid, rhs_shape, rhs_valid, expected
):
    """The 2D fix does not introduce vector or batched valid-shape semantics."""
    result = tensor.matmul(
        _partial_tensor_var(lhs_shape, lhs_valid), _partial_tensor_var(rhs_shape, rhs_valid)
    )
    assert _const_shape(result) == expected
    assert isinstance(result.type, ir.TensorType)
    assert result.type.tensor_view is None


@pytest.mark.parametrize("window_side", ["lhs", "rhs", "both"])
def test_tensor_matmul_partial_window_keeps_existing_inference(window_side):
    """Distributed operands still produce the existing fresh full-valid local tensor."""
    lhs_factory = _partial_distributed_tensor_var if window_side in ("lhs", "both") else _partial_tensor_var
    rhs_factory = _partial_distributed_tensor_var if window_side in ("rhs", "both") else _partial_tensor_var
    result = tensor.matmul(lhs_factory([32, 128], [17, 128]), rhs_factory([128, 32], [128, 24]))
    assert _const_shape(result) == [32, 32]
    assert isinstance(result.type, ir.TensorType)
    assert not isinstance(result.type, ir.DistributedTensorType)
    assert result.type.tensor_view is None


def test_tensor_matmul_acc_partial_inputs_keep_existing_inference():
    """Accumulator inference is independent of fresh-product valid-shape propagation."""
    result = tensor.matmul_acc(
        _partial_tensor_var([32, 32], [17, 24]),
        _partial_tensor_var([32, 128], [17, 128]),
        _partial_tensor_var([128, 32], [128, 24]),
    )
    assert _const_shape(result) == [32, 32]
    assert isinstance(result.type, ir.TensorType)
    assert result.type.tensor_view is None


@pytest.mark.parametrize("side", ["lhs", "rhs"])
def test_tensor_matmul_rejects_invalid_valid_shape_rank(side):
    lhs_valid, rhs_valid = ([17], [128, 24]) if side == "lhs" else ([17, 128], [24])
    with pytest.raises(ValueError, match="valid_shape rank"):
        tensor.matmul(_partial_tensor_var([32, 128], lhs_valid), _partial_tensor_var([128, 32], rhs_valid))


def test_tensor_matmul_symbolic_valid_shape_roundtrip():
    """Inferred tensor views survive the ordinary parser and printer."""

    @pl.program
    class Program:
        @pl.function
        def main(
            self,
            a: pl.Tensor[[32, 128], pl.FP16],
            b: pl.Tensor[[128, 32], pl.FP16],
            m: pl.Scalar[pl.INDEX],
            n: pl.Scalar[pl.INDEX],
        ):
            av = pl.slice(a, [32, 128], [0, 0], valid_shape=[m + 1, 128])
            bv = pl.slice(b, [128, 32], [0, 0], valid_shape=[128, n])
            c = pl.matmul(av, bv, out_dtype=pl.FP32)
            return c

    ir.assert_structural_equal(pl.parse(ir.python_print(Program)), Program)


def test_tensor_matmul_mat_vec_honors_a_trans():
    """2D x 1D contracts over dim 0 of the lhs when a_trans is set."""
    # lhs stored [K=128, M=64] with a_trans, rhs [K=128] -> [64]
    call = ir.op.tensor.matmul(_tensor_var("a", [128, 64]), _tensor_var("b", [128]), a_trans=True)

    assert _const_shape(call) == [64]


def test_tensor_matmul_vec_mat_honors_b_trans():
    """1D x 2D contracts over dim 1 of the rhs when b_trans is set."""
    # lhs [K=64], rhs stored [N=128, K=64] with b_trans -> [128]
    call = ir.op.tensor.matmul(_tensor_var("a", [64]), _tensor_var("b", [128, 64]), b_trans=True)

    assert _const_shape(call) == [128]


def test_tensor_matmul_mat_vec_a_trans_k_mismatch_fails():
    """A transposed mat-vec whose K disagrees is rejected, not silently reshaped."""
    # Real K is lhs dim 0 (128) under a_trans; rhs K is 64.
    with pytest.raises(ValueError, match="lhs K=128 and rhs K=64"):
        ir.op.tensor.matmul(_tensor_var("a", [128, 64]), _tensor_var("b", [64]), a_trans=True)


def test_tensor_matmul_vec_mat_b_trans_k_mismatch_fails():
    """A transposed vec-mat whose K disagrees is rejected, not silently reshaped."""
    # Real K is rhs dim 1 (64) under b_trans; lhs K is 128.
    with pytest.raises(ValueError, match="lhs K=128 and rhs K=64"):
        ir.op.tensor.matmul(_tensor_var("a", [128]), _tensor_var("b", [128, 64]), b_trans=True)


@pytest.mark.parametrize(
    "lhs_shape, rhs_shape, kwargs, message",
    [
        ([64, 128], [128], {"b_trans": True}, "b_trans does not apply to a 1D rhs"),
        ([64], [64, 128], {"a_trans": True}, "a_trans does not apply to a 1D lhs"),
        ([64], [64], {"a_trans": True}, "a_trans does not apply to a 1D lhs"),
        ([64], [64], {"b_trans": True}, "b_trans does not apply to a 1D rhs"),
    ],
)
def test_tensor_matmul_rejects_transpose_on_1d_operand(lhs_shape, rhs_shape, kwargs, message):
    """A vector has no axes to swap, so a transpose flag on it is a user error."""
    with pytest.raises(ValueError, match=message):
        ir.op.tensor.matmul(_tensor_var("a", lhs_shape), _tensor_var("b", rhs_shape), **kwargs)


def test_tensor_matmul_mixed_1d_without_transpose_unchanged():
    """The untransposed mat-vec / vec-mat / dot-product shapes are unaffected."""
    mat_vec = ir.op.tensor.matmul(_tensor_var("a", [64, 128]), _tensor_var("b", [128]))
    vec_mat = ir.op.tensor.matmul(_tensor_var("a", [128]), _tensor_var("b", [128, 64]))
    dot = ir.op.tensor.matmul(_tensor_var("a", [64]), _tensor_var("b", [64]))

    assert _const_shape(mat_vec) == [64]
    assert _const_shape(vec_mat) == [64]
    assert _const_shape(dot) == []


def test_tensor_matmul_acc():
    """Test tensor.matmul_acc operation."""
    span = ir.Span.unknown()

    # acc[4, 16] FP32 += lhs[4, 8] FP32 @ rhs[8, 16] FP32
    dim4 = ir.ConstInt(4, DataType.INT32, span)
    dim8 = ir.ConstInt(8, DataType.INT32, span)
    dim16 = ir.ConstInt(16, DataType.INT32, span)

    acc_type = ir.TensorType([dim4, dim16], DataType.FP32)
    lhs_type = ir.TensorType([dim4, dim8], DataType.FP32)
    rhs_type = ir.TensorType([dim8, dim16], DataType.FP32)

    acc = ir.Var("acc", acc_type, span)
    lhs = ir.Var("lhs", lhs_type, span)
    rhs = ir.Var("rhs", rhs_type, span)

    call = ir.op.tensor.matmul_acc(acc, lhs, rhs)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.matmul_acc").name

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32
    assert len(result_type.shape) == 2


# --- A5 mixed FP8 operand pairs on the Tensor surface ------------------------
# `tensor.matmul` / `tensor.matmul_acc` lower to `tile.matmul` / `tile.matmul_acc`,
# so they share the operand-pair contract: PTOAS v0.72 accepts any
# (E4M3FN | E5M2) pair with an f32 destination on A5.
_TENSOR_FP8_PAIRS = [
    (DataType.FP8E4M3FN, DataType.FP8E5M2),
    (DataType.FP8E5M2, DataType.FP8E4M3FN),
    (DataType.FP8E5M2, DataType.FP8E5M2),
    (DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    (DataType.HF8, DataType.HF8),
]


def _fp8_matmul_operands(lhs_dtype, rhs_dtype, span):
    """[64, 64] x [64, 64] FP8 operand pair (physical K a multiple of 32)."""
    dim = ir.ConstInt(64, DataType.INT32, span)
    lhs = ir.Var("lhs", ir.TensorType([dim, dim], lhs_dtype), span)
    rhs = ir.Var("rhs", ir.TensorType([dim, dim], rhs_dtype), span)
    return lhs, rhs


@pytest.mark.parametrize("lhs_dtype,rhs_dtype", _TENSOR_FP8_PAIRS)
def test_tensor_matmul_fp8_pair_defaults_to_fp32_result(lhs_dtype, rhs_dtype):
    """An omitted out_dtype follows the accumulator, not a promoted operand dtype.

    Promotion would answer FP8 -- which the unscaled FIXPIPE writeback cannot
    produce -- and for a mixed pair the answer would additionally depend on
    operand order (E4M3FN for E4M3FN x E5M2, E5M2 for the reverse).
    """
    span = ir.Span.unknown()
    lhs, rhs = _fp8_matmul_operands(lhs_dtype, rhs_dtype, span)

    call = tensor.matmul(lhs, rhs)

    assert isinstance(call.type, ir.TensorType)
    assert call.type.dtype == DataType.FP32


@pytest.mark.parametrize("lhs_dtype,rhs_dtype", _TENSOR_FP8_PAIRS)
def test_tensor_matmul_fp8_pair_accepts_explicit_fp32_out_dtype(lhs_dtype, rhs_dtype):
    span = ir.Span.unknown()
    lhs, rhs = _fp8_matmul_operands(lhs_dtype, rhs_dtype, span)

    call = tensor.matmul(lhs, rhs, out_dtype=DataType.FP32)

    assert isinstance(call.type, ir.TensorType)
    assert call.type.dtype == DataType.FP32


@pytest.mark.parametrize("out_dtype", [DataType.FP8E4M3FN, DataType.FP8E5M2, DataType.INT32])
def test_tensor_matmul_fp8_pair_rejects_unreachable_out_dtype(out_dtype):
    span = ir.Span.unknown()
    lhs, rhs = _fp8_matmul_operands(DataType.FP8E4M3FN, DataType.FP8E5M2, span)

    with pytest.raises(ValueError, match="is not supported for"):
        tensor.matmul(lhs, rhs, out_dtype=out_dtype)


@pytest.mark.parametrize(
    "lhs_dtype,rhs_dtype",
    [
        (DataType.FP8E4M3FN, DataType.FP16),
        (DataType.FP16, DataType.FP8E5M2),
        (DataType.FP8E4M3FN, DataType.HF8),
    ],
)
def test_tensor_matmul_rejects_unpaired_operand_dtypes(lhs_dtype, rhs_dtype):
    span = ir.Span.unknown()
    lhs, rhs = _fp8_matmul_operands(lhs_dtype, rhs_dtype, span)

    with pytest.raises(ValueError, match="identical lhs and rhs data types"):
        tensor.matmul(lhs, rhs)


@pytest.mark.parametrize(
    "lhs_dtype,rhs_dtype",
    [(DataType.FP16, DataType.FP16), (DataType.BF16, DataType.BF16), (DataType.FP32, DataType.FP32)],
)
def test_tensor_matmul_wide_pair_keeps_promoted_default_out_dtype(lhs_dtype, rhs_dtype):
    """The unscaled writeback supports the promoted dtype for wider float pairs."""
    span = ir.Span.unknown()
    lhs, rhs = _fp8_matmul_operands(lhs_dtype, rhs_dtype, span)

    call = tensor.matmul(lhs, rhs)

    assert isinstance(call.type, ir.TensorType)
    assert call.type.dtype == lhs_dtype


@pytest.mark.parametrize("lhs_dtype,rhs_dtype", _TENSOR_FP8_PAIRS)
def test_tensor_matmul_acc_accepts_fp8_pairs(lhs_dtype, rhs_dtype):
    span = ir.Span.unknown()
    lhs, rhs = _fp8_matmul_operands(lhs_dtype, rhs_dtype, span)
    dim = ir.ConstInt(64, DataType.INT32, span)
    acc = ir.Var("acc", ir.TensorType([dim, dim], DataType.FP32), span)

    call = tensor.matmul_acc(acc, lhs, rhs)

    assert isinstance(call.type, ir.TensorType)
    assert call.type.dtype == DataType.FP32


def test_tensor_matmul_acc_fp8_pair_requires_fp32_accumulator():
    span = ir.Span.unknown()
    lhs, rhs = _fp8_matmul_operands(DataType.FP8E5M2, DataType.FP8E4M3FN, span)
    dim = ir.ConstInt(64, DataType.INT32, span)
    acc = ir.Var("acc", ir.TensorType([dim, dim], DataType.FP16), span)

    with pytest.raises(ValueError, match="requires accumulator dtype fp32"):
        tensor.matmul_acc(acc, lhs, rhs)


def test_tensor_matmul_acc_with_transpose():
    """Test tensor.matmul_acc with a_trans=True."""
    span = ir.Span.unknown()

    # acc[4, 16] += lhs[8, 4]^T @ rhs[8, 16]
    dim4 = ir.ConstInt(4, DataType.INT32, span)
    dim8 = ir.ConstInt(8, DataType.INT32, span)
    dim16 = ir.ConstInt(16, DataType.INT32, span)

    acc_type = ir.TensorType([dim4, dim16], DataType.FP32)
    lhs_type = ir.TensorType([dim8, dim4], DataType.FP32)  # [8, 4], transposed to [4, 8]
    rhs_type = ir.TensorType([dim8, dim16], DataType.FP32)

    acc = ir.Var("acc", acc_type, span)
    lhs = ir.Var("lhs", lhs_type, span)
    rhs = ir.Var("rhs", rhs_type, span)

    call = ir.op.tensor.matmul_acc(acc, lhs, rhs, a_trans=True)

    assert isinstance(call, ir.Call)
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32
    assert len(result_type.shape) == 2


def test_tensor_matmul_acc_nd_batch_broadcast():
    """tensor.matmul_acc accepts ND inputs and broadcasts lhs/rhs batch dims to acc batch."""
    span = ir.Span.unknown()

    def cd(v: int) -> ir.ConstInt:
        return ir.ConstInt(v, DataType.INT32, span)

    # acc[1, 16, 64] FP32 += lhs[16, 32] BF16 @ rhs[1, 64, 32]^T BF16   (b_trans=True)
    # lhs is 2D (batch=[]), rhs is 3D (batch=[1]), broadcast batch=[1] == acc batch.
    acc_type = ir.TensorType([cd(1), cd(16), cd(64)], DataType.FP32)
    lhs_type = ir.TensorType([cd(16), cd(32)], DataType.BF16)
    rhs_type = ir.TensorType([cd(1), cd(64), cd(32)], DataType.BF16)
    acc = ir.Var("acc", acc_type, span)
    lhs = ir.Var("lhs", lhs_type, span)
    rhs = ir.Var("rhs", rhs_type, span)

    call = ir.op.tensor.matmul_acc(acc, lhs, rhs, b_trans=True)

    assert isinstance(call, ir.Call)
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32
    const_dims = [d.value for d in result_type.shape if isinstance(d, ir.ConstInt)]
    assert const_dims == [1, 16, 64]


def test_tensor_matmul_acc_nd_acc_batch_mismatch_fails():
    """tensor.matmul_acc rejects acc batch dims that disagree with broadcast(lhs, rhs)."""
    span = ir.Span.unknown()

    def cd(v: int) -> ir.ConstInt:
        return ir.ConstInt(v, DataType.INT32, span)

    # acc batch [3] but broadcast(lhs[2], rhs[1]) batch is [2] — should fail.
    acc_type = ir.TensorType([cd(3), cd(16), cd(64)], DataType.FP32)
    lhs_type = ir.TensorType([cd(2), cd(16), cd(32)], DataType.BF16)
    rhs_type = ir.TensorType([cd(1), cd(32), cd(64)], DataType.BF16)
    acc = ir.Var("acc", acc_type, span)
    lhs = ir.Var("lhs", lhs_type, span)
    rhs = ir.Var("rhs", rhs_type, span)

    with pytest.raises(ValueError, match="acc batch dim"):
        ir.op.tensor.matmul_acc(acc, lhs, rhs)


def _window_tensor_var(name: str, shape: list[int], dtype: DataType = DataType.BF16) -> ir.Var:
    """Build a Var of DistributedTensorType (an HCCL window view) with a static shape."""
    span = ir.Span.unknown()
    dims = [ir.ConstInt(d, DataType.INT32, span) for d in shape]
    return ir.Var(name, ir.DistributedTensorType(dims, dtype), span)


@pytest.mark.parametrize("window_side", ["lhs", "rhs", "both"])
def test_tensor_matmul_accepts_window_operand(window_side):
    """A window operand is this rank's local GM, so matmul must accept it.

    Slicing a ``pld.DistributedTensor`` keeps ``DistributedTensorType``, so the
    high-level matmul has to match it the way the elementwise ops already do.
    The product is fresh local data, so the deduced result is a plain
    ``TensorType`` -- never a window view.
    """
    make_lhs = _window_tensor_var if window_side in ("lhs", "both") else _tensor_var
    make_rhs = _window_tensor_var if window_side in ("rhs", "both") else _tensor_var

    call = ir.op.tensor.matmul(make_lhs("a", [16, 32], DataType.BF16), make_rhs("b", [32, 64], DataType.BF16))

    assert call.op.name == ir.get_op("tensor.matmul").name
    assert _const_shape(call) == [16, 64]
    assert not isinstance(call.type, ir.DistributedTensorType)


def test_tensor_matmul_acc_accepts_window_operand():
    """matmul_acc reads a window lhs/rhs from GM, same rule as matmul."""
    acc = _tensor_var("acc", [16, 64], DataType.FP32)
    lhs = _window_tensor_var("a", [16, 32], DataType.BF16)
    rhs = _tensor_var("b", [32, 64], DataType.BF16)

    call = ir.op.tensor.matmul_acc(acc, lhs, rhs)

    assert call.op.name == ir.get_op("tensor.matmul_acc").name
    assert _const_shape(call) == [16, 64]
    assert not isinstance(call.type, ir.DistributedTensorType)


def test_tensor_matmul_acc_rejects_window_accumulator():
    """The accumulator is the one matmul operand a window can never be.

    Nothing but the matrix unit writes L0C, so there is no data path from GM into a Cube
    accumulator; the tile-level op would reject it as "acc must be a TileType". Report the
    limitation at the call site instead, with a remedy.
    """
    acc = _window_tensor_var("acc", [16, 64], DataType.FP32)
    lhs = _tensor_var("a", [16, 32], DataType.BF16)
    rhs = _tensor_var("b", [32, 64], DataType.BF16)

    with pytest.raises(ValueError, match="cannot be a Cube accumulator"):
        ir.op.tensor.matmul_acc(acc, lhs, rhs)


def test_tensor_row_max_accepts_window_source():
    """A reduction reads a window as local GM; the reduced result is local data."""
    call = ir.op.tensor.row_max(_window_tensor_var("t", [16, 32], DataType.FP32))

    assert call.op.name == ir.get_op("tensor.row_max").name
    assert _const_shape(call) == [16, 1]
    assert not isinstance(call.type, ir.DistributedTensorType)


def test_tensor_row_max():
    """Test tensor.row_max reduction."""
    span = ir.Span.unknown()

    # Create a tensor [64, 128]
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)

    # Row max reduction (reduce last axis)
    call = ir.op.tensor.row_max(tensor_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.row_max").name

    # Check result type - should be [64, 1]
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP16
    assert len(result_type.shape) == 2


def test_tensor_row_sum():
    """Test tensor.row_sum reduction."""
    span = ir.Span.unknown()

    # Create a tensor [64, 128]
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)

    # Row sum reduction (reduce last axis)
    call = ir.op.tensor.row_sum(tensor_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.row_sum").name

    # Check result type - should be [64, 1]
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)


@pytest.mark.parametrize("is_binary", [False, True])
def test_tensor_col_sum_strategy_roundtrip(is_binary):
    @pl.program
    class Program:
        @pl.function
        def main(self, x: pl.Tensor[[63, 192], pl.FP32]):
            _result = pl.col_sum(x, is_binary=is_binary)

    reparsed = pl.parse(ir.python_print(Program))
    ir.assert_structural_equal(reparsed, Program)


def test_tensor_col_sum():
    """tensor.col_sum reduces axis=-2 (the M dim of [..., M, N]) with keepdim=True."""
    span = ir.Span.unknown()

    # Create a tensor [64, 128]
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.col_sum(tensor_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.col_sum").name

    # Output shape should be [1, 128] — the second-to-last dim collapses to 1.
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP16
    assert len(result_type.shape) == 2


def test_tensor_row_prod():
    """Test tensor.row_prod reduction (reduce last axis)."""
    span = ir.Span.unknown()

    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.row_prod(tensor_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.row_prod").name

    # Row reduction collapses the last axis (keepdim): [64, 128] -> [64, 1].
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP16
    assert len(result_type.shape) == 2
    assert isinstance(result_type.shape[0], ir.ConstInt) and result_type.shape[0].value == 64
    assert isinstance(result_type.shape[1], ir.ConstInt) and result_type.shape[1].value == 1


def test_tensor_col_prod():
    """tensor.col_prod reduces axis=-2 (the M dim of [..., M, N]) with keepdim=True."""
    span = ir.Span.unknown()

    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.col_prod(tensor_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.col_prod").name

    # Column reduction collapses axis=-2 (keepdim): [64, 128] -> [1, 128].
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP16
    assert len(result_type.shape) == 2
    assert isinstance(result_type.shape[0], ir.ConstInt) and result_type.shape[0].value == 1
    assert isinstance(result_type.shape[1], ir.ConstInt) and result_type.shape[1].value == 128


# ---- valid_shape propagation through unary and reduction ops -------------------------------
#
# Unary ops rewrite each cell in place, so the result holds real data in exactly the cells the
# input did. Reductions consume the input's *valid* region on the reduced axis — the backend
# kernels bound their loops by the source's valid extent — so the reduced axis collapses to a
# fully valid output axis while validity on the surviving axes carries over.


def test_tensor_unary_preserves_partial_valid_shape():
    """tensor.exp must carry the input's valid region onto its result."""
    call = ir.op.tensor.exp(_partial_tensor_var([64, 128], [64, 40]))

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.tensor_view is not None
    assert _const_int_values(result_type.tensor_view.valid_shape) == [64, 40]


def test_tensor_unary_fully_valid_input_yields_no_explicit_view():
    """A fully valid input yields a fully valid result, canonicalized to no explicit view."""
    span = ir.Span.unknown()
    dims = [ir.ConstInt(64, DataType.INT32, span), ir.ConstInt(128, DataType.INT32, span)]
    tensor_var = ir.Var("t", ir.TensorType(dims, DataType.FP32), span)

    result_type = ir.op.tensor.exp(tensor_var).type
    assert isinstance(result_type, ir.TensorType)
    # Redundant full validity is canonicalized away.
    assert result_type.tensor_view is None or len(result_type.tensor_view.valid_shape) == 0


def test_tensor_unary_preserves_symbolic_valid_shape():
    """A runtime (symbolic) valid extent survives a unary op."""
    span = ir.Span.unknown()
    vlen = ir.Var("vlen", ir.ScalarType(DataType.INDEX), span)
    dims = [ir.ConstInt(64, DataType.INT32, span), ir.ConstInt(128, DataType.INT32, span)]
    view = ir.TensorView([], ir.TensorLayout.ND, valid_shape=[ir.ConstInt(64, DataType.INDEX, span), vlen])
    tensor_var = ir.Var("t", ir.TensorType(dims, DataType.FP32, None, view), span)

    result_type = ir.op.tensor.neg(tensor_var).type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.tensor_view is not None
    valid = result_type.tensor_view.valid_shape
    assert isinstance(valid[0], ir.ConstInt) and valid[0].value == 64
    assert valid[1] == vlen  # the symbolic extent is carried through unchanged


@pytest.mark.parametrize("op_name", ["adds", "subs", "muls", "divs", "fmods", "maximum", "minimum"])
def test_tensor_scalar_elementwise_preserves_partial_valid_shape(op_name):
    """Fresh scalar-elementwise results keep content validity, not source alias metadata."""
    partial = _partial_tensor_var([32, 256], [28, 250])

    result_type = getattr(ir.op.tensor, op_name)(partial, 1.0).type

    assert isinstance(result_type, ir.TensorType)
    assert result_type.tensor_view is not None
    assert _const_int_values(result_type.tensor_view.valid_shape) == [28, 250]
    assert result_type.tensor_view.stride == []
    assert result_type.tensor_view.layout == ir.TensorLayout.ND
    assert result_type.tensor_view.pad == ir.PadValue.null


@pytest.mark.parametrize("op_name", ["add", "sub", "mul", "div", "fmod", "maximum", "minimum"])
def test_tensor_binary_elementwise_preserves_matching_partial_valid_shape(op_name):
    """Identically shaped operands with the same real data region keep that region."""
    lhs = _partial_tensor_var([32, 256], [28, 250], name="lhs")
    rhs = _partial_tensor_var([32, 256], [28, 250], name="rhs")

    result_type = getattr(ir.op.tensor, op_name)(lhs, rhs).type

    assert isinstance(result_type, ir.TensorType)
    assert result_type.tensor_view is not None
    assert _const_int_values(result_type.tensor_view.valid_shape) == [28, 250]
    assert result_type.tensor_view.stride == []
    assert result_type.tensor_view.layout == ir.TensorLayout.ND
    assert result_type.tensor_view.pad == ir.PadValue.null


def test_tensor_binary_elementwise_preserves_matching_symbolic_valid_shape():
    """A shared runtime tail extent remains attached to a binary result."""
    span = ir.Span.unknown()
    valid_rows = ir.Var("valid_rows", ir.ScalarType(DataType.INDEX), span)
    shape = [ir.ConstInt(32, DataType.INDEX, span), ir.ConstInt(256, DataType.INDEX, span)]

    def partial(name: str) -> ir.Var:
        view = ir.TensorView(layout=ir.TensorLayout.ND, valid_shape=[valid_rows, shape[1]])
        return ir.Var(name, ir.TensorType(shape, DataType.FP32, tensor_view=view), span)

    result_type = ir.op.tensor.add(partial("lhs"), partial("rhs")).type

    assert isinstance(result_type, ir.TensorType)
    assert result_type.tensor_view is not None
    assert result_type.tensor_view.valid_shape[0] is valid_rows
    assert isinstance(result_type.tensor_view.valid_shape[1], ir.ConstInt)
    assert result_type.tensor_view.valid_shape[1].value == 256


@pytest.mark.parametrize("case", ["broadcast", "different_valid", "unproven_symbolic"])
def test_tensor_binary_elementwise_does_not_infer_unproven_valid_shape(case):
    """Only an exact, provably equal effective region may be propagated."""
    span = ir.Span.unknown()
    lhs = _partial_tensor_var([32, 256], [28, 250], name="lhs")
    if case == "broadcast":
        rhs = _partial_tensor_var([32, 1], [28, 1], name="rhs")
    elif case == "different_valid":
        rhs = _partial_tensor_var([32, 256], [27, 250], name="rhs")
    else:
        lhs_rows = ir.Var("lhs_rows", ir.ScalarType(DataType.INDEX), span)
        rhs_rows = ir.Var("rhs_rows", ir.ScalarType(DataType.INDEX), span)
        lhs = _partial_tensor_var([32, 256], [lhs_rows, 250], name="lhs")
        rhs = _partial_tensor_var([32, 256], [rhs_rows, 250], name="rhs")

    result_type = ir.op.tensor.add(lhs, rhs).type

    assert isinstance(result_type, ir.TensorType)
    assert result_type.tensor_view is None


@pytest.mark.parametrize("op_name", ["part_add", "part_mul", "part_max", "part_min"])
def test_tensor_part_ops_keep_their_existing_valid_shape_contract(op_name):
    """Partial-combine operators need a separate dominance/union rule."""
    lhs = _partial_tensor_var([32, 256], [28, 250], name="lhs")
    rhs = _partial_tensor_var([32, 256], [28, 250], name="rhs")

    result_type = getattr(ir.op.tensor, op_name)(lhs, rhs).type

    assert isinstance(result_type, ir.TensorType)
    assert result_type.tensor_view is None


@pytest.mark.parametrize("rhs_kind", ["tensor", "scalar"])
def test_tensor_cmp_keeps_conservative_tensor_view(rhs_kind):
    """Tensor inference stays conservative; lowering handles partial tile validity."""
    lhs = _partial_tensor_var([32, 256], [28, 250], name="lhs")
    rhs = _partial_tensor_var([32, 256], [28, 250], name="rhs") if rhs_kind == "tensor" else 0.0

    result_type = ir.op.tensor.cmp(lhs, rhs, cmp_type=0).type

    assert isinstance(result_type, ir.TensorType)
    assert result_type.tensor_view is None


@pytest.mark.parametrize("op_name", ["adds", "fmods", "ands", "shls"])
def test_tensor_scalar_elementwise_does_not_preserve_distributed_valid_shape(op_name):
    """Direct distributed windows need a separate valid-shape lowering contract."""
    window = _partial_distributed_tensor_var([32, 256], [28, 250], dtype=DataType.INT32)

    result_type = getattr(ir.op.tensor, op_name)(window, 1).type

    assert isinstance(result_type, ir.TensorType)
    assert not isinstance(result_type, ir.DistributedTensorType)
    assert result_type.tensor_view is None


@pytest.mark.parametrize("op_name", ["add", "and_", "shl"])
@pytest.mark.parametrize("distributed_side", ["lhs", "rhs"])
def test_tensor_binary_elementwise_does_not_preserve_distributed_valid_shape(op_name, distributed_side):
    """Matching distributed windows remain excluded for arithmetic, bitwise, and shift ops."""
    make_lhs = _partial_distributed_tensor_var if distributed_side == "lhs" else _partial_tensor_var
    make_rhs = _partial_distributed_tensor_var if distributed_side == "rhs" else _partial_tensor_var
    lhs = make_lhs([32, 256], [28, 250], name="lhs", dtype=DataType.INT32)
    rhs = make_rhs([32, 256], [28, 250], name="rhs", dtype=DataType.INT32)

    result_type = getattr(ir.op.tensor, op_name)(lhs, rhs).type

    assert isinstance(result_type, ir.TensorType)
    assert not isinstance(result_type, ir.DistributedTensorType)
    assert result_type.tensor_view is None


def test_tensor_cast_preserves_valid_shape_and_changes_dtype():
    """tensor.cast changes only the element type; the valid region is untouched."""
    call = ir.op.tensor.cast(_partial_tensor_var([64, 128], [64, 40]), target_type=DataType.FP16)

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP16
    assert result_type.tensor_view is not None
    assert _const_int_values(result_type.tensor_view.valid_shape) == [64, 40]


def test_tensor_unary_result_carries_no_source_view_metadata():
    """A fresh result takes the default layout and no stride/pad/memref from its source."""
    span = ir.Span.unknown()
    dims = [ir.ConstInt(64, DataType.INT32, span), ir.ConstInt(128, DataType.INT32, span)]
    # A strided, DN-layout, zero-padded source: none of that describes the fresh result.
    view = ir.TensorView([1, 64], ir.TensorLayout.DN, valid_shape=[64, 40], pad=ir.PadValue.zero)
    tensor_var = ir.Var("t", ir.TensorType(dims, DataType.FP32, None, view), span)

    result_type = ir.op.tensor.exp(tensor_var).type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.memref is None
    assert result_type.tensor_view is not None
    assert _const_int_values(result_type.tensor_view.valid_shape) == [64, 40]
    assert len(result_type.tensor_view.stride) == 0
    assert result_type.tensor_view.layout == ir.TensorLayout.ND
    assert result_type.tensor_view.pad == ir.PadValue.null


def test_tensor_row_sum_preserves_non_reduced_axis_validity():
    """Reducing the last axis keeps the row axis's partial validity."""
    # [64, 128] physical, valid [40, 128]: the *kept* row axis is partial.
    call = ir.op.tensor.row_sum(_partial_tensor_var([64, 128], [40, 128]))

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert _const_int_values(result_type.shape) == [64, 1]
    assert result_type.tensor_view is not None
    # Rows stay partial (40 of 64); the reduced axis collapses to one valid cell.
    assert _const_int_values(result_type.tensor_view.valid_shape) == [40, 1]


def test_tensor_row_sum_partial_reduced_axis_collapses_to_valid():
    """A partially valid *reduced* axis folds to a fully valid result, not a partial one."""
    # valid [64, 40] of [64, 128]: row_sum reduces the partial column axis.
    call = ir.op.tensor.row_sum(_partial_tensor_var([64, 128], [64, 40]))

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert _const_int_values(result_type.shape) == [64, 1]
    # The reduction folded exactly the 40 real columns into one cell, so every cell of the
    # [64, 1] result is real. Full validity is canonical, so no explicit view survives.
    assert result_type.tensor_view is None or len(result_type.tensor_view.valid_shape) == 0


def test_tensor_col_sum_preserves_non_reduced_axis_validity():
    """col_sum reduces axis=-2; the surviving column axis keeps its partial validity."""
    call = ir.op.tensor.col_sum(_partial_tensor_var([64, 128], [64, 40]))

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert _const_int_values(result_type.shape) == [1, 128]
    assert result_type.tensor_view is not None
    assert _const_int_values(result_type.tensor_view.valid_shape) == [1, 40]


def test_tensor_reduction_rejects_empty_valid_extent():
    """A provably zero valid extent has no real data to reduce."""
    with pytest.raises(ValueError, match="valid extent on axis 1 is 0"):
        ir.op.tensor.row_sum(_partial_tensor_var([64, 128], [64, 0]))


def test_tensor_op_rejects_rank_mismatched_valid_shape():
    """A valid_shape whose rank differs from the physical shape is rejected, not read past.

    Consumers index the effective valid shape by physical axis, so a short valid_shape would
    read out of bounds. The bounds verifier reports the same violation, but only over an
    already-built program — this rejects at construction.
    """
    span = ir.Span.unknown()
    dims = [ir.ConstInt(64, DataType.INT32, span), ir.ConstInt(128, DataType.INT32, span)]
    bad = ir.Var(
        "t",
        ir.TensorType(dims, DataType.FP32, None, ir.TensorView([], ir.TensorLayout.ND, valid_shape=[40])),
        span,
    )

    # col_sum reduces axis 0 and reads the (missing) axis-1 extent.
    with pytest.raises(ValueError, match="valid_shape rank"):
        ir.op.tensor.col_sum(bad)
    # A unary op would otherwise forward the malformed region onto its result.
    with pytest.raises(ValueError, match="valid_shape rank"):
        ir.op.tensor.exp(bad)


def test_tensor_reduction_no_keep_dim_returns_bare_scalar():
    """A fully reduced tensor yields a ScalarType — no view metadata is manufactured.

    ``ir.op.tensor.row_sum`` does not surface ``keep_dim``, so the op call is built directly to
    reach the fully-reduced path.
    """
    span = ir.Span.unknown()
    tensor_var = ir.Var(
        "t",
        ir.TensorType(
            [ir.ConstInt(64, DataType.INT32, span)],
            DataType.FP32,
            None,
            ir.TensorView([], ir.TensorLayout.ND, valid_shape=[40]),
        ),
        span,
    )

    call = ir.create_op_call("tensor.row_sum", [tensor_var], {"keep_dim": False}, span)
    assert isinstance(call.type, ir.ScalarType)
    assert call.type.dtype == DataType.FP32


def test_tensor_row_argmax():
    """tensor.row_argmax reduces the last axis (keepdim) with an int32 index output."""
    span = ir.Span.unknown()

    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.row_argmax(tensor_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.row_argmax").name

    # Row reduction collapses the last axis (keepdim): [64, 128] -> [64, 1]; dtype -> int32.
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.INT32
    assert len(result_type.shape) == 2
    assert isinstance(result_type.shape[0], ir.ConstInt) and result_type.shape[0].value == 64
    assert isinstance(result_type.shape[1], ir.ConstInt) and result_type.shape[1].value == 1


def test_tensor_row_argmin():
    """tensor.row_argmin mirrors row_argmax: last-axis reduce, int32 index output."""
    span = ir.Span.unknown()

    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.row_argmin(tensor_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.row_argmin").name
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.INT32
    # Row reduction collapses the last axis (keepdim): [64, 128] -> [64, 1].
    assert len(result_type.shape) == 2
    assert isinstance(result_type.shape[0], ir.ConstInt) and result_type.shape[0].value == 64
    assert isinstance(result_type.shape[1], ir.ConstInt) and result_type.shape[1].value == 1


def test_tensor_col_argmax():
    """tensor.col_argmax reduces axis=-2 (keepdim) with an int32 index output."""
    span = ir.Span.unknown()

    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.col_argmax(tensor_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.col_argmax").name

    # Column reduction collapses axis=-2 (keepdim): [64, 128] -> [1, 128]; dtype -> int32.
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.INT32
    assert len(result_type.shape) == 2
    assert isinstance(result_type.shape[0], ir.ConstInt) and result_type.shape[0].value == 1
    assert isinstance(result_type.shape[1], ir.ConstInt) and result_type.shape[1].value == 128


def test_tensor_col_argmin():
    """tensor.col_argmin mirrors col_argmax: axis=-2 reduce, int32 index output."""
    span = ir.Span.unknown()

    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.col_argmin(tensor_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.col_argmin").name
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.INT32
    # Column reduction collapses axis=-2 (keepdim): [64, 128] -> [1, 128].
    assert len(result_type.shape) == 2
    assert isinstance(result_type.shape[0], ir.ConstInt) and result_type.shape[0].value == 1
    assert isinstance(result_type.shape[1], ir.ConstInt) and result_type.shape[1].value == 128


def test_tensor_col_max():
    """tensor.col_max reduces axis=-2 (the M dim of [..., M, N]) with keepdim=True."""
    span = ir.Span.unknown()

    # Create a tensor [64, 128]
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.col_max(tensor_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.col_max").name

    # Output shape should be [1, 128] — the second-to-last dim collapses to 1.
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP16
    assert len(result_type.shape) == 2


def test_tensor_col_min():
    """tensor.col_min reduces axis=-2 (the M dim of [..., M, N]) with keepdim=True."""
    span = ir.Span.unknown()

    # Create a tensor [64, 128]
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.col_min(tensor_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.col_min").name

    # Output shape should be [1, 128] — the second-to-last dim collapses to 1.
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP16
    assert len(result_type.shape) == 2


def test_tensor_exp():
    """Test tensor.exp operation."""
    span = ir.Span.unknown()

    # Create a tensor [64, 128]
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)

    # Apply exp
    call = ir.op.tensor.exp(tensor_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.exp").name

    # Check result type - should preserve shape and dtype
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP16
    assert len(result_type.shape) == 2


@pytest.mark.parametrize(
    "dtype,high_precision",
    [
        pytest.param(DataType.FP16, False, id="f16-default"),
        pytest.param(DataType.FP32, True, id="f32-high-precision"),
    ],
)
def test_tensor_log_contract_and_precision(dtype, high_precision):
    """tensor.log preserves float shape/dtype and its optional precision request."""
    span = ir.Span.unknown()

    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], dtype)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.log(tensor_var, high_precision=high_precision)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.log").name
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == dtype
    assert len(result_type.shape) == 2
    expected_kwargs = {"high_precision": True} if high_precision else {}
    assert dict(call.kwargs) == expected_kwargs


@pytest.mark.parametrize("high_precision", [False, True])
def test_tensor_log_rejects_integer_contract(high_precision):
    """PTOAS does not define either logarithm precision mode for integer tensors."""
    span = ir.Span.unknown()

    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.INT32)
    tensor_var = ir.Var("t", tensor_type, span)

    with pytest.raises(ValueError, match=r"requires an FP16 or FP32"):
        ir.op.tensor.log(tensor_var, high_precision=high_precision)


# =============================================================================
# Tensor sin/cos tests (FP32-only)
# =============================================================================


def test_tensor_sin_creates_call():
    """tensor.sin on an FP32 tensor produces a Call with FP32 output of the same shape."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.FP32)
    tensor_var = ir.Var("x", tensor_type, span)

    call = ir.op.tensor.sin(tensor_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.sin").name

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32
    assert len(result_type.shape) == 2


def test_tensor_cos_creates_call():
    """tensor.cos on an FP32 tensor produces a Call with FP32 output of the same shape."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.FP32)
    tensor_var = ir.Var("x", tensor_type, span)

    call = ir.op.tensor.cos(tensor_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.cos").name

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32
    assert len(result_type.shape) == 2


def test_tensor_sin_rejects_integer_input():
    """tensor.sin must reject INT32 input with an error mentioning the op name and FP32."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.INT32)
    tensor_var = ir.Var("x", tensor_type, span)

    with pytest.raises(ValueError, match=r"tensor\.sin.*FP32"):
        ir.op.tensor.sin(tensor_var)


def test_tensor_sin_rejects_fp16_input():
    """tensor.sin must reject FP16 input with an FP32-mentioning error."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    tensor_var = ir.Var("x", tensor_type, span)

    with pytest.raises(ValueError, match=r"(?i)FP32"):
        ir.op.tensor.sin(tensor_var)


def test_tensor_cos_rejects_bf16_input():
    """tensor.cos must reject BF16 input with an error mentioning the op name and FP32."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.BF16)
    tensor_var = ir.Var("x", tensor_type, span)

    with pytest.raises(ValueError, match=r"tensor\.cos.*FP32"):
        ir.op.tensor.cos(tensor_var)


# =============================================================================
# Tensor neg tests
# =============================================================================


def test_tensor_neg():
    """Test tensor.neg operation."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.neg(tensor_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.neg").name
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP16
    assert len(result_type.shape) == 2


def test_tensor_neg_int_dtype():
    """Test tensor.neg preserves integer dtype (no float promotion)."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.INT32)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.neg(tensor_var)
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.INT32


# =============================================================================
# Tensor abs tests
# =============================================================================


def test_tensor_abs():
    """Test tensor.abs operation."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.BF16)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.abs(tensor_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.abs").name
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.BF16
    assert len(result_type.shape) == 2


def test_tensor_abs_int_dtype():
    """Test tensor.abs preserves integer dtype."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64], DataType.INT32)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.abs(tensor_var)
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.INT32


# =============================================================================
# Tensor recip tests
# =============================================================================


@pytest.mark.parametrize("dtype", [DataType.FP16, DataType.FP32])
@pytest.mark.parametrize("high_precision", [False, True])
def test_tensor_recip_contract_and_precision(dtype, high_precision):
    """Both reciprocal precision modes preserve each supported float dtype."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], dtype)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.recip(tensor_var, high_precision=high_precision)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.recip").name
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == dtype
    assert len(result_type.shape) == 2
    expected_kwargs = {"high_precision": True} if high_precision else {}
    assert dict(call.kwargs) == expected_kwargs


def test_tensor_recip_int_promotes_to_fp32():
    """Test tensor.recip promotes integer dtype to FP32."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.INT32)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.recip(tensor_var)
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32


@pytest.mark.parametrize("dtype", [DataType.INT32, DataType.BF16])
def test_tensor_recip_rejects_unsupported_high_precision_dtype(dtype):
    """The PTOAS high-precision reciprocal template only supports FP16 and FP32 inputs."""
    span = ir.Span.unknown()
    tensor_var = ir.Var("t", ir.TensorType([64, 128], dtype), span)

    with pytest.raises(ValueError, match=r"high_precision only for FP16 or FP32"):
        ir.op.tensor.recip(tensor_var, high_precision=True)


def test_tensor_sqrt():
    """Test tensor.sqrt operation."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.sqrt(tensor_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.sqrt").name
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP16
    assert len(result_type.shape) == 2


def test_tensor_sqrt_int_promotion():
    """Test tensor.sqrt promotes integer dtype to FP32."""
    span = ir.Span.unknown()
    dim8 = ir.ConstInt(8, DataType.INT32, span)
    tensor_type = ir.TensorType([dim8], DataType.INT32)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.sqrt(tensor_var)

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32


def test_tensor_sqrt_wrong_type():
    """Test tensor.sqrt rejects non-TensorType inputs."""
    span = ir.Span.unknown()
    tile_type = ir.TileType([64, 128], DataType.FP16)
    tile_var = ir.Var("t", tile_type, span)

    with pytest.raises(ValueError, match="TensorType"):
        ir.op.tensor.sqrt(tile_var)


def test_tensor_rsqrt():
    """Test tensor.rsqrt operation."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.rsqrt(tensor_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_RSQRT
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP16
    assert len(result_type.shape) == 2


def test_tensor_rsqrt_int_promotion():
    """Test tensor.rsqrt promotes integer dtype to FP32."""
    span = ir.Span.unknown()
    dim8 = ir.ConstInt(8, DataType.INT32, span)
    tensor_type = ir.TensorType([dim8], DataType.INT32)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.rsqrt(tensor_var)

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32


def test_tensor_rsqrt_wrong_type():
    """Test tensor.rsqrt rejects non-TensorType inputs."""
    span = ir.Span.unknown()
    tile_type = ir.TileType([64, 128], DataType.FP16)
    tile_var = ir.Var("t", tile_type, span)

    with pytest.raises(ValueError, match="TensorType"):
        ir.op.tensor.rsqrt(tile_var)


def test_tensor_rsqrt_high_precision_kwarg():
    """tensor.rsqrt carries the high_precision kwarg when requested."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.rsqrt(tensor_var, high_precision=True)

    assert call.op.name == _OP_TENSOR_RSQRT
    kwargs = dict(call.kwargs)
    assert kwargs.get("high_precision") is True


def test_tensor_cast():
    """Test tensor.cast operation."""
    span = ir.Span.unknown()

    # Create a FP16 tensor
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)

    # Cast to FP32
    call = ir.op.tensor.cast(tensor_var, DataType.FP32)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.cast").name

    # Check result type - should preserve shape but change dtype
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32
    assert len(result_type.shape) == 2


def test_tensor_cast_fp4e2m1x2_rebuilds_contiguous_strides():
    """Unpack cast must not scale a non-contiguous source stride (e.g. 64→128)."""
    span = ir.Span.unknown()
    shape = [ir.ConstInt(16, DataType.INDEX, span), ir.ConstInt(32, DataType.INDEX, span)]
    # Non-contiguous row pitch 64 (contiguous would be 32).
    view = ir.TensorView(
        [ir.ConstInt(64, DataType.INDEX, span), ir.ConstInt(1, DataType.INDEX, span)],
        ir.TensorLayout.ND,
    )
    tensor_var = ir.Var("packed", ir.TensorType(shape, DataType.FP4E2M1X2, None, view), span)

    call = ir.op.tensor.cast(tensor_var, DataType.BF16)
    result = call.type
    assert isinstance(result, ir.TensorType)
    assert result.dtype == DataType.BF16
    assert _const_shape(call) == [16, 64]
    assert result.tensor_view is not None
    assert [d.value for d in result.tensor_view.stride if isinstance(d, ir.ConstInt)] == [64, 1]

    # Fresh contiguous BF16 must accept a dense reshape/view collapse.
    flat = ir.op.tensor.view(call, [1, 1024])
    assert _const_shape(flat) == [1, 1024]


def test_tensor_cast_rejects_same_dtype():
    """tensor.cast must reject same-dtype invocation at construction time.

    Hardware pto.tcvt is for cross-dtype conversion; a same-dtype cast (e.g.
    FP32 -> FP32) can corrupt values rather than acting as an identity copy.
    DeduceTensorCastType raises so malformed casts never reach any pass or codegen.
    """
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)

    with pytest.raises(ValueError, match="same-dtype cast is not a valid operation"):
        ir.op.tensor.cast(tensor_var, DataType.FP32)


def test_tensor_assemble():
    """Test tensor.assemble operation."""
    span = ir.Span.unknown()

    # Create target and source tensors
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    target_type = ir.TensorType([dim64, dim128], DataType.FP32)
    source_type = ir.TensorType([dim64, dim128], DataType.FP32)

    target = ir.Var("target", target_type, span)
    source = ir.Var("source", source_type, span)

    # Assemble at offset [0, 0]
    call = ir.op.tensor.assemble(target, source, [0, 0])

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.assemble").name

    # Check result type - should be target type
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)


def test_tensor_row_expand_mul():
    """Test tensor.row_expand_mul operation."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    dim1 = ir.ConstInt(1, DataType.INT32, span)

    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    row_type = ir.TensorType([dim64, dim1], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)
    row_var = ir.Var("rv", row_type, span)

    call = ir.op.tensor.row_expand_mul(tensor_var, row_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.row_expand_mul").name
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP16
    assert len(result_type.shape) == 2


def _row_expand_pair():
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    dim1 = ir.ConstInt(1, DataType.INT32, span)
    tensor_var = ir.Var("t", ir.TensorType([dim64, dim128], DataType.FP16), span)
    row_var = ir.Var("rv", ir.TensorType([dim64, dim1], DataType.FP16), span)
    return tensor_var, row_var


def _col_expand_pair():
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    dim1 = ir.ConstInt(1, DataType.INT32, span)
    tensor_var = ir.Var("t", ir.TensorType([dim64, dim128], DataType.FP16), span)
    col_var = ir.Var("cv", ir.TensorType([dim1, dim128], DataType.FP16), span)
    return tensor_var, col_var


def test_tensor_row_expand_max():
    """Test tensor.row_expand_max operation."""
    tensor_var, row_var = _row_expand_pair()
    call = ir.op.tensor.row_expand_max(tensor_var, row_var)
    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.row_expand_max").name
    assert isinstance(call.type, ir.TensorType)
    assert len(call.type.shape) == 2


def test_tensor_row_expand_min():
    """Test tensor.row_expand_min operation."""
    tensor_var, row_var = _row_expand_pair()
    call = ir.op.tensor.row_expand_min(tensor_var, row_var)
    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.row_expand_min").name
    assert isinstance(call.type, ir.TensorType)
    assert len(call.type.shape) == 2


def test_tensor_row_expand_expdif():
    """Test tensor.row_expand_expdif operation."""
    tensor_var, row_var = _row_expand_pair()
    call = ir.op.tensor.row_expand_expdif(tensor_var, row_var)
    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.row_expand_expdif").name
    assert isinstance(call.type, ir.TensorType)
    assert len(call.type.shape) == 2


def test_tensor_col_expand_max():
    """Test tensor.col_expand_max operation."""
    tensor_var, col_var = _col_expand_pair()
    call = ir.op.tensor.col_expand_max(tensor_var, col_var)
    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.col_expand_max").name
    assert isinstance(call.type, ir.TensorType)
    assert len(call.type.shape) == 2


def test_tensor_col_expand_min():
    """Test tensor.col_expand_min operation."""
    tensor_var, col_var = _col_expand_pair()
    call = ir.op.tensor.col_expand_min(tensor_var, col_var)
    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.col_expand_min").name
    assert isinstance(call.type, ir.TensorType)
    assert len(call.type.shape) == 2


def test_tensor_col_expand_expdif():
    """Test tensor.col_expand_expdif operation."""
    tensor_var, col_var = _col_expand_pair()
    call = ir.op.tensor.col_expand_expdif(tensor_var, col_var)
    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.col_expand_expdif").name
    assert isinstance(call.type, ir.TensorType)
    assert len(call.type.shape) == 2


def test_tensor_row_expand_mul_dtype_promotion():
    """Test tensor.row_expand_mul promotes data types."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    dim1 = ir.ConstInt(1, DataType.INT32, span)

    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    row_type = ir.TensorType([dim64, dim1], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)
    row_var = ir.Var("rv", row_type, span)

    call = ir.op.tensor.row_expand_mul(tensor_var, row_var)

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32


def test_tensor_row_expand_mul_wrong_type():
    """Test tensor.row_expand_mul rejects non-TensorType inputs."""
    span = ir.Span.unknown()
    tile_type = ir.TileType([64, 128], DataType.FP16)
    tile_var = ir.Var("t", tile_type, span)

    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim1 = ir.ConstInt(1, DataType.INT32, span)
    row_type = ir.TensorType([dim64, dim1], DataType.FP16)
    row_var = ir.Var("rv", row_type, span)

    with pytest.raises(ValueError, match="TensorType"):
        ir.op.tensor.row_expand_mul(tile_var, row_var)


def test_tensor_row_expand_div():
    """Test tensor.row_expand_div operation."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    dim1 = ir.ConstInt(1, DataType.INT32, span)

    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    row_type = ir.TensorType([dim64, dim1], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)
    row_var = ir.Var("rv", row_type, span)

    call = ir.op.tensor.row_expand_div(tensor_var, row_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.row_expand_div").name
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP16
    assert len(result_type.shape) == 2


def test_tensor_row_expand_div_dtype_promotion():
    """Test tensor.row_expand_div promotes data types."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    dim1 = ir.ConstInt(1, DataType.INT32, span)

    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    row_type = ir.TensorType([dim64, dim1], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)
    row_var = ir.Var("rv", row_type, span)

    call = ir.op.tensor.row_expand_div(tensor_var, row_var)

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32


def test_tensor_row_expand_div_wrong_type():
    """Test tensor.row_expand_div rejects non-TensorType inputs."""
    span = ir.Span.unknown()
    tile_type = ir.TileType([64, 128], DataType.FP16)
    tile_var = ir.Var("t", tile_type, span)

    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim1 = ir.ConstInt(1, DataType.INT32, span)
    row_type = ir.TensorType([dim64, dim1], DataType.FP16)
    row_var = ir.Var("rv", row_type, span)

    with pytest.raises(ValueError, match="TensorType"):
        ir.op.tensor.row_expand_div(tile_var, row_var)


def test_tensor_col_expand_mul():
    """Test tensor.col_expand_mul operation."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    dim1 = ir.ConstInt(1, DataType.INT32, span)

    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    col_type = ir.TensorType([dim1, dim128], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)
    col_var = ir.Var("cv", col_type, span)

    call = ir.op.tensor.col_expand_mul(tensor_var, col_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.col_expand_mul").name
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP16
    assert len(result_type.shape) == 2


def test_tensor_col_expand_mul_dtype_promotion():
    """Test tensor.col_expand_mul promotes data types."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    dim1 = ir.ConstInt(1, DataType.INT32, span)

    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    col_type = ir.TensorType([dim1, dim128], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)
    col_var = ir.Var("cv", col_type, span)

    call = ir.op.tensor.col_expand_mul(tensor_var, col_var)

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32


def test_tensor_col_expand_mul_wrong_type():
    """Test tensor.col_expand_mul rejects non-TensorType inputs."""
    span = ir.Span.unknown()
    tile_type = ir.TileType([64, 128], DataType.FP16)
    tile_var = ir.Var("t", tile_type, span)

    dim1 = ir.ConstInt(1, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    col_type = ir.TensorType([dim1, dim128], DataType.FP16)
    col_var = ir.Var("cv", col_type, span)

    with pytest.raises(ValueError, match="TensorType"):
        ir.op.tensor.col_expand_mul(tile_var, col_var)


def test_tensor_maximum():
    """Test tensor.maximum operation."""
    span = ir.Span.unknown()

    # Create two tensors
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim1 = ir.ConstInt(1, DataType.INT32, span)

    type_a = ir.TensorType([dim64, dim1], DataType.FP32)
    type_b = ir.TensorType([dim64, dim1], DataType.FP32)

    var_a = ir.Var("a", type_a, span)
    var_b = ir.Var("b", type_b, span)

    # Element-wise maximum
    call = ir.op.tensor.maximum(var_a, var_b)

    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_MAXIMUM


def test_tensor_maximum_scalar():
    """Test tensor.maximum with scalar rhs."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    type_a = ir.TensorType([dim64], DataType.FP32)
    var_a = ir.Var("a", type_a, span)

    call = ir.op.tensor.maximum(var_a, 0.5)
    assert call.op.name == _OP_TENSOR_MAXIMUM


def test_tensor_minimum():
    """Test tensor.minimum operation (tensor-tensor and tensor-scalar)."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    type_a = ir.TensorType([dim64], DataType.FP32)
    var_a = ir.Var("a", type_a, span)
    var_b = ir.Var("b", type_a, span)

    call_tt = ir.op.tensor.minimum(var_a, var_b)
    assert call_tt.op.name == _OP_TENSOR_MINIMUM

    call_ts = ir.op.tensor.minimum(var_a, 1.0)
    assert call_ts.op.name == _OP_TENSOR_MINIMUM


def test_tensor_mul():
    """Test tensor.mul operation."""
    span = ir.Span.unknown()

    # Create two tensors
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)

    # Create a second tensor for multiplication (broadcasting: scalar tensor)
    scalar_tensor_type = ir.TensorType([], DataType.FP32)  # 0-D tensor (scalar)
    scalar_tensor_var = ir.Var("s", scalar_tensor_type, span)
    call = ir.op.tensor.mul(tensor_var, scalar_tensor_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.mul").name


def test_tensor_add():
    """Test tensor.add operation."""
    span = ir.Span.unknown()

    # Create two tensors
    dim8 = ir.ConstInt(8, DataType.INT32, span)
    tensor_type = ir.TensorType([dim8], DataType.FP32)
    var_a = ir.Var("a", tensor_type, span)
    var_b = ir.Var("b", tensor_type, span)

    # Add
    call = ir.op.tensor.add(var_a, var_b)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.add").name


def test_tensor_sub():
    """Test tensor.sub operation."""
    span = ir.Span.unknown()

    # Create two tensors
    dim8 = ir.ConstInt(8, DataType.INT32, span)
    tensor_type = ir.TensorType([dim8], DataType.FP32)
    var_a = ir.Var("a", tensor_type, span)
    var_b = ir.Var("b", tensor_type, span)

    # Subtract
    call = ir.op.tensor.sub(var_a, var_b)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.sub").name


def test_tensor_div_precision_kwarg_and_scalar_dispatch():
    """Only tensor-tensor division carries the tdiv precision attribute."""
    span = ir.Span.unknown()
    tensor_type = ir.TensorType([8], DataType.FP32)
    lhs = ir.Var("lhs", tensor_type, span)
    rhs = ir.Var("rhs", tensor_type, span)

    default_call = ir.op.tensor.div(lhs, rhs)
    high_precision_call = ir.op.tensor.div(lhs, rhs, high_precision=True)
    scalar_call = ir.op.tensor.div(lhs, 2.0)

    assert dict(default_call.kwargs) == {}
    assert dict(high_precision_call.kwargs) == {"high_precision": True}
    assert scalar_call.op.name == ir.get_op("tensor.divs").name
    assert dict(scalar_call.kwargs) == {}
    with pytest.raises(TypeError, match=r"requires a Tensor rhs"):
        ir.op.tensor.div(lhs, 2.0, high_precision=True)


def test_tensor_div_rejects_integer_high_precision_template_gap():
    """Do not expose the integer path that the PTOAS high-precision template cannot implement."""
    span = ir.Span.unknown()
    lhs = ir.Var("lhs", ir.TensorType([8], DataType.INT32), span)
    rhs = ir.Var("rhs", ir.TensorType([8], DataType.INT32), span)

    with pytest.raises(ValueError, match=r"high_precision only for FP16 or FP32"):
        ir.op.tensor.div(lhs, rhs, high_precision=True)


@pytest.mark.parametrize("dtype", [DataType.INT16, DataType.INT32, DataType.FP16, DataType.FP32])
def test_tensor_div_accepts_ptoas_dtype_union(dtype):
    """tensor.div accepts the union that can lower to pto.tdiv."""
    span = ir.Span.unknown()
    lhs = ir.Var("lhs", ir.TensorType([8, 16], dtype), span)
    rhs = ir.Var("rhs", ir.TensorType([8, 16], dtype), span)

    call = tensor.div(lhs, rhs)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.div").name
    assert isinstance(call.type, ir.TensorType)
    assert call.type.dtype == dtype


def test_tensor_div_rejects_unsupported_dtype():
    """INT8 cannot lower to the current pto.tdiv contract."""
    span = ir.Span.unknown()
    lhs = ir.Var("lhs", ir.TensorType([8, 16], DataType.INT8), span)
    rhs = ir.Var("rhs", ir.TensorType([8, 16], DataType.INT8), span)

    with pytest.raises(ValueError, match=r"INT16, INT32, FP16, FP32"):
        tensor.div(lhs, rhs)


def test_tensor_precision_apis_keep_positional_span_compatibility():
    """The legacy positional span slots remain ahead of high_precision."""
    span = ir.Span("tensor_precision_compat.py", 9, 4, 9, 23)
    lhs = ir.Var("lhs", ir.TensorType([8, 16], DataType.FP32), span)
    rhs = ir.Var("rhs", ir.TensorType([8, 16], DataType.FP32), span)

    calls = (
        tensor.div(lhs, rhs, span),
        tensor.log(lhs, span),
        tensor.recip(lhs, span),
    )

    assert all(call.span.filename == "tensor_precision_compat.py" for call in calls)
    assert all(call.span.begin_line == 9 for call in calls)
    assert all(dict(call.kwargs) == {} for call in calls)


def test_tensor_subs_mixed_scalar_dtype_preserves_lhs_dtype():
    """The tsubs scalar dtype does not retype the tensor result."""
    span = ir.Span.unknown()
    lhs = ir.Var("lhs", ir.TensorType([8, 16], DataType.INT16), span)
    scalar = ir.ConstFloat(2.5, DataType.FP32, span)

    calls = (
        tensor.subs(lhs, scalar),
        tensor.subs(lhs, 2.5),
    )

    for call in calls:
        assert isinstance(call.type, ir.TensorType)
        assert call.type.dtype == DataType.INT16
        scalar_type = call.args[1].type
        assert isinstance(scalar_type, ir.ScalarType)
        assert scalar_type.dtype == DataType.FP32


def test_tensor_subs_rejects_unsupported_tensor_dtype():
    """INT64 is outside the current pto.tsubs tensor dtype union."""
    span = ir.Span.unknown()
    lhs = ir.Var("lhs", ir.TensorType([8, 16], DataType.INT64), span)

    with pytest.raises(ValueError, match=r"INT8, INT16, INT32, FP16, FP32, BF16"):
        tensor.subs(lhs, 1)


@pytest.mark.parametrize(
    "dtype",
    [DataType.UINT32, DataType.BOOL, DataType.INDEX, DataType.INT64, DataType.FP8E4M3FN],
)
def test_tensor_subs_rejects_unsupported_scalar_dtype(dtype):
    """Only scalar dtypes exercised by the executable PTOAS paths are exposed."""
    span = ir.Span.unknown()
    lhs = ir.Var("lhs", ir.TensorType([8, 16], DataType.INT16), span)
    scalar = ir.Var("scalar", ir.ScalarType(dtype), span)

    with pytest.raises(ValueError, match=r"requires scalar dtype in"):
        ir.create_op_call("tensor.subs", [lhs, scalar], span)


@pytest.mark.parametrize("op_name", ["part_add", "part_mul", "part_max", "part_min"])
def test_tensor_part_ops(op_name):
    """Test tensor.part_* partial-combine binary operations (tensor-tensor only)."""
    span = ir.Span.unknown()

    dim8 = ir.ConstInt(8, DataType.INT32, span)
    tensor_type = ir.TensorType([dim8], DataType.FP32)
    var_a = ir.Var("a", tensor_type, span)
    var_b = ir.Var("b", tensor_type, span)

    call = getattr(ir.op.tensor, op_name)(var_a, var_b)
    assert isinstance(call, ir.Call)
    assert call.op.name == f"tensor.{op_name}"


def test_tensor_fmod():
    """Test tensor.fmod operation (tensor-tensor) and tensor.fmods (tensor-scalar dispatch)."""
    span = ir.Span.unknown()

    dim8 = ir.ConstInt(8, DataType.INT32, span)
    tensor_type = ir.TensorType([dim8], DataType.FP32)
    var_a = ir.Var("a", tensor_type, span)
    var_b = ir.Var("b", tensor_type, span)

    # tensor-tensor -> tensor.fmod
    call = ir.op.tensor.fmod(var_a, var_b)
    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.fmod").name

    # tensor-scalar via fmod auto-dispatch -> tensor.fmods
    call_scalar = ir.op.tensor.fmod(var_a, 3.0)
    assert isinstance(call_scalar, ir.Call)
    assert call_scalar.op.name == _OP_TENSOR_FMODS

    # explicit fmods -> tensor.fmods
    call_fmods = ir.op.tensor.fmods(var_a, 3.0)
    assert isinstance(call_fmods, ir.Call)
    assert call_fmods.op.name == _OP_TENSOR_FMODS


def test_tensor_fmod_rejects_contracts_that_tile_lowering_cannot_emit():
    span = ir.Span.unknown()
    fp32 = ir.Var("fp32", ir.TensorType([8, 16], DataType.FP32), span)
    fp16 = ir.Var("fp16", ir.TensorType([8, 16], DataType.FP16), span)
    broadcast = ir.Var("broadcast", ir.TensorType([1, 16], DataType.FP32), span)
    scalar = ir.Var("scalar", ir.ScalarType(DataType.FP16), span)

    with pytest.raises(ValueError, match="matching operand dtypes"):
        ir.op.tensor.fmod(fp32, fp16)
    with pytest.raises(ValueError, match="matching operand shapes"):
        ir.op.tensor.fmod(fp32, broadcast)
    with pytest.raises(ValueError, match="scalar dtype to match"):
        ir.op.tensor.fmods(fp32, scalar)


def test_const_float():
    """Test ConstFloat expression creation and usage."""
    span = ir.Span.unknown()

    # Create a ConstFloat with FP32
    const_float = ir.ConstFloat(3.14, DataType.FP32, span)
    assert isinstance(const_float, ir.ConstFloat)
    assert const_float.value == 3.14
    assert const_float.dtype == DataType.FP32

    # Create a ConstFloat with FP16
    const_float_fp16 = ir.ConstFloat(2.718, DataType.FP16, span)
    assert isinstance(const_float_fp16, ir.ConstFloat)
    assert const_float_fp16.value == 2.718
    assert const_float_fp16.dtype == DataType.FP16

    # Test with negative value
    const_float_neg = ir.ConstFloat(-1.5, DataType.FP32, span)
    assert const_float_neg.value == -1.5

    # Test with zero
    const_float_zero = ir.ConstFloat(0.0, DataType.FP32, span)
    assert const_float_zero.value == 0.0


def test_tensor_read():
    """Test tensor.read operation."""
    span = ir.Span.unknown()

    # Create a 2D tensor [4, 8] with FP32
    dim4 = ir.ConstInt(4, DataType.INT32, span)
    dim8 = ir.ConstInt(8, DataType.INT32, span)
    tensor_type = ir.TensorType([dim4, dim8], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)

    # Read at indices [2, 3]
    call = ir.op.tensor.read(tensor_var, [2, 3])

    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_READ

    # Result should be ScalarType with tensor's element dtype
    result_type = call.type
    assert isinstance(result_type, ir.ScalarType)
    assert result_type.dtype == DataType.FP32


def test_tensor_read_with_expr_indices():
    """Test tensor.read with expression indices."""
    span = ir.Span.unknown()

    # Create a 1D tensor [64] with FP16
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)

    # Read at a variable index
    idx_var = ir.Var("i", ir.ScalarType(DataType.INT64), span)
    call = ir.op.tensor.read(tensor_var, [idx_var])

    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_READ
    result_type = call.type
    assert isinstance(result_type, ir.ScalarType)
    assert result_type.dtype == DataType.FP16


def test_tensor_dim():
    """Test tensor.dim operation extracts shape dimension as scalar."""
    span = ir.Span.unknown()

    # Create a 3D tensor [4, 8, 16]
    dim4 = ir.ConstInt(4, DataType.INT32, span)
    dim8 = ir.ConstInt(8, DataType.INT32, span)
    dim16 = ir.ConstInt(16, DataType.INT32, span)
    tensor_type = ir.TensorType([dim4, dim8, dim16], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)

    # Extract dimension at axis 1
    call = ir.op.tensor.dim(tensor_var, 1)

    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_DIM

    # Result should be ScalarType(INDEX) — tensor.dim returns machine-word index type
    result_type = call.type
    assert isinstance(result_type, ir.ScalarType)
    assert result_type.dtype == DataType.INDEX


def test_tensor_dim_negative_axis():
    """Test tensor.dim with negative axis indexing."""
    span = ir.Span.unknown()

    # Create a 2D tensor [32, 64]
    dim32 = ir.ConstInt(32, DataType.INT32, span)
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    tensor_type = ir.TensorType([dim32, dim64], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)

    # Extract last dimension using negative index
    call = ir.op.tensor.dim(tensor_var, -1)

    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_DIM
    result_type = call.type
    assert isinstance(result_type, ir.ScalarType)
    assert result_type.dtype == DataType.INDEX


def test_tensor_create_dynamic_shape():
    """Test tensor.create with dynamic (Expr) shape dimensions."""
    span = ir.Span.unknown()

    # Create with a mix of int and Expr dimensions
    dim_n = ir.Var("n", ir.ScalarType(DataType.UINT64), span)
    call = ir.op.tensor.create([dim_n, 128], DataType.FP32)

    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_CREATE
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32
    assert len(result_type.shape) == 2


def test_operator_registration():
    """Test that all new operators are registered."""
    # Check that our new operators are registered
    assert ir.is_op_registered("tensor.create")
    assert ir.is_op_registered("tensor.read")
    assert ir.is_op_registered("tensor.write")
    assert ir.is_op_registered("tensor.slice")
    assert ir.is_op_registered("tensor.matmul")
    assert ir.is_op_registered("tensor.row_max")
    assert ir.is_op_registered("tensor.row_sum")
    assert ir.is_op_registered("tensor.col_max")
    assert ir.is_op_registered("tensor.col_min")
    assert ir.is_op_registered("tensor.exp")
    assert ir.is_op_registered("tensor.sqrt")
    assert ir.is_op_registered("tensor.rsqrt")
    assert ir.is_op_registered("tensor.cast")
    assert ir.is_op_registered("tensor.assemble")
    assert ir.is_op_registered("tensor.fillpad")
    assert ir.is_op_registered("tensor.set_validshape")
    assert ir.is_op_registered("tensor.maximum")
    assert ir.is_op_registered("tensor.minimum")
    assert ir.is_op_registered("tensor.row_expand_mul")
    assert ir.is_op_registered("tensor.row_expand_div")
    assert ir.is_op_registered("tensor.col_expand_mul")
    assert ir.is_op_registered("tensor.col_expand_add")
    assert ir.is_op_registered("tensor.dim")
    # Check transform operators
    assert ir.is_op_registered("tensor.reshape")
    assert ir.is_op_registered("tensor.transpose")


def test_tensor_reshape():
    """Test tensor.reshape operation."""
    span = ir.Span.unknown()

    # Create a tensor variable [4, 8]
    dim4 = ir.ConstInt(4, DataType.INT32, span)
    dim8 = ir.ConstInt(8, DataType.INT32, span)
    tensor_type = ir.TensorType([dim4, dim8], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)

    # Reshape to [32] (flatten)
    call = ir.op.tensor.reshape(tensor_var, [32])

    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_RESHAPE
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32
    assert len(result_type.shape) == 1

    # Reshape to [2, 16]
    call2 = ir.op.tensor.reshape(tensor_var, [2, 16])
    result_type2 = call2.type
    assert isinstance(result_type2, ir.TensorType)
    assert len(result_type2.shape) == 2


def test_tensor_reshape_dynamic():
    """Test tensor.reshape with dynamic shapes."""
    span = ir.Span.unknown()

    # Create a tensor with dynamic dimensions
    dim_n = ir.Var("n", ir.ScalarType(DataType.INT64), span)
    dim_m = ir.Var("m", ir.ScalarType(DataType.INT64), span)
    tensor_type = ir.TensorType([dim_n, dim_m], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)

    # Reshape with dynamic shape (cannot verify element count at compile time)
    dim_k = ir.Var("k", ir.ScalarType(DataType.INT64), span)
    call = ir.op.tensor.reshape(tensor_var, [dim_k])

    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_RESHAPE
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)


class TestTensorReinterpretViewIR:
    """IR semantics for tensor.reinterpret_view before public DSL lowering."""

    @staticmethod
    def _var(
        shape: list[int],
        dtype: DataType,
        view: ir.TensorView | None = None,
    ) -> ir.Var:
        return ir.Var("src", ir.TensorType(shape, dtype, tensor_view=view), ir.Span.unknown())

    @staticmethod
    def _shape_values(result_type: ir.TensorType) -> list[int]:
        return [dim.value for dim in result_type.shape if isinstance(dim, ir.ConstInt)]

    def test_registered_and_auto_shape_nd(self):
        assert ir.is_op_registered("tensor.reinterpret_view")

        call = tensor.reinterpret_view(self._var([8, 16], DataType.FP32), DataType.INT16)

        assert call.op.name == ir.get_op("tensor.reinterpret_view").name
        assert isinstance(call.type, ir.TensorType)
        assert call.type.dtype == DataType.INT16
        assert self._shape_values(call.type) == [8, 32]

    def test_rank_one_auto_shape(self):
        call = tensor.reinterpret_view(self._var([16], DataType.FP32), DataType.INT16)

        assert isinstance(call.type, ir.TensorType)
        assert self._shape_values(call.type) == [32]

    def test_auto_shape_dn_scales_penultimate_axis(self):
        view = ir.TensorView([], ir.TensorLayout.DN)
        call = tensor.reinterpret_view(self._var([8, 16], DataType.FP32, view), DataType.INT16)

        assert isinstance(call.type, ir.TensorType)
        assert self._shape_values(call.type) == [16, 16]
        assert call.type.tensor_view is not None
        assert call.type.tensor_view.layout == ir.TensorLayout.DN

    def test_preserves_explicit_packed_stride_in_target_elements(self):
        view = ir.TensorView([1, 8], ir.TensorLayout.DN)
        call = tensor.reinterpret_view(self._var([8, 16], DataType.FP32, view), DataType.INT16)

        assert isinstance(call.type, ir.TensorType)
        assert call.type.tensor_view is not None
        assert [dim.value for dim in call.type.tensor_view.stride if isinstance(dim, ir.ConstInt)] == [1, 16]

    def test_explicit_byte_equivalent_shape(self):
        call = tensor.reinterpret_view(
            self._var([8, 16], DataType.FP32),
            DataType.INT16,
            shape=[4, 64],
        )

        assert isinstance(call.type, ir.TensorType)
        assert self._shape_values(call.type) == [4, 64]

    def test_explicit_shape_does_not_require_auto_axis_divisibility(self):
        call = tensor.reinterpret_view(
            self._var([2, 3], DataType.INT16),
            DataType.FP32,
            shape=[1, 3],
        )

        assert isinstance(call.type, ir.TensorType)
        assert self._shape_values(call.type) == [1, 3]

    def test_dynamic_explicit_shape_equal_to_auto_shape(self):
        span = ir.Span.unknown()
        n = ir.Var("n", ir.ScalarType(DataType.INDEX), span)
        dim16 = ir.ConstInt(16, DataType.INDEX, span)
        dim32 = ir.ConstInt(32, DataType.INDEX, span)
        src = ir.Var("src", ir.TensorType([n, dim16], DataType.FP32), span)

        call = tensor.reinterpret_view(src, DataType.INT16, shape=[n, dim32])

        assert isinstance(call.type, ir.TensorType)
        assert call.type.shape[0] is n
        assert isinstance(call.type.shape[1], ir.ConstInt)
        assert call.type.shape[1].value == 32

    @pytest.mark.parametrize(
        ("source_pad", "expected_pad"),
        [
            (ir.PadValue.null, ir.PadValue.null),
            (ir.PadValue.zero, ir.PadValue.zero),
            (ir.PadValue.max, ir.PadValue.null),
            (ir.PadValue.min, ir.PadValue.null),
        ],
    )
    def test_normalizes_dtype_dependent_padding(self, source_pad, expected_pad):
        view = ir.TensorView([], ir.TensorLayout.ND, pad=source_pad)

        call = tensor.reinterpret_view(self._var([8, 16], DataType.FP32, view), DataType.INT16)

        assert isinstance(call.type, ir.TensorType)
        result_pad = call.type.tensor_view.pad if call.type.tensor_view is not None else ir.PadValue.null
        assert result_pad == expected_pad

    def test_wider_dtype_auto_shape(self):
        call = tensor.reinterpret_view(self._var([8, 16], DataType.INT16), DataType.FP32)

        assert isinstance(call.type, ir.TensorType)
        assert self._shape_values(call.type) == [8, 8]

    def test_rejects_nondivisible_wider_dtype(self):
        with pytest.raises(ValueError, match=r"dimension 1 .*not divisible by 2"):
            tensor.reinterpret_view(self._var([8, 15], DataType.INT16), DataType.FP32)

    def test_rejects_mismatched_explicit_byte_size(self):
        with pytest.raises(ValueError, match=r"equal source and target byte sizes.*512 bytes.*256 bytes"):
            tensor.reinterpret_view(
                self._var([8, 16], DataType.FP32),
                DataType.INT16,
                shape=[8, 16],
            )

    def test_rejects_same_dtype(self):
        with pytest.raises(ValueError, match="requires source and target dtypes to differ"):
            tensor.reinterpret_view(self._var([8, 16], DataType.FP32), DataType.FP32)

    def test_rejects_unsupported_subbyte_dtype(self):
        with pytest.raises(ValueError, match="does not support target dtype"):
            tensor.reinterpret_view(self._var([8, 16], DataType.FP32), DataType.INT4)

    @pytest.mark.parametrize(
        ("source_dtype", "target_dtype"),
        [
            (DataType.UINT8, DataType.FP4E2M1X2),
            (DataType.INT8, DataType.FP4E2M1X2),
            (DataType.FP4E2M1X2, DataType.UINT8),
            (DataType.FP4E2M1X2, DataType.INT8),
        ],
    )
    def test_fp4_byte_alias_preserves_partial_valid_shape(self, source_dtype, target_dtype):
        # InCore lowers these tensor aliases to the same checked UB aliases as
        # the tile API; both extents still count one-byte carriers.
        view = ir.TensorView([], ir.TensorLayout.ND, valid_shape=[16, 128], pad=ir.PadValue.zero)
        call = tensor.reinterpret_view(self._var([32, 256], source_dtype, view), target_dtype)
        assert isinstance(call.type, ir.TensorType)
        assert call.type.tensor_view is not None
        assert _const_int_values(call.type.tensor_view.valid_shape) == [16, 128]
        assert call.type.tensor_view.pad == ir.PadValue.zero

    def test_rejects_strided_tensor(self):
        view = ir.TensorView([32, 1], ir.TensorLayout.ND)
        with pytest.raises(ValueError, match="only supports packed tensors"):
            tensor.reinterpret_view(self._var([8, 16], DataType.FP32, view), DataType.INT16)

    @pytest.mark.parametrize(
        ("source_dtype", "target_dtype"),
        [
            (DataType.FP4E2M1X2, DataType.UINT8),
            (DataType.UINT8, DataType.FP4E2M1X2),
            (DataType.FP4E2M1X2, DataType.INT8),
            (DataType.INT8, DataType.FP4E2M1X2),
        ],
    )
    def test_fp4e2m1x2_byte_alias_preserves_shape(self, source_dtype, target_dtype):
        call = tensor.reinterpret_view(self._var([4, 64], source_dtype), target_dtype)

        assert isinstance(call.type, ir.TensorType)
        assert call.type.dtype == target_dtype
        assert self._shape_values(call.type) == [4, 64]

    @pytest.mark.parametrize(
        ("source_dtype", "target_dtype"),
        [
            (DataType.FP4E2M1X2, DataType.UINT8),
            (DataType.UINT8, DataType.FP4E2M1X2),
            (DataType.FP4E2M1X2, DataType.INT8),
            (DataType.INT8, DataType.FP4E2M1X2),
        ],
    )
    @pytest.mark.parametrize("shape", [[2, 128], [256]])
    def test_fp4e2m1x2_byte_alias_rejects_shape_change(self, source_dtype, target_dtype, shape):
        with pytest.raises(ValueError, match="FP4E2M1X2 aliases require the same shape"):
            tensor.reinterpret_view(self._var([4, 64], source_dtype), target_dtype, shape=shape)

    def test_rejects_fp4e2m1x2_to_bf16_reinterpret(self):
        with pytest.raises(ValueError, match="FP4E2M1X2 aliases"):
            tensor.reinterpret_view(self._var([4, 64], DataType.FP4E2M1X2), DataType.BF16)


class TestTensorReinterpretViewDSL:
    """Public ``pl.tensor.reinterpret_view`` wrapper and export coverage."""

    @staticmethod
    def _tensor() -> pl.Tensor:
        source = ir.Var("src", ir.TensorType([8, 16], DataType.FP32), ir.Span.unknown())
        return pl.Tensor(expr=source)

    def test_auto_shape_wrapper(self):
        result = pl.tensor.reinterpret_view(self._tensor(), pl.INT16)

        assert isinstance(result, pl.Tensor)
        call = result.unwrap()
        assert isinstance(call, ir.Call)
        assert call.op.name == ir.get_op("tensor.reinterpret_view").name
        assert len(call.args) == 1
        assert call.kwargs == {"dtype": DataType.INT16}
        assert isinstance(call.type, ir.TensorType)
        assert [dim.value for dim in call.type.shape if isinstance(dim, ir.ConstInt)] == [8, 32]

    def test_explicit_shape_wrapper(self):
        result = pl.tensor.reinterpret_view(self._tensor(), pl.INT16, shape=[4, 64])

        call = result.unwrap()
        assert isinstance(call, ir.Call)
        assert len(call.args) == 2
        shape_arg = call.args[1]
        assert isinstance(shape_arg, ir.MakeTuple)
        assert [dim.value for dim in shape_arg.elements if isinstance(dim, ir.ConstInt)] == [4, 64]
        assert isinstance(call.type, ir.TensorType)
        assert [dim.value for dim in call.type.shape if isinstance(dim, ir.ConstInt)] == [4, 64]

    def test_exported_from_tensor_namespace(self):
        assert "reinterpret_view" in pl.tensor.__all__
        assert hasattr(pl.tensor, "reinterpret_view")


def test_tensor_transpose():
    """Test tensor.transpose operation."""
    span = ir.Span.unknown()

    # Create a 3D tensor [2, 3, 4]
    dim2 = ir.ConstInt(2, DataType.INT32, span)
    dim3 = ir.ConstInt(3, DataType.INT32, span)
    dim4 = ir.ConstInt(4, DataType.INT32, span)
    tensor_type = ir.TensorType([dim2, dim3, dim4], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)

    # Transpose by swapping axis 0 and 2: [2, 3, 4] -> [4, 3, 2]
    call = ir.op.tensor.transpose(tensor_var, 0, 2)

    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_TRANSPOSE
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32
    assert len(result_type.shape) == 3


def test_tensor_transpose_negative_axis():
    """Test tensor.transpose with negative axis indices."""
    span = ir.Span.unknown()

    # Create a 2D tensor [8, 16]
    dim8 = ir.ConstInt(8, DataType.INT32, span)
    dim16 = ir.ConstInt(16, DataType.INT32, span)
    tensor_type = ir.TensorType([dim8, dim16], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)

    # Transpose using negative indices: axis1=-2 (0), axis2=-1 (1)
    # [8, 16] -> [16, 8]
    call = ir.op.tensor.transpose(tensor_var, -2, -1)

    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_TRANSPOSE
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)


def _const_int_values(exprs) -> list[int]:
    """Extract values from a sequence of ConstInt exprs (asserting the type)."""
    out: list[int] = []
    for e in exprs:
        assert isinstance(e, ir.ConstInt)
        out.append(e.value)
    return out


def test_tensor_transpose_2d_records_swapped_strides_and_dn():
    """tensor.transpose on a 2D tensor records swapped physical strides and
    toggles the layout from ND to DN.

    Regression test for #1209: codegen needs the explicit strides to emit
    a make_tensor_view that matches the source's actual (row-major) memory
    layout — synthesizing strides from the DN tag alone gave wrong addresses
    (column-major reinterpretation of row-major data). The DN tag is still
    toggled because PTOAS expects it on the kernel boundary.
    """
    span = ir.Span.unknown()
    dim8 = ir.ConstInt(8, DataType.INT32, span)
    dim16 = ir.ConstInt(16, DataType.INT32, span)
    tensor_var = ir.Var("t", ir.TensorType([dim8, dim16], DataType.FP32), span)

    call = tensor.transpose(tensor_var, 0, 1)

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert _const_int_values(result_type.shape) == [16, 8]
    assert result_type.tensor_view is not None
    assert result_type.tensor_view.layout == ir.TensorLayout.DN
    # Input row-major strides [16, 1] swapped at (0, 1) -> [1, 16].
    assert _const_int_values(result_type.tensor_view.stride) == [1, 16]


def test_tensor_transpose_3d_trailing_axes_records_swapped_strides_and_dn():
    """tensor.transpose 3D at the trailing axes (1, 2) records swapped
    strides and toggles to DN.

    Input row-major strides for [2, 3, 4]: [12, 4, 1]. Swap at (1, 2) ->
    [12, 1, 4]. The DN tag covers "trailing two dimensions swapped".
    """
    span = ir.Span.unknown()
    dim2 = ir.ConstInt(2, DataType.INT32, span)
    dim3 = ir.ConstInt(3, DataType.INT32, span)
    dim4 = ir.ConstInt(4, DataType.INT32, span)
    tensor_var = ir.Var("t", ir.TensorType([dim2, dim3, dim4], DataType.FP32), span)

    call = tensor.transpose(tensor_var, 1, 2)

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert _const_int_values(result_type.shape) == [2, 4, 3]
    assert result_type.tensor_view is not None
    assert result_type.tensor_view.layout == ir.TensorLayout.DN
    assert _const_int_values(result_type.tensor_view.stride) == [12, 1, 4]


def test_tensor_transpose_non_trailing_axes_records_strides_no_dn():
    """Non-trailing transpose records swapped strides; layout stays ND.

    ND/DN only capture trailing-two-dim swaps, so non-trailing axes cannot
    be described by the layout tag alone.
    Non-trailing transposes fall back to the legacy "no metadata" path
    Explicit strides handle this: strides are reordered at the swap axes;
    layout stays ND because ND/DN cannot encode arbitrary outer-dim swaps.
    Codegen lowers via the explicit-stride path of EmitMakeTensorViews.
    """
    span = ir.Span.unknown()
    dim2 = ir.ConstInt(2, DataType.INT32, span)
    dim3 = ir.ConstInt(3, DataType.INT32, span)
    dim4 = ir.ConstInt(4, DataType.INT32, span)
    tensor_var = ir.Var("t", ir.TensorType([dim2, dim3, dim4], DataType.FP32), span)

    call = tensor.transpose(tensor_var, 0, 1)

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert _const_int_values(result_type.shape) == [3, 2, 4]
    assert result_type.tensor_view is not None
    assert result_type.tensor_view.layout == ir.TensorLayout.ND
    # Input row-major strides [12, 4, 1] swapped at (0, 1) -> [4, 12, 1].
    assert _const_int_values(result_type.tensor_view.stride) == [4, 12, 1]


def test_tensor_transpose_idempotent_layout():
    """transpose(transpose(x, 0, 1), 0, 1) collapses back to a bare TensorType.

    Strides round-trip through both swaps to the canonical row-major
    pattern, layout flips ND -> DN -> ND, and valid_shape/pad stay default,
    so the result type drops its TensorView entirely.
    """
    span = ir.Span.unknown()
    dim8 = ir.ConstInt(8, DataType.INT32, span)
    dim16 = ir.ConstInt(16, DataType.INT32, span)
    tensor_var = ir.Var("t", ir.TensorType([dim8, dim16], DataType.FP32), span)

    once = tensor.transpose(tensor_var, 0, 1)
    intermediate = ir.Var("xt", once.type, span)
    twice = tensor.transpose(intermediate, 0, 1)

    result_type = twice.type
    assert isinstance(result_type, ir.TensorType)
    assert _const_int_values(result_type.shape) == [8, 16]
    assert result_type.tensor_view is None


def test_tensor_transpose_dynamic_shape_records_symbolic_strides():
    """Dynamic input shapes get symbolic swapped strides plus the DN tag.

    Row-major strides for [M, N] are [N, 1]; swap at (0, 1) -> [1, N].
    The N-stride is a Var, not a ConstInt — codegen emits it via
    EmitCastToIndex on the explicit-strides path.
    """
    span = ir.Span.unknown()
    m = ir.Var("M", ir.ScalarType(DataType.INDEX), span)
    n = ir.Var("N", ir.ScalarType(DataType.INDEX), span)
    tensor_var = ir.Var("t", ir.TensorType([m, n], DataType.FP32), span)

    call = tensor.transpose(tensor_var, 0, 1)

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert len(result_type.shape) == 2
    assert result_type.tensor_view is not None
    assert result_type.tensor_view.layout == ir.TensorLayout.DN
    # strides[0] is the (folded) ConstInt(1) from the row-major identity;
    # strides[1] is the symbolic dim N — value-compared rather than identity-
    # compared to stay robust against MakeIndexMul folding-rule changes.
    strides = result_type.tensor_view.stride
    assert len(strides) == 2
    assert isinstance(strides[0], ir.ConstInt) and strides[0].value == 1
    assert strides[1] == n


def test_tensor_transpose_explicit_valid_shape_not_swapped():
    """User-supplied valid_shape (4th arg) is in the OUTPUT coordinate system."""
    span = ir.Span.unknown()
    dim8 = ir.ConstInt(8, DataType.INT32, span)
    dim16 = ir.ConstInt(16, DataType.INT32, span)
    tensor_var = ir.Var("t", ir.TensorType([dim8, dim16], DataType.FP32), span)

    # User supplies valid_shape in output's coord order: [16, 8] for the
    # transposed tensor's [16, 8] shape — must NOT be swapped.
    call = tensor.transpose(tensor_var, 0, 1, valid_shape=[16, 8])

    rt = call.type
    assert isinstance(rt, ir.TensorType)
    assert rt.tensor_view is not None
    assert list(rt.tensor_view.valid_shape) == []
    # Layout is still toggled to DN (trailing-two-dim transpose), and the
    # explicit-strides path also records swapped row-major strides.
    assert rt.tensor_view.layout == ir.TensorLayout.DN
    assert _const_int_values(rt.tensor_view.stride) == [1, 16]


def test_tensor_transpose_valid_shape_rank_mismatch_rejected():
    """A 4th-arg valid_shape with the wrong rank raises a clear error."""
    span = ir.Span.unknown()
    dim8 = ir.ConstInt(8, DataType.INT32, span)
    dim16 = ir.ConstInt(16, DataType.INT32, span)
    tensor_var = ir.Var("t", ir.TensorType([dim8, dim16], DataType.FP32), span)

    with pytest.raises(ValueError, match="valid_shape rank"):
        tensor.transpose(tensor_var, 0, 1, valid_shape=[16])


def test_tensor_transpose_input_explicit_strides_propagated_swapped():
    """If the input already carries explicit strides, those take precedence
    over the row-major default and get swapped at the same axes."""
    span = ir.Span.unknown()
    dim8 = ir.ConstInt(8, DataType.INT32, span)
    dim16 = ir.ConstInt(16, DataType.INT32, span)
    s10 = ir.ConstInt(10, DataType.INDEX, span)  # non-default outer stride (e.g. from a slice)
    s1 = ir.ConstInt(1, DataType.INDEX, span)
    input_view = ir.TensorView([s10, s1], ir.TensorLayout.ND)
    tensor_var = ir.Var("t", ir.TensorType([dim8, dim16], DataType.FP32, tensor_view=input_view), span)

    call = tensor.transpose(tensor_var, 0, 1)

    rt = call.type
    assert isinstance(rt, ir.TensorType)
    assert rt.tensor_view is not None
    # Input strides [10, 1] swapped -> [1, 10]; layout toggled ND -> DN.
    assert _const_int_values(rt.tensor_view.stride) == [1, 10]
    assert rt.tensor_view.layout == ir.TensorLayout.DN


def test_get_new_ops():
    """Test getting new operator instances."""
    matmul_op = ir.get_op("tensor.matmul")
    assert matmul_op.name == "tensor.matmul"

    exp_op = ir.get_op("tensor.exp")
    assert exp_op.name == "tensor.exp"

    cast_op = ir.get_op("tensor.cast")
    assert cast_op.name == "tensor.cast"


def test_tensor_slice_with_valid_shape():
    """Test tensor.slice with valid_shape parameter."""
    span = ir.Span.unknown()
    dim16 = ir.ConstInt(16, DataType.INT32, span)
    dim32 = ir.ConstInt(32, DataType.INT32, span)
    tensor_type = ir.TensorType([dim16, dim32], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.slice(tensor_var, [8, 16], [0, 0], valid_shape=[4, 8])

    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_SLICE
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP16
    assert len(call.args) == 4
    assert result_type.tensor_view is not None
    assert len(result_type.tensor_view.valid_shape) == 2


def test_tensor_slice_drop_dims_rank_reduces():
    """tensor.slice drop_dims erases the listed unit axes from the result type."""
    span = ir.Span.unknown()
    tensor_type = ir.TensorType([64, 64, 64, 64], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.slice(tensor_var, [1, 1, 64, 64], [3, 5, 0, 0], drop_dims=[0, 1])

    assert call.op.name == _OP_TENSOR_SLICE
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert [d.value for d in result_type.shape if isinstance(d, ir.ConstInt)] == [64, 64]
    # shape / offset stay full-rank; drop_dims is the 5th operand (empty valid_shape 4th).
    assert len(call.args) == 5


def test_tensor_slice_drop_dims_drops_valid_shape_axes():
    """drop_dims removes the same axes from a supplied valid_shape."""
    span = ir.Span.unknown()
    tensor_var = ir.Var("t", ir.TensorType([64, 64, 64], DataType.FP32), span)

    call = ir.op.tensor.slice(tensor_var, [1, 8, 64], [2, 0, 0], valid_shape=[1, 4, 64], drop_dims=[0])
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert [d.value for d in result_type.shape if isinstance(d, ir.ConstInt)] == [8, 64]
    assert result_type.tensor_view is not None
    assert [d.value for d in result_type.tensor_view.valid_shape if isinstance(d, ir.ConstInt)] == [4, 64]


def _layout_of(call: ir.Call) -> ir.TensorLayout:
    """The layout a call's result type claims; an absent view means the ND default."""
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    if result_type.tensor_view is None:
        return ir.TensorLayout.ND
    return result_type.tensor_view.layout


def _result_dims(call: ir.Call) -> list[int]:
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    return [d.value for d in result_type.shape if isinstance(d, ir.ConstInt)]


def _view_var(shape, layout, name="t"):
    span = ir.Span.unknown()
    view = ir.TensorView([], layout)
    return ir.Var(name, ir.TensorType(shape, DataType.FP32, None, view), span)


def test_tensor_slice_keeps_dn_layout():
    """A slice is a view into the source bytes, so it cannot become row-major ND."""
    call = ir.op.tensor.slice(_view_var([32, 32], ir.TensorLayout.DN), [16, 32], [0, 0])

    assert _layout_of(call) == ir.TensorLayout.DN


def test_tensor_slice_keeps_nz_layout():
    """The same rule for NZ: the fractal order of the selected bytes is unchanged."""
    call = ir.op.tensor.slice(_view_var([512, 256], ir.TensorLayout.NZ), [256, 128], [0, 0])

    assert _layout_of(call) == ir.TensorLayout.NZ


def test_tensor_slice_keeps_layout_when_only_leading_axes_are_dropped():
    """Dropping a batch axis leaves the trailing plane -- and so the layout -- intact."""
    call = ir.op.tensor.slice(
        _view_var([4, 512, 256], ir.TensorLayout.NZ), [1, 512, 256], [2, 0, 0], drop_dims=[0]
    )

    assert _result_dims(call) == [512, 256]
    assert _layout_of(call) == ir.TensorLayout.NZ


def test_tensor_slice_drops_layout_when_a_trailing_axis_is_dropped():
    """DN and NZ are claims about the trailing pair; erasing one of those axes ends them."""
    call = ir.op.tensor.slice(
        _view_var([512, 256, 1], ir.TensorLayout.DN), [512, 256, 1], [0, 0, 0], drop_dims=[2]
    )

    assert _result_dims(call) == [512, 256]
    assert _layout_of(call) == ir.TensorLayout.ND


def test_tensor_slice_drops_layout_for_a_lower_rank_window():
    """A lower-rank window re-associates the source axes, so its layout is not inherited."""
    call = ir.op.tensor.slice(_view_var([4, 512, 256], ir.TensorLayout.NZ), [512, 256], [0, 0])

    assert _layout_of(call) == ir.TensorLayout.ND


def test_tensor_slice_of_nd_source_still_carries_no_view():
    """The ND path is unchanged: a fully valid ND slice keeps its canonical empty view."""
    span = ir.Span.unknown()
    tensor_var = ir.Var("t", ir.TensorType([32, 32], DataType.FP32), span)

    call = ir.op.tensor.slice(tensor_var, [16, 32], [0, 0])

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.tensor_view is None


def test_tensor_slice_drop_dims_rejects_non_unit_dim():
    """drop_dims may only erase statically size-1 dimensions."""
    span = ir.Span.unknown()
    tensor_var = ir.Var("t", ir.TensorType([64, 64], DataType.FP32), span)
    with pytest.raises(ValueError, match="static unit dimension"):
        ir.op.tensor.slice(tensor_var, [8, 64], [0, 0], drop_dims=[0])


def test_tensor_slice_drop_dims_rejects_out_of_range():
    """drop_dims indices must be within the slice rank."""
    span = ir.Span.unknown()
    tensor_var = ir.Var("t", ir.TensorType([64, 64], DataType.FP32), span)
    with pytest.raises(ValueError, match="out of range"):
        ir.op.tensor.slice(tensor_var, [1, 64], [0, 0], drop_dims=[2])


def test_tensor_slice_drop_dims_rejects_rank_zero_result():
    """drop_dims cannot create a rank-zero runtime tensor."""
    span = ir.Span.unknown()
    tensor_var = ir.Var("t", ir.TensorType([1, 1], DataType.FP32), span)
    with pytest.raises(ValueError, match="cannot erase every dimension"):
        ir.op.tensor.slice(tensor_var, [1, 1], [0, 0], drop_dims=[0, 1])


def test_tensor_slice_empty_drop_dims_is_backward_compatible():
    """drop_dims=None / [] keeps the legacy 3-arg result type (no tensor_view)."""
    span = ir.Span.unknown()
    tensor_var = ir.Var("t", ir.TensorType([64, 64], DataType.FP32), span)
    call_none = ir.op.tensor.slice(tensor_var, [8, 16], [0, 0])
    call_empty = ir.op.tensor.slice(tensor_var, [8, 16], [0, 0], drop_dims=[])
    for call in (call_none, call_empty):
        assert len(call.args) == 3
        result_type = call.type
        assert isinstance(result_type, ir.TensorType)
        assert result_type.tensor_view is None
        assert [d.value for d in result_type.shape if isinstance(d, ir.ConstInt)] == [8, 16]


def test_tensor_slice_drop_dims_print_parse_roundtrip():
    """A drop_dims slice survives python_print -> pl.parse -> python_print."""
    src = (
        "import pypto.language as pl\n\n"
        "@pl.program\n"
        "class P:\n"
        "    @pl.function\n"
        "    def main(self, x: pl.Tensor[[64, 64, 64, 64], pl.FP32]) -> pl.Tensor[[64, 64], pl.FP32]:\n"
        "        y: pl.Tensor[[64, 64], pl.FP32] = "
        "pl.tensor.slice(x, [1, 1, 64, 64], [3, 5, 0, 0], drop_dims=[0, 1])\n"
        "        return y\n"
    )
    prog = pl.parse(src)
    reparsed = pl.parse(ir.python_print(prog))
    ir.assert_structural_equal(reparsed, prog)


def _make_slice_tensor_var():
    """Build a [16, 32] FP16 tensor Var for slice pad_value tests."""
    span = ir.Span.unknown()
    dim16 = ir.ConstInt(16, DataType.INT32, span)
    dim32 = ir.ConstInt(32, DataType.INT32, span)
    tensor_type = ir.TensorType([dim16, dim32], DataType.FP16)
    return ir.Var("t", tensor_type, span)


def test_tensor_slice_with_pad_value():
    """tensor.slice writes pad_value=zero to the output tensor_view.pad."""
    tensor_var = _make_slice_tensor_var()
    call = tensor.slice(tensor_var, [8, 16], [0, 0], valid_shape=[8, 4], pad_value=ir.PadValue.zero)

    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_SLICE
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.tensor_view is not None
    assert result_type.tensor_view.pad == ir.PadValue.zero
    assert len(result_type.tensor_view.valid_shape) == 2

    # Sanity-check min/max variants reach the same field.
    for pad in (ir.PadValue.min, ir.PadValue.max):
        call_p = tensor.slice(tensor_var, [8, 16], [0, 0], valid_shape=[8, 4], pad_value=pad)
        result_type_p = call_p.type
        assert isinstance(result_type_p, ir.TensorType)
        assert result_type_p.tensor_view is not None
        assert result_type_p.tensor_view.pad == pad


def test_tensor_slice_default_pad_is_null():
    """tensor.slice without pad_value defaults to PadValue.null (backward compat)."""
    tensor_var = _make_slice_tensor_var()

    # No tensor_view created when both valid_shape and pad_value are absent.
    call = tensor.slice(tensor_var, [8, 16], [0, 0])
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.tensor_view is None

    # With only valid_shape provided, tensor_view is present and pad defaults to null.
    call_vs = tensor.slice(tensor_var, [8, 16], [0, 0], valid_shape=[8, 4])
    result_type_vs = call_vs.type
    assert isinstance(result_type_vs, ir.TensorType)
    assert result_type_vs.tensor_view is not None
    assert result_type_vs.tensor_view.pad == ir.PadValue.null


def test_tensor_slice_rejects_bad_pad_value():
    """tensor.slice rejects a non-PadValue pad_value kwarg via registry validation."""
    tensor_var = _make_slice_tensor_var()
    span = tensor_var.span
    shape_tuple = ir.MakeTuple(
        [ir.ConstInt(8, DataType.INT32, span), ir.ConstInt(16, DataType.INT32, span)], span
    )
    offset_tuple = ir.MakeTuple(
        [ir.ConstInt(0, DataType.INT32, span), ir.ConstInt(0, DataType.INT32, span)], span
    )
    valid_shape_tuple = ir.MakeTuple(
        [ir.ConstInt(8, DataType.INT32, span), ir.ConstInt(4, DataType.INT32, span)], span
    )
    with pytest.raises(TypeError, match="'pad_value'.*incompatible type"):
        ir.create_op_call(
            "tensor.slice",
            [tensor_var, shape_tuple, offset_tuple, valid_shape_tuple],
            {"pad_value": 5},
            span,
        )


def test_tensor_slice_accepts_numeric_sugar_pad_value():
    """tensor.slice maps 0 / math.inf / -math.inf onto PadValue zero/max/min."""
    tensor_var = _make_slice_tensor_var()
    for literal, expected_pad in [
        (0, ir.PadValue.zero),
        (math.inf, ir.PadValue.max),
        (-math.inf, ir.PadValue.min),
    ]:
        call = tensor.slice(tensor_var, [8, 16], [0, 0], valid_shape=[8, 4], pad_value=literal)
        result_type = call.type
        assert isinstance(result_type, ir.TensorType)
        assert result_type.tensor_view is not None
        assert result_type.tensor_view.pad == expected_pad


def test_tensor_slice_pad_without_valid_shape_warns():
    """DSL emits a UserWarning when pad_value is set but valid_shape is None."""
    span = ir.Span.unknown()
    dim16 = ir.ConstInt(16, DataType.INT32, span)
    dim32 = ir.ConstInt(32, DataType.INT32, span)
    tensor_type = ir.TensorType([dim16, dim32], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)

    tensor_arg = pl.Tensor(expr=tensor_var)
    with pytest.warns(UserWarning, match="pad_value has no effect"):
        pl.tensor.slice(tensor_arg, [8, 16], [0, 0], pad_value=pl.PadValue.zero)


# ---------------------------------------------------------------------------
# tensor.slice window-read valid-region intersection
#
# available    = clamp(source_valid - offset, 0, window)
# result_valid = min(requested_valid, available)
# ---------------------------------------------------------------------------


def _partial_tensor_var(shape, valid_shape, pad=ir.PadValue.null, name="t", dtype=DataType.FP32):
    """Build a tensor Var whose tensor_view narrows it to `valid_shape`."""
    span = ir.Span.unknown()
    view = ir.TensorView(stride=[], layout=ir.TensorLayout.ND, valid_shape=valid_shape, pad=pad)
    return ir.Var(name, ir.TensorType(shape, dtype, tensor_view=view), span)


def _partial_distributed_tensor_var(shape, valid_shape, name="t", dtype=DataType.FP32):
    """Build a direct distributed-window Var with a partial valid region."""
    span = ir.Span.unknown()
    view = ir.TensorView(stride=[], layout=ir.TensorLayout.ND, valid_shape=valid_shape)
    return ir.Var(name, ir.DistributedTensorType(shape, dtype, None, view), span)


def _valid_of(result_type):
    """Effective valid extents: the explicit view when set, else the shape."""
    view = result_type.tensor_view
    if view is None or not view.valid_shape:
        return [d.value for d in result_type.shape if isinstance(d, ir.ConstInt)]
    return [d.value if isinstance(d, ir.ConstInt) else d for d in view.valid_shape]


def test_tensor_slice_full_source_stays_fully_valid():
    """A window inside a fully-valid source needs no valid_shape at all."""
    span = ir.Span.unknown()
    tensor_var = ir.Var("t", ir.TensorType([64, 64], DataType.FP32), span)

    call = ir.op.tensor.slice(tensor_var, [16, 32], [8, 0])

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    # Full validity is the redundant encoding, so the view collapses away.
    assert result_type.tensor_view is None


def test_tensor_slice_partial_source_narrows_result():
    """A window over padding inherits the source's narrower validity."""
    # Source is 64x64 but only 40x50 is real data; take a 32x32 window at 0,0.
    tensor_var = _partial_tensor_var([64, 64], [40, 50])

    call = ir.op.tensor.slice(tensor_var, [32, 32], [0, 0])

    # min(40, 32) = 32 and min(50, 32) = 32 -> the window is entirely real data.
    assert _valid_of(call.type) == [32, 32]

    # Push the window out to where the source runs out of real rows.
    call2 = ir.op.tensor.slice(tensor_var, [32, 32], [24, 32])

    # rows: clamp(40 - 24, 0, 32) = 16;  cols: clamp(50 - 32, 0, 32) = 18
    assert _valid_of(call2.type) == [16, 18]


def test_tensor_slice_window_past_valid_region_is_wholly_invalid():
    """A window starting past the source's valid rows has zero valid rows."""
    tensor_var = _partial_tensor_var([64, 64], [16, 64])

    call = ir.op.tensor.slice(tensor_var, [16, 64], [32, 0])

    # clamp(16 - 32, 0, 16) = 0 -- saturated at zero, never negative.
    assert _valid_of(call.type) == [0, 64]


def test_tensor_slice_intersects_rather_than_replaces_explicit_valid_shape():
    """An explicit valid_shape narrows the result but cannot widen it."""
    tensor_var = _partial_tensor_var([64, 64], [20, 64])

    # Ask for more rows than the source has: the request cannot widen the result.
    widening = ir.op.tensor.slice(tensor_var, [32, 32], [0, 0], valid_shape=[32, 32])
    assert _valid_of(widening.type) == [20, 32]

    # Ask for fewer: the request wins, because it is the smaller of the two.
    narrowing = ir.op.tensor.slice(tensor_var, [32, 32], [0, 0], valid_shape=[8, 4])
    assert _valid_of(narrowing.type) == [8, 4]


def test_tensor_slice_folds_constants_without_min_max_nesting():
    """Static intersections fold to a plain ConstInt, not a min/max tree."""
    tensor_var = _partial_tensor_var([64, 64], [40, 64])

    call = ir.op.tensor.slice(tensor_var, [32, 64], [16, 0], valid_shape=[32, 64])

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    view = result_type.tensor_view
    assert view is not None
    # clamp(40 - 16, 0, 32) = 24, intersected with the request 32 -> 24.
    assert isinstance(view.valid_shape[0], ir.ConstInt)
    assert view.valid_shape[0].value == 24


def test_tensor_slice_symbolic_offset_keeps_the_in_bounds_contract():
    """An unprovable in-bounds relation is the caller's contract, not a guess."""
    span = ir.Span.unknown()
    tensor_var = ir.Var("t", ir.TensorType([64, 64], DataType.FP32), span)
    off = ir.Var("i", ir.ScalarType(DataType.INDEX), span)

    call = ir.op.tensor.slice(tensor_var, [16, 64], [off, 0])

    # A non-clamping slice asserts offset + shape <= source, so a fully-valid
    # source yields a fully-valid window and no guard expression is built.
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.tensor_view is None


def test_tensor_slice_symbolic_offset_still_intersects_a_partial_source():
    """A partial source narrows even when the offset is symbolic."""
    span = ir.Span.unknown()
    tensor_var = _partial_tensor_var([64, 64], [40, 64])
    off = ir.Var("i", ir.ScalarType(DataType.INDEX), span)

    call = ir.op.tensor.slice(tensor_var, [16, 64], [off, 0])

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    view = result_type.tensor_view
    assert view is not None
    # Cannot be folded, so the runtime guard survives into the type.
    assert not isinstance(view.valid_shape[0], ir.ConstInt)


def test_tensor_slice_rejects_static_out_of_bounds_window():
    """A non-clamping slice that provably reads past the source is rejected."""
    span = ir.Span.unknown()
    tensor_var = ir.Var("t", ir.TensorType([64, 64], DataType.FP32), span)

    with pytest.raises(ValueError, match="reads past the end of dimension 0"):
        ir.op.tensor.slice(tensor_var, [32, 64], [48, 0])


def test_tensor_slice_padded_window_with_a_declared_valid_shape_is_accepted():
    """A padded fixed-width window is fine when the declared extent really fits.

    PTO codegen emits the view shape already clamped to ``min(shape, parent -
    offset)`` -- the strided-Tensor runtime enforces that bound -- so the window
    never overhangs at runtime. What must fit is the extent actually read, which
    is what ``valid_shape`` names. This is the standard padded-tile idiom.
    """
    span = ir.Span.unknown()
    tensor_var = ir.Var("t", ir.TensorType([96, 64], DataType.FP32), span)

    # A 64-row window at row 64 of a 96-row source, reading the 32 rows that exist.
    call = ir.op.tensor.slice(tensor_var, [64, 64], [64, 0], valid_shape=[32, 64])

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert [d.value for d in result_type.shape if isinstance(d, ir.ConstInt)] == [64, 64]
    assert _valid_of(result_type) == [32, 64]

    # Reading more than exists is still rejected: 64 + 40 > 96.
    with pytest.raises(ValueError, match="reads past the end of dimension 0"):
        ir.op.tensor.slice(tensor_var, [64, 64], [64, 0], valid_shape=[40, 64])


def test_tensor_slice_rejects_negative_offset():
    """A provably negative offset starts outside the source."""
    span = ir.Span.unknown()
    tensor_var = ir.Var("t", ir.TensorType([64, 64], DataType.FP32), span)
    neg = ir.ConstInt(-8, DataType.INDEX, span)

    with pytest.raises(ValueError, match="provably negative"):
        ir.op.tensor.slice(tensor_var, [16, 64], [neg, 0])


def test_tensor_slice_rejects_valid_shape_rank_mismatch():
    """valid_shape must have one extent per window dimension."""
    span = ir.Span.unknown()
    tensor_var = ir.Var("t", ir.TensorType([64, 64], DataType.FP32), span)

    with pytest.raises(ValueError, match="same rank"):
        ir.op.tensor.slice(tensor_var, [16, 64], [0, 0], valid_shape=[16])


def test_tensor_slice_clamp_narrows_at_the_row_edge():
    """clamp=True sanctions a ragged window and cuts validity to the source."""
    span = ir.Span.unknown()
    tensor_var = ir.Var("t", ir.TensorType([96, 64], DataType.FP32), span)

    call = ir.op.tensor.slice(tensor_var, [64, 64], [64, 0], clamp=True)

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    # clamp(96 - 64, 0, 64) = 32 real rows behind a 64-row window.
    assert [d.value for d in result_type.shape if isinstance(d, ir.ConstInt)] == [64, 64]
    assert _valid_of(result_type) == [32, 64]


def test_tensor_slice_clamp_narrows_at_the_col_edge():
    """The clamp applies per dimension, so the column edge behaves the same."""
    span = ir.Span.unknown()
    tensor_var = ir.Var("t", ir.TensorType([64, 40], DataType.FP32), span)

    call = ir.op.tensor.slice(tensor_var, [64, 32], [0, 16], clamp=True)

    # clamp(40 - 16, 0, 32) = 24 real columns behind a 32-column window.
    assert _valid_of(call.type) == [64, 24]


def test_tensor_slice_clamp_is_a_no_op_for_an_in_bounds_window():
    """Clamping an in-bounds window changes nothing."""
    span = ir.Span.unknown()
    tensor_var = ir.Var("t", ir.TensorType([64, 64], DataType.FP32), span)

    call = ir.op.tensor.slice(tensor_var, [16, 32], [8, 0], clamp=True)

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.tensor_view is None


def test_tensor_slice_drop_dims_allowed_when_axis_stays_fully_valid():
    """A unit axis that survives the intersection intact can still be dropped."""
    span = ir.Span.unknown()
    tensor_var = ir.Var("t", ir.TensorType([64, 64], DataType.FP32), span)
    row = ir.Var("r", ir.ScalarType(DataType.INDEX), span)

    # The canonical scalar-index read x[r, :]: a unit window on axis 0, erased.
    call = ir.op.tensor.slice(tensor_var, [1, 64], [row, 0], drop_dims=[0])

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert [d.value for d in result_type.shape if isinstance(d, ir.ConstInt)] == [64]
    assert result_type.tensor_view is None


def test_tensor_slice_drop_dims_rejected_when_axis_is_not_provably_valid():
    """Rank reduction erases an axis, so the axis must have nothing left to say."""
    # Only 8 real rows, and the clamped window starts at row 8 -> zero valid rows.
    tensor_var = _partial_tensor_var([64, 64], [8, 64])

    with pytest.raises(ValueError, match="not provably 1"):
        ir.op.tensor.slice(tensor_var, [1, 64], [16, 0], drop_dims=[0])


def test_tensor_slice_inherits_source_pad_mode():
    """A read view over padded bytes keeps saying they are padded."""
    tensor_var = _partial_tensor_var([64, 64], [40, 64], pad=ir.PadValue.zero)

    call = ir.op.tensor.slice(tensor_var, [32, 64], [0, 0])

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    view = result_type.tensor_view
    assert view is not None
    assert view.pad == ir.PadValue.zero


def test_tensor_slice_explicit_pad_value_overrides_the_source():
    """An explicit pad_value still wins over the inherited one."""
    tensor_var = _partial_tensor_var([64, 64], [40, 64], pad=ir.PadValue.zero)

    call = tensor.slice(tensor_var, [32, 64], [0, 0], valid_shape=[16, 64], pad_value=ir.PadValue.min)

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    view = result_type.tensor_view
    assert view is not None
    assert view.pad == ir.PadValue.min


def test_tensor_slice_lower_rank_window_keeps_its_valid_shape():
    """A 2D window over a 3D parent is a reinterpreting view, not a rectangle.

    Its dim correspondence is materialized as strides by OptimizeOrchTensors, so
    intersecting it here would target the wrong axes; it keeps what it was given.
    """
    span = ir.Span.unknown()
    tensor_var = ir.Var("t", ir.TensorType([4, 128, 5120], DataType.FP32), span)

    call = ir.op.tensor.slice(tensor_var, [16, 64], [0, 0, 0])

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert [d.value for d in result_type.shape if isinstance(d, ir.ConstInt)] == [16, 64]
    assert result_type.tensor_view is None


def test_tensor_slice_clamped_window_print_parse_roundtrip():
    """A clamped ragged slice survives python_print -> pl.parse -> python_print."""
    src = (
        "import pypto.language as pl\n\n"
        "@pl.program\n"
        "class P:\n"
        "    @pl.function\n"
        "    def main(self, x: pl.Tensor[[96, 64], pl.FP32]) -> pl.Tensor[[64, 64], pl.FP32]:\n"
        "        y: pl.Tensor[[64, 64], pl.FP32] = "
        "pl.tensor.slice(x, [64, 64], [64, 0], clamp=True)\n"
        "        return y\n"
    )
    prog = pl.parse(src)
    reparsed = pl.parse(ir.python_print(prog))
    ir.assert_structural_equal(reparsed, prog)


def test_tensor_fillpad_clears_valid_shape():
    """Test tensor.fillpad materializes a full-valid tensor view."""
    span = ir.Span.unknown()
    dim8 = ir.ConstInt(8, DataType.INT32, span)
    dim16 = ir.ConstInt(16, DataType.INT32, span)
    tensor_view = ir.TensorView(
        stride=[],
        layout=ir.TensorLayout.ND,
        valid_shape=[dim8, ir.ConstInt(4, DataType.INT32, span)],
    )
    tensor_type = ir.TensorType([dim8, dim16], DataType.FP32, None, tensor_view)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.fillpad(tensor_var, pad_value=ir.PadValue.min)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.fillpad").name
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32
    assert result_type.tensor_view is None


def test_tensor_fillpad_expand():
    """tensor.fillpad_expand grows the tensor and marks it fully valid."""
    span = ir.Span.unknown()
    dim48 = ir.ConstInt(48, DataType.INT32, span)
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    tensor_view = ir.TensorView(
        stride=[],
        layout=ir.TensorLayout.ND,
        valid_shape=[ir.ConstInt(40, DataType.INT32, span), ir.ConstInt(50, DataType.INT32, span)],
    )
    tensor_type = ir.TensorType([dim48, dim64], DataType.FP32, None, tensor_view)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.fillpad_expand(tensor_var, [64, 128], pad_value=ir.PadValue.zero)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.fillpad_expand").name
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32
    # Output physical shape is the requested (larger) shape, fully valid.
    rows, cols = result_type.shape[0], result_type.shape[1]
    assert isinstance(rows, ir.ConstInt)
    assert isinstance(cols, ir.ConstInt)
    assert rows.value == 64
    assert cols.value == 128
    assert result_type.tensor_view is not None
    assert result_type.tensor_view.pad == ir.PadValue.zero
    assert list(result_type.tensor_view.valid_shape) == []


def test_tensor_fillpad_expand_shrink_raises():
    """tensor.fillpad_expand rejects a destination smaller than the source."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim64], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)

    with pytest.raises(ValueError, match="must be >= source dimension"):
        ir.op.tensor.fillpad_expand(tensor_var, [32, 64], pad_value=ir.PadValue.zero)


def test_tensor_set_validshape():
    """Test tensor.set_validshape sets valid-shape metadata on a 2D tensor."""
    span = ir.Span.unknown()
    dim32 = ir.ConstInt(32, DataType.INT32, span)
    tensor_type = ir.TensorType([dim32, dim32], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.set_validshape(tensor_var, 16, 24)

    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_SET_VALIDSHAPE
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32
    assert result_type.tensor_view is not None
    assert len(result_type.tensor_view.valid_shape) == 2


def test_tensor_set_validshape_dynamic():
    """Test tensor.set_validshape with dynamic scalar arguments."""
    span = ir.Span.unknown()
    dim32 = ir.ConstInt(32, DataType.INT32, span)
    tensor_type = ir.TensorType([dim32, dim32], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)
    vr = ir.Var("vr", ir.ScalarType(DataType.INDEX), span)
    vc = ir.Var("vc", ir.ScalarType(DataType.INDEX), span)

    call = ir.op.tensor.set_validshape(tensor_var, vr, vc)

    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_SET_VALIDSHAPE
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.tensor_view is not None
    assert len(result_type.tensor_view.valid_shape) == 2


def test_tensor_set_validshape_rejects_negative():
    """Test tensor.set_validshape rejects negative constant bounds."""
    span = ir.Span.unknown()
    dim32 = ir.ConstInt(32, DataType.INT32, span)
    tensor_type = ir.TensorType([dim32, dim32], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)

    with pytest.raises(ValueError, match="must be >= 0"):
        ir.op.tensor.set_validshape(tensor_var, -1, 16)


def test_tensor_set_validshape_rejects_exceeding_bound():
    """Test tensor.set_validshape rejects bounds exceeding physical shape."""
    span = ir.Span.unknown()
    dim32 = ir.ConstInt(32, DataType.INT32, span)
    tensor_type = ir.TensorType([dim32, dim32], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)

    with pytest.raises(ValueError, match="exceeds tensor bound"):
        ir.op.tensor.set_validshape(tensor_var, 16, 64)


def test_tensor_set_validshape_preserves_existing_view():
    """Test tensor.set_validshape preserves existing TensorView stride and layout."""
    span = ir.Span.unknown()
    dim32 = ir.ConstInt(32, DataType.INT32, span)
    existing_view = ir.TensorView(
        stride=[ir.ConstInt(64, DataType.INT32, span), ir.ConstInt(1, DataType.INT32, span)],
        layout=ir.TensorLayout.ND,
        valid_shape=[dim32, dim32],
    )
    tensor_type = ir.TensorType([dim32, dim32], DataType.FP32, None, existing_view)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.set_validshape(tensor_var, 16, 24)

    assert isinstance(call, ir.Call)
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.tensor_view is not None
    assert result_type.tensor_view.layout == ir.TensorLayout.ND
    assert len(result_type.tensor_view.stride) == 2
    stride_0 = result_type.tensor_view.stride[0]
    stride_1 = result_type.tensor_view.stride[1]
    assert isinstance(stride_0, ir.ConstInt)
    assert isinstance(stride_1, ir.ConstInt)
    assert stride_0.value == 64
    assert stride_1.value == 1
    assert len(result_type.tensor_view.valid_shape) == 2


def test_pl_tensor_view_wrapper():
    """pl.tensor.view wraps the IR builder and returns a Tensor."""
    src = pl.create_tensor([8, 4], pl.FP32)
    result = pl.tensor.view(src, layout=ir.TensorLayout.DN)

    assert isinstance(result, pl.Tensor)
    call = result.unwrap()
    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.view").name

    # ND [8, 4] -> DN flips the trailing pair to [4, 8] (RFC #1300 §4.2).
    out_type = call.type
    assert isinstance(out_type, ir.TensorType)
    dims = []
    for dim in out_type.shape:
        assert isinstance(dim, ir.ConstInt)
        dims.append(dim.value)
    assert dims == [4, 8]


def test_pl_tensor_view_in_all():
    """view is reachable as a static attribute of the pl.tensor namespace."""
    assert "view" in pl.tensor.__all__
    assert hasattr(pl.tensor, "view")


def test_tensor_reshape_with_valid_shape():
    """Test tensor.reshape with valid_shape parameter."""
    span = ir.Span.unknown()
    dim4 = ir.ConstInt(4, DataType.INT32, span)
    dim8 = ir.ConstInt(8, DataType.INT32, span)
    tensor_type = ir.TensorType([dim4, dim8], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.reshape(tensor_var, [32], valid_shape=[16])

    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_RESHAPE
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32
    assert len(call.args) == 3
    assert result_type.tensor_view is not None
    assert len(result_type.tensor_view.valid_shape) == 1


# ---- valid_shape mapping through reshape ---------------------------------------------------
#
# A reshape is a zero-copy view, so it cannot invent data: the result's valid region is the
# source's, expressed in the target shape. `valid_shape` can only describe an origin-anchored
# box, so a region the target shape cannot spell is rejected rather than rounded up to fully
# valid. `tile.reshape` is held to the same rule — see test_tile_ops.py.


def test_tensor_reshape_fully_valid_input_yields_no_explicit_view():
    """A fully valid source stays fully valid, canonicalized to no view at all."""
    span = ir.Span.unknown()
    tensor_var = ir.Var("t", ir.TensorType([8, 16], DataType.FP32), span)

    result_type = ir.op.tensor.reshape(tensor_var, [16, 8]).type

    assert isinstance(result_type, ir.TensorType)
    assert result_type.tensor_view is None


def test_tensor_reshape_maps_row_prefix_to_target_rectangle():
    """Valid rows are a contiguous flat prefix: 5*16 = 80 cells = 10 rows of 8."""
    result_type = ir.op.tensor.reshape(_partial_tensor_var([8, 16], [5, 16]), [16, 8]).type

    assert _valid_of(result_type) == [10, 8]


def test_tensor_reshape_maps_prefix_through_flatten():
    """Flattening keeps the prefix as a single extent."""
    result_type = ir.op.tensor.reshape(_partial_tensor_var([8, 16], [5, 16]), [128]).type

    assert _valid_of(result_type) == [80]


def test_tensor_reshape_drops_full_unit_axis_exactly():
    """Erasing a provably full unit axis is a coordinate-only rank change.

    Rows stay rows and columns stay columns, so an arbitrary rectangle survives —
    including a column-partial region, which is not a contiguous flat prefix.
    """

    def dropped(valid):
        return _valid_of(ir.op.tensor.reshape(_partial_tensor_var([1, 8, 16], valid), [8, 16]).type)

    assert dropped([1, 5, 16]) == [5, 16]  # also reachable as a flat prefix
    assert dropped([1, 8, 5]) == [8, 5]  # column-partial — unit-axis rule only
    assert dropped([1, 5, 5]) == [5, 5]  # partial on both axes — unit-axis rule only


def test_tensor_reshape_lifts_unit_axis_exactly():
    """The inverse rank change — inserting a unit axis — is equally exact."""
    result_type = ir.op.tensor.reshape(_partial_tensor_var([8, 16], [8, 5]), [1, 8, 16]).type

    assert _valid_of(result_type) == [1, 8, 5]


def test_tensor_reshape_empty_region_stays_empty():
    """The empty set has an exact representation in every target shape."""
    result_type = ir.op.tensor.reshape(_partial_tensor_var([8, 16], [0, 16]), [16, 8]).type

    assert _valid_of(result_type) == [0, 0]


def test_tensor_reshape_preserves_symbolic_row_prefix():
    """A dynamic row count survives onto a target axis whose step is the trailing volume.

    The target is repartitioned ([8, 16] -> [8, 4, 4]) so the unit-axis rule cannot
    apply — 16 != 4 and neither axis is a unit — which pins the dynamic-prefix
    branch specifically. An identity reshape would be answered by the unit-axis
    rule first and prove nothing about this one.
    """
    span = ir.Span.unknown()
    vrow = ir.Var("vrow", ir.ScalarType(DataType.INDEX), span)
    view = ir.TensorView([], ir.TensorLayout.ND, valid_shape=[vrow, ir.ConstInt(16, DataType.INDEX, span)])
    tensor_var = ir.Var("t", ir.TensorType([8, 16], DataType.FP32, None, view), span)

    result_type = ir.op.tensor.reshape(tensor_var, [8, 4, 4]).type

    assert isinstance(result_type, ir.TensorType)
    assert result_type.tensor_view is not None
    valid = result_type.tensor_view.valid_shape
    assert valid[0] == vrow  # the dynamic prefix carries over unchanged
    assert _const_int_values(valid[1:]) == [4, 4]


def test_tensor_reshape_rejects_symbolic_prefix_without_a_target_axis():
    """No target axis preserves the trailing volume, so the dynamic prefix is rejected."""
    span = ir.Span.unknown()
    vrow = ir.Var("vrow", ir.ScalarType(DataType.INDEX), span)
    view = ir.TensorView([], ir.TensorLayout.ND, valid_shape=[vrow, ir.ConstInt(16, DataType.INDEX, span)])
    tensor_var = ir.Var("t", ir.TensorType([8, 16], DataType.FP32, None, view), span)

    with pytest.raises(ValueError, match="has the matching row size"):
        ir.op.tensor.reshape(tensor_var, [32, 4])


def test_tensor_reshape_carries_pad_alongside_the_mapped_region():
    """Padding describes the invalid cells, so it travels with the region it describes.

    A view of the same buffer keeps its fill convention; dropping it would leave
    downstream unable to tell zero-filled padding from unknown bytes.
    """
    src = _partial_tensor_var([8, 16], [5, 16], pad=ir.PadValue.zero)

    result_type = ir.op.tensor.reshape(src, [16, 8]).type

    assert isinstance(result_type, ir.TensorType)
    assert result_type.tensor_view is not None
    assert result_type.tensor_view.pad == ir.PadValue.zero
    assert _valid_of(result_type) == [10, 8]


def test_tensor_reshape_maps_a_region_that_is_not_a_flat_prefix():
    """Tensor reshape shares the rule: [2, 2, 2] valid [2, 1, 2] is [2, 4] valid [2, 2].

    Both denote flat cells {0, 1, 4, 5}, so the region survives the repartition
    even though it never was a prefix of the buffer.
    """
    result_type = ir.op.tensor.reshape(_partial_tensor_var([2, 2, 2], [2, 1, 2]), [2, 4]).type

    assert _valid_of(result_type) == [2, 2]


def test_tensor_reshape_rejects_a_non_prefix_region_the_target_cannot_cut():
    """{0, 1, 4, 5} needs a dimension boundary every 4 elements, and [8] has none."""
    with pytest.raises(ValueError, match="real data is scattered across the buffer"):
        ir.op.tensor.reshape(_partial_tensor_var([2, 2, 2], [2, 1, 2]), [8])


def test_tensor_reshape_rejects_region_that_is_not_a_flat_prefix():
    """Valid columns leave gaps between real rows, so no target rectangle spans them."""
    with pytest.raises(ValueError, match="real data is scattered across the buffer"):
        ir.op.tensor.reshape(_partial_tensor_var([8, 16], [8, 5]), [16, 8])


def test_tensor_reshape_rejects_prefix_without_a_target_rectangle():
    """80 cells is not a whole number of 32-wide rows, so [4, 32] cannot spell it."""
    with pytest.raises(ValueError, match="do not fill a whole number of rows"):
        ir.op.tensor.reshape(_partial_tensor_var([8, 16], [5, 16]), [4, 32])


def test_tensor_reshape_explicit_valid_shape_may_narrow_the_mapped_region():
    """The 3rd argument narrows what the source supplies."""
    call = ir.op.tensor.reshape(_partial_tensor_var([8, 16], [5, 16]), [16, 8], valid_shape=[4, 8])

    assert len(call.args) == 3
    assert _valid_of(call.type) == [4, 8]


def test_tensor_reshape_explicit_valid_shape_may_not_widen_the_mapped_region():
    """The 3rd argument cannot claim data the source does not have."""
    with pytest.raises(ValueError, match="not provably within the source-derived extent"):
        ir.op.tensor.reshape(_partial_tensor_var([8, 16], [5, 16]), [16, 8], valid_shape=[12, 8])


def test_tensor_reshape_explicit_valid_shape_rejects_a_negative_extent():
    """An upper bound alone would admit a negative extent: -1 <= 5 proves true."""
    with pytest.raises(ValueError, match="must be provably >= 0"):
        ir.op.tensor.reshape(_partial_tensor_var([8, 16], [5, 16]), [16, 8], valid_shape=[-1, 8])


def test_tensor_reshape_explicit_valid_shape_allows_a_zero_extent():
    """Zero is how an empty region is spelled, so it must survive the bound check."""
    call = ir.op.tensor.reshape(_partial_tensor_var([8, 16], [5, 16]), [16, 8], valid_shape=[0, 8])

    assert _valid_of(call.type) == [0, 8]


def test_tensor_reshape_rejects_a_partial_source_with_reordered_strides():
    """An ND layout does not by itself mean the elements are stored row-major.

    ``tensor.transpose`` of a non-trailing axis pair keeps the ND layout while
    permuting the strides ([2, 4, 8] -> [4, 2, 8] with stride [8, 32, 1]), so the
    flat-prefix mapping would walk the wrong offsets and could widen the region.
    """
    span = ir.Span.unknown()
    view = ir.TensorView([8, 32, 1], ir.TensorLayout.ND, valid_shape=[2, 2, 8])
    strided = ir.Var("t", ir.TensorType([4, 2, 8], DataType.FP32, None, view), span)

    with pytest.raises(ValueError, match="not stored row-major"):
        ir.op.tensor.reshape(strided, [8, 8])


def test_tensor_transpose_with_valid_shape():
    """Test tensor.transpose with valid_shape parameter."""
    span = ir.Span.unknown()
    dim8 = ir.ConstInt(8, DataType.INT32, span)
    dim16 = ir.ConstInt(16, DataType.INT32, span)
    tensor_type = ir.TensorType([dim8, dim16], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.transpose(tensor_var, 0, 1, valid_shape=[16, 8])

    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_TRANSPOSE
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32
    assert len(call.args) == 4
    assert result_type.tensor_view is not None
    assert len(result_type.tensor_view.valid_shape) == 0


class TestTensorScalarMemoryOps:
    """Test suite for tensor-level scalar memory operations (tensor.read / tensor.write)."""

    def test_read_write_exported(self):
        """Test tensor.read and tensor.write are exported from tensor_ops."""
        assert hasattr(tensor, "read")
        assert hasattr(tensor, "write")

    def test_read_return_type(self):
        """Test tensor.read returns a Call with ScalarType matching tensor dtype."""
        span = ir.Span.unknown()
        dim = ir.ConstInt(64, DataType.INT32, span)
        tensor_type = ir.TensorType([dim], DataType.FP32)
        tensor_var = ir.Var("t", tensor_type, span)
        idx = ir.ConstInt(0, DataType.INT64, span)

        call = tensor.read(tensor_var, [idx])

        assert isinstance(call, ir.Call)
        assert call.op.name == _OP_TENSOR_READ
        assert isinstance(call.type, ir.ScalarType)
        assert call.type.dtype == DataType.FP32

    def test_read_2d(self):
        """Test tensor.read with 2D indices."""
        span = ir.Span.unknown()
        d0 = ir.ConstInt(4, DataType.INT32, span)
        d1 = ir.ConstInt(8, DataType.INT32, span)
        tensor_type = ir.TensorType([d0, d1], DataType.FP32)
        tensor_var = ir.Var("t", tensor_type, span)
        i = ir.ConstInt(1, DataType.INT64, span)
        j = ir.ConstInt(3, DataType.INT64, span)

        call = tensor.read(tensor_var, [i, j])

        assert call.op.name == _OP_TENSOR_READ
        assert isinstance(call.type, ir.ScalarType)
        assert call.type.dtype == DataType.FP32

    def test_write_basic(self):
        """Test tensor.write returns a Call with correct op name."""
        span = ir.Span.unknown()
        dim = ir.ConstInt(64, DataType.INT32, span)
        tensor_type = ir.TensorType([dim], DataType.FP32)
        tensor_var = ir.Var("t", tensor_type, span)
        value = ir.Var("v", ir.ScalarType(DataType.FP32), span)
        idx = ir.ConstInt(0, DataType.INT64, span)

        call = tensor.write(tensor_var, [idx], value)

        assert isinstance(call, ir.Call)
        assert call.op.name == _OP_TENSOR_WRITE

    def test_write_2d(self):
        """Test tensor.write with 2D indices."""
        span = ir.Span.unknown()
        d0 = ir.ConstInt(4, DataType.INT32, span)
        d1 = ir.ConstInt(8, DataType.INT32, span)
        tensor_type = ir.TensorType([d0, d1], DataType.FP32)
        tensor_var = ir.Var("t", tensor_type, span)
        value = ir.Var("v", ir.ScalarType(DataType.FP32), span)
        i = ir.ConstInt(1, DataType.INT64, span)
        j = ir.ConstInt(3, DataType.INT64, span)

        call = tensor.write(tensor_var, [i, j], value)

        assert call.op.name == _OP_TENSOR_WRITE

    def test_read_type_mismatch(self):
        """Test tensor.read with wrong argument types raises error."""
        span = ir.Span.unknown()
        # First arg must be TensorType, not TileType
        tile_type = ir.TileType([32, 32], DataType.FP32)
        tile_var = ir.Var("tile", tile_type, span)
        idx = ir.ConstInt(0, DataType.INT64, span)

        with pytest.raises(ValueError, match="TensorType"):
            tensor.read(tile_var, [idx])


# =============================================================================
# Tensor row_min tests
# =============================================================================


@pytest.mark.parametrize("dtype", [DataType.INT16, DataType.INT32, DataType.FP16, DataType.FP32])
def test_tensor_row_min(dtype):
    """tensor.row_min accepts every dtype in the PTO TROWMIN contract."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], dtype)
    tensor_var = ir.Var("t", tensor_type, span)

    call = ir.op.tensor.row_min(tensor_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.row_min").name
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == dtype
    assert len(result_type.shape) == 2


@pytest.mark.parametrize("dtype", [DataType.INT8, DataType.BF16])
def test_tensor_row_min_rejects_unsupported_dtype(dtype):
    """tensor.row_min rejects dtypes that cannot lower to PTO TROWMIN."""
    span = ir.Span.unknown()
    tensor_var = ir.Var("t", ir.TensorType([64, 128], dtype), span)

    with pytest.raises(ValueError, match=r"requires input dtype in \{INT16, INT32, FP16, FP32\}"):
        ir.op.tensor.row_min(tensor_var)


# =============================================================================
# Tensor row_expand tests
# =============================================================================


def test_tensor_row_expand():
    """Test tensor.row_expand operation."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    dim1 = ir.ConstInt(1, DataType.INT32, span)
    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    row_type = ir.TensorType([dim64, dim1], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)
    row_var = ir.Var("rv", row_type, span)

    call = ir.op.tensor.row_expand(tensor_var, row_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.row_expand").name
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP16
    assert len(result_type.shape) == 2


# =============================================================================
# Tensor row_expand_add tests
# =============================================================================


def test_tensor_row_expand_add_rejects_mixed_dtypes():
    """PTOAS requires src0, src1, and dst to have one exact dtype."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    dim1 = ir.ConstInt(1, DataType.INT32, span)

    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    row_type = ir.TensorType([dim64, dim1], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)
    row_var = ir.Var("rv", row_type, span)

    with pytest.raises(ValueError, match=r"src0 and src1 to have the same dtype"):
        ir.op.tensor.row_expand_add(tensor_var, row_var)


@pytest.mark.parametrize(
    "dtype",
    [DataType.INT8, DataType.INT16, DataType.INT32, DataType.FP16, DataType.FP32],
)
def test_tensor_row_expand_add_accepts_ptoas_dtype_union(dtype):
    """The tensor contract exposes the union of supported PTOAS architectures."""
    span = ir.Span.unknown()
    tensor_var = ir.Var("t", ir.TensorType([64, 128], dtype), span)
    row_var = ir.Var("rv", ir.TensorType([64, 1], dtype), span)

    call = tensor.row_expand_add(tensor_var, row_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.row_expand_add").name
    assert isinstance(call.type, ir.TensorType)
    assert call.type.dtype == dtype
    assert [dim.value for dim in call.type.shape if isinstance(dim, ir.ConstInt)] == [64, 128]


def test_tensor_row_expand_add_rejects_unsupported_dtype():
    """BF16 is outside the current pto.trowexpandadd dtype union."""
    span = ir.Span.unknown()
    tensor_var = ir.Var("t", ir.TensorType([64, 128], DataType.BF16), span)
    row_var = ir.Var("rv", ir.TensorType([64, 1], DataType.BF16), span)

    with pytest.raises(ValueError, match=r"INT8, INT16, INT32, FP16, FP32"):
        tensor.row_expand_add(tensor_var, row_var)


def test_tensor_row_expand_add_wrong_type():
    """Test tensor.row_expand_add rejects non-TensorType inputs."""
    span = ir.Span.unknown()
    tile_type = ir.TileType([64, 128], DataType.FP16)
    tile_var = ir.Var("t", tile_type, span)

    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim1 = ir.ConstInt(1, DataType.INT32, span)
    row_type = ir.TensorType([dim64, dim1], DataType.FP16)
    row_var = ir.Var("rv", row_type, span)

    with pytest.raises(ValueError, match="TensorType"):
        ir.op.tensor.row_expand_add(tile_var, row_var)


# =============================================================================
# Tensor row_expand_sub tests
# =============================================================================


def test_tensor_row_expand_sub():
    """Test tensor.row_expand_sub operation."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    dim1 = ir.ConstInt(1, DataType.INT32, span)

    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    row_type = ir.TensorType([dim64, dim1], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)
    row_var = ir.Var("rv", row_type, span)

    call = ir.op.tensor.row_expand_sub(tensor_var, row_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.row_expand_sub").name
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP16
    assert len(result_type.shape) == 2


def test_tensor_row_expand_sub_dtype_promotion():
    """Test tensor.row_expand_sub promotes data types."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    dim1 = ir.ConstInt(1, DataType.INT32, span)

    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    row_type = ir.TensorType([dim64, dim1], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)
    row_var = ir.Var("rv", row_type, span)

    call = ir.op.tensor.row_expand_sub(tensor_var, row_var)

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32


def test_tensor_row_expand_sub_wrong_type():
    """Test tensor.row_expand_sub rejects non-TensorType inputs."""
    span = ir.Span.unknown()
    tile_type = ir.TileType([64, 128], DataType.FP16)
    tile_var = ir.Var("t", tile_type, span)

    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim1 = ir.ConstInt(1, DataType.INT32, span)
    row_type = ir.TensorType([dim64, dim1], DataType.FP16)
    row_var = ir.Var("rv", row_type, span)

    with pytest.raises(ValueError, match="TensorType"):
        ir.op.tensor.row_expand_sub(tile_var, row_var)


# =============================================================================
# Tensor col_expand tests
# =============================================================================


def test_tensor_col_expand():
    """Test tensor.col_expand operation."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    dim1 = ir.ConstInt(1, DataType.INT32, span)

    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    col_type = ir.TensorType([dim1, dim128], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)
    col_var = ir.Var("cv", col_type, span)

    call = ir.op.tensor.col_expand(tensor_var, col_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.col_expand").name
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP16
    assert len(result_type.shape) == 2


def test_tensor_col_expand_dtype_promotion():
    """Test tensor.col_expand promotes data types."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    dim1 = ir.ConstInt(1, DataType.INT32, span)

    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    col_type = ir.TensorType([dim1, dim128], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)
    col_var = ir.Var("cv", col_type, span)

    call = ir.op.tensor.col_expand(tensor_var, col_var)

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32


def test_tensor_col_expand_wrong_type():
    """Test tensor.col_expand rejects non-TensorType inputs."""
    span = ir.Span.unknown()
    tile_type = ir.TileType([64, 128], DataType.FP16)
    tile_var = ir.Var("t", tile_type, span)

    dim1 = ir.ConstInt(1, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    col_type = ir.TensorType([dim1, dim128], DataType.FP16)
    col_var = ir.Var("cv", col_type, span)

    with pytest.raises(ValueError, match="TensorType"):
        ir.op.tensor.col_expand(tile_var, col_var)


# =============================================================================
# Tensor col_expand_div tests
# =============================================================================


def test_tensor_col_expand_div():
    """Test tensor.col_expand_div operation."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    dim1 = ir.ConstInt(1, DataType.INT32, span)

    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    col_type = ir.TensorType([dim1, dim128], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)
    col_var = ir.Var("cv", col_type, span)

    call = ir.op.tensor.col_expand_div(tensor_var, col_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.col_expand_div").name
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP16
    assert len(result_type.shape) == 2


def test_tensor_col_expand_div_dtype_promotion():
    """Test tensor.col_expand_div promotes data types."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    dim1 = ir.ConstInt(1, DataType.INT32, span)

    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    col_type = ir.TensorType([dim1, dim128], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)
    col_var = ir.Var("cv", col_type, span)

    call = ir.op.tensor.col_expand_div(tensor_var, col_var)

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32


# =============================================================================
# Tensor col_expand_sub tests
# =============================================================================


def test_tensor_col_expand_sub():
    """Test tensor.col_expand_sub operation."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    dim1 = ir.ConstInt(1, DataType.INT32, span)

    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    col_type = ir.TensorType([dim1, dim128], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)
    col_var = ir.Var("cv", col_type, span)

    call = ir.op.tensor.col_expand_sub(tensor_var, col_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.col_expand_sub").name
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP16
    assert len(result_type.shape) == 2


def test_tensor_col_expand_sub_dtype_promotion():
    """Test tensor.col_expand_sub promotes data types."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    dim1 = ir.ConstInt(1, DataType.INT32, span)

    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    col_type = ir.TensorType([dim1, dim128], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)
    col_var = ir.Var("cv", col_type, span)

    call = ir.op.tensor.col_expand_sub(tensor_var, col_var)

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32


# =============================================================================
# Tensor col_expand_add tests
# =============================================================================


def test_tensor_col_expand_add():
    """Test tensor.col_expand_add operation."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    dim1 = ir.ConstInt(1, DataType.INT32, span)

    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    col_type = ir.TensorType([dim1, dim128], DataType.FP16)
    tensor_var = ir.Var("t", tensor_type, span)
    col_var = ir.Var("cv", col_type, span)

    call = ir.op.tensor.col_expand_add(tensor_var, col_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.col_expand_add").name
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP16
    assert len(result_type.shape) == 2


def test_tensor_col_expand_add_dtype_promotion():
    """Test tensor.col_expand_add promotes data types."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    dim1 = ir.ConstInt(1, DataType.INT32, span)

    tensor_type = ir.TensorType([dim64, dim128], DataType.FP16)
    col_type = ir.TensorType([dim1, dim128], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)
    col_var = ir.Var("cv", col_type, span)

    call = ir.op.tensor.col_expand_add(tensor_var, col_var)

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32


def test_tensor_col_expand_add_wrong_type():
    """Test tensor.col_expand_add rejects non-TensorType inputs."""
    span = ir.Span.unknown()
    tile_type = ir.TileType([64, 128], DataType.FP16)
    tile_var = ir.Var("t", tile_type, span)

    dim1 = ir.ConstInt(1, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)
    col_type = ir.TensorType([dim1, dim128], DataType.FP16)
    col_var = ir.Var("cv", col_type, span)

    with pytest.raises(ValueError, match="TensorType"):
        ir.op.tensor.col_expand_add(tile_var, col_var)


# =============================================================================
# Tensor expands tests
# =============================================================================


def test_tensor_expands():
    """Test tensor.expands operation."""
    span = ir.Span.unknown()
    dim64 = ir.ConstInt(64, DataType.INT32, span)
    dim128 = ir.ConstInt(128, DataType.INT32, span)

    tensor_type = ir.TensorType([dim64, dim128], DataType.FP32)
    tensor_var = ir.Var("t", tensor_type, span)
    scalar_type = ir.ScalarType(DataType.FP32)
    scalar_var = ir.Var("s", scalar_type, span)

    call = ir.op.tensor.expands(tensor_var, scalar_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.expands").name
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32
    assert len(result_type.shape) == 2


# =============================================================================
# Tensor expand_clone tests
# =============================================================================


def test_tensor_expand_clone_dim0():
    """Test tensor.expand_clone broadcasts dim0."""
    span = ir.Span.unknown()

    dim1 = ir.ConstInt(1, DataType.INT32, span)
    dim2 = ir.ConstInt(2, DataType.INT32, span)
    dim4 = ir.ConstInt(4, DataType.INT32, span)
    dim8 = ir.ConstInt(8, DataType.INT32, span)

    input_type = ir.TensorType([dim1, dim4, dim8], DataType.FP32)
    target_type = ir.TensorType([dim2, dim4, dim8], DataType.FP32)
    input_var = ir.Var("src", input_type, span)
    target_var = ir.Var("dst", target_type, span)

    call = ir.op.tensor.expand_clone(input_var, target_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_EXPAND_CLONE
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32
    assert len(result_type.shape) == 3
    for dim, expected in zip(result_type.shape, [2, 4, 8]):
        assert isinstance(dim, ir.ConstInt)
        assert dim.value == expected


def test_tensor_expand_clone_dim1():
    """Test tensor.expand_clone broadcasts dim1."""
    span = ir.Span.unknown()

    dim1 = ir.ConstInt(1, DataType.INT32, span)
    dim4 = ir.ConstInt(4, DataType.INT32, span)
    dim8 = ir.ConstInt(8, DataType.INT32, span)
    dim16 = ir.ConstInt(16, DataType.INT32, span)

    input_type = ir.TensorType([dim4, dim1, dim8], DataType.FP32)
    target_type = ir.TensorType([dim4, dim16, dim8], DataType.FP32)
    input_var = ir.Var("src", input_type, span)
    target_var = ir.Var("dst", target_type, span)

    call = ir.op.tensor.expand_clone(input_var, target_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_EXPAND_CLONE
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32
    assert len(result_type.shape) == 3
    for dim, expected in zip(result_type.shape, [4, 16, 8]):
        assert isinstance(dim, ir.ConstInt)
        assert dim.value == expected


def test_tensor_expand_clone_dim2():
    """Test tensor.expand_clone broadcasts dim2."""
    span = ir.Span.unknown()

    dim1 = ir.ConstInt(1, DataType.INT32, span)
    dim4 = ir.ConstInt(4, DataType.INT32, span)
    dim8 = ir.ConstInt(8, DataType.INT32, span)
    dim16 = ir.ConstInt(16, DataType.INT32, span)

    input_type = ir.TensorType([dim4, dim8, dim1], DataType.FP32)
    target_type = ir.TensorType([dim4, dim8, dim16], DataType.FP32)
    input_var = ir.Var("src", input_type, span)
    target_var = ir.Var("dst", target_type, span)

    call = ir.op.tensor.expand_clone(input_var, target_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_EXPAND_CLONE
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32
    assert len(result_type.shape) == 3
    for dim, expected in zip(result_type.shape, [4, 8, 16]):
        assert isinstance(dim, ir.ConstInt)
        assert dim.value == expected


def test_tensor_concat():
    """Test tensor.concat - column-wise concatenation."""
    span = ir.Span.unknown()
    dim32 = ir.ConstInt(32, DataType.INT32, span)
    dim16 = ir.ConstInt(16, DataType.INT32, span)
    t0_type = ir.TensorType([dim32, dim16], DataType.FP32)
    t1_type = ir.TensorType([dim32, dim16], DataType.FP32)
    t0_var = ir.Var("src0", t0_type, span)
    t1_var = ir.Var("src1", t1_type, span)

    call = tensor.concat(t0_var, t1_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.concat").name
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32
    assert len(result_type.shape) == 2
    assert isinstance(result_type.shape[1], ir.ConstInt)
    assert result_type.shape[1].value == 32


def test_tensor_concat_dtype_mismatch():
    """Test tensor.concat rejects mismatched dtypes."""
    span = ir.Span.unknown()
    dim32 = ir.ConstInt(32, DataType.INT32, span)
    dim16 = ir.ConstInt(16, DataType.INT32, span)
    t0_type = ir.TensorType([dim32, dim16], DataType.FP32)
    t1_type = ir.TensorType([dim32, dim16], DataType.FP16)
    t0_var = ir.Var("src0", t0_type, span)
    t1_var = ir.Var("src1", t1_type, span)

    with pytest.raises(ValueError, match="same dtype"):
        tensor.concat(t0_var, t1_var)


def test_tensor_concat_row_mismatch():
    """Test tensor.concat rejects mismatched row counts."""
    span = ir.Span.unknown()
    dim32 = ir.ConstInt(32, DataType.INT32, span)
    dim16 = ir.ConstInt(16, DataType.INT32, span)
    dim8 = ir.ConstInt(8, DataType.INT32, span)
    t0_type = ir.TensorType([dim32, dim16], DataType.FP32)
    t1_type = ir.TensorType([dim8, dim16], DataType.FP32)
    t0_var = ir.Var("src0", t0_type, span)
    t1_var = ir.Var("src1", t1_type, span)

    with pytest.raises(ValueError, match="row count must match"):
        tensor.concat(t0_var, t1_var)


def test_tensor_scatter_update_2d():
    """Test tensor.scatter_update with 2D input and src."""
    span = ir.Span.unknown()

    rows = ir.ConstInt(16, DataType.INT32, span)
    d = ir.ConstInt(64, DataType.INT32, span)
    b = ir.ConstInt(2, DataType.INT32, span)
    s = ir.ConstInt(4, DataType.INT32, span)
    bs = ir.ConstInt(8, DataType.INT32, span)

    input_type = ir.TensorType([rows, d], DataType.FP16)
    index_type = ir.TensorType([b, s], DataType.INT32)
    src_type = ir.TensorType([bs, d], DataType.FP16)

    input_var = ir.Var("inp", input_type, span)
    index_var = ir.Var("idx", index_type, span)
    src_var = ir.Var("src", src_type, span)

    call = ir.op.tensor.scatter_update(input_var, -2, index_var, src_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_SCATTER_UPDATE
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP16
    assert len(result_type.shape) == 2


def test_tensor_scatter_update_4d():
    """Test tensor.scatter_update with 4D input and src."""
    span = ir.Span.unknown()

    block_num = ir.ConstInt(4, DataType.INT32, span)
    block_size = ir.ConstInt(4, DataType.INT32, span)
    one = ir.ConstInt(1, DataType.INT32, span)
    d = ir.ConstInt(64, DataType.INT32, span)
    b = ir.ConstInt(2, DataType.INT32, span)
    s = ir.ConstInt(4, DataType.INT32, span)

    input_type = ir.TensorType([block_num, block_size, one, d], DataType.BF16)
    index_type = ir.TensorType([b, s], DataType.INT32)
    src_type = ir.TensorType([b, s, one, d], DataType.BF16)

    input_var = ir.Var("kv_cache", input_type, span)
    index_var = ir.Var("block_table", index_type, span)
    src_var = ir.Var("new_kv", src_type, span)

    call = ir.op.tensor.scatter_update(input_var, -2, index_var, src_var)

    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_SCATTER_UPDATE
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.BF16
    assert len(result_type.shape) == 4


def test_tensor_scatter_update_dtype_mismatch():
    """Test tensor.scatter_update rejects mismatched dtypes."""
    span = ir.Span.unknown()

    rows = ir.ConstInt(16, DataType.INT32, span)
    d = ir.ConstInt(64, DataType.INT32, span)
    b = ir.ConstInt(2, DataType.INT32, span)
    s = ir.ConstInt(4, DataType.INT32, span)
    bs = ir.ConstInt(8, DataType.INT32, span)

    input_type = ir.TensorType([rows, d], DataType.FP16)
    index_type = ir.TensorType([b, s], DataType.INT32)
    src_type = ir.TensorType([bs, d], DataType.FP32)  # wrong dtype

    input_var = ir.Var("inp", input_type, span)
    index_var = ir.Var("idx", index_type, span)
    src_var = ir.Var("src", src_type, span)

    with pytest.raises(ValueError, match="src dtype"):
        ir.op.tensor.scatter_update(input_var, -2, index_var, src_var)


def test_tensor_scatter_update_invalid_dim():
    """Test tensor.scatter_update rejects dim values other than -2."""
    span = ir.Span.unknown()

    rows = ir.ConstInt(16, DataType.INT32, span)
    d = ir.ConstInt(64, DataType.INT32, span)
    b = ir.ConstInt(2, DataType.INT32, span)
    s = ir.ConstInt(4, DataType.INT32, span)
    bs = ir.ConstInt(8, DataType.INT32, span)

    input_type = ir.TensorType([rows, d], DataType.FP16)
    index_type = ir.TensorType([b, s], DataType.INT32)
    src_type = ir.TensorType([bs, d], DataType.FP16)

    input_var = ir.Var("inp", input_type, span)
    index_var = ir.Var("idx", index_type, span)
    src_var = ir.Var("src", src_type, span)

    with pytest.raises(ValueError, match="dim=-2"):
        ir.op.tensor.scatter_update(input_var, 0, index_var, src_var)


def _operand_dtype(expr: ir.Expr) -> DataType:
    """Return a constant operand's dtype, narrowing ``Expr`` for the type checker."""
    assert isinstance(expr, (ir.ConstInt, ir.ConstFloat)), f"expected a constant, got {type(expr).__name__}"
    return expr.dtype


def _tensor_result_dtype(call: ir.Call) -> DataType:
    """Return a tensor call's result element dtype, narrowing ``Type``."""
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    return result_type.dtype


class TestTensorScalarOperandDtype:
    """A constant scalar operand of a tensor x scalar op adopts the tensor dtype.

    The tensor path is stricter than the tile path: ``DeduceTensorOpElementwiseScalarType``
    runs the scalar dtype through ``PromoteDataTypes``, so an ``index`` placeholder
    does not just break codegen -- it silently retypes the *result* tensor. The
    wrappers must re-stamp the placeholder to the tensor element dtype, reject
    non-constant ``index`` values, and preserve genuine promotion (int tensor +
    float literal -> float result).
    """

    _TENSOR_SCALAR_WRAPPERS = [
        ("add", tensor.add),
        ("sub", tensor.sub),
        ("mul", tensor.mul),
        ("div", tensor.div),
        ("adds", tensor.adds),
        ("subs", tensor.subs),
        ("muls", tensor.muls),
        ("divs", tensor.divs),
        ("maximum", tensor.maximum),
        ("minimum", tensor.minimum),
        ("cmp", tensor.cmp),
    ]

    @staticmethod
    def _tensor(dtype=DataType.INT32, shape=(64, 64)):
        return ir.Var("x", ir.TensorType(list(shape), dtype), ir.Span.unknown())

    def test_dsl_int_literal_adopts_tensor_dtype(self):
        """`pl.add(x, 5)` yields a scalar operand at the tensor dtype, not index."""
        for dtype in (DataType.INT32, DataType.INT16, DataType.FP16, DataType.FP32):
            call = tensor.add(self._tensor(dtype), 5)
            assert _operand_dtype(call.args[1]) == dtype

    def test_result_tensor_dtype_preserved(self):
        """The tensor-specific severity: an int literal must not retype the result.

        Before the fix, `tensor.adds(x_i32, 5)` had an index scalar that promoted
        the whole result tensor to `index`.
        """
        for dtype in (DataType.INT32, DataType.INT16, DataType.FP16):
            call = tensor.adds(self._tensor(dtype), 5)
            assert _tensor_result_dtype(call) == dtype

    def test_no_index_survives_any_tensor_scalar_op(self):
        """No wrapper leaves an index-typed constant operand."""
        for name, fn in self._TENSOR_SCALAR_WRAPPERS:
            call = fn(self._tensor(DataType.INT32), 5)
            assert _operand_dtype(call.args[1]) != DataType.INDEX, f"{name} left an index operand"

    def test_int_literal_on_float_tensor_is_const_float(self):
        """An int literal on a float tensor becomes a ConstFloat at the tensor dtype."""
        for dtype in (DataType.FP16, DataType.FP32):
            call = tensor.adds(self._tensor(dtype), 5)
            rhs = call.args[1]
            assert isinstance(rhs, ir.ConstFloat)
            assert rhs.dtype == dtype

    def test_float_literal_on_int_tensor_still_promotes(self):
        """A float literal keeps FP32 and promotion still lifts the result to float."""
        call = tensor.muls(self._tensor(DataType.INT32), 2.5)
        rhs = call.args[1]
        assert isinstance(rhs, ir.ConstFloat)
        assert rhs.dtype == DataType.FP32
        assert _tensor_result_dtype(call) == DataType.FP32

    def test_ir_level_restamps_index_const(self):
        """A hand-built ConstInt(INDEX) operand (parser output) is re-stamped."""
        span = ir.Span.unknown()
        call = tensor.adds(self._tensor(DataType.INT16), ir.ConstInt(5, DataType.INDEX, span))
        assert _operand_dtype(call.args[1]) == DataType.INT16
        assert _tensor_result_dtype(call) == DataType.INT16

    def test_explicitly_typed_const_is_not_restamped(self):
        """An explicit pl.const(v, dtype) is a user annotation, left untouched."""
        span = ir.Span.unknown()
        typed = ir.ConstInt(5, DataType.INT32, span)
        call = tensor.adds(self._tensor(DataType.INT16), typed)
        assert _operand_dtype(call.args[1]) == DataType.INT32

    def test_typed_scalar_param_passes_through(self):
        """A typed pl.Scalar operand is not re-stamped."""
        span = ir.Span.unknown()
        k = ir.Var("k", ir.ScalarType(DataType.INT32), span)
        call = tensor.adds(self._tensor(DataType.INT16), k)
        assert call.args[1] is k

    def test_tensor_rhs_untouched(self):
        """A tensor rhs dispatches to the tensor-tensor op, operand unchanged."""
        span = ir.Span.unknown()
        lhs = ir.Var("a", ir.TensorType([64, 64], DataType.INT32), span)
        rhs = ir.Var("b", ir.TensorType([64, 64], DataType.INT32), span)
        call = tensor.add(lhs, rhs)
        assert call.op.name == ir.get_op("tensor.add").name
        assert call.args[1] is rhs

    def test_expands_adopts_target_dtype(self):
        """tensor.expands re-stamps its scalar to the target tensor dtype (not FP32)."""
        call = tensor.expands(self._tensor(DataType.INT32), 5)
        assert _operand_dtype(call.args[1]) == DataType.INT32

    def test_index_scalar_value_is_rejected(self):
        """A non-constant index scalar operand is rejected, pointing at pl.cast."""
        span = ir.Span.unknown()
        idx = ir.Var("i", ir.ScalarType(DataType.INDEX), span)
        with pytest.raises((ValueError, TypeError), match="index"):
            tensor.adds(self._tensor(DataType.INT32), idx)
        with pytest.raises((ValueError, TypeError), match="pl.cast"):
            tensor.adds(self._tensor(DataType.INT32), idx)


class TestTensorFormatShapeError:
    """Regression tests for issue #824: FormatShape prints readable shapes, not pointer addresses."""

    def test_tensor_add_shape_mismatch_shows_readable_dims(self):
        """Test that tensor shape mismatch errors show readable dimensions."""
        span = ir.Span.unknown()

        dim4 = ir.ConstInt(4, DataType.INDEX, span)
        dim8 = ir.ConstInt(8, DataType.INDEX, span)
        dim3 = ir.ConstInt(3, DataType.INDEX, span)

        tensor_type1 = ir.TensorType([dim4, dim8], DataType.FP32)
        tensor_type2 = ir.TensorType([dim3, dim8], DataType.FP32)

        tensor_a = ir.Var("a", tensor_type1, span)
        tensor_b = ir.Var("b", tensor_type2, span)

        with pytest.raises(ValueError, match=r"\[4, 8\].*\[3, 8\]"):
            ir.op.tensor.add(tensor_a, tensor_b)

    def test_tensor_add_symbolic_shape_mismatch_shows_var_names(self):
        """Test that symbolic tensor shape mismatch errors show variable names."""
        span = ir.Span.unknown()

        sym_m = ir.Var("M", ir.ScalarType(DataType.INT32), span)
        sym_n = ir.Var("N", ir.ScalarType(DataType.INT32), span)
        dim8 = ir.ConstInt(8, DataType.INDEX, span)

        tensor_type1 = ir.TensorType([sym_m, dim8], DataType.FP32)
        tensor_type2 = ir.TensorType([sym_n, dim8], DataType.FP32)

        tensor_a = ir.Var("a", tensor_type1, span)
        tensor_b = ir.Var("b", tensor_type2, span)

        with pytest.raises(ValueError, match=r"\[M, 8\].*\[N, 8\]"):
            ir.op.tensor.add(tensor_a, tensor_b)


@pytest.mark.parametrize(
    ("dtype", "expected_width"),
    [(DataType.FP32, 64), (DataType.FP16, 128)],
)
def test_tensor_sort32_output_width_depends_on_dtype(dtype, expected_width):
    """tensor.sort32 reserves one 8-byte value-index pair per input."""
    span = ir.Span.unknown()
    d8 = ir.ConstInt(8, DataType.INT32, span)
    d32 = ir.ConstInt(32, DataType.INT32, span)
    src = ir.Var("src", ir.TensorType([d8, d32], dtype), span)
    idx = ir.Var("idx", ir.TensorType([d8, d32], DataType.UINT32), span)

    call = ir.op.tensor.sort32(src, idx)
    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.sort32").name

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == dtype
    assert len(result_type.shape) == 2
    assert isinstance(result_type.shape[1], ir.ConstInt)
    assert result_type.shape[1].value == expected_width


def test_tensor_sort32_scales_symbolic_valid_width():
    """The logical output region tracks a runtime FP16 input tail at 4x width."""
    span = ir.Span.unknown()
    valid_cols = ir.Var("valid_cols", ir.ScalarType(DataType.INDEX), span)
    src_view = ir.TensorView(layout=ir.TensorLayout.ND, valid_shape=[1, valid_cols])
    idx_view = ir.TensorView(layout=ir.TensorLayout.ND, valid_shape=[1, valid_cols])
    src = ir.Var("src", ir.TensorType([1, 64], DataType.FP16, tensor_view=src_view), span)
    idx = ir.Var("idx", ir.TensorType([1, 64], DataType.UINT32, tensor_view=idx_view), span)

    result_type = ir.op.tensor.sort32(src, idx).type

    assert isinstance(result_type, ir.TensorType)
    assert result_type.shape == [1, 256]
    assert result_type.tensor_view is not None
    valid_width = result_type.tensor_view.valid_shape[1]
    assert isinstance(valid_width, ir.Mul)
    assert valid_width.left is valid_cols
    assert isinstance(valid_width.right, ir.ConstInt)
    assert valid_width.right.value == 4


def test_tensor_sort32_wrong_dtype():
    """tensor.sort32 rejects non-FP src dtype."""
    span = ir.Span.unknown()
    d8 = ir.ConstInt(8, DataType.INT32, span)
    d32 = ir.ConstInt(32, DataType.INT32, span)
    src = ir.Var("src", ir.TensorType([d8, d32], DataType.INT32), span)
    idx = ir.Var("idx", ir.TensorType([d8, d32], DataType.INT32), span)

    with pytest.raises(ValueError, match=r"FP16 or FP32"):
        ir.op.tensor.sort32(src, idx)


def test_tensor_mrgsort_format1():
    """tensor.mrgsort(block_len=...) emits tensor.mrgsort_format1 with src shape."""
    span = ir.Span.unknown()
    d1 = ir.ConstInt(1, DataType.INT32, span)
    d128 = ir.ConstInt(128, DataType.INT32, span)
    src = ir.Var("src", ir.TensorType([d1, d128], DataType.FP32), span)

    call = ir.op.tensor.mrgsort(src, block_len=64)
    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.mrgsort_format1").name

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32
    assert isinstance(result_type.shape[1], ir.ConstInt)
    assert result_type.shape[1].value == 128


def test_tensor_mrgsort_format1_invalid_block_len():
    """tensor.mrgsort_format1 rejects block_len that is not a multiple of 64."""
    span = ir.Span.unknown()
    d1 = ir.ConstInt(1, DataType.INT32, span)
    d128 = ir.ConstInt(128, DataType.INT32, span)
    src = ir.Var("src", ir.TensorType([d1, d128], DataType.FP32), span)

    with pytest.raises(ValueError, match=r"multiple of 64"):
        ir.op.tensor.mrgsort(src, block_len=63)


def test_tensor_mrgsort_format2():
    """tensor.mrgsort(src0..src3) emits tensor.mrgsort_format2 with summed last-dim shape."""
    span = ir.Span.unknown()
    d1 = ir.ConstInt(1, DataType.INT32, span)
    d128 = ir.ConstInt(128, DataType.INT32, span)
    src_t = ir.TensorType([d1, d128], DataType.FP32)

    srcs = [ir.Var(f"s{i}", src_t, span) for i in range(4)]

    call = ir.op.tensor.mrgsort(*srcs)
    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.mrgsort_format2").name

    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32
    # Output shape: last dim = sum of all src last dims (4 * 128 = 512)
    assert isinstance(result_type.shape[1], ir.ConstInt)
    assert result_type.shape[1].value == 512


def test_tensor_mrgsort_format2_dtype_mismatch():
    """tensor.mrgsort_format2 rejects mismatched src dtypes."""
    span = ir.Span.unknown()
    d1 = ir.ConstInt(1, DataType.INT32, span)
    d128 = ir.ConstInt(128, DataType.INT32, span)
    src_fp32 = ir.TensorType([d1, d128], DataType.FP32)
    src_fp16 = ir.TensorType([d1, d128], DataType.FP16)

    s0 = ir.Var("s0", src_fp32, span)
    s1 = ir.Var("s1", src_fp16, span)
    s2 = ir.Var("s2", src_fp32, span)
    s3 = ir.Var("s3", src_fp32, span)

    with pytest.raises(ValueError, match=r"matching dtype"):
        ir.op.tensor.mrgsort(s0, s1, s2, s3)


def test_tensor_mrgsort_mixed_args_rejected():
    """mrgsort cannot mix block_len with format2 positional args."""
    span = ir.Span.unknown()
    d1 = ir.ConstInt(1, DataType.INT32, span)
    d128 = ir.ConstInt(128, DataType.INT32, span)
    s0 = ir.Var("s0", ir.TensorType([d1, d128], DataType.FP32), span)
    s1 = ir.Var("s1", ir.TensorType([d1, d128], DataType.FP32), span)

    with pytest.raises(ValueError, match=r"mutually exclusive"):
        ir.op.tensor.mrgsort(s0, s1, block_len=64)


# Tensor gather tests


def _make_gather_inputs(src_dtype=DataType.FP32, idx_dtype=DataType.INT32, b=4, n=16, k=3):
    span = ir.Span.unknown()
    B = ir.ConstInt(b, DataType.INT32, span)
    N = ir.ConstInt(n, DataType.INT32, span)
    K = ir.ConstInt(k, DataType.INT32, span)
    inp = ir.Var("inp", ir.TensorType([B, N], src_dtype), span)
    idx = ir.Var("idx", ir.TensorType([B, K], idx_dtype), span)
    return inp, idx


def test_tensor_gather_basic():
    """tensor.gather output has index shape and input dtype."""
    inp, idx = _make_gather_inputs()
    call = ir.op.tensor.gather(inp, dim=-1, index=idx)
    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_GATHER
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32
    assert len(result_type.shape) == 2
    assert isinstance(result_type.shape[0], ir.ConstInt) and result_type.shape[0].value == 4
    assert isinstance(result_type.shape[1], ir.ConstInt) and result_type.shape[1].value == 3


def test_tensor_gather_dim_last_axis_positive():
    """dim=rank-1 is accepted as an alias for dim=-1."""
    inp, idx = _make_gather_inputs()
    call = ir.op.tensor.gather(inp, dim=1, index=idx)
    assert call.op.name == _OP_TENSOR_GATHER


def test_tensor_gather_rejects_bad_dim():
    inp, idx = _make_gather_inputs()
    # rank=2, valid dims are -2..1. dim=2 is out of range.
    with pytest.raises(ValueError, match=r"dim"):
        ir.op.tensor.gather(inp, dim=2, index=idx)


def test_tensor_gather_accepts_int16_index_with_16bit_input():
    """INT16 index is accepted when the input is a 16-bit dtype (FP16/INT16)."""
    inp, idx = _make_gather_inputs(src_dtype=DataType.FP16, idx_dtype=DataType.INT16)
    call = ir.op.tensor.gather(inp, dim=-1, index=idx)
    assert call.op.name == _OP_TENSOR_GATHER
    assert isinstance(call.type, ir.TensorType)
    assert call.type.dtype == DataType.FP16


def test_tensor_gather_rejects_int16_index_with_32bit_input():
    """INT16 index with a 32-bit input is unsafe (tgather b32 reads it as u32)."""
    inp, idx = _make_gather_inputs(src_dtype=DataType.FP32, idx_dtype=DataType.INT16)
    with pytest.raises(ValueError, match=r"16-bit input"):
        ir.op.tensor.gather(inp, dim=-1, index=idx)


def test_tensor_gather_rejects_non_int_index_dtype():
    """A non-integer index dtype (FP32) is rejected outright."""
    inp, idx = _make_gather_inputs(idx_dtype=DataType.FP32)
    with pytest.raises(ValueError, match=r"index dtype INT32"):
        ir.op.tensor.gather(inp, dim=-1, index=idx)


def test_tensor_gather_rejects_unsupported_input_dtype():
    inp, idx = _make_gather_inputs(src_dtype=DataType.UINT32)
    with pytest.raises(ValueError, match=r"FP16, FP32, INT16, or INT32"):
        ir.op.tensor.gather(inp, dim=-1, index=idx)


def test_tensor_gather_rejects_rank_mismatch():
    span = ir.Span.unknown()
    B = ir.ConstInt(4, DataType.INT32, span)
    N = ir.ConstInt(16, DataType.INT32, span)
    K = ir.ConstInt(3, DataType.INT32, span)
    inp = ir.Var("inp", ir.TensorType([B, N], DataType.FP32), span)
    idx = ir.Var("idx", ir.TensorType([K], DataType.INT32), span)
    with pytest.raises(ValueError, match=r"rank"):
        ir.op.tensor.gather(inp, dim=-1, index=idx)


def test_tensor_gather_rejects_non_matching_outer_dim():
    span = ir.Span.unknown()
    B = ir.ConstInt(4, DataType.INT32, span)
    B2 = ir.ConstInt(5, DataType.INT32, span)
    N = ir.ConstInt(16, DataType.INT32, span)
    K = ir.ConstInt(3, DataType.INT32, span)
    inp = ir.Var("inp", ir.TensorType([B, N], DataType.FP32), span)
    idx = ir.Var("idx", ir.TensorType([B2, K], DataType.INT32), span)
    with pytest.raises(ValueError, match=r"non-gather axes"):
        ir.op.tensor.gather(inp, dim=-1, index=idx)


def test_tensor_gather_axis_form_roundtrips_through_printer():
    """Regression test for #3024.

    The printer used to emit the axis form's ``index`` operand positionally
    (``pl.tensor.gather(input, index, dim=-1)``) regardless of how the call
    was originally written, because it prints ``Call::args_`` positionally and
    the ``dim`` kwarg trails after. That shape collides with the DSL wrapper's
    own positional ``dim`` parameter (``gather(input, dim=None, index=None,
    ...)``): the printed ``index`` silently fills the wrapper's ``dim`` slot,
    so the explicit ``dim=-1`` keyword then raises ``TypeError: gather() got
    multiple values for argument 'dim'`` the moment the printed source is
    re-executed. Written with ``index=`` explicit below (one valid spelling
    the wrapper accepts) so construction itself does not hit that collision --
    this isolates the printer's own output as the thing under test. The fix
    prints ``index`` as a keyword too whenever ``dim`` is present.
    """

    @pl.program
    class Before:
        @pl.function
        def main(
            self,
            x: pl.Tensor[[8, 16], pl.FP32],
            idx: pl.Tensor[[8, 4], pl.INT32],
        ):
            pl.tensor.gather(x, index=idx, dim=-1)

    printed = Before.as_python()
    assert "index=" in printed, f"expected `index=` keyword in printed gather call:\n{printed}"

    # Re-executing the printed source must not raise -- this is the exact
    # failure mode reported in #3024.
    reparsed = pl.parse_program(printed)
    ir.assert_structural_equal(reparsed, Before)


# ---- tensor.gather_mask (mask-pattern form) -----------------------------------


def _make_gather_mask_input(rows: int = 8, cols: int = 64, dtype: DataType = DataType.FP32):
    span = ir.Span.unknown()
    R = ir.ConstInt(rows, DataType.INT32, span)
    C = ir.ConstInt(cols, DataType.INT32, span)
    return ir.Var("inp", ir.TensorType([R, C], dtype), span)


def test_tensor_gather_mask_p0101_halves_last_dim():
    """tensor.gather(input, mask_pattern=1) emits tensor.gather_mask, last dim /= 2."""
    inp = _make_gather_mask_input(rows=8, cols=64)
    call = ir.op.tensor.gather(inp, mask_pattern=1)
    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_GATHER_MASK
    rt = call.type
    assert isinstance(rt, ir.TensorType)
    assert rt.dtype == DataType.FP32
    assert isinstance(rt.shape[0], ir.ConstInt) and rt.shape[0].value == 8
    assert isinstance(rt.shape[1], ir.ConstInt) and rt.shape[1].value == 32


def test_tensor_gather_mask_p0001_quarters_last_dim():
    """Patterns 3..6 produce a /4 shrink."""
    inp = _make_gather_mask_input(rows=4, cols=64)
    call = ir.op.tensor.gather(inp, mask_pattern=3)
    rt = call.type
    assert isinstance(rt, ir.TensorType)
    assert isinstance(rt.shape[1], ir.ConstInt)
    assert rt.shape[1].value == 16


def test_tensor_gather_mask_p1111_keeps_last_dim():
    inp = _make_gather_mask_input(rows=4, cols=64)
    call = ir.op.tensor.gather(inp, mask_pattern=7)
    rt = call.type
    assert isinstance(rt, ir.TensorType)
    assert isinstance(rt.shape[1], ir.ConstInt)
    assert rt.shape[1].value == 64


def test_tensor_gather_mask_output_dtype_reinterpret():
    """output_dtype reinterprets bits to a same-bit-width dtype."""
    inp = _make_gather_mask_input(rows=2, cols=32, dtype=DataType.FP32)
    call = ir.op.tensor.gather(inp, mask_pattern=2, output_dtype=DataType.UINT32)
    assert call.op.name == _OP_TENSOR_GATHER_MASK
    rt = call.type
    assert isinstance(rt, ir.TensorType)
    assert rt.dtype == DataType.UINT32


def test_tensor_gather_mask_rejects_bad_pattern():
    inp = _make_gather_mask_input()
    with pytest.raises(ValueError, match=r"mask_pattern in range"):
        ir.op.tensor.gather(inp, mask_pattern=0)


def test_tensor_gather_mask_rejects_indivisible_cols():
    inp = _make_gather_mask_input(rows=2, cols=33)
    with pytest.raises(ValueError, match=r"divisible by 2"):
        ir.op.tensor.gather(inp, mask_pattern=1)


def test_tensor_gather_mask_rejects_dtype_width_mismatch():
    inp = _make_gather_mask_input(rows=2, cols=32, dtype=DataType.FP16)
    with pytest.raises(ValueError, match=r"same bit width"):
        ir.op.tensor.gather(inp, mask_pattern=1, output_dtype=DataType.FP32)


def test_tensor_gather_rejects_mixed_index_and_mask():
    inp, idx = _make_gather_inputs()
    with pytest.raises(ValueError, match=r"mutually exclusive"):
        ir.op.tensor.gather(inp, dim=-1, index=idx, mask_pattern=1)


# Tensor scatter tests


def _make_scatter_inputs(
    dtype: DataType = DataType.FP32,
    idx_dtype: DataType = DataType.INT32,
    rows: int = 16,
    cols: int = 8,
    k: int = 4,
    k_cols: int | None = None,
):
    span = ir.Span.unknown()
    M = ir.ConstInt(rows, DataType.INT32, span)
    N = ir.ConstInt(cols, DataType.INT32, span)
    K = ir.ConstInt(k, DataType.INT32, span)
    Kc = ir.ConstInt(k_cols if k_cols is not None else cols, DataType.INT32, span)
    inp = ir.Var("inp", ir.TensorType([M, N], dtype), span)
    # Column-scatter index has the same shape as src ([K rows, K_cols]).
    idx = ir.Var("idx", ir.TensorType([K, Kc], idx_dtype), span)
    src = ir.Var("src", ir.TensorType([K, Kc], dtype), span)
    return inp, idx, src


def test_tensor_scatter_basic():
    """tensor.scatter output preserves input shape and dtype."""
    inp, idx, src = _make_scatter_inputs()
    call = ir.op.tensor.scatter(inp, dim=-1, index=idx, src=src)
    assert isinstance(call, ir.Call)
    assert call.op.name == _OP_TENSOR_SCATTER
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.FP32
    dims = [d.value for d in result_type.shape if isinstance(d, ir.ConstInt)]
    assert dims == [16, 8]


def test_tensor_scatter_narrow_src_cols():
    """src/index columns (K) may be fewer than input columns (S); output keeps S."""
    inp, idx, src = _make_scatter_inputs(cols=8, k_cols=4)
    call = ir.op.tensor.scatter(inp, dim=-1, index=idx, src=src)
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    dims = [d.value for d in result_type.shape if isinstance(d, ir.ConstInt)]
    assert dims == [16, 8]


def test_tensor_scatter_positive_dim():
    """dim=1 is accepted as an alias for dim=-1 (rank-2 last axis)."""
    inp, idx, src = _make_scatter_inputs()
    call = ir.op.tensor.scatter(inp, dim=1, index=idx, src=src)
    assert call.op.name == _OP_TENSOR_SCATTER


def test_tensor_scatter_rejects_unsupported_dim():
    """MVP only supports dim=-1 (last axis)."""
    inp, idx, src = _make_scatter_inputs()
    with pytest.raises(ValueError, match=r"dim=-1"):
        ir.op.tensor.scatter(inp, dim=0, index=idx, src=src)


def test_tensor_scatter_rejects_dtype_mismatch():
    """src dtype must match input dtype."""
    inp, idx, _ = _make_scatter_inputs(dtype=DataType.FP32)
    span = ir.Span.unknown()
    K = ir.ConstInt(4, DataType.INT32, span)
    N = ir.ConstInt(8, DataType.INT32, span)
    src_wrong = ir.Var("src_bad", ir.TensorType([K, N], DataType.FP16), span)
    with pytest.raises(ValueError, match=r"src dtype"):
        ir.op.tensor.scatter(inp, dim=-1, index=idx, src=src_wrong)


@pytest.mark.parametrize(
    ("dtype", "wrong_idx_dtype"),
    [
        (DataType.FP32, DataType.INT16),
        (DataType.FP16, DataType.INT32),
        (DataType.INT8, DataType.INT32),
    ],
    ids=["fp32-needs-i32", "fp16-needs-i16", "i8-needs-i16"],
)
def test_tensor_scatter_rejects_index_size_mismatch(dtype, wrong_idx_dtype):
    """index element width must follow the input-dtype-size matching rule."""
    inp, _, src = _make_scatter_inputs(dtype=dtype)
    span = ir.Span.unknown()
    K = ir.ConstInt(4, DataType.INT32, span)
    N = ir.ConstInt(8, DataType.INT32, span)
    idx_wrong = ir.Var("idx_bad", ir.TensorType([K, N], wrong_idx_dtype), span)
    with pytest.raises(ValueError, match=r"index dtype"):
        ir.op.tensor.scatter(inp, dim=-1, index=idx_wrong, src=src)


def test_tensor_scatter_mask_p0101_doubles_last_dim():
    """tensor.scatter(input, mask_pattern=1, dst=...) — P0101 stride 2 → dst cols == 2 * input cols."""
    span = ir.Span.unknown()
    R = ir.ConstInt(4, DataType.INT32, span)
    C = ir.ConstInt(8, DataType.INT32, span)
    C2 = ir.ConstInt(16, DataType.INT32, span)
    inp = ir.Var("inp", ir.TensorType([R, C], DataType.FP32), span)
    dst = ir.Var("dst", ir.TensorType([R, C2], DataType.FP32), span)
    call = ir.op.tensor.scatter(inp, mask_pattern=1, dst=dst)
    assert call.op.name == _OP_TENSOR_SCATTER_MASK
    rt = call.type
    assert isinstance(rt, ir.TensorType)
    assert rt.dtype == DataType.FP32
    assert isinstance(rt.shape[1], ir.ConstInt) and rt.shape[1].value == 16


def test_tensor_scatter_mask_p1111_keeps_last_dim():
    span = ir.Span.unknown()
    R = ir.ConstInt(4, DataType.INT32, span)
    C = ir.ConstInt(16, DataType.INT32, span)
    inp = ir.Var("inp", ir.TensorType([R, C], DataType.FP32), span)
    dst = ir.Var("dst", ir.TensorType([R, C], DataType.FP32), span)
    call = ir.op.tensor.scatter(inp, mask_pattern=7, dst=dst)
    assert call.op.name == _OP_TENSOR_SCATTER_MASK


def test_tensor_scatter_mask_rejects_bad_pattern():
    span = ir.Span.unknown()
    R = ir.ConstInt(4, DataType.INT32, span)
    C = ir.ConstInt(8, DataType.INT32, span)
    inp = ir.Var("inp", ir.TensorType([R, C], DataType.FP32), span)
    dst = ir.Var("dst", ir.TensorType([R, C], DataType.FP32), span)
    with pytest.raises(ValueError, match=r"mask_pattern in \[1, 7\]"):
        ir.op.tensor.scatter(inp, mask_pattern=42, dst=dst)


def test_tensor_scatter_mask_rejects_col_expansion_mismatch():
    """dst.cols must equal input.cols * stride."""
    span = ir.Span.unknown()
    R = ir.ConstInt(4, DataType.INT32, span)
    C = ir.ConstInt(8, DataType.INT32, span)
    Cwrong = ir.ConstInt(24, DataType.INT32, span)
    inp = ir.Var("inp", ir.TensorType([R, C], DataType.FP32), span)
    dst = ir.Var("dst_bad", ir.TensorType([R, Cwrong], DataType.FP32), span)
    with pytest.raises(ValueError, match=r"mask_pattern=1"):
        ir.op.tensor.scatter(inp, mask_pattern=1, dst=dst)


def test_tensor_scatter_mask_rejects_dtype_mismatch():
    """Mask form requires input and dst to share the exact dtype.

    Equal bit width (FP16 vs INT16) is rejected — the scatter spec mandates
    identical element types, with no reinterpretation across dtypes.
    """
    span = ir.Span.unknown()
    R = ir.ConstInt(4, DataType.INT32, span)
    C = ir.ConstInt(8, DataType.INT32, span)
    C2 = ir.ConstInt(16, DataType.INT32, span)
    inp = ir.Var("inp", ir.TensorType([R, C], DataType.FP16), span)
    dst = ir.Var("dst", ir.TensorType([R, C2], DataType.INT16), span)
    with pytest.raises(ValueError, match=r"same dtype"):
        ir.op.tensor.scatter(inp, mask_pattern=1, dst=dst)


def test_tensor_scatter_rejects_mixed_index_and_mask():
    inp, idx, src = _make_scatter_inputs()
    with pytest.raises(ValueError, match=r"mutually exclusive"):
        ir.op.tensor.scatter(inp, dim=0, index=idx, src=src, mask_pattern=1)


class TestTensorCiOp:
    """Tests for tensor.ci (contiguous integer sequence)."""

    def test_tensor_ci_ascending(self):
        call = tensor.ci(0, [1, 32], dtype=DataType.INT32)
        t = call.type
        assert isinstance(t, ir.TensorType)
        assert t.dtype == DataType.INT32
        assert len(t.shape) == 2
        assert "tensor.ci" in str(call)

    def test_tensor_ci_descending_kwarg_printed(self):
        call = tensor.ci(10, [1, 16], dtype=DataType.INT32, descending=True)
        assert "descending=True" in str(call)

    def test_tensor_ci_rejects_float_dtype(self):
        with pytest.raises(ValueError, match=r"INT16.*INT32.*UINT16.*UINT32"):
            tensor.ci(0, [1, 32], dtype=DataType.FP32)

    @pytest.mark.parametrize("dtype", [DataType.INT16, DataType.UINT16, DataType.UINT32])
    def test_tensor_ci_accepts_non_int32_dtypes(self, dtype):
        call = tensor.ci(0, [1, 16], dtype=dtype)
        t = call.type
        assert isinstance(t, ir.TensorType)
        assert t.dtype == dtype

    def test_tensor_ci_rejects_cols_equal_one(self):
        with pytest.raises(ValueError, match="innermost dimension"):
            tensor.ci(0, [32, 1], dtype=DataType.INT32)

    def test_tensor_ci_rejects_multi_row_shape(self):
        """pto.tci only populates the first row, so leading dims must be 1."""
        with pytest.raises(ValueError, match=r"leading dimensions must be 1"):
            tensor.ci(0, [4, 32], dtype=DataType.INT32)

    def test_tensor_arange_alias_is_ci(self):
        assert pl.tensor.arange is pl.tensor.ci

    def test_top_level_arange_is_tensor_ci(self):
        assert pl.arange is pl.tensor.ci

    def test_top_level_sort32_dispatches_on_operand_level(self):
        """``pl.sort32`` dispatches; it is not ``pl.tensor.sort32`` under a shorter name."""
        assert pl.sort32 is not pl.tensor.sort32

        @pl.program
        class TensorProgram:
            @pl.function
            def main(
                self,
                src: pl.Tensor[[8, 32], pl.FP32],
                idx: pl.Tensor[[8, 32], pl.UINT32],
                destination: pl.Out[pl.Tensor[[8, 64], pl.FP32]],
            ) -> pl.Tensor[[8, 64], pl.FP32]:
                return pl.assemble(destination, pl.sort32(src, idx), [0, 0])

        @pl.program
        class TileProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                src: pl.Tensor[[8, 32], pl.FP32],
                idx: pl.Tensor[[8, 32], pl.UINT32],
                output: pl.Out[pl.Tensor[[8, 64], pl.FP32]],
            ) -> pl.Tensor[[8, 64], pl.FP32]:
                src_tile: pl.Tile[[8, 32], pl.FP32] = pl.load(src, [0, 0], [8, 32])
                idx_tile: pl.Tile[[8, 32], pl.UINT32] = pl.load(idx, [0, 0], [8, 32])
                out_tile: pl.Tile[[8, 64], pl.FP32] = pl.sort32(src_tile, idx_tile)
                return pl.store(out_tile, [0, 0], output)

        assert "tensor.sort32" in str(TensorProgram)
        assert "tile.sort32" in str(TileProgram)

    def test_top_level_mrgsort_dispatches_on_operand_level(self):
        """``pl.mrgsort`` dispatches; it is not ``pl.tensor.mrgsort`` under a shorter name."""
        assert pl.mrgsort is not pl.tensor.mrgsort

        @pl.program
        class TensorProgram:
            @pl.function
            def main(
                self, src: pl.Tensor[[1, 128], pl.FP32], destination: pl.Out[pl.Tensor[[1, 128], pl.FP32]]
            ) -> pl.Tensor[[1, 128], pl.FP32]:
                return pl.assemble(destination, pl.mrgsort(src, block_len=64), [0, 0])

        @pl.program
        class TileProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                src: pl.Tensor[[1, 128], pl.FP32],
                output: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
            ) -> pl.Tensor[[1, 128], pl.FP32]:
                src_tile: pl.Tile[[1, 128], pl.FP32] = pl.load(src, [0, 0], [1, 128])
                out_tile: pl.Tile[[1, 128], pl.FP32] = pl.mrgsort(src_tile, block_len=64)
                return pl.store(out_tile, [0, 0], output)

        assert "tensor.mrgsort" in str(TensorProgram)
        assert "tile.mrgsort" in str(TileProgram)

    def test_top_level_mrgsort_rejects_tmp_on_tensor_path(self):
        """The Tile-only scratch operand raises rather than being silently dropped."""
        span = ir.Span.unknown()
        shape = [ir.ConstInt(1, DataType.INT32, span), ir.ConstInt(128, DataType.INT32, span)]
        src0 = pl.Tensor(expr=ir.Var("src0", ir.TensorType(shape, DataType.FP32), span))
        src1 = pl.Tensor(expr=ir.Var("src1", ir.TensorType(shape, DataType.FP32), span))
        tmp = pl.Tensor(expr=ir.Var("tmp", ir.TensorType(shape, DataType.FP32), span))

        with pytest.raises(TypeError, match="must not pass tmp"):
            pl.mrgsort(src0, src1, tmp=tmp)

    def test_top_level_gather_is_tensor_gather(self):
        """``gather``'s tile and tensor signatures diverge, so it stays tensor-bound."""
        assert pl.gather is pl.tensor.gather


class TestTensorRandomOp:
    """Tests for tensor.random (counter-based RNG generator)."""

    def test_tensor_random_default(self):
        call = tensor.random(1, 2, 3, 4, 5, 6, [4, 256])
        t = call.type
        assert isinstance(t, ir.TensorType)
        assert t.dtype == DataType.UINT32
        assert len(t.shape) == 2
        assert "tensor.random" in str(call)

    def test_tensor_random_int32_dtype(self):
        call = tensor.random(1, 2, 3, 4, 5, 6, [8, 128], dtype=DataType.INT32)
        assert isinstance(call.type, ir.TensorType)
        assert call.type.dtype == DataType.INT32

    def test_tensor_random_rejects_float_dtype(self):
        with pytest.raises(ValueError, match=r"INT32.*UINT32"):
            tensor.random(1, 2, 3, 4, 5, 6, [4, 64], dtype=DataType.FP32)

    def test_tensor_random_rejects_bad_rounds(self):
        with pytest.raises(ValueError, match="rounds to be 7 or 10"):
            tensor.random(1, 2, 3, 4, 5, 6, [4, 64], rounds=5)

    def test_tensor_random_rejects_nd_shape(self):
        with pytest.raises(ValueError, match="2D shape"):
            tensor.random(1, 2, 3, 4, 5, 6, [2, 4, 64])

    def test_top_level_random_is_tensor_random(self):
        assert pl.random is pl.tensor.random


class TestTensorAssembleValidRegionUnion:
    """The valid region left behind by ``tensor.assemble``.

    A valid shape names one origin-anchored rectangle, so the union of what the
    target already held with what was just written is representable only in the
    cases proven below; everything else rejects rather than widening padding into
    real data or narrowing real data away.
    """

    @staticmethod
    def _symbol(name):
        return ir.Var(name, ir.ScalarType(DataType.INDEX), ir.Span.unknown())

    def test_fully_valid_target_stays_fully_valid(self):
        """A write inside a fully valid target leaves nothing to narrow."""
        span = ir.Span.unknown()
        target = ir.Var("dst", ir.TensorType([64, 128], DataType.FP32), span)
        source = _partial_tensor_var([16, 128], [12, 128], name="src")

        result_type = ir.op.tensor.assemble(target, source, [8, 0]).type

        # Full validity is the redundant encoding, so the view collapses away.
        assert isinstance(result_type, ir.TensorType)
        assert result_type.tensor_view is None

    def test_empty_source_is_a_no_op(self):
        """Writing an empty region leaves the target exactly as it was."""
        target = _partial_tensor_var([64, 128], [20, 128], name="dst")
        source = _partial_tensor_var([16, 128], [0, 128], name="src")

        result_type = ir.op.tensor.assemble(target, source, [20, 0]).type

        assert _valid_of(result_type) == [20, 128]

    def test_empty_target_is_initialized_by_an_origin_anchored_source(self):
        """An empty accumulator takes the written region as its whole valid region."""
        target = _partial_tensor_var([64, 128], [0, 128], name="dst")
        source = _partial_tensor_var([16, 128], [12, 128], name="src")

        result_type = ir.op.tensor.assemble(target, source, [0, 0]).type

        assert _valid_of(result_type) == [12, 128]

    def test_empty_target_written_off_origin_rejects(self):
        """A region that does not start at the origin is not a valid shape."""
        target = _partial_tensor_var([64, 128], [0, 128], name="dst")
        source = _partial_tensor_var([16, 128], [12, 128], name="src")

        with pytest.raises(ValueError, match="does not start at the origin"):
            ir.op.tensor.assemble(target, source, [8, 0])

    def test_source_contained_in_target_preserves_target_validity(self):
        """Overwriting real data that is already there adds nothing."""
        target = _partial_tensor_var([64, 128], [40, 128], name="dst")
        source = _partial_tensor_var([16, 128], [8, 128], name="src")

        result_type = ir.op.tensor.assemble(target, source, [0, 0]).type

        assert _valid_of(result_type) == [40, 128]

    def test_contiguous_growth_extends_one_dimension(self):
        """An append that abuts the target grows exactly that axis."""
        target = _partial_tensor_var([64, 128], [20, 128], name="dst")
        source = _partial_tensor_var([16, 128], [12, 128], name="src")

        result_type = ir.op.tensor.assemble(target, source, [20, 0]).type

        assert _valid_of(result_type) == [32, 128]

    def test_overlapping_growth_is_still_contiguous(self):
        """A write that starts inside the target and runs past it leaves no gap."""
        target = _partial_tensor_var([64, 128], [20, 128], name="dst")
        source = _partial_tensor_var([16, 128], [16, 128], name="src")

        result_type = ir.op.tensor.assemble(target, source, [12, 0]).type

        assert _valid_of(result_type) == [28, 128]

    def test_gap_between_target_and_write_rejects(self):
        """A write starting past the target's edge leaves an unrepresentable hole."""
        target = _partial_tensor_var([64, 128], [20, 128], name="dst")
        source = _partial_tensor_var([16, 128], [12, 128], name="src")

        with pytest.raises(ValueError, match="leaves a gap in dimension 0"):
            ir.op.tensor.assemble(target, source, [24, 0])

    def test_growth_in_two_dimensions_rejects(self):
        """Growing two axes at once makes the union an L-shape."""
        target = _partial_tensor_var([64, 256], [20, 64], name="dst")
        source = _partial_tensor_var([32, 128], [12, 80], name="src")

        with pytest.raises(ValueError, match="dimensions 0 and 1 at once"):
            ir.op.tensor.assemble(target, source, [20, 0])

    def test_passenger_dimension_must_match_the_target_exactly(self):
        """A narrower slab than the region it extends is an L-shape."""
        target = _partial_tensor_var([64, 256], [20, 128], name="dst")
        source = _partial_tensor_var([32, 128], [12, 64], name="src")

        with pytest.raises(ValueError, match="must provably equal the target valid extent"):
            ir.op.tensor.assemble(target, source, [20, 0])

    def test_passenger_dimension_must_start_at_the_origin(self):
        """An offset slab does not line up with the region it extends.

        Dimension 1 stays inside the target (8 + 64 <= 128), so this reaches the
        passenger rule rather than the two-dimensional growth rule above.
        """
        target = _partial_tensor_var([64, 256], [20, 128], name="dst")
        source = _partial_tensor_var([32, 128], [12, 64], name="src")

        with pytest.raises(ValueError, match="must span dimension 1 from the origin"):
            ir.op.tensor.assemble(target, source, [20, 8])

    def test_target_swallowed_by_an_origin_anchored_write(self):
        """A write covering the target on every axis stands alone."""
        target = _partial_tensor_var([64, 128], [4, 8], name="dst")
        source = _partial_tensor_var([32, 128], [32, 128], name="src")

        result_type = ir.op.tensor.assemble(target, source, [0, 0]).type

        assert _valid_of(result_type) == [32, 128]

    def test_negative_offset_rejects(self):
        """A write must start inside its target."""
        span = ir.Span.unknown()
        target = _partial_tensor_var([64, 128], [20, 128], name="dst")
        source = _partial_tensor_var([16, 128], [12, 128], name="src")
        neg = ir.ConstInt(-4, DataType.INDEX, span)

        with pytest.raises(ValueError, match="provably negative"):
            ir.op.tensor.assemble(target, source, [neg, 0])

    def test_write_past_the_target_end_rejects(self):
        """The written region must fit inside the target allocation."""
        span = ir.Span.unknown()
        target = ir.Var("dst", ir.TensorType([64, 128], DataType.FP32), span)
        source = _partial_tensor_var([32, 128], [32, 128], name="src")

        with pytest.raises(ValueError, match="writes past the end of dimension 0"):
            ir.op.tensor.assemble(target, source, [56, 0])

    def test_only_the_source_valid_region_has_to_fit(self):
        """A padded source transfers its real extent, not its whole allocation.

        The counterpart tile.assemble rejects this same write, because
        ``pto.tinsert`` copies the physical subview rather than the valid one.
        """
        span = ir.Span.unknown()
        target = ir.Var("dst", ir.TensorType([64, 128], DataType.FP32), span)
        # 48 rows allocated, only 8 of them real, landing on the last 8 target rows.
        source = _partial_tensor_var([48, 128], [8, 128], name="src")

        result_type = ir.op.tensor.assemble(target, source, [56, 0]).type

        assert isinstance(result_type, ir.TensorType)
        assert result_type.tensor_view is None

    def test_symbolic_contiguous_append_is_proven_by_structural_equality(self):
        """``t = [k, 128]`` appended at ``[k, 0]`` grows to ``k + m``."""
        k = self._symbol("k")
        m = self._symbol("m")
        target = _partial_tensor_var([64, 128], [k, 128], name="dst")
        source = _partial_tensor_var([32, 128], [m, 128], name="src")

        result_type = ir.op.tensor.assemble(target, source, [k, 0]).type

        # Capped at the physical extent, which no proof settles for symbolic k + m.
        assert isinstance(result_type, ir.TensorType)
        view = result_type.tensor_view
        assert view is not None
        assert ir.python_print(view.valid_shape[0]) == "pl.min(k + m, 64)"
        assert _valid_of(result_type)[1] == 128

    def test_clamped_negative_extent_is_not_treated_as_a_dimension_symbol(self):
        """`max(-x, 0)` is a compound extent: nothing may assume `x >= 0`.

        The union may take a *whole* dimension that is a bare symbol as
        non-negative — a dimension is a count of elements. It must not descend
        into a compound extent and assume the same of the variables inside it.
        Here the true extent is `4` when `x == -4`; assuming `x >= 0` collapses
        `max(-x, 0)` to `0`, which reads as an empty target and silently returns
        the written extent alone instead of the union (issue #2500).

        The union keeps `-x`: `max(max(-x, 0), 2)` is `max(-x, 2)`, which is `4`
        for `x == -4` and `2` for `x == 5` — both correct.
        """
        x = self._symbol("x")
        span = ir.Span.unknown()
        clamped = ir.Max(
            ir.Neg(x, DataType.INDEX, span), ir.ConstInt(0, DataType.INDEX, span), DataType.INDEX, span
        )
        target = _partial_tensor_var([64, 128], [clamped, 128], name="dst")
        source = _partial_tensor_var([32, 128], [2, 128], name="src")

        result_type = ir.op.tensor.assemble(target, source, [0, 0]).type

        assert isinstance(result_type, ir.TensorType)
        view = result_type.tensor_view
        assert view is not None
        printed = ir.python_print(view.valid_shape[0])
        assert "-x" in printed, f"the negated scalar was folded away: {printed}"
        assert printed == "pl.min(pl.max(-x, 2), 64)", printed

    def test_unprovable_symbolic_offset_rejects(self):
        """An offset unrelated to the target's extent cannot be shown to abut it."""
        k = self._symbol("k")
        m = self._symbol("m")
        j = self._symbol("j")
        target = _partial_tensor_var([64, 128], [k, 128], name="dst")
        source = _partial_tensor_var([32, 128], [m, 128], name="src")

        with pytest.raises(ValueError, match="leaves a gap in dimension 0"):
            ir.op.tensor.assemble(target, source, [j, 0])

    def test_monotonic_multi_step_accumulation(self):
        """Repeated appends stay one rectangle and never narrow."""
        span = ir.Span.unknown()
        target = _partial_tensor_var([64, 128], [0, 128], name="acc")
        source = _partial_tensor_var([8, 128], [8, 128], name="src")

        for step, expected in enumerate([8, 16, 24]):
            result_type = ir.op.tensor.assemble(target, source, [step * 8, 0]).type
            assert _valid_of(result_type) == [expected, 128]
            target = ir.Var(f"acc{step}", result_type, span)

    def test_rank_mismatched_write_keeps_its_previous_result(self):
        """A reinterpreting write is not a rectangle on these axes, so it is left alone.

        ``OptimizeOrchTensors`` materializes the dimension correspondence of a
        lower-rank source as strides, exactly as for a lower-rank window read.
        """
        span = ir.Span.unknown()
        target = ir.Var("dst", ir.TensorType([2, 4, 8], DataType.FP32), span)
        source = _partial_tensor_var([2, 4], [1, 4], name="src")

        result_type = ir.op.tensor.assemble(target, source, [0, 0, 0]).type

        assert isinstance(result_type, ir.TensorType)
        assert result_type.tensor_view is None


# ---------------------------------------------------------------------------
# Bitwise / shift ops (issue #2216)
# ---------------------------------------------------------------------------


def _bitwise_tensor_var(shape: list[int], dtype: DataType = DataType.INT32, name: str = "t") -> ir.Var:
    """Tensor Var for the bitwise op tests (int32 unless a dtype is given)."""
    span = ir.Span.unknown()
    dims = [ir.ConstInt(d, DataType.INT32, span) for d in shape]
    return ir.Var(name, ir.TensorType(dims, dtype), span)


# (DSL/builder name, expected op name) for the tensor-tensor forms.
_BITWISE_BINARY_OPS = [
    ("and_", "tensor.and"),
    ("or_", "tensor.or"),
    ("xor", "tensor.xor"),
    ("shl", "tensor.shl"),
    ("shr", "tensor.shr"),
]

# (DSL/builder name, expected op name) for the explicit tensor-scalar forms.
_BITWISE_SCALAR_OPS = [
    ("ands", "tensor.ands"),
    ("ors", "tensor.ors"),
    ("xors", "tensor.xors"),
    ("shls", "tensor.shls"),
    ("shrs", "tensor.shrs"),
]

# (tensor-tensor entry point, op name it auto-dispatches to on a scalar rhs).
_BITWISE_SCALAR_DISPATCH = [
    ("and_", "tensor.ands"),
    ("or_", "tensor.ors"),
    ("xor", "tensor.xors"),
    ("shl", "tensor.shls"),
    ("shr", "tensor.shrs"),
]

_BITWISE_BINARY_VALID_SHAPE_OPS = [
    ("and_", "tensor.and"),
    ("or_", "tensor.or"),
    ("shl", "tensor.shl"),
    ("shr", "tensor.shr"),
]

_BITWISE_SCALAR_VALID_SHAPE_OPS = [
    ("ands", "tensor.ands"),
    ("ors", "tensor.ors"),
    ("shls", "tensor.shls"),
    ("shrs", "tensor.shrs"),
]


@pytest.mark.parametrize(("builder_name", "op_name"), _BITWISE_BINARY_OPS)
def test_tensor_bitwise_binary(builder_name, op_name):
    """Tensor-tensor bitwise/shift ops keep shape and integer dtype."""
    lhs = _bitwise_tensor_var([64, 128], name="lhs")
    rhs = _bitwise_tensor_var([64, 128], name="rhs")

    call = getattr(ir.op.tensor, builder_name)(lhs, rhs)

    assert isinstance(call, ir.Call)
    assert call.op.name == op_name
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.INT32
    assert _const_int_values(result_type.shape) == [64, 128]


@pytest.mark.parametrize(("builder_name", "op_name"), _BITWISE_BINARY_VALID_SHAPE_OPS)
def test_tensor_bitwise_binary_preserves_matching_partial_valid_shape(builder_name, op_name):
    """Exact-shape integer operands keep their shared partial region."""
    lhs = _partial_tensor_var([64, 128], [60, 120], name="lhs", dtype=DataType.INT32)
    rhs = _partial_tensor_var([64, 128], [60, 120], name="rhs", dtype=DataType.INT32)

    call = getattr(tensor, builder_name)(lhs, rhs)
    assert call.op.name == op_name
    result_type = call.type

    assert isinstance(result_type, ir.TensorType)
    assert result_type.tensor_view is not None
    assert _const_int_values(result_type.tensor_view.valid_shape) == [60, 120]


def test_tensor_xor_does_not_claim_partial_valid_shape_before_scratch_support():
    """XOR lowering creates a full-valid scratch tile on current backends."""
    lhs = _partial_tensor_var([64, 128], [60, 120], name="lhs", dtype=DataType.INT32)
    rhs = _partial_tensor_var([64, 128], [60, 120], name="rhs", dtype=DataType.INT32)

    result_type = tensor.xor(lhs, rhs).type

    assert isinstance(result_type, ir.TensorType)
    assert result_type.tensor_view is None


@pytest.mark.parametrize(("builder_name", "op_name"), _BITWISE_SCALAR_OPS)
def test_tensor_bitwise_scalar(builder_name, op_name):
    """Tensor-scalar bitwise/shift ops preserve the tensor's shape and dtype."""
    lhs = _bitwise_tensor_var([64, 128], dtype=DataType.INT16, name="lhs")

    call = getattr(ir.op.tensor, builder_name)(lhs, 4)

    assert isinstance(call, ir.Call)
    assert call.op.name == op_name
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    # A bitwise op never changes the element type, and the untyped literal is
    # re-stamped to the tensor's dtype rather than promoting the result.
    assert result_type.dtype == DataType.INT16
    assert _const_int_values(result_type.shape) == [64, 128]


@pytest.mark.parametrize("builder_name", ["ands", "ors", "xors"])
@pytest.mark.parametrize(
    ("tensor_dtype", "scalar_dtype", "all_ones"),
    [
        (DataType.UINT8, DataType.INT8, 0xFF),
        (DataType.UINT16, DataType.INT16, 0xFFFF),
        (DataType.UINT32, DataType.INT32, 0xFFFFFFFF),
    ],
)
def test_tensor_bitwise_unsigned_scalar_uses_same_width_signless_encoding(
    builder_name, tensor_dtype, scalar_dtype, all_ones
):
    """Unsigned tensor masks lower through their same-width signed IR companion."""
    span = ir.Span.unknown()
    lhs = _bitwise_tensor_var([64], dtype=tensor_dtype, name="lhs")

    literal_call = getattr(ir.op.tensor, builder_name)(lhs, all_ones)
    explicit_call = getattr(ir.op.tensor, builder_name)(lhs, ir.ConstInt(0x55, scalar_dtype, span))
    assert isinstance(literal_call.args[1], ir.ConstInt)
    assert literal_call.args[1].dtype == scalar_dtype
    assert literal_call.args[1].value == -1
    assert explicit_call.args[1].type.dtype == scalar_dtype

    with pytest.raises(ValueError, match=r"same-width signless scalar"):
        getattr(ir.op.tensor, builder_name)(lhs, ir.ConstInt(1, tensor_dtype, span))


@pytest.mark.parametrize(("builder_name", "op_name"), _BITWISE_SCALAR_VALID_SHAPE_OPS)
def test_tensor_bitwise_scalar_preserves_partial_valid_shape(builder_name, op_name):
    """The dtype-preserving scalar path must also keep content validity."""
    span = ir.Span.unknown()
    view = ir.TensorView(layout=ir.TensorLayout.ND, valid_shape=[60, 120])
    lhs = ir.Var("lhs", ir.TensorType([64, 128], DataType.INT16, tensor_view=view), span)

    call = getattr(ir.op.tensor, builder_name)(lhs, 4)

    assert call.op.name == op_name
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.INT16
    assert result_type.tensor_view is not None
    assert _const_int_values(result_type.tensor_view.valid_shape) == [60, 120]


def test_tensor_xors_does_not_claim_partial_valid_shape_before_scratch_support():
    """Scalar XOR shares the full-valid automatic scratch limitation."""
    lhs = _partial_tensor_var([64, 128], [60, 120], name="lhs", dtype=DataType.INT16)

    result_type = ir.op.tensor.xors(lhs, 4).type

    assert isinstance(result_type, ir.TensorType)
    assert result_type.tensor_view is None


@pytest.mark.parametrize(("builder_name", "expected_op"), _BITWISE_SCALAR_DISPATCH)
def test_tensor_bitwise_auto_dispatches_scalar_rhs(builder_name, expected_op):
    """A scalar rhs routes the tensor-tensor entry point to its `*s` variant."""
    lhs = _bitwise_tensor_var([64], name="lhs")

    call = getattr(ir.op.tensor, builder_name)(lhs, 0xFF)

    assert call.op.name == expected_op


def test_tensor_not():
    """tensor.not preserves the int16 shape and dtype."""
    call = ir.op.tensor.not_(_bitwise_tensor_var([64, 128], dtype=DataType.INT16))

    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op("tensor.not").name
    result_type = call.type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.INT16
    assert _const_int_values(result_type.shape) == [64, 128]


def test_tensor_not_accepts_uint16():
    """UINT16 is the other dtype pto.tnot is defined for."""
    result_type = ir.op.tensor.not_(_bitwise_tensor_var([32], dtype=DataType.UINT16)).type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.UINT16


def test_tensor_not_preserves_partial_valid_shape():
    """tensor.not is a unary op, so it carries the input's valid region like tensor.neg."""
    span = ir.Span.unknown()
    view = ir.TensorView(stride=[], layout=ir.TensorLayout.ND, valid_shape=[64, 40], pad=ir.PadValue.null)
    partial = ir.Var("t", ir.TensorType([64, 128], DataType.INT16, tensor_view=view), span)

    result_type = ir.op.tensor.not_(partial).type

    assert isinstance(result_type, ir.TensorType)
    assert result_type.tensor_view is not None
    assert _const_int_values(result_type.tensor_view.valid_shape) == [64, 40]


@pytest.mark.parametrize("dtype", [DataType.INT32, DataType.FP32])
def test_tensor_not_rejects_non_16bit_dtype(dtype):
    """tensor.not matches tile.not: TNOT is a 16-bit-integer-element instruction."""
    with pytest.raises(ValueError, match=r"tensor\.not requires an int16 or uint16"):
        ir.op.tensor.not_(_bitwise_tensor_var([64], dtype=dtype))


@pytest.mark.parametrize(("builder_name", "op_name"), _BITWISE_BINARY_OPS)
def test_tensor_bitwise_rejects_float_operand(builder_name, op_name):
    """Bitwise/shift ops are integer-only — a float operand is rejected up front."""
    float_var = _bitwise_tensor_var([64], dtype=DataType.FP32, name="f")

    with pytest.raises(ValueError, match=rf"{op_name} requires an integer tensor dtype"):
        getattr(ir.op.tensor, builder_name)(float_var, float_var)


@pytest.mark.parametrize(("builder_name", "op_name"), _BITWISE_BINARY_OPS)
def test_tensor_bitwise_rejects_float_rhs(builder_name, op_name):
    """The rhs tensor must be integer too, not just the lhs."""
    float_var = _bitwise_tensor_var([64], dtype=DataType.FP32, name="f")

    with pytest.raises(ValueError, match=rf"{op_name} requires an integer tensor dtype"):
        getattr(ir.op.tensor, builder_name)(_bitwise_tensor_var([64]), float_var)


@pytest.mark.parametrize("builder_name", ["and_", "or_", "xor"])
@pytest.mark.parametrize("dtype", [DataType.INT64, DataType.UINT64])
def test_tensor_bitwise_binary_rejects_unsupported_64bit_dtype(builder_name, dtype):
    """Tensor bitwise dtypes must be implementable by the strict tile lowering."""
    value = _bitwise_tensor_var([64], dtype=dtype)

    with pytest.raises(ValueError, match=r"INT8.*INT32"):
        getattr(ir.op.tensor, builder_name)(value, value)


@pytest.mark.parametrize("builder_name", ["ands", "ors", "xors"])
@pytest.mark.parametrize("dtype", [DataType.INT64, DataType.UINT64])
def test_tensor_bitwise_scalar_rejects_unsupported_64bit_dtype(builder_name, dtype):
    """Tensor-scalar bitwise calls reject widths unavailable in tile PTOAS."""
    value = _bitwise_tensor_var([64], dtype=dtype)

    with pytest.raises(ValueError, match=r"INT8.*INT32"):
        getattr(ir.op.tensor, builder_name)(value, 1)


@pytest.mark.parametrize(("builder_name", "op_name"), _BITWISE_BINARY_OPS)
def test_tensor_bitwise_rejects_broadcast(builder_name, op_name):
    """There is no tile.row_expand_and, so a broadcasting pair cannot lower."""
    lhs = _bitwise_tensor_var([64, 128], name="lhs")
    col_vec = _bitwise_tensor_var([64, 1], name="col")

    with pytest.raises(ValueError, match=rf"{op_name} requires both operands to have the same shape"):
        getattr(ir.op.tensor, builder_name)(lhs, col_vec)


@pytest.mark.parametrize(("builder_name", "op_name"), _BITWISE_BINARY_OPS)
def test_tensor_bitwise_rejects_rank_mismatch(builder_name, op_name):
    """A rank mismatch is the other shape the hardware cannot broadcast."""
    with pytest.raises(ValueError, match=rf"{op_name} requires both operands to have the same shape"):
        getattr(ir.op.tensor, builder_name)(
            _bitwise_tensor_var([64, 128]), _bitwise_tensor_var([128], name="rhs")
        )


@pytest.mark.parametrize(("builder_name", "op_name"), [("shls", "tensor.shls"), ("shrs", "tensor.shrs")])
def test_tensor_shift_rejects_negative_constant(builder_name, op_name):
    """Nothing downstream range-checks the shift count, so catch a constant here."""
    with pytest.raises(ValueError, match=rf"{op_name} requires a non-negative shift count"):
        getattr(ir.op.tensor, builder_name)(_bitwise_tensor_var([64]), -1)


@pytest.mark.parametrize("builder_name", ["ands", "ors", "xors"])
def test_tensor_bitwise_scalar_allows_negative_mask(builder_name):
    """A negative mask is meaningful (-1 sets every bit) — only shifts are guarded."""
    result_type = getattr(ir.op.tensor, builder_name)(_bitwise_tensor_var([64]), -1).type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.INT32


@pytest.mark.parametrize(("builder_name", "op_name"), _BITWISE_SCALAR_OPS)
def test_tensor_bitwise_scalar_rejects_float_scalar(builder_name, op_name):
    """A float mask or shift count is meaningless; the ISA form takes an integer."""
    span = ir.Span.unknown()
    float_scalar = ir.ConstFloat(1.5, DataType.FP32, span)

    with pytest.raises(ValueError, match=rf"{op_name} requires the shift/bitwise scalar"):
        getattr(ir.op.tensor, builder_name)(_bitwise_tensor_var([64]), float_scalar)


@pytest.mark.parametrize(("builder_name", "op_name"), _BITWISE_SCALAR_OPS)
def test_tensor_bitwise_scalar_rejects_float_tensor(builder_name, op_name):
    """The tensor operand of a `*s` form must be integer as well."""
    float_var = _bitwise_tensor_var([64], dtype=DataType.FP32, name="f")

    with pytest.raises(ValueError, match=rf"{op_name} requires an integer tensor dtype"):
        getattr(ir.op.tensor, builder_name)(float_var, 4)


@pytest.mark.parametrize("op_name", ["and_", "or_", "xor"])
def test_tensor_bitwise_rejects_mixed_integer_widths(op_name):
    """Tensor AND/OR/XOR require the exact dtype equality enforced by tile lowering."""
    lhs = _bitwise_tensor_var([64], dtype=DataType.INT16, name="lhs")
    rhs = _bitwise_tensor_var([64], dtype=DataType.INT32, name="rhs")

    with pytest.raises(ValueError, match=r"same dtype"):
        getattr(ir.op.tensor, op_name)(lhs, rhs)


@pytest.mark.parametrize("op_name", ["shl", "shr"])
def test_tensor_shift_keeps_lhs_dtype(op_name):
    """The shift count never widens the result — mirrors DeduceTileOpShiftBinaryType."""
    lhs = _bitwise_tensor_var([64], dtype=DataType.INT16, name="lhs")
    shift = _bitwise_tensor_var([64], dtype=DataType.INT32, name="shift")

    result_type = getattr(ir.op.tensor, op_name)(lhs, shift).type
    assert isinstance(result_type, ir.TensorType)
    assert result_type.dtype == DataType.INT16


def test_tensor_bitwise_dsl_surface_is_complete():
    """All 11 bitwise ops are reachable from pl.tensor (the gap issue #2216 reports)."""
    names = ["and_", "ands", "or_", "ors", "xor", "xors", "not_", "shl", "shls", "shr", "shrs"]
    assert [n for n in names if not hasattr(pl.tensor, n)] == []


def test_tensor_bitwise_unified_dispatch_by_operand_kind():
    """pl.and_ routes a Tensor operand to the tensor op and a Tile operand to the tile op."""

    @pl.program
    class Program:
        @pl.function
        def main(
            self,
            x: pl.Tensor[[128, 128], pl.INT32],
            mask: pl.Tensor[[128, 128], pl.INT32],
            destination: pl.Out[pl.Tensor[[128, 128], pl.INT32]],
        ) -> pl.Tensor[[128, 128], pl.INT32]:
            return pl.assemble(destination, pl.and_(x, mask), [0, 0])

    assert "tensor.and_(" in str(Program)


def test_tile_bitwise_unified_dispatch_still_reaches_tile_ops():
    """Promoting pl.and_ to unified dispatch must not change the Tile path."""

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            a: pl.Tensor[[128, 128], pl.INT32],
            b: pl.Tensor[[128, 128], pl.INT32],
            output: pl.Out[pl.Tensor[[128, 128], pl.INT32]],
        ) -> pl.Tensor[[128, 128], pl.INT32]:
            tile_a: pl.Tile[[32, 32], pl.INT32] = pl.load(a, [0, 0], [32, 32])
            tile_b: pl.Tile[[32, 32], pl.INT32] = pl.load(b, [0, 0], [32, 32])
            tile_c: pl.Tile[[32, 32], pl.INT32] = pl.and_(tile_a, tile_b)
            tile_d: pl.Tile[[32, 32], pl.INT32] = pl.shls(tile_c, 2)
            return pl.store(tile_d, [0, 0], output)

    ir_str = str(Program)
    assert "tile.and_(" in ir_str
    assert "tile.shls(" in ir_str


def _int_tile(shape: list[int], name: str = "t") -> pl.Tile:
    span = ir.Span.unknown()
    dims = [ir.ConstInt(d, DataType.INT32, span) for d in shape]
    return pl.Tile(expr=ir.Var(name, ir.TileType(dims, DataType.INT32), span))


def test_unified_xor_requires_tmp_for_tile_input():
    """The tile path owns its scratch buffer, so omitting tmp must say so.

    The overloads already reject this statically; the ignore is what lets the test
    confirm the runtime guard behind them.
    """
    tile = _int_tile([32])

    with pytest.raises(TypeError, match=r"Tile inputs require an explicit scratch tile"):
        pl.xor(tile, tile)  # type: ignore[arg-type]


def test_unified_xor_rejects_tmp_for_tensor_input():
    """Passing tmp on the tensor path is a mistake: the conversion allocates it."""
    span = ir.Span.unknown()
    dims = [ir.ConstInt(32, DataType.INT32, span)]
    tensor = pl.Tensor(expr=ir.Var("x", ir.TensorType(dims, DataType.INT32), span))

    with pytest.raises(TypeError, match=r"must not pass tmp"):
        pl.xor(tensor, tensor, _int_tile([32], name="tmp"))  # type: ignore[arg-type]


def test_unified_xor_keeps_three_arg_tile_form():
    """pl.xor(lhs, rhs, tmp) is pre-existing API — unified dispatch must preserve it."""

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            a: pl.Tensor[[128, 128], pl.INT32],
            b: pl.Tensor[[128, 128], pl.INT32],
            output: pl.Out[pl.Tensor[[128, 128], pl.INT32]],
        ) -> pl.Tensor[[128, 128], pl.INT32]:
            tile_a: pl.Tile[[32, 32], pl.INT32] = pl.load(a, [0, 0], [32, 32])
            tile_b: pl.Tile[[32, 32], pl.INT32] = pl.load(b, [0, 0], [32, 32])
            tmp: pl.Tile[[32, 32], pl.INT32] = pl.tile.create(
                [32, 32], dtype=pl.INT32, target_memory=pl.MemorySpace.Vec
            )
            tile_c: pl.Tile[[32, 32], pl.INT32] = pl.xor(tile_a, tile_b, tmp)
            return pl.store(tile_c, [0, 0], output)

    assert "tile.xor(" in str(Program)


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"target_type": DataType.FP16, "mode": -1}, "mode must be in"),
        ({"target_type": DataType.FP16, "mode": 7}, "mode must be in"),
        ({"target_type": -1, "mode": 2}, "target_type code"),
        ({"target_type": DataType.FP16.code() + 256, "mode": 2}, "target_type code"),
    ],
)
def test_tensor_cast_rejects_invalid_raw_attributes(kwargs, message):
    """Invalid raw IR must fail at construction, before native-rule lookup."""
    span = ir.Span.unknown()
    source = ir.Var("source", ir.TensorType([16, 32], DataType.FP32), span)
    with pytest.raises(ValueError, match=message):
        ir.create_op_call("tensor.cast", [source], kwargs, span)


def test_tensor_cast_accepts_integer_destination_code():
    span = ir.Span.unknown()
    source = ir.Var("source", ir.TensorType([16, 32], DataType.FP32), span)
    call = ir.create_op_call("tensor.cast", [source], {"target_type": DataType.FP16.code(), "mode": 2}, span)
    assert isinstance(call.type, ir.TensorType)
    assert call.type.dtype == DataType.FP16


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
