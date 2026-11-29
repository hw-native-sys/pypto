# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Physical layout contracts established by tensor.slice type deduction."""

import pytest
from pypto import DataType, ir
from pypto.ir.op import tensor


def _source(shape, *, layout=ir.TensorLayout.ND, strides=None):
    view = None
    if strides is not None or layout != ir.TensorLayout.ND:
        view = ir.TensorView(strides or [], layout)
    return ir.Var("source", ir.TensorType(shape, DataType.FP32, tensor_view=view), ir.Span.unknown())


def _assert_strides(call, expected, *, layout=ir.TensorLayout.ND):
    view = call.type.tensor_view
    assert view is not None
    assert view.layout == layout
    assert all(isinstance(stride, ir.ConstInt) for stride in view.stride)
    assert [stride.value for stride in view.stride] == expected


def test_same_shape_dense_and_strided_views_have_distinct_layouts():
    source = _source([32, 32768])
    slab = tensor.slice(source, [4, 32768], [0, 0])
    dense = tensor.reshape(slab, [32, 4096])
    strided = tensor.slice(source, [32, 4096], [0, 0])

    # Reshape establishes pitch 4096 after a packed slab. Cropping columns
    # retains pitch 32768 despite producing the same logical shape.
    assert isinstance(slab.type, ir.TensorType)
    assert slab.type.tensor_view is None
    ir.assert_structural_equal(dense.type, ir.TensorType([32, 4096], DataType.FP32))
    assert isinstance(strided.type, ir.TensorType)
    assert all(
        isinstance(dim, ir.ConstInt) and dim.value == expected
        for dim, expected in zip(strided.type.shape, [32, 4096], strict=True)
    )
    _assert_strides(strided, [32768, 1])


def test_reshape_rebuilds_pitch_from_an_explicit_packed_slab():
    source = _source([4, 32768], strides=[32768, 1])
    result = tensor.reshape(source, [32, 4096])

    ir.assert_structural_equal(result.type, ir.TensorType([32, 4096], DataType.FP32))


def test_nested_slice_keeps_the_original_parent_pitch():
    source = _source([16, 640])
    first = tensor.slice(source, [8, 256], [2, 32])
    second = tensor.slice(first, [4, 128], [1, 16])

    _assert_strides(first, [640, 1])
    _assert_strides(second, [640, 1])


@pytest.mark.parametrize("strides", [None, [1, 96]], ids=["implicit_packed", "explicit_pitched"])
def test_dn_slice_retains_column_pitch(strides):
    source = _source([64, 32], layout=ir.TensorLayout.DN, strides=strides)
    result = tensor.slice(source, [16, 32], [8, 0])

    _assert_strides(result, [1, 64 if strides is None else 96], layout=ir.TensorLayout.DN)


@pytest.mark.parametrize(
    ("layout", "expected"),
    [(ir.TensorLayout.ND, [64, 1]), (ir.TensorLayout.DN, [1, 4])],
    ids=["nd", "dn"],
)
def test_slice_drop_dims_removes_matching_physical_stride_axes(layout, expected):
    source = _source([2, 4, 64], layout=layout)
    result = tensor.slice(source, [1, 3, 16], [1, 1, 8], drop_dims=[0])

    assert isinstance(result.type, ir.TensorType)
    assert all(
        isinstance(dim, ir.ConstInt) and dim.value == expected
        for dim, expected in zip(result.type.shape, [3, 16], strict=True)
    )
    _assert_strides(result, expected, layout=layout)


def test_slice_dropping_a_trailing_axis_retains_nonunit_stride():
    source = _source([4, 8])
    result = tensor.slice(source, [4, 1], [0, 3], drop_dims=[1])

    assert isinstance(result.type, ir.TensorType)
    assert all(
        isinstance(dim, ir.ConstInt) and dim.value == expected
        for dim, expected in zip(result.type.shape, [4], strict=True)
    )
    _assert_strides(result, [8])


@pytest.mark.parametrize(
    ("layout", "shape", "offset", "strides"),
    [
        (ir.TensorLayout.ND, [16, 64], [0, 0], None),
        (ir.TensorLayout.ND, [4, 64], [3, 0], [64, 1]),
        (ir.TensorLayout.DN, [16, 64], [0, 0], None),
        (ir.TensorLayout.DN, [16, 8], [0, 3], None),
    ],
    ids=["nd_noop", "explicit_packed_slab", "dn_noop", "dn_columns"],
)
def test_packed_slices_keep_implicit_stride_spelling(layout, shape, offset, strides):
    source = _source([16, 64], layout=layout, strides=strides)
    result = tensor.slice(source, shape, offset)
    assert isinstance(result.type, ir.TensorType)
    view = result.type.tensor_view

    if layout == ir.TensorLayout.ND:
        assert view is None
    else:
        assert view is not None
        assert view.layout == layout
        assert list(view.stride) == []


@pytest.mark.parametrize("distributed", [False, True], ids=["tensor", "distributed"])
def test_slice_layout_preserves_validity_padding_and_tensor_kind(distributed):
    source_type = ir.DistributedTensorType if distributed else ir.TensorType
    view = ir.TensorView([], ir.TensorLayout.ND, valid_shape=[12, 60], pad=ir.PadValue.zero)
    source = ir.Var("source", source_type([16, 64], DataType.FP32, tensor_view=view), ir.Span.unknown())
    result = tensor.slice(source, [8, 32], [6, 8])

    assert isinstance(result.type, ir.TensorType)
    assert isinstance(result.type, ir.DistributedTensorType) == distributed
    _assert_strides(result, [64, 1])
    view = result.type.tensor_view
    assert view is not None
    assert all(
        isinstance(dim, ir.ConstInt) and dim.value == expected
        for dim, expected in zip(view.valid_shape, [6, 32], strict=True)
    )
    assert view.pad == ir.PadValue.zero


def test_symbolic_parent_pitch_remains_in_a_fixed_width_slice_type():
    width = ir.Var("width", ir.ScalarType(DataType.INDEX), ir.Span.unknown())
    source = _source([8, width])
    result = tensor.slice(source, [4, 16], [0, 0])
    assert isinstance(result.type, ir.TensorType)
    view = result.type.tensor_view

    # The pitch is not the fixed window width. Outlining must capture a
    # stride-only symbol separately when it is absent from the result shape.
    assert view is not None
    ir.assert_structural_equal(view.stride[0], width)
    assert isinstance(view.stride[1], ir.ConstInt)
    assert view.stride[1].value == 1


def test_symbolic_packed_slab_keeps_implicit_stride_spelling():
    width = ir.Var("width", ir.ScalarType(DataType.INDEX), ir.Span.unknown())
    source = _source([8, width])
    result = tensor.slice(source, [4, width], [0, 0])

    assert isinstance(result.type, ir.TensorType)
    assert result.type.tensor_view is None


def test_rank_reinterpreting_slice_does_not_infer_rectangular_strides():
    source = _source([2, 16, 64])
    result = tensor.slice(source, [8, 32], [0, 0])

    assert isinstance(result.type, ir.TensorType)
    assert result.type.tensor_view is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
