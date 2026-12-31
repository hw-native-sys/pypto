# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Detached operation contracts before a tracing driver is installed."""

from typing import Any, cast

import pypto.language as pl
import pytest
from pypto import ir
from pypto.ir.utils import derived_return_types, first_return_value_types, return_value_types
from pypto.language.ambient import active_frame, reset_active_frame, set_active_frame
from pypto.language.diagnostics import InvalidOperationError
from pypto.language.op._validation import classify_op_errors, normalize_call_attrs
from pypto.language.op.marker import Marker
from pypto.language.protocol import is_staged
from pypto.language.typing.type_utils import from_int


def test_detached_marker_preserves_directions_and_literal_types():
    def kernel(value: pl.Scalar[pl.INT32], output: pl.Out[pl.Tensor[[8], pl.FP32]]) -> pl.Scalar[pl.INT32]:
        return value

    marker = Marker(kernel)
    output = pl.tensor.create([8], pl.FP32)
    result = marker(3, output, attrs={"test_tag": "detached"})
    assert is_staged(result)
    call = result.unwrap()
    assert isinstance(call, ir.Call)
    assert marker.param_directions == [ir.ParamDirection.In, ir.ParamDirection.Out]
    assert call.args[0].type == ir.ScalarType(pl.INDEX)
    assert call.args[1] is output.unwrap()
    assert call.type == ir.ScalarType(pl.INT32)
    assert dict(call.attrs)["test_tag"] == "detached"
    assert active_frame() is None


def test_detached_marker_multi_return_binds_producer_once():
    def kernel(value: pl.Scalar[pl.INT32]) -> tuple[pl.Scalar[pl.INT32], pl.Scalar[pl.FP32]]:
        raise NotImplementedError

    class BindContext:
        def __init__(self):
            self.producers = []

        def let_temp(self, expr, hint):
            self.producers.append(expr)
            return ir.Var(hint, expr.type, ir.Span.unknown())

    result: Any = Marker(kernel)(from_int(3, pl.INT32))
    first, second = result
    context = BindContext()
    first.__trace_bind__(context, "first")
    second.__trace_bind__(context, "second")
    assert len(context.producers) == 1
    assert first.unwrap().tuple is second.unwrap().tuple
    assert first.unwrap().type == ir.ScalarType(pl.INT32)
    assert second.unwrap().type == ir.ScalarType(pl.FP32)


def test_marker_rejects_call_shape_before_emission():
    def kernel(value: pl.Scalar[pl.INT32]) -> pl.Scalar[pl.INT32]:
        return value

    marker = Marker(kernel)
    with pytest.raises(TypeError, match="expects 1 argument"):
        marker()
    with pytest.raises(TypeError, match="keyword arguments"):
        marker(value=1)
    with pytest.raises(TypeError, match="Orchestrator"):
        marker(1, device=0)


def test_orchestrator_marker_accepts_worker_and_canonicalizes_device():
    def kernel(value: pl.Scalar[pl.INT32]) -> pl.Scalar[pl.INT32]:
        return value

    marker = Marker(kernel, role=ir.Role.Orchestrator)
    worker_call = marker(1, worker=2).unwrap()
    device_call = marker(1, device=3).unwrap()
    assert dict(worker_call.attrs)["worker"].value == 2
    assert dict(device_call.attrs)["worker"].value == 3
    with pytest.raises(TypeError, match="only one of worker= or device="):
        marker(1, worker=2, device=3)


def test_marker_resolves_postponed_shaped_direction_annotation():
    rows = 8

    def kernel(
        output: "pl.Out[pl.Tensor[[rows], pl.FP32]]",
    ) -> "pl.Tensor[[rows], pl.FP32]":
        return output

    marker = Marker(kernel, localns={"rows": rows})
    assert marker.param_directions == [ir.ParamDirection.Out]
    output = pl.tensor.create([8], pl.FP32)
    assert marker(output).unwrap().type == output.unwrap().type


def test_marker_adapts_annotationless_parser_function_return():
    @pl.function
    def identity(value: pl.Scalar[pl.INT32]):
        return value

    assert list(identity.return_types) == []
    expected = [ir.ScalarType(pl.INT32)]
    assert return_value_types(identity) == expected
    assert derived_return_types(identity) == expected
    assert first_return_value_types(identity) == expected
    marker = Marker._from_ir_function(identity)
    assert marker.declared_return_types == []
    assert marker(from_int(1, pl.INT32)).unwrap().type == expected[0]


def test_marker_adapts_conflicting_returns_without_missing_fallback():
    """Conflicting body returns stay unknown instead of crashing the adapter."""
    span = ir.Span.unknown()
    body = ir.SeqStmts(
        [
            ir.ReturnStmt([ir.ConstInt(1, pl.INT32, span)], span),
            ir.ReturnStmt([ir.ConstFloat(1.0, pl.FP32, span)], span),
        ],
        span,
    )
    function = ir.Function("conflicting_returns", [], [], body, span)

    marker = Marker._from_ir_function(function)

    assert marker.body_derived_return_types == []
    assert isinstance(marker().unwrap().type, ir.UnknownType)


def test_operation_attrs_normalize_facades_without_changing_producer():
    value = pl.tensor.create([8], pl.FP32)
    routed_add: Any = classify_op_errors(pl.add)
    result = routed_add(value, value, attrs={"test_tag": "routed"})
    assert result.unwrap().op.name == ir.get_op("tensor.add").name
    assert result.unwrap().args[0] is value.unwrap()
    assert dict(result.unwrap().attrs)["test_tag"] == "routed"
    scalar = from_int(1, pl.INT32)
    assert normalize_call_attrs({"values": (scalar, 2)}, "add")["values"] == [scalar.unwrap(), 2]
    with pytest.raises(TypeError, match="string literals"):
        normalize_call_attrs({1: "invalid"}, "add")


def test_operation_attrs_normalize_explicit_attrs_and_preserve_trace_bind():
    tile = pl.tile.create([8, 8], pl.FP32)
    predicate = from_int(1, pl.INT32)

    result = pl.tile.add(tile, tile, attrs={"predicate": predicate})

    call = result.unwrap()
    assert isinstance(call, ir.Call)
    assert call.attrs["predicate"] is predicate.unwrap()

    dim = pl.tensor.dim(pl.tensor.create([8, 8], pl.FP32), 0, attrs={"test_tag": "kept"})
    assert dim.unwrap().attrs["test_tag"] == "kept"
    assert hasattr(dim, "__trace_bind__")


def test_operation_attrs_errors_are_classified_for_explicit_attrs():
    tile = pl.tile.create([8, 8], pl.FP32)
    token = set_active_frame(object())
    try:
        with pytest.raises(InvalidOperationError, match="add.*string literals"):
            pl.tile.add(tile, tile, attrs=cast(Any, {1: "invalid"}))
    finally:
        reset_active_frame(token)


def test_active_frame_error_boundary_restores_nested_context():
    @classify_op_errors
    def failing_operation():
        raise ValueError("invalid operand")

    @classify_op_errors
    def internal_failure():
        raise AssertionError("internal invariant")

    with pytest.raises(ValueError, match="invalid operand"):
        failing_operation()
    outer = object()
    outer_token = set_active_frame(outer)
    try:
        inner = object()
        inner_token = set_active_frame(inner)
        try:
            with pytest.raises(InvalidOperationError, match="failing_operation"):
                failing_operation()
            with pytest.raises(AssertionError, match="internal invariant"):
                internal_failure()
            assert active_frame() is inner
        finally:
            reset_active_frame(inner_token)
        assert active_frame() is outer
    finally:
        reset_active_frame(outer_token)
    assert active_frame() is None


@pytest.mark.parametrize(
    ("operation", "args"),
    [
        (pl.sqrt, (1,)),
        (pl.reshape, (1, [2])),
        (pl.transpose, (1, 0, 1)),
        (pl.col_max, (1,)),
    ],
)
def test_unified_dispatch_rejects_non_staged_operands(operation, args):
    with pytest.raises(TypeError, match="expected Tensor or Tile"):
        operation(*args)


@pytest.mark.parametrize("workspace", [0, None])
def test_set_ffts_rejects_non_tensor_workspace(workspace):
    """Keep invalid FFTS operands inside the normal operation error boundary."""
    with pytest.raises(TypeError, match="set_ffts workspace must be a Tensor"):
        pl.system.set_ffts(workspace)


def test_tensor_quant_mx_attrs_stay_on_shared_call():
    src = pl.tensor.create([16, 64], pl.BF16)

    pair = pl.quant_mx(src, group_axis=1, attrs={"test_tag": "kept"})

    assert is_staged(pair)
    producer = pair.unwrap()
    assert dict(producer.attrs)["test_tag"] == "kept"
    data, scale = pair
    assert data.unwrap().tuple is scale.unwrap().tuple


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
