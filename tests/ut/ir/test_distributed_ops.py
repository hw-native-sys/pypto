# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tests for distributed ops registered via OpRegistry.

After the MemRef-mirror redesign:

* ``WindowBufferType`` is a singleton (no per-instance fields).
* ``WindowBuffer`` is a :class:`Var` subclass with no ``name``/``dtype``
  fields; it wraps a base ``Var(PtrType)`` plus a per-rank byte size and
  host-staging flags. Constructed by the comm-collection pass.
* ``pld.tensor.alloc_window_buffer(size, name=...)`` is pure-allocation and
  returns the singleton :class:`PtrType` (same as ``tile.alloc``).
* ``pld.tensor.window(buf, shape, dtype=...)`` consumes a ``Ptr`` and returns
  :class:`DistributedTensorType`; ``window_buffer`` back-reference is
  ``None`` at parse time and filled in by the comm-collection pass later.
"""

from importlib import resources
from types import SimpleNamespace
from typing import Any, cast

import pypto
import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import DataType, ir
from pypto.ir.op.distributed import system_ops as dist_system_ops
from pypto.ir.op.distributed import tensor_ops as dist_tensor_ops
from pypto.ir.op.distributed import tile_ops as dist_tile_ops
from pypto.language.ambient import reset_active_frame, set_active_frame
from pypto.language.diagnostics import InvalidOperationError
from pypto.language.distributed.op import system_ops as dsl_dist_system
from pypto.language.distributed.op import tensor_ops as dsl_dist_tensor
from pypto.language.distributed.op import tensor_ops as dsl_tensor_ops
from pypto.language.distributed.op import unified_ops as dsl_unified
from pypto.language.distributed.op.tensor_ops import _validate_chunk, _validate_pipeline
from pypto.language.distributed.typing.distributed_tensor import DistributedTensor
from pypto.language.typing import AsyncEvent, AsyncSession
from pypto.language.typing.tensor import Tensor
from pypto.pypto_core import ir as _ir


def _make_shape_tuple(values: list[int], span: ir.Span) -> ir.MakeTuple:
    return ir.MakeTuple([ir.ConstInt(v, DataType.INT64, span) for v in values], span)


def _make_tile_var(name: str, shape: list[int], dtype: DataType, span: ir.Span) -> ir.Var:
    return ir.Var(
        name,
        ir.TileType([ir.ConstInt(v, DataType.INT64, span) for v in shape], dtype),
        span,
    )


# ---------------------------------------------------------------------------
# WindowBufferType singleton
# ---------------------------------------------------------------------------


def test_window_buffer_type_is_singleton():
    """``WindowBufferType.get()`` returns a structurally-equal instance every call."""
    a = ir.WindowBufferType.get()
    b = ir.WindowBufferType.get()
    assert a is b
    assert ir.structural_equal(a, ir.WindowBufferType())


# ---------------------------------------------------------------------------
# pld.tensor.alloc_window_buffer op
# ---------------------------------------------------------------------------


def test_alloc_window_buffer_returns_ptr_type():
    """Pure-allocation: alloc returns the singleton PtrType (mirrors tile.alloc)."""
    span = ir.Span.unknown()
    size = ir.ConstInt(1024, DataType.INT64, span)
    call = ir.create_op_call(
        "pld.tensor.alloc_window_buffer",
        [size],
        {"name": "buf"},
        span,
    )
    assert isinstance(call.type, ir.PtrType)
    # Op preserves the parser-injected name kwarg for downstream consumers.
    assert call.kwargs["name"] == "buf"
    # No dtype kwarg on the op surface — alloc is dtype-agnostic.
    assert "dtype" not in call.kwargs


@pytest.mark.parametrize("shape_form", [False, True])
@pytest.mark.parametrize("with_attrs", [False, True])
def test_executed_window_allocation_binds_name_and_preserves_storage(shape_form, with_attrs):
    """Executed allocation defers naming without losing host backing or source metadata."""
    attrs = {"test_tag": "allocation"} if with_attrs else None
    allocate = cast(Any, pld.tensor.alloc_window_buffer)
    if shape_form:
        buffer = allocate([8, 16], dtype=pl.INT32, memory_source="host", init="data", attrs=attrs)
    else:
        buffer = allocate(512, memory_source="host", init="data", attrs=attrs)
    other = pld.tensor.alloc_window_buffer(512)
    original = buffer.unwrap()
    other_call = other.unwrap()
    assert isinstance(original, ir.Call)
    assert isinstance(other_call, ir.Call)
    assert original.kwargs["name"] != other_call.kwargs["name"]
    rebound = getattr(buffer, "__trace_bind__")(None, "buffer")
    call = rebound.unwrap()
    assert isinstance(call, ir.Call)
    assert call.kwargs == {**original.kwargs, "name": "buffer"}
    assert ir.structural_equal(call.args[0], original.args[0])
    assert ir.structural_equal(call.type, original.type)
    assert str(call.span) == str(original.span)
    assert dict(call.attrs) == (attrs or {})
    assert not hasattr(rebound, "__trace_bind__")
    assert original.kwargs["name"] != "buffer"


def test_executed_window_explicit_name_needs_no_bind_hook():
    buffer = pld.tensor.alloc_window_buffer(512, name="buffer")
    call = buffer.unwrap()
    assert isinstance(call, ir.Call)
    assert call.kwargs["name"] == "buffer"
    assert not hasattr(buffer, "__trace_bind__")


@pytest.mark.parametrize("operation", [pld.world_size, pld.num_workers])
@pytest.mark.parametrize("inside_device", [False, True])
def test_executed_topology_query_respects_frame_scope(operation, inside_device):
    token = set_active_frame(SimpleNamespace(is_inside_device_scope=lambda: inside_device))
    try:
        if inside_device:
            with pytest.raises(InvalidOperationError, match="not inside InCore / SPMD scopes"):
                operation()
        else:
            assert isinstance(operation().unwrap(), ir.Call)
    finally:
        reset_active_frame(token)


@pytest.mark.parametrize(
    "module, namespace", [(pld.system, "system"), (pld.tensor, "tensor"), (pld.tile, "tile")]
)
def test_executed_unknown_distributed_operation_identifies_namespace(module, namespace):
    with pytest.raises(AttributeError, match=rf"pld\.{namespace}\.unknown_operation"):
        getattr(module, "unknown_operation")
    assert not hasattr(module, "unknown_operation")


def test_executed_notify_preserves_call_site_attrs():
    buffer = pld.tensor.alloc_window_buffer(32, name="signal_buffer")
    signal = pld.tensor.window(buffer, [2, 4], dtype=pl.INT32)
    call = pld.system.notify(signal, 1, [0, 0], 1, op=pld.NotifyOp.Set, attrs={"core_placement": "aiv"})
    assert call.attrs["core_placement"] == "aiv"
    assert call.kwargs["op"] == pld.NotifyOp.Set


@pytest.mark.parametrize("kind", ["tensor", "tile"])
def test_executed_remote_store_routes_staged_values_and_attrs(kind):
    """The unified boundary preserves the typed source and distributed destination."""
    buffer = pld.alloc_window_buffer(4096, name="buffer")
    target = cast(Any, pld.window)(buffer, [64, 32], dtype=pl.FP16, attrs={"test_tag": "window"})
    source = pl.tensor.create([32, 16], pl.FP16) if kind == "tensor" else pl.tile.create([32, 16], pl.FP16)
    ctx = cast(Any, pld.get_comm_ctx)(target, attrs={"test_tag": "context"})
    peer = pld.rank(ctx)
    remote_store = cast(Any, pld.remote_store)
    token = set_active_frame(object())
    try:
        call = remote_store(source, target, peer, [0, 0], attrs={"test_tag": "distributed"})
    finally:
        reset_active_frame(token)
    assert isinstance(call, ir.Call)
    assert call.op.name == ir.get_op(f"pld.{kind}.remote_store").name
    assert call.args[0] is source.unwrap()
    assert call.args[1] is target.unwrap()
    assert call.args[2] is peer.unwrap()
    assert call.attrs["test_tag"] == "distributed"
    assert isinstance(ctx, pld.CommCtx)
    assert isinstance(target, pld.DistributedTensor)
    target_call, ctx_call = target.unwrap(), ctx.unwrap()
    assert isinstance(target_call, ir.Call)
    assert isinstance(ctx_call, ir.Call)
    assert target_call.attrs["test_tag"] == "window"
    assert ctx_call.attrs["test_tag"] == "context"


@pytest.mark.parametrize("traced", [False, True])
@pytest.mark.parametrize("namespace", ["system", "tensor", "tile", "unified"])
def test_executed_distributed_errors_use_shared_operation_boundary(namespace, traced):
    """Every distributed surface classifies user errors only in an active trace."""
    buffer = pld.alloc_window_buffer(4096, name="buffer")
    target = pld.window(buffer, [64, 32], dtype=pl.FP16)
    token = set_active_frame(object()) if traced else None
    try:
        error_type = InvalidOperationError if traced else (TypeError, ValueError)
        with pytest.raises(error_type):
            if namespace == "system":
                cast(Any, pld.system.rank)("invalid")
            elif namespace == "tensor":
                cast(Any, pld.tensor.alloc_window_buffer)([8, 16])
            elif namespace == "tile":
                cast(Any, pld.tile.remote_load)(target, 0, 0, [32, 16])
            else:
                cast(Any, pld.remote_store)("invalid", target, 0, [0, 0])
    finally:
        if token is not None:
            reset_active_frame(token)


def test_alloc_window_buffer_requires_non_empty_name():
    span = ir.Span.unknown()
    size = ir.ConstInt(4, DataType.INT64, span)
    with pytest.raises(ValueError, match="non-empty 'name'"):
        ir.create_op_call(
            "pld.tensor.alloc_window_buffer",
            [size],
            {"name": ""},
            span,
        )


# ---------------------------------------------------------------------------
# WindowBuffer Var subclass
# ---------------------------------------------------------------------------


def test_window_buffer_is_var_subclass_wrapping_ptr():
    """WindowBuffer is a Var whose type is the singleton WindowBufferType,
    wrapping a base Ptr Var (mirrors MemRef wrapping a base Ptr)."""
    span = ir.Span.unknown()
    base = ir.Var("buf", ir.PtrType(), span)
    size = ir.ConstInt(64, DataType.INT64, span)
    wb = ir.WindowBuffer(base, size, span=span)
    assert isinstance(wb, ir.Var)
    assert isinstance(wb.type, ir.WindowBufferType)
    # name_hint flows from base.name_hint — no separate name field on
    # WindowBuffer (mirrors MemRef).
    assert wb.name_hint == "buf"
    assert wb.base is base
    assert isinstance(wb.size, ir.ConstInt)
    assert wb.size.value == 64
    assert wb.load_from_host is False
    assert wb.store_to_host is False


# ---------------------------------------------------------------------------
# pld.tensor.window op
# ---------------------------------------------------------------------------


def test_window_returns_distributed_tensor_with_no_buffer_at_parse_time():
    """``pld.tensor.window(ptr, shape, dtype=...)`` returns DistributedTensorType
    with shape + dtype set; ``window_buffer`` is None until the
    comm-collection pass populates it."""
    span = ir.Span.unknown()
    base = ir.Var("buf", ir.PtrType(), span)
    shape = _make_shape_tuple([64], span)
    call = ir.create_op_call("pld.tensor.window", [base, shape], {"dtype": DataType.FP16}, span)
    assert isinstance(call.type, ir.DistributedTensorType)
    assert call.type.dtype == DataType.FP16
    assert len(call.type.shape) == 1
    assert isinstance(call.type.shape[0], ir.ConstInt)
    assert call.type.shape[0].value == 64
    # window_buffer back-reference is filled in by the comm-collection pass,
    # not by the op deducer — at parse time it is None.
    assert call.type.window_buffer is None


def test_window_rejects_non_ptr_arg():
    """A Var with a non-PtrType type cannot be passed to ``pld.tensor.window``."""
    span = ir.Span.unknown()
    tensor_type = ir.TensorType([ir.ConstInt(64, DataType.INT64, span)], DataType.FP32)
    bad = ir.Var("x", tensor_type, span)
    shape = _make_shape_tuple([64], span)
    with pytest.raises(ValueError, match="Ptr"):
        ir.create_op_call("pld.tensor.window", [bad, shape], {"dtype": DataType.FP32}, span)


def test_window_rejects_non_make_tuple_shape():
    span = ir.Span.unknown()
    base = ir.Var("buf", ir.PtrType(), span)
    bad_shape = ir.ConstInt(8, DataType.INT64, span)
    with pytest.raises(ValueError, match="shape tuple"):
        ir.create_op_call("pld.tensor.window", [base, bad_shape], {"dtype": DataType.FP32}, span)


# ---------------------------------------------------------------------------
# DistributedTensorType.window_buffer back-reference
# ---------------------------------------------------------------------------


def test_distributed_tensor_type_distinguishes_distinct_window_buffers():
    """Same shape + dtype but different window_buffer ⇒ structurally distinct."""
    span = ir.Span.unknown()
    base_a = ir.Var("buf_a", ir.PtrType(), span)
    base_b = ir.Var("buf_b", ir.PtrType(), span)
    wb_a = ir.WindowBuffer(base_a, ir.ConstInt(32, DataType.INT64, span), span=span)
    wb_b = ir.WindowBuffer(base_b, ir.ConstInt(32, DataType.INT64, span), span=span)
    shape = [ir.ConstInt(32, DataType.INT64, span)]
    dt_a = ir.DistributedTensorType(shape, DataType.FP32, wb_a)
    dt_b = ir.DistributedTensorType(shape, DataType.FP32, wb_b)
    assert dt_a.window_buffer is wb_a
    assert dt_b.window_buffer is wb_b
    assert not ir.structural_equal(dt_a, dt_b)


def test_distributed_tensor_type_with_and_without_window_buffer_differ():
    """Param-annotation form (no buffer) and bound form (with buffer) differ."""
    span = ir.Span.unknown()
    base = ir.Var("buf", ir.PtrType(), span)
    wb = ir.WindowBuffer(base, ir.ConstInt(32, DataType.INT64, span), span=span)
    shape = [ir.ConstInt(32, DataType.INT64, span)]
    dt_param = ir.DistributedTensorType(shape, DataType.FP32)
    dt_bound = ir.DistributedTensorType(shape, DataType.FP32, wb)
    assert dt_param.window_buffer is None
    assert dt_bound.window_buffer is wb
    assert not ir.structural_equal(dt_param, dt_bound)


# ---------------------------------------------------------------------------
# pld.system.world_size op
# ---------------------------------------------------------------------------


def test_world_size_returns_int64_scalar():
    """``pld.system.world_size()`` returns a scalar INT64 — the distributed device count."""
    span = ir.Span.unknown()
    call = ir.create_op_call("pld.system.world_size", [], {}, span)
    assert isinstance(call.type, ir.ScalarType)
    assert call.type.dtype == DataType.INT64
    assert call.args == []
    assert call.kwargs == {}


def test_world_size_rejects_positional_args():
    span = ir.Span.unknown()
    with pytest.raises(ValueError, match="no positional arguments"):
        ir.create_op_call("pld.system.world_size", [ir.ConstInt(0, DataType.INT64, span)], {}, span)


def test_world_size_rejects_kwargs():
    span = ir.Span.unknown()
    with pytest.raises(ValueError, match="no kwargs"):
        ir.create_op_call("pld.system.world_size", [], {"foo": 1}, span)


# ---------------------------------------------------------------------------
# pld.tensor.allreduce op
# ---------------------------------------------------------------------------


def test_tensor_allreduce_returns_src_type():
    span = ir.Span.unknown()
    src = _make_distributed_tensor_var("src", [16], DataType.FP32, span)
    signal = _make_distributed_tensor_var("signal", [4], DataType.INT32, span)
    call = dist_tensor_ops.allreduce(src, signal, op=ir.ReduceOp.Sum, span=span)
    assert call.type is src.type
    assert call.kwargs["op"] == int(ir.ReduceOp.Sum)
    assert call.kwargs["core_num"] == 1


@pytest.mark.parametrize(
    "reduce_op",
    [ir.ReduceOp.Sum, ir.ReduceOp.Max, ir.ReduceOp.Min, ir.ReduceOp.Prod],
)
def test_tensor_allreduce_accepts_every_reduce_op(reduce_op):
    span = ir.Span.unknown()
    src = _make_distributed_tensor_var("src", [16], DataType.FP32, span)
    signal = _make_distributed_tensor_var("signal", [4], DataType.INT32, span)
    call = dist_tensor_ops.allreduce(src, signal, op=reduce_op, span=span)
    assert call.type is src.type
    assert call.kwargs["op"] == int(reduce_op)


def test_tensor_allreduce_rejects_unknown_reduce_op_value():
    span = ir.Span.unknown()
    src = _make_distributed_tensor_var("src", [16], DataType.FP32, span)
    signal = _make_distributed_tensor_var("signal", [4], DataType.INT32, span)
    with pytest.raises(ValueError, match=r"ReduceOp\.Sum, Max, Min, or Prod"):
        ir.create_op_call(
            "pld.tensor.allreduce",
            [src, signal],
            {"op": 99, "mode": "mesh"},
            span,
        )


def test_tensor_allreduce_defaults_to_sum():
    span = ir.Span.unknown()
    src = _make_distributed_tensor_var("src", [16], DataType.FP32, span)
    signal = _make_distributed_tensor_var("signal", [4], DataType.INT32, span)
    call = dist_tensor_ops.allreduce(src, signal, span=span)
    assert call.type is src.type
    assert call.kwargs["op"] == int(ir.ReduceOp.Sum)


def test_tensor_allreduce_accepts_missing_signal_for_later_host_synthesis():
    span = ir.Span.unknown()
    src = _make_distributed_tensor_var("src", [16], DataType.FP32, span)
    call = dist_tensor_ops.allreduce(src, op=ir.ReduceOp.Sum, span=span)
    assert call.type is src.type
    assert len(call.args) == 1
    assert call.kwargs["op"] == int(ir.ReduceOp.Sum)


def test_tensor_allreduce_accepts_static_core_num():
    span = ir.Span.unknown()
    src = _make_distributed_tensor_var("src", [16], DataType.FP32, span)
    signal = _make_distributed_tensor_var("signal", [4, 8], DataType.INT32, span)
    call = dist_tensor_ops.allreduce(src, signal, core_num=4, span=span)
    assert call.kwargs["core_num"] == 4


@pytest.mark.parametrize(
    ("core_num", "error_type", "match"),
    [
        (True, TypeError, "compile-time int"),
        (0, ValueError, "must be positive"),
        (-1, ValueError, "must be positive"),
        (1.5, TypeError, "compile-time int"),
    ],
)
def test_tensor_allreduce_rejects_invalid_core_num(core_num, error_type, match):
    span = ir.Span.unknown()
    src = _make_distributed_tensor_var("src", [16], DataType.FP32, span)
    signal = _make_distributed_tensor_var("signal", [4], DataType.INT32, span)
    with pytest.raises(error_type, match=match):
        dist_tensor_ops.allreduce(src, signal, core_num=core_num, span=span)


def test_tensor_allreduce_runtime_core_num_is_an_operand():
    span = ir.Span.unknown()
    data = _make_distributed_tensor_var("data", [16], DataType.FP32, span)
    signal = _make_distributed_tensor_var("signal", [2, 4], DataType.INT32, span)
    width = ir.Var("width", ir.ScalarType(DataType.INT16), span)
    call = dist_tensor_ops.allreduce(data, signal, core_num=width, span=span)
    assert call.args[2] is width
    assert "core_num" not in call.kwargs
    with pytest.raises(ValueError, match="received core_num twice"):
        ir.create_op_call(
            "pld.tensor.allreduce", [data, signal, width], {"op": 0, "mode": "mesh", "core_num": 1}, span
        )
    with pytest.raises(ValueError, match="must be positive"):
        dist_tensor_ops.allreduce(data, signal, core_num=ir.ConstInt(0, DataType.INT16, span), span=span)


@pytest.mark.parametrize(
    "dtype", [DataType.INT8, DataType.UINT16, DataType.INT32, DataType.INT64, DataType.INDEX, DataType.FP32]
)
def test_tensor_allreduce_rejects_implicit_width_conversion(dtype):
    span = ir.Span.unknown()
    data = _make_distributed_tensor_var("data", [16], DataType.FP32, span)
    signal = _make_distributed_tensor_var("signal", [2, 4], DataType.INT32, span)
    width = ir.Var("width", ir.ScalarType(dtype), span)
    with pytest.raises(ValueError, match=r"Scalar\[INT16\]"):
        dist_tensor_ops.allreduce(data, signal, core_num=width, span=span)


def test_tensor_allreduce_rejects_explicit_none_signal():
    span = ir.Span.unknown()
    src = _make_distributed_tensor_var("src", [16], DataType.FP32, span)
    with pytest.raises(TypeError, match="signal cannot be None"):
        dist_tensor_ops.allreduce(src, cast(Any, None), op=ir.ReduceOp.Sum, span=span)


def test_dsl_tensor_allreduce_rejects_explicit_none_signal():
    span = ir.Span.unknown()
    src = DistributedTensor(expr=_make_distributed_tensor_var("src", [16], DataType.FP32, span))
    with pytest.raises(TypeError, match="signal cannot be None"):
        dsl_tensor_ops.allreduce(src, cast(Any, None), op=ir.ReduceOp.Sum)


def test_tensor_allreduce_accepts_dynamic_shape():
    span = ir.Span.unknown()
    n = ir.Var("n", ir.ScalarType(DataType.INT64), span)
    src = ir.Var("src", ir.DistributedTensorType([n], DataType.FP32), span)
    signal = _make_distributed_tensor_var("signal", [4], DataType.INT32, span)
    call = dist_tensor_ops.allreduce(src, signal, op=ir.ReduceOp.Sum, span=span)
    assert call.type is src.type


def test_tensor_allreduce_ring_accepts_dynamic_shape():
    """HOST ring allreduce type-deduces a dynamic-extent src (issue #2242).

    The ring builtin partitions src into NR balanced, potentially ragged chunks
    at runtime, so a dynamic extent needs no compile-time guard — mirror the
    mesh analogue above, with the ring's rank-2 ``[2*(NR-1) + 1, NR]`` signal
    (NR=4 -> ``[7, 4]``)."""
    span = ir.Span.unknown()
    n = ir.Var("n", ir.ScalarType(DataType.INT64), span)
    src = ir.Var("src", ir.DistributedTensorType([n], DataType.FP32), span)
    signal = _make_distributed_tensor_var("signal", [7, 4], DataType.INT32, span)
    call = dist_tensor_ops.allreduce(src, signal, op=ir.ReduceOp.Sum, mode="ring", span=span)
    assert call.type is src.type


def test_tensor_allreduce_rejects_plain_tensor_src():
    span = ir.Span.unknown()
    src = ir.Var("src", ir.TensorType([ir.ConstInt(16, DataType.INT64, span)], DataType.FP32), span)
    signal = _make_distributed_tensor_var("signal", [4], DataType.INT32, span)
    with pytest.raises(ValueError, match="DistributedTensor"):
        dist_tensor_ops.allreduce(src, signal, op=ir.ReduceOp.Sum, span=span)


def test_tensor_allreduce_rejects_non_int32_signal():
    span = ir.Span.unknown()
    src = _make_distributed_tensor_var("src", [16], DataType.FP32, span)
    signal = _make_distributed_tensor_var("signal", [4], DataType.FP32, span)
    with pytest.raises(ValueError, match="signal must have INT32 element type"):
        dist_tensor_ops.allreduce(src, signal, op=ir.ReduceOp.Sum, span=span)


def test_tensor_allreduce_accepts_non_rank1_signal():
    span = ir.Span.unknown()
    src = _make_distributed_tensor_var("src", [16], DataType.FP32, span)
    signal = _make_distributed_tensor_var("signal", [2, 2], DataType.INT32, span)
    call = dist_tensor_ops.allreduce(src, signal, op=ir.ReduceOp.Sum, span=span)
    assert call.type is src.type


def test_tensor_allreduce_accepts_fp16_target_dtype():
    span = ir.Span.unknown()
    src = _make_distributed_tensor_var("src", [16], DataType.FP16, span)
    signal = _make_distributed_tensor_var("signal", [4], DataType.INT32, span)
    call = dist_tensor_ops.allreduce(src, signal, op=ir.ReduceOp.Sum, span=span)
    assert call.type is src.type


def test_tensor_allreduce_rejects_unsupported_target_dtype():
    span = ir.Span.unknown()
    src = _make_distributed_tensor_var("src", [16], DataType.BF16, span)
    signal = _make_distributed_tensor_var("signal", [4], DataType.INT32, span)
    with pytest.raises(ValueError, match="target dtype must be FP16 or FP32"):
        dist_tensor_ops.allreduce(src, signal, op=ir.ReduceOp.Sum, span=span)


def test_builtin_tensor_allreduce_is_internal_only():
    span = ir.Span.unknown()
    src = _make_distributed_tensor_var("src", [16], DataType.FP32, span)
    signal = _make_distributed_tensor_var("signal", [4], DataType.INT32, span)
    with pytest.raises(ValueError, match="internal-only"):
        ir.create_op_call(
            "builtin.tensor.allreduce",
            [src, signal],
            {"op": int(ir.ReduceOp.Sum), "dtype": DataType.FP32},
            span,
        )


def test_builtin_tensor_allreduce_template_resource_exists():
    template_root = resources.files("pypto.runtime.builtins.collectives.allreduce")
    assert (template_root / "templates" / "entry.cpp.in").is_file()
    assert (template_root / "templates" / "kernel.cpp.in").is_file()
    assert (template_root / "templates" / "kernel_config.py.in").is_file()


def test_builtin_tensor_all_to_all_v_is_internal_only():
    span = ir.Span.unknown()
    inp = _make_distributed_tensor_var("inp", [8, 64], DataType.FP32, span)
    target = _make_distributed_tensor_var("target", [8, 64], DataType.FP32, span)
    signal = _make_distributed_tensor_var("signal", [4, 1], DataType.INT32, span)
    counts = _make_distributed_tensor_var("counts", [4, 1], DataType.INT32, span)
    recv = _make_distributed_tensor_var("recv", [4, 1], DataType.INT32, span)
    with pytest.raises(ValueError, match="internal-only"):
        ir.create_op_call(
            "builtin.tensor.all_to_all_v",
            [inp, target, signal, counts, recv],
            {"dtype": DataType.FP32},
            span,
        )


def test_builtin_tensor_all_to_all_v_template_resource_exists():
    template_root = resources.files("pypto.runtime.builtins.collectives.all_to_all_v")
    assert (template_root / "templates" / "entry.cpp.in").is_file()
    assert (template_root / "templates" / "kernel.cpp.in").is_file()
    assert (template_root / "templates" / "kernel_config.py.in").is_file()


# ---------------------------------------------------------------------------
# pld.tile.remote_load op
# ---------------------------------------------------------------------------


def _make_distributed_tensor_var(name: str, shape: list[int], dtype: DataType, span: ir.Span) -> ir.Var:
    """Build a DistributedTensor-typed Var, mimicking the parser-level binding
    produced by a ``pld.DistributedTensor[[...], dtype]`` parameter annotation
    (``window_buffer`` back-reference left None until MaterializeCommDomainScopes runs)."""
    shape_exprs: list[ir.Expr] = [ir.ConstInt(v, DataType.INT64, span) for v in shape]
    return ir.Var(name, ir.DistributedTensorType(shape_exprs, dtype), span)


def test_remote_load_returns_tile_type_with_target_dtype():
    """Positive: result is TileType with the requested shape + target's dtype."""
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("data", [64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0], span)
    shape = _make_shape_tuple([32], span)

    call = ir.create_op_call(
        "pld.tile.remote_load",
        [target, peer, offsets, shape],
        {},
        span,
    )
    assert isinstance(call.type, ir.TileType)
    assert call.type.dtype == DataType.FP16
    assert len(call.type.shape) == 1
    assert isinstance(call.type.shape[0], ir.ConstInt)
    assert call.type.shape[0].value == 32


@pytest.mark.parametrize("layout", [ir.TensorLayout.MX_A_ZZ, ir.TensorLayout.MX_B_NN])
def test_remote_load_rejects_mx_layout(layout):
    span = ir.Span.unknown()
    shape_exprs = [ir.ConstInt(8, DataType.INT64, span), ir.ConstInt(8, DataType.INT64, span)]
    view = ir.TensorView([], layout)
    target = ir.Var(
        "data",
        ir.DistributedTensorType(shape_exprs, DataType.FP8E8M0, None, view),
        span,
    )
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)

    with pytest.raises(ValueError, match="does not support MX-layout tensors"):
        ir.create_op_call(
            "pld.tile.remote_load",
            [target, peer, _make_shape_tuple([0, 0], span), _make_shape_tuple([8, 8], span)],
            {},
            span,
        )


def test_remote_load_infers_col_major_for_single_column_tile():
    """A [M, 1] remote Vec tile follows the standard implicit col-major layout."""
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("data", [8, 1], DataType.FP32, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)

    call = ir.create_op_call(
        "pld.tile.remote_load",
        [target, peer, _make_shape_tuple([0, 0], span), _make_shape_tuple([8, 1], span)],
        {},
        span,
    )

    assert isinstance(call.type, ir.TileType)
    assert call.type.get_effective_tile_view().blayout == ir.TileLayout.col_major


def test_remote_load_respects_explicit_nd_layout_for_single_column_tile():
    """An explicit ND source keeps a row-major remote tile for [M, 1]."""
    span = ir.Span.unknown()
    shape = [ir.ConstInt(8, DataType.INT64, span), ir.ConstInt(1, DataType.INT64, span)]
    view = ir.TensorView(
        valid_shape=[],
        stride=[ir.ConstInt(1, DataType.INT64, span), ir.ConstInt(8, DataType.INT64, span)],
        layout=ir.TensorLayout.ND,
    )
    target = ir.Var("data", ir.DistributedTensorType(shape, DataType.FP32, None, view), span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)

    call = ir.create_op_call(
        "pld.tile.remote_load",
        [target, peer, _make_shape_tuple([0, 0], span), _make_shape_tuple([8, 1], span)],
        {},
        span,
    )

    assert isinstance(call.type, ir.TileType)
    assert call.type.get_effective_tile_view().blayout == ir.TileLayout.row_major


def test_remote_load_four_arg_form_rejects_out_of_bounds_window():
    """Omitting valid_shape still enforces the requested physical window."""
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("data", [1, 17], DataType.FP32, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)

    with pytest.raises(ValueError, match="reads past the end of dimension 1"):
        ir.create_op_call(
            "pld.tile.remote_load",
            [target, peer, _make_shape_tuple([0, 0], span), _make_shape_tuple([1, 8192], span)],
            {},
            span,
        )


def test_remote_load_four_arg_form_narrows_to_source_valid_shape():
    """The implicit request cannot widen a partial source valid region."""
    span = ir.Span.unknown()
    shape = [ir.ConstInt(1, DataType.INT64, span), ir.ConstInt(16, DataType.INT64, span)]
    view = ir.TensorView(
        valid_shape=[ir.ConstInt(1, DataType.INT64, span), ir.ConstInt(8, DataType.INT64, span)],
        stride=[],
        layout=ir.TensorLayout.ND,
    )
    target = ir.Var("data", ir.DistributedTensorType(shape, DataType.FP32, None, view), span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    call = ir.create_op_call(
        "pld.tile.remote_load",
        [target, peer, _make_shape_tuple([0, 0], span), _make_shape_tuple([1, 16], span)],
        {},
        span,
    )

    assert isinstance(call.type, ir.TileType)
    assert call.type.tile_view is not None
    assert call.type.tile_view.valid_shape == [1, 8]


def test_remote_load_valid_shape_preserves_physical_tile_and_narrows_tail():
    """A ragged remote load keeps its fixed physical shape and carries valid_shape."""
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("data", [1, 17], DataType.FP32, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0, 0], span)
    shape = _make_shape_tuple([1, 8192], span)
    valid_shape = _make_shape_tuple([1, 17], span)

    call = ir.create_op_call(
        "pld.tile.remote_load",
        [target, peer, offsets, shape, valid_shape],
        {},
        span,
    )

    assert isinstance(call.type, ir.TileType)
    assert call.type.shape == [1, 8192]
    assert call.type.tile_view is not None
    assert call.type.tile_view.valid_shape == [1, 17]


def test_remote_load_internal_fp16_tail_allows_one_aligned_padding_block():
    """The allreduce-only mode may read the hidden aligned tail padding."""
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("data", [1, 17], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)

    call = dist_tile_ops._remote_load_with_physical_tail_padding(
        target,
        peer,
        [0, 0],
        [1, 32],
        [1, 32],
        span=span,
    )

    assert isinstance(call.type, ir.TileType)
    assert call.kwargs["allow_physical_tail_padding"] is True
    assert call.type.shape == [1, 32]
    assert call.type.get_effective_tile_view().valid_shape == [1, 32]


def test_remote_load_rejects_mismatched_valid_shape_rank():
    """The optional valid_shape must use the target coordinate rank."""
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("data", [64, 32], DataType.FP32, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)

    with pytest.raises(ValueError, match="valid_shape rank"):
        ir.create_op_call(
            "pld.tile.remote_load",
            [
                target,
                peer,
                _make_shape_tuple([0, 0], span),
                _make_shape_tuple([16, 16], span),
                _make_shape_tuple([16], span),
            ],
            {},
            span,
        )


def test_remote_load_rejects_negative_valid_shape():
    """The valid region cannot contain a negative extent."""
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("data", [64], DataType.FP32, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)

    with pytest.raises(ValueError, match="valid_shape 0 is provably negative"):
        ir.create_op_call(
            "pld.tile.remote_load",
            [
                target,
                peer,
                _make_shape_tuple([0], span),
                _make_shape_tuple([32], span),
                _make_shape_tuple([-1], span),
            ],
            {},
            span,
        )


def test_remote_load_rejects_non_integer_valid_shape():
    """The valid region must be expressed with integer extents."""
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("data", [64], DataType.FP32, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    float_valid_shape = ir.MakeTuple([ir.ConstFloat(1.0, DataType.FP32, span)], span)

    with pytest.raises(ValueError, match="valid_shape 0 must be an integer scalar"):
        ir.create_op_call(
            "pld.tile.remote_load",
            [target, peer, _make_shape_tuple([0], span), _make_shape_tuple([32], span), float_valid_shape],
            {},
            span,
        )


def test_remote_load_rejects_plain_tensor_target():
    """Negative: a plain pl.Tensor target is refused — must be window-bound."""
    span = ir.Span.unknown()
    plain = ir.Var(
        "x",
        ir.TensorType([ir.ConstInt(64, DataType.INT64, span)], DataType.FP32),
        span,
    )
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0], span)
    shape = _make_shape_tuple([32], span)

    with pytest.raises(ValueError, match="DistributedTensor"):
        ir.create_op_call(
            "pld.tile.remote_load",
            [plain, peer, offsets, shape],
            {},
            span,
        )


def test_remote_load_rejects_non_scalar_peer():
    """Negative: peer must be a ScalarType expression (rank index)."""
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("data", [64], DataType.FP32, span)
    bad_peer = _make_shape_tuple([0], span)  # MakeTuple, not a scalar
    offsets = _make_shape_tuple([0], span)
    shape = _make_shape_tuple([32], span)

    with pytest.raises(ValueError, match="peer must be a scalar"):
        ir.create_op_call(
            "pld.tile.remote_load",
            [target, bad_peer, offsets, shape],
            {},
            span,
        )


def test_remote_load_rejects_mismatched_offsets_rank():
    """Negative: offsets rank must match target tensor rank."""
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("data", [64, 32], DataType.FP32, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    bad_offsets = _make_shape_tuple([0], span)  # 1-D, but target is 2-D
    shape = _make_shape_tuple([32, 16], span)

    with pytest.raises(ValueError, match="offsets rank"):
        ir.create_op_call(
            "pld.tile.remote_load",
            [target, peer, bad_offsets, shape],
            {},
            span,
        )


def test_remote_load_rejects_mismatched_shape_rank():
    """Negative: shape rank must match target tensor rank."""
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("data", [64, 32], DataType.FP32, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0, 0], span)
    bad_shape = _make_shape_tuple([16], span)  # 1-D, but target is 2-D

    with pytest.raises(ValueError, match="shape rank"):
        ir.create_op_call(
            "pld.tile.remote_load",
            [target, peer, offsets, bad_shape],
            {},
            span,
        )


def test_remote_load_rejects_non_make_tuple_offsets():
    """Negative: offsets must be a MakeTuple."""
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("data", [64], DataType.FP32, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    bad_offsets = ir.ConstInt(0, DataType.INT64, span)
    shape = _make_shape_tuple([32], span)

    with pytest.raises(ValueError, match="offsets must be a tuple"):
        ir.create_op_call(
            "pld.tile.remote_load",
            [target, peer, bad_offsets, shape],
            {},
            span,
        )


# ---------------------------------------------------------------------------
# pld.tile.remote_store op (mirrors remote_load coverage)
# ---------------------------------------------------------------------------


def test_remote_store_returns_unknown_type():
    """Positive: remote_store is side-effect-only — result is UnknownType."""
    span = ir.Span.unknown()
    tile_var = ir.Var("t", ir.TileType([32, 16], DataType.FP16), span)
    target = _make_distributed_tensor_var("data", [64, 32], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0, 0], span)

    call = ir.create_op_call(
        "pld.tile.remote_store",
        [tile_var, target, peer, offsets],
        {},
        span,
    )
    assert isinstance(call.type, ir.UnknownType)


def test_remote_store_rejects_plain_tensor_target():
    """Negative: a plain pl.Tensor target is refused — must be window-bound."""
    span = ir.Span.unknown()
    tile_var = ir.Var("t", ir.TileType([32, 16], DataType.FP32), span)
    plain = ir.Var(
        "x",
        ir.TensorType([ir.ConstInt(64, DataType.INT64, span)], DataType.FP32),
        span,
    )
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0], span)

    with pytest.raises(ValueError, match="DistributedTensor"):
        ir.create_op_call(
            "pld.tile.remote_store",
            [tile_var, plain, peer, offsets],
            {},
            span,
        )


def test_remote_store_rejects_non_scalar_peer():
    """Negative: peer must be a ScalarType expression (rank index)."""
    span = ir.Span.unknown()
    tile_var = ir.Var("t", ir.TileType([32, 16], DataType.FP32), span)
    target = _make_distributed_tensor_var("data", [64, 32], DataType.FP32, span)
    bad_peer = _make_shape_tuple([0, 0], span)  # MakeTuple, not a scalar
    offsets = _make_shape_tuple([0, 0], span)

    with pytest.raises(ValueError, match="peer must be a scalar"):
        ir.create_op_call(
            "pld.tile.remote_store",
            [tile_var, target, bad_peer, offsets],
            {},
            span,
        )


def test_remote_store_rejects_mismatched_offsets_rank():
    """Negative: offsets rank must match target tensor rank."""
    span = ir.Span.unknown()
    tile_var = ir.Var("t", ir.TileType([32, 16], DataType.FP32), span)
    target = _make_distributed_tensor_var("data", [64, 32], DataType.FP32, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    bad_offsets = _make_shape_tuple([0], span)  # 1-D, but target is 2-D

    with pytest.raises(ValueError, match="offsets rank"):
        ir.create_op_call(
            "pld.tile.remote_store",
            [tile_var, target, peer, bad_offsets],
            {},
            span,
        )


def test_remote_store_rejects_non_make_tuple_offsets():
    """Negative: offsets must be a MakeTuple."""
    span = ir.Span.unknown()
    tile_var = ir.Var("t", ir.TileType([32], DataType.FP32), span)
    target = _make_distributed_tensor_var("data", [64], DataType.FP32, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    bad_offsets = ir.ConstInt(0, DataType.INT64, span)

    with pytest.raises(ValueError, match="offsets must be a tuple"):
        ir.create_op_call(
            "pld.tile.remote_store",
            [tile_var, target, peer, bad_offsets],
            {},
            span,
        )


def test_remote_store_rejects_non_tile_src():
    """Negative: src_tile must have TileType (a plain tensor is refused)."""
    span = ir.Span.unknown()
    not_a_tile = ir.Var(
        "x",
        ir.TensorType([ir.ConstInt(32, DataType.INT64, span)], DataType.FP32),
        span,
    )
    target = _make_distributed_tensor_var("data", [64], DataType.FP32, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0], span)

    with pytest.raises(ValueError, match="src_tile must be a TileType"):
        ir.create_op_call(
            "pld.tile.remote_store",
            [not_a_tile, target, peer, offsets],
            {},
            span,
        )


def test_remote_store_rejects_dtype_mismatch():
    """Negative: src_tile dtype must match target dtype."""
    span = ir.Span.unknown()
    tile_var = ir.Var("t", ir.TileType([32], DataType.FP32), span)
    target = _make_distributed_tensor_var("data", [64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0], span)

    with pytest.raises(ValueError, match="dtype"):
        ir.create_op_call(
            "pld.tile.remote_store",
            [tile_var, target, peer, offsets],
            {},
            span,
        )


def test_remote_store_rejects_extra_positional():
    """Negative: the dead 5-arg shapes form is no longer accepted."""
    span = ir.Span.unknown()
    tile_var = ir.Var("t", ir.TileType([32, 16], DataType.FP32), span)
    target = _make_distributed_tensor_var("data", [64, 32], DataType.FP32, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0, 0], span)
    extra_shapes = _make_shape_tuple([32, 16], span)

    with pytest.raises(ValueError, match="4 positional argument"):
        ir.create_op_call(
            "pld.tile.remote_store",
            [tile_var, target, peer, offsets, extra_shapes],
            {},
            span,
        )


def test_remote_store_rejects_leading_dim_over_one():
    """Negative: only the inner two dims are pushed, so a leading extent > 1 has
    no lowering — FlattenTileNdTo2D would fold it into the row count and overrun
    the target's inner dims.

    Previously this reached codegen and emitted an out-of-bounds partition view.
    """
    span = ir.Span.unknown()
    tile_var = ir.Var("t", ir.TileType([2, 32, 16], DataType.FP32), span)
    target = _make_distributed_tensor_var("data", [2, 64, 32], DataType.FP32, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0, 0, 0], span)

    with pytest.raises(ValueError, match="src leading dimension 0 must be 1"):
        ir.create_op_call("pld.tile.remote_store", [tile_var, target, peer, offsets], {}, span)


def test_remote_store_accepts_nd_tile_with_unit_leading_dims():
    """Positive: an N-D tile whose leading dims are all 1 is still 2-D worth of data.

    The deducer runs *before* FlattenTileNdTo2D (pass 13) collapses N-D tiles, so
    rejecting rank > 2 outright would break the `[1, H, W]` tile → `[1, H, W]`
    window push, which lowers correctly (codegen pads the peer partition view with
    the same size-1 leading dims).
    """
    span = ir.Span.unknown()
    tile_var = ir.Var("t", ir.TileType([1, 16, 32], DataType.FP16), span)
    target = _make_distributed_tensor_var("data", [1, 16, 32], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0, 0, 0], span)

    call = ir.create_op_call("pld.tile.remote_store", [tile_var, target, peer, offsets], {}, span)
    assert isinstance(call.type, ir.UnknownType)


def test_remote_store_bounds_check_uses_inner_dims_of_nd_source():
    """The bounds check reads the *inner two* dims of an N-D source, not its rank-0 dim."""
    span = ir.Span.unknown()
    tile_var = ir.Var("t", ir.TileType([1, 16, 32], DataType.FP16), span)
    target = _make_distributed_tensor_var("data", [1, 16, 32], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)

    with pytest.raises(ValueError, match="push exceeds the peer's target region in dimension 2"):
        ir.create_op_call(
            "pld.tile.remote_store",
            [tile_var, target, peer, _make_shape_tuple([0, 0, 8], span)],
            {},
            span,
        )


def test_remote_store_rejects_rank1_source():
    """Negative: a source below 2-D has no 2-D region to push."""
    span = ir.Span.unknown()
    tile_var = ir.Var("t", ir.TileType([32], DataType.FP32), span)
    target = _make_distributed_tensor_var("data", [64, 32], DataType.FP32, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0, 0], span)

    with pytest.raises(ValueError, match="src must be at least 2-D"):
        ir.create_op_call("pld.tile.remote_store", [tile_var, target, peer, offsets], {}, span)


def test_remote_store_rejects_rank1_target():
    """Negative: a 2-D push needs at least 2 target dims to land in."""
    span = ir.Span.unknown()
    tile_var = ir.Var("t", ir.TileType([1, 16], DataType.FP32), span)
    target = _make_distributed_tensor_var("data", [64], DataType.FP32, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0], span)

    with pytest.raises(ValueError, match="target rank must be >= 2"):
        ir.create_op_call("pld.tile.remote_store", [tile_var, target, peer, offsets], {}, span)


def test_remote_store_rejects_out_of_bounds_push():
    """Negative: the tile must fit inside the target at ``offsets``.

    remote_store carries no transfer shape of its own, so without this check an
    oversized push silently overwrites the peer's neighbouring region. Mirrors
    the bounds check remote_load already performs.
    """
    span = ir.Span.unknown()
    tile_var = ir.Var("t", ir.TileType([32, 16], DataType.FP32), span)
    target = _make_distributed_tensor_var("data", [64, 32], DataType.FP32, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([40, 0], span)  # 40 + 32 > 64

    with pytest.raises(ValueError, match="push exceeds the peer's target region in dimension 0"):
        ir.create_op_call("pld.tile.remote_store", [tile_var, target, peer, offsets], {}, span)


def test_remote_store_bounds_check_uses_leading_unit_dims_for_nd_target():
    """An N-D (N > 2) target carries one element per leading dim, matching the
    size-1 partition dims codegen pads with — so a leading offset at the edge
    is in bounds while one past it is not."""
    span = ir.Span.unknown()
    tile_var = ir.Var("t", ir.TileType([16, 32], DataType.FP32), span)
    target = _make_distributed_tensor_var("data", [4, 16, 32], DataType.FP32, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)

    ok = ir.create_op_call(
        "pld.tile.remote_store",
        [tile_var, target, peer, _make_shape_tuple([3, 0, 0], span)],
        {},
        span,
    )
    assert isinstance(ok.type, ir.UnknownType)

    with pytest.raises(ValueError, match="dimension 0"):
        ir.create_op_call(
            "pld.tile.remote_store",
            [tile_var, target, peer, _make_shape_tuple([4, 0, 0], span)],
            {},
            span,
        )


def test_remote_store_skips_bounds_check_for_dynamic_offset():
    """A runtime offset cannot be compared statically — it is bounded at runtime."""
    span = ir.Span.unknown()
    tile_var = ir.Var("t", ir.TileType([32, 16], DataType.FP32), span)
    target = _make_distributed_tensor_var("data", [64, 32], DataType.FP32, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    dyn = ir.Var("row", ir.ScalarType(DataType.INT32), span)
    offsets = ir.MakeTuple([dyn, ir.ConstInt(0, DataType.INT64, span)], span)

    call = ir.create_op_call("pld.tile.remote_store", [tile_var, target, peer, offsets], {}, span)
    assert isinstance(call.type, ir.UnknownType)


def test_remote_store_accepts_atomic_add():
    """The cross-rank push exposes tile.store's atomic-add combine mode."""
    span = ir.Span.unknown()
    tile_var = ir.Var("t", ir.TileType([32, 16], DataType.FP32), span)
    target = _make_distributed_tensor_var("data", [64, 32], DataType.FP32, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0, 0], span)

    call = ir.create_op_call(
        "pld.tile.remote_store",
        [tile_var, target, peer, offsets],
        {"atomic": int(ir.AtomicType.Add)},
        span,
    )
    assert isinstance(call.type, ir.UnknownType)


def test_remote_store_rejects_atomic_add_on_unsupported_dtype():
    """Negative: atomic-add is limited to the dtypes the hardware can combine.

    Same allow-list ``tile.store`` enforces -- both lower to ``pto.tstore``'s
    ``atomicType``, so a dtype the local store path rejects is equally
    unsupported cross-rank. Without this the enum check passed and codegen
    emitted atomic_add for a dtype the hardware cannot combine.
    """
    span = ir.Span.unknown()
    tile_var = ir.Var("t", ir.TileType([32, 16], DataType.UINT8), span)
    target = _make_distributed_tensor_var("data", [64, 32], DataType.UINT8, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0, 0], span)

    with pytest.raises(ValueError, match="requires an fp32/bf16/fp16/int32/int16/int8 dtype"):
        ir.create_op_call(
            "pld.tile.remote_store",
            [tile_var, target, peer, offsets],
            {"atomic": int(ir.AtomicType.Add)},
            span,
        )

    # The same dtype is fine for a plain (non-atomic) push.
    plain = ir.create_op_call("pld.tile.remote_store", [tile_var, target, peer, offsets], {}, span)
    assert isinstance(plain.type, ir.UnknownType)


def test_tensor_remote_store_rejects_atomic_add_on_unsupported_dtype():
    """The tensor-level form shares the same atomic-add dtype contract."""
    span = ir.Span.unknown()
    src = _make_tensor_var("x", [32, 16], DataType.UINT8, span)
    target = _make_distributed_tensor_var("data", [64, 32], DataType.UINT8, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0, 0], span)

    with pytest.raises(ValueError, match="requires an fp32/bf16/fp16/int32/int16/int8 dtype"):
        ir.create_op_call(
            "pld.tensor.remote_store",
            [src, target, peer, offsets],
            {"atomic": int(ir.AtomicType.Add)},
            span,
        )


def test_remote_store_rejects_unknown_atomic_value():
    """Negative: only AtomicType.None_ / AtomicType.Add are legal."""
    span = ir.Span.unknown()
    tile_var = ir.Var("t", ir.TileType([32, 16], DataType.FP32), span)
    target = _make_distributed_tensor_var("data", [64, 32], DataType.FP32, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0, 0], span)

    with pytest.raises(ValueError, match="atomic must be"):
        ir.create_op_call("pld.tile.remote_store", [tile_var, target, peer, offsets], {"atomic": 7}, span)


# ---------------------------------------------------------------------------
# pld.tensor.remote_store op — tensor-level twin (issue #2349)
# ---------------------------------------------------------------------------


def _make_tensor_var(name: str, shape: list[int], dtype: DataType, span: ir.Span) -> ir.Var:
    shape_exprs: list[ir.Expr] = [ir.ConstInt(v, DataType.INT64, span) for v in shape]
    return ir.Var(name, ir.TensorType(shape_exprs, dtype), span)


def test_tensor_remote_store_returns_unknown_type():
    """Positive: the tensor-level form is side-effect-only, like the tile form."""
    span = ir.Span.unknown()
    src = _make_tensor_var("x", [32, 16], DataType.FP16, span)
    target = _make_distributed_tensor_var("data", [64, 32], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0, 0], span)

    call = ir.create_op_call("pld.tensor.remote_store", [src, target, peer, offsets], {}, span)
    assert isinstance(call.type, ir.UnknownType)


def test_tensor_remote_store_rejects_tile_src_and_names_the_tile_form():
    """Negative: a tile operand belongs to pld.tile.remote_store — say so."""
    span = ir.Span.unknown()
    tile_var = ir.Var("t", ir.TileType([32, 16], DataType.FP16), span)
    target = _make_distributed_tensor_var("data", [64, 32], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0, 0], span)

    with pytest.raises(ValueError, match="pld.tile.remote_store"):
        ir.create_op_call("pld.tensor.remote_store", [tile_var, target, peer, offsets], {}, span)


def test_tensor_remote_store_rejects_distributed_src_and_names_put():
    """Negative: a window-to-window transfer is pld.tensor.put's GM->GM job."""
    span = ir.Span.unknown()
    src = _make_distributed_tensor_var("src_win", [32, 16], DataType.FP16, span)
    target = _make_distributed_tensor_var("data", [64, 32], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0, 0], span)

    with pytest.raises(ValueError, match="pld.tensor.put"):
        ir.create_op_call("pld.tensor.remote_store", [src, target, peer, offsets], {}, span)


def test_tensor_remote_store_rejects_plain_tensor_target():
    """Negative: the destination must be window-bound."""
    span = ir.Span.unknown()
    src = _make_tensor_var("x", [32, 16], DataType.FP16, span)
    plain = _make_tensor_var("y", [64, 32], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0, 0], span)

    with pytest.raises(ValueError, match="DistributedTensor"):
        ir.create_op_call("pld.tensor.remote_store", [src, plain, peer, offsets], {}, span)


def test_tensor_remote_store_rejects_leading_dim_over_one():
    """Negative: same push contract as the tile form it lowers to."""
    span = ir.Span.unknown()
    src = _make_tensor_var("x", [2, 32, 16], DataType.FP16, span)
    target = _make_distributed_tensor_var("data", [2, 64, 32], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0, 0, 0], span)

    with pytest.raises(ValueError, match="src leading dimension 0 must be 1"):
        ir.create_op_call("pld.tensor.remote_store", [src, target, peer, offsets], {}, span)


def test_tensor_remote_store_accepts_nd_src_with_unit_leading_dims():
    """Positive: an N-D value whose leading dims are all 1 lowers fine (see the
    tile-form twin — the deducer runs before FlattenTileNdTo2D)."""
    span = ir.Span.unknown()
    src = _make_tensor_var("x", [1, 16, 32], DataType.FP16, span)
    target = _make_distributed_tensor_var("data", [1, 16, 32], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0, 0, 0], span)

    call = ir.create_op_call("pld.tensor.remote_store", [src, target, peer, offsets], {}, span)
    assert isinstance(call.type, ir.UnknownType)


def test_tensor_remote_store_rejects_dtype_mismatch():
    """Negative: src dtype must match target dtype."""
    span = ir.Span.unknown()
    src = _make_tensor_var("x", [32, 16], DataType.FP32, span)
    target = _make_distributed_tensor_var("data", [64, 32], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0, 0], span)

    with pytest.raises(ValueError, match="dtype"):
        ir.create_op_call("pld.tensor.remote_store", [src, target, peer, offsets], {}, span)


def test_tensor_remote_store_rejects_out_of_bounds_push():
    """Negative: the pushed region must fit inside the target at ``offsets``."""
    span = ir.Span.unknown()
    src = _make_tensor_var("x", [32, 16], DataType.FP16, span)
    target = _make_distributed_tensor_var("data", [64, 32], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0, 20], span)  # 20 + 16 > 32

    with pytest.raises(ValueError, match="push exceeds the peer's target region in dimension 1"):
        ir.create_op_call("pld.tensor.remote_store", [src, target, peer, offsets], {}, span)


def test_dsl_short_form_remote_store_dispatches_on_operand_level():
    """``pld.remote_store`` picks the tile / tensor form from its src operand.

    This is the whole point of the short form: one name that works in both a
    tile-level (@pl.jit.incore / @pl.program) and a tensor-level (@pl.jit)
    kernel, with the same four arguments and the same semantics.
    """
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("data", [64, 32], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)

    tile_call = dsl_unified.remote_store(
        ir.Var("t", ir.TileType([32, 16], DataType.FP16), span), cast(Any, target), peer, [0, 0]
    )
    tensor_call = dsl_unified.remote_store(
        _make_tensor_var("x", [32, 16], DataType.FP16, span), cast(Any, target), peer, [0, 0]
    )

    assert tile_call.op.name == ir.get_op("pld.tile.remote_store").name
    assert tensor_call.op.name == ir.get_op("pld.tensor.remote_store").name


# ---------------------------------------------------------------------------
# pld.system.get_comm_ctx / pld.system.rank / pld.system.nranks ops (N5)
# ---------------------------------------------------------------------------


def test_comm_ctx_type_is_singleton():
    a = ir.CommCtxType.get()
    b = ir.CommCtxType.get()
    assert a is b
    assert ir.structural_equal(a, ir.CommCtxType())


def test_get_comm_ctx_returns_comm_ctx_type():
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("data", [64], DataType.FP32, span)
    ctx = ir.create_op_call("pld.system.get_comm_ctx", [target], {}, span)
    assert isinstance(ctx.type, ir.CommCtxType)
    assert ctx.type is ir.CommCtxType.get()


def test_get_comm_ctx_rejects_plain_tensor():
    """Precise ObjectKind match — As<DistributedTensorType> refuses TensorType."""
    span = ir.Span.unknown()
    shape: list[ir.Expr] = [ir.ConstInt(64, DataType.INT64, span)]
    plain = ir.Var("x", ir.TensorType(shape, DataType.FP32), span)
    with pytest.raises(ValueError, match="DistributedTensor"):
        ir.create_op_call("pld.system.get_comm_ctx", [plain], {}, span)


def test_get_comm_ctx_rejects_kwargs():
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("data", [64], DataType.FP32, span)
    with pytest.raises(ValueError, match="no kwargs"):
        ir.create_op_call("pld.system.get_comm_ctx", [target], {"peer": 0}, span)


def test_get_comm_ctx_rejects_extra_positional():
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("data", [64], DataType.FP32, span)
    extra = ir.ConstInt(0, DataType.INT32, span)
    with pytest.raises(ValueError, match="exactly 1 positional"):
        ir.create_op_call("pld.system.get_comm_ctx", [target, extra], {}, span)


def test_comm_ctx_rank_returns_int32_scalar():
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("data", [64], DataType.FP32, span)
    ctx = ir.create_op_call("pld.system.get_comm_ctx", [target], {}, span)
    rank = ir.create_op_call("pld.system.rank", [ctx], {}, span)
    assert isinstance(rank.type, ir.ScalarType)
    assert rank.type.dtype == DataType.INT32


def test_comm_ctx_nranks_returns_int32_scalar():
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("data", [64], DataType.FP32, span)
    ctx = ir.create_op_call("pld.system.get_comm_ctx", [target], {}, span)
    nranks = ir.create_op_call("pld.system.nranks", [ctx], {}, span)
    assert isinstance(nranks.type, ir.ScalarType)
    assert nranks.type.dtype == DataType.INT32


def test_comm_ctx_rank_rejects_non_comm_ctx_arg():
    span = ir.Span.unknown()
    not_ctx = ir.Var("n", ir.ScalarType(DataType.INT64), span)
    with pytest.raises(ValueError, match="CommCtx"):
        ir.create_op_call("pld.system.rank", [not_ctx], {}, span)


def test_comm_ctx_nranks_rejects_non_comm_ctx_arg():
    span = ir.Span.unknown()
    not_ctx = ir.Var("n", ir.ScalarType(DataType.INT64), span)
    with pytest.raises(ValueError, match="CommCtx"):
        ir.create_op_call("pld.system.nranks", [not_ctx], {}, span)


# ---------------------------------------------------------------------------
# pld.system.notify / pld.system.wait ops (N6 cross-rank sync)
# ---------------------------------------------------------------------------


def test_notify_returns_unknown_type():
    """Positive: notify is side-effect-only — result is UnknownType."""
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("signal", [4], DataType.INT32, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0], span)
    value = ir.Var("v", ir.ScalarType(DataType.INT32), span)

    call = ir.create_op_call(
        "pld.system.notify",
        [target, peer, offsets, value],
        {"op": ir.NotifyOp.AtomicAdd},
        span,
    )
    assert isinstance(call.type, ir.UnknownType)


def test_notify_rejects_plain_tensor_target():
    """Negative: a plain pl.Tensor target is refused — must be window-bound."""
    span = ir.Span.unknown()
    plain = ir.Var("x", ir.TensorType([ir.ConstInt(4, DataType.INT64, span)], DataType.INT32), span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    offsets = _make_shape_tuple([0], span)
    value = ir.Var("v", ir.ScalarType(DataType.INT32), span)

    with pytest.raises(ValueError, match="DistributedTensor"):
        ir.create_op_call(
            "pld.system.notify",
            [plain, peer, offsets, value],
            {"op": ir.NotifyOp.Set},
            span,
        )


def test_notify_rejects_mismatched_offsets_rank():
    """Negative: offsets rank must match target rank."""
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("signal", [4, 2], DataType.INT32, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    bad_offsets = _make_shape_tuple([0], span)  # 1-D, target is 2-D
    value = ir.Var("v", ir.ScalarType(DataType.INT32), span)

    with pytest.raises(ValueError, match="offsets rank"):
        ir.create_op_call(
            "pld.system.notify",
            [target, peer, bad_offsets, value],
            {"op": ir.NotifyOp.AtomicAdd},
            span,
        )


def test_wait_returns_unknown_type():
    """Positive: wait is side-effect-only — result is UnknownType."""
    span = ir.Span.unknown()
    signal = _make_distributed_tensor_var("signal", [4], DataType.INT32, span)
    offsets = _make_shape_tuple([0], span)
    expected = ir.Var("e", ir.ScalarType(DataType.INT32), span)

    call = ir.create_op_call(
        "pld.system.wait",
        [signal, offsets, expected],
        {"cmp": ir.WaitCmp.Ge},
        span,
    )
    assert isinstance(call.type, ir.UnknownType)


def test_wait_rejects_plain_tensor_signal():
    """Negative: a plain pl.Tensor signal is refused — must be window-bound."""
    span = ir.Span.unknown()
    plain = ir.Var("x", ir.TensorType([ir.ConstInt(4, DataType.INT64, span)], DataType.INT32), span)
    offsets = _make_shape_tuple([0], span)
    expected = ir.Var("e", ir.ScalarType(DataType.INT32), span)

    with pytest.raises(ValueError, match="DistributedTensor"):
        ir.create_op_call(
            "pld.system.wait",
            [plain, offsets, expected],
            {"cmp": ir.WaitCmp.Eq},
            span,
        )


def test_defer_wait_builder_returns_unknown_type():
    """Deferred wait uses the public IR builder and remains side-effect-only."""
    span = ir.Span.unknown()
    signal = _make_distributed_tensor_var("signal", [4], DataType.INT32, span)

    call = dist_system_ops.defer_wait(signal, [0], 1, ir.WaitCmp.Ge, span=span)

    assert call.op.name == ir.get_op("pld.system.defer_wait").name
    assert isinstance(call.type, ir.UnknownType)
    assert isinstance(call.args[1], ir.MakeTuple)
    assert call.kwargs["cmp"] == int(ir.WaitCmp.Ge)


def test_defer_wait_accepts_index_offsets_and_expected():
    """INDEX values from loop induction variables are valid counter coordinates and thresholds."""
    span = ir.Span.unknown()
    signal = _make_distributed_tensor_var("signal", [4], DataType.INT32, span)
    offset = ir.Var("offset", ir.ScalarType(DataType.INDEX), span)
    expected = ir.Var("expected", ir.ScalarType(DataType.INDEX), span)

    call = dist_system_ops.defer_wait(signal, [offset], expected, ir.WaitCmp.Ge, span=span)

    assert isinstance(call.type, ir.UnknownType)
    offsets = call.args[1]
    assert isinstance(offsets, ir.MakeTuple)
    assert offsets.elements[0] is offset
    assert call.args[2] is expected


def test_defer_wait_rejects_eq_comparison():
    """Deferred completion v1 supports only monotonic greater-or-equal counters."""
    span = ir.Span.unknown()
    signal = _make_distributed_tensor_var("signal", [4], DataType.INT32, span)

    with pytest.raises(ValueError, match=r"only supports WaitCmp\.Ge"):
        dist_system_ops.defer_wait(signal, [0], 1, ir.WaitCmp.Eq, span=span)


def test_defer_wait_rejects_rank_zero_signal():
    """The backend needs at least one signal dimension to derive an element address."""
    span = ir.Span.unknown()
    signal = _make_distributed_tensor_var("signal", [], DataType.INT32, span)

    with pytest.raises(ValueError, match="signal rank must be at least 1"):
        dist_system_ops.defer_wait(signal, [], 1, ir.WaitCmp.Ge, span=span)


def test_defer_wait_rejects_float_offset():
    """Every signal coordinate must be integer/index typed, not merely scalar typed."""
    span = ir.Span.unknown()
    signal = _make_distributed_tensor_var("signal", [4], DataType.INT32, span)
    offset = ir.ConstFloat(0.0, DataType.FP32, span)

    with pytest.raises(ValueError, match="offset 0 must be an integer or index scalar"):
        dist_system_ops.defer_wait(signal, [offset], 1, ir.WaitCmp.Ge, span=span)


def test_defer_wait_rejects_float_expected():
    """The runtime counter threshold accepts integer and INDEX scalars only."""
    span = ir.Span.unknown()
    signal = _make_distributed_tensor_var("signal", [4], DataType.INT32, span)
    expected = ir.ConstFloat(1.0, DataType.FP32, span)

    with pytest.raises(ValueError, match="expected must be an integer or index scalar"):
        dist_system_ops.defer_wait(signal, [0], expected, ir.WaitCmp.Ge, span=span)


@pytest.mark.parametrize(
    ("expected", "dtype"),
    [
        (-1, DataType.INT64),
        (2**31, DataType.INT64),
        (-1, DataType.INDEX),
        (2**31, DataType.INDEX),
    ],
)
def test_defer_wait_rejects_out_of_range_constant_expected(expected: int, dtype: DataType):
    """Statically known thresholds must fit the runtime's safe counter range."""
    span = ir.Span.unknown()
    signal = _make_distributed_tensor_var("signal", [4], DataType.INT32, span)
    expected_expr = ir.ConstInt(expected, dtype, span)

    with pytest.raises(ValueError, match=r"expected must be in \[0, INT32_MAX\]"):
        dist_system_ops.defer_wait(signal, [0], expected_expr, ir.WaitCmp.Ge, span=span)


def test_defer_wait_rejects_non_int32_signal():
    """Runtime deferred counters are backed by INT32 signal slots."""
    span = ir.Span.unknown()
    signal = _make_distributed_tensor_var("signal", [4], DataType.FP32, span)

    with pytest.raises(ValueError, match="signal dtype must be INT32"):
        dist_system_ops.defer_wait(signal, [0], 1, ir.WaitCmp.Ge, span=span)


def test_defer_wait_rejects_plain_tensor_signal():
    """Deferred completion requires a window-bound DistributedTensor signal."""
    span = ir.Span.unknown()
    plain = ir.Var("x", ir.TensorType([ir.ConstInt(4, DataType.INT64, span)], DataType.INT32), span)

    with pytest.raises(ValueError, match="DistributedTensor"):
        dist_system_ops.defer_wait(plain, [0], 1, ir.WaitCmp.Ge, span=span)


# ---------------------------------------------------------------------------
# pld.tensor.put op (synchronous cross-rank bulk write — TPUT)
# ---------------------------------------------------------------------------


def test_put_returns_unknown_type():
    """Positive: put is side-effect-only — result is UnknownType."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)

    call = ir.create_op_call(
        "pld.tensor.put",
        [dst, peer, src],
        {"atomic": ir.AtomicType.Add},
        span,
    )
    assert isinstance(call.type, ir.UnknownType)


def test_put_subregion_returns_unknown_type():
    """Positive: offset put writes matching subregions and is side-effect-only."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [8, 64], DataType.FP16, span)
    dst_offsets = _make_shape_tuple([3, 0], span)
    src_offsets = _make_shape_tuple([1, 0], span)
    shape = _make_shape_tuple([1, 64], span)

    call = ir.create_op_call(
        "pld.tensor.put",
        [dst, peer, src, dst_offsets, src_offsets, shape],
        {"atomic": ir.AtomicType.None_},
        span,
    )
    assert isinstance(call.type, ir.UnknownType)


def test_put_subregion_dynamic_shape_requires_chunk():
    """A dynamic subregion transfer extent is allowed, but needs a static chunk
    to bound the VEC staging tile — a dynamic leading dim needs chunk_rows."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    n = ir.Var("n", ir.ScalarType(DataType.INT32), span)  # dynamic transfer rows
    dst_offsets = _make_shape_tuple([0, 0], span)
    src_offsets = _make_shape_tuple([0, 0], span)
    dyn_shape = ir.MakeTuple([n, ir.ConstInt(64, DataType.INT64, span)], span)

    # Without chunk_rows → rejected (can't size the staging tile).
    with pytest.raises(ValueError, match="dynamic leading transfer dim needs a static chunk_rows"):
        ir.create_op_call(
            "pld.tensor.put", [dst, peer, src, dst_offsets, src_offsets, dyn_shape], {"atomic": 0}, span
        )

    # With chunk_rows → accepted.
    call = ir.create_op_call(
        "pld.tensor.put",
        [dst, peer, src, dst_offsets, src_offsets, dyn_shape],
        {"atomic": 0, "chunk_rows": 4},
        span,
    )
    assert isinstance(call.type, ir.UnknownType)


def _make_dynamic_window_var(name: str, dim0: ir.Expr, span: ir.Span) -> ir.Var:
    """A DistributedTensor whose leading window dim is a dynamic (runtime) expr."""
    return ir.Var(
        name,
        ir.DistributedTensorType([dim0, ir.ConstInt(64, DataType.INT64, span)], DataType.FP16),
        span,
    )


def test_put_full_slice_dynamic_window_requires_chunk():
    """Full-slice put with a dynamic-shaped window (dst/src) is allowed with a
    static chunk; dst/src dynamic dims must match structurally."""
    span = ir.Span.unknown()
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    n = ir.Var("n", ir.ScalarType(DataType.INT32), span)
    dst = _make_dynamic_window_var("dst", n, span)
    src = _make_dynamic_window_var("src", n, span)  # same dynamic extent

    # Dynamic leading window dim, no chunk_rows → rejected.
    with pytest.raises(ValueError, match="dynamic leading transfer dim needs a static chunk_rows"):
        ir.create_op_call("pld.tensor.put", [dst, peer, src], {"atomic": 0}, span)

    # With chunk_rows → accepted.
    call = ir.create_op_call("pld.tensor.put", [dst, peer, src], {"atomic": 0, "chunk_rows": 4}, span)
    assert isinstance(call.type, ir.UnknownType)

    # Mismatched dynamic dst/src extents → rejected by the full-slice same-shape check.
    src_mismatch = _make_dynamic_window_var("src2", ir.Var("m", ir.ScalarType(DataType.INT32), span), span)
    with pytest.raises(ValueError, match="must have the same shape"):
        ir.create_op_call("pld.tensor.put", [dst, peer, src_mismatch], {"atomic": 0, "chunk_rows": 4}, span)


def test_put_rejects_atomic_add_on_non_hardware_dtype():
    """atomic-add is limited to the hardware atomic-add dtypes.

    TPUT's combine runs on the ordinary store pipe (pto-isa comm TPut lands each
    chunk with ``TSTORE_IMPL<..., AtomicAdd>``), so the dtype set is the one
    ``tile.store`` / ``tensor.assemble`` already gate on. The gate is
    backend-neutral; the bf16-on-A5 split is the AtomicAddDtypeValid verifier's.
    """
    span = ir.Span.unknown()
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.INT64, span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.INT64, span)

    with pytest.raises(ValueError, match="hardware atomic-add dtypes"):
        ir.create_op_call("pld.tensor.put", [dst, peer, src], {"atomic": int(ir.AtomicType.Add)}, span)

    # A plain (non-atomic) put of the same dtype stays legal — the gate is keyed
    # on the atomic kwarg, not on the transfer dtype.
    call = ir.create_op_call("pld.tensor.put", [dst, peer, src], {"atomic": 0}, span)
    assert isinstance(call.type, ir.UnknownType)


def test_tile_put_rejects_atomic_add_on_non_hardware_dtype():
    """The tile-level form shares ValidatePutContract, so it is gated too."""
    span = ir.Span.unknown()
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.INT64, span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.INT64, span)
    stage = ir.Var(
        "stage",
        ir.TileType(
            [ir.ConstInt(16, DataType.INT64, span), ir.ConstInt(64, DataType.INT64, span)],
            DataType.INT64,
        ),
        span,
    )

    with pytest.raises(ValueError, match="hardware atomic-add dtypes"):
        ir.create_op_call("pld.tile.put", [dst, peer, src, stage], {"atomic": int(ir.AtomicType.Add)}, span)


def test_put_accepts_atomic_add_on_bf16():
    """bf16 passes the backend-neutral gate: it is a hardware atomic-add dtype on
    A2/A3. Rejecting it on A5 is the AtomicAddDtypeValid verifier's job, so the
    deducer must stay neutral (a program may target either profile)."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.BF16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.BF16, span)

    call = dist_tensor_ops.put(dst, peer, src, ir.AtomicType.Add, span=span)
    assert call.kwargs["atomic"] == int(ir.AtomicType.Add)


def test_put_ir_builder_accepts_positional_atomic_compat():
    """Compatibility: raw IR builder still accepts the old positional atomic arg."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)

    call = dist_tensor_ops.put(dst, peer, src, ir.AtomicType.Add, span=span)

    assert isinstance(call.type, ir.UnknownType)
    assert call.kwargs["atomic"] == int(ir.AtomicType.Add)


def test_put_ir_builder_packs_chunk_attrs():
    """The raw IR builder packs chunk_rows/chunk_cols int attrs, only when non-zero."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)

    call = dist_tensor_ops.put(dst, peer, src, ir.AtomicType.Add, chunk_rows=4, chunk_cols=32, span=span)
    assert call.kwargs["chunk_rows"] == 4
    assert call.kwargs["chunk_cols"] == 32

    plain = dist_tensor_ops.put(dst, peer, src, span=span)
    assert "chunk_rows" not in plain.kwargs
    assert "chunk_cols" not in plain.kwargs


def test_get_ir_builder_packs_chunk_attrs():
    """get packs only the chunk attrs that are set (row-only chunk omits chunk_cols)."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)

    call = dist_tensor_ops.get(dst, peer, src, chunk_rows=8, span=span)
    assert call.kwargs["chunk_rows"] == 8
    assert "chunk_cols" not in call.kwargs

    plain = dist_tensor_ops.get(dst, peer, src, span=span)
    assert plain.kwargs == {}


def test_negative_chunk_rejected_by_deducer():
    """The C++ deducer rejects negative chunk sizes even for direct IR calls.

    The DSL ``_validate_chunk`` guards the user surface, but ``ir.create_op_call``
    bypasses it; the deducer must still reject a negative extent so it never
    reaches stage-tile creation. 0 (= full) stays valid.
    """
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)

    with pytest.raises(ValueError, match="chunk_rows must be non-negative"):
        ir.create_op_call("pld.tensor.put", [dst, peer, src], {"atomic": 0, "chunk_rows": -1}, span)
    with pytest.raises(ValueError, match="chunk_cols must be non-negative"):
        ir.create_op_call("pld.tensor.get", [dst, peer, src], {"chunk_cols": -1}, span)

    # 0 = full is accepted (no raise).
    ir.create_op_call("pld.tensor.put", [dst, peer, src], {"atomic": 0, "chunk_rows": 0}, span)
    ir.create_op_call("pld.tensor.get", [dst, peer, src], {"chunk_cols": 0}, span)


def test_dsl_validate_chunk():
    """The DSL chunk_rows/chunk_cols accept non-negative static ints (0 = full)."""
    # Valid: 0 (full), positive ints — no exception.
    _validate_chunk(0, 0, "pld.tensor.put")
    _validate_chunk(4, 0, "pld.tensor.put")
    _validate_chunk(4, 32, "pld.tensor.put")


def test_dsl_validate_pipeline():
    """pipeline=True requires both chunk dims; pipeline=False is unconstrained."""
    # pipeline disabled → no constraint regardless of chunk.
    _validate_pipeline(False, 0, 0, "pld.tensor.put")
    # pipeline enabled with both chunk dims → ok.
    _validate_pipeline(True, 4, 32, "pld.tensor.put")
    # pipeline enabled missing a chunk dim → rejected.
    for cr, cc in ((0, 32), (4, 0), (0, 0)):
        with pytest.raises(ValueError, match="requires both chunk_rows>0 and chunk_cols>0"):
            _validate_pipeline(True, cr, cc, "pld.tensor.put")


def test_pipeline_packs_attr_and_requires_chunk():
    """The IR builder packs pipeline as a bool attr; the C++ deducer enforces both chunk dims."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)

    call = dist_tensor_ops.put(dst, peer, src, chunk_rows=4, chunk_cols=32, pipeline=True, span=span)
    # pipeline is a bool switch attr (like tile.load's `transpose`), not an int count.
    assert call.kwargs["pipeline"] is True

    # Deducer rejects pipeline without both chunk dims.
    with pytest.raises(ValueError, match="pipeline=True requires both chunk_rows>0 and chunk_cols>0"):
        ir.create_op_call(
            "pld.tensor.put", [dst, peer, src], {"atomic": 0, "pipeline": True, "chunk_rows": 4}, span
        )


def test_dsl_pipeline_requires_chunk():
    """The DSL put/get reject pipeline=True without both chunk dims, before lowering."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)

    with pytest.raises(ValueError, match="pipeline=True requires both chunk_rows>0 and chunk_cols>0"):
        dsl_tensor_ops.put(dst, peer, src, chunk_rows=4, pipeline=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pipeline=True requires both chunk_rows>0 and chunk_cols>0"):
        dsl_tensor_ops.get(dst, peer, src, chunk_cols=32, pipeline=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="must be non-negative"):
        _validate_chunk(-1, 0, "pld.tensor.put")
    with pytest.raises(TypeError, match="static"):
        _validate_chunk(1.5, 0, "pld.tensor.put")  # type: ignore[arg-type]


def test_tile_put_ir_builder_accepts_positional_atomic_compat():
    """Compatibility: raw tile builder still accepts the old positional atomic arg."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    stage = ir.Var(
        "stage",
        ir.TileType(
            [ir.ConstInt(16, DataType.INT64, span), ir.ConstInt(64, DataType.INT64, span)],
            DataType.FP16,
        ),
        span,
    )

    call = dist_tile_ops.put(dst, peer, src, stage, ir.AtomicType.Add, span=span)

    assert isinstance(call.type, ir.UnknownType)
    assert call.kwargs["atomic"] == int(ir.AtomicType.Add)


def test_tile_put_rejects_non_2d_stage():
    """Negative: post-conversion put stage must be the flattened [rows, cols] tile."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [1, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [1, 64], DataType.FP16, span)
    stage = _make_tile_var("stage", [1, 1, 64], DataType.FP16, span)

    with pytest.raises(ValueError, match="stage must be a 2D VEC staging tile"):
        dist_tile_ops.put(dst, peer, src, stage, atomic=ir.AtomicType.None_, span=span)


def test_tile_put_accepts_stage_smaller_than_transfer():
    """Positive: a sub-tile stage is a valid chunk — pto-isa TPUT auto-chunks it."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    stage = _make_tile_var("stage", [4, 32], DataType.FP16, span)

    call = dist_tile_ops.put(dst, peer, src, stage, atomic=ir.AtomicType.None_, span=span)
    assert isinstance(call.type, ir.UnknownType)


def test_tile_put_rejects_stage_larger_than_transfer():
    """Negative: a stage exceeding the flattened transfer in either dim is rejected."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    # 128 cols > 64 transfer cols.
    stage = _make_tile_var("stage", [16, 128], DataType.FP16, span)

    # InternalError, not ValueError: pld.tile.put is materialised by ConvertTensorToTileOps
    # and its staging tile is compiler-created, so an oversized stage is a pass bug.
    with pytest.raises(pypto.InternalError, match="must fit within"):
        dist_tile_ops.put(dst, peer, src, stage, atomic=ir.AtomicType.None_, span=span)


def test_tile_put_accepts_optional_second_stage():
    """Positive: a second (ping/pong) staging tile is accepted for double-buffering."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    ping = _make_tile_var("ping", [4, 32], DataType.FP16, span)
    pong = _make_tile_var("pong", [4, 32], DataType.FP16, span)

    call = dist_tile_ops.put(dst, peer, src, ping, atomic=ir.AtomicType.None_, stage2=pong, span=span)
    assert isinstance(call.type, ir.UnknownType)
    # stage2 is threaded in as the 5th positional operand.
    assert len(call.args) == 5


def test_tile_put_rejects_second_stage_shape_mismatch():
    """Negative: ping/pong staging tiles must have identical shape (pto-isa)."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    ping = _make_tile_var("ping", [4, 32], DataType.FP16, span)
    pong = _make_tile_var("pong", [8, 32], DataType.FP16, span)  # different rows

    with pytest.raises(ValueError, match="ping/pong staging tiles must have identical shape"):
        dist_tile_ops.put(dst, peer, src, ping, atomic=ir.AtomicType.None_, stage2=pong, span=span)


def test_tile_put_rejects_second_stage_dtype_mismatch():
    """Negative: the second staging tile must match dst dtype like the first."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    ping = _make_tile_var("ping", [4, 32], DataType.FP16, span)
    pong = _make_tile_var("pong", [4, 32], DataType.FP32, span)  # wrong dtype

    with pytest.raises(ValueError, match="stage2 dtype must match dst dtype"):
        dist_tile_ops.put(dst, peer, src, ping, atomic=ir.AtomicType.None_, stage2=pong, span=span)


def test_put_rejects_plain_tensor_dst():
    """Negative: a plain pl.Tensor dst is refused — must be window-bound."""
    span = ir.Span.unknown()
    plain = ir.Var("x", ir.TensorType([ir.ConstInt(16, DataType.INT64, span)], DataType.FP16), span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16], DataType.FP16, span)

    with pytest.raises(ValueError, match="DistributedTensor"):
        ir.create_op_call(
            "pld.tensor.put",
            [plain, peer, src],
            {"atomic": ir.AtomicType.None_},
            span,
        )


def test_put_accepts_plain_tensor_src():
    """Positive: plain pl.Tensor src is accepted — TPUT only needs a readable
    local GM region on the source side, no window membership required."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    plain = ir.Var("x", ir.TensorType([ir.ConstInt(16, DataType.INT64, span)], DataType.FP16), span)

    call = ir.create_op_call(
        "pld.tensor.put",
        [dst, peer, plain],
        {"atomic": ir.AtomicType.None_},
        span,
    )
    assert isinstance(call.type, ir.UnknownType)


def test_put_rejects_dtype_mismatch():
    """Negative: dst and src must share element type."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16], DataType.FP32, span)

    with pytest.raises(ValueError, match="element type"):
        ir.create_op_call(
            "pld.tensor.put",
            [dst, peer, src],
            {"atomic": ir.AtomicType.None_},
            span,
        )


def test_put_rejects_shape_mismatch():
    """Negative: dst and src must have the same static shape."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 32], DataType.FP16, span)

    with pytest.raises(ValueError, match="static shape"):
        ir.create_op_call(
            "pld.tensor.put",
            [dst, peer, src],
            {"atomic": ir.AtomicType.Add},
            span,
        )


def test_put_subregion_rejects_mismatched_offsets_rank():
    """Negative: subregion offsets and shape must match tensor rank."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    bad_dst_offsets = _make_shape_tuple([0], span)
    src_offsets = _make_shape_tuple([0, 0], span)
    shape = _make_shape_tuple([1, 64], span)

    with pytest.raises(ValueError, match="dst_offsets rank"):
        ir.create_op_call(
            "pld.tensor.put",
            [dst, peer, src, bad_dst_offsets, src_offsets, shape],
            {"atomic": ir.AtomicType.None_},
            span,
        )


def test_put_subregion_rejects_negative_offsets():
    """Negative: static subregion offsets must be non-negative."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    dst_offsets = _make_shape_tuple([-1, 0], span)
    src_offsets = _make_shape_tuple([0, 0], span)
    shape = _make_shape_tuple([1, 64], span)

    with pytest.raises(ValueError, match="dst_offsets dimension 0 must be non-negative"):
        ir.create_op_call(
            "pld.tensor.put",
            [dst, peer, src, dst_offsets, src_offsets, shape],
            {"atomic": ir.AtomicType.None_},
            span,
        )


def test_put_subregion_rejects_out_of_bounds_dst():
    """Negative: static dst offset + shape must stay within dst shape."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    dst_offsets = _make_shape_tuple([15, 0], span)
    src_offsets = _make_shape_tuple([0, 0], span)
    shape = _make_shape_tuple([2, 64], span)

    with pytest.raises(ValueError, match="dst subregion dimension 0 exceeds dst shape"):
        ir.create_op_call(
            "pld.tensor.put",
            [dst, peer, src, dst_offsets, src_offsets, shape],
            {"atomic": ir.AtomicType.None_},
            span,
        )


def test_put_subregion_rejects_out_of_bounds_src():
    """Negative: static src offset + shape must stay within src shape."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    dst_offsets = _make_shape_tuple([0, 0], span)
    src_offsets = _make_shape_tuple([15, 0], span)
    shape = _make_shape_tuple([2, 64], span)

    with pytest.raises(ValueError, match="src subregion dimension 0 exceeds src shape"):
        ir.create_op_call(
            "pld.tensor.put",
            [dst, peer, src, dst_offsets, src_offsets, shape],
            {"atomic": ir.AtomicType.None_},
            span,
        )


def test_put_rejects_non_scalar_peer():
    """Negative: peer must be a scalar rank index."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16], DataType.FP16, span)
    bad_peer = _make_distributed_tensor_var("p", [16], DataType.FP16, span)
    src = _make_distributed_tensor_var("src", [16], DataType.FP16, span)

    with pytest.raises(ValueError, match="scalar"):
        ir.create_op_call(
            "pld.tensor.put",
            [dst, bad_peer, src],
            {"atomic": ir.AtomicType.None_},
            span,
        )


# ---------------------------------------------------------------------------
# pld.tensor.get op (synchronous cross-rank bulk read — TGET)
# ---------------------------------------------------------------------------


def test_get_returns_unknown_type():
    """Positive: get is side-effect-only — result is UnknownType."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)

    call = ir.create_op_call(
        "pld.tensor.get",
        [dst, peer, src],
        {},
        span,
    )
    assert isinstance(call.type, ir.UnknownType)


def test_get_subregion_returns_unknown_type():
    """Positive: offset get reads matching subregions and is side-effect-only."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [8, 64], DataType.FP16, span)
    dst_offsets = _make_shape_tuple([3, 0], span)
    src_offsets = _make_shape_tuple([1, 0], span)
    shape = _make_shape_tuple([1, 64], span)

    call = ir.create_op_call(
        "pld.tensor.get",
        [dst, peer, src, dst_offsets, src_offsets, shape],
        {},
        span,
    )
    assert isinstance(call.type, ir.UnknownType)


def test_get_subregion_dynamic_shape_requires_chunk():
    """A dynamic subregion transfer extent is allowed with a static chunk — a
    dynamic innermost dim needs chunk_cols to bound the VEC staging tile."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    m = ir.Var("m", ir.ScalarType(DataType.INT32), span)  # dynamic transfer cols
    dst_offsets = _make_shape_tuple([0, 0], span)
    src_offsets = _make_shape_tuple([0, 0], span)
    dyn_shape = ir.MakeTuple([ir.ConstInt(16, DataType.INT64, span), m], span)

    # Without chunk_cols → rejected.
    with pytest.raises(ValueError, match="dynamic innermost transfer dim needs a static chunk_cols"):
        ir.create_op_call("pld.tensor.get", [dst, peer, src, dst_offsets, src_offsets, dyn_shape], {}, span)

    # With chunk_cols → accepted.
    call = ir.create_op_call(
        "pld.tensor.get",
        [dst, peer, src, dst_offsets, src_offsets, dyn_shape],
        {"chunk_cols": 32},
        span,
    )
    assert isinstance(call.type, ir.UnknownType)


def test_get_full_slice_dynamic_window_requires_chunk():
    """Full-slice get with a dynamic-shaped window (dst/src) is allowed with a
    static chunk to bound the staging tile."""
    span = ir.Span.unknown()
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    n = ir.Var("n", ir.ScalarType(DataType.INT32), span)
    dst = _make_dynamic_window_var("dst", n, span)
    src = _make_dynamic_window_var("src", n, span)

    with pytest.raises(ValueError, match="dynamic leading transfer dim needs a static chunk_rows"):
        ir.create_op_call("pld.tensor.get", [dst, peer, src], {}, span)

    call = ir.create_op_call("pld.tensor.get", [dst, peer, src], {"chunk_rows": 4}, span)
    assert isinstance(call.type, ir.UnknownType)


def test_tile_get_returns_unknown_type():
    """Positive: tile get is the post-conversion form with an explicit stage tile."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    stage = _make_tile_var("stage", [16, 64], DataType.FP16, span)

    call = dist_tile_ops.get(dst, peer, src, stage, span=span)

    assert isinstance(call.type, ir.UnknownType)
    assert call.kwargs == {}


def test_tile_get_subregion_returns_unknown_type():
    """Positive: tile get subregions validate the explicit stage against transfer shape."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [8, 64], DataType.FP16, span)
    stage = _make_tile_var("stage", [1, 64], DataType.FP16, span)

    call = dist_tile_ops.get(
        dst,
        peer,
        src,
        stage,
        dst_offsets=[3, 0],
        src_offsets=[1, 0],
        shape=[1, 64],
        span=span,
    )

    assert isinstance(call.type, ir.UnknownType)
    assert len(call.args) == 7


def test_tile_get_rejects_stage_dtype_mismatch():
    """Negative: post-conversion get stage dtype must match dst/src dtype."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    stage = _make_tile_var("stage", [16, 64], DataType.FP32, span)

    with pytest.raises(ValueError, match="stage dtype must match dst dtype"):
        dist_tile_ops.get(dst, peer, src, stage, span=span)


def test_tile_get_accepts_stage_smaller_than_transfer():
    """Positive: a sub-tile stage is a valid chunk — pto-isa TGET auto-chunks it."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    # Stage holds 8x64 < transfer 16x64 — fits in both flattened dims.
    stage = _make_tile_var("stage", [8, 64], DataType.FP16, span)

    call = dist_tile_ops.get(dst, peer, src, stage, span=span)
    assert isinstance(call.type, ir.UnknownType)


def test_tile_get_rejects_stage_larger_than_transfer():
    """Negative: a stage exceeding the flattened transfer in either dim is rejected."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    # 32 rows > 16 transfer rows.
    stage = _make_tile_var("stage", [32, 64], DataType.FP16, span)

    # InternalError, not ValueError: see the put sibling above.
    with pytest.raises(pypto.InternalError, match="must fit within"):
        dist_tile_ops.get(dst, peer, src, stage, span=span)


def test_tile_get_rejects_non_2d_stage():
    """Negative: post-conversion get stage must be the flattened [rows, cols] tile."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [1, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [1, 64], DataType.FP16, span)
    stage = _make_tile_var("stage", [1, 1, 64], DataType.FP16, span)

    with pytest.raises(ValueError, match="stage must be a 2D VEC staging tile"):
        dist_tile_ops.get(dst, peer, src, stage, span=span)


def test_get_rejects_unexpected_kwargs():
    """Negative: get accepts only chunk_rows/chunk_cols attrs — others are rejected."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16], DataType.FP16, span)

    with pytest.raises(ValueError, match="Unknown kwarg 'atomic'"):
        ir.create_op_call(
            "pld.tensor.get",
            [dst, peer, src],
            {"atomic": 0},
            span,
        )


def test_get_accepts_plain_tensor_dst():
    """Positive: plain pl.Tensor dst is accepted — TGET only needs a writable
    local GM region to receive into."""
    span = ir.Span.unknown()
    plain = ir.Var("x", ir.TensorType([ir.ConstInt(16, DataType.INT64, span)], DataType.FP16), span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16], DataType.FP16, span)

    call = ir.create_op_call(
        "pld.tensor.get",
        [plain, peer, src],
        {},
        span,
    )
    assert isinstance(call.type, ir.UnknownType)


def test_tile_get_accepts_plain_tensor_dst():
    """Positive: plain pl.Tensor dst is accepted by pld.tile.get — TGET only
    needs a writable local GM region to receive into."""
    span = ir.Span.unknown()
    plain = ir.Var("x", ir.TensorType([ir.ConstInt(16, DataType.INT64, span)], DataType.FP16), span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16], DataType.FP16, span)
    stage = _make_tile_var("stage", [1, 16], DataType.FP16, span)

    call = dist_tile_ops.get(plain, peer, src, stage, span=span)

    assert isinstance(call.type, ir.UnknownType)


def test_tile_get_accepts_optional_second_stage():
    """Positive: a second (ping/pong) staging tile is accepted for double-buffering."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    ping = _make_tile_var("ping", [4, 32], DataType.FP16, span)
    pong = _make_tile_var("pong", [4, 32], DataType.FP16, span)

    call = dist_tile_ops.get(dst, peer, src, ping, stage2=pong, span=span)
    assert isinstance(call.type, ir.UnknownType)
    assert len(call.args) == 5


def test_tile_get_rejects_second_stage_shape_mismatch():
    """Negative: ping/pong staging tiles must have identical shape (pto-isa)."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    ping = _make_tile_var("ping", [4, 32], DataType.FP16, span)
    pong = _make_tile_var("pong", [4, 16], DataType.FP16, span)  # different cols

    with pytest.raises(ValueError, match="ping/pong staging tiles must have identical shape"):
        dist_tile_ops.get(dst, peer, src, ping, stage2=pong, span=span)


def test_get_rejects_plain_tensor_src():
    """Negative: a plain pl.Tensor src is refused — must be window-bound."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    plain = ir.Var("x", ir.TensorType([ir.ConstInt(16, DataType.INT64, span)], DataType.FP16), span)

    with pytest.raises(ValueError, match="DistributedTensor"):
        ir.create_op_call(
            "pld.tensor.get",
            [dst, peer, plain],
            {},
            span,
        )


def test_get_rejects_dtype_mismatch():
    """Negative: dst and src must share element type."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16], DataType.FP32, span)

    with pytest.raises(ValueError, match="element type"):
        ir.create_op_call(
            "pld.tensor.get",
            [dst, peer, src],
            {},
            span,
        )


def test_get_rejects_shape_mismatch():
    """Negative: dst and src must have the same static shape."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 32], DataType.FP16, span)

    with pytest.raises(ValueError, match="static shape"):
        ir.create_op_call(
            "pld.tensor.get",
            [dst, peer, src],
            {},
            span,
        )


def test_get_subregion_rejects_mismatched_offsets_rank():
    """Negative: subregion offsets and shape must match tensor rank."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    bad_dst_offsets = _make_shape_tuple([0], span)
    src_offsets = _make_shape_tuple([0, 0], span)
    shape = _make_shape_tuple([1, 64], span)

    with pytest.raises(ValueError, match="dst_offsets rank"):
        ir.create_op_call(
            "pld.tensor.get",
            [dst, peer, src, bad_dst_offsets, src_offsets, shape],
            {},
            span,
        )


def test_get_subregion_rejects_negative_offsets():
    """Negative: static subregion offsets must be non-negative."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    dst_offsets = _make_shape_tuple([-1, 0], span)
    src_offsets = _make_shape_tuple([0, 0], span)
    shape = _make_shape_tuple([1, 64], span)

    with pytest.raises(ValueError, match="dst_offsets dimension 0 must be non-negative"):
        ir.create_op_call(
            "pld.tensor.get",
            [dst, peer, src, dst_offsets, src_offsets, shape],
            {},
            span,
        )


def test_get_subregion_rejects_out_of_bounds_dst():
    """Negative: static dst offset + shape must stay within dst shape."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    dst_offsets = _make_shape_tuple([15, 0], span)
    src_offsets = _make_shape_tuple([0, 0], span)
    shape = _make_shape_tuple([2, 64], span)

    with pytest.raises(ValueError, match="dst subregion dimension 0 exceeds dst shape"):
        ir.create_op_call(
            "pld.tensor.get",
            [dst, peer, src, dst_offsets, src_offsets, shape],
            {},
            span,
        )


def test_get_subregion_rejects_out_of_bounds_src():
    """Negative: static src offset + shape must stay within src shape."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    dst_offsets = _make_shape_tuple([0, 0], span)
    src_offsets = _make_shape_tuple([15, 0], span)
    shape = _make_shape_tuple([2, 64], span)

    with pytest.raises(ValueError, match="src subregion dimension 0 exceeds src shape"):
        ir.create_op_call(
            "pld.tensor.get",
            [dst, peer, src, dst_offsets, src_offsets, shape],
            {},
            span,
        )


def test_get_rejects_rank_mismatch():
    """Negative: dst and src ranks must match."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64, 4], DataType.FP16, span)

    with pytest.raises(ValueError, match="rank"):
        ir.create_op_call(
            "pld.tensor.get",
            [dst, peer, src],
            {},
            span,
        )


def test_get_rejects_non_positive_static_shape():
    """Negative: dst/src static shape dims must be positive."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 0], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 0], DataType.FP16, span)

    with pytest.raises(ValueError, match="positive"):
        ir.create_op_call(
            "pld.tensor.get",
            [dst, peer, src],
            {},
            span,
        )


def test_get_rejects_non_scalar_peer():
    """Negative: peer must be a scalar rank index."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16], DataType.FP16, span)
    bad_peer = _make_distributed_tensor_var("p", [16], DataType.FP16, span)
    src = _make_distributed_tensor_var("src", [16], DataType.FP16, span)

    with pytest.raises(ValueError, match="scalar"):
        ir.create_op_call(
            "pld.tensor.get",
            [dst, bad_peer, src],
            {},
            span,
        )


# ---------------------------------------------------------------------------
# pld.tensor.all_to_all_v — type deduction (5-arg, send_counts + recv_counts)
# ---------------------------------------------------------------------------

_AAV_NR = 2
_AAV_MAX_RECV = 4
_AAV_TOTAL = _AAV_NR * _AAV_MAX_RECV
_AAV_SIZE = 64


def _make_tensor_var(name: str, shape: list[int], dtype: DataType, span: ir.Span) -> ir.Var:
    shape_exprs: list[ir.Expr] = [ir.ConstInt(v, DataType.INT64, span) for v in shape]
    return ir.Var(name, ir.TensorType(shape_exprs, dtype), span)


def _make_all_to_all_v_args(
    span: ir.Span,
    *,
    counts_shape: list[int] | None = None,
    counts_dtype: DataType = DataType.INT32,
    recv_shape: list[int] | None = None,
    signal_shape: list[int] | None = None,
    core_num: int = 1,
) -> list[ir.Expr]:
    """Build a valid 6-arg operand list, with the counts/signal operands and core_num overridable."""
    shape = counts_shape or [_AAV_NR, 1]
    # recv_counts is always [NR, 1] (same layout as the barrier signal).
    return [
        _make_tensor_var("inp", [_AAV_TOTAL, _AAV_SIZE], DataType.FP32, span),
        _make_distributed_tensor_var("target", [_AAV_TOTAL, _AAV_SIZE], DataType.FP32, span),
        _make_distributed_tensor_var("signal", signal_shape or [_AAV_NR, 1], DataType.INT32, span),
        _make_tensor_var("counts", shape, counts_dtype, span),
        _make_distributed_tensor_var("recv_counts", recv_shape or [_AAV_NR, 1], DataType.INT32, span),
        ir.ConstInt(core_num, DataType.INDEX, span),
    ]


def test_all_to_all_v_returns_target_window_type():
    """Positive: window-as-result — the deduced type is the target window's."""
    span = ir.Span.unknown()
    call = ir.create_op_call("pld.tensor.all_to_all_v", _make_all_to_all_v_args(span), {}, span)
    assert isinstance(call.type, ir.DistributedTensorType)
    assert call.type.dtype == DataType.FP32


def test_all_to_all_v_accepts_1d_send_counts():
    """send_counts may be 1D [NR] as well as 2D [NR, 1]; recv_counts stays [NR, 1]."""
    span = ir.Span.unknown()
    call = ir.create_op_call(
        "pld.tensor.all_to_all_v",
        _make_all_to_all_v_args(span, counts_shape=[_AAV_NR]),
        {},
        span,
    )
    assert isinstance(call.type, ir.DistributedTensorType)


def test_all_to_all_v_accepts_window_bound_send_counts():
    """Counts published into a window by a preceding exchange are accepted."""
    span = ir.Span.unknown()
    args = _make_all_to_all_v_args(span)
    args[3] = _make_distributed_tensor_var("counts_win", [_AAV_NR, 1], DataType.INT32, span)
    call = ir.create_op_call("pld.tensor.all_to_all_v", args, {}, span)
    assert isinstance(call.type, ir.DistributedTensorType)


def test_all_to_all_v_accepts_window_bound_input():
    """Input published into a window by a preceding exchange is accepted."""
    span = ir.Span.unknown()
    args = _make_all_to_all_v_args(span)
    args[0] = _make_distributed_tensor_var("inp_win", [_AAV_TOTAL, _AAV_SIZE], DataType.FP32, span)
    call = ir.create_op_call("pld.tensor.all_to_all_v", args, {}, span)
    assert isinstance(call.type, ir.DistributedTensorType)


def test_all_to_all_v_rejects_1d_signal():
    """Signal must be 2D [NR, S] — lowering emits 2-D MakeSignalOffsets."""
    span = ir.Span.unknown()
    args = _make_all_to_all_v_args(span)
    args[2] = _make_distributed_tensor_var("signal_1d", [_AAV_NR], DataType.INT32, span)
    with pytest.raises(ValueError, match="signal must be 2D"):
        ir.create_op_call("pld.tensor.all_to_all_v", args, {}, span)


@pytest.mark.parametrize("signal_stride", [1, 2, 3, 5])
def test_all_to_all_v_accepts_wider_signal_stride(signal_stride):
    """A [NR, S] signal for any positive compile-time S is accepted (RFC #2521
    K2's block-aware barrier gives each admitted block a private lane at
    `peer * S + block_idx`; counts never ride the signal — they are pulled from
    the send_counts windows — so no lane is reserved. core_num is still gated at
    1 elsewhere, so this only proves the shape check itself was relaxed, not
    that block_num>1 is reachable end-to-end yet)."""
    span = ir.Span.unknown()
    args = _make_all_to_all_v_args(span, signal_shape=[_AAV_NR, signal_stride])
    call = ir.create_op_call("pld.tensor.all_to_all_v", args, {}, span)
    assert isinstance(call.type, ir.DistributedTensorType)


def test_all_to_all_v_rejects_zero_width_signal():
    """Signal second dimension (S) must be a positive compile-time constant."""
    span = ir.Span.unknown()
    args = _make_all_to_all_v_args(span, signal_shape=[_AAV_NR, 0])
    with pytest.raises(
        ValueError, match="signal second dimension .* must be a positive compile-time constant"
    ):
        ir.create_op_call("pld.tensor.all_to_all_v", args, {}, span)


def test_all_to_all_v_accepts_dynamic_core_num():
    """core_num is `int | Scalar[INDEX]` (RFC #2521 item 11.5): a runtime scalar
    is accepted, because only a statically-known value can be range-checked at
    compile time — a dynamic one's positivity is validated at the runtime entry
    instead."""
    span = ir.Span.unknown()
    args = _make_all_to_all_v_args(span)
    args[5] = ir.Var("core_num", ir.ScalarType(DataType.INDEX), span)
    call = ir.create_op_call("pld.tensor.all_to_all_v", args, {}, span)
    assert isinstance(call.type, ir.DistributedTensorType)


def test_all_to_all_v_rejects_non_integer_core_num():
    """core_num must be an integer Scalar: a float-typed scalar is rejected at
    the IR boundary instead of being silently forwarded to the entry."""
    span = ir.Span.unknown()
    args = _make_all_to_all_v_args(span)
    args[5] = ir.Var("core_num", ir.ScalarType(DataType.FP32), span)
    with pytest.raises(ValueError, match="core_num must be an integer Scalar"):
        ir.create_op_call("pld.tensor.all_to_all_v", args, {}, span)


def test_all_to_all_v_requires_recv_counts_operand():
    """The 4-arg form is rejected — recv_counts exposes the receive-side counts."""
    span = ir.Span.unknown()
    args = _make_all_to_all_v_args(span)[:4]
    with pytest.raises(ValueError, match="requires 6 args"):
        ir.create_op_call("pld.tensor.all_to_all_v", args, {}, span)


def test_all_to_all_v_rejects_recv_counts_bad_width():
    """recv_counts second dim must be 1 (same layout as the barrier signal)."""
    span = ir.Span.unknown()
    args = _make_all_to_all_v_args(span, recv_shape=[_AAV_NR, 8])
    with pytest.raises(ValueError, match="recv_counts second dimension must be 1"):
        ir.create_op_call("pld.tensor.all_to_all_v", args, {}, span)


def test_all_to_all_v_rejects_non_int32_send_counts():
    span = ir.Span.unknown()
    args = _make_all_to_all_v_args(span, counts_dtype=DataType.FP32)
    with pytest.raises(ValueError, match="send_counts must have INT32 element type"):
        ir.create_op_call("pld.tensor.all_to_all_v", args, {}, span)


def test_all_to_all_v_rejects_send_counts_rank_mismatch():
    """send_counts dim 0 must be NR — otherwise a destination has no count."""
    span = ir.Span.unknown()
    args = _make_all_to_all_v_args(span, counts_shape=[_AAV_NR + 1, 1])
    with pytest.raises(ValueError, match="send_counts dim 0"):
        ir.create_op_call("pld.tensor.all_to_all_v", args, {}, span)


def test_all_to_all_v_rejects_3d_send_counts():
    span = ir.Span.unknown()
    args = _make_all_to_all_v_args(span, counts_shape=[_AAV_NR, 1, 1])
    with pytest.raises(ValueError, match="send_counts must be 1D"):
        ir.create_op_call("pld.tensor.all_to_all_v", args, {}, span)


def test_all_to_all_v_rejects_non_divisible_target_rows():
    """NR must divide target dim 0 — MAX_RECV is that quotient."""
    span = ir.Span.unknown()
    args = _make_all_to_all_v_args(span)
    odd_rows = _AAV_NR * _AAV_MAX_RECV + 1
    args[0] = _make_tensor_var("inp", [odd_rows, _AAV_SIZE], DataType.FP32, span)
    args[1] = _make_distributed_tensor_var("target", [odd_rows, _AAV_SIZE], DataType.FP32, span)
    with pytest.raises(ValueError, match="must divide target dim 0"):
        ir.create_op_call("pld.tensor.all_to_all_v", args, {}, span)


def test_all_to_all_v_core_num_defaults_to_one():
    """An absent core_num means the single-block launch every rail starts from."""
    span = ir.Span.unknown()
    args = _make_all_to_all_v_args(span)[:5]
    call = dist_tensor_ops.all_to_all_v(*args, span=span)
    assert isinstance(call.args[5], ir.ConstInt)
    assert call.args[5].value == 1
    assert "core_num" not in call.kwargs


def test_all_to_all_v_carries_core_num_arg():
    """An explicit core_num reaches the Call as a real argument for the lowering rails to read."""
    span = ir.Span.unknown()
    args = _make_all_to_all_v_args(span)[:5]
    call = dist_tensor_ops.all_to_all_v(*args, core_num=4, span=span)
    assert isinstance(call.args[5], ir.ConstInt)
    assert call.args[5].value == 4
    assert "core_num" not in call.kwargs


@pytest.mark.parametrize("core_num", [0, -1])
def test_all_to_all_v_rejects_non_positive_core_num(core_num):
    """No rail can launch zero or fewer blocks."""
    span = ir.Span.unknown()
    args = _make_all_to_all_v_args(span)[:5]
    with pytest.raises(ValueError, match="core_num must be positive"):
        dist_tensor_ops.all_to_all_v(*args, core_num=core_num, span=span)


def test_all_to_all_v_rejects_core_num_kwarg():
    """core_num is the 6th operand, so the legacy kwarg spelling must be refused.

    Accepting both would let a Call carry two disagreeing values: lowering reads
    the operand, while structural compare/hash count the kwarg and the printer
    emits ``core_num=`` twice, producing IR that cannot be re-parsed.
    """
    span = ir.Span.unknown()
    args = _make_all_to_all_v_args(span)
    with pytest.raises(ValueError, match="does not accept a 'core_num' keyword argument"):
        ir.create_op_call("pld.tensor.all_to_all_v", args, {"core_num": 8}, span)


def test_all_to_all_v_declares_core_num_as_an_argument():
    """The schema must describe all six operands, not five."""
    assert ir.get_op_argument_count("pld.tensor.all_to_all_v") == 6


def test_builtin_all_to_all_v_rejects_non_integer_core_num():
    """The builtin rail validates core_num's type too, not just the public op.

    A float-typed scalar reaching the builtin is otherwise emitted verbatim by
    the dispatch, and a tensor-typed one fails only as an internal check.
    """
    span = ir.Span.unknown()
    args = _make_all_to_all_v_args(span)
    args[5] = ir.Var("core_num", ir.ScalarType(DataType.FP32), span)
    with pytest.raises(ValueError, match="core_num must be an integer Scalar"):
        _ir._create_internal_op_call("builtin.tensor.all_to_all_v", args, {"dtype": DataType.FP32}, span)


def test_all_to_all_v_rejects_input_target_alias():
    """input is read while target receives incoming pushes — they must differ.

    Reusing one buffer races this rank's outgoing reads against peers' writes,
    so the two roles cannot be served by the same operand.
    """
    span = ir.Span.unknown()
    args = _make_all_to_all_v_args(span)
    args[0] = args[1]
    with pytest.raises(ValueError, match="must be two distinct buffers"):
        ir.create_op_call("pld.tensor.all_to_all_v", args, {}, span)


def _strided_tensor_type(shape: list[int], stride: list[int], span: ir.Span) -> ir.TensorType:
    shape_exprs: list[ir.Expr] = [ir.ConstInt(v, DataType.INT64, span) for v in shape]
    stride_exprs: list[ir.Expr] = [ir.ConstInt(v, DataType.INT64, span) for v in stride]
    view = ir.TensorView(stride_exprs, ir.TensorLayout.ND)
    return ir.TensorType(shape_exprs, DataType.FP32, None, view)


def test_all_to_all_v_accepts_packed_row_major_input_view():
    """A view whose strides *are* the packed ones stays acceptable."""
    span = ir.Span.unknown()
    args = _make_all_to_all_v_args(span)
    packed = _strided_tensor_type([_AAV_TOTAL, _AAV_SIZE], [_AAV_SIZE, 1], span)
    args[0] = ir.Var("inp", packed, span)
    call = ir.create_op_call("pld.tensor.all_to_all_v", args, {}, span)
    assert isinstance(call.type, ir.DistributedTensorType)


def test_all_to_all_v_rejects_statically_strided_input():
    """Both rails address the payload with flat element arithmetic.

    A gapped view would move the wrong bytes, so a stride vector that is
    provably not the packed row-major one is rejected at construction.
    """
    span = ir.Span.unknown()
    args = _make_all_to_all_v_args(span)
    gapped = _strided_tensor_type([_AAV_TOTAL, _AAV_SIZE], [2 * _AAV_SIZE, 1], span)
    args[0] = ir.Var("inp", gapped, span)
    with pytest.raises(ValueError, match="packed row-major contiguous view"):
        ir.create_op_call("pld.tensor.all_to_all_v", args, {}, span)


@pytest.mark.parametrize(
    ("index", "role", "shape"),
    [(2, "signal", [_AAV_NR, 1]), (3, "send_counts", [_AAV_NR, 1]), (4, "recv_counts", [_AAV_NR, 1])],
)
def test_all_to_all_v_rejects_strided_control_operands(index, role, shape):
    """The control operands are indexed as flatly as the payload.

    The kernel reads `send_counts_base[dest]`, `signal_base + peer` and
    `recv_counts_base + my_rank` without applying declared strides, so a gapped
    view would read the wrong count or wait on the wrong signal cell.
    """
    span = ir.Span.unknown()
    args = _make_all_to_all_v_args(span)
    shape_exprs: list[ir.Expr] = [ir.ConstInt(v, DataType.INT64, span) for v in shape]
    stride_exprs: list[ir.Expr] = [ir.ConstInt(v, DataType.INT64, span) for v in (4, 1)]
    view = ir.TensorView(stride_exprs, ir.TensorLayout.ND)
    gapped = ir.DistributedTensorType(shape_exprs, DataType.INT32, None, view)
    args[index] = ir.Var(role, gapped, span)
    with pytest.raises(ValueError, match="packed row-major contiguous view"):
        ir.create_op_call("pld.tensor.all_to_all_v", args, {}, span)


def test_all_to_all_v_rejects_partial_valid_shape_target():
    """A valid_shape narrower than the shape is not a dense payload block."""
    span = ir.Span.unknown()
    args = _make_all_to_all_v_args(span)
    shape_exprs: list[ir.Expr] = [ir.ConstInt(v, DataType.INT64, span) for v in (_AAV_TOTAL, _AAV_SIZE)]
    stride_exprs: list[ir.Expr] = [ir.ConstInt(v, DataType.INT64, span) for v in (_AAV_SIZE, 1)]
    valid_exprs: list[ir.Expr] = [ir.ConstInt(v, DataType.INT64, span) for v in (_AAV_TOTAL, _AAV_SIZE // 2)]
    view = ir.TensorView(stride_exprs, ir.TensorLayout.ND, valid_exprs)
    args[1] = ir.Var("target", ir.DistributedTensorType(shape_exprs, DataType.FP32, None, view), span)
    with pytest.raises(ValueError, match="full, packed view"):
        ir.create_op_call("pld.tensor.all_to_all_v", args, {}, span)


def _make_indexed_all_to_all_v_args(span: ir.Span) -> list[ir.Expr]:
    args = _make_all_to_all_v_args(span)
    # Nmax deliberately differs from P*C: indices address the original input.
    args[0] = _make_tensor_var("inp", [13, _AAV_SIZE], DataType.FP32, span)
    args.insert(5, _make_tensor_var("index", [_AAV_NR, _AAV_MAX_RECV], DataType.INT32, span))
    return args


def test_indexed_all_to_all_v_accepts_original_input_capacity():
    span = ir.Span.unknown()
    args = _make_indexed_all_to_all_v_args(span)
    call = ir.create_op_call("pld.tensor.indexed_all_to_all_v", args, {}, span)
    assert isinstance(call.type, ir.DistributedTensorType)
    assert call.type is args[1].type
    assert ir.get_op_argument_count("pld.tensor.indexed_all_to_all_v") == 7


@pytest.mark.parametrize(
    "left,right,names",
    [
        (2, 3, "signal and send_counts"),
        (2, 4, "signal and recv_counts"),
        (3, 4, "send_counts and recv_counts"),
    ],
)
def test_indexed_all_to_all_v_rejects_aliased_control_buffers(left, right, names):
    span = ir.Span.unknown()
    args = _make_indexed_all_to_all_v_args(span)
    args[3] = _make_distributed_tensor_var("send_counts", [_AAV_NR, 1], DataType.INT32, span)
    args[right] = args[left]
    with pytest.raises(ValueError, match=f"{names} must be distinct buffers"):
        ir.create_op_call("pld.tensor.indexed_all_to_all_v", args, {}, span)


def test_indexed_all_to_all_v_accepts_distinct_window_control_buffers():
    span = ir.Span.unknown()
    args = _make_indexed_all_to_all_v_args(span)
    args[3] = _make_distributed_tensor_var("send_counts", [_AAV_NR, 1], DataType.INT32, span)
    call = ir.create_op_call("pld.tensor.indexed_all_to_all_v", args, {}, span)
    assert call.type is args[1].type


@pytest.mark.parametrize(
    "shape,dtype",
    [
        ([_AAV_NR * _AAV_MAX_RECV], DataType.INT32),
        ([_AAV_NR, _AAV_MAX_RECV], DataType.INT64),
        ([_AAV_NR + 1, _AAV_MAX_RECV], DataType.INT32),
        ([_AAV_NR, _AAV_MAX_RECV + 1], DataType.INT32),
    ],
)
def test_indexed_all_to_all_v_rejects_invalid_index(shape, dtype):
    span = ir.Span.unknown()
    args = _make_indexed_all_to_all_v_args(span)
    args[5] = _make_tensor_var("index", shape, dtype, span)
    with pytest.raises(ValueError, match="index must"):
        ir.create_op_call("pld.tensor.indexed_all_to_all_v", args, {}, span)


def test_indexed_all_to_all_v_accepts_extra_local_copy_aivs():
    span = ir.Span.unknown()
    args = _make_indexed_all_to_all_v_args(span)
    args[-1] = ir.ConstInt(_AAV_NR + 1, DataType.INDEX, span)
    call = ir.create_op_call("pld.tensor.indexed_all_to_all_v", args, {}, span)
    assert call.args[-1] is args[-1]


def test_indexed_all_to_all_v_wrapper_preserves_index_and_defaults_core_num():
    span = ir.Span.unknown()
    args = _make_indexed_all_to_all_v_args(span)[:-1]
    call = dist_tensor_ops.indexed_all_to_all_v(*args, span=span)
    assert call.args[5] is args[5]
    assert isinstance(call.args[6], ir.ConstInt)
    assert call.args[6].value == 1
    with pytest.raises(TypeError, match="got bool"):
        dist_tensor_ops.indexed_all_to_all_v(*args, core_num=True, span=span)


@pytest.mark.parametrize("local", [False, True])
def test_indexed_all_to_all_v_accepts_local_receive_counts(local):
    span = ir.Span.unknown()
    args = _make_indexed_all_to_all_v_args(span)
    if local:
        args[4] = _make_tensor_var("recv", [_AAV_NR, 1], DataType.INT32, span)
    call = ir.create_op_call("pld.tensor.indexed_all_to_all_v", args, {}, span)
    assert call.args[4] is args[4]
    assert call.type is args[1].type


# ---------------------------------------------------------------------------
# pld.tensor.put_async / get_async (V1 asynchronous URMA transfer)
# ---------------------------------------------------------------------------


def test_put_async_returns_dst_type():
    """Positive: the async result aliases dst, so its type is dst's type."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)

    call = dist_tensor_ops.put_async(dst, peer, src, span=span)
    ir.assert_structural_equal(call.type, dst.type)


@pytest.mark.parametrize("op_name", ["put_async", "get_async"])
@pytest.mark.parametrize("surface", ["raw", "ir", "dsl"])
@pytest.mark.parametrize("region", [False, True])
def test_async_transfer_accepts_plain_local_tensor(op_name, surface, region):
    """Local tensors are accepted through every API and preserve dst's type."""
    span = ir.Span.unknown()
    local = _make_tensor_var("local", [16, 64], DataType.FP16, span)
    remote = _make_distributed_tensor_var("remote", [16, 64], DataType.FP16, span)
    dst, src = (remote, local) if op_name == "put_async" else (local, remote)
    kwargs = dict(dst_offsets=[1, 0], src_offsets=[2, 0], shape=[1, 64]) if region else {}
    if surface == "raw":
        args: list[ir.Expr] = [dst, ir.ConstInt(1, DataType.INT32, span), src]
        args.extend(_make_shape_tuple(values, span) for values in kwargs.values())
        call = ir.create_op_call(f"pld.tensor.{op_name}", args, {"engine": int(ir.CommEngine.URMA)}, span)
    elif surface == "ir":
        call = getattr(dist_tensor_ops, op_name)(dst, 1, src, **kwargs)
    else:
        local_wrapper = Tensor(expr=local)
        remote_wrapper = DistributedTensor(expr=remote)
        dst_wrapper, src_wrapper = (
            (remote_wrapper, local_wrapper) if op_name == "put_async" else (local_wrapper, remote_wrapper)
        )
        result = getattr(dsl_tensor_ops, op_name)(dst_wrapper, 1, src_wrapper, **kwargs)
        assert isinstance(result, DistributedTensor) == (op_name == "put_async")
        call = result.unwrap()
    ir.assert_structural_equal(call.type, dst.type)


def test_async_transfer_requires_urma_engine():
    """V1 rejects every engine value other than CommEngine.URMA by name."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)

    with pytest.raises(ValueError, match="CommEngine.URMA"):
        ir.create_op_call("pld.tensor.put_async", [dst, peer, src], {"engine": 0}, span)
    with pytest.raises(ValueError, match="CommEngine.URMA"):
        ir.create_op_call("pld.tensor.get_async", [dst, peer, src], {"engine": 2}, span)


def test_put_async_requires_region_args_together():
    """The three region arguments are an all-or-nothing group."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)

    with pytest.raises(ValueError, match="must be provided together"):
        dist_tensor_ops.put_async(dst, peer, src, dst_offsets=[0, 0], span=span)


def test_put_async_rejects_noncontiguous_subregion():
    """A narrower innermost extent leaves gaps between rows; V1 rejects it."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    dst_offsets = _make_shape_tuple([0, 0], span)
    src_offsets = _make_shape_tuple([0, 0], span)
    narrow = _make_shape_tuple([2, 32], span)

    with pytest.raises(ValueError, match="subregion is not contiguous"):
        ir.create_op_call(
            "pld.tensor.put_async",
            [dst, peer, src, dst_offsets, src_offsets, narrow],
            {"engine": int(ir.CommEngine.URMA)},
            span,
        )


def test_get_async_rejects_plain_tensor_src():
    """The source of an async GET must be a window-bound DistributedTensor."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_tensor_var("src", [16, 64], DataType.FP16, span)

    with pytest.raises(ValueError, match="window-bound"):
        ir.create_op_call("pld.tensor.get_async", [dst, peer, src], {"engine": int(ir.CommEngine.URMA)}, span)


def test_put_async_rejects_partial_inner_dimension():
    """Rank-3+ subregions must span every dimension after the leading one."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [2, 4, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [2, 4, 64], DataType.FP16, span)
    offsets = _make_shape_tuple([0, 0, 0], span)
    partial = _make_shape_tuple([2, 1, 64], span)

    with pytest.raises(ValueError, match="subregion is not contiguous"):
        ir.create_op_call(
            "pld.tensor.put_async",
            [dst, peer, src, offsets, offsets, partial],
            {"engine": int(ir.CommEngine.URMA)},
            span,
        )


def test_get_async_rejects_partial_inner_dimension():
    """The GET mirror has the same rank-3+ contiguity rule."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [2, 4, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [2, 4, 64], DataType.FP16, span)
    offsets = _make_shape_tuple([0, 0, 0], span)
    partial = _make_shape_tuple([2, 1, 64], span)

    with pytest.raises(ValueError, match="subregion is not contiguous"):
        ir.create_op_call(
            "pld.tensor.get_async",
            [dst, peer, src, offsets, offsets, partial],
            {"engine": int(ir.CommEngine.URMA)},
            span,
        )


def test_put_async_accepts_leading_dimension_subregion():
    """A partial leading dimension is still one contiguous flattened range."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [2, 4, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [2, 4, 64], DataType.FP16, span)
    dst_offsets = _make_shape_tuple([1, 0, 0], span)
    src_offsets = _make_shape_tuple([0, 0, 0], span)
    one_plane = _make_shape_tuple([1, 4, 64], span)

    call = ir.create_op_call(
        "pld.tensor.put_async",
        [dst, peer, src, dst_offsets, src_offsets, one_plane],
        {"engine": int(ir.CommEngine.URMA)},
        span,
    )
    ir.assert_structural_equal(call.type, dst.type)


@pytest.mark.parametrize("tensor_type", [ir.TensorType, ir.DistributedTensorType])
def test_put_async_rejects_non_dense_endpoint_view(tensor_type):
    """A strided view is not one contiguous GM range; V1 has no packing."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [2, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    shape = [ir.ConstInt(2, DataType.INT64, span), ir.ConstInt(64, DataType.INT64, span)]
    stride = [ir.ConstInt(128, DataType.INT64, span), ir.ConstInt(1, DataType.INT64, span)]
    view = ir.TensorView(stride=stride, layout=ir.TensorLayout.ND)
    src = ir.Var(
        "src",
        tensor_type(shape, DataType.FP16, tensor_view=view),
        span,
    )

    with pytest.raises(ValueError, match="not dense"):
        ir.create_op_call("pld.tensor.put_async", [dst, peer, src], {"engine": int(ir.CommEngine.URMA)}, span)


@pytest.mark.parametrize("tensor_type", [ir.TensorType, ir.DistributedTensorType])
def test_put_async_rejects_non_nd_implicit_layout(tensor_type):
    """An implicit (empty-stride) DN/NZ view is not dense row-major."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    shape = [ir.ConstInt(16, DataType.INT64, span), ir.ConstInt(64, DataType.INT64, span)]
    view = ir.TensorView(layout=ir.TensorLayout.DN)
    src = ir.Var(
        "src",
        tensor_type(shape, DataType.FP16, tensor_view=view),
        span,
    )

    with pytest.raises(ValueError, match="row-major ND"):
        ir.create_op_call("pld.tensor.put_async", [dst, peer, src], {"engine": int(ir.CommEngine.URMA)}, span)


def test_put_async_rejects_non_integer_peer():
    """The peer rank is an address coordinate, not a data scalar."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.FP32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)

    with pytest.raises(ValueError, match="integer rank index"):
        ir.create_op_call("pld.tensor.put_async", [dst, peer, src], {"engine": int(ir.CommEngine.URMA)}, span)


def test_put_async_rejects_non_integer_offsets():
    """Offsets become address coordinates; a float must not pass as one."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    float_offsets = ir.MakeTuple(
        [ir.ConstFloat(0.0, DataType.FP32, span), ir.ConstInt(0, DataType.INT64, span)], span
    )
    offsets = _make_shape_tuple([0, 0], span)
    shape = _make_shape_tuple([16, 64], span)

    with pytest.raises(ValueError, match="integer or index"):
        ir.create_op_call(
            "pld.tensor.put_async",
            [dst, peer, src, float_offsets, offsets, shape],
            {"engine": int(ir.CommEngine.URMA)},
            span,
        )


@pytest.mark.parametrize("op_name", ["put_async", "get_async"])
@pytest.mark.parametrize(
    "tensor_shape, offsets, transfer_shape",
    [
        ([16, 64], [3, 8], [1, 32]),
        ([2, 4, 64], [1, 1, 0], [1, 2, 64]),
        ([2, 4, 64], [1, 2, 8], [1, 1, 32]),
        ([2, 4, 64], [1, 2, 8], [1, 1, 1]),
        ([64], [8], [32]),
    ],
)
def test_async_transfer_accepts_contiguous_singleton_prefix(op_name, tensor_shape, offsets, transfer_shape):
    """Singleton outer dimensions never cross their physical strides."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", tensor_shape, DataType.FP16, span)
    src = _make_distributed_tensor_var("src", tensor_shape, DataType.FP16, span)

    call = getattr(dist_tensor_ops, op_name)(
        dst, 0, src, dst_offsets=offsets, src_offsets=offsets, shape=transfer_shape, span=span
    )
    assert call.type is dst.type


@pytest.mark.parametrize("op_name", ["put_async", "get_async"])
@pytest.mark.parametrize(
    "dst_shape, src_shape, transfer_shape",
    [
        ([16, 64], [16, 64], [2, 32]),
        ([2, 4, 64], [2, 4, 64], [2, 1, 64]),
        ([2, 4, 64], [2, 4, 64], [1, 2, 32]),
        ([2, 2, 64], [2, 4, 64], [2, 2, 64]),
        ([2, 4, 64], [2, 2, 64], [2, 2, 64]),
    ],
)
def test_async_transfer_rejects_gaps_on_either_endpoint(op_name, dst_shape, src_shape, transfer_shape):
    """A region must be contiguous under both endpoints' physical row strides."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", dst_shape, DataType.FP16, span)
    src = _make_distributed_tensor_var("src", src_shape, DataType.FP16, span)
    offsets = [0] * len(transfer_shape)

    with pytest.raises(ValueError, match="subregion is not contiguous"):
        getattr(dist_tensor_ops, op_name)(
            dst, 0, src, dst_offsets=offsets, src_offsets=offsets, shape=transfer_shape, span=span
        )


@pytest.mark.parametrize("op_name", ["put_async", "get_async"])
def test_async_transfer_dynamic_extent_requires_full_inner_dimension(op_name):
    """A runtime row count cannot be assumed to be one to allow narrow rows."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    rows = ir.Var("rows", ir.ScalarType(DataType.INDEX), span)
    builder = getattr(dist_tensor_ops, op_name)

    call = builder(dst, 0, src, dst_offsets=[0, 0], src_offsets=[0, 0], shape=[rows, 64], span=span)
    assert call.type is dst.type
    with pytest.raises(ValueError, match="subregion is not contiguous"):
        builder(dst, 0, src, dst_offsets=[0, 0], src_offsets=[0, 0], shape=[rows, 32], span=span)


@pytest.mark.parametrize("op_name", ["put_async", "get_async"])
@pytest.mark.parametrize("surface", ["raw", "ir", "dsl"])
def test_async_transfer_rejects_negative_peer(op_name, surface):
    """Reject a known invalid rank even when the IR builder is bypassed."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)

    with pytest.raises(ValueError, match="peer rank must be non-negative, got -1"):
        if surface == "raw":
            ir.create_op_call(
                f"pld.tensor.{op_name}",
                [dst, ir.ConstInt(-1, DataType.INT32, span), src],
                {"engine": int(ir.CommEngine.URMA)},
                span,
            )
        elif surface == "ir":
            getattr(dist_tensor_ops, op_name)(dst, -1, src, span=span)
        else:
            getattr(dsl_tensor_ops, op_name)(DistributedTensor(expr=dst), -1, DistributedTensor(expr=src))


@pytest.mark.parametrize("op_name", ["put_async", "get_async"])
@pytest.mark.parametrize("peer_value", [0, 1])
def test_async_transfer_accepts_nonnegative_constant_peer(op_name, peer_value):
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    call = getattr(dist_tensor_ops, op_name)(dst, peer_value, src, span=span)
    assert call.args[1].value == peer_value


@pytest.mark.parametrize("op_name", ["put_async", "get_async"])
@pytest.mark.parametrize("surface", ["ir", "dsl"])
@pytest.mark.parametrize("engine", [1.9, True, "1", 1, None, _ir.AtomicType.Add])
def test_async_transfer_rejects_engine_coercion(op_name, surface, engine):
    """Values convertible to integer 1 must not silently select URMA."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)

    with pytest.raises(TypeError, match="engine must be CommEngine.URMA"):
        if surface == "ir":
            getattr(dist_tensor_ops, op_name)(dst, 0, src, engine=engine, span=span)
        else:
            getattr(dsl_tensor_ops, op_name)(
                DistributedTensor(expr=dst), 0, DistributedTensor(expr=src), engine=engine
            )


@pytest.mark.parametrize("op_name", ["put_async", "get_async"])
def test_async_transfer_declares_dst_src_effects(op_name):
    """The registration declares dst ReadWrite and src Read."""
    full = f"pld.tensor.{op_name}"
    assert ir.op_has_declared_arg_effect(full, 0)
    assert ir.op_has_declared_arg_effect(full, 2)
    assert ir.get_op_arg_effect(full, 0) == ir.ArgEffect.ReadWrite
    assert ir.get_op_arg_effect(full, 2) == ir.ArgEffect.Read


@pytest.mark.parametrize("op_name", ["put_async", "get_async"])
def test_async_transfer_engine_rejection_names_sdma_rdma(op_name):
    """The engine error names the unavailable engines, not just the value."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)

    with pytest.raises(ValueError, match="SDMA/RDMA"):
        ir.create_op_call(f"pld.tensor.{op_name}", [dst, peer, src], {"engine": 0}, span)


@pytest.mark.parametrize(
    "name",
    ["pld.tensor.get_async_event", "pld.tensor.put_async_event", "pld.tile.get_async", "pld.tile.put_async"],
)
def test_async_transfer_result_alias_and_effects(name):
    assert _ir.get_op_output_arity(name) == 2
    assert _ir.get_op_tuple_result_aliases(name) == {0: 0}
    assert ir.get_op_arg_effect(name, 0) == ir.ArgEffect.ReadWrite
    assert ir.get_op_arg_effect(name, 1) == ir.ArgEffect.Read
    assert ir.get_op_arg_effect(name, 2) == ir.ArgEffect.Read
    assert _ir.get_op_mutable_session_arg(name) == 3
    assert ir.get_op_arg_effect(name, 3) == ir.ArgEffect.ReadWrite


@pytest.mark.parametrize("direction", ["put", "get"])
def test_tensor_event_has_no_scratch_operand(direction):
    name = f"pld.tensor.{direction}_async_event"
    assert ir.get_op_argument_count(name) == 4
    tile = f"pld.tile.{direction}_async"
    assert ir.get_op_argument_count(tile) == 5
    assert ir.get_op_arg_effect(tile, 4) == ir.ArgEffect.ReadWrite
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [32], DataType.FP16, span)
    src = _make_distributed_tensor_var("src", [32], DataType.FP16, span)
    session = _make_session(span)
    scratch = ir.Var("scratch", ir.TileType([1, 512], DataType.UINT8), span)
    with pytest.raises(ValueError, match="dst, peer, src, session"):
        ir.create_op_call(name, [dst, ir.ConstInt(1, DataType.INT32, span), src, session, scratch], {}, span)
    with pytest.raises(TypeError):
        getattr(dist_tensor_ops, f"{direction}_async_event")(dst, 1, src, session, _scratch=scratch)


def test_explicit_get_ir_operand_contracts():
    span = ir.Span.unknown()
    dst = _make_tensor_var("dst", [32], DataType.FP16, span)
    src = _make_distributed_tensor_var("src", [32], DataType.FP16, span)
    ctx = dist_system_ops.get_comm_ctx(src)
    session = dist_system_ops.make_session(ctx)
    assert isinstance(session.type, ir.AsyncSessionType)
    with pytest.raises(ValueError, match="CommCtx"):
        dist_system_ops.make_session(dst)
    with pytest.raises(TypeError, match="engine must be CommEngine"):
        dist_system_ops.make_session(ctx, engine=cast(Any, 1))
    with pytest.raises(ValueError, match="non-negative"):
        dist_tensor_ops.get_async_event(dst, -1, src, session=session)
    with pytest.raises(ValueError, match="DistributedTensor"):
        dist_tensor_ops.get_async_event(dst, 0, dst, session=session)
    with pytest.raises(ValueError, match="shape"):
        dist_tensor_ops.get_async_event(
            _make_tensor_var("short", [16], DataType.FP16, span), 0, src, session=session
        )
    with pytest.raises(ValueError, match="AsyncSession"):
        dist_tensor_ops.get_async_event(dst, 0, src, ctx)
    result = dist_tensor_ops.get_async_event(dst, 0, src, session)
    ir.assert_structural_equal(ir.TupleGetItemExpr(result, 0, span).type, dst.type)
    event = ir.TupleGetItemExpr(result, 1, span)
    assert isinstance(event.type, ir.AsyncEventType)
    assert isinstance(dist_system_ops.defer_wait_event(event, session).type, ir.UnknownType)
    with pytest.raises(ValueError, match="AsyncEvent"):
        dist_system_ops.defer_wait_event(session)
    with pytest.raises(ValueError, match="AsyncSession"):
        dist_system_ops.defer_wait_event(event, ctx)


def test_get_async_requires_region_args_together():
    """GET mirrors PUT: the three region arguments are all-or-nothing."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)

    with pytest.raises(ValueError, match="must be provided together"):
        dist_tensor_ops.get_async(dst, peer, src, dst_offsets=[0, 0], span=span)


@pytest.mark.parametrize("op_name", ["put_async", "get_async"])
@pytest.mark.parametrize("plain_local", [False, True])
@pytest.mark.parametrize(
    "dst_shape, src_shape, dst_dtype, src_dtype, region, match",
    [
        ([16, 64], [16, 64], DataType.FP16, DataType.FP32, None, "same element type"),
        ([16, 64], [16, 64, 1], DataType.FP16, DataType.FP16, None, "rank"),
        ([16, 64], [8, 64], DataType.FP16, DataType.FP16, None, "same static shape"),
        ([16, 64], [16, 64], DataType.FP16, DataType.FP16, ([-1, 0], [0, 0], [1, 64]), "non-negative"),
        ([16, 64], [16, 64], DataType.FP16, DataType.FP16, ([15, 0], [0, 0], [2, 64]), "exceeds dst shape"),
        ([16, 64], [16, 64], DataType.FP16, DataType.FP16, ([0, 0], [0, 0], [0, 64]), "must be positive"),
    ],
)
def test_async_transfer_rejects_invalid_shape_or_region(
    op_name, plain_local, dst_shape, src_shape, dst_dtype, src_dtype, region, match
):
    """Dtype/rank/full-slice shape and static-region bounds share the transfer validators."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", dst_shape, dst_dtype, span)
    src = _make_distributed_tensor_var("src", src_shape, src_dtype, span)
    if plain_local:
        if op_name == "put_async":
            src = _make_tensor_var("src", src_shape, src_dtype, span)
        else:
            dst = _make_tensor_var("dst", dst_shape, dst_dtype, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)
    args: list[ir.Expr] = [dst, peer, src]
    if region is not None:
        dst_offsets, src_offsets, transfer_shape = region
        args.extend(
            [
                _make_shape_tuple(dst_offsets, span),
                _make_shape_tuple(src_offsets, span),
                _make_shape_tuple(transfer_shape, span),
            ]
        )

    with pytest.raises(ValueError, match=match):
        ir.create_op_call(
            f"pld.tensor.{op_name}",
            args,
            {"engine": int(ir.CommEngine.URMA)},
            span,
        )


@pytest.mark.parametrize("op_name", ["put_async", "get_async"])
def test_async_transfer_rejects_unknown_atomic_kwarg(op_name):
    """Atomic accumulation is not part of this interface; an unknown kwarg is rejected."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    peer = ir.Var("peer", ir.ScalarType(DataType.INT32), span)

    with pytest.raises(ValueError, match="Unknown kwarg 'atomic'"):
        ir.create_op_call(
            f"pld.tensor.{op_name}",
            [dst, peer, src],
            {"engine": int(ir.CommEngine.URMA), "atomic": 1},
            span,
        )


# ---------------------------------------------------------------------------
# pld.system.make_session / pld.tensor.put_async_event / pld.system.wait_event
# (V2 explicit session + event surface)
# ---------------------------------------------------------------------------


def _make_session(span):
    """Build a session over a fresh comm context, as the DSL would."""
    target = _make_distributed_tensor_var("win", [16, 64], DataType.FP16, span)
    ctx = ir.create_op_call("pld.system.get_comm_ctx", [target], {}, span)
    return dist_system_ops.make_session(ctx, span=span)


def test_make_session_returns_async_session_type():
    span = ir.Span.unknown()
    session = _make_session(span)
    assert isinstance(session.type, ir.AsyncSessionType)
    assert session.type is ir.AsyncSessionType.get()


def test_make_session_requires_comm_ctx():
    """The session is built on a CommContext, not on the tensor itself."""
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("win", [16, 64], DataType.FP16, span)
    with pytest.raises(ValueError, match="CommCtx"):
        ir.create_op_call("pld.system.make_session", [target], {"engine": int(ir.CommEngine.URMA)}, span)


def test_make_session_requires_urma_engine():
    """V2 pins the engine exactly as V1 does: URMA only, rejected by name."""
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("win", [16, 64], DataType.FP16, span)
    ctx = ir.create_op_call("pld.system.get_comm_ctx", [target], {}, span)
    with pytest.raises(ValueError, match="CommEngine.URMA"):
        ir.create_op_call("pld.system.make_session", [ctx], {"engine": 0}, span)


def test_make_session_rejects_the_old_peer_operand():
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("win", [16, 64], DataType.FP16, span)
    ctx = dist_system_ops.get_comm_ctx(target)
    with pytest.raises(ValueError, match="exactly 1"):
        ir.create_op_call(
            "pld.system.make_session",
            [ctx, ir.ConstInt(1, DataType.INT32, span)],
            {"engine": int(ir.CommEngine.URMA)},
            span,
        )


def test_tensor_put_async_event_rejects_negative_peer():
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    src = _make_tensor_var("src", [16, 64], DataType.FP16, span)
    with pytest.raises(ValueError, match="non-negative"):
        dist_tensor_ops.put_async_event(dst, -1, src, _make_session(span), span=span)


def test_make_session_rejects_non_enum_engine_in_builder():
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("win", [16, 64], DataType.FP16, span)
    ctx = ir.create_op_call("pld.system.get_comm_ctx", [target], {}, span)
    with pytest.raises(TypeError, match="CommEngine.URMA"):
        dist_system_ops.make_session(ctx, engine=cast(Any, 1), span=span)


def test_tensor_put_async_event_returns_dst_alias_and_event():
    span = ir.Span.unknown()
    session = _make_session(span)
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)

    call = dist_tensor_ops.put_async_event(dst, 1, src, session, span=span)
    assert isinstance(call.type, ir.TupleType)
    assert call.type.types[0] is dst.type
    assert isinstance(call.type.types[1], ir.AsyncEventType)


@pytest.mark.parametrize(
    "operation",
    ["pld.tensor.put_async_event", "pld.tensor.get_async_event"],
)
def test_event_transfer_requires_session_handle(operation):
    """The session operand must be a handle even when the peer is a valid rank."""
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    peer = ir.ConstInt(1, DataType.INT32, span)
    with pytest.raises(ValueError, match="AsyncSession"):
        ir.create_op_call(operation, [dst, peer, src, peer], {}, span)


@pytest.mark.parametrize(
    "operation",
    ["pld.tensor.put_async_event", "pld.tensor.get_async_event"],
)
def test_event_transfer_rejects_engine_kwarg(operation):
    """Engine selection belongs to make_session on both transfer paths."""
    span = ir.Span.unknown()
    session = _make_session(span)
    remote = _make_distributed_tensor_var("remote", [16, 64], DataType.FP16, span)
    local = _make_tensor_var("local", [16, 64], DataType.FP16, span)
    dst, src = (remote, local) if operation == "pld.tensor.put_async_event" else (local, remote)
    with pytest.raises(ValueError, match="Unknown kwarg 'engine'"):
        ir.create_op_call(
            operation,
            [dst, ir.ConstInt(1, DataType.INT32, span), src, session],
            {"engine": int(ir.CommEngine.URMA)},
            span,
        )


@pytest.mark.parametrize(
    "controls,message",
    [
        ({"cqe_policy": 3}, "cqe_policy"),
        ({"submit_mode": -1}, "submit_mode"),
        ({"submit_mode": 1, "batch_size": 0}, "nonzero"),
        ({"batch_size": -1}, "nonnegative"),
    ],
)
def test_session_validates_raw_submission_controls(controls, message):
    span = ir.Span.unknown()
    with pytest.raises(ValueError, match=message):
        ir.create_op_call("pld.system.set_session_config", [_make_session(span)], controls, span)


def test_session_builder_encodes_submission_controls():
    span = ir.Span.unknown()
    call = dist_system_ops.set_session_config(
        _make_session(span),
        cqe_policy=ir.UrmaCqePolicy.NoCqe,
        submit_mode=ir.AsyncSubmitMode.Defer,
        batch_size=4,
        span=span,
    )
    assert call.kwargs == {
        "cqe_policy": int(ir.UrmaCqePolicy.NoCqe),
        "submit_mode": int(ir.AsyncSubmitMode.Defer),
        "batch_size": 4,
    }


def test_session_rejects_batch_size_above_int_max():
    span = ir.Span.unknown()
    with pytest.raises(ValueError, match="INT32_MAX"):
        dist_system_ops.set_session_config(_make_session(span), batch_size=1 << 31, span=span)


@pytest.mark.parametrize("direction", ["put", "get"])
@pytest.mark.parametrize("control", ["cqe_policy", "submit_mode", "batch_size"])
def test_tensor_event_rejects_raw_submission_controls(direction, control):
    span = ir.Span.unknown()
    remote = _make_distributed_tensor_var("remote", [32], DataType.FP32, span)
    local = _make_tensor_var("local", [32], DataType.FP32, span)
    dst, src = (remote, local) if direction == "put" else (local, remote)
    with pytest.raises(ValueError, match=f"Unknown kwarg '{control}'"):
        ir.create_op_call(
            f"pld.tensor.{direction}_async_event",
            [dst, ir.ConstInt(1, DataType.INT32, span), src, _make_session(span)],
            {control: 1},
            span,
        )


def test_tensor_put_async_event_requires_peer_on_submission():
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    src = _make_tensor_var("src", [16, 64], DataType.FP16, span)
    with pytest.raises(ValueError, match="dst, peer, src, session"):
        ir.create_op_call("pld.tensor.put_async_event", [dst, src, _make_session(span)], {}, span)


def test_tensor_put_async_event_requires_distributed_destination():
    span = ir.Span.unknown()
    session = _make_session(span)
    dst = _make_tensor_var("dst", [16, 64], DataType.FP16, span)
    src = _make_tensor_var("src", [16, 64], DataType.FP16, span)
    with pytest.raises(ValueError, match="DistributedTensor"):
        ir.create_op_call(
            "pld.tensor.put_async_event", [dst, ir.ConstInt(1, DataType.INT32, span), src, session], {}, span
        )


def test_tensor_put_async_event_accepts_ordinary_gm_source():
    span = ir.Span.unknown()
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    src = _make_tensor_var("src", [16, 64], DataType.FP16, span)
    call = dist_tensor_ops.put_async_event(dst, 1, src, _make_session(span), span=span)
    assert call.args[2] is src
    assert isinstance(call.type, ir.TupleType)
    assert call.type.types[0] == dst.type


def test_tensor_put_async_event_rejects_dtype_mismatch():
    span = ir.Span.unknown()
    session = _make_session(span)
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP32, span)
    with pytest.raises(ValueError, match="same element type"):
        ir.create_op_call(
            "pld.tensor.put_async_event", [dst, ir.ConstInt(1, DataType.INT32, span), src, session], {}, span
        )


def test_wait_event_returns_bool():
    span = ir.Span.unknown()
    session = _make_session(span)
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    result = dist_tensor_ops.put_async_event(dst, 1, src, session, span=span)
    event = ir.TupleGetItemExpr(result, 1, span)

    call = dist_system_ops.wait_event(event, session, span=span)
    assert isinstance(call.type, ir.ScalarType)
    assert call.type.dtype == DataType.BOOL


def test_wait_event_rejects_swapped_operands():
    """Event and session are distinct handle types, so the order is checked."""
    span = ir.Span.unknown()
    session = _make_session(span)
    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    result = dist_tensor_ops.put_async_event(dst, 1, src, session, span=span)
    event = ir.TupleGetItemExpr(result, 1, span)

    with pytest.raises(ValueError, match="AsyncEvent"):
        ir.create_op_call("pld.system.wait_event", [session, event], {}, span)


def test_v2_session_surface_roundtrips_through_printer():
    """Printed IR re-parses to a structurally identical program.

    Covers the DSL surface end to end: ``pld.system.make_session`` carries an
    ``engine`` kwarg, and the two opaque handles (AsyncSession, AsyncEvent)
    must print and re-parse as named types.
    """

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            dst: pld.DistributedTensor[[16, 64], pl.FP16],
            src: pld.DistributedTensor[[16, 64], pl.FP16],
        ):
            ctx = pld.system.get_comm_ctx(dst)
            session = pld.system.make_session(ctx)
            _out, evt = pld.tensor.put_async_event(dst, 1, src, session)
            pld.system.wait_event(evt, session)

    printed = str(Program)
    assert "pld.system.make_session" in printed
    assert "pld.tensor.put_async_event" in printed
    assert "pld.system.wait_event" in printed

    reparsed = pl.parse_program(printed)
    ir.assert_structural_equal(reparsed, Program)


def test_v2_dsl_wrappers_return_handle_types():
    """The DSL layer returns AsyncSession / AsyncEvent wrappers, not raw Calls.

    Exercised through the DSL wrappers directly rather than inside a
    ``@pl.program``: a program body is *parsed* as DSL, so ordinary Python
    (an assignment into a captured dict) is not valid there. The wrappers
    accept raw ``ir.Expr`` through ``_unwrap``'s fallthrough.
    """
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("win", [16, 64], DataType.FP16, span)
    ctx = dsl_dist_system.get_comm_ctx(DistributedTensor(expr=target))
    session = dsl_dist_system.make_session(ctx)
    assert isinstance(session, AsyncSession)

    dst = _make_distributed_tensor_var("dst", [16, 64], DataType.FP16, span)
    src = _make_distributed_tensor_var("src", [16, 64], DataType.FP16, span)
    out, event = dsl_dist_tensor.put_async_event(
        DistributedTensor(expr=dst), 1, DistributedTensor(expr=src), session
    )
    assert isinstance(event, AsyncEvent)

    assert isinstance(out, DistributedTensor)
    out_field, event_field = out.unwrap(), event.unwrap()
    assert isinstance(out_field, ir.TupleGetItemExpr) and isinstance(event_field, ir.TupleGetItemExpr)
    assert (out_field.index, event_field.index) == (0, 1)
    assert out_field.tuple is event_field.tuple

    done = dsl_dist_system.wait_event(event, session)
    assert isinstance(done.unwrap().type, ir.ScalarType)


def test_v2_dsl_make_session_rejects_non_enum_engine():
    """The DSL wrapper validates the engine before the IR builder sees it."""
    span = ir.Span.unknown()
    target = _make_distributed_tensor_var("win", [16, 64], DataType.FP16, span)
    ctx = dsl_dist_system.get_comm_ctx(DistributedTensor(expr=target))
    with pytest.raises(TypeError, match="CommEngine.URMA"):
        dsl_dist_system.make_session(ctx, engine=cast(Any, "URMA"))


@pytest.mark.parametrize(
    ("engine", "tag"),
    [(pld.CommEngine.Default, None), (pld.CommEngine.CCU_SCHED, 2), (pld.CommEngine.CCU_MS, 3)],
)
def test_allgather_engine_builder_and_effects(engine, tag):
    span = ir.Span.unknown()
    data = ir.Var("data", ir.DistributedTensorType([1, 256], DataType.BF16), span)
    target = ir.Var("target", ir.DistributedTensorType([2, 256], DataType.BF16), span)
    signal = ir.Var("signal", ir.DistributedTensorType([2, 1], DataType.INT32), span)
    call = dist_tensor_ops.allgather(data, target, signal, engine=engine)
    if tag is not None:
        assert type(call.kwargs["engine"]) is int
        assert call.kwargs["engine"] == int(engine) == tag
        assert f"engine=pld.CommEngine.{engine.name}" in ir.python_print(call, format=False)
    else:
        assert "engine" not in call.kwargs
    assert call.type is target.type
    assert ir.get_op_arg_effect("pld.tensor.allgather", 0) == ir.ArgEffect.Read
    assert ir.get_op_arg_effect("pld.tensor.allgather", 1) == ir.ArgEffect.Write
    assert ir.get_op_arg_effect("pld.tensor.allgather", 2) == ir.ArgEffect.ReadWrite
    ir.assert_structural_equal(call, ir.deserialize(ir.serialize(call)), enable_auto_mapping=True)


@pytest.mark.parametrize("engine", ["ccu", "default", 1])
def test_allgather_engine_rejects_invalid_values(engine):
    span = ir.Span.unknown()
    data = ir.Var("data", ir.DistributedTensorType([1, 256], DataType.BF16), span)
    target = ir.Var("target", ir.DistributedTensorType([2, 256], DataType.BF16), span)
    signal = ir.Var("signal", ir.DistributedTensorType([2, 1], DataType.INT32), span)
    with pytest.raises(TypeError, match="engine must be a CommEngine"):
        dist_tensor_ops.allgather(data, target, signal, engine=engine)


@pytest.mark.parametrize(
    "legacy, expected_kwargs",
    [("default", {}), ("ccu", {"engine": 2}), (0, {"engine": 0}), (1, {"engine": 2})],
)
def test_allgather_loads_legacy_engine(legacy, expected_kwargs):
    span = ir.Span.unknown()
    data = _make_distributed_tensor_var("data", [1, 256], DataType.BF16, span)
    target = _make_distributed_tensor_var("target", [2, 256], DataType.BF16, span)
    signal = _make_distributed_tensor_var("signal", [2, 1], DataType.INT32, span)
    old_call = ir.Call(
        ir.get_op("pld.tensor.allgather"), [data, target, signal], {"engine": legacy}, target.type, span
    )
    expected = ir.Call(
        ir.get_op("pld.tensor.allgather"), [data, target, signal], expected_kwargs, target.type, span
    )
    ir.assert_structural_equal(ir.deserialize(ir.serialize(old_call)), expected, enable_auto_mapping=True)


def test_shared_comm_engine_is_checked_by_each_operation():
    span = ir.Span.unknown()
    data = _make_distributed_tensor_var("data", [1, 256], DataType.BF16, span)
    target = _make_distributed_tensor_var("target", [2, 256], DataType.BF16, span)
    signal = _make_distributed_tensor_var("signal", [2, 1], DataType.INT32, span)
    with pytest.raises(ValueError, match="CommEngine.CCU_SCHED"):
        dist_tensor_ops.allgather(data, target, signal, engine=pld.CommEngine.URMA)
    local = _make_tensor_var("local", [1, 256], DataType.BF16, span)
    with pytest.raises(ValueError, match="CommEngine.URMA"):
        dist_tensor_ops.put_async(data, 0, local, engine=pld.CommEngine.CCU_SCHED)


def test_allgather_rejects_unknown_ir_engine():
    span = ir.Span.unknown()
    args = [
        _make_distributed_tensor_var("data", [1, 256], DataType.BF16, span),
        _make_distributed_tensor_var("target", [2, 256], DataType.BF16, span),
        _make_distributed_tensor_var("signal", [2, 1], DataType.INT32, span),
    ]
    with pytest.raises(ValueError, match="CommEngine"):
        ir.create_op_call("pld.tensor.allgather", args, {"engine": 99}, span)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
