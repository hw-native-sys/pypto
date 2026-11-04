# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Conversion contracts shared by executed DSL values and annotations."""

import operator
import types
from typing import TYPE_CHECKING, Any, cast

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import DataType, ir
from pypto.language.ambient import active_frame, reset_active_frame, set_active_frame
from pypto.language.typing._host import coerce_host_scalar, wrap_output_like
from pypto.language.typing._runtime_scalar import runtime
from pypto.language.typing.arg_direction import param_directions
from pypto.language.typing.type_utils import (
    annotation_to_return_slots,
    annotation_to_return_types,
    annotation_to_type,
    apply_result_type,
    as_int,
    facade_class_for_type,
    from_int,
    implicit_tile_view_defaults,
    to_expr,
    to_int,
    wrap_expr,
)

if TYPE_CHECKING:
    from pypto.language.tracing.semantics import PtoFrame
    from typing_extensions import assert_type

    def _check_heterogeneous_tuple_annotation(value: pl.Tuple[pl.Tensor, pl.Scalar]) -> None:
        # A homogeneous tuple view would lose the individual element types.
        # The runtime expression bridge must preserve the existing static alias.
        assert_type(value[0], pl.Tensor)
        assert_type(value[1], pl.Scalar)


@pytest.mark.parametrize(
    ("value", "dtype", "node"),
    [(7, pl.INT32, ir.ConstInt), (1.5, pl.FP32, ir.ConstFloat), (True, pl.BOOL, ir.ConstBool)],
)
def test_explicit_constant_conversion_builds_typed_scalar(
    value: bool | int | float,
    dtype: DataType,
    node: type[ir.ConstInt | ir.ConstFloat | ir.ConstBool],
) -> None:
    scalar = from_int(value, dtype)
    expr = to_expr(scalar)
    assert isinstance(scalar, pl.Scalar)
    assert isinstance(expr, node)
    assert expr.value == value
    assert expr.type == ir.ScalarType(dtype)
    assert to_expr(from_int(value, dtype)).type == expr.type
    with pytest.raises(TypeError, match="no host truth value"):
        bool(scalar)


def test_explicit_constant_conversion_follows_dtype_node_kind():
    int_as_float = to_expr(from_int(7, pl.FP32))
    assert isinstance(int_as_float, ir.ConstFloat)
    assert int_as_float.value == 7.0 and int_as_float.dtype == pl.FP32
    float_as_int = to_expr(from_int(7.0, pl.INT32))
    assert isinstance(float_as_int, ir.ConstInt)
    assert float_as_int.value == 7 and float_as_int.dtype == pl.INT32
    with pytest.raises(TypeError, match="non-integral"):
        from_int(1.5, pl.INT32)


def test_scalar_arithmetic_preserves_typed_operand_and_host_literal_boundary():
    lhs = from_int(7, pl.INT32)
    rhs = from_int(3, pl.INT32)
    expr = to_expr(lhs + rhs * rhs)
    assert isinstance(expr, ir.Add)
    assert expr.left is lhs.unwrap()
    assert isinstance(expr.right, ir.Mul)
    assert expr.type == ir.ScalarType(pl.INT32)
    # Structural conversion must not eagerly reify Python literals.
    assert to_expr(2) == 2
    assert to_expr(1.5) == 1.5
    assert isinstance(coerce_host_scalar(2, "add", "rhs"), ir.ConstInt)
    assert coerce_host_scalar(2, "add", "rhs").type == ir.ScalarType(pl.INDEX)
    assert isinstance(coerce_host_scalar(True, "add", "rhs"), ir.ConstBool)
    assert coerce_host_scalar(1.5, "add", "rhs").type == ir.ScalarType(DataType.DEFAULT_CONST_FLOAT)
    assert coerce_host_scalar(expr, "add", "lhs") is expr
    with pytest.raises(TypeError, match="unsupported type"):
        coerce_host_scalar("2", "add", "rhs")


@pytest.mark.parametrize(
    "memory",
    [
        pl.Mem.Vec,
        pl.Mem.Mat,
        pl.Mem.Left,
        pl.Mem.Right,
        pl.Mem.Acc,
        pl.Mem.LeftScale,
        pl.Mem.Scaling,
        pl.Mem.RightScale,
    ],
)
def test_annotations_agree_with_program_parameter_types(memory):
    # The parser's supported memory-space syntax names the enum member;
    # a Python closure variable in this slot is not part of its grammar.
    program = pl.parse(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.Opaque)
    def main(
        self,
        x: pl.Tensor[[16, 32], pl.FP32],
        tile: pl.Tile[[16, 32], pl.FP32, pl.Mem.{memory.name}, pl.TileView(valid_shape=[8, 32])],
        n: pl.Scalar[pl.INT32],
        array: pl.Array[4, pl.INT32],
        ptr: pl.Ptr,
    ):
        pass
""")
    assert isinstance(program, ir.Program)
    func = program.get_function("main")
    assert func is not None
    annotations = [
        pl.Tensor[[16, 32], pl.FP32],
        pl.Tile[[16, 32], pl.FP32, memory, pl.TileView(valid_shape=[8, 32])],
        pl.Scalar[pl.INT32],
        pl.Array[4, pl.INT32],
        pl.Ptr,
    ]
    for param, annotation in zip(func.params, annotations, strict=True):
        converted = annotation_to_type(annotation)
        assert converted == param.type
        assert to_expr(wrap_expr(param, converted)) is param


@pytest.mark.parametrize("memory", [None, *ir.MemorySpace])
def test_implicit_tile_layout_matches_native_view(memory):
    """Check physical shapes with literal, symbolic and mixed extents."""
    span = ir.Span.unknown()
    rows = ir.Var("rows", ir.ScalarType(pl.INDEX), span)
    one = ir.ConstInt(1, pl.INDEX, span)
    for shape in ([32, 16], [1, 1], [32, one], [rows, 1], [2, 32, 1]):
        view = ir.TileType(shape, pl.FP32, memory_space=memory).get_effective_tile_view()
        assert implicit_tile_view_defaults(shape, memory) == (view.blayout, view.slayout, view.fractal)


def test_implicit_tile_layout_folds_negated_literal_extent():
    span = ir.Span.unknown()
    one = ir.Neg(ir.ConstInt(-1, pl.INDEX, span), pl.INDEX, span)
    assert implicit_tile_view_defaults([32, one]) == (pl.TileLayout.col_major, pl.TileLayout.none_box, 512)


@pytest.mark.parametrize(
    ("shape", "memory", "kwargs"),
    [
        ([16, 32], pl.Mem.Acc, {"fractal": 512}),
        ([16, 1], pl.Mem.Vec, {"blayout": pl.TileLayout.row_major}),
        ([16, 32], pl.Mem.Acc, {"slayout": pl.TileLayout.none_box}),
        ([16, 1], pl.Mem.Right, {"blayout": pl.TileLayout.row_major}),
        ([16, 32], pl.Mem.RightScale, {"fractal": 512}),
        ([16, 32], pl.Mem.Acc, {}),
    ],
)
def test_explicit_tile_view_defaults_match_parser(shape, memory, kwargs):
    # Explicit overrides equal to bare constructor defaults are still meaningful
    # when the annotation's memory space or shape implies a different layout.
    fields = ", ".join(
        f"{name}=pl.TileLayout.{value.name}" if isinstance(value, pl.TileLayout) else f"{name}={value}"
        for name, value in kwargs.items()
    )
    program = pl.parse(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.Opaque)
    def main(self, x: pl.Tile[{shape}, pl.FP32, pl.Mem.{memory.name}, pl.TileView({fields})]):
        pass
""")
    assert isinstance(program, ir.Program)
    func = program.get_function("main")
    assert func is not None
    annotation = pl.Tile[shape, pl.FP32, memory, pl.TileView(**kwargs)]
    converted = annotation_to_type(annotation)
    assert converted == func.params[0].type
    assert isinstance(converted, ir.TileType)
    view = converted.get_effective_tile_view()
    for field, expected in kwargs.items():
        assert getattr(view, field) == expected


def test_tuple_annotation_and_value_round_trip_preserves_producer():
    @pl.function
    def pair():
        _ = (pl.const(1, pl.INT32), pl.const(2.0, pl.FP32))

    annotation = pl.Tuple[pl.Scalar[pl.INT32], pl.Scalar[pl.FP32]]
    tuple_type = annotation_to_type(annotation)
    assert isinstance(tuple_type, ir.TupleType)
    assert annotation_to_return_types(annotation) == [tuple_type]
    assert annotation_to_return_types(tuple[pl.Scalar[pl.INT32], pl.Scalar[pl.FP32]]) == list(
        tuple_type.types
    )
    # The default parser produces the tuple; wrapping must preserve that exact
    # producer, including repeated wrapping. Projection/emission belongs to the
    # value-facade layer and is not performed by structural conversion.
    body = pair.body
    statements = body.stmts if isinstance(body, ir.SeqStmts) else [body]
    binding = next(stmt for stmt in statements if isinstance(stmt, ir.AssignStmt))
    expr = binding.value
    assert isinstance(expr, ir.MakeTuple)
    wrapped = wrap_expr(expr, tuple_type)
    assert to_expr(wrapped) is expr
    assert to_expr(wrap_expr(to_expr(wrapped), tuple_type)) is expr


def test_distributed_annotation_and_wrapping_preserve_subclass():
    annotation = pld.DistributedTensor[[16, 32], pl.FP32]
    distributed_type = annotation_to_type(annotation)
    assert isinstance(distributed_type, ir.DistributedTensorType)
    assert facade_class_for_type(distributed_type) is pld.DistributedTensor
    assert facade_class_for_type(annotation_to_type(pl.Tensor[[16, 32], pl.FP32])) is pl.Tensor

    @pl.function(type=pl.FunctionType.Opaque)
    def consumer(x: pld.DistributedTensor[[16, 32], pl.FP32]):
        return x

    # The normal parser produces the distributed parameter expression.
    expr = consumer.params[0]
    tensor = wrap_expr(expr, expr.type)
    assert isinstance(tensor, pld.DistributedTensor)
    assert type(wrap_output_like(tensor, expr)) is type(tensor)
    ctx = pld.system.get_comm_ctx(tensor)
    assert isinstance(wrap_expr(ctx.unwrap(), annotation_to_type(pld.CommCtx)), pld.CommCtx)


def test_prefetch_handles_round_trip_without_replacing_their_producers():
    @pl.function(type=pl.FunctionType.Opaque)
    def consumer(x: pl.Tensor[[16], pl.FP32]):
        return x

    # Prefetch requires a tensor variable; use the normal parser's parameter.
    tensor = pl.Tensor(expr=consumer.params[0])
    context = pl.prefetch.make_context()
    event = pl.prefetch.async_prefetch(tensor, context)
    session = pl.prefetch.session(context)

    # Operation routing and helper returns wrap already-built handle calls.
    # All three kinds must retain the producer used by the original operation.
    for handle, facade in (
        (context, pl.PrefetchAsyncContext),
        (event, pl.AsyncEvent),
        (session, pl.AsyncSession),
    ):
        expr = handle.unwrap()
        assert expr.type == annotation_to_type(facade)
        assert facade_class_for_type(expr.type) is facade
        wrapped = wrap_expr(expr, expr.type)
        assert type(wrapped) is facade
        assert to_expr(wrapped) is expr
        assert to_expr(wrap_expr(to_expr(wrapped), expr.type)) is expr


def test_direction_annotations_are_independent_and_readable_without_source():
    annotation = pl.Tensor[[16], pl.FP32]
    namespace: dict[str, object] = {"pl": pl, "annotation": annotation}
    exec("def kernel(x: pl.Out[annotation], y: pl.InOut[pl.Tensor], z: annotation): pass", namespace)
    kernel = namespace["kernel"]
    assert isinstance(kernel, types.FunctionType)
    assert param_directions(kernel) == {"x": ir.ParamDirection.Out, "y": ir.ParamDirection.InOut}
    assert not hasattr(annotation, "_param_direction")
    assert not hasattr(pl.Tensor, "_param_direction")
    hints = kernel.__annotations__
    assert annotation_to_type(hints["x"]) == annotation_to_type(annotation)
    assert annotation_to_return_slots(hints["y"]) == [hints["y"]]


@pytest.mark.parametrize(
    "facade",
    [pl.Ptr, pld.CommCtx, pl.PrefetchAsyncContext, pl.AsyncEvent, pl.AsyncSession],
)
@pytest.mark.parametrize("direction", [pl.Out, pl.InOut])
def test_directed_bare_annotations_preserve_type_and_parameter_direction(facade, direction):
    annotation = direction[facade]
    namespace = {"annotation": annotation}
    exec("def kernel(value: annotation): pass", namespace)
    kernel = namespace["kernel"]
    assert isinstance(kernel, types.FunctionType)
    expected_direction = getattr(ir.ParamDirection, direction.__name__)
    assert param_directions(kernel) == {"value": expected_direction}
    assert annotation_to_type(annotation) == annotation_to_type(facade)
    assert param_directions(kernel) == {"value": expected_direction}
    assert not hasattr(facade, "_param_direction")


def test_nested_directions_convert_the_underlying_bare_annotation():
    annotation = pl.InOut[pl.Out[pl.Ptr]]
    assert annotation_to_type(annotation) == ir.PtrType()
    assert getattr(annotation, "_param_direction") == "InOut"
    assert annotation_to_type(pl.Tuple[annotation, pl.Scalar[pl.INT32]]) == ir.TupleType(
        [ir.PtrType(), ir.ScalarType(pl.INT32)]
    )


def test_postponed_direction_annotations_use_closure_and_caller_namespaces():
    namespace: dict[str, object] = {"pl": pl}
    exec(
        """from __future__ import annotations
def make_kernel():
    width = 16
    direction = pl.Out

    class Kernel:
        def run(self, __output: pl.Out[pl.Tensor[[width], pl.FP32]],
                updated: "direction[pl.Tensor[[width], dtype]]"):
            return width, direction

    return Kernel.run

kernel = make_kernel()
""",
        namespace,
    )
    kernel = namespace["kernel"]
    assert isinstance(kernel, types.FunctionType)
    assert param_directions(kernel, localns={"direction": pl.InOut, "dtype": pl.FP32}) == {
        "__output": ir.ParamDirection.Out,
        "updated": ir.ParamDirection.InOut,
    }


def test_dynamic_dimensions_keep_object_identity_between_programs():
    first = pl.dynamic("conversion_dim")
    second = pl.dynamic("conversion_dim")
    first_type = annotation_to_type(pl.Tensor[[first, 16], pl.FP32])
    repeated_type = annotation_to_type(pl.Tensor[[first, 16], pl.FP32])
    second_type = annotation_to_type(pl.Tensor[[second, 16], pl.FP32])
    assert isinstance(first_type, ir.TensorType)
    assert isinstance(repeated_type, ir.TensorType)
    assert isinstance(second_type, ir.TensorType)
    assert first_type.shape[0] is repeated_type.shape[0]
    assert first_type.shape[0] is not second_type.shape[0]
    arithmetic = to_expr(first + 2)
    assert isinstance(arithmetic, ir.Add)
    assert arithmetic.left is first_type.shape[0]


def test_runtime_scalar_records_host_value_and_dtype_without_ir():
    with pytest.warns(DeprecationWarning, match="dispatch follows declarations"):
        marker = runtime(7)
    assert marker.value == 7
    assert marker.dtype == pl.INT32
    with pytest.raises(RuntimeError, match="annotation-only Scalar"):
        marker.unwrap()


def test_static_integer_queries_do_not_treat_booleans_as_dimensions():
    assert to_int(to_expr(from_int(7, pl.INDEX))) == 7
    assert as_int(7) == 7
    assert as_int(True) is None
    assert as_int(pl.dynamic("query_dim").unwrap()) is None
    with pytest.raises(TypeError, match="ConstInt or int"):
        to_int(True)


def test_result_type_descriptor_preserves_call_operands():
    tensor = pl.tensor.create([16], pl.FP32)
    original = tensor.unwrap()
    assert isinstance(original, ir.Call)
    result = apply_result_type(original, pl.Tensor[[16], pl.FP32])
    assert isinstance(result, ir.Call)
    assert result.op is original.op
    assert len(result.args) == len(original.args)
    assert all(left is right for left, right in zip(result.args, original.args, strict=True))
    assert result.type == annotation_to_type(pl.Tensor[[16], pl.FP32])


runtime_tuple: Any = pl.Tuple


def _value_call(expr: ir.Expr) -> ir.Call:
    assert isinstance(expr, ir.Call)
    return expr


def _value_projection(expr: ir.Expr) -> ir.TupleGetItemExpr:
    assert isinstance(expr, ir.TupleGetItemExpr)
    return expr


class BindingContext:
    def __init__(self, target: ir.Expr | None = None):
        self.target = target
        self.temps: list[ir.Expr] = []
        self.bindings: list[tuple[str, Any]] = []

    def let_temp(self, node: ir.Expr, hint: str) -> ir.Var:
        self.temps.append(node)
        return ir.Var(hint, node.type, ir.Span.unknown())

    def resolve_staged_local(self, expr: ir.Expr) -> tuple[Any, str]:
        return (self, "target") if expr is self.target else (None, "")

    def rt_bind(self, name: str, value: Any, *, via: Any) -> None:
        assert via is self
        self.bindings.append((name, value))


def test_tuple_construction_projection_and_shared_producer_binding():
    tensor = pl.tensor.create([8, 16], pl.FP32)
    scalar = from_int(3, pl.INT32)
    value = runtime_tuple(tensor, scalar)
    expr = value.unwrap()
    assert isinstance(expr, ir.MakeTuple)
    assert expr.elements[0] is tensor.unwrap()
    assert expr.elements[1] is scalar.unwrap()
    first, second = value
    assert isinstance(first, pl.Tensor)
    assert isinstance(second, pl.Scalar)
    context = BindingContext()
    first.__trace_bind__(context, "first")
    getattr(second, "__trace_bind__")(context, "second")
    value[0].__trace_bind__(context, "again")
    assert context.temps == [expr]
    assert _value_projection(first.unwrap()).tuple is _value_projection(second.unwrap()).tuple
    assert isinstance(_value_projection(first.unwrap()).tuple, ir.Var)


@pytest.mark.parametrize("nested_first", [True, False])
def test_nested_tuple_projections_share_outer_producer(nested_first):
    inner = runtime_tuple(from_int(1, pl.INT32), from_int(2, pl.INT32))
    outer = runtime_tuple(inner, from_int(3, pl.INT32))
    nested, sibling = outer
    first, second = nested[0], nested[1]
    context = BindingContext()
    order = (first, sibling, second) if nested_first else (sibling, first, second)
    for value in order:
        value.__trace_bind__(context, "value")
    producer, projection = context.temps
    assert producer is outer.unwrap()
    assert _value_projection(projection).tuple is _value_projection(sibling.unwrap()).tuple
    assert _value_projection(first.unwrap()).tuple is _value_projection(second.unwrap()).tuple


def test_replaced_nested_tuple_detaches_pending_projections():
    inner = runtime_tuple(from_int(1, pl.INT32), from_int(2, pl.INT32))
    nested = runtime_tuple(inner, from_int(3, pl.INT32))[0]
    first, second = nested
    replacement = runtime_tuple(from_int(4, pl.INT32), from_int(5, pl.INT32)).unwrap()
    nested.__trace_replace_expr__(replacement)
    context = BindingContext()
    first.__trace_bind__(context, "first")
    second.__trace_bind__(context, "second")
    assert not hasattr(nested, "__trace_bind__")
    assert context.temps == [replacement]


def test_bound_tuple_projects_without_reemitting_and_replacement_resets_state():
    value = runtime_tuple(from_int(1, pl.INT32), from_int(2, pl.INT32))
    variable = ir.Var("pair", value.type, ir.Span.unknown())
    bound: Any = wrap_expr(variable, variable.type)
    assert not hasattr(bound[0], "__trace_bind__")
    assert bound[0].unwrap().tuple is variable
    context = BindingContext()
    value[0].__trace_bind__(context, "first")
    replacement = runtime_tuple(from_int(3, pl.INT32), from_int(4, pl.INT32)).unwrap()
    value.__trace_replace_expr__(replacement)
    value[1].__trace_bind__(context, "second")
    assert context.temps == [context.temps[0], replacement]
    assert len(context.temps) == 2


def test_tuple_annotations_remain_structural():
    annotation = runtime_tuple[pl.Tensor[[8, 16], pl.FP32], pl.Scalar[pl.INT32]]
    expected = ir.TupleType(
        [
            annotation_to_type(pl.Tensor[[8, 16], pl.FP32]),
            ir.ScalarType(pl.INT32),
        ]
    )
    assert annotation_to_type(annotation) == expected
    assert annotation_to_type(runtime_tuple(pl.Tensor[[8, 16], pl.FP32], pl.Scalar[pl.INT32])) == expected
    assert annotation_to_type(runtime_tuple(pl.Scalar[pl.INT32], pl.Scalar[pl.FP32])) == ir.TupleType(
        [ir.ScalarType(pl.INT32), ir.ScalarType(pl.FP32)]
    )
    assert annotation_to_type(runtime_tuple(pl.Ptr, pl.Scalar[pl.INT32])) == annotation_to_type(
        runtime_tuple[pl.Ptr, pl.Scalar[pl.INT32]]
    )
    assert annotation_to_type(pl.Tuple([pl.Tensor[[8, 16], pl.FP32], pl.Scalar[pl.INT32]])) == expected
    with pytest.raises(RuntimeError, match="annotation-only"):
        annotation.unwrap()


def test_tensor_shape_and_subscript_contract():
    tensor = pl.tensor.create([8, 16], pl.FP32)
    assert tensor.shape == (8, 16)
    assert getattr(pl.Tensor, "shape", None) is None
    assert isinstance(tensor[2, 3], pl.Scalar)
    assert _value_call(tensor[2, 3].unwrap()).op.name == ir.get_op("tensor.read").name
    row = tensor[2]
    assert isinstance(row, pl.Tensor)
    assert row.shape == (16,)
    assert tensor[1:4, :].shape == (3, 16)
    with pytest.raises(TypeError, match="slice step"):
        tensor[::2]
    with pytest.raises(TypeError, match="indices"):
        tensor[0, 0, 0]


def test_dynamic_shape_read_and_bind_dynamic_guard():
    extent = pl.dynamic("value_extent")
    tensor_type = annotation_to_type(pl.Tensor[[extent, 16], pl.FP32])
    tensor = pl.Tensor(expr=ir.Var("tensor", tensor_type, ir.Span.unknown()))
    assert tensor.shape[0].unwrap().op.name == ir.get_op("tensor.dim").name
    assert tensor.shape[1] == 16
    tensor.bind_dynamic(0, extent)
    with pytest.raises(NotImplementedError, match="static"):
        tensor.bind_dynamic(1, extent)


@pytest.mark.parametrize(
    ("compare", "kind"), [(operator.lt, 2), (operator.le, 3), (operator.gt, 4), (operator.ge, 5)]
)
def test_tensor_ordering_uses_existing_comparison_ops(compare, kind):
    tensor = pl.tensor.create([8, 16], pl.FP32)
    result = compare(tensor, 2.0)
    assert isinstance(result, pl.Tensor)
    assert _value_call(result.unwrap()).op.name == ir.get_op("tensor.cmp").name
    assert _value_call(result.unwrap()).kwargs["cmp_type"] == kind


def test_tile_slice_preserves_allocation_and_intersects_valid_shape():
    tile_type = annotation_to_type(pl.Tile[[8, 16], pl.FP32, pl.Mem.Vec, pl.TileView(valid_shape=[6, 10])])
    tile = pl.Tile(expr=ir.Var("tile", tile_type, ir.Span.unknown()))
    sliced = tile[2:8, 3:16].unwrap()
    sliced_type = cast(ir.TileType, sliced.type)
    assert isinstance(sliced_type, ir.TileType)
    assert sliced_type.tile_view is not None
    assert [to_int(extent) for extent in sliced_type.shape] == [6, 13]
    assert [to_int(extent) for extent in sliced_type.tile_view.valid_shape] == [4, 7]
    assert isinstance(tile[1, 2], pl.Scalar)
    with pytest.warns(UserWarning, match="auto-promoting"):
        row = tile[1]
    assert isinstance(row, pl.Tile)
    row_type = row.unwrap().type
    assert isinstance(row_type, ir.TileType)
    assert [to_int(extent) for extent in row_type.shape] == [1, 16]
    with pytest.raises(TypeError, match="dynamic lower bounds"):
        tile[pl.Scalar(expr=ir.Var("index", ir.ScalarType(pl.INDEX), ir.Span.unknown())) :]

    uint_stop = pl.Scalar(expr=ir.Var("uint_stop", ir.ScalarType(pl.UINT64), ir.Span.unknown()))
    uint_view = cast(ir.TileType, tile[4:uint_stop, :].unwrap().type).tile_view
    assert uint_view is not None
    # The lower-bound clamp is cast to INDEX before subtraction, preventing
    # UINT64 underflow when the dynamic stop is below the slice start.
    assert "pl.cast" in str(uint_view.valid_shape[0])


@pytest.mark.parametrize("kind", ["Tensor", "Tile"])
def test_shaped_writes_rebind_through_frame_and_reject_unsupported_windows(kind):
    facade: Any = pl.Tensor if kind == "Tensor" else pl.Tile
    target_type = annotation_to_type(facade[[8, 16], pl.FP32])
    source_type = annotation_to_type(facade[[2, 16], pl.FP32])
    target = facade(expr=ir.Var("target", target_type, ir.Span.unknown()))
    source = facade(expr=ir.Var("source", source_type, ir.Span.unknown()))
    with pytest.raises(TypeError, match="traced kernel"):
        target[1:3] = source
    context = BindingContext(target.unwrap())
    token = set_active_frame(cast("PtoFrame", context))
    try:
        target[1:3] = source
        assert len(context.bindings) == 1
        assert context.bindings[0][0] == "target"
        assert context.bindings[0][1].unwrap().op.name == ir.get_op(f"{kind.lower()}.assemble").name
        with pytest.raises(TypeError, match="slice step"):
            target[::2] = source
        with pytest.raises(TypeError, match="scalar indices"):
            target[1] = source
        with pytest.raises(TypeError, match="shape mismatch"):
            target[1:4] = source
        assert len(context.bindings) == 1
    finally:
        reset_active_frame(token)
    assert active_frame() is None


def test_array_host_update_and_traced_rebind():
    array = pl.array.create(4, pl.INT32)
    array[0] = 7
    assert _value_call(array.unwrap()).op.name == ir.get_op("array.update_element").name
    assert isinstance(array[0], pl.Scalar)
    original = array.unwrap()
    context = BindingContext(original)
    token = set_active_frame(cast("PtoFrame", context))
    try:
        array[1] = 9
        assert array.unwrap() is original
        assert len(context.bindings) == 1
        with pytest.raises(TypeError, match="scalar index"):
            array[:] = 1
    finally:
        reset_active_frame(token)


def test_ambient_nested_context_restores_parent_on_exception():
    outer = BindingContext()
    outer_token = set_active_frame(cast("PtoFrame", outer))
    try:
        inner_token = set_active_frame(cast("PtoFrame", BindingContext()))
        try:
            assert active_frame() is not outer
        finally:
            reset_active_frame(inner_token)
        assert active_frame() is outer
    finally:
        reset_active_frame(outer_token)
    assert active_frame() is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
