# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for ConvertTensorToTileOps pass."""

from collections.abc import Callable

import pypto
import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import DataType, InternalError, backend, ir, passes
from pypto.backend import BackendType
from pypto.ir import IRBuilder
from pypto.ir.op import tensor as tensor_ops
from pypto.ir.op import tile as tile_ops
from pypto.language.parser.text_parser import parse
from pypto.pypto_core.ir import MemorySpace, PadValue

# ---------------------------------------------------------------------------
# Programmatic IRBuilder factories for parametrized tests.
#
# Most tests in this module follow the same skeleton: an InCore function with
# one or more tensor inputs, a single-op (or chain) body, and an orchestrator
# `main` that calls the InCore function. After the pass, the InCore body
# becomes `tile.load -> tile.<op> -> tile.store` and gains an `Out` parameter,
# and the orchestrator allocates the matching tensor via ``tensor.create``.
#
# The factories below mirror that skeleton so families of similar tests can
# share one parametrized body.
# ---------------------------------------------------------------------------

# Runtime valid-row extents for the dynamic row-broadcast div tests: `lhs` and a
# covering `rhs` share one symbol, while `_UNRELATED_ROWS` names an extent the
# pass cannot prove covers the dividend.
_SHARED_ROWS = pl.dynamic("shared_rows")
_UNRELATED_ROWS = pl.dynamic("unrelated_rows")

InSpec = tuple[str, list[int], DataType]  # (param name, shape, dtype)
ExtraSpec = tuple[str, ir.Type]  # (param name, ir type) — non-tensor (e.g. Scalar) extra params
TensorBody = Callable[..., ir.Expr]  # (ib, in_vars[, extras]) -> final tensor var
TileBody = Callable[..., ir.Expr]  # (ib, tile_vars[, extras]) -> final tile var


def _zeros(rank: int) -> list[int | ir.Expr]:
    return [0] * rank


def _build_orch(
    ib: IRBuilder,
    incore_gvar: ir.GlobalVar,
    in_specs: list[InSpec],
    out_shape: list[int],
    out_dtype: DataType,
    *,
    extra_specs: list[ExtraSpec] | None = None,
) -> ir.Function:
    """Forward the input tensors and caller-owned output to the InCore function."""
    in_types = [ir.TensorType(s, d) for _, s, d in in_specs]
    out_type = ir.TensorType(out_shape, out_dtype)
    extra_specs = extra_specs or []
    with ib.function("main") as f:
        params = [f.param(name, t) for (name, _, _), t in zip(in_specs, in_types, strict=False)]
        extras = [f.param(name, t) for name, t in extra_specs]
        f.return_type(out_type)
        out_var = f.param("out", out_type, direction=ir.ParamDirection.Out)
        call_args = [*params, *extras, out_var]
        y = ib.let("y", ir.Call(incore_gvar, call_args, ir.Span.unknown()))
        ib.return_stmt(y)
    return f.get_result()


def _make_before(
    *,
    in_specs: list[InSpec],
    out_shape: list[int],
    out_dtype: DataType,
    body: TensorBody,
    incore_name: str = "main_incore_0",
    extra_specs: list[ExtraSpec] | None = None,
) -> ir.Program:
    """Build the *Before* program with InCore body driven by ``body(ib, in_vars[, extras])``."""
    ib = IRBuilder()
    out_type = ir.TensorType(out_shape, out_dtype)
    in_types = [ir.TensorType(s, d) for _, s, d in in_specs]
    extra_specs = extra_specs or []
    with ib.program("main") as prog:
        incore_gvar = prog.declare_function(incore_name)
        prog.declare_function("main")
        with ib.function(incore_name, type=ir.FunctionType.InCore) as f:
            params = [f.param(name, t) for (name, _, _), t in zip(in_specs, in_types, strict=False)]
            extras = [f.param(name, t) for name, t in extra_specs]
            f.return_type(out_type)
            out_var = f.param("out_0", out_type, direction=ir.ParamDirection.Out)
            result = body(ib, list(params), extras) if extras else body(ib, list(params))
            stored = ib.let("out_0_store", tensor_ops.assemble(out_var, result, _zeros(len(out_shape))))
            ib.return_stmt(stored)
        prog.add_function(f.get_result())
        prog.add_function(
            _build_orch(
                ib,
                incore_gvar,
                in_specs,
                out_shape,
                out_dtype,
                extra_specs=extra_specs,
            )
        )
    return prog.get_result()


def _make_expected(
    *,
    in_specs: list[InSpec],
    out_shape: list[int],
    out_dtype: DataType,
    body: TileBody,
    incore_name: str = "main_incore_0",
    load_shapes: list[list[int] | None] | None = None,
    load_names: list[str | None] | None = None,
    preload: bool = True,
    extra_specs: list[ExtraSpec] | None = None,
) -> ir.Program:
    """Build the *Expected* program: pre-load every input, run ``body``, then store.

    ``load_shapes`` lets a test override the default (full-spec) load shape per
    input, which is useful when the pass lowers the first ``tensor.slice`` of a
    chain to ``tile.load`` with the slice's shape rather than the parameter's.
    ``load_names`` overrides the loaded tile variable's stem (defaults to the
    in-spec name) for the same reason.
    """
    ib = IRBuilder()
    out_type = ir.TensorType(out_shape, out_dtype)
    in_types = [ir.TensorType(s, d) for _, s, d in in_specs]
    extra_specs = extra_specs or []
    with ib.program("main") as prog:
        incore_gvar = prog.declare_function(incore_name)
        prog.declare_function("main")
        with ib.function(incore_name, type=ir.FunctionType.InCore) as f:
            in_params = [f.param(name, t) for (name, _, _), t in zip(in_specs, in_types, strict=False)]
            extras = [f.param(name, t) for name, t in extra_specs]
            out_param = f.param("out_0", out_type, direction=ir.ParamDirection.Out)
            f.return_type(out_type)
            if preload:
                tile_vars: list[ir.Expr] = []
                for i, ((name, shape, _), p) in enumerate(zip(in_specs, in_params, strict=False)):
                    override = None if load_shapes is None else load_shapes[i]
                    load_shape = list(shape if override is None else override)
                    name_override = None if load_names is None else load_names[i]
                    stem = name if name_override is None else name_override
                    # A shape override means this load replaced a `tensor.slice`,
                    # so the converter built it from the consumer's declared
                    # InputSpaceReq and named the space. A plain entry load has
                    # no such requirement: the converter leaves it unset and
                    # InferTileMemorySpace places it.
                    load_space = None if override is None else MemorySpace.Vec
                    tile_vars.append(
                        ib.let(
                            f"{stem}_tile",
                            tile_ops.load(
                                p,
                                _zeros(len(load_shape)),
                                load_shape,
                                target_memory=load_space,
                            ),
                        )
                    )
            else:
                tile_vars = list(in_params)
            final_tile = body(ib, tile_vars, extras) if extras else body(ib, tile_vars)
            store = ib.let("out_0_store", tile_ops.store(final_tile, _zeros(len(out_shape)), out_param))
            ib.return_stmt(store)
        prog.add_function(f.get_result())
        prog.add_function(
            _build_orch(
                ib,
                incore_gvar,
                in_specs,
                out_shape,
                out_dtype,
                extra_specs=extra_specs,
            )
        )
    return prog.get_result()


def _make_pair(
    *,
    in_specs: list[InSpec],
    out_shape: list[int],
    out_dtype: DataType,
    tensor_op: Callable[[list[ir.Expr]], ir.Call],
    tile_op: Callable[[list[ir.Expr]], ir.Call],
) -> tuple[ir.Program, ir.Program]:
    """Build (Before, Expected) for the canonical ``tensor.OP -> load + tile.OP + store`` pattern."""
    before = _make_before(
        in_specs=in_specs,
        out_shape=out_shape,
        out_dtype=out_dtype,
        body=lambda ib, ins: ib.let("y", tensor_op(ins)),
    )
    expected = _make_expected(
        in_specs=in_specs,
        out_shape=out_shape,
        out_dtype=out_dtype,
        body=lambda ib, tiles: ib.let("y_tile", tile_op(tiles)),
    )
    return before, expected


_MAT_BRIDGE_ATTR = "__compiler_tensor_to_tile_mat_bridge"


class _StampExpectedMatBridgeLoads(ir.IRMutator):
    """Mirror ConvertTensorToTileOps' private provenance in expected IR.

    The marker is intentionally absent from the public tile-load builder.  It
    is compiler evidence consumed by InferTileMemorySpace, so expected programs
    in this conversion-specific suite attach it only to Mat bridge loads.
    """

    def visit_call(self, op: ir.Call) -> ir.Expr:
        expr = super().visit_call(op)
        call = expr if isinstance(expr, ir.Call) else op
        if (
            call.op.name == ir.get_op("tile.load").name
            and isinstance(call.type, ir.TileType)
            and call.type.memory_space == MemorySpace.Mat
        ):
            attrs = dict(call.attrs)
            attrs[_MAT_BRIDGE_ATTR] = True
            return ir.Call(call.op, list(call.args), dict(call.kwargs), attrs, call.type, call.span)
        return expr


def _assert_convert_output_equal(after: ir.Program, expected: ir.Program) -> None:
    """Compare converted IR after stamping expected compiler Mat bridges."""
    ir.assert_structural_equal(after, _StampExpectedMatBridgeLoads().visit_program(expected))


def _assert_convert_equal(before: ir.Program, expected: ir.Program) -> None:
    """Run ConvertTensorToTileOps on ``before`` and assert the result matches ``expected``."""
    _assert_convert_output_equal(passes.convert_tensor_to_tile_ops()(before), expected)


def test_fp4_decode_add_uses_logical_width_without_mx_staging():
    specs = [("src", [64, 16], DataType.FP4E2M1X2), ("bias", [64, 32], DataType.BF16)]
    shape = [64, 32]

    def tensor_body(ib, inputs):
        decoded = ib.let("decoded", tensor_ops.cast(inputs[0], DataType.BF16))
        return ib.let("result", tensor_ops.add(decoded, inputs[1]))

    def tile_body(ib, inputs):
        decoded = ib.let("decoded", tile_ops.cast(inputs[0], DataType.BF16))
        return ib.let("result", tile_ops.add(decoded, inputs[1]))

    before = _make_before(in_specs=specs, out_shape=shape, out_dtype=DataType.BF16, body=tensor_body)
    expected = _make_expected(
        in_specs=specs, out_shape=shape, out_dtype=DataType.BF16, body=tile_body, load_shapes=[[64, 16], None]
    )
    _assert_convert_equal(before, expected)


def test_fp8_identity_reshape_preserves_narrowed_valid_rows():
    shape = [64, 32]
    valid = [32, 32]
    dtype = DataType.FP8E4M3FN
    specs = [("src", shape, DataType.FP16)]

    def tensor_body(ib, inputs):
        value = ib.let("value", tensor_ops.cast(inputs[0], dtype))
        return ib.let("result", tensor_ops.reshape(value, [64, 32], valid_shape=[32, 32]))

    def tile_body(ib, inputs):
        value = ib.let("value", tile_ops.cast(inputs[0], dtype))
        return ib.let("result", tile_ops.slice(value, shape, [0, 0], valid))

    before = _make_before(in_specs=specs, out_shape=shape, out_dtype=dtype, body=tensor_body)
    expected = _make_expected(in_specs=specs, out_shape=shape, out_dtype=dtype, body=tile_body)
    _assert_convert_equal(before, expected)


class _FirstCallFinder(ir.IRVisitor):
    """Record the first ``Call`` whose callee ``Op`` has the given name.

    Matches both function-typed calls (``Call.op`` is a ``GlobalVar`` whose
    ``name`` equals the function name) and op-typed calls (``Call.op`` is a
    built-in ``Op``, e.g. ``"tensor.create"``).
    """

    def __init__(self, op_name: str) -> None:
        super().__init__()
        self.op_name = op_name
        self.found: ir.Call | None = None

    def visit_call(self, op: ir.Call) -> None:
        if self.found is None and op.op.name == self.op_name:
            self.found = op
        super().visit_call(op)


def _find_first_call_to(func: ir.Function, op_name: str) -> ir.Call | None:
    """Return the first Call in ``func.body`` whose callee ``Op`` has name
    ``op_name``. Used by wrapper-propagation tests to inspect per-call arg
    counts after the pass rewrites them."""
    finder = _FirstCallFinder(op_name)
    finder.visit_stmt(func.body)
    return finder.found


class _AllCallsFinder(ir.IRVisitor):
    """Collect all ``Call`` nodes whose callee has the requested name."""

    def __init__(self, op_name: str) -> None:
        super().__init__()
        self.op_name = ir.get_op(op_name).name
        self.found: list[ir.Call] = []

    def visit_call(self, op: ir.Call) -> None:
        if op.op.name == self.op_name:
            self.found.append(op)
        super().visit_call(op)


def _find_calls_to(func: ir.Function, op_name: str) -> list[ir.Call]:
    finder = _AllCallsFinder(op_name)
    finder.visit_stmt(func.body)
    return finder.found


def _tuple_int_values(expr: ir.Expr) -> list[int]:
    """Return the static integer elements of a tuple expression."""
    assert isinstance(expr, ir.MakeTuple)
    values: list[int] = []
    for element in expr.elements:
        assert isinstance(element, ir.ConstInt)
        values.append(element.value)
    return values


def _as_tile_type(op_type: ir.Type) -> ir.TileType:
    """Narrow an operand / result type to ``TileType``.

    ``Call.type`` is statically ``Type``; after the conversion pass every tile-op
    operand is a tile, and the assert is itself part of what the caller checks.
    """
    assert isinstance(op_type, ir.TileType), f"expected a TileType, got {type(op_type).__name__}"
    return op_type


def _static_extents(shaped: ir.ShapedType) -> list[int]:
    """Return a shaped type's static extents."""
    values: list[int] = []
    for dim in shaped.shape:
        assert isinstance(dim, ir.ConstInt), f"expected a static extent, got {dim}"
        values.append(dim.value)
    return values


# A5 MX takes FP8E4M3FN or FP8E5M2 on each side independently, so the bridge must
# carry four distinct pairs through without making the two sides agree.
_MX_FP8_PAIRS = [
    pytest.param(DataType.FP8E4M3FN, DataType.FP8E4M3FN, id="e4m3-x-e4m3"),
    pytest.param(DataType.FP8E5M2, DataType.FP8E5M2, id="e5m2-x-e5m2"),
    pytest.param(DataType.FP8E4M3FN, DataType.FP8E5M2, id="e4m3-x-e5m2"),
    pytest.param(DataType.FP8E5M2, DataType.FP8E4M3FN, id="e5m2-x-e4m3"),
]


class _CallCounter(ir.IRVisitor):
    """Count Calls whose callee ``Op`` name appears in ``op_names``."""

    def __init__(self, op_names: set[str]) -> None:
        super().__init__()
        self.op_names = op_names
        self.counts: dict[str, int] = {n: 0 for n in op_names}

    def visit_call(self, op: ir.Call) -> None:
        if op.op.name in self.op_names:
            self.counts[op.op.name] += 1
        super().visit_call(op)


def _count_calls(func: ir.Function, op_names: set[str]) -> dict[str, int]:
    counter = _CallCounter(op_names)
    counter.visit_stmt(func.body)
    return counter.counts


def _require_function(program: ir.Program, name: str) -> ir.Function:
    """Return ``program``'s function ``name``, asserting it exists (narrows the
    ``Function | None`` from ``get_function`` to a non-optional ``Function``)."""
    func = program.get_function(name)
    assert func is not None, f"function '{name}' not found in program"
    return func


# ---------------------------------------------------------------------------
# Op family parametrization tables.
# ---------------------------------------------------------------------------

# Unary ops on a 1D 64-element FP32 tensor: tensor.OP(x) -> tile.OP(x_tile).
_UNARY_1D_OPS = [
    ("exp", tensor_ops.exp, tile_ops.exp),
    ("neg", tensor_ops.neg, tile_ops.neg),
    ("recip", tensor_ops.recip, tile_ops.recip),
    ("sqrt", tensor_ops.sqrt, tile_ops.sqrt),
    ("abs", tensor_ops.abs, tile_ops.abs),
    ("sin", tensor_ops.sin, tile_ops.sin),
    ("cos", tensor_ops.cos, tile_ops.cos),
]

# Bitwise / shift ops that map 1:1 (issue #2216). xor/xors are excluded: they need
# a synthesized scratch operand and are covered separately below.
_BITWISE_1_1_BINARY_OPS = [
    ("and_", tensor_ops.and_, tile_ops.and_),
    ("or_", tensor_ops.or_, tile_ops.or_),
    ("shl", tensor_ops.shl, tile_ops.shl),
    ("shr", tensor_ops.shr, tile_ops.shr),
]

_BITWISE_1_1_SCALAR_OPS = [
    ("ands", tensor_ops.ands, tile_ops.ands),
    ("ors", tensor_ops.ors, tile_ops.ors),
    ("shls", tensor_ops.shls, tile_ops.shls),
    ("shrs", tensor_ops.shrs, tile_ops.shrs),
]

# The tensor-tensor entry points auto-dispatch a scalar rhs to the same tile `*s` op.
_BITWISE_SCALAR_DISPATCH_OPS = [
    ("and_", tensor_ops.and_, tile_ops.ands),
    ("or_", tensor_ops.or_, tile_ops.ors),
    ("shl", tensor_ops.shl, tile_ops.shls),
    ("shr", tensor_ops.shr, tile_ops.shrs),
]

# 2D row/col-expand-style binary ops with a vector side input.
_ROW_EXPAND_OPS = [
    ("row_expand_mul", tensor_ops.row_expand_mul, tile_ops.row_expand_mul),
    ("row_expand_div", tensor_ops.row_expand_div, tile_ops.row_expand_div),
    ("row_expand_add", tensor_ops.row_expand_add, tile_ops.row_expand_add),
    ("row_expand_sub", tensor_ops.row_expand_sub, tile_ops.row_expand_sub),
    ("row_expand_max", tensor_ops.row_expand_max, tile_ops.row_expand_max),
    ("row_expand_min", tensor_ops.row_expand_min, tile_ops.row_expand_min),
    ("row_expand_expdif", tensor_ops.row_expand_expdif, tile_ops.row_expand_expdif),
    ("row_expand", tensor_ops.row_expand, tile_ops.row_expand),
]
_COL_EXPAND_OPS = [
    ("col_expand_mul", tensor_ops.col_expand_mul, tile_ops.col_expand_mul),
    ("col_expand_div", tensor_ops.col_expand_div, tile_ops.col_expand_div),
    ("col_expand_sub", tensor_ops.col_expand_sub, tile_ops.col_expand_sub),
    ("col_expand_add", tensor_ops.col_expand_add, tile_ops.col_expand_add),
    ("col_expand_max", tensor_ops.col_expand_max, tile_ops.col_expand_max),
    ("col_expand_min", tensor_ops.col_expand_min, tile_ops.col_expand_min),
    ("col_expand_expdif", tensor_ops.col_expand_expdif, tile_ops.col_expand_expdif),
    ("col_expand", tensor_ops.col_expand, tile_ops.col_expand),
]


# Only the multiply expression varies across the five expected programs.
@pl.inline
def _col_mul_rhs(x, y):
    return pl.tile.col_expand_mul(x, y)


@pl.inline
def _col_mul_lhs(x, y):
    return pl.tile.col_expand_mul(y, x)


@pl.inline
def _row_mul_rhs(x, y):
    return pl.tile.row_expand_mul(x, y)


@pl.inline
def _row_mul_lhs(x, y):
    return pl.tile.row_expand_mul(y, x)


@pl.inline
def _equal_shape_mul(x, y):
    return pl.tile.mul(x, y)


class TestConvertTensorToTileOps:
    """Test ConvertTensorToTileOps pass."""

    @pytest.mark.parametrize(
        ("rhs_kind", "tensor_factory", "tile_factory"),
        [
            ("same_input", lambda ins: tensor_ops.add(ins[0], ins[0]), lambda ts: tile_ops.add(ts[0], ts[0])),
            ("two_inputs", lambda ins: tensor_ops.add(ins[0], ins[1]), lambda ts: tile_ops.add(ts[0], ts[1])),
            ("scalar", lambda ins: tensor_ops.adds(ins[0], 1.0), lambda ts: tile_ops.adds(ts[0], 1.0)),
        ],
    )
    def test_elementwise_add_1d(self, rhs_kind, tensor_factory, tile_factory):
        """tensor.add(x, x|y|scalar) -> tile.load(s) + tile.add/adds + tile.store on 1D FP32."""
        in_specs: list[InSpec] = [("x", [64], DataType.FP32)]
        if rhs_kind == "two_inputs":
            in_specs.append(("y", [64], DataType.FP32))
        before, expected = _make_pair(
            in_specs=in_specs,
            out_shape=[64],
            out_dtype=DataType.FP32,
            tensor_op=tensor_factory,
            tile_op=tile_factory,
        )
        _assert_convert_equal(before, expected)

    @pytest.mark.parametrize(
        ("rhs_kind", "tensor_factory", "tile_factory"),
        [
            (
                "two_inputs_max",
                lambda ins: tensor_ops.maximum(ins[0], ins[1]),
                lambda ts: tile_ops.maximum(ts[0], ts[1]),
            ),
            (
                "scalar_max",
                lambda ins: tensor_ops.maximum(ins[0], 1.0),
                lambda ts: tile_ops.maximums(ts[0], 1.0),
            ),
            (
                "two_inputs_min",
                lambda ins: tensor_ops.minimum(ins[0], ins[1]),
                lambda ts: tile_ops.minimum(ts[0], ts[1]),
            ),
            (
                "scalar_min",
                lambda ins: tensor_ops.minimum(ins[0], 1.0),
                lambda ts: tile_ops.minimums(ts[0], 1.0),
            ),
        ],
    )
    def test_maximum_minimum_dispatch(self, rhs_kind, tensor_factory, tile_factory):
        """tensor.maximum/minimum dispatches by rhs type to tile.{maximum,minimum}{,s}."""
        in_specs: list[InSpec] = [("x", [64], DataType.FP32)]
        if rhs_kind in ("two_inputs_max", "two_inputs_min"):
            in_specs.append(("y", [64], DataType.FP32))
        before, expected = _make_pair(
            in_specs=in_specs,
            out_shape=[64],
            out_dtype=DataType.FP32,
            tensor_op=tensor_factory,
            tile_op=tile_factory,
        )
        _assert_convert_equal(before, expected)

    @pytest.mark.parametrize(
        "op_name",
        ["part_add", "part_mul", "part_max", "part_min"],
    )
    def test_part_ops_dispatch(self, op_name):
        """tensor.part_* lowers 1:1 to tile.part_* (tensor-tensor only)."""
        tensor_op = getattr(tensor_ops, op_name)
        tile_op = getattr(tile_ops, op_name)
        before, expected = _make_pair(
            in_specs=[("x", [64], DataType.FP32), ("y", [64], DataType.FP32)],
            out_shape=[64],
            out_dtype=DataType.FP32,
            tensor_op=lambda ins: tensor_op(ins[0], ins[1]),
            tile_op=lambda ts: tile_op(ts[0], ts[1]),
        )
        _assert_convert_equal(before, expected)

    @pytest.mark.parametrize(
        ("rhs_kind", "tensor_factory", "tile_factory"),
        [
            (
                "two_inputs",
                lambda ins: tensor_ops.fmod(ins[0], ins[1]),
                lambda ts: tile_ops.fmod(ts[0], ts[1]),
            ),
            (
                "scalar_via_fmod",
                lambda ins: tensor_ops.fmod(ins[0], 1.0),
                lambda ts: tile_ops.fmods(ts[0], 1.0),
            ),
            (
                "scalar_explicit",
                lambda ins: tensor_ops.fmods(ins[0], 1.0),
                lambda ts: tile_ops.fmods(ts[0], 1.0),
            ),
        ],
    )
    def test_fmod_dispatch(self, rhs_kind, tensor_factory, tile_factory):
        """tensor.fmod/fmods lower 1:1 to tile.fmod/fmods (fmod auto-dispatches scalar rhs)."""
        in_specs: list[InSpec] = [("x", [64], DataType.FP32)]
        if rhs_kind == "two_inputs":
            in_specs.append(("y", [64], DataType.FP32))
        before, expected = _make_pair(
            in_specs=in_specs,
            out_shape=[64],
            out_dtype=DataType.FP32,
            tensor_op=tensor_factory,
            tile_op=tile_factory,
        )
        _assert_convert_equal(before, expected)

    @pytest.mark.parametrize(("op_name", "tensor_op", "tile_op"), _UNARY_1D_OPS)
    def test_unary_op_1d(self, op_name, tensor_op, tile_op):
        """tensor.<unary>(x) -> tile.<unary>(x_tile) on 1D FP32."""
        before, expected = _make_pair(
            in_specs=[("x", [64], DataType.FP32)],
            out_shape=[64],
            out_dtype=DataType.FP32,
            tensor_op=lambda ins, op=tensor_op: op(ins[0]),
            tile_op=lambda ts, op=tile_op: op(ts[0]),
        )
        _assert_convert_equal(before, expected)

    def test_chained_ops(self):
        """Sequential tensor ops -> correct substitution chain."""
        in_specs: list[InSpec] = [("x", [64], DataType.FP32)]

        def before_body(ib, ins):
            y = ib.let("y", tensor_ops.add(ins[0], ins[0]))
            return ib.let("z", tensor_ops.mul(y, y))

        def expected_body(ib, tiles):
            y = ib.let("y_tile", tile_ops.add(tiles[0], tiles[0]))
            return ib.let("z_tile", tile_ops.mul(y, y))

        before = _make_before(in_specs=in_specs, out_shape=[64], out_dtype=DataType.FP32, body=before_body)
        expected = _make_expected(
            in_specs=in_specs, out_shape=[64], out_dtype=DataType.FP32, body=expected_body
        )
        _assert_convert_equal(before, expected)

    def test_orchestration_unchanged(self):
        """Non-InCore functions pass through unchanged."""

        @pl.program
        class Before:
            @pl.function
            def helper(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                return pl.assemble(destination, y, [0])

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Before)

    def test_tensor_view_passes_through_incore(self):
        """``tensor.view`` remains a GM metadata op in an InCore function."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, x: pl.Tensor[[2, 16], pl.FP32]):
                _viewed = pl.tensor.view(x, [32])
                return  # noqa: PLR1711 - match the explicit IR terminator emitted by conversion

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Before)

    def test_tensor_slice_drop_dims_lowers_to_tile(self):
        """Rank reduction preserves source validity and emits a separate reshape.

        ``Expected`` pins that the dropped axis is folded into the ``tile.load``
        extent (``[1, 64]`` read, ``[1, 12]`` valid) and that the rank drop is a
        *separate* ``tile.reshape`` rather than a nested one.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[3, 64], pl.FP32, pl.TensorView(valid_shape=[3, 12], layout=pl.TensorLayout.ND)],
                ret0__out: pl.Out[
                    pl.Tensor[[64], pl.FP32, pl.TensorView(valid_shape=[12], layout=pl.TensorLayout.ND)]
                ],
            ) -> pl.Tensor[[64], pl.FP32, pl.TensorView(valid_shape=[12], layout=pl.TensorLayout.ND)]:
                sliced = pl.tensor.slice(x, [1, 64], [1, 0], drop_dims=[0])
                stored_output = pl.assemble(ret0__out, sliced, [0])
                return stored_output

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[3, 64], pl.FP32, pl.TensorView(valid_shape=[3, 12], layout=pl.TensorLayout.ND)],
                ret0__out: pl.Out[
                    pl.Tensor[[64], pl.FP32, pl.TensorView(valid_shape=[12], layout=pl.TensorLayout.ND)]
                ],
            ) -> pl.Tensor[[64], pl.FP32, pl.TensorView(valid_shape=[12], layout=pl.TensorLayout.ND)]:
                slice_load: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec, pl.TileView(valid_shape=[1, 12])] = (
                    pl.tile.load(x, [1, 0], [1, 64], [1, 12], target_memory=pl.Mem.Vec)
                )
                sliced__tile: pl.Tile[[64], pl.FP32, pl.Mem.Vec, pl.TileView(valid_shape=[12])] = (
                    pl.tile.reshape(slice_load, [64])
                )
                ret0__store = pl.tile.store(sliced__tile, [0], ret0__out)
                return ret0__store

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_tensor_view_rejects_input_converted_to_tile(self):
        """A GM view cannot consume a producer that pass 12 lowers to Tile."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, x: pl.Tensor[[4, 8], pl.FP32]) -> pl.Tensor[[32], pl.FP32]:
                sliced = pl.tensor.slice(x, [4, 8], [0, 0])
                viewed = pl.tensor.view(sliced, [32])
                return viewed

        with pytest.raises(ValueError, match="result of an op lowered to Tile"):
            passes.convert_tensor_to_tile_ops()(Before)

    def test_reinterpret_view_auto_shape_lowers_to_tile(self):
        """Packed ND tensor reinterpret lowers 1:1 and keeps auto-shape semantics."""
        before, expected = _make_pair(
            in_specs=[("x", [8, 16], DataType.FP32)],
            out_shape=[8, 32],
            out_dtype=DataType.INT16,
            tensor_op=lambda ins: tensor_ops.reinterpret_view(ins[0], DataType.INT16),
            tile_op=lambda tiles: tile_ops.reinterpret_view(tiles[0], DataType.INT16),
        )
        _assert_convert_equal(before, expected)

    def test_rank_one_reinterpret_view_lowers_to_tile(self):
        """Rank-one ND tensors remain valid when lowered to physical 1xN tiles."""
        before, expected = _make_pair(
            in_specs=[("x", [16], DataType.FP32)],
            out_shape=[32],
            out_dtype=DataType.INT16,
            tensor_op=lambda ins: tensor_ops.reinterpret_view(ins[0], DataType.INT16),
            tile_op=lambda tiles: tile_ops.reinterpret_view(tiles[0], DataType.INT16),
        )
        _assert_convert_equal(before, expected)

    def test_reinterpret_view_explicit_shape_lowers_to_tile(self):
        """An explicit byte-equivalent shape is preserved by tensor-to-tile lowering."""
        before, expected = _make_pair(
            in_specs=[("x", [2, 3], DataType.FP32)],
            out_shape=[3, 4],
            out_dtype=DataType.INT16,
            tensor_op=lambda ins: tensor_ops.reinterpret_view(ins[0], DataType.INT16, shape=[3, 4]),
            tile_op=lambda tiles: tile_ops.reinterpret_view(tiles[0], DataType.INT16, shape=[3, 4]),
        )
        _assert_convert_equal(before, expected)

    def test_reinterpret_view_rejects_dn_incore_lowering(self):
        """DN tensor reinterpret is rejected before conversion loses its contiguous axis."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[8, 16], pl.FP32, pl.TensorView(stride=[], layout=pl.TensorLayout.DN)],
            ) -> pl.Tensor[[8, 32], pl.INT16, pl.TensorView(stride=[], layout=pl.TensorLayout.DN)]:
                viewed = pl.tensor.reinterpret_view(x, pl.INT16)
                return viewed

        with pytest.raises(ValueError, match="only packed ND tensors"):
            passes.convert_tensor_to_tile_ops()(Before)

    def test_2d_tensor(self):
        """2D tensor -> correct offsets and shapes for load/store."""
        before, expected = _make_pair(
            in_specs=[("x", [32, 64], DataType.FP16)],
            out_shape=[32, 64],
            out_dtype=DataType.FP16,
            tensor_op=lambda ins: tensor_ops.add(ins[0], ins[0]),
            tile_op=lambda ts: tile_ops.add(ts[0], ts[0]),
        )
        _assert_convert_equal(before, expected)

    def test_transpose_emits_tile_transpose(self):
        """tensor.transpose lowers to a 3-arg tile.transpose(input, axis1, axis2).

        The pto.ttrans scratch is materialized later by FlattenTileNdTo2D, not here.
        """
        in_specs: list[InSpec] = [("x", [32, 64], DataType.FP16)]

        def expected_body(ib, tiles):
            return ib.let("y_tile", tile_ops.transpose(tiles[0], 0, 1))

        before = _make_before(
            in_specs=in_specs,
            out_shape=[64, 32],
            out_dtype=DataType.FP16,
            body=lambda ib, ins: ib.let("y", tensor_ops.transpose(ins[0], 0, 1)),
        )
        expected = _make_expected(
            in_specs=in_specs, out_shape=[64, 32], out_dtype=DataType.FP16, body=expected_body
        )
        _assert_convert_equal(before, expected)

    def test_put_emits_tile_create_plus_tile_put(self):
        """pld.tensor.put lowers to tile.create(stage) + pld.tile.put(dst, peer, src, stage).

        The staging tile is a Vec-space ``[rows, cols]`` flattening of the dst window
        (here [16, 64] flattens to itself) with the dst's FP16 dtype, threaded as the
        4th positional arg of ``pld.tile.put``; the ``atomic`` kwarg is forwarded
        unchanged. The InCore is void (no return), so no Out param is appended.

        The ``dst`` window param is upgraded from In to Out by
        ``UpgradeWrittenTensorParamDirections`` since the HCCL TPUT writes
        through it — without this, a downstream reader of the same window
        gets no RAW edge from the orchestration codegen (issue #1732).
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pld.DistributedTensor[[16, 64], pl.FP16],
                dst: pld.DistributedTensor[[16, 64], pl.FP16],
                peer: pl.Scalar[pl.INT32],
            ):
                pld.tensor.put(dst, peer=peer, src=src, atomic=pld.AtomicType.None_)

        # pld.tensor.put becomes a tile.create staging buffer (shape [16, 64] = flattened
        # [rows, cols] of the dst window, FP16, Vec space so InitMemRef/AllocateMemoryAddr
        # assign a real UB address) plus pld.tile.put(dst, peer, src, tput_stage, atomic=...).
        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pld.DistributedTensor[[16, 64], pl.FP16],
                dst: pl.Out[pld.DistributedTensor[[16, 64], pl.FP16]],
                peer: pl.Scalar[pl.INT32],
            ):
                tput_stage: pl.Tile[[16, 64], pl.FP16, pl.Mem.Vec] = pl.tile.create(
                    [16, 64], dtype=pl.FP16, target_memory=pl.Mem.Vec
                )
                pld.tile.put(dst, peer, src, tput_stage, atomic=pld.AtomicType.None_)
                # Void InCore body ends in an explicit return terminator: the pass
                # preserves the (parser-inserted) return from Before, so Expected must
                # carry it too. Relying on the parser's implicit-return here is
                # non-deterministic across runs and makes the test flaky.
                return  # noqa: PLR1711  (DSL return terminator, not a Python no-op)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_put_chunk_sizes_staging_tile_to_subtile(self):
        """``chunk_rows`` / ``chunk_cols`` size the VEC staging tile to a sub-tile
        of the flattened [rows, cols] transfer; pto-isa TPUT auto-chunks the rest,
        so the staging tile no longer has to hold the whole transfer."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pld.DistributedTensor[[16, 64], pl.FP16],
                dst: pld.DistributedTensor[[16, 64], pl.FP16],
                peer: pl.Scalar[pl.INT32],
            ):
                pld.tensor.put(
                    dst, peer=peer, src=src, atomic=pld.AtomicType.None_, chunk_rows=4, chunk_cols=32
                )

        # Stage is [4, 32] (capped from the full [16, 64]); pld.tile.put carries no
        # chunk attr — the stage tile shape encodes the chunk.
        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pld.DistributedTensor[[16, 64], pl.FP16],
                dst: pl.Out[pld.DistributedTensor[[16, 64], pl.FP16]],
                peer: pl.Scalar[pl.INT32],
            ):
                tput_stage: pl.Tile[[4, 32], pl.FP16, pl.Mem.Vec] = pl.tile.create(
                    [4, 32], dtype=pl.FP16, target_memory=pl.Mem.Vec
                )
                pld.tile.put(dst, peer, src, tput_stage, atomic=pld.AtomicType.None_)
                return  # noqa: PLR1711  (DSL return terminator, not a Python no-op)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_put_pipeline_emits_two_staging_tiles(self):
        """``pipeline=True`` lowers to *two* tile.create staging tiles (ping/pong)
        threaded into pld.tile.put so pto-isa TPUT double-buffers the chunked
        transfer. Both tiles carry the chunked [4, 32] shape."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pld.DistributedTensor[[16, 64], pl.FP16],
                dst: pld.DistributedTensor[[16, 64], pl.FP16],
                peer: pl.Scalar[pl.INT32],
            ):
                pld.tensor.put(
                    dst,
                    peer=peer,
                    src=src,
                    atomic=pld.AtomicType.None_,
                    chunk_rows=4,
                    chunk_cols=32,
                    pipeline=True,
                )

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pld.DistributedTensor[[16, 64], pl.FP16],
                dst: pl.Out[pld.DistributedTensor[[16, 64], pl.FP16]],
                peer: pl.Scalar[pl.INT32],
            ):
                tput_stage_ping: pl.Tile[[4, 32], pl.FP16, pl.Mem.Vec] = pl.tile.create(
                    [4, 32], dtype=pl.FP16, target_memory=pl.Mem.Vec
                )
                tput_stage_pong: pl.Tile[[4, 32], pl.FP16, pl.Mem.Vec] = pl.tile.create(
                    [4, 32], dtype=pl.FP16, target_memory=pl.Mem.Vec
                )
                pld.tile.put(dst, peer, src, tput_stage_ping, tput_stage_pong, atomic=pld.AtomicType.None_)
                return  # noqa: PLR1711  (DSL return terminator, not a Python no-op)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_get_emits_tile_create_plus_tile_get(self):
        """pld.tensor.get lowers to tile.create(stage) + pld.tile.get(dst, peer, src, stage).

        The ``dst`` window param is upgraded from In to Out by
        ``UpgradeWrittenTensorParamDirections`` since the HCCL TGET writes
        the pulled bytes into the local window slot — without this, a
        downstream reader of the same window gets no RAW edge from the
        orchestration codegen (issue #1732).
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pld.DistributedTensor[[16, 64], pl.FP16],
                dst: pld.DistributedTensor[[16, 64], pl.FP16],
                peer: pl.Scalar[pl.INT32],
            ):
                pld.tensor.get(dst, peer=peer, src=src)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pld.DistributedTensor[[16, 64], pl.FP16],
                dst: pl.Out[pld.DistributedTensor[[16, 64], pl.FP16]],
                peer: pl.Scalar[pl.INT32],
            ):
                tget_stage: pl.Tile[[16, 64], pl.FP16, pl.Mem.Vec] = pl.tile.create(
                    [16, 64], dtype=pl.FP16, target_memory=pl.Mem.Vec
                )
                pld.tile.get(dst, peer, src, tget_stage)
                return  # noqa: PLR1711  (DSL return terminator, not a Python no-op)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_put_async_lowers_to_tile_without_payload_staging(self):
        """The Tile op keeps both GM endpoints. Session scratch is bound in a later pass."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pld.DistributedTensor[[16, 64], pl.FP16],
                dst: pld.DistributedTensor[[16, 64], pl.FP16],
                peer: pl.Scalar[pl.INT32],
            ) -> pld.DistributedTensor[[16, 64], pl.FP16]:
                session = pld.system.make_session(pld.get_comm_ctx(dst))
                _out, event = pld.tensor.put_async(dst, peer, src, session)
                pld.system.defer_wait_event(event)
                return _out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pld.DistributedTensor[[16, 64], pl.FP16],
                dst: pl.InOut[pld.DistributedTensor[[16, 64], pl.FP16]],
                peer: pl.Scalar[pl.INT32],
            ) -> pld.DistributedTensor[[16, 64], pl.FP16]:
                session = pld.system.make_session(pld.get_comm_ctx(dst))
                pair = pl._dump.call(
                    "pld.tile.put_async",
                    [dst, peer, src, session],
                    pl.Tuple[pld.DistributedTensor[[16, 64], pl.FP16], pl.AsyncEvent],
                )
                _out = pair[0]
                event = pair[1]
                pld.system.defer_wait_event(event)
                return _out

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)
        kernel = After.get_function("kernel")
        assert kernel is not None
        assert _find_first_call_to(kernel, ir.get_op("tile.create").name) is None
        assert _find_first_call_to(kernel, ir.get_op("tile.load").name) is None
        call = _find_first_call_to(kernel, ir.get_op("pld.tile.put_async").name)
        assert call is not None
        assert len(call.args) == 4 and isinstance(call.args[3].type, ir.AsyncSessionType)
        assert isinstance(call.type, ir.TupleType)
        ir.assert_structural_equal(call.type.types[0], kernel.params[1].type)
        assert isinstance(call.type.types[1], ir.AsyncEventType)
        assert kernel.param_directions[1] == ir.ParamDirection.InOut
        assert kernel.param_directions[0] == ir.ParamDirection.In
        assert "pld.CommEngine.URMA" in str(After)

    def test_allreduce_upgrades_target_and_signal_to_inout(self):
        """``pld.tensor.allreduce(target, signal, op=...)`` upgrades both
        ``target`` and ``signal`` params from In to InOut.

        ConvertTensorToTileOps runs upstream of LowerCompositeOps (pass 13),
        so it sees ``pld.tensor.allreduce`` as a single composite Call before
        the ready-plus-per-chunk decomposition exists. Without the explicit
        ``has_read | has_write`` marking, the param-direction analysis
        would leave the window params as In and a downstream reader of
        the same window slot would miss the RAW edge (issue #1732), same
        failure mode as the put/get tests above.

        The Call itself is NOT lowered by this pass — ``pld.tensor.allreduce``
        is a composite op consumed by ``LowerCompositeOps`` later. Both
        writable windows are returned in parameter order.
        """
        SIZE = 16
        nr = 2

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                target: pld.DistributedTensor[[1, SIZE], pl.FP32],
                signal: pld.DistributedTensor[[nr, 1], pl.INT32],
            ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
                target = pld.tensor.allreduce(target, signal, op=pld.ReduceOp.Sum)
                return target

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                target: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
                signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
            ) -> tuple[pld.DistributedTensor[[1, SIZE], pl.FP32], pld.DistributedTensor[[nr, 1], pl.INT32]]:
                target = pld.tensor.allreduce(target, signal, op=pld.ReduceOp.Sum)
                return target, signal

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_tensor_remote_store_of_computed_value_lowers_1to1(self):
        """pld.tensor.remote_store(computed) lowers 1:1 to pld.tile.remote_store.

        The computed value's producer already lowered to a tile earlier in this
        pass, so the tile flows straight into the push — no staging tile, no GM
        round-trip (issue #2349).
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 64], pl.FP16],
                dst: pld.DistributedTensor[[16, 64], pl.FP16],
                peer: pl.Scalar[pl.INT32],
            ):
                scaled = pl.tensor.add(x, x)
                pld.tensor.remote_store(scaled, dst, peer, [0, 0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 64], pl.FP16],
                dst: pl.Out[pld.DistributedTensor[[16, 64], pl.FP16]],
                peer: pl.Scalar[pl.INT32],
            ):
                x_vec: pl.Tile[[16, 64], pl.FP16] = pl.tile.load(x, [0, 0], [16, 64], [16, 64])
                scaled = pl.tile.add(x_vec, x_vec)
                pld.tile.remote_store(scaled, dst, peer, [0, 0])
                return  # noqa: PLR1711  (DSL return terminator, not a Python no-op)

        After = passes.convert_tensor_to_tile_ops()(Before)
        kernel = After.get_function("kernel")
        assert kernel is not None
        # No TPUT staging buffer is materialised on this path.
        assert _find_first_call_to(kernel, "tile.create") is None, (
            "a tile-source push needs no VEC staging tile — that is pld.tensor.put's TPUT bounce buffer"
        )
        assert _find_first_call_to(kernel, "pld.tensor.remote_store") is None
        assert _find_first_call_to(kernel, "pld.tile.remote_store") is not None
        _assert_convert_output_equal(After, Expected)

    def test_tensor_remote_store_bridges_a_gm_src_with_a_tile_load(self):
        """A src still resident in GM is auto-bridged with a natural Vec tile.load.

        This is what makes the op total on its argument surface: the author does
        not have to know whether the value they are pushing happens to live in GM
        or on-core.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 64], pl.FP16],
                dst: pld.DistributedTensor[[16, 64], pl.FP16],
                peer: pl.Scalar[pl.INT32],
            ):
                pld.tensor.remote_store(x, dst, peer, [0, 0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 64], pl.FP16],
                dst: pl.Out[pld.DistributedTensor[[16, 64], pl.FP16]],
                peer: pl.Scalar[pl.INT32],
            ):
                x_vec: pl.Tile[[16, 64], pl.FP16, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [16, 64], [16, 64], target_memory=pl.Mem.Vec
                )
                pld.tile.remote_store(x_vec, dst, peer, [0, 0])
                return  # noqa: PLR1711  (DSL return terminator, not a Python no-op)

        _assert_convert_equal(Before, Expected)

    def test_tensor_remote_store_forwards_atomic_attr(self):
        """The atomic-add combine mode survives the 1:1 lowering."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 64], pl.FP16],
                dst: pld.DistributedTensor[[16, 64], pl.FP16],
                peer: pl.Scalar[pl.INT32],
            ):
                pld.tensor.remote_store(x, dst, peer, [0, 0], atomic=pld.AtomicType.Add)

        After = passes.convert_tensor_to_tile_ops()(Before)
        kernel = After.get_function("kernel")
        assert kernel is not None
        store = _find_first_call_to(kernel, "pld.tile.remote_store")
        assert store is not None
        assert store.kwargs["atomic"] == int(pld.AtomicType.Add)

    def test_put_with_tile_source_names_put_and_points_at_remote_store(self):
        """A computed src on pld.tensor.put is rejected at the op the author wrote.

        Before issue #2349 this surfaced as "pld.tile.put src must be a Tensor or
        DistributedTensor, got TileType" — naming an internal op the author never
        wrote. TPUT genuinely cannot take a tile source, so the diagnostic must
        route them to the op that can.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 64], pl.FP16],
                dst: pld.DistributedTensor[[16, 64], pl.FP16],
                peer: pl.Scalar[pl.INT32],
            ):
                scaled = pl.tensor.add(x, x)
                pld.tensor.put(dst, peer=peer, src=scaled, atomic=pld.AtomicType.None_)

        with pytest.raises(ValueError, match=r"pld\.tensor\.put src must be a GM tensor"):
            passes.convert_tensor_to_tile_ops()(Before)

    def test_get_subregion_emits_transfer_shape_stage_and_forwards_offsets(self):
        """pld.tensor.get subregion lowers like put: stage sized to shape and offsets forwarded."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                dst: pld.DistributedTensor[[16, 64], pl.FP16],
                src: pld.DistributedTensor[[8, 64], pl.FP16],
                peer: pl.Scalar[pl.INT32],
            ):
                pld.tensor.get(
                    dst,
                    peer=peer,
                    src=src,
                    dst_offsets=[3, 0],
                    src_offsets=[1, 0],
                    shape=[1, 64],
                )

        After = passes.convert_tensor_to_tile_ops()(Before)
        kernel = After.get_function("kernel")
        assert kernel is not None, "kernel function missing after conversion"

        assert _find_first_call_to(kernel, "pld.tensor.get") is None, (
            "pld.tensor.get must be lowered to pld.tile.get by ConvertTensorToTileOps"
        )

        assert _find_first_call_to(kernel, "tile.create") is not None
        get_call = _find_first_call_to(kernel, "pld.tile.get")
        assert get_call is not None, "expected pld.tile.get after conversion"

        assert len(get_call.args) == 7
        stage_arg = get_call.args[3]
        assert isinstance(stage_arg, ir.Var)
        assert stage_arg.name_hint == "tget_stage"

        stage_type = stage_arg.type
        assert isinstance(stage_type, ir.TileType)
        shape_vals: list[int] = []
        for d in stage_type.shape:
            assert isinstance(d, ir.ConstInt)
            shape_vals.append(d.value)
        assert shape_vals == [1, 64]
        assert stage_type.dtype == pl.FP16
        assert stage_type.memory_space == MemorySpace.Vec

        for arg, expected in zip(get_call.args[4:], ([3, 0], [1, 0], [1, 64]), strict=True):
            assert isinstance(arg, ir.MakeTuple)
            values: list[int] = []
            for element in arg.elements:
                assert isinstance(element, ir.ConstInt)
                values.append(element.value)
            assert values == expected

    def test_rsqrt_high_precision_conversion(self):
        """tensor.rsqrt(high_precision=True) allocates a tmp tile and lowers to 2-arg tile.rsqrt."""
        in_specs: list[InSpec] = [("x", [64], DataType.FP32)]

        def expected_body(ib, tiles):
            tmp = ib.let("rsqrt_tmp", tile_ops.create([64], DataType.FP32, target_memory=MemorySpace.Vec))
            return ib.let("y_tile", tile_ops.rsqrt(tiles[0], tmp, high_precision=True))

        before = _make_before(
            in_specs=in_specs,
            out_shape=[64],
            out_dtype=DataType.FP32,
            body=lambda ib, ins: ib.let("y", tensor_ops.rsqrt(ins[0], high_precision=True)),
        )
        expected = _make_expected(
            in_specs=in_specs, out_shape=[64], out_dtype=DataType.FP32, body=expected_body
        )
        _assert_convert_equal(before, expected)

    @pytest.mark.parametrize(("op_name", "tensor_op", "tile_op"), _BITWISE_1_1_BINARY_OPS)
    def test_bitwise_binary_1_1(self, op_name, tensor_op, tile_op):
        """tensor.and/or/shl/shr lower 1:1 to their tile counterparts."""
        before, expected = _make_pair(
            in_specs=[("x", [64], DataType.INT32), ("y", [64], DataType.INT32)],
            out_shape=[64],
            out_dtype=DataType.INT32,
            tensor_op=lambda ins, op=tensor_op: op(ins[0], ins[1]),
            tile_op=lambda ts, op=tile_op: op(ts[0], ts[1]),
        )
        _assert_convert_equal(before, expected)

    @pytest.mark.parametrize(
        ("op_name", "tensor_op", "tile_op"), _BITWISE_1_1_SCALAR_OPS + _BITWISE_SCALAR_DISPATCH_OPS
    )
    def test_bitwise_scalar_reaches_tile_scalar_op(self, op_name, tensor_op, tile_op):
        """A scalar rhs lands on tile.<op>s, whether spelled `*s` or auto-dispatched."""
        before, expected = _make_pair(
            in_specs=[("x", [64], DataType.INT32)],
            out_shape=[64],
            out_dtype=DataType.INT32,
            tensor_op=lambda ins, op=tensor_op: op(ins[0], 0xFF),
            tile_op=lambda ts, op=tile_op: op(ts[0], 0xFF),
        )
        _assert_convert_equal(before, expected)

    def test_not_conversion(self):
        """tensor.not lowers 1:1 to tile.not (int16, matching TNOT)."""
        before, expected = _make_pair(
            in_specs=[("x", [64], DataType.INT16)],
            out_shape=[64],
            out_dtype=DataType.INT16,
            tensor_op=lambda ins: tensor_ops.not_(ins[0]),
            tile_op=lambda ts: tile_ops.not_(ts[0]),
        )
        _assert_convert_equal(before, expected)

    @pytest.mark.parametrize(
        ("op_name", "extra_in", "tensor_call", "tile_call"),
        [
            (
                "xor",
                [("y", [64], DataType.INT32)],
                lambda ins: tensor_ops.xor(ins[0], ins[1]),
                lambda ts, tmp: tile_ops.xor(ts[0], ts[1], tmp),
            ),
            (
                "xors",
                [],
                lambda ins: tensor_ops.xors(ins[0], 5),
                lambda ts, tmp: tile_ops.xors(ts[0], 5, tmp),
            ),
        ],
    )
    def test_xor_conversion_synthesizes_scratch_tile(self, op_name, extra_in, tensor_call, tile_call):
        """tensor.xor/xors allocate the pto.txor scratch and thread it in as operand 3."""
        in_specs: list[InSpec] = [("x", [64], DataType.INT32), *extra_in]

        def expected_body(ib, tiles):
            tmp = ib.let("xor_tmp", tile_ops.create([64], DataType.INT32, target_memory=MemorySpace.Vec))
            return ib.let("z_tile", tile_call(tiles, tmp))

        before = _make_before(
            in_specs=in_specs,
            out_shape=[64],
            out_dtype=DataType.INT32,
            body=lambda ib, ins: ib.let("z", tensor_call(ins)),
        )
        expected = _make_expected(
            in_specs=in_specs, out_shape=[64], out_dtype=DataType.INT32, body=expected_body
        )
        _assert_convert_equal(before, expected)

    def test_xor_scratch_matches_lhs_dtype(self):
        """The synthesized scratch must follow the lhs, not a hardcoded dtype."""
        before = _make_before(
            in_specs=[("x", [32], DataType.INT16), ("y", [32], DataType.INT16)],
            out_shape=[32],
            out_dtype=DataType.INT16,
            body=lambda ib, ins: ib.let("z", tensor_ops.xor(ins[0], ins[1])),
        )

        after = passes.convert_tensor_to_tile_ops()(before)
        kernel = _require_function(after, "main_incore_0")
        create = _find_first_call_to(kernel, "tile.create")
        assert create is not None, "tensor.xor did not synthesize a scratch tile"
        assert isinstance(create.type, ir.TileType)
        assert create.type.dtype == DataType.INT16

        xor = _find_first_call_to(kernel, "tile.xor")
        assert xor is not None
        assert len(xor.args) == 3, "tile.xor must receive the scratch as its third operand"

    @pytest.mark.parametrize(
        ("op_name", "in_specs", "body", "tile_op_name"),
        [
            (
                "div",
                [("x", [64], DataType.FP32), ("y", [64], DataType.FP32)],
                lambda ib, ins: ib.let("z", tensor_ops.div(ins[0], ins[1], high_precision=True)),
                "tile.div",
            ),
            (
                "log",
                [("x", [64], DataType.FP32)],
                lambda ib, ins: ib.let("z", tensor_ops.log(ins[0], high_precision=True)),
                "tile.log",
            ),
            (
                "recip",
                [("x", [64], DataType.FP32)],
                lambda ib, ins: ib.let("z", tensor_ops.recip(ins[0], high_precision=True)),
                "tile.recip",
            ),
        ],
    )
    def test_precision_kwargs_survive_tensor_to_tile_conversion(self, op_name, in_specs, body, tile_op_name):
        """Non-broadcast precision-op conversions preserve high_precision."""
        before = _make_before(
            in_specs=in_specs,
            out_shape=[64],
            out_dtype=DataType.FP32,
            body=body,
        )

        after = passes.convert_tensor_to_tile_ops()(before)
        kernel = _require_function(after, "main_incore_0")
        converted = _find_first_call_to(kernel, tile_op_name)
        assert converted is not None, f"{op_name} did not lower to {tile_op_name}"
        assert dict(converted.kwargs) == {"high_precision": True}

    def test_high_precision_div_rejects_row_broadcast_conversion(self):
        """Do not silently drop precision when tensor.div selects row-expand lowering."""
        before = _make_before(
            in_specs=[
                ("x", [32, 64], DataType.FP32),
                ("row", [32, 1], DataType.FP32),
            ],
            out_shape=[32, 64],
            out_dtype=DataType.FP32,
            body=lambda ib, ins: ib.let("z", tensor_ops.div(ins[0], ins[1], high_precision=True)),
        )

        with pytest.raises(InternalError, match=r"does not support row broadcasting"):
            passes.convert_tensor_to_tile_ops()(before)

    def test_div_equal_shape_mixed_dtype_inserts_explicit_cast(self):
        """Exact-shape tensor.div casts operands to one PTOAS tdiv dtype before lowering."""
        before = _make_before(
            in_specs=[
                ("lhs", [8, 16], DataType.INT16),
                ("rhs", [8, 16], DataType.FP32),
            ],
            out_shape=[8, 16],
            out_dtype=DataType.FP32,
            body=lambda ib, ins: ib.let("z", tensor_ops.div(ins[0], ins[1])),
        )

        after = passes.convert_tensor_to_tile_ops()(before)
        kernel = _require_function(after, "main_incore_0")
        div = _find_first_call_to(kernel, "tile.div")
        assert div is not None
        assert isinstance(div.type, ir.TileType)
        assert div.type.dtype == DataType.FP32
        for arg in div.args:
            assert isinstance(arg.type, ir.TileType)
            assert arg.type.dtype == DataType.FP32

    @pytest.mark.parametrize(
        ("lhs_shape", "rhs_shape", "expected_mul"),
        [
            pytest.param([8, 32], [1, 32], _col_mul_rhs, id="per-column-rhs"),
            pytest.param([1, 32], [8, 32], _col_mul_lhs, id="per-column-lhs"),
            pytest.param([8, 32], [8, 1], _row_mul_rhs, id="per-row-rhs"),
            pytest.param([8, 1], [8, 32], _row_mul_lhs, id="per-row-lhs"),
            pytest.param([8, 32], [8, 32], _equal_shape_mul, id="equal-shapes"),
        ],
    )
    def test_mul_broadcast(self, lhs_shape, rhs_shape, expected_mul):
        """Check the multiply inputs and follow its result through the store and the caller."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[lhs_shape, pl.FP32],
                y: pl.Tensor[rhs_shape, pl.FP32],
                out: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
            ) -> pl.Tensor[[8, 32], pl.FP32]:
                product = pl.mul(x, y)
                stored_output = pl.assemble(out, product, [0, 0])
                return stored_output

            @pl.function
            def main(self, x: pl.Tensor[lhs_shape, pl.FP32], y: pl.Tensor[rhs_shape, pl.FP32]):
                out = pl.create_tensor([8, 32], dtype=pl.FP32)
                _result = self.kernel(x, y, out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[lhs_shape, pl.FP32],
                y: pl.Tensor[rhs_shape, pl.FP32],
                out: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
            ) -> pl.Tensor[[8, 32], pl.FP32]:
                x_tile = pl.load(x, [0, 0], lhs_shape)
                y_tile = pl.load(y, [0, 0], rhs_shape)
                product = expected_mul(x_tile, y_tile)
                stored = pl.store(product, [0, 0], out)
                return stored

            @pl.function
            def main(self, x: pl.Tensor[lhs_shape, pl.FP32], y: pl.Tensor[rhs_shape, pl.FP32]):
                out = pl.create_tensor([8, 32], dtype=pl.FP32)
                _result = self.kernel(x, y, out)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    @pytest.mark.parametrize(("lhs", "rhs"), [([8, 1], [1, 32]), ([8, 32], [1, 1]), ([8, 32], [32])])
    def test_mul_rejects_unsupported_broadcast(self, lhs, rhs):
        before = _make_before(
            in_specs=[("x", lhs, DataType.FP32), ("c", rhs, DataType.FP32)],
            out_shape=[8, 32],
            out_dtype=DataType.FP32,
            body=lambda ib, xs: ib.let("z", tensor_ops.mul(*xs)),
        )
        with pytest.raises(ValueError, match="tensor.mul cannot lower broadcast"):
            passes.convert_tensor_to_tile_ops()(before)

    def test_mul_rejects_short_coefficient_row(self):
        """A physically wide coefficient row still needs a valid coefficient for every output column."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[8, 32], pl.FP32],
                c: pl.Tensor[[1, 32], pl.FP32, pl.TensorView(layout=pl.TensorLayout.ND, valid_shape=[1, 16])],
            ) -> pl.Tensor[[8, 32], pl.FP32]:
                result = pl.mul(x, c)
                return result

        with pytest.raises(ValueError, match="broadcast vector must cover the matrix valid region"):
            passes.convert_tensor_to_tile_ops()(Before)

    def test_mul_col_broadcast_narrows_covering_vector_valid_cols(self):
        """Covering col-broadcast vector ([1, 32] valid=[1, 32]) narrows via non-mutating tile.slice
        without corrupting a later full-valid use of the same vector."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x_narrow: pl.Tensor[
                    [8, 32], pl.FP32, pl.TensorView(layout=pl.TensorLayout.ND, valid_shape=[8, 16])
                ],
                x_full: pl.Tensor[[8, 32], pl.FP32],
                c: pl.Tensor[[1, 32], pl.FP32],
                out0: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
                out1: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
            ) -> tuple[pl.Tensor[[8, 32], pl.FP32], pl.Tensor[[8, 32], pl.FP32]]:
                prod0 = pl.mul(x_narrow, c)
                prod1 = pl.mul(x_full, c)
                s0 = pl.assemble(out0, prod0, [0, 0])
                s1 = pl.assemble(out1, prod1, [0, 0])
                return s0, s1

            @pl.function
            def main(
                self,
                x_narrow: pl.Tensor[
                    [8, 32], pl.FP32, pl.TensorView(layout=pl.TensorLayout.ND, valid_shape=[8, 16])
                ],
                x_full: pl.Tensor[[8, 32], pl.FP32],
                c: pl.Tensor[[1, 32], pl.FP32],
            ):
                out0 = pl.create_tensor([8, 32], dtype=pl.FP32)
                out1 = pl.create_tensor([8, 32], dtype=pl.FP32)
                _res = self.kernel(x_narrow, x_full, c, out0, out1)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x_narrow: pl.Tensor[
                    [8, 32], pl.FP32, pl.TensorView(layout=pl.TensorLayout.ND, valid_shape=[8, 16])
                ],
                x_full: pl.Tensor[[8, 32], pl.FP32],
                c: pl.Tensor[[1, 32], pl.FP32],
                out0: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
                out1: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
            ) -> tuple[pl.Tensor[[8, 32], pl.FP32], pl.Tensor[[8, 32], pl.FP32]]:
                x_narrow_tile = pl.load(x_narrow, [0, 0], [8, 32], valid_shape=[8, 16])
                x_full_tile = pl.load(x_full, [0, 0], [8, 32])
                c_tile = pl.load(c, [0, 0], [1, 32])
                c_narrow = pl.tile.slice(c_tile, [1, 32], [0, 0], valid_shape=[1, 16])
                prod0 = pl.tile.col_expand_mul(x_narrow_tile, c_narrow)
                prod1 = pl.tile.col_expand_mul(x_full_tile, c_tile)
                s0 = pl.store(prod0, [0, 0], out0)
                s1 = pl.store(prod1, [0, 0], out1)
                return s0, s1

            @pl.function
            def main(
                self,
                x_narrow: pl.Tensor[
                    [8, 32], pl.FP32, pl.TensorView(layout=pl.TensorLayout.ND, valid_shape=[8, 16])
                ],
                x_full: pl.Tensor[[8, 32], pl.FP32],
                c: pl.Tensor[[1, 32], pl.FP32],
            ):
                out0 = pl.create_tensor([8, 32], dtype=pl.FP32)
                out1 = pl.create_tensor([8, 32], dtype=pl.FP32)
                _res = self.kernel(x_narrow, x_full, c, out0, out1)

        after = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(after, Expected)
        flattened = passes.flatten_tile_nd_to_2d()(after)
        ir.assert_structural_equal(flattened, Expected)

    def test_mul_col_broadcast_casts_int32_valid_cols_to_index(self):
        """A bounded INT32 matrix valid_col must cast to INDEX before building
        the narrowing 4-arg ``tile.slice`` in ``ConvertTensorMul``."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[8, 32], pl.FP32],
                c: pl.Tensor[[1, 32], pl.FP32],
                n: pl.Scalar[pl.INT32],
                out: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
            ) -> pl.Tensor[[8, 32], pl.FP32]:
                x_narrow = pl.slice(x, [8, 32], [0, 0], valid_shape=[8, pl.min(n, pl.cast(32, pl.INT32))])
                prod = pl.mul(x_narrow, c)
                s0 = pl.assemble(out, prod, [0, 0])
                return s0

            @pl.function
            def main(
                self,
                x: pl.Tensor[[8, 32], pl.FP32],
                c: pl.Tensor[[1, 32], pl.FP32],
                n: pl.Scalar[pl.INT32],
            ):
                out = pl.create_tensor([8, 32], dtype=pl.FP32)
                _res = self.kernel(x, c, n, out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[8, 32], pl.FP32],
                c: pl.Tensor[[1, 32], pl.FP32],
                n: pl.Scalar[pl.INT32],
                out: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
            ) -> pl.Tensor[[8, 32], pl.FP32]:
                c_tile = pl.load(c, [0, 0], [1, 32])
                x_tile = pl.load(
                    x,
                    [0, 0],
                    [8, 32],
                    valid_shape=[8, pl.min(n, pl.cast(32, pl.INT32))],
                    target_memory=pl.Mem.Vec,
                )
                clamped_idx = pl.cast(pl.min(n, pl.cast(32, pl.INT32)), pl.INDEX)
                c_narrow = pl.tile.slice(c_tile, [1, 32], [0, 0], valid_shape=[1, clamped_idx])
                prod = pl.tile.col_expand_mul(x_tile, c_narrow)
                s0 = pl.store(prod, [0, 0], out)
                return s0

            @pl.function
            def main(
                self,
                x: pl.Tensor[[8, 32], pl.FP32],
                c: pl.Tensor[[1, 32], pl.FP32],
                n: pl.Scalar[pl.INT32],
            ):
                out = pl.create_tensor([8, 32], dtype=pl.FP32)
                _res = self.kernel(x, c, n, out)

        after = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_mul_col_broadcast_normalizes_int32_physical_vector_shape_to_index(self):
        """Explicit INT32 physical shape dims on the broadcast vector must be
        normalized to index-like constants when ``ConvertTensorMul`` synthesizes
        the narrowing 4-arg ``tile.slice``."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[
                    [8, 32], pl.FP32, pl.TensorView(layout=pl.TensorLayout.ND, valid_shape=[8, 16])
                ],
                c: pl.Tensor[[pl.const(1, pl.INT32), pl.const(32, pl.INT32)], pl.FP32],
                out: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
            ) -> pl.Tensor[[8, 32], pl.FP32]:
                prod = pl.mul(x, c)
                s0 = pl.assemble(out, prod, [0, 0])
                return s0

            @pl.function
            def main(
                self,
                x: pl.Tensor[
                    [8, 32], pl.FP32, pl.TensorView(layout=pl.TensorLayout.ND, valid_shape=[8, 16])
                ],
                c: pl.Tensor[[pl.const(1, pl.INT32), pl.const(32, pl.INT32)], pl.FP32],
            ):
                out = pl.create_tensor([8, 32], dtype=pl.FP32)
                _res = self.kernel(x, c, out)

        after = passes.convert_tensor_to_tile_ops()(Before)
        ir_text = str(after)
        assert "pl.tile.slice(" in ir_text, ir_text
        assert "pl.tile.col_expand_mul(" in ir_text, ir_text
        assert "pl.cast(" not in ir_text, ir_text
        assert "col_valid_idx" not in ir_text, ir_text

    def test_div_default_row_broadcast_routes_to_row_expand_div(self):
        """The supported [M, N] / [M, 1] tensor broadcast never reaches exact tile.div."""
        before = _make_before(
            in_specs=[
                ("lhs", [32, 64], DataType.FP32),
                ("row", [32, 1], DataType.FP32),
            ],
            out_shape=[32, 64],
            out_dtype=DataType.FP32,
            body=lambda ib, ins: ib.let("z", tensor_ops.div(ins[0], ins[1])),
        )

        after = passes.convert_tensor_to_tile_ops()(before)
        kernel = _require_function(after, "main_incore_0")
        assert _find_first_call_to(kernel, "tile.div") is None
        assert _find_first_call_to(kernel, "tile.row_expand_div") is not None

    def test_div_row_broadcast_requires_divisor_valid_rows_to_cover_dividend(self):
        """The row-expand template reads one divisor scalar for every valid output row."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[
                    [8, 16], pl.FP32, pl.TensorView(layout=pl.TensorLayout.ND, valid_shape=[7, 16])
                ],
                rhs: pl.Tensor[[8, 1], pl.FP32, pl.TensorView(layout=pl.TensorLayout.ND, valid_shape=[6, 1])],
                destination: pl.Out[
                    pl.Tensor[[8, 16], pl.FP32, pl.TensorView(layout=pl.TensorLayout.ND, valid_shape=[7, 16])]
                ],
            ) -> pl.Tensor[[8, 16], pl.FP32, pl.TensorView(layout=pl.TensorLayout.ND, valid_shape=[7, 16])]:
                result = pl.div(lhs, rhs)
                return pl.assemble(destination, result, [0, 0])

        with pytest.raises(ValueError, match=r"divisor valid rows to cover the dividend"):
            passes.convert_tensor_to_tile_ops()(Before)

    def test_div_row_broadcast_dynamic_valid_rows_must_be_provably_covered(self):
        """A shared runtime extent is safe, while unrelated extents need a runtime guard."""

        def make_program(rhs_rows):
            @pl.program
            class Before:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    lhs: pl.Tensor[
                        [8, 16],
                        pl.FP32,
                        pl.TensorView(layout=pl.TensorLayout.ND, valid_shape=[_SHARED_ROWS, 16]),
                    ],
                    rhs: pl.Tensor[
                        [8, 1], pl.FP32, pl.TensorView(layout=pl.TensorLayout.ND, valid_shape=[rhs_rows, 1])
                    ],
                ) -> pl.Tensor[
                    [8, 16],
                    pl.FP32,
                    pl.TensorView(layout=pl.TensorLayout.ND, valid_shape=[_SHARED_ROWS, 16]),
                ]:
                    result = pl.div(lhs, rhs)
                    return result

            return Before

        converted = passes.convert_tensor_to_tile_ops()(make_program(_SHARED_ROWS))
        kernel = _require_function(converted, "kernel")
        assert _find_first_call_to(kernel, "tile.row_expand_div") is not None

        with pytest.raises(ValueError, match=r"divisor valid rows to cover the dividend"):
            passes.convert_tensor_to_tile_ops()(make_program(_UNRELATED_ROWS))

    def test_div_mixed_float_row_broadcast_inserts_explicit_cast(self):
        """Row-expand division receives one exact floating dtype after tensor promotion."""
        before = _make_before(
            in_specs=[
                ("lhs", [32, 64], DataType.FP16),
                ("row", [32, 1], DataType.FP32),
            ],
            out_shape=[32, 64],
            out_dtype=DataType.FP32,
            body=lambda ib, ins: ib.let("z", tensor_ops.div(ins[0], ins[1])),
        )

        after = passes.convert_tensor_to_tile_ops()(before)
        kernel = _require_function(after, "main_incore_0")
        div = _find_first_call_to(kernel, "tile.row_expand_div")
        assert div is not None
        for arg in div.args:
            assert isinstance(arg.type, ir.TileType)
            assert arg.type.dtype == DataType.FP32

    def test_div_rejects_integer_row_broadcast_conversion(self):
        """Verifier-only integer trowexpanddiv has no executable PTOAS template."""
        before = _make_before(
            in_specs=[
                ("lhs", [32, 64], DataType.INT16),
                ("row", [32, 1], DataType.INT16),
            ],
            out_shape=[32, 64],
            out_dtype=DataType.INT16,
            body=lambda ib, ins: ib.let("z", tensor_ops.div(ins[0], ins[1])),
        )

        with pytest.raises(InternalError, match=r"row broadcasting supports only FP16 or FP32"):
            passes.convert_tensor_to_tile_ops()(before)

    def test_div_rejects_row_vector_lhs_broadcast_conversion(self):
        """pto.trowexpanddiv cannot represent row-vector / matrix operand order."""
        before = _make_before(
            in_specs=[
                ("row", [32, 1], DataType.FP32),
                ("rhs", [32, 64], DataType.FP32),
            ],
            out_shape=[32, 64],
            out_dtype=DataType.FP32,
            body=lambda ib, ins: ib.let("z", tensor_ops.div(ins[0], ins[1])),
        )

        with pytest.raises(InternalError, match=r"row-vector lhs broadcast"):
            passes.convert_tensor_to_tile_ops()(before)

    def test_div_rejects_non_row_broadcast_conversion(self):
        """PTOAS tdiv cannot implement a general broadcast such as [1, N] / [M, N]."""
        before = _make_before(
            in_specs=[
                ("lhs", [1, 64], DataType.FP32),
                ("rhs", [32, 64], DataType.FP32),
            ],
            out_shape=[32, 64],
            out_dtype=DataType.FP32,
            body=lambda ib, ins: ib.let("z", tensor_ops.div(ins[0], ins[1])),
        )

        with pytest.raises(ValueError, match=r"requires src0, src1, and dst to have the same physical shape"):
            passes.convert_tensor_to_tile_ops()(before)

    def test_div_rejects_mismatched_valid_shapes_conversion(self):
        """Exact-shape tile.div needs one shared valid_shape across src0/src1/dst."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[
                    [8, 16], pl.FP32, pl.TensorView(layout=pl.TensorLayout.ND, valid_shape=[7, 16])
                ],
                rhs: pl.Tensor[
                    [8, 16], pl.FP32, pl.TensorView(layout=pl.TensorLayout.ND, valid_shape=[8, 16])
                ],
            ) -> pl.Tensor[[8, 16], pl.FP32, pl.TensorView(layout=pl.TensorLayout.ND, valid_shape=[7, 16])]:
                result = pl.div(lhs, rhs)
                return result

        with pytest.raises(ValueError, match=r"requires src0, src1, and dst to have the same valid_shape"):
            passes.convert_tensor_to_tile_ops()(Before)

    def test_subs_mixed_dtype_conversion_preserves_lhs_dtype(self):
        """An explicit FP32 scalar stays FP32 while the i16 tsubs result stays i16."""
        before = _make_before(
            in_specs=[("lhs", [8, 16], DataType.INT16)],
            extra_specs=[("scalar", ir.ScalarType(DataType.FP32))],
            out_shape=[8, 16],
            out_dtype=DataType.INT16,
            body=lambda ib, ins, extras: ib.let("z", tensor_ops.subs(ins[0], extras[0])),
        )

        after = passes.convert_tensor_to_tile_ops()(before)
        kernel = _require_function(after, "main_incore_0")
        converted = _find_first_call_to(kernel, "tile.subs")
        assert converted is not None
        assert isinstance(converted.args[0].type, ir.TileType)
        assert converted.args[0].type.dtype == DataType.INT16
        assert isinstance(converted.args[1].type, ir.ScalarType)
        assert converted.args[1].type.dtype == DataType.FP32
        assert isinstance(converted.type, ir.TileType)
        assert converted.type.dtype == DataType.INT16

    def test_row_min_conversion_injects_padded_tmp(self):
        """tensor.row_min lowers to an ND tile.row_min with a safe padded scratch tile."""

        def expected_body(ib, tiles):
            tmp = ib.let("tmp_tile", tile_ops.create([32, 128], DataType.FP32, target_memory=MemorySpace.Vec))
            return ib.let("y_tile", tile_ops.row_min(tiles[0], tmp))

        before = _make_before(
            in_specs=[("x", [32, 64], DataType.FP32)],
            out_shape=[32, 1],
            out_dtype=DataType.FP32,
            body=lambda ib, ins: ib.let("y", tensor_ops.row_min(ins[0])),
        )
        expected = _make_expected(
            in_specs=[("x", [32, 64], DataType.FP32)],
            out_shape=[32, 1],
            out_dtype=DataType.FP32,
            body=expected_body,
        )
        _assert_convert_equal(before, expected)

    @pytest.mark.parametrize(
        ("op_name", "tensor_op", "tile_op"),
        [
            ("row_argmax", tensor_ops.row_argmax, tile_ops.row_argmax),
            ("row_argmin", tensor_ops.row_argmin, tile_ops.row_argmin),
            ("col_argmax", tensor_ops.col_argmax, tile_ops.col_argmax),
            ("col_argmin", tensor_ops.col_argmin, tile_ops.col_argmin),
        ],
    )
    def test_argmax_family_injects_tmp(self, op_name, tensor_op, tile_op):
        """tensor.<arg*> lowers to a tmp-tile create + 2-arg tile.<arg*> with int32 output.

        Unlike col_max/col_min, the column argmax/argmin variants also require the
        tmp scratch tile. The tmp is sized exactly like the input (NOT padded to
        128 like the row_sum-style scratch), dtype matching the input (FP32).
        """
        out_shape = [32, 1] if op_name.startswith("row") else [1, 64]

        def expected_body(ib, tiles):
            tmp = ib.let("tmp_tile", tile_ops.create([32, 64], DataType.FP32, target_memory=MemorySpace.Vec))
            return ib.let("y_tile", tile_op(tiles[0], tmp))

        before = _make_before(
            in_specs=[("x", [32, 64], DataType.FP32)],
            out_shape=out_shape,
            out_dtype=DataType.INT32,
            body=lambda ib, ins: ib.let("y", tensor_op(ins[0])),
        )
        expected = _make_expected(
            in_specs=[("x", [32, 64], DataType.FP32)],
            out_shape=out_shape,
            out_dtype=DataType.INT32,
            body=expected_body,
        )
        _assert_convert_equal(before, expected)

    @pytest.mark.parametrize(("op_name", "tensor_op", "tile_op"), _ROW_EXPAND_OPS)
    def test_row_expand_family(self, op_name, tensor_op, tile_op):
        """tensor.<row_expand*>(x, rv) -> load(x) + load(rv) + tile.<row_expand*> + store."""
        before, expected = _make_pair(
            in_specs=[("x", [32, 64], DataType.FP16), ("rv", [32, 1], DataType.FP16)],
            out_shape=[32, 64],
            out_dtype=DataType.FP16,
            tensor_op=lambda ins, op=tensor_op: op(ins[0], ins[1]),
            tile_op=lambda ts, op=tile_op: op(ts[0], ts[1]),
        )
        _assert_convert_equal(before, expected)

    def test_column_vector_load_layout_does_not_depend_on_target_memory(self):
        """An [N, 1] tile.load deduces the column-vector layout with or without target_memory.

        The column-vector rule in DeduceTileLoadType used to sit inside the
        ``target_memory.has_value()`` branch, so a load with the kwarg omitted kept an
        explicit ``row_major`` claim that contradicts InferImplicitTileLayoutFromShape.
        Because the two disagreed the view could not canonicalize to ``None``, and the
        row-major branch of tile.row_expand_add then rejected the operand outright
        ("requires row-major src1 valid last dimension to be 16").

        This is a dedicated regression: the parametrized ``test_row_expand_family`` above
        now compares against an ``_make_expected`` helper that spells ``target_memory=Vec``
        (the converter's Phase-1 preload still stamps it), so it no longer exercises the
        unset path at all.
        """
        span = ir.Span(__file__, 1, 1)
        rv = ir.Var("rv", ir.TensorType([32, 1], DataType.FP16), span)
        x = ir.Var("x", ir.TensorType([32, 64], DataType.FP16), span)

        unset = tile_ops.load(rv, [0, 0], [32, 1])
        vec = tile_ops.load(rv, [0, 0], [32, 1], target_memory=MemorySpace.Vec)

        # Both canonicalize away: the deduced view matches the shape-implied col_major.
        assert isinstance(unset.type, ir.TileType)
        assert isinstance(vec.type, ir.TileType)
        assert unset.type.tile_view is None
        assert vec.type.tile_view is None
        assert unset.type.memory_space is None
        assert vec.type.memory_space == MemorySpace.Vec

        # ... and the unset column vector is accepted as the row_expand_add row operand.
        row_expanded = tile_ops.row_expand_add(tile_ops.load(x, [0, 0], [32, 64]), unset)
        assert isinstance(row_expanded.type, ir.TileType)
        assert row_expanded.type.shape == [32, 64]

    @pytest.mark.parametrize(("op_name", "tensor_op", "tile_op"), _COL_EXPAND_OPS)
    def test_col_expand_family(self, op_name, tensor_op, tile_op):
        """tensor.<col_expand*>(x, cv) -> load(x) + load(cv) + tile.<col_expand*> + store."""
        before, expected = _make_pair(
            in_specs=[("x", [32, 64], DataType.FP16), ("cv", [1, 64], DataType.FP16)],
            out_shape=[32, 64],
            out_dtype=DataType.FP16,
            tensor_op=lambda ins, op=tensor_op: op(ins[0], ins[1]),
            tile_op=lambda ts, op=tile_op: op(ts[0], ts[1]),
        )
        _assert_convert_equal(before, expected)

    @pytest.mark.parametrize(
        ("name", "rhs_shape", "dtype", "b_trans"),
        [
            ("no_trans", [128, 64], DataType.FP16, False),
            ("b_trans", [64, 128], DataType.BF16, True),
        ],
    )
    def test_matmul(self, name, rhs_shape, dtype, b_trans):
        """tensor.matmul[, b_trans] -> tile.load(Mat) for both operands + tile.matmul + store.

        ``lhs`` always loads with one shape arg (no valid_shape, no transpose). ``rhs``
        always loads in its NATURAL (non-transposed) orientation; a ``b_trans=True``
        operand is then reinterpreted by a zero-copy ``tile.transpose_view`` view (NZ<->ZN)
        that aliases the same L1 buffer, instead of a transposed load (issue #1776).
        """
        lhs_shape = [16, 128]
        out_shape = [16, 64]
        in_specs: list[InSpec] = [("lhs", lhs_shape, dtype), ("rhs", rhs_shape, dtype)]

        def before_body(ib, ins):
            return ib.let("y", tensor_ops.matmul(ins[0], ins[1], b_trans=b_trans))

        def expected_body(ib, params):
            lhs_p, rhs_p = params
            lhs_mat = ib.let(
                "lhs_mat", tile_ops.load(lhs_p, [0, 0], lhs_shape, target_memory=MemorySpace.Mat)
            )
            rhs_mat = ib.let(
                "rhs_mat",
                tile_ops.load(rhs_p, [0, 0], rhs_shape, rhs_shape, target_memory=MemorySpace.Mat),
            )
            rhs_operand = ib.let("rhs_mat_t", tile_ops.transpose_view(rhs_mat)) if b_trans else rhs_mat
            return ib.let("y_tile", tile_ops.matmul(lhs_mat, rhs_operand))

        before = _make_before(in_specs=in_specs, out_shape=out_shape, out_dtype=dtype, body=before_body)
        expected = _make_expected(
            in_specs=in_specs, out_shape=out_shape, out_dtype=dtype, body=expected_body, preload=False
        )
        _assert_convert_equal(before, expected)

    @pytest.mark.parametrize(
        ("name", "rows", "boxed_rows"),
        [
            ("single_row", 1, 16),
            ("just_over_one_box", 17, 32),
            ("mid_box", 100, 112),
        ],
    )
    def test_matmul_lhs_rows_are_boxed_to_the_cube_fractal(self, name, rows, boxed_rows):
        """An unaligned matmul M loads a whole number of NZ fractal boxes.

        PTO-ISA separates the two extents of a cube operand: ``pto.mad`` derives
        ``%m`` from the operand's *valid* rows (``%m == 1`` is a documented case),
        while the *physical* allocation must be whole 16-row boxes -- ptoas rejects
        anything else with ``'pto.alloc_tile' op expects result boxed tile rows to
        be a multiple of innerRows (16)``. So the bridge load allocates the boxed
        row count and declares the tensor's true extent as ``valid_shape``; the
        DMA still moves only the valid rows. The right operand's rows are ``K``,
        whose granularity is dtype-dependent, and are left alone.
        """
        lhs_shape = [rows, 128]
        rhs_shape = [128, 64]
        out_shape = [rows, 64]
        dtype = DataType.FP16
        in_specs: list[InSpec] = [("lhs", lhs_shape, dtype), ("rhs", rhs_shape, dtype)]

        def before_body(ib, ins):
            return ib.let("y", tensor_ops.matmul(ins[0], ins[1]))

        def expected_body(ib, params):
            lhs_p, rhs_p = params
            lhs_mat = ib.let(
                "lhs_mat",
                tile_ops.load(lhs_p, [0, 0], [boxed_rows, 128], lhs_shape, target_memory=MemorySpace.Mat),
            )
            rhs_mat = ib.let(
                "rhs_mat",
                tile_ops.load(rhs_p, [0, 0], rhs_shape, rhs_shape, target_memory=MemorySpace.Mat),
            )
            return ib.let("y_tile", tile_ops.matmul(lhs_mat, rhs_mat))

        before = _make_before(in_specs=in_specs, out_shape=out_shape, out_dtype=dtype, body=before_body)
        expected = _make_expected(
            in_specs=in_specs, out_shape=out_shape, out_dtype=dtype, body=expected_body, preload=False
        )
        _assert_convert_equal(before, expected)

    def test_sliced_matmul_lhs_is_row_boxed_by_the_consumer_driven_load(self):
        """A sliced left operand is boxed too, not just a bare parameter.

        A ``tensor.slice`` feeding a matmul answers the Mat demand at the slice
        itself (``HandleConsumerDrivenLoad``) rather than through
        ``BridgeInputSpaces``, so the box rule has to ride on ``ConsumerSpaceReq``
        as well. Without that the sliced operand keeps its unaligned physical row
        count all the way to ptoas. ``valid_shape`` still names the slice window,
        so only the allocation grows.
        """
        param_shape = [32, 128]
        slice_shape: list[int | ir.Expr] = [17, 128]
        rhs_shape = [128, 64]
        out_shape = [17, 64]
        dtype = DataType.FP16
        in_specs: list[InSpec] = [("a", param_shape, dtype), ("b", rhs_shape, dtype)]

        def before_body(ib, ins):
            sliced = ib.let("a_slice", tensor_ops.slice(ins[0], slice_shape, [0, 0]))
            return ib.let("y", tensor_ops.matmul(sliced, ins[1]))

        def expected_body(ib, params):
            a_p, b_p = params
            lhs_mat = ib.let(
                "a_slice_tile",
                tile_ops.load(a_p, [0, 0], [32, 128], slice_shape, target_memory=MemorySpace.Mat),
            )
            rhs_mat = ib.let(
                "rhs_mat",
                tile_ops.load(b_p, [0, 0], rhs_shape, rhs_shape, target_memory=MemorySpace.Mat),
            )
            return ib.let("y_tile", tile_ops.matmul(lhs_mat, rhs_mat))

        before = _make_before(in_specs=in_specs, out_shape=out_shape, out_dtype=dtype, body=before_body)
        expected = _make_expected(
            in_specs=in_specs, out_shape=out_shape, out_dtype=dtype, body=expected_body, preload=False
        )
        _assert_convert_equal(before, expected)

    def test_matmul_lhs_reached_through_set_validshape_is_row_boxed(self):
        """A parameter that reaches the matmul through an inherit-input wrapper.

        ``tensor.set_validshape`` propagates the Mat demand back to the parameter,
        whose load the pass emits in its Phase-1 entry loop -- neither
        ``BridgeInputSpaces`` nor ``HandleConsumerDrivenLoad``. That third site
        needs the same boxing, or a 17-row operand reaches ptoas with 17 physical
        rows and is rejected.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[17, 128], pl.FP16],
                b: pl.Tensor[[128, 64], pl.FP16],
                ret0_out: pl.Out[pl.Tensor[[17, 64], pl.FP32]],
            ) -> pl.Tensor[[17, 64], pl.FP32]:
                av: pl.Tensor[[17, 128], pl.FP16] = pl.tensor.set_validshape(a, 17, 128)
                y: pl.Tensor[[17, 64], pl.FP32] = pl.matmul(av, b, out_dtype=pl.FP32)
                stored_output = pl.assemble(ret0_out, y, [0, 0])
                return stored_output

            @pl.function
            def main(self, a: pl.Tensor[[17, 128], pl.FP16], b: pl.Tensor[[128, 64], pl.FP16]):
                ret0_out = pl.create_tensor([17, 64], dtype=pl.FP32)
                _y: pl.Tensor[[17, 64], pl.FP32] = self.main_incore_0(a, b, ret0_out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[17, 128], pl.FP16],
                b: pl.Tensor[[128, 64], pl.FP16],
                ret0_out: pl.Out[pl.Tensor[[17, 64], pl.FP32]],
            ) -> pl.Tensor[[17, 64], pl.FP32]:
                # 17 rows allocated as two whole 16-row NZ boxes; valid_shape keeps
                # the true extent, so the store still writes exactly 17 rows.
                a_mat: pl.Tile[[32, 128], pl.FP16, pl.MemorySpace.Mat] = pl.load(
                    a, [0, 0], [32, 128], [17, 128], target_memory=pl.MemorySpace.Mat
                )
                av_tile = pl.tile.set_validshape(a_mat, 17, 128)
                b_mat: pl.Tile[[128, 64], pl.FP16, pl.MemorySpace.Mat] = pl.load(
                    b, [0, 0], [128, 64], [128, 64], target_memory=pl.MemorySpace.Mat
                )
                y_tile = pl.tile.matmul(av_tile, b_mat)
                out_store: pl.Tensor[[17, 64], pl.FP32] = pl.store(y_tile, [0, 0], ret0_out)
                return out_store

            @pl.function
            def main(self, a: pl.Tensor[[17, 128], pl.FP16], b: pl.Tensor[[128, 64], pl.FP16]):
                ret0_out: pl.Tensor[[17, 64], pl.FP32] = pl.create_tensor([17, 64], dtype=pl.FP32)
                _y: pl.Tensor[[17, 64], pl.FP32] = self.main_incore_0(a, b, ret0_out)

        _assert_convert_equal(Before, Expected)

    @pytest.mark.parametrize(
        ("name", "dtype", "cols", "boxed_cols"),
        [
            # FP32 `Mat` boxes 8 columns, so 17 clears Mat's own rule at 24 -- and is
            # then rejected again at `Right`, which boxes 16. 24 is the case that
            # separates the two: legal where it is loaded, illegal one op later.
            ("fp32_odd", DataType.FP32, 17, 32),
            ("fp32_mat_aligned_only", DataType.FP32, 24, 32),
            ("fp16_odd", DataType.FP16, 17, 32),
            ("already_boxed", DataType.FP32, 64, 64),
        ],
    )
    def test_matmul_rhs_n_axis_is_boxed(self, name, dtype, cols, boxed_cols):
        """An unaligned matmul N loads a whole number of NZ fractal boxes.

        The mirror of the M rule: only the *physical* extent is constrained, and
        N's padded cells land outside the result's valid region, so nothing reads
        them. The granularity is not the loaded space's column box alone --
        ``InferTileMemorySpace`` promotes the right operand from ``Mat`` on to
        ``Right``, which boxes the same fractal under the opposite ``slayout``
        and so swaps the row and column granularities (fp32: ``Mat`` is 16x8,
        ``Right`` is 8x16). ``fp32_mat_aligned_only`` pins exactly that: 24
        satisfies ``Mat`` and is still rejected at ``Right``.

        The left operand's rows are already whole boxes here, so the M rule
        leaves it alone and the two axes stay independently observable.
        """
        lhs_shape = [32, 128]
        rhs_shape = [128, cols]
        out_shape = [32, cols]
        in_specs: list[InSpec] = [("lhs", lhs_shape, dtype), ("rhs", rhs_shape, dtype)]

        def before_body(ib, ins):
            return ib.let("y", tensor_ops.matmul(ins[0], ins[1]))

        def expected_body(ib, params):
            lhs_p, rhs_p = params
            lhs_mat = ib.let(
                "lhs_mat",
                tile_ops.load(lhs_p, [0, 0], lhs_shape, lhs_shape, target_memory=MemorySpace.Mat),
            )
            rhs_mat = ib.let(
                "rhs_mat",
                tile_ops.load(rhs_p, [0, 0], [128, boxed_cols], rhs_shape, target_memory=MemorySpace.Mat),
            )
            return ib.let("y_tile", tile_ops.matmul(lhs_mat, rhs_mat))

        before = _make_before(in_specs=in_specs, out_shape=out_shape, out_dtype=dtype, body=before_body)
        expected = _make_expected(
            in_specs=in_specs, out_shape=out_shape, out_dtype=dtype, body=expected_body, preload=False
        )
        _assert_convert_equal(before, expected)

    def test_matmul_rhs_reached_through_set_validshape_is_n_boxed(self):
        """The N rule reaches the Phase-1 entry load too, like the M rule.

        ``tensor.set_validshape`` propagates the Mat demand back to the parameter,
        whose load the entry loop emits rather than ``BridgeInputSpaces`` or
        ``HandleConsumerDrivenLoad``. All three sites read the same resolved
        (alignment, axis) pair, so a right operand reaching the matmul this way
        is boxed exactly as a bare one is.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[32, 128], pl.FP16],
                b: pl.Tensor[[128, 17], pl.FP16],
                ret0_out: pl.Out[pl.Tensor[[32, 17], pl.FP32]],
            ) -> pl.Tensor[[32, 17], pl.FP32]:
                bv: pl.Tensor[[128, 17], pl.FP16] = pl.tensor.set_validshape(b, 128, 17)
                y: pl.Tensor[[32, 17], pl.FP32] = pl.matmul(a, bv, out_dtype=pl.FP32)
                stored_output = pl.assemble(ret0_out, y, [0, 0])
                return stored_output

            @pl.function
            def main(self, a: pl.Tensor[[32, 128], pl.FP16], b: pl.Tensor[[128, 17], pl.FP16]):
                ret0_out = pl.create_tensor([32, 17], dtype=pl.FP32)
                _y: pl.Tensor[[32, 17], pl.FP32] = self.main_incore_0(a, b, ret0_out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[32, 128], pl.FP16],
                b: pl.Tensor[[128, 17], pl.FP16],
                ret0_out: pl.Out[pl.Tensor[[32, 17], pl.FP32]],
            ) -> pl.Tensor[[32, 17], pl.FP32]:
                # 17 columns allocated as two whole boxes; valid_shape keeps the
                # true extent, so the store still writes exactly 17 columns.
                b_mat: pl.Tile[[128, 32], pl.FP16, pl.MemorySpace.Mat] = pl.load(
                    b, [0, 0], [128, 32], [128, 17], target_memory=pl.MemorySpace.Mat
                )
                bv_tile = pl.tile.set_validshape(b_mat, 128, 17)
                a_mat: pl.Tile[[32, 128], pl.FP16, pl.MemorySpace.Mat] = pl.load(
                    a, [0, 0], [32, 128], [32, 128], target_memory=pl.MemorySpace.Mat
                )
                y_tile = pl.tile.matmul(a_mat, bv_tile)
                out_store: pl.Tensor[[32, 17], pl.FP32] = pl.store(y_tile, [0, 0], ret0_out)
                return out_store

            @pl.function
            def main(self, a: pl.Tensor[[32, 128], pl.FP16], b: pl.Tensor[[128, 17], pl.FP16]):
                ret0_out: pl.Tensor[[32, 17], pl.FP32] = pl.create_tensor([32, 17], dtype=pl.FP32)
                _y: pl.Tensor[[32, 17], pl.FP32] = self.main_incore_0(a, b, ret0_out)

        _assert_convert_equal(Before, Expected)

    @pytest.mark.parametrize(
        ("name", "dtype", "acc_dtype", "cols", "boxed_cols"),
        [
            # The column box holds 32 bytes' worth of elements: 16 for FP16, 32 for INT8.
            ("fp16", DataType.FP16, DataType.FP32, 17, 32),
            ("int8", DataType.INT8, DataType.INT32, 100, 128),
        ],
    )
    def test_matmul_a_trans_lhs_is_boxed_on_its_column_axis(self, name, dtype, acc_dtype, cols, boxed_cols):
        """A transposed left operand is boxed on its COLUMN axis, not its rows.

        ``a_trans`` loads the operand naturally and reinterprets it with a
        zero-copy ``tile.transpose_view``, so the loaded tile's row axis is the
        matmul's ``K`` and its *column* axis is ``M``. The box rule follows M to
        whichever axis carries it. The granularity there is the fractal-512
        column box, ``32 / sizeof(dtype)`` -- which is why the INT8 case pads to
        128 rather than to the 112 a row-axis box would give.
        """
        lhs_shape = [128, cols]
        rhs_shape = [128, 64]
        out_shape = [cols, 64]
        in_specs: list[InSpec] = [("lhs", lhs_shape, dtype), ("rhs", rhs_shape, dtype)]

        def before_body(ib, ins):
            return ib.let("y", tensor_ops.matmul(ins[0], ins[1], a_trans=True))

        def expected_body(ib, params):
            lhs_p, rhs_p = params
            lhs_mat = ib.let(
                "lhs_mat",
                tile_ops.load(lhs_p, [0, 0], [128, boxed_cols], lhs_shape, target_memory=MemorySpace.Mat),
            )
            lhs_operand = ib.let("lhs_mat_t", tile_ops.transpose_view(lhs_mat))
            rhs_mat = ib.let(
                "rhs_mat",
                tile_ops.load(rhs_p, [0, 0], rhs_shape, rhs_shape, target_memory=MemorySpace.Mat),
            )
            return ib.let("y_tile", tile_ops.matmul(lhs_operand, rhs_mat))

        before = _make_before(in_specs=in_specs, out_shape=out_shape, out_dtype=acc_dtype, body=before_body)
        expected = _make_expected(
            in_specs=in_specs, out_shape=out_shape, out_dtype=acc_dtype, body=expected_body, preload=False
        )
        _assert_convert_equal(before, expected)

    @pytest.mark.parametrize(
        ("name", "rows", "boxed_rows"),
        [
            ("single_row", 1, 16),
            ("just_over_one_box", 17, 32),
            ("mid_box", 100, 112),
        ],
    )
    def test_matmul_acc_boxes_its_accumulator_with_its_lhs(self, name, rows, boxed_rows):
        """``tensor.matmul_acc`` takes exactly ``tensor.matmul``'s M constraint.

        The same box rule binds both cube operands the M axis runs through, and
        it has to bind them *together*: ``tile.matmul_acc`` requires the
        accumulator and the product to agree on physical M, so boxing the left
        operand alone would trade one hard error for another. The accumulator is
        never loaded -- nothing but the matrix unit writes L0C -- so its
        allocation is where the demand is answered, and the narrowing rides on a
        ``tile.set_validshape`` because ``tile.create`` takes no valid extent.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[rows, 128], pl.FP16],
                b: pl.Tensor[[128, 64], pl.FP16],
                ret0_out: pl.Out[pl.Tensor[[rows, 64], pl.FP32]],
            ) -> pl.Tensor[[rows, 64], pl.FP32]:
                acc: pl.Tensor[[rows, 64], pl.FP32] = pl.create_tensor([rows, 64], dtype=pl.FP32)
                y: pl.Tensor[[rows, 64], pl.FP32] = pl.matmul_acc(acc, a, b)
                stored_output = pl.assemble(ret0_out, y, [0, 0])
                return stored_output

            @pl.function
            def main(self, a: pl.Tensor[[rows, 128], pl.FP16], b: pl.Tensor[[128, 64], pl.FP16]):
                ret0_out = pl.create_tensor([rows, 64], dtype=pl.FP32)
                _y: pl.Tensor[[rows, 64], pl.FP32] = self.main_incore_0(a, b, ret0_out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[rows, 128], pl.FP16],
                b: pl.Tensor[[128, 64], pl.FP16],
                ret0_out: pl.Out[pl.Tensor[[rows, 64], pl.FP32]],
            ) -> pl.Tensor[[rows, 64], pl.FP32]:
                # compact: the box rounds the allocation past the pitch `mad`
                # writes at (ceil(valid/16)*16), so every reader has to recompute
                # that pitch rather than derive it from the physical rows.
                acc_storage = pl.tile.create(
                    [boxed_rows, 64], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc, compact=True
                )
                acc_tile = pl.tile.set_validshape(acc_storage, rows, 64)
                a_mat: pl.Tile[[boxed_rows, 128], pl.FP16, pl.MemorySpace.Mat] = pl.load(
                    a, [0, 0], [boxed_rows, 128], [rows, 128], target_memory=pl.MemorySpace.Mat
                )
                b_mat: pl.Tile[[128, 64], pl.FP16, pl.MemorySpace.Mat] = pl.load(
                    b, [0, 0], [128, 64], [128, 64], target_memory=pl.MemorySpace.Mat
                )
                y_tile = pl.tile.matmul_acc(acc_tile, a_mat, b_mat)
                out_store: pl.Tensor[[rows, 64], pl.FP32] = pl.store(y_tile, [0, 0], ret0_out)
                return out_store

            @pl.function
            def main(self, a: pl.Tensor[[rows, 128], pl.FP16], b: pl.Tensor[[128, 64], pl.FP16]):
                ret0_out: pl.Tensor[[rows, 64], pl.FP32] = pl.create_tensor([rows, 64], dtype=pl.FP32)
                _y: pl.Tensor[[rows, 64], pl.FP32] = self.main_incore_0(a, b, ret0_out)

        _assert_convert_equal(Before, Expected)

    @pytest.mark.parametrize(
        ("name", "dtype", "acc_dtype", "cols", "boxed"),
        [
            # FP16's column box is 16, so M lands on the same 16 the accumulator
            # wants. INT8's is 32, which is the case that proves the two share
            # one alignment rather than each taking its own.
            ("fp16", DataType.FP16, DataType.FP32, 17, 32),
            ("int8", DataType.INT8, DataType.INT32, 100, 128),
        ],
    )
    def test_matmul_acc_a_trans_shares_the_operand_column_alignment(
        self, name, dtype, acc_dtype, cols, boxed
    ):
        """An ``a_trans`` accumulator adopts the operand's column granularity.

        The op requires the accumulator and the product to agree on physical M,
        but the two tiles' own box granularities differ: an Acc box is 16 rows
        for every dtype, while a transposed operand's column box is
        ``32 / sizeof(dtype)`` -- 32 for INT8. Each taking its own would give a
        128-row product and a 112-row accumulator. ``m_align_from_arg`` makes the
        accumulator adopt the left operand's, so both land on 128.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[128, cols], dtype],
                b: pl.Tensor[[128, 64], dtype],
                ret0_out: pl.Out[pl.Tensor[[cols, 64], acc_dtype]],
            ) -> pl.Tensor[[cols, 64], acc_dtype]:
                acc: pl.Tensor[[cols, 64], acc_dtype] = pl.create_tensor([cols, 64], dtype=acc_dtype)
                y: pl.Tensor[[cols, 64], acc_dtype] = pl.matmul_acc(acc, a, b, a_trans=True)
                stored_output = pl.assemble(ret0_out, y, [0, 0])
                return stored_output

            @pl.function
            def main(self, a: pl.Tensor[[128, cols], dtype], b: pl.Tensor[[128, 64], dtype]):
                ret0_out = pl.create_tensor([cols, 64], dtype=acc_dtype)
                _y: pl.Tensor[[cols, 64], acc_dtype] = self.main_incore_0(a, b, ret0_out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[128, cols], dtype],
                b: pl.Tensor[[128, 64], dtype],
                ret0_out: pl.Out[pl.Tensor[[cols, 64], acc_dtype]],
            ) -> pl.Tensor[[cols, 64], acc_dtype]:
                acc_storage = pl.tile.create(
                    [boxed, 64], dtype=acc_dtype, target_memory=pl.MemorySpace.Acc, compact=True
                )
                acc_tile = pl.tile.set_validshape(acc_storage, cols, 64)
                # M is the operand's column axis: the natural load pads there and
                # transpose_view swaps it onto the product's row axis.
                a_mat: pl.Tile[[128, boxed], dtype, pl.MemorySpace.Mat] = pl.load(
                    a, [0, 0], [128, boxed], [128, cols], target_memory=pl.MemorySpace.Mat
                )
                a_mat_t = pl.tile.transpose_view(a_mat)
                b_mat: pl.Tile[[128, 64], dtype, pl.MemorySpace.Mat] = pl.load(
                    b, [0, 0], [128, 64], [128, 64], target_memory=pl.MemorySpace.Mat
                )
                y_tile = pl.tile.matmul_acc(acc_tile, a_mat_t, b_mat)
                out_store: pl.Tensor[[cols, 64], acc_dtype] = pl.store(y_tile, [0, 0], ret0_out)
                return out_store

            @pl.function
            def main(self, a: pl.Tensor[[128, cols], dtype], b: pl.Tensor[[128, 64], dtype]):
                ret0_out: pl.Tensor[[cols, 64], acc_dtype] = pl.create_tensor([cols, 64], dtype=acc_dtype)
                _y: pl.Tensor[[cols, 64], acc_dtype] = self.main_incore_0(a, b, ret0_out)

        _assert_convert_equal(Before, Expected)

    def test_loop_carried_accumulator_seed_is_row_boxed(self):
        """A split-K accumulator reaches its matmul_acc as an ``IterArg``.

        The seed is allocated before the loop and the body accumulates into the
        carry, so the demand has to cross two hops the collector used to drop:
        an ``IterArg`` is not matched by ``As<Var>`` at the use site, and its
        link back to the seed is not an inherit-input edge. Without both, the
        seed keeps its unaligned physical rows while the boxed operand gives a
        wider product, and the op rejects the pair on physical M.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[17, 128], pl.FP16],
                b: pl.Tensor[[128, 64], pl.FP16],
                out: pl.Out[pl.Tensor[[17, 64], pl.FP32]],
            ) -> pl.Tensor[[17, 64], pl.FP32]:
                seed: pl.Tensor[[17, 64], pl.FP32] = pl.create_tensor([17, 64], dtype=pl.FP32)
                for _k, (carry,) in pl.range(2, init_values=(seed,)):
                    step: pl.Tensor[[17, 64], pl.FP32] = pl.matmul_acc(carry, a, b)
                    acc: pl.Tensor[[17, 64], pl.FP32] = pl.yield_(step)
                stored_output = pl.assemble(out, acc, [0, 0])
                return stored_output

            @pl.function
            def main(self, a: pl.Tensor[[17, 128], pl.FP16], b: pl.Tensor[[128, 64], pl.FP16]):
                main_incore_0_out = pl.create_tensor([17, 64], dtype=pl.FP32)
                _y: pl.Tensor[[17, 64], pl.FP32] = self.main_incore_0(a, b, main_incore_0_out)

        After = passes.convert_tensor_to_tile_ops()(Before)
        printed = ir.python_print(After)
        assert "pl.tile.create([32, 64]" in printed, printed
        assert "pl.tile.set_validshape(" in printed, printed
        # The operand is boxed to the same physical M, so the op's physical-M
        # agreement holds -- which is what the pass would otherwise break.
        assert "[32, 128], [17, 128]" in printed, printed

    @pytest.mark.parametrize("acc_trans_first", [False, True])
    def test_conflicting_cube_m_demands_leave_the_seed_unboxed(self, acc_trans_first):
        """Two consumers wanting different M alignments must not race.

        One buffer cannot carry two physical M extents, so this program cannot
        compile either way -- the point is *which* extent it is reported against.
        INT8 is the only dtype where the two demands differ (a plain operand's M
        box is 16, an ``a_trans`` operand's column box is 32) while both share the
        INT32 accumulator dtype, and routing one use through
        ``tensor.set_validshape`` makes that demand arrive on the seed through the
        backward propagation sweep rather than as a direct use.

        The sweep used to keep whichever demand it reached first, so the seed was
        boxed to 112 or 128 depending on statement order and the mismatch was
        reported against a shape the author never wrote. ``MergeConsumerReq`` now
        applies the same reconciliation on both paths: the disputed padding is
        dropped, and the accumulator is reported at its declared extent either way.
        """
        rows, k_dim, n_dim = 100, 128, 64

        if acc_trans_first:

            @pl.program
            class Before:
                @pl.function(type=pl.FunctionType.InCore)
                def main_incore_0(
                    self,
                    a: pl.Tensor[[rows, k_dim], pl.INT8],
                    at: pl.Tensor[[k_dim, rows], pl.INT8],
                    b: pl.Tensor[[k_dim, n_dim], pl.INT8],
                    destination: pl.Out[pl.Tensor[[rows, n_dim], pl.INT32]],
                ) -> pl.Tensor[[rows, n_dim], pl.INT32]:
                    acc: pl.Tensor[[rows, n_dim], pl.INT32] = pl.create_tensor([rows, n_dim], dtype=pl.INT32)
                    accv: pl.Tensor[[rows, n_dim], pl.INT32] = pl.tensor.set_validshape(acc, rows, n_dim)
                    y: pl.Tensor[[rows, n_dim], pl.INT32] = pl.matmul_acc(acc, at, b, a_trans=True)
                    x: pl.Tensor[[rows, n_dim], pl.INT32] = pl.matmul_acc(accv, a, b)
                    return pl.assemble(destination, pl.tensor.add(x, y), [0, 0])
        else:

            @pl.program
            class Before:
                @pl.function(type=pl.FunctionType.InCore)
                def main_incore_0(
                    self,
                    a: pl.Tensor[[rows, k_dim], pl.INT8],
                    at: pl.Tensor[[k_dim, rows], pl.INT8],
                    b: pl.Tensor[[k_dim, n_dim], pl.INT8],
                    destination: pl.Out[pl.Tensor[[rows, n_dim], pl.INT32]],
                ) -> pl.Tensor[[rows, n_dim], pl.INT32]:
                    acc: pl.Tensor[[rows, n_dim], pl.INT32] = pl.create_tensor([rows, n_dim], dtype=pl.INT32)
                    accv: pl.Tensor[[rows, n_dim], pl.INT32] = pl.tensor.set_validshape(acc, rows, n_dim)
                    x: pl.Tensor[[rows, n_dim], pl.INT32] = pl.matmul_acc(accv, a, b)
                    y: pl.Tensor[[rows, n_dim], pl.INT32] = pl.matmul_acc(acc, at, b, a_trans=True)
                    return pl.assemble(destination, pl.tensor.add(x, y), [0, 0])

        with pytest.raises(ValueError) as excinfo:
            passes.convert_tensor_to_tile_ops()(Before)
        message = str(excinfo.value)
        # The seed keeps its declared extent in both orders; only the operand it
        # is measured against differs, and each call names its own.
        assert f"acc M={rows}" in message, message

    def test_mixed_kernel_vec_btrans_moves_to_mat_then_views(self):
        """A Vec compute result (add) feeding a b_trans=True 2D matmul is bridged to Mat
        via a NATURAL tile.move, then transposed by a zero-copy tile.transpose_view — NOT
        a real tile.transpose (ttrans).

        The Vec tile cannot carry the col_major layout a view needs (and a col_major Vec
        tile is not V2C-pushable on a2a3), so the operand is moved to Mat in its original
        shape first and reinterpreted as its transpose on the Mat side. Saves the extra
        UB transpose a real ttrans would cost.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[16, 64], pl.FP32],
                b0: pl.Tensor[[128, 64], pl.FP32],
                b1: pl.Tensor[[128, 64], pl.FP32],
                ret0_out: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                bt: pl.Tensor[[128, 64], pl.FP32] = pl.add(b0, b1)  # Vec compute result
                y: pl.Tensor[[16, 128], pl.FP32] = pl.matmul(a, bt, b_trans=True, out_dtype=pl.FP32)
                stored_output = pl.assemble(ret0_out, y, [0, 0])
                return stored_output

            @pl.function
            def main(
                self,
                a: pl.Tensor[[16, 64], pl.FP32],
                b0: pl.Tensor[[128, 64], pl.FP32],
                b1: pl.Tensor[[128, 64], pl.FP32],
            ):
                ret0_out = pl.create_tensor([16, 128], dtype=pl.FP32)
                _y: pl.Tensor[[16, 128], pl.FP32] = self.main_incore_0(a, b0, b1, ret0_out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[16, 64], pl.FP32],
                b0: pl.Tensor[[128, 64], pl.FP32],
                b1: pl.Tensor[[128, 64], pl.FP32],
                ret0_out: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                # add operands load naturally to Vec; the add stays in Vec.
                b0_vec: pl.Tile[[128, 64], pl.FP32] = pl.load(b0, [0, 0], [128, 64], [128, 64])
                b1_vec: pl.Tile[[128, 64], pl.FP32] = pl.load(b1, [0, 0], [128, 64], [128, 64])
                bt_vec: pl.Tile[[128, 64], pl.FP32, pl.MemorySpace.Vec] = pl.tile.add(b0_vec, b1_vec)
                # a loads natural to Mat; the Vec add result is moved to Mat in its
                # natural shape, then reinterpreted as its transpose via a zero-copy view.
                a_mat: pl.Tile[[16, 64], pl.FP32, pl.MemorySpace.Mat] = pl.load(
                    a, [0, 0], [16, 64], [16, 64], target_memory=pl.MemorySpace.Mat
                )
                bt_mat: pl.Tile[[128, 64], pl.FP32, pl.MemorySpace.Mat] = pl.tile.move(
                    bt_vec, target_memory=pl.MemorySpace.Mat
                )
                bt_mat_t = pl.tile.transpose_view(bt_mat)  # NZ->ZN [64, 128]
                y_tile: pl.Tile[[16, 128], pl.FP32, pl.MemorySpace.Acc] = pl.tile.matmul(a_mat, bt_mat_t)
                out_store: pl.Tensor[[16, 128], pl.FP32] = pl.store(y_tile, [0, 0], ret0_out)
                return out_store

            @pl.function
            def main(
                self,
                a: pl.Tensor[[16, 64], pl.FP32],
                b0: pl.Tensor[[128, 64], pl.FP32],
                b1: pl.Tensor[[128, 64], pl.FP32],
            ):
                ret0_out: pl.Tensor[[16, 128], pl.FP32] = pl.create_tensor([16, 128], dtype=pl.FP32)
                _y: pl.Tensor[[16, 128], pl.FP32] = self.main_incore_0(a, b0, b1, ret0_out)

        After = passes.convert_tensor_to_tile_ops()(Before)
        _assert_convert_output_equal(After, Expected)

    @pytest.mark.parametrize("dtype", [pl.BF16, pl.FP8E4M3FN])
    def test_set_validshape_operand_loads_straight_to_mat(self, dtype):
        """A matmul operand wrapped in tensor.set_validshape still loads straight to Mat (#2227).

        ``tensor.set_validshape`` is pure metadata over the input's storage, so the
        matmul's Mat requirement must propagate back through it to the load-like
        producer. Without that back-propagation the operand materialises in Vec and
        needs a tile.move to Mat — a vector->cube boundary that flips the otherwise
        pure-CUBE InCore scope to MIXED, making ExpandMixedKernel split it into an
        AIC/AIV pair.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a_src: pl.Tensor[[16, 64], dtype],
                b: pl.Tensor[[64, 64], dtype],
                ret0_out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                a: pl.Tensor[[16, 64], dtype] = pl.slice(a_src, [16, 64], [0, 0])
                av: pl.Tensor[[16, 64], dtype] = pl.set_validshape(a, 8, 64)
                y: pl.Tensor[[16, 64], pl.FP32] = pl.matmul(av, b, out_dtype=pl.FP32)
                stored_output = pl.assemble(ret0_out, y, [0, 0])
                return stored_output

            @pl.function
            def main(
                self,
                a_src: pl.Tensor[[16, 64], dtype],
                b: pl.Tensor[[64, 64], dtype],
            ):
                ret0_out = pl.create_tensor([16, 64], dtype=pl.FP32)
                _y: pl.Tensor[[16, 64], pl.FP32] = self.main_incore_0(a_src, b, ret0_out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a_src: pl.Tensor[[16, 64], dtype],
                b: pl.Tensor[[64, 64], dtype],
                ret0_out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                # Consumer-driven: the Mat demand reaches the slice THROUGH
                # set_validshape, so no Vec load + tile.move(Mat) bridge appears.
                a_mat: pl.Tile[[16, 64], dtype, pl.MemorySpace.Mat] = pl.load(
                    a_src, [0, 0], [16, 64], [16, 64], target_memory=pl.MemorySpace.Mat
                )
                av_mat = pl.tile.set_validshape(a_mat, 8, 64)
                b_mat: pl.Tile[[64, 64], dtype, pl.MemorySpace.Mat] = pl.load(
                    b, [0, 0], [64, 64], [64, 64], target_memory=pl.MemorySpace.Mat
                )
                y_tile: pl.Tile[[16, 64], pl.FP32, pl.MemorySpace.Acc] = pl.tile.matmul(av_mat, b_mat)
                out_store: pl.Tensor[[16, 64], pl.FP32] = pl.store(y_tile, [0, 0], ret0_out)
                return out_store

            @pl.function
            def main(
                self,
                a_src: pl.Tensor[[16, 64], dtype],
                b: pl.Tensor[[64, 64], dtype],
            ):
                ret0_out: pl.Tensor[[16, 64], pl.FP32] = pl.create_tensor([16, 64], dtype=pl.FP32)
                _y: pl.Tensor[[16, 64], pl.FP32] = self.main_incore_0(a_src, b, ret0_out)

        After = passes.convert_tensor_to_tile_ops()(Before)
        _assert_convert_output_equal(After, Expected)

    def test_shared_kv_one_load_two_matmuls_b_trans(self):
        """A single sliced KV feeding a b_trans=True and a b_trans=False matmul lowers
        to ONE GM->L1 load + ONE zero-copy tile.transpose_view view, not two loads (#1776).

        ``kv`` is a tensor.slice consumed by both matmuls, so the consumer-driven
        loader emits a single natural Mat load; the b_trans=True (QK) use reinterprets
        it via tile.transpose_view (NZ<->ZN) aliasing the same buffer, while the
        b_trans=False (PV) use reads the natural tile directly.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                q: pl.Tensor[[16, 64], pl.BF16],
                p: pl.Tensor[[16, 64], pl.BF16],
                kv_src: pl.Tensor[[128, 64], pl.BF16],
                ret0_out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                kv: pl.Tensor[[64, 64], pl.BF16] = pl.slice(kv_src, [64, 64], [0, 0])
                qk: pl.Tensor[[16, 64], pl.FP32] = pl.matmul(q, kv, b_trans=True, out_dtype=pl.FP32)
                pv: pl.Tensor[[16, 64], pl.FP32] = pl.matmul(p, kv, out_dtype=pl.FP32)
                out: pl.Tensor[[16, 64], pl.FP32] = pl.add(qk, pv)
                stored_output = pl.assemble(ret0_out, out, [0, 0])
                return stored_output

            @pl.function
            def main(
                self,
                q: pl.Tensor[[16, 64], pl.BF16],
                p: pl.Tensor[[16, 64], pl.BF16],
                kv_src: pl.Tensor[[128, 64], pl.BF16],
            ):
                ret0_out = pl.create_tensor([16, 64], dtype=pl.FP32)
                _out: pl.Tensor[[16, 64], pl.FP32] = self.main_incore_0(q, p, kv_src, ret0_out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                q: pl.Tensor[[16, 64], pl.BF16],
                p: pl.Tensor[[16, 64], pl.BF16],
                kv_src: pl.Tensor[[128, 64], pl.BF16],
                ret0_out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                # The sliced kv loads ONCE to Mat (consumer-driven), shared by both matmuls.
                kv_tile: pl.Tile[[64, 64], pl.BF16, pl.MemorySpace.Mat] = pl.load(
                    kv_src, [0, 0], [64, 64], [64, 64], target_memory=pl.MemorySpace.Mat
                )
                q_mat: pl.Tile[[16, 64], pl.BF16, pl.MemorySpace.Mat] = pl.load(
                    q, [0, 0], [16, 64], [16, 64], target_memory=pl.MemorySpace.Mat
                )
                # b_trans=True reinterprets the SAME kv buffer in place (NZ<->ZN).
                kv_tile_t = pl.tile.transpose_view(kv_tile)
                qk_tile: pl.Tile[[16, 64], pl.FP32, pl.MemorySpace.Acc] = pl.tile.matmul(q_mat, kv_tile_t)
                p_mat: pl.Tile[[16, 64], pl.BF16, pl.MemorySpace.Mat] = pl.load(
                    p, [0, 0], [16, 64], [16, 64], target_memory=pl.MemorySpace.Mat
                )
                # b_trans=False reads the natural kv tile directly.
                pv_tile: pl.Tile[[16, 64], pl.FP32, pl.MemorySpace.Acc] = pl.tile.matmul(p_mat, kv_tile)
                out_tile = pl.tile.add(qk_tile, pv_tile)
                out_store: pl.Tensor[[16, 64], pl.FP32] = pl.store(out_tile, [0, 0], ret0_out)
                return out_store

            @pl.function
            def main(
                self,
                q: pl.Tensor[[16, 64], pl.BF16],
                p: pl.Tensor[[16, 64], pl.BF16],
                kv_src: pl.Tensor[[128, 64], pl.BF16],
            ):
                ret0_out: pl.Tensor[[16, 64], pl.FP32] = pl.create_tensor([16, 64], dtype=pl.FP32)
                _out: pl.Tensor[[16, 64], pl.FP32] = self.main_incore_0(q, p, kv_src, ret0_out)

        After = passes.convert_tensor_to_tile_ops()(Before)
        _assert_convert_output_equal(After, Expected)

    def test_matmul_acc_conversion(self):
        """tensor.matmul + tensor.matmul_acc -> tile.matmul + tile.matmul_acc.

        Verifies that tensor.matmul_acc is converted to tile.matmul_acc,
        with lhs/rhs loaded to Mat space and acc passed through from matmul result.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                lhs: pl.Tensor[[16, 128], pl.FP32],
                rhs: pl.Tensor[[128, 64], pl.FP32],
                ret0__out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                acc: pl.Tensor[[16, 64], pl.FP32] = pl.matmul(lhs, rhs)
                result: pl.Tensor[[16, 64], pl.FP32] = pl.matmul_acc(acc, lhs, rhs)
                stored_output = pl.assemble(ret0__out, result, [0, 0])
                return stored_output

            @pl.function
            def main(
                self,
                lhs: pl.Tensor[[16, 128], pl.FP32],
                rhs: pl.Tensor[[128, 64], pl.FP32],
            ):
                ret0__out = pl.create_tensor([16, 64], dtype=pl.FP32)
                _result: pl.Tensor[[16, 64], pl.FP32] = self.main_incore_0(lhs, rhs, ret0__out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                lhs: pl.Tensor[[16, 128], pl.FP32],
                rhs: pl.Tensor[[128, 64], pl.FP32],
                ret0__out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat = pl.load(lhs, [0, 0], [16, 128], [16, 128], target_memory=pl.Mem.Mat)
                rhs_mat = pl.load(rhs, [0, 0], [128, 64], [128, 64], target_memory=pl.Mem.Mat)
                acc__tile = pl.tile.matmul(lhs_mat, rhs_mat)
                lhs_mat_1 = pl.load(lhs, [0, 0], [16, 128], [16, 128], target_memory=pl.Mem.Mat)
                rhs_mat_1 = pl.load(rhs, [0, 0], [128, 64], [128, 64], target_memory=pl.Mem.Mat)
                result__tile = pl.tile.matmul_acc(acc__tile, lhs_mat_1, rhs_mat_1)
                ret0__store = pl.store(result__tile, [0, 0], ret0__out)
                return ret0__store

            @pl.function
            def main(
                self,
                lhs: pl.Tensor[[16, 128], pl.FP32],
                rhs: pl.Tensor[[128, 64], pl.FP32],
            ):
                ret0__out = pl.create_tensor([16, 64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                _result = self.main_incore_0(lhs, rhs, ret0__out)

        After = passes.convert_tensor_to_tile_ops()(Before)
        _assert_convert_output_equal(After, Expected)

    @pytest.mark.parametrize(("lhs_dtype", "rhs_dtype"), _MX_FP8_PAIRS)
    def test_tensor_matmul_mx_carries_each_operand_dtype(self, lhs_dtype, rhs_dtype):
        """tensor.matmul_mx -> tile.matmul_mx keeps each operand's own FP8 format.

        A5 MX picks its format per side, so a mixed pair must stay mixed across the
        bridge: nothing on the path may coerce an E5M2 operand to E4M3 (or the
        reverse) to make the two sides agree. The shape is multi-block on every axis
        (M = 2x16, N = 3x32, K = 4x64 = 8 MX groups) so a pair-dependent regression
        cannot hide behind a single-block case.

        All four tensors in this program are fully valid, so the lowering must
        load the full operand windows.
        """
        m, k, n = 32, 256, 96
        groups = k // 32

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[m, k], lhs_dtype],
                a_s: pl.Tensor[[m, groups], pl.FP8E8M0, pl.MX_A_ZZ],
                b: pl.Tensor[[k, n], rhs_dtype],
                b_s: pl.Tensor[[groups, n], pl.FP8E8M0, pl.MX_B_NN],
            ) -> pl.Tensor[[m, n], pl.FP32]:
                out: pl.Tensor[[m, n], pl.FP32] = pl.matmul_mx(a, a_s, b, b_s)
                return out

            @pl.function
            def main(
                self,
                a: pl.Tensor[[m, k], lhs_dtype],
                a_s: pl.Tensor[[m, groups], pl.FP8E8M0, pl.MX_A_ZZ],
                b: pl.Tensor[[k, n], rhs_dtype],
                b_s: pl.Tensor[[groups, n], pl.FP8E8M0, pl.MX_B_NN],
            ):
                _out: pl.Tensor[[m, n], pl.FP32] = self.main_incore_0(a, a_s, b, b_s)

        after = passes.convert_tensor_to_tile_ops()(Before)
        incore = _require_function(after, "main_incore_0")
        assert _find_calls_to(incore, "tensor.matmul_mx") == []
        (matmul,) = _find_calls_to(incore, "tile.matmul_mx")

        # Every operand reaches the tile op as a tile (_as_tile_type asserts it).
        operands = [_as_tile_type(arg.type) for arg in matmul.args]
        lhs_t, lhs_scale_t, rhs_t, rhs_scale_t = operands
        # The two emitted data tiles each spell the dtype their Tensor operand declared.
        assert lhs_t.dtype == lhs_dtype
        assert rhs_t.dtype == rhs_dtype
        assert lhs_scale_t.dtype == DataType.FP8E8M0
        assert rhs_scale_t.dtype == DataType.FP8E8M0
        result = _as_tile_type(matmul.type)
        assert result.dtype == DataType.FP32
        assert _static_extents(result) == [m, n]
        # Shapes are carried through, and valid == physical on every operand.
        assert _static_extents(lhs_t) == [m, k]
        assert _static_extents(rhs_t) == [k, n]
        assert _static_extents(lhs_scale_t) == [m, groups]
        assert _static_extents(rhs_scale_t) == [groups, n]
        for operand in operands:
            valid: list[int] = []
            for dim in operand.get_effective_tile_view().valid_shape:
                assert isinstance(dim, ir.ConstInt), f"expected a static valid extent, got {dim}"
                valid.append(dim.value)
            assert valid == _static_extents(operand)

    def test_dump_vars_attr_preserved_through_call_site_update(self):
        """Regression: ``pl.dump_tag`` on an orchestration call must survive the
        output-appending rewrite.

        When the InCore callee gains a new ``Out`` param, the
        call-site rewrite (``CallSiteUpdateMutator``) rebuilds the ``Call`` with
        the extra arg. Previously it routed through a ``Call`` ctor that
        default-inits ``attrs_`` to empty, silently dropping ``dump_vars`` so the
        dumped tensor never reached the device manifest. The rewrite must copy
        ``attrs_`` verbatim.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                lhs: pl.Tensor[[16, 128], pl.FP32],
                rhs: pl.Tensor[[128, 64], pl.FP32],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                result: pl.Tensor[[16, 64], pl.FP32] = pl.matmul(lhs, rhs)
                return result

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                lhs: pl.Tensor[[16, 128], pl.FP32],
                rhs: pl.Tensor[[128, 64], pl.FP32],
            ):
                pl.dump_tag(lhs)
                _result: pl.Tensor[[16, 64], pl.FP32] = self.main_incore_0(lhs, rhs)

        # Sanity: the dump tag rides the orchestration call before the pass.
        before_main = Before.get_function("main")
        assert before_main is not None
        before_call = _find_first_call_to(before_main, "main_incore_0")
        assert before_call is not None
        assert {v.name_hint for v in before_call.attrs["dump_vars"]} == {"lhs"}

        After = passes.convert_tensor_to_tile_ops()(Before)

        # The call gains the ``ret0__out`` arg, but its dump_vars attr must
        # survive the rewrite.
        after_main = After.get_function("main")
        assert after_main is not None
        after_call = _find_first_call_to(after_main, "main_incore_0")
        assert after_call is not None
        assert "dump_vars" in after_call.attrs
        assert {v.name_hint for v in after_call.attrs["dump_vars"]} == {"lhs"}

    def test_matmul_nd_dispatches_to_batch_matmul(self):
        """tensor.matmul with any operand of rank > 2 must lower to tile.batch_matmul.

        Verifies the rank-based dispatch in RegisterMatmulOps: a 2D lhs and a 3D
        rhs (the typical MoE expert weight pattern) produces tile.batch_matmul,
        not tile.matmul. b_trans=True is propagated to the rhs load via the
        existing InputSpaceReq mechanism.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                lhs: pl.Tensor[[16, 128], pl.BF16],
                rhs: pl.Tensor[[1, 64, 128], pl.BF16],
                ret0__out: pl.Out[pl.Tensor[[1, 16, 64], pl.FP32]],
            ) -> pl.Tensor[[1, 16, 64], pl.FP32]:
                y: pl.Tensor[[1, 16, 64], pl.FP32] = pl.matmul(lhs, rhs, b_trans=True, out_dtype=pl.FP32)
                stored_output = pl.assemble(ret0__out, y, [0, 0, 0])
                return stored_output

            @pl.function
            def main(
                self,
                lhs: pl.Tensor[[16, 128], pl.BF16],
                rhs: pl.Tensor[[1, 64, 128], pl.BF16],
            ):
                ret0__out = pl.create_tensor([1, 16, 64], dtype=pl.FP32)
                _result: pl.Tensor[[1, 16, 64], pl.FP32] = self.main_incore_0(lhs, rhs, ret0__out)

        # The rank dispatch picks tile.batch_matmul for the whole chain (no plain
        # tile.matmul). The b_trans operand is a NATURAL load
        # followed by a zero-copy tile.transpose_view, not a transpose-at-load.
        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                lhs: pl.Tensor[[16, 128], pl.BF16],
                rhs: pl.Tensor[[1, 64, 128], pl.BF16],
                ret0__out: pl.Out[pl.Tensor[[1, 16, 64], pl.FP32]],
            ) -> pl.Tensor[[1, 16, 64], pl.FP32]:
                lhs_mat = pl.load(lhs, [0, 0], [16, 128], [16, 128], target_memory=pl.Mem.Mat)
                rhs_mat = pl.load(rhs, [0, 0, 0], [1, 64, 128], [1, 64, 128], target_memory=pl.Mem.Mat)
                rhs_mat_t: pl.Tile[
                    [1, 128, 64],
                    pl.BF16,
                    pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.col_major),
                ] = pl.tile.transpose_view(rhs_mat)
                y__tile = pl.tile.batch_matmul(lhs_mat, rhs_mat_t)
                ret0__store = pl.store(y__tile, [0, 0, 0], ret0__out)
                return ret0__store

            @pl.function
            def main(
                self,
                lhs: pl.Tensor[[16, 128], pl.BF16],
                rhs: pl.Tensor[[1, 64, 128], pl.BF16],
            ):
                ret0__out = pl.create_tensor([1, 16, 64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                _result = self.main_incore_0(lhs, rhs, ret0__out)

        After = passes.convert_tensor_to_tile_ops()(Before)
        _assert_convert_output_equal(After, Expected)

    def test_nd_batch_matmul_b_trans_slice_uses_transpose_view(self):
        """A SLICE of a 3D tensor fed to a b_trans matmul (-> tile.batch_matmul) lowers
        the operand to a NATURAL load followed by a zero-copy
        tile.transpose_view, NOT a transpose-at-load.

        Covers the dsv4 proj_a slice case (#1776) under the migrated transpose_view
        path: the b_trans rhs arrives as a natural [1, 64, 128] load that a
        tile.transpose_view reinterprets to [1, 128, 64] before feeding
        tile.batch_matmul, so the math stays a @ b^T with no data copy.
        """

        in_specs: list[InSpec] = [("lhs", [16, 128], DataType.BF16), ("rhs_src", [2, 64, 128], DataType.BF16)]

        def before_body(ib, ins):
            lhs, rhs_src = ins
            # 3D slice (consumer-driven load) used as the b_trans operand of an ND matmul.
            rhs = ib.let("rhs", tensor_ops.slice(rhs_src, [1, 64, 128], [0, 0, 0]))
            return ib.let("y", tensor_ops.matmul(lhs, rhs, b_trans=True, out_dtype=DataType.FP32))

        before = _make_before(
            in_specs=in_specs, out_shape=[1, 16, 64], out_dtype=DataType.FP32, body=before_body
        )
        After = passes.convert_tensor_to_tile_ops()(before)
        incore = After.get_function("main_incore_0")
        assert incore is not None

        # ND path uses a zero-copy transpose_view to realize b_trans.
        counts = _count_calls(incore, {"tile.transpose_view"})
        assert counts["tile.transpose_view"] == 1, "ND batch_matmul b_trans must use a tile.transpose_view"

        # The transpose_view consumes a natural [1, 64, 128] load and produces the
        # [1, 128, 64] view that feeds tile.batch_matmul.
        view = _find_first_call_to(incore, "tile.transpose_view")
        assert view is not None, "expected tile.transpose_view for the b_trans operand"
        view_src = view.args[0].type
        assert isinstance(view_src, ir.TileType)
        src_shape = [d.value for d in view_src.shape if isinstance(d, ir.ConstInt)]
        assert src_shape == [1, 64, 128], (
            f"transpose_view source must be the natural load [1,64,128], got {src_shape}"
        )

        bmm = _find_first_call_to(incore, "tile.batch_matmul")
        assert bmm is not None, "expected tile.batch_matmul for ND operands"
        rhs_tile = bmm.args[1].type
        assert isinstance(rhs_tile, ir.TileType)
        assert all(isinstance(d, ir.ConstInt) for d in rhs_tile.shape)
        rhs_shape = [d.value for d in rhs_tile.shape if isinstance(d, ir.ConstInt)]
        assert rhs_shape == [1, 128, 64], f"rhs view must be [1,128,64], got {rhs_shape}"

    def test_matmul_acc_nd_dispatches_to_batch_matmul_acc(self):
        """tensor.matmul_acc with ND operands lowers to tile.batch_matmul_acc.

        Mirrors the matmul ND dispatch: ND acc + ND lhs/rhs combinations should
        select the batched accumulating tile op so the downstream FlattenTileNdTo2D
        can unroll consistently.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                lhs: pl.Tensor[[16, 128], pl.BF16],
                rhs0: pl.Tensor[[1, 64, 128], pl.BF16],
                rhs1: pl.Tensor[[1, 64, 128], pl.BF16],
                ret0__out: pl.Out[pl.Tensor[[1, 16, 64], pl.FP32]],
            ) -> pl.Tensor[[1, 16, 64], pl.FP32]:
                acc: pl.Tensor[[1, 16, 64], pl.FP32] = pl.matmul(lhs, rhs0, b_trans=True, out_dtype=pl.FP32)
                result: pl.Tensor[[1, 16, 64], pl.FP32] = pl.matmul_acc(acc, lhs, rhs1, b_trans=True)
                stored_output = pl.assemble(ret0__out, result, [0, 0, 0])
                return stored_output

            @pl.function
            def main(
                self,
                lhs: pl.Tensor[[16, 128], pl.BF16],
                rhs0: pl.Tensor[[1, 64, 128], pl.BF16],
                rhs1: pl.Tensor[[1, 64, 128], pl.BF16],
            ):
                ret0__out = pl.create_tensor([1, 16, 64], dtype=pl.FP32)
                _result: pl.Tensor[[1, 16, 64], pl.FP32] = self.main_incore_0(lhs, rhs0, rhs1, ret0__out)

        # ND acc + ND lhs/rhs select the batched accumulating tile op: the matmul
        # becomes tile.batch_matmul and the matmul_acc becomes tile.batch_matmul_acc.
        # Each b_trans operand is a natural load + zero-copy tile.transpose_view.
        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                lhs: pl.Tensor[[16, 128], pl.BF16],
                rhs0: pl.Tensor[[1, 64, 128], pl.BF16],
                rhs1: pl.Tensor[[1, 64, 128], pl.BF16],
                ret0__out: pl.Out[pl.Tensor[[1, 16, 64], pl.FP32]],
            ) -> pl.Tensor[[1, 16, 64], pl.FP32]:
                lhs_mat = pl.load(lhs, [0, 0], [16, 128], [16, 128], target_memory=pl.Mem.Mat)
                rhs0_mat = pl.load(rhs0, [0, 0, 0], [1, 64, 128], [1, 64, 128], target_memory=pl.Mem.Mat)
                rhs0_mat_t: pl.Tile[
                    [1, 128, 64],
                    pl.BF16,
                    pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.col_major),
                ] = pl.tile.transpose_view(rhs0_mat)
                acc__tile = pl.tile.batch_matmul(lhs_mat, rhs0_mat_t)
                lhs_mat_1 = pl.load(lhs, [0, 0], [16, 128], [16, 128], target_memory=pl.Mem.Mat)
                rhs1_mat = pl.load(rhs1, [0, 0, 0], [1, 64, 128], [1, 64, 128], target_memory=pl.Mem.Mat)
                rhs1_mat_t: pl.Tile[
                    [1, 128, 64],
                    pl.BF16,
                    pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.col_major),
                ] = pl.tile.transpose_view(rhs1_mat)
                result__tile = pl.tile.batch_matmul_acc(acc__tile, lhs_mat_1, rhs1_mat_t)
                ret0__store = pl.store(result__tile, [0, 0, 0], ret0__out)
                return ret0__store

            @pl.function
            def main(
                self,
                lhs: pl.Tensor[[16, 128], pl.BF16],
                rhs0: pl.Tensor[[1, 64, 128], pl.BF16],
                rhs1: pl.Tensor[[1, 64, 128], pl.BF16],
            ):
                ret0__out = pl.create_tensor([1, 16, 64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                _result = self.main_incore_0(lhs, rhs0, rhs1, ret0__out)

        After = passes.convert_tensor_to_tile_ops()(Before)
        _assert_convert_output_equal(After, Expected)

    def test_assemble_tile_tile_then_cast_conversion(self):
        """tensor.create + tensor.assemble(tile,tile) + tensor.cast must not crash.

        Regression test: tensor.create → tile.create, so the subsequent
        tensor.assemble sees both args as tiles → tile.assemble (stays TileType).
        The following tensor.cast then sees a tile input and converts to tile.cast
        without error.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[1, 32], pl.FP32],
                b: pl.Tensor[[1, 32], pl.FP32],
                ret0__out: pl.Out[pl.Tensor[[1, 64], pl.BF16]],
            ) -> pl.Tensor[[1, 64], pl.BF16]:
                t: pl.Tensor[[1, 64], pl.FP32] = pl.create_tensor([1, 64], dtype=pl.FP32)
                t_1: pl.Tensor[[1, 64], pl.FP32] = pl.assemble(t, a, [0, 0])
                t_2: pl.Tensor[[1, 64], pl.FP32] = pl.assemble(t_1, b, [0, 32])
                out: pl.Tensor[[1, 64], pl.BF16] = pl.cast(t_2, target_type=pl.BF16)
                stored_output = pl.assemble(ret0__out, out, [0, 0])
                return stored_output

            @pl.function
            def main(
                self,
                a: pl.Tensor[[1, 32], pl.FP32],
                b: pl.Tensor[[1, 32], pl.FP32],
            ):
                ret0__out = pl.create_tensor([1, 64], dtype=pl.BF16)
                _out: pl.Tensor[[1, 64], pl.BF16] = self.main_incore_0(a, b, ret0__out)

        # tensor.create -> tile.create, so the assembles see tile args and stay tiles
        # (tile.assemble), and the trailing tensor.cast over a tile becomes tile.cast.
        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[1, 32], pl.FP32],
                b: pl.Tensor[[1, 32], pl.FP32],
                ret0__out: pl.Out[pl.Tensor[[1, 64], pl.BF16]],
            ) -> pl.Tensor[[1, 64], pl.BF16]:
                t__tile = pl.tile.create([1, 64], dtype=pl.FP32)
                assemble_src = pl.load(a, [0, 0], [1, 32], [1, 32], target_memory=pl.Mem.Vec)
                t_1__tile = pl.tile.assemble(t__tile, assemble_src, [0, 0])
                assemble_src_1 = pl.load(b, [0, 0], [1, 32], [1, 32], target_memory=pl.Mem.Vec)
                t_2__tile = pl.tile.assemble(t_1__tile, assemble_src_1, [0, 32])
                out__tile = pl.tile.cast(t_2__tile, target_type=pl.BF16, mode="round")
                ret0__store = pl.store(out__tile, [0, 0], ret0__out)
                return ret0__store

            @pl.function
            def main(
                self,
                a: pl.Tensor[[1, 32], pl.FP32],
                b: pl.Tensor[[1, 32], pl.FP32],
            ):
                ret0__out = pl.create_tensor([1, 64], dtype=pl.BF16, layout=pl.TensorLayout.ND)
                _out = self.main_incore_0(a, b, ret0__out)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_returned_assemble_loop_naive_conversion(self):
        """ConvertTensorToTileOps rewrites assemble loop to store loop with Out param.

        The tensor.assemble inside the loop is converted to tile.store, and the
        Out param becomes the iter-arg init value (dead tensor.create is removed).
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(self, x: pl.Tensor[[1, 32], pl.FP32]) -> pl.Tensor[[1, 64], pl.FP32]:
                buf: pl.Tensor[[1, 64], pl.FP32] = pl.create_tensor([1, 64], dtype=pl.FP32)
                for i, (acc,) in pl.range(2, init_values=(buf,)):
                    off: pl.Scalar[pl.INDEX] = i * 32
                    chunk: pl.Tensor[[1, 32], pl.FP32] = pl.slice(x, [1, 32], [0, 0])
                    acc_next: pl.Tensor[[1, 64], pl.FP32] = pl.assemble(acc, chunk, [0, off])
                    result = pl.yield_(acc_next)
                return result

            @pl.function
            def main(self, x: pl.Tensor[[1, 32], pl.FP32]) -> pl.Tensor[[1, 64], pl.FP32]:
                y: pl.Tensor[[1, 64], pl.FP32] = self.main_incore_0(x)
                return y

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[1, 32], pl.FP32],
                ret0__out: pl.Out[pl.Tensor[[1, 64], pl.FP32]],
            ) -> pl.Tensor[[1, 64], pl.FP32]:
                for i, (acc,) in pl.range(2, init_values=(ret0__out,)):
                    off: pl.Scalar[pl.INDEX] = i * 32
                    chunk__tile = pl.load(x, [0, 0], [1, 32], [1, 32], target_memory=pl.MemorySpace.Vec)
                    acc_next__tile = pl.store(chunk__tile, [0, off], acc)
                    result = pl.yield_(acc_next__tile)
                return result

            @pl.function
            def main(self, x: pl.Tensor[[1, 32], pl.FP32]) -> pl.Tensor[[1, 64], pl.FP32]:
                ret0__out = pl.create_tensor([1, 64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                y = self.main_incore_0(x, ret0__out)
                return y

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_returned_assemble_loop_keeps_live_init_assignment(self):
        """Keep the init assignment when the rewritten loop body still references it."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(self, x: pl.InOut[pl.Tensor[[1, 64], pl.FP32]]) -> pl.Tensor[[1, 64], pl.FP32]:
                buf: pl.Tensor[[1, 64], pl.FP32] = x
                for i, (acc,) in pl.range(2, init_values=(buf,)):
                    off: pl.Scalar[pl.INDEX] = i * 32
                    chunk: pl.Tensor[[1, 32], pl.FP32] = pl.slice(buf, [1, 32], [0, off])
                    acc_next: pl.Tensor[[1, 64], pl.FP32] = pl.assemble(acc, chunk, [0, off])
                    result = pl.yield_(acc_next)
                return result

            @pl.function
            def main(self, x: pl.InOut[pl.Tensor[[1, 64], pl.FP32]]) -> pl.Tensor[[1, 64], pl.FP32]:
                y: pl.Tensor[[1, 64], pl.FP32] = self.main_incore_0(x)
                return y

        # The init assignment ``buf = x`` is kept because the rewritten loop body
        # still slices from ``buf``; the param ``x`` becomes InOut (loaded + stored).
        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(self, x: pl.InOut[pl.Tensor[[1, 64], pl.FP32]]) -> pl.Tensor[[1, 64], pl.FP32]:
                buf: pl.Tensor[[1, 64], pl.FP32] = x
                for i, (acc,) in pl.range(2, init_values=(buf,)):
                    off: pl.Scalar[pl.INDEX] = i * 32
                    chunk__tile = pl.load(buf, [0, off], [1, 32], [1, 32], target_memory=pl.Mem.Vec)
                    acc_next__tile = pl.store(chunk__tile, [0, off], acc)
                    result = pl.yield_(acc_next__tile)
                return result

            @pl.function
            def main(self, x: pl.InOut[pl.Tensor[[1, 64], pl.FP32]]) -> pl.Tensor[[1, 64], pl.FP32]:
                y = self.main_incore_0(x)
                return y

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_no_spurious_loads_for_explicit_tile_ops(self):
        """Regression test for #334: no redundant Vec loads when params are consumed by tile ops only.

        When an InCore function explicitly loads tensors to Mat space and uses
        tile.move/tile.matmul/tile.store (none of which are converted tensor ops),
        the pass must NOT insert extra Vec-space tile.load ops for the tensor parameters.
        The output IR must be structurally identical to the input IR.
        """

        @pl.program
        class QKMatmulProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def qk_matmul(
                self,
                qi_0: pl.Tensor[[16, 128], pl.BF16],
                kj_t_0: pl.Tensor[[128, 128], pl.BF16],
                sij_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                qi_l1_0: pl.Tile[[16, 128], pl.BF16] = pl.load(
                    qi_0, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat
                )
                kj_nat_0: pl.Tile[[128, 128], pl.BF16] = pl.load(
                    kj_t_0, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat
                )
                kj_l1_0: pl.Tile[[128, 128], pl.BF16] = pl.tile.transpose_view(kj_nat_0)
                qi_l0a_0: pl.Tile[[16, 128], pl.BF16] = pl.move(qi_l1_0, target_memory=pl.MemorySpace.Left)
                kj_l0b_0: pl.Tile[[128, 128], pl.BF16] = pl.move(kj_l1_0, target_memory=pl.MemorySpace.Right)
                sij_l0c_0: pl.Tile[[16, 128], pl.FP32] = pl.matmul(qi_l0a_0, kj_l0b_0)
                out_sij_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(sij_l0c_0, [0, 0], output_tensor=sij_0)
                return out_sij_0

            @pl.function(type=pl.FunctionType.Orchestration)
            def orchestrator(
                self,
                qi_0: pl.Tensor[[16, 128], pl.BF16],
                kj_t_0: pl.Tensor[[128, 128], pl.BF16],
                destination: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                out_sij_0: pl.Tensor[[16, 128], pl.FP32] = pl.create_tensor([16, 128], dtype=pl.FP32)
                out_sij_1: pl.Tensor[[16, 128], pl.FP32] = self.qk_matmul(qi_0, kj_t_0, out_sij_0)
                return pl.assemble(destination, out_sij_1, [0, 0])

        After = passes.convert_tensor_to_tile_ops()(QKMatmulProgram)
        ir.assert_structural_equal(After, QKMatmulProgram)

    def test_expand_clone_dim0_conversion(self):
        """tensor.expand_clone (dim0 broadcast) -> looped tile.store into target."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                src: pl.Tensor[[1, 4, 8], pl.FP16],
                target: pl.Out[pl.Tensor[[2, 4, 8], pl.FP16]],
            ) -> pl.Tensor[[2, 4, 8], pl.FP16]:
                y: pl.Tensor[[2, 4, 8], pl.FP16] = pl.expand_clone(src, target)
                return y

            @pl.function
            def main(
                self,
                src: pl.Tensor[[1, 4, 8], pl.FP16],
                target: pl.Out[pl.Tensor[[2, 4, 8], pl.FP16]],
            ) -> pl.Tensor[[2, 4, 8], pl.FP16]:
                y: pl.Tensor[[2, 4, 8], pl.FP16] = self.main_incore_0(src, target)
                return y

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                src: pl.Tensor[[1, 4, 8], pl.FP16],
                target: pl.Out[pl.Tensor[[2, 4, 8], pl.FP16]],
            ) -> pl.Tensor[[2, 4, 8], pl.FP16]:
                expand_clone_input = pl.load(src, [0, 0, 0], [1, 4, 8], target_memory=pl.Mem.Vec)
                for i, (expand_clone_acc,) in pl.range(2, init_values=(target,)):
                    expand_clone_d0_store = pl.store(expand_clone_input, [i, 0, 0], expand_clone_acc)
                    expand_clone_d0_result = pl.yield_(expand_clone_d0_store)
                y_tile: pl.Tensor[[2, 4, 8], pl.FP16] = expand_clone_d0_result
                return y_tile

            @pl.function
            def main(
                self,
                src: pl.Tensor[[1, 4, 8], pl.FP16],
                target: pl.Out[pl.Tensor[[2, 4, 8], pl.FP16]],
            ) -> pl.Tensor[[2, 4, 8], pl.FP16]:
                y = self.main_incore_0(src, target)
                return y

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_expand_clone_dim1_conversion(self):
        """tensor.expand_clone (dim1 broadcast) -> per-row load + col_expand + store."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                src: pl.Tensor[[2, 1, 8], pl.FP16],
                target: pl.Out[pl.Tensor[[2, 4, 8], pl.FP16]],
            ) -> pl.Tensor[[2, 4, 8], pl.FP16]:
                y: pl.Tensor[[2, 4, 8], pl.FP16] = pl.expand_clone(src, target)
                return y

            @pl.function
            def main(
                self,
                src: pl.Tensor[[2, 1, 8], pl.FP16],
                target: pl.Out[pl.Tensor[[2, 4, 8], pl.FP16]],
            ) -> pl.Tensor[[2, 4, 8], pl.FP16]:
                y: pl.Tensor[[2, 4, 8], pl.FP16] = self.main_incore_0(src, target)
                return y

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                src: pl.Tensor[[2, 1, 8], pl.FP16],
                target: pl.Out[pl.Tensor[[2, 4, 8], pl.FP16]],
            ) -> pl.Tensor[[2, 4, 8], pl.FP16]:
                for i, (expand_clone_acc,) in pl.range(2, init_values=(target,)):
                    expand_clone_d1_input = pl.load(src, [i, 0, 0], [1, 1, 8], target_memory=pl.Mem.Vec)
                    expand_clone_d1_target = pl.tile.create(
                        [1, 4, 8],
                        dtype=pl.FP16,
                        target_memory=pl.Mem.Vec,
                    )
                    expand_clone_d1_col = pl.tile.col_expand(expand_clone_d1_target, expand_clone_d1_input)
                    expand_clone_d1_store = pl.store(expand_clone_d1_col, [i, 0, 0], expand_clone_acc)
                    expand_clone_d1_result = pl.yield_(expand_clone_d1_store)
                y_tile: pl.Tensor[[2, 4, 8], pl.FP16] = expand_clone_d1_result
                return y_tile

            @pl.function
            def main(
                self,
                src: pl.Tensor[[2, 1, 8], pl.FP16],
                target: pl.Out[pl.Tensor[[2, 4, 8], pl.FP16]],
            ) -> pl.Tensor[[2, 4, 8], pl.FP16]:
                y = self.main_incore_0(src, target)
                return y

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_expand_clone_dim2_conversion(self):
        """tensor.expand_clone (dim2 broadcast) -> row_expand + store."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                src: pl.Tensor[[2, 4, 1], pl.FP16],
                target: pl.Out[pl.Tensor[[2, 4, 8], pl.FP16]],
            ) -> pl.Tensor[[2, 4, 8], pl.FP16]:
                y: pl.Tensor[[2, 4, 8], pl.FP16] = pl.expand_clone(src, target)
                return y

            @pl.function
            def main(
                self,
                src: pl.Tensor[[2, 4, 1], pl.FP16],
                target: pl.Out[pl.Tensor[[2, 4, 8], pl.FP16]],
            ) -> pl.Tensor[[2, 4, 8], pl.FP16]:
                y: pl.Tensor[[2, 4, 8], pl.FP16] = self.main_incore_0(src, target)
                return y

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                src: pl.Tensor[[2, 4, 1], pl.FP16],
                target: pl.Out[pl.Tensor[[2, 4, 8], pl.FP16]],
            ) -> pl.Tensor[[2, 4, 8], pl.FP16]:
                expand_clone_input = pl.load(src, [0, 0, 0], [2, 4, 1], target_memory=pl.Mem.Vec)
                expand_clone_d2_target = pl.tile.create([2, 4, 8], dtype=pl.FP16, target_memory=pl.Mem.Vec)
                expand_clone_d2_row = pl.tile.row_expand(expand_clone_d2_target, expand_clone_input)
                y_tile = pl.store(expand_clone_d2_row, [0, 0, 0], target)
                return y_tile

            @pl.function
            def main(
                self,
                src: pl.Tensor[[2, 4, 1], pl.FP16],
                target: pl.Out[pl.Tensor[[2, 4, 8], pl.FP16]],
            ) -> pl.Tensor[[2, 4, 8], pl.FP16]:
                y = self.main_incore_0(src, target)
                return y

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)


class TestNestedControlFlow:
    """Test ConvertTensorToTileOps with nested control flow."""

    def test_incore_with_if_branch(self):
        """Tensor ops inside IfStmt in InCore -> tile ops in both branches."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                n: pl.Scalar[pl.INT64],
                x: pl.Tensor[[64], pl.FP32],
                out_0: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                if n == 0:
                    y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                    z = pl.yield_(y)
                else:
                    y: pl.Tensor[[64], pl.FP32] = pl.mul(x, x)
                    z = pl.yield_(y)
                stored_output = pl.assemble(out_0, z, [0])
                return stored_output

            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32], n: pl.Scalar[pl.INT64]):
                out_0 = pl.create_tensor([64], dtype=pl.FP32)
                _z = self.main_incore_0(n, x, out_0)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                n: pl.Scalar[pl.INT64],
                x: pl.Tensor[[64], pl.FP32],
                out_0: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                x_tile = pl.load(x, [0], [64])
                if n == 0:
                    y_tile = pl.tile.add(x_tile, x_tile)
                    z = pl.yield_(y_tile)
                else:
                    y_tile = pl.tile.mul(x_tile, x_tile)
                    z = pl.yield_(y_tile)
                out_0_store = pl.store(z, [0], out_0)
                return out_0_store

            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32], n: pl.Scalar[pl.INT64]):
                out_0 = pl.create_tensor([64], dtype=pl.FP32)
                _z = self.main_incore_0(n, x, out_0)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_call_inside_for_loop(self):
        """Call to InCore function inside ForStmt -> tensor.create inside loop."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self, acc: pl.Tensor[[64], pl.FP32], out_0: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                y: pl.Tensor[[64], pl.FP32] = pl.add(acc, acc)
                stored_output = pl.assemble(out_0, y, [0])
                return stored_output

            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32]):
                for i, (acc,) in pl.range(3, init_values=(x,)):
                    out_0 = pl.create_tensor([64], dtype=pl.FP32)
                    y: pl.Tensor[[64], pl.FP32] = self.main_incore_0(acc, out_0)
                    _result = pl.yield_(y)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                acc: pl.Tensor[[64], pl.FP32],
                out_0: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                acc_tile = pl.load(acc, [0], [64])
                y_tile = pl.tile.add(acc_tile, acc_tile)
                out_0_store = pl.store(y_tile, [0], out_0)
                return out_0_store

            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32]):
                for i, (acc,) in pl.range(3, init_values=(x,)):
                    out_0 = pl.create_tensor([64], dtype=pl.FP32)
                    y = self.main_incore_0(acc, out_0)
                    _result = pl.yield_(y)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_nested_both_sides(self):
        """Both InCore (IfStmt) and orchestration (ForStmt) have nested control flow."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                acc: pl.Tensor[[64], pl.FP32],
                n: pl.Scalar[pl.INT64],
                out_0: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                if n == 0:
                    y: pl.Tensor[[64], pl.FP32] = pl.add(acc, acc)
                    z = pl.yield_(y)
                else:
                    y: pl.Tensor[[64], pl.FP32] = pl.mul(acc, acc)
                    z = pl.yield_(y)
                stored_output = pl.assemble(out_0, z, [0])
                return stored_output

            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32], n: pl.Scalar[pl.INT64]):
                for i, (acc,) in pl.range(3, init_values=(x,)):
                    out_0 = pl.create_tensor([64], dtype=pl.FP32)
                    z: pl.Tensor[[64], pl.FP32] = self.main_incore_0(acc, n, out_0)
                    _result = pl.yield_(z)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                acc: pl.Tensor[[64], pl.FP32],
                n: pl.Scalar[pl.INT64],
                out_0: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                acc_tile = pl.load(acc, [0], [64])
                if n == 0:
                    y_tile = pl.tile.add(acc_tile, acc_tile)
                    z = pl.yield_(y_tile)
                else:
                    y_tile = pl.tile.mul(acc_tile, acc_tile)
                    z = pl.yield_(y_tile)
                out_0_store = pl.store(z, [0], out_0)
                return out_0_store

            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32], n: pl.Scalar[pl.INT64]):
                for i, (acc,) in pl.range(3, init_values=(x,)):
                    out_0 = pl.create_tensor([64], dtype=pl.FP32)
                    z = self.main_incore_0(acc, n, out_0)
                    _result = pl.yield_(z)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_missing_conversion_raises_error(self):
        """TensorOp with no registered converter raises an error when encountered in InCore body."""
        span = ir.Span.unknown()
        tensor_type = ir.TensorType([4], DataType.FP32)

        x_param = ir.Var("x", tensor_type, span)
        call = ir.create_op_call("test.tensor_op_no_conv", [x_param], {}, span)
        y_var = ir.Var("y", tensor_type, span)
        body = ir.SeqStmts(
            [
                ir.AssignStmt(y_var, call, span),
                ir.ReturnStmt([y_var], span),
            ],
            span,
        )
        func = ir.Function("incore", [x_param], [tensor_type], body, span, ir.FunctionType.InCore)
        prog = ir.Program([func], "test_program", span)

        with pytest.raises(pypto.InternalError, match="has no registered tile conversion"):
            passes.convert_tensor_to_tile_ops()(prog)

    def test_gm_for_carry_loads_current_value_without_unused_seed_load(self):
        """A GM carry may switch tensors, so its initializer cache cannot serve its uses."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 32], pl.FP32],
                y: pl.Tensor[[16, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[2], pl.FP32]],
            ) -> pl.Tensor[[16, 32], pl.FP32]:
                for i, (carried,) in pl.range(2, init_values=(x,)):
                    r = pl.row_max(carried)
                    scalar = pl.tensor.read(r, [0, 0])
                    pl.tensor.write(out, [i], scalar)
                    result = pl.yield_(y)
                return result

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 32], pl.FP32],
                y: pl.Tensor[[16, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[2], pl.FP32]],
            ) -> pl.Tensor[[16, 32], pl.FP32]:
                for i, (carried,) in pl.range(2, init_values=(x,)):
                    current = pl.load(carried, [0, 0], [16, 32])
                    tmp = pl.tile.create([16, 128], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                    r = pl.tile.row_max(current, tmp)
                    scalar = pl.tile.read(r, [0, 0])
                    pl.tensor.write(out, [i], scalar)
                    result = pl.yield_(y)
                return result

        _assert_convert_equal(Before, Expected)

    def test_gm_while_carry_loads_current_value_without_unused_seed_load(self):
        """While carries retain GM identity without allocating an unused entry tile."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 32], pl.FP32],
                y: pl.Tensor[[16, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[2], pl.FP32]],
            ) -> pl.Tensor[[16, 32], pl.FP32]:
                for i, carried in pl.while_(init_values=(0, x)):
                    pl.cond(i < 2)
                    r = pl.row_max(carried)
                    scalar = pl.tensor.read(r, [0, 0])
                    pl.tensor.write(out, [i], scalar)
                    _last_i, result = pl.yield_(i + 1, y)
                return result

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 32], pl.FP32],
                y: pl.Tensor[[16, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[2], pl.FP32]],
            ) -> pl.Tensor[[16, 32], pl.FP32]:
                for i, carried in pl.while_(init_values=(0, x)):
                    pl.cond(i < 2)
                    current = pl.load(carried, [0, 0], [16, 32])
                    tmp = pl.tile.create([16, 128], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                    r = pl.tile.row_max(current, tmp)
                    scalar = pl.tile.read(r, [0, 0])
                    pl.tensor.write(out, [i], scalar)
                    _last_i, result = pl.yield_(i + 1, y)
                return result

        _assert_convert_equal(Before, Expected)

    def test_iter_arg_init_from_tensor_param_gets_preloaded(self):
        """Tensor parameter used only as ForStmt iter_arg initValue must be pre-loaded.

        Regression test: when a TensorType function parameter is used exclusively as
        the init value of a ForStmt iter_arg (not as a direct argument to any converted
        op), Phase 1 must still insert a tile.load for it. Otherwise the iter_arg stays
        TensorType and later tile ops (e.g. tile.add) fail type-checking.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                acc: pl.Tensor[[64], pl.FP32],
                x: pl.Tensor[[64], pl.FP32],
                out_0: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                for i, (running_sum,) in pl.range(3, init_values=(acc,)):
                    new_sum: pl.Tensor[[64], pl.FP32] = pl.add(running_sum, x)
                    result = pl.yield_(new_sum)
                stored_output = pl.assemble(out_0, result, [0])
                return stored_output

            @pl.function
            def main(
                self,
                acc: pl.Tensor[[64], pl.FP32],
                x: pl.Tensor[[64], pl.FP32],
            ):
                out_0 = pl.create_tensor([64], dtype=pl.FP32)
                _result: pl.Tensor[[64], pl.FP32] = self.main_incore_0(acc, x, out_0)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                acc: pl.Tensor[[64], pl.FP32],
                x: pl.Tensor[[64], pl.FP32],
                out_0: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                acc_tile = pl.load(acc, [0], [64])
                x_tile = pl.load(x, [0], [64])
                for i, (running_sum,) in pl.range(3, init_values=(acc_tile,)):
                    new_sum_tile = pl.tile.add(running_sum, x_tile)
                    result = pl.yield_(new_sum_tile)
                out_0_store = pl.store(result, [0], out_0)
                return out_0_store

            @pl.function
            def main(
                self,
                acc: pl.Tensor[[64], pl.FP32],
                x: pl.Tensor[[64], pl.FP32],
            ):
                out_0 = pl.create_tensor([64], dtype=pl.FP32)
                _result = self.main_incore_0(acc, x, out_0)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_iter_arg_return_naive_conversion(self):
        """Naive ConvertTensorToTileOps: iter-arg returns get Out params + tensor.create.

        The iter-arg → InOut optimization is handled by OptimizeOrchTensors (Pattern 1).
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[64], pl.FP32],
                b: pl.Tensor[[64], pl.FP32],
                n: pl.Scalar[pl.INT64],
            ) -> tuple[pl.Tensor[[64], pl.FP32], pl.Tensor[[64], pl.FP32]]:
                if n == 0:
                    ra: pl.Tensor[[64], pl.FP32] = a
                    rb: pl.Tensor[[64], pl.FP32] = b
                    phi_a, phi_b = pl.yield_(ra, rb)
                else:
                    ra: pl.Tensor[[64], pl.FP32] = pl.add(a, b)
                    rb: pl.Tensor[[64], pl.FP32] = pl.mul(a, b)
                    phi_a, phi_b = pl.yield_(ra, rb)
                return phi_a, phi_b

            @pl.function
            def main(
                self,
                a0: pl.Tensor[[64], pl.FP32],
                b0: pl.Tensor[[64], pl.FP32],
                n: pl.Scalar[pl.INT64],
                output_slot0: pl.Out[pl.Tensor[[64], pl.FP32]],
                output_slot1: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> tuple[pl.Tensor[[64], pl.FP32], pl.Tensor[[64], pl.FP32]]:
                for i, (a, b) in pl.range(3, init_values=(a0, b0)):
                    result: tuple[pl.Tensor[[64], pl.FP32], pl.Tensor[[64], pl.FP32]] = self.main_incore_0(
                        a, b, n
                    )
                    new_a: pl.Tensor[[64], pl.FP32] = result[0]
                    new_b: pl.Tensor[[64], pl.FP32] = result[1]
                    out_a, out_b = pl.yield_(new_a, new_b)
                stored_slot0 = pl.assemble(output_slot0, out_a, [0])
                stored_slot1 = pl.assemble(output_slot1, out_b, [0])
                return stored_slot0, stored_slot1

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[64], pl.FP32],
                b: pl.Tensor[[64], pl.FP32],
                n: pl.Scalar[pl.INT64],
                ret0__out: pl.Out[pl.Tensor[[64], pl.FP32]],
                ret1__out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> tuple[pl.Tensor[[64], pl.FP32], pl.Tensor[[64], pl.FP32]]:
                a__tile = pl.load(a, [0], [64])
                b__tile = pl.load(b, [0], [64])
                if n == 0:
                    _ra: pl.Tensor[[64], pl.FP32] = a
                    _rb: pl.Tensor[[64], pl.FP32] = b
                    phi_a, phi_b = pl.yield_(a__tile, b__tile)
                else:
                    ra__tile = pl.tile.add(a__tile, b__tile)
                    rb__tile = pl.tile.mul(a__tile, b__tile)
                    phi_a, phi_b = pl.yield_(ra__tile, rb__tile)
                ret0__store = pl.store(phi_a, [0], ret0__out)
                ret1__store = pl.store(phi_b, [0], ret1__out)
                return ret0__store, ret1__store

            @pl.function
            def main(
                self,
                a0: pl.Tensor[[64], pl.FP32],
                b0: pl.Tensor[[64], pl.FP32],
                n: pl.Scalar[pl.INT64],
                output_slot0: pl.Out[pl.Tensor[[64], pl.FP32]],
                output_slot1: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> tuple[pl.Tensor[[64], pl.FP32], pl.Tensor[[64], pl.FP32]]:
                for i, (a, b) in pl.range(3, init_values=(a0, b0)):
                    ret0__out = pl.create_tensor([64], dtype=pl.FP32)
                    ret1__out = pl.create_tensor([64], dtype=pl.FP32)
                    result: tuple[pl.Tensor[[64], pl.FP32], pl.Tensor[[64], pl.FP32]] = self.main_incore_0(
                        a, b, n, ret0__out, ret1__out
                    )
                    new_a: pl.Tensor[[64], pl.FP32] = result[0]
                    new_b: pl.Tensor[[64], pl.FP32] = result[1]
                    out_a, out_b = pl.yield_(new_a, new_b)
                stored_slot0 = pl.assemble(output_slot0, out_a, [0])
                stored_slot1 = pl.assemble(output_slot1, out_b, [0])
                return stored_slot0, stored_slot1

        AfterConvert = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(AfterConvert, Expected)


class TestGmLocalTensorConversion:
    """Test gm_tensor vs local_tensor differentiated conversion."""

    @pytest.mark.parametrize("with_valid_shape", [False, True], ids=["plain", "valid_shape"])
    def test_local_tensor_slice_to_tile_slice(self, with_valid_shape):
        """local_tensor.slice (tensor.create result) -> tile.slice (optionally with valid_shape)."""
        in_specs: list[InSpec] = [("x", [8, 32], DataType.FP32)]
        extra_specs: list[ExtraSpec] = (
            [("valid_n", ir.ScalarType(DataType.INDEX))] if with_valid_shape else []
        )

        def _valid_shape(extras):
            # Return ``valid_shape`` list when this variant uses it, else ``None``
            # so we can pass it as a real keyword arg (avoids ``**kwargs`` which
            # confuses pyright's overload matching of ``slice``'s ``span`` param).
            return [8, extras[0]] if with_valid_shape else None

        def before_body(ib, ins, extras=()):
            t = ib.let("t", tensor_ops.create([16, 64], DataType.FP32))
            s = ib.let("s", tensor_ops.slice(t, [8, 32], [0, 0], valid_shape=_valid_shape(extras)))
            return ib.let("y", tensor_ops.add(s, ins[0]))

        def expected_body(ib, tiles, extras=()):
            t_tile = ib.let("t_tile", tile_ops.create([16, 64], DataType.FP32))
            s_tile = ib.let(
                "s_tile", tile_ops.slice(t_tile, [8, 32], [0, 0], valid_shape=_valid_shape(extras))
            )
            return ib.let("y_tile", tile_ops.add(s_tile, tiles[0]))

        before = _make_before(
            in_specs=in_specs,
            out_shape=[8, 32],
            out_dtype=DataType.FP32,
            body=before_body,
            extra_specs=extra_specs,
        )
        expected = _make_expected(
            in_specs=in_specs,
            out_shape=[8, 32],
            out_dtype=DataType.FP32,
            body=expected_body,
            extra_specs=extra_specs,
        )
        _assert_convert_equal(before, expected)

    def test_local_tensor_slice_with_pad_value_forwards_to_tile_slice(self):
        """tensor.slice(..., pad_value=X) on a local tensor lowers to tile.slice(..., pad_value=X)."""
        in_specs: list[InSpec] = [("x", [8, 32], DataType.FP32)]

        def before_body(ib, ins):
            t = ib.let("t", tensor_ops.create([16, 64], DataType.FP32))
            s = ib.let(
                "s",
                tensor_ops.slice(t, [8, 32], [0, 0], valid_shape=[8, 8], pad_value=PadValue.min),
            )
            return ib.let("y", tensor_ops.add(s, ins[0]))

        def expected_body(ib, tiles):
            t_tile = ib.let("t_tile", tile_ops.create([16, 64], DataType.FP32))
            s_tile = ib.let(
                "s_tile",
                tile_ops.slice(t_tile, [8, 32], [0, 0], valid_shape=[8, 8], pad_value=PadValue.min),
            )
            return ib.let("y_tile", tile_ops.add(s_tile, tiles[0]))

        before = _make_before(in_specs=in_specs, out_shape=[8, 32], out_dtype=DataType.FP32, body=before_body)
        expected = _make_expected(
            in_specs=in_specs, out_shape=[8, 32], out_dtype=DataType.FP32, body=expected_body
        )
        _assert_convert_equal(before, expected)

    def test_tensor_fillpad_converts_to_tile_fillpad(self):
        """tensor.fillpad should lower to tile.fillpad after loading the tensor."""
        before, expected = _make_pair(
            in_specs=[("x", [8, 32], DataType.FP32)],
            out_shape=[8, 32],
            out_dtype=DataType.FP32,
            tensor_op=lambda ins: tensor_ops.fillpad(ins[0], pad_value=PadValue.min),
            tile_op=lambda ts: tile_ops.fillpad(ts[0], pad_value=PadValue.min),
        )
        _assert_convert_equal(before, expected)

    def test_tensor_fillpad_expand_converts_to_tile_fillpad_expand(self):
        """tensor.fillpad_expand lowers to load + tile.fillpad_expand with the target shape."""
        before, expected = _make_pair(
            in_specs=[("x", [8, 32], DataType.FP32)],
            out_shape=[16, 64],
            out_dtype=DataType.FP32,
            tensor_op=lambda ins: tensor_ops.fillpad_expand(ins[0], [16, 64], pad_value=PadValue.min),
            tile_op=lambda ts: tile_ops.fillpad_expand(ts[0], [16, 64], pad_value=PadValue.min),
        )
        _assert_convert_equal(before, expected)

    def test_tensor_set_validshape_converts_to_tile_set_validshape(self):
        """tensor.set_validshape should lower to tile.set_validshape via RegisterSimple."""
        before, expected = _make_pair(
            in_specs=[("x", [32, 32], DataType.FP32)],
            out_shape=[32, 32],
            out_dtype=DataType.FP32,
            tensor_op=lambda ins: tensor_ops.set_validshape(ins[0], 16, 24),
            tile_op=lambda ts: tile_ops.set_validshape(ts[0], 16, 24),
        )
        _assert_convert_equal(before, expected)

    @pytest.mark.parametrize(
        ("name", "in_shape", "slice_chain", "tail_add"),
        [
            ("single_with_add", [16, 64], [([8, 32], [0, 0])], True),
            ("double", [32, 64], [([16, 32], [0, 0]), ([4, 8], [0, 0])], False),
            ("triple", [64, 128], [([32, 64], [0, 0]), ([8, 16], [0, 0]), ([2, 4], [0, 0])], False),
            ("double_with_add", [32, 64], [([16, 32], [0, 0]), ([4, 8], [0, 0])], True),
        ],
    )
    def test_consecutive_slice(self, name, in_shape, slice_chain, tail_add):
        """N consecutive tensor.slice: first becomes tile.load, rest become tile.slice.

        With ``tail_add=True`` the final slice is fed into ``tensor.add`` to verify
        the chain composes with downstream tile ops.
        """
        first_shape, _ = slice_chain[0]
        out_shape = slice_chain[-1][0]

        def before_body(ib, ins):
            cur = ins[0]
            for i, (shape, off) in enumerate(slice_chain):
                cur = ib.let(f"s{i + 1}", tensor_ops.slice(cur, shape, off))
            if tail_add:
                cur = ib.let("y", tensor_ops.add(cur, cur))
            return cur

        def expected_body(ib, tiles):
            cur = tiles[0]
            for i, (shape, off) in enumerate(slice_chain[1:], start=2):
                cur = ib.let(f"s{i}_tile", tile_ops.slice(cur, shape, off))
            if tail_add:
                cur = ib.let("y_tile", tile_ops.add(cur, cur))
            return cur

        in_specs: list[InSpec] = [("x", in_shape, DataType.FP32)]
        before = _make_before(
            in_specs=in_specs,
            out_shape=out_shape,
            out_dtype=DataType.FP32,
            body=before_body,
        )
        expected = _make_expected(
            in_specs=in_specs,
            out_shape=out_shape,
            out_dtype=DataType.FP32,
            body=expected_body,
            load_shapes=[first_shape],
            load_names=["s1"],
        )
        _assert_convert_equal(before, expected)

    def test_gm_tensor_read_stays_tensor_read(self):
        """gm_tensor.read (function param) stays as tensor.read, no Phase 1 load."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                config: pl.Tensor[[4], pl.FP32],
                x: pl.Tensor[[64], pl.FP32],
                out_0: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                scale: pl.Scalar[pl.FP32] = pl.tensor.read(config, [0])
                y: pl.Tensor[[64], pl.FP32] = pl.mul(x, scale)
                stored_output = pl.assemble(out_0, y, [0])
                return stored_output

            @pl.function
            def main(self, config: pl.Tensor[[4], pl.FP32], x: pl.Tensor[[64], pl.FP32]):
                out_0 = pl.create_tensor([64], dtype=pl.FP32)
                _y: pl.Tensor[[64], pl.FP32] = self.main_incore_0(config, x, out_0)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                config: pl.Tensor[[4], pl.FP32],
                x: pl.Tensor[[64], pl.FP32],
                out_0: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                x_tile = pl.load(x, [0], [64])
                scale_tile = pl.tensor.read(config, [0])
                y_tile = pl.tile.muls(x_tile, scale_tile)
                out_0_store = pl.store(y_tile, [0], out_0)
                return out_0_store

            @pl.function
            def main(self, config: pl.Tensor[[4], pl.FP32], x: pl.Tensor[[64], pl.FP32]):
                out_0 = pl.create_tensor([64], dtype=pl.FP32)
                _y = self.main_incore_0(config, x, out_0)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_local_tensor_read_to_tile_read(self):
        """local_tensor.read (tile from tensor.create) -> tile.read."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self, x: pl.Tensor[[64], pl.FP32], out: pl.Out[pl.Tensor[[4], pl.FP32]]
            ) -> pl.Tensor[[4], pl.FP32]:
                t: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                v: pl.Scalar[pl.FP32] = pl.tensor.read(t, [0])
                pl.tensor.write(out, [0], v)
                return out

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], out: pl.Out[pl.Tensor[[4], pl.FP32]]
            ) -> pl.Tensor[[4], pl.FP32]:
                r: pl.Tensor[[4], pl.FP32] = self.main_incore_0(x, out)
                return r

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self, x: pl.Tensor[[64], pl.FP32], out: pl.Out[pl.Tensor[[4], pl.FP32]]
            ) -> pl.Tensor[[4], pl.FP32]:
                t_tile = pl.tile.create([64], dtype=pl.FP32)
                v_tile = pl.tile.read(t_tile, [0])
                pl.tensor.write(out, [0], v_tile)
                return out

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], out: pl.Out[pl.Tensor[[4], pl.FP32]]
            ) -> pl.Tensor[[4], pl.FP32]:
                r = self.main_incore_0(x, out)
                return r

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_gm_tensor_write_stays_tensor_write(self):
        """tensor.write to a gm_tensor (function parameter) stays as tensor.write.

        The tensor.write op is NOT converted (it operates on GM tensors, not tiles).
        However, UpgradeWrittenTensorParamDirections upgrades the param direction
        from In to Out since the param is written via tensor.write.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                dst: pl.Out[pl.Tensor[[4], pl.FP32]],
                val: pl.Scalar[pl.FP32],
            ) -> pl.Tensor[[4], pl.FP32]:
                pl.tensor.write(dst, [0], val)
                return dst

            @pl.function
            def main(
                self,
                dst: pl.Out[pl.Tensor[[4], pl.FP32]],
                val: pl.Scalar[pl.FP32],
            ) -> pl.Tensor[[4], pl.FP32]:
                result: pl.Tensor[[4], pl.FP32] = self.main_incore_0(dst, val)
                return result

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                dst: pl.Out[pl.Tensor[[4], pl.FP32]],
                val: pl.Scalar[pl.FP32],
            ) -> pl.Tensor[[4], pl.FP32]:
                pl.tensor.write(dst, [0], val)
                return dst

            @pl.function
            def main(
                self,
                dst: pl.Out[pl.Tensor[[4], pl.FP32]],
                val: pl.Scalar[pl.FP32],
            ) -> pl.Tensor[[4], pl.FP32]:
                result = self.main_incore_0(dst, val)
                return result

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_gm_write_after_reduction_preserves_destination(self):
        """Loading a compute operand must not redirect its GM side effects."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.InOut[pl.Tensor[[16, 32], pl.FP32]],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> tuple[pl.Tensor[[16, 32], pl.FP32], pl.Tensor[[16, 1], pl.FP32]]:
                r = pl.row_max(x)
                out[0:16, 0:1] = r
                pl.tensor.write(x, [0, 0], pl.const(1.0, pl.FP32))
                return x, out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.InOut[pl.Tensor[[16, 32], pl.FP32]],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> tuple[pl.Tensor[[16, 32], pl.FP32], pl.Tensor[[16, 1], pl.FP32]]:
                xt = pl.load(x, [0, 0], [16, 32])
                tmp = pl.tile.create([16, 128], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                r = pl.tile.row_max(xt, tmp)
                stored = pl.store(r, [0, 0], out)
                pl.tensor.write(x, [0, 0], pl.const(1.0, pl.FP32))
                return x, stored

        _assert_convert_equal(Before, Expected)

    def test_gm_write_between_computations_reloads_at_each_use(self):
        """An intervening GM write invalidates the value loaded for computation."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.InOut[pl.Tensor[[16, 32], pl.FP32]],
                first: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
                second: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
            ):
                r = pl.row_max(x)
                first[0:16, 0:1] = r
                pl.tensor.write(x, [0, 0], pl.const(1.0, pl.FP32))
                y = pl.add(x, 2.0)
                second[0:16, 0:32] = y
                return  # noqa: PLR1711 (DSL return terminator)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.InOut[pl.Tensor[[16, 32], pl.FP32]],
                first: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
                second: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
            ):
                before = pl.load(x, [0, 0], [16, 32])
                tmp = pl.tile.create([16, 128], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                r = pl.tile.row_max(before, tmp)
                _stored_first = pl.store(r, [0, 0], first)
                pl.tensor.write(x, [0, 0], pl.const(1.0, pl.FP32))
                after = pl.load(x, [0, 0], [16, 32])
                y = pl.tile.adds(after, 2.0)
                _stored_second = pl.store(y, [0, 0], second)
                return  # noqa: PLR1711 (DSL return terminator)

        _assert_convert_equal(Before, Expected)

    def test_gm_write_before_computation_is_not_preloaded(self):
        """A write's returned alias stays GM and is loaded after the write."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.InOut[pl.Tensor[[16, 32], pl.FP32]],
                out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
            ):
                updated: pl.Tensor[[16, 32], pl.FP32] = pl.tensor.write(x, [0, 0], pl.const(1.0, pl.FP32))
                y = pl.add(updated, x)
                out[0:16, 0:32] = y
                return  # noqa: PLR1711 (DSL return terminator)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.InOut[pl.Tensor[[16, 32], pl.FP32]],
                out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
            ):
                updated: pl.Tensor[[16, 32], pl.FP32] = pl.tensor.write(x, [0, 0], pl.const(1.0, pl.FP32))
                lhs = pl.load(updated, [0, 0], [16, 32])
                rhs = pl.load(x, [0, 0], [16, 32])
                y = pl.tile.add(lhs, rhs)
                _stored = pl.store(y, [0, 0], out)
                return  # noqa: PLR1711 (DSL return terminator)

        _assert_convert_equal(Before, Expected)

    def test_gm_compute_and_scalar_read_preserve_param_return(self):
        """A read-only tile cache must not change GM scalar reads or return aliases."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self, x: pl.Tensor[[16, 32], pl.FP32], out: pl.Out[pl.Tensor[[16, 1], pl.FP32]]
            ) -> pl.Tensor[[16, 32], pl.FP32]:
                r = pl.row_max(x)
                value = pl.tensor.read(x, [0, 0])
                y = pl.add(r, value)
                out[0:16, 0:1] = y
                return x

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self, x: pl.Tensor[[16, 32], pl.FP32], out: pl.Out[pl.Tensor[[16, 1], pl.FP32]]
            ) -> pl.Tensor[[16, 32], pl.FP32]:
                xt = pl.load(x, [0, 0], [16, 32])
                tmp = pl.tile.create([16, 128], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                r = pl.tile.row_max(xt, tmp)
                value = pl.tensor.read(x, [0, 0])
                y = pl.tile.adds(r, value)
                _stored = pl.store(y, [0, 0], out)
                return x

        _assert_convert_equal(Before, Expected)

    def test_window_gm_write_after_reduction_preserves_destination(self):
        """DistributedTensor GM handles obey the same conversion boundary."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.InOut[pld.DistributedTensor[[16, 32], pl.FP32]],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ):
                r = pl.row_max(x)
                out[0:16, 0:1] = r
                pl.tensor.write(x, [0, 0], pl.const(1.0, pl.FP32))
                return  # noqa: PLR1711 (DSL return terminator)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.InOut[pld.DistributedTensor[[16, 32], pl.FP32]],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ):
                xt = pl.load(x, [0, 0], [16, 32])
                tmp = pl.tile.create([16, 128], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                r = pl.tile.row_max(xt, tmp)
                _stored = pl.store(r, [0, 0], out)
                pl.tensor.write(x, [0, 0], pl.const(1.0, pl.FP32))
                return  # noqa: PLR1711 (DSL return terminator)

        _assert_convert_equal(Before, Expected)

    def test_gm_loop_carry_used_by_compute_stays_gm(self):
        """A GM handle yielded through a write must not become a tile carry."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.InOut[pl.Tensor[[16, 32], pl.FP32]],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 32], pl.FP32]:
                for i, (carried,) in pl.range(2, init_values=(x,)):
                    r = pl.row_max(carried)
                    out[0:16, 0:1] = r
                    updated: pl.Tensor[[16, 32], pl.FP32] = pl.tensor.write(
                        carried, [0, 0], pl.cast(i, pl.FP32)
                    )
                    result = pl.yield_(updated)
                return result

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.InOut[pl.Tensor[[16, 32], pl.FP32]],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 32], pl.FP32]:
                for i, (carried,) in pl.range(2, init_values=(x,)):
                    xt = pl.load(carried, [0, 0], [16, 32])
                    tmp = pl.tile.create([16, 128], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                    r = pl.tile.row_max(xt, tmp)
                    _stored = pl.store(r, [0, 0], out)
                    updated: pl.Tensor[[16, 32], pl.FP32] = pl.tensor.write(
                        carried, [0, 0], pl.cast(i, pl.FP32)
                    )
                    result = pl.yield_(updated)
                return result

        _assert_convert_equal(Before, Expected)

    def test_gm_while_carry_and_branch_write_reload_inside_loop(self):
        """Neither the loop nor a conditional write may hoist a mutable GM load."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.InOut[pl.Tensor[[16, 32], pl.FP32]],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 32], pl.FP32]:
                for i, carried in pl.while_(init_values=(0, x)):
                    pl.cond(i < 2)
                    if i == 0:
                        alias = carried
                        pl.tensor.write(alias, [0, 0], pl.const(1.0, pl.FP32))
                    r = pl.row_max(carried)
                    out[0:16, 0:1] = r
                    _last_i, result = pl.yield_(i + 1, carried)
                return result

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.InOut[pl.Tensor[[16, 32], pl.FP32]],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 32], pl.FP32]:
                for i, carried in pl.while_(init_values=(0, x)):
                    pl.cond(i < 2)
                    if i == 0:
                        alias = carried
                        pl.tensor.write(alias, [0, 0], pl.const(1.0, pl.FP32))
                    xt = pl.load(carried, [0, 0], [16, 32])
                    tmp = pl.tile.create([16, 128], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                    r = pl.tile.row_max(xt, tmp)
                    _stored = pl.store(r, [0, 0], out)
                    _last_i, result = pl.yield_(i + 1, carried)
                return result

        _assert_convert_equal(Before, Expected)

    def test_local_view_write_does_not_modify_a_later_gm_compute_operand(self):
        """A mutated local snapshot cannot serve as a cache of the GM source."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self, x: pl.Tensor[[16, 32], pl.FP32], out: pl.Out[pl.Tensor[[16, 1], pl.FP32]]
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                snapshot = pl.reshape(x, [32, 16])
                pl.tensor.write(snapshot, [0, 0], pl.const(1.0, pl.FP32))
                r = pl.row_max(x)
                out[0:16, 0:1] = r
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self, x: pl.Tensor[[16, 32], pl.FP32], out: pl.Out[pl.Tensor[[16, 1], pl.FP32]]
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                first = pl.load(x, [0, 0], [16, 32])
                snapshot = pl.tile.reshape(first, [32, 16])
                pl.tile.write(snapshot, [0, 0], pl.const(1.0, pl.FP32))
                second = pl.load(x, [0, 0], [16, 32])
                tmp = pl.tile.create([16, 128], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                r = pl.tile.row_max(second, tmp)
                stored = pl.store(r, [0, 0], out)
                return stored

        _assert_convert_equal(Before, Expected)

    def test_tuple_alias_chain_projection_loads_the_gm_branch_yield(self):
        """A projected computed tensor makes its branch result tile-valued."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 32], pl.FP32],
                y: pl.Tensor[[16, 32], pl.FP32],
                flag: pl.Scalar[pl.BOOL],
                out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
            ):
                local = pl.add(x, 1.0)
                pair = (local, y)
                alias = pair
                inner = alias
                projected = inner[0]
                if flag:
                    value = pl.yield_(projected)
                else:
                    value = pl.yield_(y)
                out[0:16, 0:32] = value
                return  # noqa: PLR1711 (DSL return terminator)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 32], pl.FP32],
                y: pl.Tensor[[16, 32], pl.FP32],
                flag: pl.Scalar[pl.BOOL],
                out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
            ):
                xt = pl.load(x, [0, 0], [16, 32])
                local = pl.tile.adds(xt, 1.0)
                pair = (local, y)
                alias = pair
                inner = alias
                projected = inner[0]
                if flag:
                    value = pl.yield_(projected)
                else:
                    yt = pl.load(y, [0, 0], [16, 32])
                    value = pl.yield_(yt)
                _stored = pl.store(value, [0, 0], out)
                return  # noqa: PLR1711 (DSL return terminator)

        _assert_convert_equal(Before, Expected)

    def test_tuple_alias_chain_gm_projection_keeps_branch_yields_gm(self):
        """A computed sibling must not turn the selected GM element into a tile."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 32], pl.FP32],
                y: pl.InOut[pl.Tensor[[16, 32], pl.FP32]],
                flag: pl.Scalar[pl.BOOL],
            ):
                local = pl.add(x, 1.0)
                pair = (local, y)
                alias = pair
                inner = alias
                projected = inner[1]
                if flag:
                    value = pl.yield_(projected)
                else:
                    value = pl.yield_(y)
                pl.tensor.write(value, [0, 0], pl.const(2.0, pl.FP32))
                return  # noqa: PLR1711 (DSL return terminator)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 32], pl.FP32],
                y: pl.InOut[pl.Tensor[[16, 32], pl.FP32]],
                flag: pl.Scalar[pl.BOOL],
            ):
                xt = pl.load(x, [0, 0], [16, 32])
                local = pl.tile.adds(xt, 1.0)
                pair = (local, y)
                alias = pair
                inner = alias
                projected = inner[1]
                if flag:
                    value = pl.yield_(projected)
                else:
                    value = pl.yield_(y)
                pl.tensor.write(value, [0, 0], pl.const(2.0, pl.FP32))
                return  # noqa: PLR1711 (DSL return terminator)

        _assert_convert_equal(Before, Expected)

    def test_tuple_projection_yield_converts_for_carry_to_tile(self):
        """Resolve a direct projection after indexing its loop-local tuple."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 32], pl.FP32],
                y: pl.Tensor[[16, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
            ):
                for _i, (carried,) in pl.range(2, init_values=(x,)):
                    local = pl.add(carried, 1.0)
                    pair = (local, y)
                    result = pl.yield_(pair[0])
                out[0:16, 0:32] = result
                return  # noqa: PLR1711 (DSL return terminator)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 32], pl.FP32],
                y: pl.Tensor[[16, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
            ):
                xt = pl.load(x, [0, 0], [16, 32])
                for _i, (carried,) in pl.range(2, init_values=(xt,)):
                    local = pl.tile.adds(carried, 1.0)
                    pair = (local, y)
                    result = pl.yield_(pair[0])
                _stored = pl.store(result, [0, 0], out)
                return  # noqa: PLR1711 (DSL return terminator)

        _assert_convert_equal(Before, Expected)

    def test_tuple_projection_yield_converts_while_carry_to_tile(self):
        """A projected tensor leaf propagates through a while carry and result."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 32], pl.FP32],
                y: pl.Tensor[[16, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
            ):
                for i, carried in pl.while_(init_values=(0, x)):
                    pl.cond(i < 2)
                    local = pl.add(carried, 1.0)
                    pair = (local, y)
                    _last_i, result = pl.yield_(i + 1, pair[0])
                out[0:16, 0:32] = result
                return  # noqa: PLR1711 (DSL return terminator)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 32], pl.FP32],
                y: pl.Tensor[[16, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
            ):
                xt = pl.load(x, [0, 0], [16, 32])
                for i, carried in pl.while_(init_values=(0, xt)):
                    pl.cond(i < 2)
                    local = pl.tile.adds(carried, 1.0)
                    pair = (local, y)
                    _last_i, result = pl.yield_(i + 1, pair[0])
                _stored = pl.store(result, [0, 0], out)
                return  # noqa: PLR1711 (DSL return terminator)

        _assert_convert_equal(Before, Expected)

    def test_gm_write_through_tuple_alias_precedes_compute_load(self):
        """Packing a GM handle into a tuple must not hide its write dependency."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.InOut[pl.Tensor[[16, 32], pl.FP32]],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                pair = (x, x)
                alias = pair[0]
                pl.tensor.write(alias, [0, 0], pl.const(1.0, pl.FP32))
                r = pl.row_max(x)
                out[0:16, 0:1] = r
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.InOut[pl.Tensor[[16, 32], pl.FP32]],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                pair = (x, x)
                alias = pair[0]
                pl.tensor.write(alias, [0, 0], pl.const(1.0, pl.FP32))
                xt = pl.load(x, [0, 0], [16, 32])
                tmp = pl.tile.create([16, 128], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                r = pl.tile.row_max(xt, tmp)
                stored = pl.store(r, [0, 0], out)
                return stored

        _assert_convert_equal(Before, Expected)

    def test_mixed_tile_and_scalar_store_to_same_gm_tensor_rejected(self):
        """DMA and scalar stores to one GM tensor have no coherence guarantee."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                dst: pl.Out[pl.Tensor[[64], pl.INT32]],
                val: pl.Scalar[pl.INT32],
            ) -> pl.Tensor[[64], pl.INT32]:
                fill = pl.full([32], dtype=pl.INT32, value=-1)
                dst[0:32] = fill
                for i in pl.range(4):
                    pl.tensor.write(dst, [i], val)
                return dst

        with pytest.raises(ValueError, match="mixes MTE3 and scalar stores"):
            passes.convert_tensor_to_tile_ops()(Before)

    def test_full_tensor_init_and_dynamic_scalar_updates_use_bulk_stores(self):
        """Full GM initializations and later scalar overrides are staged in UB."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                dst_pos: pl.Tensor[[1, 32], pl.INT32],
                dst_index: pl.Tensor[[1, 32], pl.INT32],
                values: pl.Tensor[[32], pl.INT32],
                count: pl.Scalar[pl.INDEX],
            ) -> pl.Tensor[[1, 32], pl.INT32]:
                pos_fill = pl.full([1, 32], dtype=pl.INT32, value=0)
                dst_pos[0:1, 0:32] = pos_fill
                index_fill = pl.full([1, 32], dtype=pl.INT32, value=-1)
                dst_index[0:1, 0:32] = index_fill
                for i in pl.range(32):
                    if i < count:
                        value = pl.tensor.read(values, [i])
                        pl.tensor.write(dst_pos, [0, i], value)
                        pl.tensor.write(dst_index, [0, i], pl.cast(i, pl.INT32))
                return dst_pos

        after = passes.convert_tensor_to_tile_ops()(Before)
        kernel = _require_function(after, "main_incore_0")
        assert ir.returned_param_indices(kernel, after) == [1, 2]
        assert len(_find_calls_to(kernel, "tile.store")) == 2
        assert len(_find_calls_to(kernel, "tile.full")) == 2
        assert len(_find_calls_to(kernel, "tile.write")) == 2
        assert _find_first_call_to(kernel, "tensor.write") is None

    def test_full_tensor_init_with_intervening_read_remains_rejected(self):
        """A GM read makes delaying the initial bulk store observable."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                dst: pl.InOut[pl.Tensor[[32], pl.INT32]],
            ) -> pl.Tensor[[32], pl.INT32]:
                fill = pl.full([32], dtype=pl.INT32, value=-1)
                dst[0:32] = fill
                old = pl.tensor.read(dst, [0])
                pl.tensor.write(dst, [1], old)
                return dst

        with pytest.raises(ValueError, match="mixes MTE3 and scalar stores"):
            passes.convert_tensor_to_tile_ops()(Before)

    def test_constant_scalar_fill_loop_uses_bulk_store(self):
        """A contiguous constant GM fill uses MTE3 instead of scalar D-cache stores."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                dst: pl.Tensor[[16, 1], pl.FP32],
                aux: pl.Tensor[[16, 1], pl.FP32],
                valid: pl.Scalar[pl.INT32],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                if valid > 0:
                    fill = pl.full([16, 1], dtype=pl.FP32, value=1.0)
                    aux_fill = pl.full([16, 1], dtype=pl.FP32, value=2.0)
                    dst[0:16, 0:1] = fill
                    aux[0:16, 0:1] = aux_fill
                else:
                    for i in pl.range(16):
                        pl.tensor.write(dst, [i, 0], pl.const(0.0, pl.FP32))
                        pl.tensor.write(aux, [i, 0], pl.const(-1.0, pl.FP32))
                return dst

        after = passes.convert_tensor_to_tile_ops()(Before)
        kernel = _require_function(after, "main_incore_0")
        assert ir.returned_param_indices(kernel, after) == [0, 1]
        assert len(_find_calls_to(kernel, "tile.store")) == 4
        assert len(_find_calls_to(kernel, "tile.full")) == 4
        assert len(_find_calls_to(kernel, "tile.reshape")) == 2
        assert _find_first_call_to(kernel, "tensor.write") is None

    @pytest.mark.parametrize(
        ("layout", "source_shape", "shape", "steps", "indices", "promote"),
        [
            ("ND", [32, 64], [16, 32], "[1, 2]", "[0, i]", False),
            ("ND", [32, 64], [16, 32], "[1, pitch]", "[0, i]", False),
            ("ND", [32, 64], [16, 32], "[2, 1]", "[0, i]", True),
            ("ND", [32, 1], [16, 1], "[2, 1]", "[i, 0]", False),
            ("DN", [32, 64], [16, 32], "[1, 1]", "[0, i]", False),
            ("DN", [32, 64], [16, 1], "[1, 1]", "[i, 0]", True),
        ],
    )
    def test_window_constant_fill_requires_unit_physical_stride(
        self, layout, source_shape, shape, steps, indices, promote
    ):
        before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, dst: pl.Tensor[{source_shape}, pl.FP32, pl.TensorView(layout=pl.{layout})],
               pitch: pl.Scalar[pl.INDEX]):
        window = pl.tensor.view(dst, {shape}, steps={steps})
        for i in pl.range(16):
            pl.tensor.write(window, {indices}, pl.const(1.0, pl.FP32))
""")
        kernel = _require_function(passes.convert_tensor_to_tile_ops()(before), "kernel")
        assert len(_find_calls_to(kernel, "tensor.write")) == int(not promote)
        assert len(_find_calls_to(kernel, "tile.store")) == int(promote)

    @pytest.mark.parametrize("target", ["dst", "viewed"])
    def test_constant_fill_with_dynamic_scalar_overrides_keeps_scalar_stores(self, target):
        """Folding a cast must not turn two scalar-write loops into mixed stores."""
        before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def main_incore_0(
        self, dst: pl.Tensor[[32], pl.INT32], count: pl.Scalar[pl.INDEX]
    ) -> pl.Tensor[[32], pl.INT32]:
        viewed = pl.tensor.view(dst, [32])
        for i in pl.range(32):
            pl.tensor.write(dst, [i], pl.cast(0, pl.INT32))
        for j in pl.range(count):
            pl.tensor.write({target}, [j], pl.cast(j + 1, pl.INT32))
        return dst
""")
        simplified = passes.simplify()(passes.convert_to_ssa()(before))
        after = passes.convert_tensor_to_tile_ops()(simplified)
        kernel = _require_function(after, "main_incore_0")
        assert len(_find_calls_to(kernel, "tensor.write")) == 2
        assert _find_first_call_to(kernel, "tile.store") is None
        assert kernel.param_directions[0] == ir.ParamDirection.Out

    def test_constant_fill_and_scalar_update_to_distinct_tensors_keeps_bulk_fill(self):
        """Scalar updates to a different GM root do not prevent fill promotion."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                dst: pl.Tensor[[32], pl.INT32],
                other: pl.Tensor[[32], pl.INT32],
                value: pl.Scalar[pl.INT32],
                destination: pl.Out[pl.Tensor[[32], pl.INT32]],
            ) -> pl.Tensor[[32], pl.INT32]:
                for i in pl.range(32):
                    pl.tensor.write(dst, [i], pl.const(0, pl.INT32))
                pl.tensor.write(other, [0], value)
                return pl.assemble(destination, dst, [0])

        after = passes.convert_tensor_to_tile_ops()(Before)
        kernel = _require_function(after, "main_incore_0")
        assert len(_find_calls_to(kernel, "tile.store")) == 1
        assert len(_find_calls_to(kernel, "tensor.write")) == 1

    def test_unaligned_constant_scalar_fill_loop_still_rejected(self):
        """A constant fill smaller than one MTE3 row stays on the scalar path."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self, dst: pl.Out[pl.Tensor[[16, 1], pl.FP32]], valid: pl.Scalar[pl.INT32]
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                if valid > 0:
                    fill = pl.full([16, 1], dtype=pl.FP32, value=1.0)
                    dst[0:16, 0:1] = fill
                else:
                    for i in pl.range(4):
                        pl.tensor.write(dst, [i, 0], pl.const(0.0, pl.FP32))
                return dst

        with pytest.raises(ValueError, match="mixes MTE3 and scalar stores"):
            passes.convert_tensor_to_tile_ops()(Before)

    def test_shifted_multi_write_fill_loop_still_rejected(self):
        """Bulk rewriting must not reorder overlapping scalar write patterns."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self, dst: pl.Out[pl.Tensor[[17, 1], pl.FP32]], valid: pl.Scalar[pl.INT32]
            ) -> pl.Tensor[[17, 1], pl.FP32]:
                if valid > 0:
                    fill = pl.full([16, 1], dtype=pl.FP32, value=1.0)
                    dst[0:16, 0:1] = fill
                else:
                    for i in pl.range(16):
                        pl.tensor.write(dst, [i, 0], pl.const(0.0, pl.FP32))
                        pl.tensor.write(dst, [i + 1, 0], pl.const(-1.0, pl.FP32))
                return dst

        with pytest.raises(ValueError, match="mixes MTE3 and scalar stores"):
            passes.convert_tensor_to_tile_ops()(Before)

    def test_tile_and_scalar_stores_to_distinct_gm_tensors_allowed(self):
        """The coherence restriction is per underlying GM tensor."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                dma_dst: pl.Tensor[[32], pl.INT32],
                scalar_dst: pl.Tensor[[32], pl.INT32],
                val: pl.Scalar[pl.INT32],
            ) -> pl.Tensor[[32], pl.INT32]:
                fill = pl.full([32], dtype=pl.INT32, value=-1)
                dma_dst[0:32] = fill
                pl.tensor.write(scalar_dst, [0], val)
                return dma_dst

        after = passes.convert_tensor_to_tile_ops()(Before)
        assert ir.returned_param_indices(_require_function(after, "main_incore_0"), after) == [0, 1]

    def test_mixed_store_through_tensor_view_rejected(self):
        """A GM tensor.view preserves the parameter's store identity."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def view_alias(
                self, dst: pl.InOut[pl.Tensor[[32], pl.INT32]], val: pl.Scalar[pl.INT32]
            ) -> pl.Tensor[[32], pl.INT32]:
                viewed = pl.tensor.view(dst, [32])
                src = pl.tile.load(dst, [0], [32])
                stored = pl.tile.store(src, [0], viewed)
                # The scalar store is what collides with the MTE3 store above.
                scalar_stored = pl.tensor.write(dst, [0], val)  # noqa: F841
                return stored

        with pytest.raises(ValueError, match="mixes MTE3 and scalar stores"):
            passes.convert_tensor_to_tile_ops()(Before)

    @pytest.mark.parametrize("loop_kind", ["for", "while"])
    def test_mixed_store_through_loop_carried_alias_rejected(self, loop_kind: str):
        """Later loop iterations inherit tensor origins yielded by the body."""
        tensor_type = ir.TensorType([32], DataType.INT32)
        ib = IRBuilder()
        with ib.function(f"{loop_kind}_alias", type=ir.FunctionType.InCore) as f:
            dma_dst = f.param("dma_dst", tensor_type)
            scalar_dst = f.param("scalar_dst", tensor_type)
            val = f.param("val", ir.ScalarType(DataType.INT32))
            f.return_type(tensor_type)
            src = ib.let("src", tile_ops.load(dma_dst, [0], [32]))
            loop_var = ib.var("i", ir.ScalarType(DataType.INDEX))
            loop_context = (
                ib.for_loop(loop_var, 0, 2, 1)
                if loop_kind == "for"
                else ib.while_loop(ir.ConstBool(True, ir.Span.unknown()))
            )
            with loop_context as loop:
                carried = loop.iter_arg("carried", dma_dst)
                final = loop.return_var("final")
                ib.let("stored", tile_ops.store(src, [0], carried))
                ib.set_yield([scalar_dst], ir.Span.unknown())
            ib.let("scalar_stored", tensor_ops.write(scalar_dst, [0], val))
            ib.return_stmt(final)
        program = ir.Program([f.get_result()], f"{loop_kind.title()}AliasMixedStores", ir.Span.unknown())

        with pytest.raises(ValueError, match="mixes MTE3 and scalar stores"):
            passes.convert_tensor_to_tile_ops()(program)

    def test_local_tensor_write_to_tile_write(self):
        """tensor.write to a local_tensor (result of tensor.add) converts to tile.write."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[4], pl.FP32],
                b: pl.Tensor[[4], pl.FP32],
                out: pl.Out[pl.Tensor[[4], pl.FP32]],
            ) -> pl.Tensor[[4], pl.FP32]:
                t: pl.Tensor[[4], pl.FP32] = pl.add(a, b)
                val: pl.Scalar[pl.FP32] = pl.tensor.read(a, [0])
                pl.tensor.write(t, [0], val)
                v: pl.Scalar[pl.FP32] = pl.tensor.read(t, [0])
                pl.tensor.write(out, [0], v)
                return out

            @pl.function
            def main(
                self,
                a: pl.Tensor[[4], pl.FP32],
                b: pl.Tensor[[4], pl.FP32],
                out: pl.Out[pl.Tensor[[4], pl.FP32]],
            ) -> pl.Tensor[[4], pl.FP32]:
                r: pl.Tensor[[4], pl.FP32] = self.main_incore_0(a, b, out)
                return r

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[4], pl.FP32],
                b: pl.Tensor[[4], pl.FP32],
                out: pl.Out[pl.Tensor[[4], pl.FP32]],
            ) -> pl.Tensor[[4], pl.FP32]:
                a_tile = pl.load(a, [0], [4])
                b_tile = pl.load(b, [0], [4])
                t_tile = pl.tile.add(a_tile, b_tile)
                val = pl.tensor.read(a, [0])
                pl.tile.write(t_tile, [0], val)
                v = pl.tile.read(t_tile, [0])
                pl.tensor.write(out, [0], v)
                return out

            @pl.function
            def main(
                self,
                a: pl.Tensor[[4], pl.FP32],
                b: pl.Tensor[[4], pl.FP32],
                out: pl.Out[pl.Tensor[[4], pl.FP32]],
            ) -> pl.Tensor[[4], pl.FP32]:
                r = self.main_incore_0(a, b, out)
                return r

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)


class TestSliceMatmulConversion:
    """Test tensor.slice + tensor.matmul conversion patterns.

    When a tensor.slice result feeds into tensor.matmul, the slice should produce
    a Mat tile.load (a natural load, plus a zero-copy tile.transpose_view when the
    operand is transposed) instead of tile.load(Vec), and the matmul should skip
    its own load for that operand (using the tile directly for move + matmul).
    """

    @pytest.mark.parametrize(
        ("name", "lhs_shape", "rhs_shape", "out_shape", "slice_side", "trans_kw"),
        [
            ("no_trans", [16, 128], [128, 64], [16, 64], "rhs", None),
            ("btrans", [1, 128], [120, 128], [1, 120], "rhs", "b_trans"),
            ("atrans", [128, 16], [128, 64], [16, 64], "lhs", "a_trans"),
        ],
    )
    def test_slice_then_matmul(self, name, lhs_shape, rhs_shape, out_shape, slice_side, trans_kw):
        """slice + matmul -> Mat tile.load (+ tile.transpose_view if transposed) for sliced operand.

        ``slice_side`` selects which operand of matmul is sliced; ``trans_kw`` selects
        which transpose flag (a_trans/b_trans) is set on the matmul (or ``None`` for none).

        A non-transposed left operand additionally loads a whole number of NZ fractal
        boxes on its row axis, with the tensor's true extent in ``valid_shape`` — so
        the ``btrans`` case's one-row ``a`` loads as ``[16, 128]`` valid ``[1, 128]``.
        """
        in_specs: list[InSpec] = [("a", lhs_shape, DataType.BF16), ("b", rhs_shape, DataType.BF16)]
        slice_shape = lhs_shape if slice_side == "lhs" else rhs_shape
        slice_trans = trans_kw == "a_trans" if slice_side == "lhs" else trans_kw == "b_trans"
        # Row-boxed physical shape of the left operand's load. `a_trans` keeps its
        # natural (unboxed) load: the transpose_view makes its COLUMN axis the M axis.
        lhs_load_shape = lhs_shape if trans_kw == "a_trans" else [-(-lhs_shape[0] // 16) * 16, lhs_shape[1]]
        # N-boxed physical shape of the right operand's load -- the mirror of the M
        # boxing above, on whichever axis N lands on: columns normally, and rows
        # under `b_trans`, whose natural load puts K on the columns. 16 for both
        # dtypes here, as for M (ResolveCubeNAlignment has the general rule).
        rhs_load_shape = (
            [-(-rhs_shape[0] // 16) * 16, rhs_shape[1]]
            if trans_kw == "b_trans"
            else [rhs_shape[0], -(-rhs_shape[1] // 16) * 16]
        )

        def before_body(ib, ins):
            a_in, b_in = ins
            if slice_side == "lhs":
                sliced = ib.let("a_slice", tensor_ops.slice(a_in, slice_shape, [0, 0]))
                lhs, rhs = sliced, b_in
            else:
                sliced = ib.let("b_slice", tensor_ops.slice(b_in, slice_shape, [0, 0]))
                lhs, rhs = a_in, sliced
            return ib.let(
                "result",
                tensor_ops.matmul(lhs, rhs, a_trans=(trans_kw == "a_trans"), b_trans=(trans_kw == "b_trans")),
            )

        def expected_body(ib, params):
            # The sliced operand always loads in its natural orientation; a transposed
            # use is reinterpreted by a zero-copy tile.transpose_view view aliasing the same
            # buffer (#1776). Statement order mirrors BridgeInputSpaces' sorted-index
            # processing: for a sliced lhs (idx 0) the view precedes the other operand's
            # load; for a sliced rhs (idx 1) it follows it.
            a_p, b_p = params
            if slice_side == "lhs":
                sliced_tile = ib.let(
                    "a_slice_tile",
                    tile_ops.load(a_p, [0, 0], lhs_shape, lhs_shape, target_memory=MemorySpace.Mat),
                )
                lhs_operand = (
                    ib.let("a_slice_tile_t", tile_ops.transpose_view(sliced_tile))
                    if slice_trans
                    else sliced_tile
                )
                other_tile = ib.let(
                    "rhs_mat",
                    tile_ops.load(b_p, [0, 0], rhs_load_shape, rhs_shape, target_memory=MemorySpace.Mat),
                )
                return ib.let("result_tile", tile_ops.matmul(lhs_operand, other_tile))
            sliced_tile = ib.let(
                "b_slice_tile",
                tile_ops.load(b_p, [0, 0], rhs_load_shape, rhs_shape, target_memory=MemorySpace.Mat),
            )
            other_tile = ib.let(
                "lhs_mat",
                tile_ops.load(a_p, [0, 0], lhs_load_shape, lhs_shape, target_memory=MemorySpace.Mat),
            )
            rhs_operand = (
                ib.let("b_slice_tile_t", tile_ops.transpose_view(sliced_tile)) if slice_trans else sliced_tile
            )
            return ib.let("result_tile", tile_ops.matmul(other_tile, rhs_operand))

        before = _make_before(
            in_specs=in_specs, out_shape=out_shape, out_dtype=DataType.BF16, body=before_body
        )
        expected = _make_expected(
            in_specs=in_specs,
            out_shape=out_shape,
            out_dtype=DataType.BF16,
            body=expected_body,
            preload=False,
        )
        _assert_convert_equal(before, expected)

    def test_rank_reducing_slice_then_matmul_preserves_valid_shape(self):
        """Consumer-driven Mat loads keep 5-arg validity and lower drop_dims.

        ``Expected`` pins the whole lowering at once: the dropped axis rides in
        the ``tile.load`` extent (``[1, 64, 32]`` read, ``[1, 64, 16]`` valid) on
        the Mat bridge, a single ``tile.reshape`` performs the rank drop, and the
        matmul consumes the reshape result rather than the raw load.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[16, 64], pl.BF16],
                b: pl.Tensor[[2, 64, 32], pl.BF16],
                ret0__out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
            ) -> pl.Tensor[[16, 32], pl.FP32]:
                b_slice = pl.tensor.slice(b, [1, 64, 32], [1, 0, 0], valid_shape=[1, 64, 16], drop_dims=[0])
                result = pl.tensor.matmul(a, b_slice)
                stored_output = pl.assemble(ret0__out, result, [0, 0])
                return stored_output

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[16, 64], pl.BF16],
                b: pl.Tensor[[2, 64, 32], pl.BF16],
                ret0__out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
            ) -> pl.Tensor[[16, 32], pl.FP32]:
                b_slice__tile_full_rank: pl.Tile[
                    [1, 64, 32], pl.BF16, pl.Mem.Mat, pl.TileView(valid_shape=[1, 64, 16])
                ] = pl.tile.load(
                    b,
                    [1, 0, 0],
                    [1, 64, 32],
                    [1, 64, 16],
                    target_memory=pl.Mem.Mat,
                    attrs={"__compiler_tensor_to_tile_mat_bridge": True},
                )
                b_slice__tile: pl.Tile[
                    [64, 32],
                    pl.BF16,
                    pl.Mem.Mat,
                    pl.TileView(
                        valid_shape=[64, 16],
                        blayout=pl.TileLayout.row_major,
                        slayout=pl.TileLayout.none_box,
                    ),
                ] = pl.tile.reshape(b_slice__tile_full_rank, [64, 32])
                a_mat: pl.Tile[[16, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    a,
                    [0, 0],
                    [16, 64],
                    [16, 64],
                    target_memory=pl.Mem.Mat,
                    attrs={"__compiler_tensor_to_tile_mat_bridge": True},
                )
                result__tile: pl.Tile[[16, 32], pl.FP32, pl.Mem.Acc, pl.TileView(valid_shape=[16, 16])] = (
                    pl.tile.matmul(a_mat, b_slice__tile)
                )
                ret0__store = pl.tile.store(result__tile, [0, 0], ret0__out)
                return ret0__store

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_slice_alias_then_matmul_routes_load_to_mat(self):
        """tensor.slice → SSA alias → tensor.matmul emits tile.load(Mat).

        Reproduction of the qwen3 decode MLP-down pattern: the parser elides
        `y = x` aliases (e.g. from commented-out `pl.fillpad` wrappers), leaving
        a chain `slice → alias → matmul`. ConsumerSpaceCollector must propagate
        matmul's Mat demand backward through the alias so the slice lowers to
        a Mat-targeted load instead of the default Vec (which otherwise routes
        the whole scope through AIV and breaks the AIC/AIV split).
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[16, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.BF16]],
            ) -> pl.Tensor[[16, 128], pl.BF16]:
                a_slice: pl.Tensor[[16, 128], pl.BF16] = pl.slice(a, [16, 128], [0, 0])
                b_slice: pl.Tensor[[128, 128], pl.BF16] = pl.slice(b, [128, 128], [0, 0])
                a_alias: pl.Tensor[[16, 128], pl.BF16] = a_slice
                b_alias: pl.Tensor[[128, 128], pl.BF16] = b_slice
                c: pl.Tensor[[16, 128], pl.BF16] = pl.matmul(a_alias, b_alias)
                out_0: pl.Tensor[[16, 128], pl.BF16] = pl.assemble(out_0, c, [0, 0])
                return out_0

            @pl.function
            def main(
                self,
                a: pl.Tensor[[16, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
            ):
                out_0: pl.Tensor[[16, 128], pl.BF16] = pl.create_tensor([16, 128], dtype=pl.BF16)
                _result = self.main_incore_0(a, b, out_0)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[16, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.BF16]],
            ) -> pl.Tensor[[16, 128], pl.BF16]:
                a_slice__tile = pl.tile.load(a, [0, 0], [16, 128], [16, 128], target_memory=pl.Mem.Mat)
                b_slice__tile = pl.tile.load(b, [0, 0], [128, 128], [128, 128], target_memory=pl.Mem.Mat)
                a_alias: pl.Tile[[16, 128], pl.BF16, pl.Mem.Mat] = a_slice__tile
                b_alias: pl.Tile[[128, 128], pl.BF16, pl.Mem.Mat] = b_slice__tile
                c__tile = pl.tile.matmul(a_alias, b_alias)
                out_0__tile = pl.tile.store(c__tile, [0, 0], out_0)
                return out_0__tile

            @pl.function
            def main(
                self,
                a: pl.Tensor[[16, 128], pl.BF16],
                b: pl.Tensor[[128, 128], pl.BF16],
            ):
                out_0 = pl.create_tensor([16, 128], dtype=pl.BF16)
                _result = self.main_incore_0(a, b, out_0)

        After = passes.convert_tensor_to_tile_ops()(Before)
        _assert_convert_output_equal(After, Expected)

    def test_slice_reshape_then_matmul_routes_load_to_mat(self):
        """tensor.slice → tensor.reshape → tensor.matmul emits tile.load(Mat).

        A singleton leading dimension is common when selecting one attention
        work item from a stacked rank-3 tensor.  The reshape is a zero-copy view,
        so the matmul's Mat demand must reach the rank-3 slice.  Otherwise the
        slice lowers to Vec and the compiler inserts an unnecessary AIV→AIC
        transfer for the entire operand.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                query: pl.Tensor[[128, 16, 128], pl.BF16],
                key: pl.Tensor[[128, 512, 128], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 512], pl.FP32]],
            ) -> pl.Tensor[[16, 512], pl.FP32]:
                query_3d = pl.slice(query, [1, 16, 128], [0, 0, 0])
                query_2d = pl.reshape(query_3d, [16, 128])
                key_3d = pl.slice(key, [1, 512, 128], [0, 0, 0])
                key_2d = pl.reshape(key_3d, [512, 128])
                scores = pl.matmul(query_2d, key_2d, b_trans=True, out_dtype=pl.FP32)
                out = pl.assemble(out, scores, [0, 0])
                return out

            @pl.function
            def main(
                self,
                query: pl.Tensor[[128, 16, 128], pl.BF16],
                key: pl.Tensor[[128, 512, 128], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 512], pl.FP32]],
            ) -> pl.Tensor[[16, 512], pl.FP32]:
                return self.main_incore_0(query, key, out)

        after = passes.convert_tensor_to_tile_ops()(Before)
        incore = after.get_function("main_incore_0")
        assert incore is not None

        loads = _find_calls_to(incore, "tile.load")
        assert len(loads) == 2
        for load in loads:
            result_type = load.type
            assert isinstance(result_type, ir.TileType)
            assert result_type.memory_space == pl.Mem.Mat

        reshapes = _find_calls_to(incore, "tile.reshape")
        assert len(reshapes) == 2
        for reshape in reshapes:
            result_type = reshape.type
            assert isinstance(result_type, ir.TileType)
            assert result_type.memory_space == pl.Mem.Mat

        assert not _find_calls_to(incore, "tile.move")

    def test_slice_chain_of_aliases_then_matmul(self):
        """Demand propagates through a chain of SSA aliases, not just one hop.

        Ensures the single reverse-order sweep over ``propagation_edges_`` handles
        transitive closure: slice → alias1 → alias2 → matmul must still reach
        the slice-produced var and push Mat onto the emitted tile.load.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[16, 128], pl.BF16],
                b: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.BF16]],
            ) -> pl.Tensor[[16, 64], pl.BF16]:
                a_slice: pl.Tensor[[16, 128], pl.BF16] = pl.slice(a, [16, 128], [0, 0])
                a_alias1: pl.Tensor[[16, 128], pl.BF16] = a_slice
                a_alias2: pl.Tensor[[16, 128], pl.BF16] = a_alias1
                c: pl.Tensor[[16, 64], pl.BF16] = pl.matmul(a_alias2, b)
                out_0: pl.Tensor[[16, 64], pl.BF16] = pl.assemble(out_0, c, [0, 0])
                return out_0

            @pl.function
            def main(
                self,
                a: pl.Tensor[[16, 128], pl.BF16],
                b: pl.Tensor[[128, 64], pl.BF16],
            ):
                out_0: pl.Tensor[[16, 64], pl.BF16] = pl.create_tensor([16, 64], dtype=pl.BF16)
                _result = self.main_incore_0(a, b, out_0)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[16, 128], pl.BF16],
                b: pl.Tensor[[128, 64], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 64], pl.BF16]],
            ) -> pl.Tensor[[16, 64], pl.BF16]:
                a_slice__tile = pl.tile.load(a, [0, 0], [16, 128], [16, 128], target_memory=pl.Mem.Mat)
                a_alias1: pl.Tile[[16, 128], pl.BF16, pl.Mem.Mat] = a_slice__tile
                a_alias2: pl.Tile[[16, 128], pl.BF16, pl.Mem.Mat] = a_alias1
                b__tile = pl.tile.load(b, [0, 0], [128, 64], [128, 64], target_memory=pl.Mem.Mat)
                c__tile = pl.tile.matmul(a_alias2, b__tile)
                out_0__tile = pl.tile.store(c__tile, [0, 0], out_0)
                return out_0__tile

            @pl.function
            def main(
                self,
                a: pl.Tensor[[16, 128], pl.BF16],
                b: pl.Tensor[[128, 64], pl.BF16],
            ):
                out_0 = pl.create_tensor([16, 64], dtype=pl.BF16)
                _result = self.main_incore_0(a, b, out_0)

        After = passes.convert_tensor_to_tile_ops()(Before)
        _assert_convert_output_equal(After, Expected)


class TestBridgedLoadSpaceDerivation:
    """A bridged `tile.load`'s memory space comes from the consuming tile op's
    `set_input_memory` declaration, not from a second copy in the conversion
    registry (issue #2480).

    The constraint and the load target are *different* values, which is what
    makes the derivation load-bearing rather than a rename. `tile.matmul`
    constrains its operands to L0A/L0B, but MTE2 fills no L0 buffer, so the
    bridge stages the operand in L1 and `InferTileMemorySpace` adds the last hop.
    Copying the constraint straight onto the load would emit
    `tile.load(target_memory=Left)` -- which `tile.load` does not reject, and
    which fails only in the backend, far from the declaration that caused it.
    """

    def test_cube_operand_stages_through_mat_not_its_constraint(self):
        """tile.matmul demands Left/Right; the bridged loads still land in Mat."""
        matmul_spec = ir.get_op_memory_spec("tile.matmul")
        assert matmul_spec is not None
        assert matmul_spec["input_constraints"][0] == [MemorySpace.Left]
        assert matmul_spec["input_constraints"][1] == [MemorySpace.Right]

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[16, 128], pl.BF16],
                b: pl.Tensor[[128, 64], pl.BF16],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                out: pl.Tensor[[16, 64], pl.FP32] = pl.tensor.matmul(a, b, out_dtype=pl.FP32)
                return out

            @pl.function
            def main(
                self,
                a: pl.Tensor[[16, 128], pl.BF16],
                b: pl.Tensor[[128, 64], pl.BF16],
            ):
                _out: pl.Tensor[[16, 64], pl.FP32] = self.main_incore_0(a, b)

        after_src = passes.convert_tensor_to_tile_ops()(Before).as_python()

        assert after_src.count("target_memory=pl.Mem.Mat") == 2
        # The constraint itself must never reach a load: no tload writes L0.
        assert "target_memory=pl.Mem.Left" not in after_src
        assert "target_memory=pl.Mem.Right" not in after_src

    def test_vector_operand_loads_into_its_declared_space(self):
        """A Vec-constrained consumer bridges straight into Vec -- no staging hop."""
        # The three operands tensor.scatter bridges are consumed by tile.scatter
        # (src, indexes) and by the preserve blend's tile.sel (the else-operand).
        scatter_spec = ir.get_op_memory_spec("tile.scatter")
        sel_spec = ir.get_op_memory_spec("tile.sel")
        assert scatter_spec is not None and sel_spec is not None
        assert scatter_spec["input_constraints"][1] == [MemorySpace.Vec]
        assert scatter_spec["input_constraints"][2] == [MemorySpace.Vec]
        assert sel_spec["input_constraints"][2] == [MemorySpace.Vec]

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                inp: pl.Tensor[[16, 8], pl.FP32],
                idx: pl.Tensor[[4, 8], pl.INT32],
                src: pl.Tensor[[4, 8], pl.FP32],
            ) -> pl.Tensor[[16, 8], pl.FP32]:
                out: pl.Tensor[[16, 8], pl.FP32] = pl.tensor.scatter(inp, dim=-1, index=idx, src=src)
                return out

            @pl.function
            def main(
                self,
                inp: pl.Tensor[[16, 8], pl.FP32],
                idx: pl.Tensor[[4, 8], pl.INT32],
                src: pl.Tensor[[4, 8], pl.FP32],
            ):
                _out: pl.Tensor[[16, 8], pl.FP32] = self.main_incore_0(inp, idx, src)

        after_src = passes.convert_tensor_to_tile_ops()(Before).as_python()

        assert after_src.count("target_memory=pl.Mem.Vec") >= 3
        assert "target_memory=pl.Mem.Mat" not in after_src

    def test_multi_space_constraint_bridges_to_the_canonical_first_entry(self):
        """`{Vec, Acc}` bridges to Vec: Acc has no inbound load path at all.

        Backends list the canonical (cheapest, no-move) space first, the same
        convention InferTileMemorySpace's demand collection reads. Taking the
        second entry here would ask for a `tile.load` into L0C, which no target
        implements.
        """
        remote_store_spec = ir.get_op_memory_spec("pld.tile.remote_store")
        assert remote_store_spec is not None
        constraints = remote_store_spec["input_constraints"]
        assert constraints[0] == [MemorySpace.Vec, MemorySpace.Acc]

    @pytest.mark.parametrize(
        ("flat_op", "batch_op"),
        [
            ("tile.matmul", "tile.batch_matmul"),
            ("tile.matmul_acc", "tile.batch_matmul_acc"),
        ],
    )
    def test_a_rank_dispatched_conversion_agrees_across_both_targets(self, flat_op, batch_op):
        """`tensor.matmul(_acc)` emits the batched op for an ND operand, so its
        requirement names both and they have to demand the same memory.

        The agreement is structural, not luck: `FlattenTileNdTo2D` unrolls the
        batched op into the flat one, so the same operand ends up in the same
        buffer either way. Deriving from the flat op alone would read an
        operator an ND call never becomes, which is the drift issue #2480 set
        out to remove. `BridgeSpaceOf` rejects a divergence when the conversion
        registry is built; this pins the declarations that feed it, so a change
        to one of the pair fails here with the two spaces named rather than only
        as an import-time throw.
        """
        flat_spec = ir.get_op_memory_spec(flat_op)
        batch_spec = ir.get_op_memory_spec(batch_op)
        assert flat_spec is not None and batch_spec is not None
        flat = flat_spec["input_constraints"]
        batch = batch_spec["input_constraints"]
        assert flat == batch, (
            f"{flat_op} and {batch_op} are the two targets of one rank dispatch but "
            f"demand different memory: {flat} vs {batch}"
        )


class TestScatterUpdateConversion:
    """tensor.scatter_update lowers to a whole-row tile.scatter (no tile.scatter_update)."""

    def test_scatter_update_lowers_to_tile_scatter(self):
        """scatter_update expands to flat-index tile.scatter + preserve blend, no scatter_update."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                index: pl.Tensor[[2, 4], pl.INT32],
                src: pl.Tensor[[8, 64], pl.FP16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP16]],
            ) -> pl.Tensor[[16, 64], pl.FP16]:
                buf: pl.Tensor[[16, 64], pl.FP16] = pl.create_tensor([16, 64], dtype=pl.FP16)
                result: pl.Tensor[[16, 64], pl.FP16] = pl.scatter_update(buf, -2, index, src)
                stored_output = pl.assemble(out, result, [0, 0])
                return stored_output

            @pl.function
            def main(
                self,
                index: pl.Tensor[[2, 4], pl.INT32],
                src: pl.Tensor[[8, 64], pl.FP16],
            ):
                main_incore_0_out = pl.create_tensor([16, 64], dtype=pl.FP16)
                _result: pl.Tensor[[16, 64], pl.FP16] = self.main_incore_0(index, src, main_incore_0_out)

        After = passes.convert_tensor_to_tile_ops()(Before)
        text = ir.python_print(After)
        # Assert exact op presence: scatter_update must lower to the index-form tile.scatter,
        # never the mask-form tile.scatter_mask (substring "tile.scatter" would match both).
        assert "pl.tile.scatter(" in text
        assert "pl.tile.scatter_mask(" not in text
        assert text.count("pl.tile.scatter(") >= 1
        assert "scatter_update" not in text
        # The flat-index narrowing cast must carry the declared `mode` attr: codegen reads
        # it unconditionally when emitting `pto.tcvt {rmode = ...}`. This i32 -> i16 index
        # cast cannot round, so it must be `none`(0), not `round`(2).
        casts = _find_calls_to(_require_function(After, "main_incore_0"), "tile.cast")
        assert len(casts) == 1, f"expected one flat-index cast, got {len(casts)}"
        assert dict(casts[0].kwargs)["mode"] == 0

    def test_scatter_update_fp16_rejects_oversized_flat_index(self):
        """2-byte dst with m*d > 32767 overflows the i16 flat index — must raise, not miscompile."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                index: pl.Tensor[[2, 4], pl.INT32],
                src: pl.Tensor[[8, 256], pl.FP16],
            ) -> pl.Tensor[[128, 256], pl.FP16]:  # m*d = 32768 > 32767
                buf: pl.Tensor[[128, 256], pl.FP16] = pl.create_tensor([128, 256], dtype=pl.FP16)
                result: pl.Tensor[[128, 256], pl.FP16] = pl.scatter_update(buf, -2, index, src)
                return result

            @pl.function
            def main(
                self,
                index: pl.Tensor[[2, 4], pl.INT32],
                src: pl.Tensor[[8, 256], pl.FP16],
            ) -> pl.Tensor[[128, 256], pl.FP16]:
                result: pl.Tensor[[128, 256], pl.FP16] = self.main_incore_0(index, src)
                return result

        with pytest.raises(ValueError, match="i16 flat-index limit"):
            passes.convert_tensor_to_tile_ops()(Before)

    def test_scatter_update_rejects_4d(self):
        """4D input type-checks but is not yet lowered — must raise a clear user error, not crash."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                index: pl.Tensor[[2, 4], pl.INT32],
                src: pl.Tensor[[2, 4, 1, 64], pl.FP32],
            ) -> pl.Tensor[[4, 4, 1, 64], pl.FP32]:
                buf: pl.Tensor[[4, 4, 1, 64], pl.FP32] = pl.create_tensor([4, 4, 1, 64], dtype=pl.FP32)
                result: pl.Tensor[[4, 4, 1, 64], pl.FP32] = pl.scatter_update(buf, -2, index, src)
                return result

            @pl.function
            def main(
                self,
                index: pl.Tensor[[2, 4], pl.INT32],
                src: pl.Tensor[[2, 4, 1, 64], pl.FP32],
            ) -> pl.Tensor[[4, 4, 1, 64], pl.FP32]:
                result: pl.Tensor[[4, 4, 1, 64], pl.FP32] = self.main_incore_0(index, src)
                return result

        with pytest.raises(ValueError, match="only 2D input/src is currently supported"):
            passes.convert_tensor_to_tile_ops()(Before)


class TestTensorFullConversion:
    def test_tensor_full_conversion(self):
        """tensor.full -> tile.full conversion."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self, x: pl.Tensor[[64], pl.FP32], ret0__out: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tensor[[64], pl.FP32] = pl.full([64], dtype=pl.FP32, value=0.0)
                y: pl.Tensor[[64], pl.FP32] = pl.add(t, x)
                stored_output = pl.assemble(ret0__out, y, [0])
                return stored_output

            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32]):
                ret0__out = pl.create_tensor([64], dtype=pl.FP32)
                _y: pl.Tensor[[64], pl.FP32] = self.main_incore_0(x, ret0__out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[64], pl.FP32],
                ret0__out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                x__tile = pl.load(x, [0], [64], [64])
                t__tile = pl.tile.full([64], dtype=pl.FP32, value=0.0)
                y__tile = pl.tile.add(t__tile, x__tile)
                ret0__store = pl.store(y__tile, [0], ret0__out)
                return ret0__store

            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32]):
                ret0__out = pl.create_tensor([64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                _y = self.main_incore_0(x, ret0__out)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)


class TestTensorCiConversion:
    def test_tensor_ci_conversion(self):
        """tensor.ci -> tile.ci conversion preserves dtype + descending kwargs."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self, x: pl.Tensor[[1, 32], pl.INT32], ret0__out: pl.Out[pl.Tensor[[1, 32], pl.INT32]]
            ) -> pl.Tensor[[1, 32], pl.INT32]:
                idx: pl.Tensor[[1, 32], pl.INT32] = pl.tensor.ci(0, [1, 32], dtype=pl.INT32, descending=True)
                y: pl.Tensor[[1, 32], pl.INT32] = pl.add(idx, x)
                stored_output = pl.assemble(ret0__out, y, [0, 0])
                return stored_output

            @pl.function
            def main(self, x: pl.Tensor[[1, 32], pl.INT32]):
                ret0__out = pl.create_tensor([1, 32], dtype=pl.INT32)
                _y: pl.Tensor[[1, 32], pl.INT32] = self.main_incore_0(x, ret0__out)

        # tensor.ci -> tile.ci, preserving dtype and the descending=True kwarg.
        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[1, 32], pl.INT32],
                ret0__out: pl.Out[pl.Tensor[[1, 32], pl.INT32]],
            ) -> pl.Tensor[[1, 32], pl.INT32]:
                x__tile = pl.load(x, [0, 0], [1, 32], [1, 32])
                idx__tile = pl.tile.ci(pl.const(0, pl.INT32), [1, 32], dtype=pl.INT32, descending=True)
                y__tile = pl.tile.add(idx__tile, x__tile)
                ret0__store = pl.store(y__tile, [0, 0], ret0__out)
                return ret0__store

            @pl.function
            def main(self, x: pl.Tensor[[1, 32], pl.INT32]):
                ret0__out = pl.create_tensor([1, 32], dtype=pl.INT32, layout=pl.TensorLayout.ND)
                _y = self.main_incore_0(x, ret0__out)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)


class TestTensorRandomConversion:
    def test_tensor_random_conversion(self):
        """tensor.random -> tile.random conversion preserves seeds, dtype and rounds."""

        # Use non-default dtype (INT32) and rounds (7) so a conversion bug that
        # dropped user-specified attrs would fail this structural comparison.
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self, x: pl.Tensor[[4, 256], pl.INT32], ret0__out: pl.Out[pl.Tensor[[4, 256], pl.INT32]]
            ) -> pl.Tensor[[4, 256], pl.INT32]:
                r: pl.Tensor[[4, 256], pl.INT32] = pl.tensor.random(
                    1, 2, 3, 4, 5, 6, [4, 256], dtype=pl.INT32, rounds=7
                )
                y: pl.Tensor[[4, 256], pl.INT32] = pl.add(r, x)
                stored_output = pl.assemble(ret0__out, y, [0, 0])
                return stored_output

            @pl.function
            def main(self, x: pl.Tensor[[4, 256], pl.INT32]):
                ret0__out = pl.create_tensor([4, 256], dtype=pl.INT32)
                _y: pl.Tensor[[4, 256], pl.INT32] = self.main_incore_0(x, ret0__out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[4, 256], pl.INT32],
                ret0__out: pl.Out[pl.Tensor[[4, 256], pl.INT32]],
            ) -> pl.Tensor[[4, 256], pl.INT32]:
                x__tile = pl.load(x, [0, 0], [4, 256], [4, 256])
                r__tile = pl.tile.random(1, 2, 3, 4, 5, 6, [4, 256], dtype=pl.INT32, rounds=7)
                y__tile = pl.tile.add(r__tile, x__tile)
                ret0__store = pl.store(y__tile, [0, 0], ret0__out)
                return ret0__store

            @pl.function
            def main(self, x: pl.Tensor[[4, 256], pl.INT32]):
                ret0__out = pl.create_tensor([4, 256], dtype=pl.INT32, layout=pl.TensorLayout.ND)
                _y = self.main_incore_0(x, ret0__out)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)


class TestAssembleParentStride:
    """Tests for physical stride propagation when assemble is in orchestration."""

    def test_out_param_naive_no_parent_stride(self):
        """Naive ConvertTensorToTileOps: Out param uses tile shape strides, not parent strides.

        The parent-stride optimization is handled by OptimizeOrchTensors (Pattern 2).
        After naive conversion, the Out param has shape [32, 32] with default strides.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[128, 128], pl.FP32],
                mb: pl.Scalar[pl.INDEX],
                nb: pl.Scalar[pl.INDEX],
                ret0__out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                tile: pl.Tensor[[32, 32], pl.FP32] = pl.slice(a, [32, 32], [mb, nb])
                stored_output = pl.assemble(ret0__out, tile, [0, 0])
                return stored_output

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                a: pl.Tensor[[128, 128], pl.FP32],
                c: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
            ) -> pl.Tensor[[128, 128], pl.FP32]:
                for mb, (c_iter,) in pl.range(0, 128, 32, init_values=(c,)):
                    for nb, (c_iter2,) in pl.range(0, 128, 32, init_values=(c_iter,)):
                        ret0__out = pl.create_tensor([32, 32], dtype=pl.FP32)
                        result: pl.Tensor[[32, 32], pl.FP32] = self.main_incore_0(a, mb, nb, ret0__out)
                        c_next: pl.Tensor[[128, 128], pl.FP32] = pl.assemble(c_iter2, result, [mb, nb])
                        c_rv = pl.yield_(c_next)
                    c_rv2 = pl.yield_(c_rv)
                return c_rv2

        # Naive conversion: the Out param has shape [32, 32] with default (tile-shape)
        # strides — no TensorView from parent strides. The parent-stride optimization
        # is handled later by OptimizeOrchTensors (Pattern 2). The orchestration
        # assemble stays a tensor.assemble.
        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[128, 128], pl.FP32],
                mb: pl.Scalar[pl.INDEX],
                nb: pl.Scalar[pl.INDEX],
                ret0__out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                tile__tile = pl.load(a, [mb, nb], [32, 32], [32, 32], target_memory=pl.Mem.Vec)
                ret0__store = pl.store(tile__tile, [0, 0], ret0__out)
                return ret0__store

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                a: pl.Tensor[[128, 128], pl.FP32],
                c: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
            ) -> pl.Tensor[[128, 128], pl.FP32]:
                for mb, (c_iter,) in pl.range(0, 128, 32, init_values=(c,)):
                    for nb, (c_iter2,) in pl.range(0, 128, 32, init_values=(c_iter,)):
                        ret0__out = pl.create_tensor([32, 32], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                        result = self.main_incore_0(a, mb, nb, ret0__out)
                        c_next = pl.assemble(c_iter2, result, [mb, nb])
                        c_rv = pl.yield_(c_next)
                    c_rv2 = pl.yield_(c_rv)
                return c_rv2

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)


class TestConvertSortOps:
    """Test conversion of tensor sort ops to tile sort ops."""

    @pytest.mark.parametrize(
        ("dtype", "out_shape"),
        [(DataType.FP32, [8, 64]), (DataType.FP16, [8, 128])],
    )
    def test_sort32_conversion(self, dtype, out_shape):
        """tensor.sort32 -> tile.load (src, idx) + tile.sort32 + tile.store."""
        before, expected = _make_pair(
            in_specs=[("src", [8, 32], dtype), ("idx", [8, 32], DataType.UINT32)],
            out_shape=out_shape,
            out_dtype=dtype,
            tensor_op=lambda ins: tensor_ops.sort32(ins[0], ins[1]),
            tile_op=lambda ts: tile_ops.sort32(ts[0], ts[1]),
        )
        _assert_convert_equal(before, expected)

    def test_mrgsort_format1_conversion(self):
        """tensor.mrgsort(block_len=...) -> tile.load + tile.mrgsort_format1 + tile.store."""
        before, expected = _make_pair(
            in_specs=[("src", [1, 128], DataType.FP32)],
            out_shape=[1, 128],
            out_dtype=DataType.FP32,
            tensor_op=lambda ins: tensor_ops.mrgsort(ins[0], block_len=64),
            tile_op=lambda ts: tile_ops.mrgsort(ts[0], block_len=64),
        )
        _assert_convert_equal(before, expected)

    def test_mrgsort_format2_conversion(self):
        """tensor.mrgsort(s0..s3) -> tile.loads + tile.create(tmp) + tile.mrgsort_format2 + store."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                s0: pl.Tensor[[1, 128], pl.FP32],
                s1: pl.Tensor[[1, 128], pl.FP32],
                s2: pl.Tensor[[1, 128], pl.FP32],
                s3: pl.Tensor[[1, 128], pl.FP32],
                out_0: pl.Out[pl.Tensor[[1, 512], pl.FP32]],
            ) -> pl.Tensor[[1, 512], pl.FP32]:
                out: pl.Tensor[[1, 512], pl.FP32] = pl.tensor.mrgsort(s0, s1, s2, s3)
                stored_output = pl.assemble(out_0, out, [0, 0])
                return stored_output

            @pl.function
            def main(
                self,
                s0: pl.Tensor[[1, 128], pl.FP32],
                s1: pl.Tensor[[1, 128], pl.FP32],
                s2: pl.Tensor[[1, 128], pl.FP32],
                s3: pl.Tensor[[1, 128], pl.FP32],
            ):
                out_0 = pl.create_tensor([1, 512], dtype=pl.FP32)
                _out: pl.Tensor[[1, 512], pl.FP32] = self.main_incore_0(s0, s1, s2, s3, out_0)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                s0: pl.Tensor[[1, 128], pl.FP32],
                s1: pl.Tensor[[1, 128], pl.FP32],
                s2: pl.Tensor[[1, 128], pl.FP32],
                s3: pl.Tensor[[1, 128], pl.FP32],
                out_0: pl.Out[pl.Tensor[[1, 512], pl.FP32]],
            ) -> pl.Tensor[[1, 512], pl.FP32]:
                s0_tile = pl.load(s0, [0, 0], [1, 128], target_memory=pl.Mem.Vec)
                s1_tile = pl.load(s1, [0, 0], [1, 128], target_memory=pl.Mem.Vec)
                s2_tile = pl.load(s2, [0, 0], [1, 128], target_memory=pl.Mem.Vec)
                s3_tile = pl.load(s3, [0, 0], [1, 128], target_memory=pl.Mem.Vec)
                mrgsort2_tmp = pl.tile.create([1, 512], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                out_tile = pl.tile.mrgsort(s0_tile, s1_tile, s2_tile, s3_tile, mrgsort2_tmp)
                out_store = pl.store(out_tile, [0, 0], out_0)
                return out_store

            @pl.function
            def main(
                self,
                s0: pl.Tensor[[1, 128], pl.FP32],
                s1: pl.Tensor[[1, 128], pl.FP32],
                s2: pl.Tensor[[1, 128], pl.FP32],
                s3: pl.Tensor[[1, 128], pl.FP32],
            ):
                out_0 = pl.create_tensor([1, 512], dtype=pl.FP32)
                _out = self.main_incore_0(s0, s1, s2, s3, out_0)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)


class TestConvertFlatGatherOp:
    @pytest.mark.parametrize("source_type", [ir.TensorType, ir.DistributedTensorType])
    @pytest.mark.parametrize("index_type", [ir.TensorType, ir.DistributedTensorType])
    def test_tensor_like_operands_use_gm_lowering(self, source_type, index_type):
        span = ir.Span.unknown()
        extra_specs = [
            ("src", source_type([ir.ConstInt(65536, DataType.INDEX, span)], DataType.FP32)),
            ("idx", index_type([ir.ConstInt(n, DataType.INDEX, span) for n in (1, 16)], DataType.INT32)),
        ]
        before = _make_before(
            in_specs=[],
            extra_specs=extra_specs,
            out_shape=[1, 16],
            out_dtype=DataType.FP32,
            body=lambda ib, ins, extras: ib.let("y", tensor_ops.gather(extras[0], extras[1])),
        )

        def expected_body(ib, ins, extras):
            idx = ib.let(
                "gather_idx",
                tile_ops.load(extras[1], [0, 0], [1, 16], [1, 16], target_memory=MemorySpace.Vec),
            )
            return ib.let("y_tile", tile_ops.mgather(extras[0], idx, coalesce="elem"))

        expected = _make_expected(
            in_specs=[],
            extra_specs=extra_specs,
            out_shape=[1, 16],
            out_dtype=DataType.FP32,
            body=expected_body,
            preload=False,
        )
        ir.assert_structural_equal(passes.convert_tensor_to_tile_ops()(before), expected)

    def test_tensor_index_lowered_to_mat_is_rejected(self):
        def body(ib, ins):
            idx = ib.let("idx", tensor_ops.create_l1([1, 16], DataType.INT32))
            return ib.let("y", tensor_ops.gather(ins[0], index=idx))

        before = _make_before(
            in_specs=[("src", [65536], DataType.FP32)], out_shape=[1, 16], out_dtype=DataType.FP32, body=body
        )
        with pytest.raises(ValueError, match="indices in Vec"):
            passes.convert_tensor_to_tile_ops()(before)

    def test_converter_rechecks_index_layout(self):
        def body(ib, ins):
            idx = ib.let("idx", tile_ops.load(ins[1], [0, 0], [16, 16], target_memory=MemorySpace.Vec))
            idx = ib.let("transposed", tile_ops.transpose_view(idx))
            # A typed call models IR supplied by an earlier transform; the
            # converter must check the actual lowered operand as well.
            call = ir.Call(
                ir.get_op("tensor.gather"),
                [ins[0], idx],
                ir.TensorType([16, 16], DataType.FP32),
                ir.Span.unknown(),
            )
            return ib.let("y", call)

        before = _make_before(
            in_specs=[("src", [1024], DataType.FP32), ("idx", [16, 16], DataType.INT32)],
            out_shape=[16, 16],
            out_dtype=DataType.FP32,
            body=body,
        )
        with pytest.raises(ValueError, match="indices with an unboxed row-major layout"):
            passes.convert_tensor_to_tile_ops()(before)

    def test_gm_source_is_not_loaded(self):
        specs = [("src", [65536], DataType.FP32), ("idx", [1, 16], DataType.INT32)]
        before = _make_before(
            in_specs=specs,
            out_shape=[1, 16],
            out_dtype=DataType.FP32,
            body=lambda ib, ins: ib.let("y", tensor_ops.gather(ins[0], index=ins[1])),
        )

        def expected_body(ib, ins):
            idx = ib.let(
                "gather_idx", tile_ops.load(ins[1], [0, 0], [1, 16], [1, 16], target_memory=MemorySpace.Vec)
            )
            return ib.let("y_tile", tile_ops.mgather(ins[0], idx, coalesce="elem"))

        expected = _make_expected(
            in_specs=specs,
            out_shape=[1, 16],
            out_dtype=DataType.FP32,
            body=expected_body,
            preload=False,
        )
        after = passes.convert_tensor_to_tile_ops()(before)
        ir.assert_structural_equal(after, expected)
        ir.assert_structural_equal(parse(str(before)), before)

    @pytest.mark.parametrize("dtype", [DataType.FP16, DataType.FP32, DataType.INT16, DataType.INT32])
    @pytest.mark.parametrize(
        "source_mode", ["computed", "alias", "valid", "strided", "strided_alias", "strided_valid"]
    )
    def test_computed_source_uses_tile_gather(self, dtype, source_mode):
        specs = [("src", [4, 32], dtype), ("idx", [1, 16], DataType.INT32)]

        def before_body(ib, ins):
            local = ib.let("local", tensor_ops.add(ins[0], 1))
            if source_mode.startswith("strided"):
                local = ib.let("window", tensor_ops.slice(local, [4, 16], [0, 16]))
            if source_mode.endswith("alias"):
                local = ib.let("alias", local)
            if source_mode.endswith("valid"):
                local = ib.let(
                    "valid",
                    tensor_ops.set_validshape(local, 3, 16 if source_mode.startswith("strided") else 32),
                )
            return ib.let("y", tensor_ops.gather(local, index=ins[1]))

        before = _make_before(in_specs=specs, out_shape=[1, 16], out_dtype=dtype, body=before_body)

        def expected_body(ib, ins):
            src = ib.let("src_tile", tile_ops.load(ins[0], [0, 0], [4, 32]))
            local = ib.let("local_tile", tile_ops.add(src, 1))
            shape = [4, 16] if source_mode.startswith("strided") else [4, 32]
            if source_mode.startswith("strided"):
                local = ib.let("window_tile", tile_ops.slice(local, shape, [0, 16]))
            if source_mode.endswith("alias"):
                local = ib.let("alias", local)
            if source_mode.endswith("valid"):
                local = ib.let("valid_tile", tile_ops.set_validshape(local, 3, shape[1]))
            idx = ib.let(
                "gather_idx", tile_ops.load(ins[1], [0, 0], [1, 16], [1, 16], target_memory=MemorySpace.Vec)
            )
            packed = local
            if source_mode.startswith("strided"):
                packed = ib.let(
                    "gather_src",
                    tile_ops.adds(local, 0)
                    if dtype in (DataType.INT16, DataType.INT32)
                    else tile_ops.extract(local, 0, 0, shape, target_memory=MemorySpace.Vec),
                )
            tmp = ib.let("gather_tmp", tile_ops.create([1, 16], DataType.INT32, MemorySpace.Vec))
            valid_tmp = ib.let("gather_tmp_valid", tile_ops.set_validshape(tmp, 1, 16))
            result = ib.let("gather_flat", tile_ops.gather(packed, idx, valid_tmp))
            return ib.let("y_tile", tile_ops.set_validshape(result, 1, 16))

        expected = _make_expected(
            in_specs=specs,
            out_shape=[1, 16],
            out_dtype=dtype,
            body=expected_body,
            preload=False,
        )
        after = passes.convert_tensor_to_tile_ops()(before)
        ir.assert_structural_equal(after, expected)

    @pytest.mark.parametrize("dtype", [DataType.FP32, DataType.INT32])
    def test_unknown_tile_parameter_keeps_packing(self, dtype):
        specs = [("idx", [1, 16], DataType.INT32)]
        extras: list[ExtraSpec] = [("src", ir.TileType([4, 32], dtype, memory_space=MemorySpace.Vec))]
        before = _make_before(
            in_specs=specs,
            extra_specs=extras,
            out_shape=[1, 16],
            out_dtype=dtype,
            body=lambda ib, ins, extra: ib.let("y", tensor_ops.gather(extra[0], ins[0])),
        )

        def expected_body(ib, ins, extra):
            idx = ib.let(
                "gather_idx", tile_ops.load(ins[0], [0, 0], [1, 16], [1, 16], target_memory=MemorySpace.Vec)
            )
            packed = ib.let(
                "gather_src",
                tile_ops.adds(extra[0], 0)
                if dtype == DataType.INT32
                else tile_ops.extract(extra[0], 0, 0, [4, 32], target_memory=MemorySpace.Vec),
            )
            tmp = ib.let("gather_tmp", tile_ops.create([1, 16], DataType.INT32, MemorySpace.Vec))
            valid_tmp = ib.let("gather_tmp_valid", tile_ops.set_validshape(tmp, 1, 16))
            result = ib.let("gather_flat", tile_ops.gather(packed, idx, valid_tmp))
            return ib.let("y_tile", tile_ops.set_validshape(result, 1, 16))

        expected = _make_expected(
            in_specs=specs,
            extra_specs=extras,
            out_shape=[1, 16],
            out_dtype=dtype,
            body=expected_body,
            preload=False,
        )
        ir.assert_structural_equal(passes.convert_tensor_to_tile_ops()(before), expected)

    def test_unaligned_on_chip_rows_rejected(self):
        specs = [("src", [4, 15], DataType.FP32), ("idx", [1, 16], DataType.INT32)]

        def body(ib, ins):
            local = ib.let("local", tensor_ops.add(ins[0], 1))
            return ib.let("y", tensor_ops.gather(local, index=ins[1]))

        before = _make_before(in_specs=specs, out_shape=[1, 16], out_dtype=DataType.FP32, body=body)
        with pytest.raises(ValueError, match="32-byte aligned"):
            passes.convert_tensor_to_tile_ops()(before)


class TestConvertGatherOp:
    """Test conversion of tensor.gather (MVP: 2D + dim=-1).

    UT transforms conftest pins Ascend950 (A5), so the default path is the
    full-tile flat-index lowering. A separate test switches to Ascend910 to
    lock the legacy per-row loop.
    """

    def test_gather_conversion(self):
        """A5: tensor.gather -> full-tile load + flat index + one tile.gather."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                inp: pl.Tensor[[4, 16], pl.FP32],
                idx: pl.Tensor[[4, 3], pl.INT32],
                ret0__out: pl.Out[pl.Tensor[[4, 3], pl.FP32]],
            ) -> pl.Tensor[[4, 3], pl.FP32]:
                out: pl.Tensor[[4, 3], pl.FP32] = pl.tensor.gather(inp, dim=-1, index=idx)
                stored_output = pl.assemble(ret0__out, out, [0, 0])
                return stored_output

            @pl.function
            def main(
                self,
                inp: pl.Tensor[[4, 16], pl.FP32],
                idx: pl.Tensor[[4, 3], pl.INT32],
            ):
                ret0__out = pl.create_tensor([4, 3], dtype=pl.FP32)
                _out: pl.Tensor[[4, 3], pl.FP32] = self.main_incore_0(inp, idx, ret0__out)

        # Odd K (=3) uses row_expand_add fallback; one full-tile gather, no per-row loop.
        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                inp: pl.Tensor[[4, 16], pl.FP32],
                idx: pl.Tensor[[4, 3], pl.INT32],
                ret0__out: pl.Out[pl.Tensor[[4, 3], pl.FP32]],
            ) -> pl.Tensor[[4, 3], pl.FP32]:
                gather_inp = pl.tile.load(inp, [0, 0], [4, 16], [4, 16], target_memory=pl.Mem.Vec)
                gather_idx = pl.tile.load(idx, [0, 0], [4, 3], [4, 3], target_memory=pl.Mem.Vec)
                gather_ci_rows = pl.tile.ci(pl.const(0, pl.INT32), [1, 4], dtype=pl.INT32, descending=False)
                gather_row_arange = pl.tile.reshape(gather_ci_rows, [4, 1])
                gather_row_base = pl.tile.muls(gather_row_arange, pl.const(16, pl.INT32))
                gather_flat_idx = pl.tile.row_expand_add(gather_idx, gather_row_base)
                gather_tmp = pl.tile.create([4, 3], dtype=pl.INT32, target_memory=pl.Mem.Vec)
                gather = pl.tile.gather(gather_inp, gather_flat_idx, gather_tmp)
                out__tile: pl.Tile[[4, 3], pl.FP32, pl.Mem.Vec] = gather
                ret0__store = pl.tile.store(out__tile, [0, 0], ret0__out)
                return ret0__store

            @pl.function
            def main(
                self,
                inp: pl.Tensor[[4, 16], pl.FP32],
                idx: pl.Tensor[[4, 3], pl.INT32],
            ):
                ret0__out = pl.tensor.create([4, 3], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                _out = self.main_incore_0(inp, idx, ret0__out)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_gather_int16_index_casts_carry_mode(self):
        """A5 INT16-index gather: both flat-index tile.casts carry the `mode` attr.

        An INT16 index (legal with a 16-bit input) is widened to INT32 for the flat-index
        arithmetic and narrowed back afterwards. Codegen reads `mode` unconditionally when
        emitting `pto.tcvt {rmode = ...}`; both casts are int -> int and cannot round, so
        each must carry `none`(0).
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                inp: pl.Tensor[[4, 16], pl.FP16],
                idx: pl.Tensor[[4, 8], pl.INT16],
            ) -> pl.Tensor[[4, 8], pl.FP16]:
                out: pl.Tensor[[4, 8], pl.FP16] = pl.tensor.gather(inp, dim=-1, index=idx)
                return out

            @pl.function
            def main(
                self,
                inp: pl.Tensor[[4, 16], pl.FP16],
                idx: pl.Tensor[[4, 8], pl.INT16],
            ):
                _out: pl.Tensor[[4, 8], pl.FP16] = self.main_incore_0(inp, idx)

        After = passes.convert_tensor_to_tile_ops()(Before)
        casts = _find_calls_to(_require_function(After, "main_incore_0"), "tile.cast")
        assert len(casts) == 2, f"expected widen + narrow casts, got {len(casts)}"
        for cast in casts:
            assert dict(cast.kwargs)["mode"] == 0

    def test_gather_conversion_expand(self):
        """A5 expand gather (K > S1): flat uses src cols, not output cols."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                inp: pl.Tensor[[4, 32], pl.FP32],
                idx: pl.Tensor[[4, 64], pl.INT32],
                ret0__out: pl.Out[pl.Tensor[[4, 64], pl.FP32]],
            ) -> pl.Tensor[[4, 64], pl.FP32]:
                out: pl.Tensor[[4, 64], pl.FP32] = pl.tensor.gather(inp, dim=-1, index=idx)
                stored_output = pl.assemble(ret0__out, out, [0, 0])
                return stored_output

            @pl.function
            def main(
                self,
                inp: pl.Tensor[[4, 32], pl.FP32],
                idx: pl.Tensor[[4, 64], pl.INT32],
            ):
                ret0__out = pl.create_tensor([4, 64], dtype=pl.FP32)
                _out: pl.Tensor[[4, 64], pl.FP32] = self.main_incore_0(inp, idx, ret0__out)

        # Aligned K (=64): linear arange → divs → muls(src_cols=32) → add.
        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                inp: pl.Tensor[[4, 32], pl.FP32],
                idx: pl.Tensor[[4, 64], pl.INT32],
                ret0__out: pl.Out[pl.Tensor[[4, 64], pl.FP32]],
            ) -> pl.Tensor[[4, 64], pl.FP32]:
                gather_inp = pl.tile.load(inp, [0, 0], [4, 32], [4, 32], target_memory=pl.Mem.Vec)
                gather_idx = pl.tile.load(idx, [0, 0], [4, 64], [4, 64], target_memory=pl.Mem.Vec)
                gather_lin = pl.tile.ci(pl.const(0, pl.INT32), [1, 256], dtype=pl.INT32, descending=False)
                gather_lin2d = pl.tile.reshape(gather_lin, [4, 64])
                gather_row_ids = pl.tile.divs(gather_lin2d, pl.const(64, pl.INT32))
                gather_row_base = pl.tile.muls(gather_row_ids, pl.const(32, pl.INT32))
                gather_flat_idx = pl.tile.add(gather_idx, gather_row_base)
                gather_tmp = pl.tile.create([4, 64], dtype=pl.INT32, target_memory=pl.Mem.Vec)
                gather = pl.tile.gather(gather_inp, gather_flat_idx, gather_tmp)
                out__tile: pl.Tile[[4, 64], pl.FP32, pl.Mem.Vec] = gather
                ret0__store = pl.tile.store(out__tile, [0, 0], ret0__out)
                return ret0__store

            @pl.function
            def main(
                self,
                inp: pl.Tensor[[4, 32], pl.FP32],
                idx: pl.Tensor[[4, 64], pl.INT32],
            ):
                ret0__out = pl.tensor.create([4, 64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                _out = self.main_incore_0(inp, idx, ret0__out)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_gather_conversion_a2a3_per_row(self):
        """Non-A5 keeps the legacy per-row single-row gather loop."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        try:

            @pl.program
            class Before:
                @pl.function(type=pl.FunctionType.InCore)
                def main_incore_0(
                    self,
                    inp: pl.Tensor[[4, 16], pl.FP32],
                    idx: pl.Tensor[[4, 3], pl.INT32],
                ) -> pl.Tensor[[4, 3], pl.FP32]:
                    out: pl.Tensor[[4, 3], pl.FP32] = pl.tensor.gather(inp, dim=-1, index=idx)
                    return out

                @pl.function
                def main(
                    self,
                    inp: pl.Tensor[[4, 16], pl.FP32],
                    idx: pl.Tensor[[4, 3], pl.INT32],
                ):
                    _out: pl.Tensor[[4, 3], pl.FP32] = self.main_incore_0(inp, idx)

            @pl.program
            class Expected:
                @pl.function(type=pl.FunctionType.InCore)
                def main_incore_0(
                    self,
                    inp: pl.Tensor[[4, 16], pl.FP32],
                    idx: pl.Tensor[[4, 3], pl.INT32],
                    ret0__out: pl.Out[pl.Tensor[[4, 3], pl.FP32]],
                ) -> pl.Tensor[[4, 3], pl.FP32]:
                    gather_acc_init = pl.tile.create([4, 3], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                    for gather_lv, (gather_ia,) in pl.range(4, init_values=(gather_acc_init,)):
                        gather_inp_row = pl.tile.load(
                            inp, [gather_lv, 0], [1, 16], [1, 16], target_memory=pl.Mem.Vec
                        )
                        gather_idx_row = pl.tile.load(
                            idx, [gather_lv, 0], [1, 3], [1, 3], target_memory=pl.Mem.Vec
                        )
                        gather_row_tmp = pl.tile.create([1, 3], dtype=pl.INT32, target_memory=pl.Mem.Vec)
                        gather_row = pl.tile.gather(gather_inp_row, gather_idx_row, gather_row_tmp)
                        gather_asmbl = pl.tile.assemble(gather_ia, gather_row, [gather_lv, 0])
                        gather_rv = pl.yield_(gather_asmbl)
                    out__tile: pl.Tile[[4, 3], pl.FP32, pl.Mem.Vec] = gather_rv
                    ret0__store = pl.tile.store(out__tile, [0, 0], ret0__out)
                    return ret0__store

                @pl.function
                def main(
                    self,
                    inp: pl.Tensor[[4, 16], pl.FP32],
                    idx: pl.Tensor[[4, 3], pl.INT32],
                ):
                    ret0__out = pl.tensor.create([4, 3], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                    _out = self.main_incore_0(inp, idx, ret0__out)

            After = passes.convert_tensor_to_tile_ops()(Before)
            ir.assert_structural_equal(After, Expected)
        finally:
            backend.reset_for_testing()
            backend.set_backend_type(BackendType.Ascend950)

    def test_gather_conversion_with_tile_input(self):
        """tensor.gather whose input was already demoted to a tile by an upstream conversion.

        Regression test for the case the converter previously crashed with
        CHECK(input_tensor_type): a local tensor.create + tensor.assemble feeds
        tensor.gather, so by the time gather is visited its `input` arg is a
        TileType. On A5 the converter emits a full-tile slice + flat gather.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                src: pl.Tensor[[4, 16], pl.FP32],
                idx: pl.Tensor[[4, 3], pl.INT32],
                ret0__out: pl.Out[pl.Tensor[[4, 3], pl.FP32]],
            ) -> pl.Tensor[[4, 3], pl.FP32]:
                tmp: pl.Tensor[[4, 16], pl.FP32] = pl.create_tensor([4, 16], dtype=pl.FP32)
                tmp_1: pl.Tensor[[4, 16], pl.FP32] = pl.assemble(tmp, src, [0, 0])
                out: pl.Tensor[[4, 3], pl.FP32] = pl.tensor.gather(tmp_1, dim=-1, index=idx)
                stored_output = pl.assemble(ret0__out, out, [0, 0])
                return stored_output

            @pl.function
            def main(
                self,
                src: pl.Tensor[[4, 16], pl.FP32],
                idx: pl.Tensor[[4, 3], pl.INT32],
            ):
                ret0__out = pl.create_tensor([4, 3], dtype=pl.FP32)
                _out: pl.Tensor[[4, 3], pl.FP32] = self.main_incore_0(src, idx, ret0__out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                src: pl.Tensor[[4, 16], pl.FP32],
                idx: pl.Tensor[[4, 3], pl.INT32],
                ret0__out: pl.Out[pl.Tensor[[4, 3], pl.FP32]],
            ) -> pl.Tensor[[4, 3], pl.FP32]:
                tmp__tile = pl.tile.create([4, 16], dtype=pl.FP32)
                assemble_src = pl.tile.load(src, [0, 0], [4, 16], [4, 16], target_memory=pl.Mem.Vec)
                tmp_1__tile = pl.tile.assemble(tmp__tile, assemble_src, [0, 0])
                gather_inp = pl.tile.slice(tmp_1__tile, [4, 16], [0, 0], [4, 16])
                gather_src_alloc = pl.tile.create([4, 16], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                gather_src_copy = pl.tile.assemble(gather_src_alloc, gather_inp, [0, 0])
                gather_idx = pl.tile.load(idx, [0, 0], [4, 3], [4, 3], target_memory=pl.Mem.Vec)
                gather_ci_rows = pl.tile.ci(pl.const(0, pl.INT32), [1, 4], dtype=pl.INT32, descending=False)
                gather_row_arange = pl.tile.reshape(gather_ci_rows, [4, 1])
                gather_row_base = pl.tile.muls(gather_row_arange, pl.const(16, pl.INT32))
                gather_flat_idx = pl.tile.row_expand_add(gather_idx, gather_row_base)
                gather_tmp = pl.tile.create([4, 3], dtype=pl.INT32, target_memory=pl.Mem.Vec)
                gather = pl.tile.gather(gather_src_copy, gather_flat_idx, gather_tmp)
                out__tile: pl.Tile[[4, 3], pl.FP32, pl.Mem.Vec] = gather
                ret0__store = pl.tile.store(out__tile, [0, 0], ret0__out)
                return ret0__store

            @pl.function
            def main(
                self,
                src: pl.Tensor[[4, 16], pl.FP32],
                idx: pl.Tensor[[4, 3], pl.INT32],
            ):
                ret0__out = pl.tensor.create([4, 3], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                _out = self.main_incore_0(src, idx, ret0__out)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_gather_conversion_strided_tile_source_materializes(self):
        """A5 flat-index gather materializes a strided tile.slice source.

        Regression for the strided-source corruption (DeepSeek sparse_attn
        inverse-RoPE): flat[i,j] = i*src_cols + idx assumes the source is stored
        row-major with stride == src_cols, but a tile.slice view of a wider tile
        (rope = full[:, nope:head]) keeps the parent's wider stride, so every row
        past the first is misaddressed. The converter now copies the TileType
        source into a fresh contiguous tile (tile.create + tile.assemble) before
        the flat-index tile.gather. The contiguous TensorType path
        (test_gather_conversion) already materializes via tile.load and is not
        copied.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                src: pl.Tensor[[4, 16], pl.FP32],
                idx: pl.Tensor[[4, 8], pl.INT32],
                ret0__out: pl.Out[pl.Tensor[[4, 8], pl.FP32]],
            ) -> pl.Tensor[[4, 8], pl.FP32]:
                full: pl.Tensor[[4, 16], pl.FP32] = pl.create_tensor([4, 16], dtype=pl.FP32)
                full_1: pl.Tensor[[4, 16], pl.FP32] = pl.assemble(full, src, [0, 0])
                rope = full_1[:, 8:16]
                out: pl.Tensor[[4, 8], pl.FP32] = pl.tensor.gather(rope, dim=-1, index=idx)
                stored_output = pl.assemble(ret0__out, out, [0, 0])
                return stored_output

            @pl.function
            def main(
                self,
                src: pl.Tensor[[4, 16], pl.FP32],
                idx: pl.Tensor[[4, 8], pl.INT32],
            ):
                ret0__out = pl.create_tensor([4, 8], dtype=pl.FP32)
                _out: pl.Tensor[[4, 8], pl.FP32] = self.main_incore_0(src, idx, ret0__out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                src: pl.Tensor[[4, 16], pl.FP32],
                idx: pl.Tensor[[4, 8], pl.INT32],
                ret0__out: pl.Out[pl.Tensor[[4, 8], pl.FP32]],
            ) -> pl.Tensor[[4, 8], pl.FP32]:
                full__tile = pl.tile.create([4, 16], dtype=pl.FP32)
                assemble_src = pl.tile.load(src, [0, 0], [4, 16], [4, 16], target_memory=pl.Mem.Vec)
                full_1__tile = pl.tile.assemble(full__tile, assemble_src, [0, 0])
                rope__tile = pl.tile.slice(full_1__tile, [4, 8], [0, 8])
                gather_inp = pl.tile.slice(rope__tile, [4, 8], [0, 0], [4, 8])
                gather_src_alloc = pl.tile.create([4, 8], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                gather_src_copy = pl.tile.assemble(gather_src_alloc, gather_inp, [0, 0])
                gather_idx = pl.tile.load(idx, [0, 0], [4, 8], [4, 8], target_memory=pl.Mem.Vec)
                gather_lin = pl.tile.ci(pl.const(0, pl.INT32), [1, 32], dtype=pl.INT32, descending=False)
                gather_lin2d = pl.tile.reshape(gather_lin, [4, 8])
                gather_row_ids = pl.tile.divs(gather_lin2d, pl.const(8, pl.INT32))
                gather_row_base = pl.tile.muls(gather_row_ids, pl.const(8, pl.INT32))
                gather_flat_idx = pl.tile.add(gather_idx, gather_row_base)
                gather_tmp = pl.tile.create([4, 8], dtype=pl.INT32, target_memory=pl.Mem.Vec)
                gather = pl.tile.gather(gather_src_copy, gather_flat_idx, gather_tmp)
                out__tile: pl.Tile[[4, 8], pl.FP32, pl.Mem.Vec] = gather
                ret0__store = pl.tile.store(out__tile, [0, 0], ret0__out)
                return ret0__store

            @pl.function
            def main(
                self,
                src: pl.Tensor[[4, 16], pl.FP32],
                idx: pl.Tensor[[4, 8], pl.INT32],
            ):
                ret0__out = pl.tensor.create([4, 8], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                _out = self.main_incore_0(src, idx, ret0__out)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_gather_mask_conversion(self):
        """tensor.gather(mask_pattern=...) -> tile.load + tile.gather_mask + tile.store."""
        before, expected = _make_pair(
            in_specs=[("src", [8, 64], DataType.FP32)],
            out_shape=[8, 32],
            out_dtype=DataType.FP32,
            tensor_op=lambda ins: tensor_ops.gather(ins[0], mask_pattern=1),
            tile_op=lambda ts: tile_ops.gather_mask(ts[0], mask_pattern=1),
        )
        _assert_convert_equal(before, expected)


class TestConvertCmpOp:
    """Comparison materialization must not read unwritten predicate rows or bits."""

    @pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910, BackendType.Ascend950], indirect=True)
    @pytest.mark.parametrize("rhs_kind", ["scalar", "tensor"])
    @pytest.mark.parametrize("region", ["full", "rows", "columns", "dynamic"])
    def test_cmp_preserves_valid_region(self, rhs_kind, region, ascend_backend):
        # GLM vision's merger compares an [8, 128] tail tile with dynamic rows.
        # Also cover a non-byte-aligned column tail: the mask uses bytes, while
        # the materialized 0/1 result must retain the exact element count.
        specs = [("lhs", [8, 128], DataType.FP32)]
        if rhs_kind == "tensor":
            specs.append(("rhs", [8, 128], DataType.FP32))
        extras: list[ExtraSpec] = [("rows", ir.ScalarType(DataType.INDEX))] if region == "dynamic" else []

        def valid_shape(params) -> tuple[int | ir.Expr, int | ir.Expr]:
            if region == "dynamic":
                return params[0], 125
            return {"full": (8, 128), "rows": (3, 128), "columns": (8, 125)}[region]

        def before_body(ib, inputs, params=()):
            lhs = ib.let("lhs_valid", tensor_ops.set_validshape(inputs[0], *valid_shape(params)))
            rhs = inputs[1] if rhs_kind == "tensor" else ir.ConstFloat(0.0, DataType.FP32, ir.Span.unknown())
            return ib.let("result", tensor_ops.cmp(lhs, rhs, cmp_type=5))

        def expected_body(ib, inputs, params=()):
            shape = valid_shape(params)
            lhs = ib.let("lhs_valid", tile_ops.set_validshape(inputs[0], *shape))
            if rhs_kind == "tensor":
                mask = ib.let("mask", tile_ops.cmp(lhs, inputs[1], cmp_type=5))
            else:
                mask = ib.let("mask", tile_ops.cmps(lhs, 0.0, cmp_type=5))
            one = ib.let("one", tile_ops.full([8, 128], dtype=DataType.FP32, value=1.0))
            if region != "full":
                one = ib.let("one_valid", tile_ops.set_validshape(one, *shape))
            zero = ib.let("zero", tile_ops.full([8, 128], dtype=DataType.FP32, value=0.0))
            if region != "full":
                zero = ib.let("zero_valid", tile_ops.set_validshape(zero, *shape))
            # TSEL uses a UINT32 [1, 16] scratch on A2/A3 and UINT8 [1, 32] on A5.
            scratch_dtype, scratch_cols = (
                (DataType.UINT32, 16) if ascend_backend == BackendType.Ascend910 else (DataType.UINT8, 32)
            )
            scratch = ib.let(
                "scratch",
                tile_ops.create([1, scratch_cols], dtype=scratch_dtype, target_memory=MemorySpace.Vec),
            )
            return ib.let("result", tile_ops.sel(mask, one, zero, scratch))

        before = _make_before(
            in_specs=specs,
            out_shape=[8, 128],
            out_dtype=DataType.FP32,
            body=before_body,
            extra_specs=extras,
        )
        expected = _make_expected(
            in_specs=specs,
            out_shape=[8, 128],
            out_dtype=DataType.FP32,
            body=expected_body,
            extra_specs=extras,
        )
        _assert_convert_equal(before, expected)


class TestConvertScatterOp:
    """Test conversion of tensor.scatter (rank-2 dim=-1 MVP) and tensor.scatter_mask."""

    def test_scatter_conversion(self):
        """tensor.scatter -> tile.load(input/index/src) + flat-index build + tile.scatter."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                inp: pl.Tensor[[16, 8], pl.FP32],
                idx: pl.Tensor[[4, 8], pl.INT32],
                src: pl.Tensor[[4, 8], pl.FP32],
            ) -> pl.Tensor[[16, 8], pl.FP32]:
                out: pl.Tensor[[16, 8], pl.FP32] = pl.tensor.scatter(inp, dim=-1, index=idx, src=src)
                return out

            @pl.function
            def main(
                self,
                inp: pl.Tensor[[16, 8], pl.FP32],
                idx: pl.Tensor[[4, 8], pl.INT32],
                src: pl.Tensor[[4, 8], pl.FP32],
            ):
                _out: pl.Tensor[[16, 8], pl.FP32] = self.main_incore_0(inp, idx, src)

        # Runs under the autouse roundtrip instrument. The preserve blend emits
        # tile.cmps whose packed-mask result has valid_shape [N, 1] on a wider
        # physical tile; with #1498 fixed (parser now infers the implicit blayout
        # from the physical tile shape, not valid_shape) the print->parse roundtrip
        # holds, so this conversion no longer needs to be skipped.
        After = passes.convert_tensor_to_tile_ops()(Before)
        after_src = After.as_python()

        # tensor.scatter is fully lowered; the index-form tile call is present.
        # Exact-call match avoids the "tile.scatter" substring also matching
        # "tile.scatter_mask" (index form must not lower to the mask op).
        assert "tensor.scatter" not in after_src
        assert "pl.tile.scatter(" in after_src
        assert "pl.tile.scatter_mask(" not in after_src
        # Column index -> flat index: row_base via muls + row-broadcast add.
        assert "tile.muls" in after_src
        assert "tile.row_expand_add" in after_src
        # Preserve blend (pto.tscatter does not keep unwritten dst elements):
        # values + mask scatters into zeroed bases, then out = sel(mask != 0, values, input).
        # The select avoids a multiply-based blend (pto.tmul rejects bf16/i8).
        assert after_src.count("pl.tile.scatter(") == 2
        assert "tile.full" in after_src
        assert "tile.cmps" in after_src and "tile.sel" in after_src
        # Three Vec tile.load calls (one per tensor input).
        assert after_src.count("tile.load") >= 3
        # Phase 3 stores the resulting tile through an Out tensor param.
        assert "pl.Out[pl.Tensor[[16, 8]" in after_src

    def test_scatter_mask_conversion(self):
        """tensor.scatter_mask -> tile.load(input) + tile.load(dst) + tile.scatter_mask + tile.store."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                inp: pl.Tensor[[4, 8], pl.FP32],
                dst: pl.Tensor[[4, 16], pl.FP32],
            ) -> pl.Tensor[[4, 16], pl.FP32]:
                out: pl.Tensor[[4, 16], pl.FP32] = pl.tensor.scatter(inp, mask_pattern=1, dst=dst)
                return out

            @pl.function
            def main(
                self,
                inp: pl.Tensor[[4, 8], pl.FP32],
                dst: pl.Tensor[[4, 16], pl.FP32],
            ):
                _out: pl.Tensor[[4, 16], pl.FP32] = self.main_incore_0(inp, dst)

        After = passes.convert_tensor_to_tile_ops()(Before)
        after_src = After.as_python()

        assert "tensor.scatter_mask" not in after_src
        assert "pl.tile.scatter_mask(" in after_src
        assert "mask_pattern=1" in after_src
        assert "pl.Out[pl.Tensor[[4, 16]" in after_src


class TestWrapperForwardPropagation:
    """Phase 2a: propagate Phase-1 added Out params through Spmd/Group wrappers.

    When TransformIncoreFunction appends Out tensor params to an InCore
    signature, each Spmd/Group wrapper that forwards into that InCore must
    mirror the appended params on its own signature and forward them through
    the inner call — otherwise orchestration codegen's
    BuildWrapperReorderedParams invariant (every inner-call Var arg maps to a
    wrapper param) breaks and downstream codegen references an undeclared
    identifier.
    """

    def test_spmd_wrapper_forwards_added_output(self):
        """Spmd wrapper gains Out param mirroring the InCore's appended Out."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                return y

            @pl.function(type=pl.FunctionType.Spmd, attrs={"core_num": 4})
            def wrapper(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                y: pl.Tensor[[64], pl.FP32] = self.kernel(x)
                return y

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self, x: pl.Tensor[[64], pl.FP32]):
                _y: pl.Tensor[[64], pl.FP32] = self.wrapper(x)

        After = passes.convert_tensor_to_tile_ops()(Before)

        kernel = After.get_function("kernel")
        wrapper = After.get_function("wrapper")
        main = After.get_function("main")
        assert kernel is not None and wrapper is not None and main is not None

        # InCore gained one Out param (Phase 1).
        assert kernel.func_type == ir.FunctionType.InCore
        assert len(kernel.params) == 2
        assert kernel.param_directions[-1] == ir.ParamDirection.Out

        # Wrapper mirrors the signature change (Phase 2a) — still Spmd, same
        # attrs, one extra param matching the InCore's Out param type.
        assert wrapper.func_type == ir.FunctionType.Spmd
        assert wrapper.attrs.get("core_num") == 4
        assert len(wrapper.params) == 2
        assert wrapper.param_directions[0] == ir.ParamDirection.In
        assert wrapper.param_directions[-1] == ir.ParamDirection.Out
        assert ir.structural_equal(wrapper.params[-1].type, kernel.params[-1].type)

        # Wrapper's inner call now forwards the new Out arg (1 in + 1 out).
        inner_call = _find_first_call_to(wrapper, "kernel")
        assert inner_call is not None
        assert len(inner_call.args) == 2

        # Orchestration allocates the Out tensor and passes it to the wrapper
        # (Phase 2b, now covering both transformed InCore and transformed
        # wrappers via the merged callee map).
        assert main.func_type == ir.FunctionType.Orchestration
        assert _find_first_call_to(main, "tensor.create") is not None
        orch_call = _find_first_call_to(main, "wrapper")
        assert orch_call is not None
        assert len(orch_call.args) == 2

    def test_group_wrapper_forwards_added_output(self):
        """Group wrapper gains Out param mirroring the InCore's appended Out."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                return y

            @pl.function(type=pl.FunctionType.Group)
            def wrapper(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                y: pl.Tensor[[64], pl.FP32] = self.kernel(x)
                return y

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self, x: pl.Tensor[[64], pl.FP32]):
                _y: pl.Tensor[[64], pl.FP32] = self.wrapper(x)

        After = passes.convert_tensor_to_tile_ops()(Before)

        kernel = After.get_function("kernel")
        wrapper = After.get_function("wrapper")
        main = After.get_function("main")
        assert kernel is not None and wrapper is not None and main is not None

        assert wrapper.func_type == ir.FunctionType.Group
        assert len(wrapper.params) == 2
        assert wrapper.param_directions[-1] == ir.ParamDirection.Out
        assert ir.structural_equal(wrapper.params[-1].type, kernel.params[-1].type)

        inner_call = _find_first_call_to(wrapper, "kernel")
        assert inner_call is not None
        assert len(inner_call.args) == 2

        orch_call = _find_first_call_to(main, "wrapper")
        assert orch_call is not None
        assert len(orch_call.args) == 2

    def test_wrapper_without_transformed_incore_unchanged(self):
        """Wrapper that does NOT forward to a transformed InCore is pass-through.

        The callee InCore is already pure-tile (no tensor ops to lower), so
        Phase 1 appends zero Out params, ForwardedCallFinder finds no
        matching call, and Phase 2a leaves the wrapper's signature and its
        inner call arg list unchanged.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                x_tile: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                y_tile: pl.Tile[[64], pl.FP32] = pl.add(x_tile, x_tile)
                out_: pl.Tensor[[64], pl.FP32] = pl.store(y_tile, [0], out)
                return out_

            @pl.function(type=pl.FunctionType.Spmd, attrs={"core_num": 4})
            def wrapper(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                out_: pl.Tensor[[64], pl.FP32] = self.kernel(x, out)
                return out_

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                out_: pl.Tensor[[64], pl.FP32] = self.wrapper(x, out)
                return out_

        After = passes.convert_tensor_to_tile_ops()(Before)

        before_wrapper = Before.get_function("wrapper")
        after_wrapper = After.get_function("wrapper")
        assert before_wrapper is not None and after_wrapper is not None
        # Wrapper's signature and call-forwarding are untouched by Phase 2a.
        assert len(after_wrapper.params) == len(before_wrapper.params)
        assert after_wrapper.param_directions == before_wrapper.param_directions
        inner_call = _find_first_call_to(after_wrapper, "kernel")
        before_inner_call = _find_first_call_to(before_wrapper, "kernel")
        assert inner_call is not None and before_inner_call is not None
        assert len(inner_call.args) == len(before_inner_call.args)

    def test_wrapper_return_types_preserved_after_propagation(self):
        """Wrapper's ``return_types_`` is preserved (not overwritten with the inner
        callee's). The forward propagator mirrors Out *params* on the wrapper and
        rewrites the inner call to push extra Out args — it must not redeclare the
        wrapper's return signature, since non-transparent wrappers may construct
        tuple returns whose shape differs from the inner callee's.

        Common-case guard: the wrapper here just forwards ``return self.kernel(x)``,
        so its return arity (1) must stay 1 after propagation.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                return y

            @pl.function(type=pl.FunctionType.Spmd, attrs={"core_num": 4})
            def wrapper(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                y: pl.Tensor[[64], pl.FP32] = self.kernel(x)
                return y

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                y: pl.Tensor[[64], pl.FP32] = self.wrapper(x)
                return y

        before_wrapper = Before.get_function("wrapper")
        assert before_wrapper is not None
        before_return_types = list(before_wrapper.return_types)

        After = passes.convert_tensor_to_tile_ops()(Before)
        after_wrapper = After.get_function("wrapper")
        assert after_wrapper is not None
        after_return_types = list(after_wrapper.return_types)

        # Arity is preserved: a single-return wrapper stays a single-return wrapper.
        assert len(after_return_types) == len(before_return_types) == 1
        # The declared return type is structurally what the wrapper declared,
        # not the inner callee's post-transform store-call type.
        assert ir.structural_equal(after_return_types[0], before_return_types[0])


class TestSubmitCallSiteUpdate:
    """Phase 2b must update ``pl.submit`` call sites, not just plain ``Call`` ones.

    ``CallSiteUpdateMutator`` (and the wrapper-forward path) resolve the call on
    an AssignStmt RHS via ``As<Call>(...)``. ``Submit`` is a sibling ``ObjectKind``
    (not a ``Call`` subclass — see .claude/rules/pass-submit-awareness.md /
    ir-kind-traits.md), so a ``pl.submit(self.kernel, ...)`` inside
    ``pl.manual_scope`` is silently skipped. When the InCore callee gains an
    appended ``Out`` param in Phase 1, the submit call site must — exactly like
    the plain-call case (``test_call_inside_for_loop``) — insert a
    ``tensor.create`` and forward it as the new arg, while preserving Submit-ness
    and the trailing ``TASK_ID`` return element.
    """

    def test_submit_call_site_gets_tensor_create(self):
        """pl.submit to a transformed InCore must allocate + forward the appended Out.

        Mirrors ``test_call_inside_for_loop`` but launches the InCore via
        ``pl.submit`` inside ``pl.manual_scope``. The InCore ``kernel`` is lowered
        and gains ``ret0__out`` (Phase 1, unaffected by the call kind). The
        orchestration ``main`` must allocate ``ret0__out = pl.create_tensor(...)``
        before the submit and forward it as the second arg; the Submit's
        ``TASK_ID``-augmented tuple return is preserved (callee return type
        unchanged), so ``a``/``a_tid`` projections stay valid.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self, x: pl.Tensor[[64], pl.FP32], ret0__out: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                stored_output = pl.assemble(ret0__out, y, [0])
                return stored_output

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self, x: pl.Tensor[[64], pl.FP32]):
                with pl.manual_scope():
                    ret0__out = pl.create_tensor([64], dtype=pl.FP32)
                    _a, a_tid = pl.submit(self.kernel, x, ret0__out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                ret0__out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                x__tile = pl.load(x, [0], [64], [64])
                y__tile = pl.tile.add(x__tile, x__tile)
                ret0__store = pl.store(y__tile, [0], ret0__out)
                return ret0__store

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self, x: pl.Tensor[[64], pl.FP32]):
                with pl.manual_scope():
                    ret0__out = pl.create_tensor([64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                    _a, a_tid = pl.submit(self.kernel, x, ret0__out)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_submit_with_async_kernel_preserves_submit_and_no_staging(self):
        """A submitted async kernel stays a Submit, keeps its TaskId dep, and is unstaged.

        The async submit depends on a predecessor submit, so ``deps_`` is a
        non-empty use-def edge rather than an empty list. ``pass-submit-awareness``
        treats ``deps_`` as part of the use-def chain, and a conversion that drops
        or fails to rewrite a real TaskId would otherwise still pass here.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pld.DistributedTensor[[16, 64], pl.FP16],
                dst: pld.DistributedTensor[[16, 64], pl.FP16],
                peer: pl.Scalar[pl.INT32],
            ) -> pld.DistributedTensor[[16, 64], pl.FP16]:
                session = pld.system.make_session(pld.get_comm_ctx(dst))
                out, event = pld.tensor.put_async(dst, peer, src, session)
                pld.system.defer_wait_event(event)
                return out

            @pl.function(type=pl.FunctionType.InCore)
            def prepare(
                self, src: pld.DistributedTensor[[16, 64], pl.FP16]
            ) -> pld.DistributedTensor[[16, 64], pl.FP16]:
                return src

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                src: pld.DistributedTensor[[16, 64], pl.FP16],
                dst: pld.DistributedTensor[[16, 64], pl.FP16],
                peer: pl.Scalar[pl.INT32],
            ):
                with pl.manual_scope():
                    staged, prep_tid = pl.submit(self.prepare, src)
                    out, _tid = pl.submit(self.kernel, staged, dst, peer, deps=[prep_tid])
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pld.DistributedTensor[[16, 64], pl.FP16],
                dst: pl.InOut[pld.DistributedTensor[[16, 64], pl.FP16]],
                peer: pl.Scalar[pl.INT32],
            ) -> pld.DistributedTensor[[16, 64], pl.FP16]:
                session = pld.system.make_session(pld.get_comm_ctx(dst))
                pair = pl._dump.call(
                    "pld.tile.put_async",
                    [dst, peer, src, session],
                    pl.Tuple[pld.DistributedTensor[[16, 64], pl.FP16], pl.AsyncEvent],
                )
                out = pair[0]
                event = pair[1]
                pld.system.defer_wait_event(event)
                return out

            @pl.function(type=pl.FunctionType.InCore)
            def prepare(
                self, src: pld.DistributedTensor[[16, 64], pl.FP16]
            ) -> pld.DistributedTensor[[16, 64], pl.FP16]:
                return src

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                src: pld.DistributedTensor[[16, 64], pl.FP16],
                dst: pl.InOut[pld.DistributedTensor[[16, 64], pl.FP16]],
                peer: pl.Scalar[pl.INT32],
            ):
                with pl.manual_scope():
                    staged, prep_tid = pl.submit(self.prepare, src)
                    out, _tid = pl.submit(self.kernel, staged, dst, peer, deps=[prep_tid])
                return out

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)
        kernel = After.get_function("kernel")
        main = After.get_function("main")
        assert kernel is not None and main is not None
        assert kernel.param_directions[1] == ir.ParamDirection.InOut
        assert _find_first_call_to(kernel, ir.get_op("tile.create").name) is None
        assert _find_first_call_to(kernel, ir.get_op("pld.tile.put_async").name) is not None

        class _SubmitFinder(ir.IRVisitor):
            def __init__(self) -> None:
                super().__init__()
                self.found: list[ir.Submit] = []

            def visit_submit(self, op: ir.Submit) -> None:
                self.found.append(op)
                super().visit_submit(op)

        finder = _SubmitFinder()
        finder.visit_stmt(main.body)
        assert len(finder.found) == 2

        prepare_submit, async_submit = finder.found
        assert len(async_submit.args) == 3

        # The predecessor's TaskId must survive conversion as the async submit's
        # dependency. Identity is pinned by the structural comparison above --
        # ``Expected`` spells ``deps=[prep_tid]``, so a dep that is dropped or
        # rewritten to a different value fails there. These focused assertions
        # supplement it with the shape: the producer has no dependency, the
        # async submit has exactly one.
        assert len(prepare_submit.deps) == 0
        assert len(async_submit.deps) == 1


class TestSpmdBlockIdentityConversion:
    """tensor.get_block_idx / get_subblock_idx / get_block_num lower to tile.* form."""

    def test_get_block_idx_conversion(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self, x: pl.Tensor[[64], pl.FP32], ret0__out: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                idx: pl.Scalar[pl.INDEX] = pl.tensor.get_block_idx()
                # ``idx`` is INDEX; cast before use as a tensor scalar operand.
                y: pl.Tensor[[64], pl.FP32] = pl.add(x, pl.cast(idx, pl.INT32))
                stored_output = pl.assemble(ret0__out, y, [0])
                return stored_output

            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32]):
                ret0__out = pl.create_tensor([64], dtype=pl.FP32)
                _y: pl.Tensor[[64], pl.FP32] = self.main_incore_0(x, ret0__out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[64], pl.FP32],
                ret0__out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                x__tile = pl.load(x, [0], [64], [64])
                idx = pl.tile.get_block_idx()
                y__tile = pl.tile.adds(x__tile, pl.cast(idx, pl.INT32))
                ret0__store = pl.store(y__tile, [0], ret0__out)
                return ret0__store

            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32]):
                ret0__out = pl.create_tensor([64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                _y = self.main_incore_0(x, ret0__out)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_get_subblock_idx_conversion(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self, x: pl.Tensor[[64], pl.FP32], ret0__out: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                idx: pl.Scalar[pl.INDEX] = pl.tensor.get_subblock_idx()
                # ``idx`` is INDEX; cast before use as a tensor scalar operand.
                y: pl.Tensor[[64], pl.FP32] = pl.add(x, pl.cast(idx, pl.INT32))
                stored_output = pl.assemble(ret0__out, y, [0])
                return stored_output

            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32]):
                ret0__out = pl.create_tensor([64], dtype=pl.FP32)
                _y: pl.Tensor[[64], pl.FP32] = self.main_incore_0(x, ret0__out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[64], pl.FP32],
                ret0__out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                x__tile = pl.load(x, [0], [64], [64])
                idx = pl.tile.get_subblock_idx()
                y__tile = pl.tile.adds(x__tile, pl.cast(idx, pl.INT32))
                ret0__store = pl.store(y__tile, [0], ret0__out)
                return ret0__store

            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32]):
                ret0__out = pl.create_tensor([64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                _y = self.main_incore_0(x, ret0__out)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_get_block_num_conversion(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self, x: pl.Tensor[[64], pl.FP32], ret0__out: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                n: pl.Scalar[pl.INDEX] = pl.tensor.get_block_num()
                # ``n`` is INDEX; cast before use as a tensor scalar operand.
                y: pl.Tensor[[64], pl.FP32] = pl.add(x, pl.cast(n, pl.INT32))
                stored_output = pl.assemble(ret0__out, y, [0])
                return stored_output

            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32]):
                ret0__out = pl.create_tensor([64], dtype=pl.FP32)
                _y: pl.Tensor[[64], pl.FP32] = self.main_incore_0(x, ret0__out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[64], pl.FP32],
                ret0__out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                x__tile = pl.load(x, [0], [64], [64])
                n = pl.tile.get_block_num()
                y__tile = pl.tile.adds(x__tile, pl.cast(n, pl.INT32))
                ret0__store = pl.store(y__tile, [0], ret0__out)
                return ret0__store

            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32]):
                ret0__out = pl.create_tensor([64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                _y = self.main_incore_0(x, ret0__out)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_top_level_pl_aliases(self):
        """``pl.get_block_idx`` / ``get_subblock_idx`` / ``get_block_num`` emit tensor-scope
        ops and lower 1:1 to ``tile.*`` via ConvertTensorToTileOps."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self, x: pl.Tensor[[64], pl.FP32], ret0__out: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                i: pl.Scalar[pl.INDEX] = pl.get_block_idx()
                s: pl.Scalar[pl.INDEX] = pl.get_subblock_idx()
                n: pl.Scalar[pl.INDEX] = pl.get_block_num()
                # ``i + s + n`` is an INDEX scalar; cast before use as an operand.
                y: pl.Tensor[[64], pl.FP32] = pl.add(x, pl.cast(i + s + n, pl.INT32))
                stored_output = pl.assemble(ret0__out, y, [0])
                return stored_output

            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32]):
                ret0__out = pl.create_tensor([64], dtype=pl.FP32)
                _y: pl.Tensor[[64], pl.FP32] = self.main_incore_0(x, ret0__out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[64], pl.FP32],
                ret0__out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                x__tile = pl.load(x, [0], [64], [64])
                i = pl.tile.get_block_idx()
                s = pl.tile.get_subblock_idx()
                n = pl.tile.get_block_num()
                y__tile = pl.tile.adds(x__tile, pl.cast(i + s + n, pl.INT32))
                ret0__store = pl.store(y__tile, [0], ret0__out)
                return ret0__store

            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32]):
                ret0__out = pl.create_tensor([64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                _y = self.main_incore_0(x, ret0__out)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)


class TestWindowSliceIncoreConversion:
    """Issue #1694: a ``pld.DistributedTensor`` (window) slice / slice-assign
    inside an InCore scope must lower like a plain ``Tensor`` slice.

    #1685/#1672 made ``tensor.slice`` / ``tensor.assemble`` accept a window at
    the type/op-verification level, but ``ConvertTensorToTileOps`` still gated
    its lowering lambdas on the exact ``As<TensorType>()`` kind — so a window
    (its own ``ObjectKind::DistributedTensorType``) was rejected:

        pypto.InternalError: tensor.slice conversion: unexpected input type:
            DistributedTensorType

    Inside ``pl.at(CORE_GROUP)`` a window is just this rank's local GM, so its
    slice/assemble must lower to ``tile.load`` / ``tile.store`` exactly like a
    plain tensor. These tests reproduce the crash (before the fix they raise the
    InternalError above) and lock in the lowering afterwards.

    The slice is authored as its own statement — the already-flat shape this
    pass sees in a real compile, where ``FlattenCallExpr`` (pipeline position 6)
    hoists nested ``tensor.slice`` out of the slice-assign expression before
    ``ConvertTensorToTileOps`` (position 12) runs.
    """

    def test_window_source_slice_into_plain_tensor(self):
        """dispatch_ep idiom: read a window slice into a plain output.

        The window slice (``tensor.slice`` on a DistributedTensor) is the exact
        op that crashes at op_conversion_registry.cpp:307. It must lower to a
        ``tile.load`` from the local window, and the slice-assign into the plain
        output to a ``tile.store`` — no ``tensor.slice`` / ``tensor.assemble``
        may survive in the InCore body.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                recv_scale: pl.InOut[pld.DistributedTensor[[16, 8], pl.FP32]],
                out: pl.InOut[pl.Tensor[[16, 1], pl.FP32]],
            ):
                sub = pl.tensor.slice(recv_scale, [16, 1], [0, 0])  # window column 0
                out[0:16, 0:1] = sub
                return  # noqa: PLR1711  (DSL return terminator)

        After = passes.convert_tensor_to_tile_ops()(Before)
        kernel = After.get_function("kernel")
        assert kernel is not None, "kernel function missing after conversion"

        # The window slice must lower to tile.load; the slice-assign to tile.store.
        assert _find_first_call_to(kernel, "tile.load") is not None, (
            "window slice must lower to tile.load from local GM"
        )
        assert _find_first_call_to(kernel, "tile.store") is not None, (
            "slice-assign into the plain output must lower to tile.store"
        )
        # No tensor-level slice/assemble may survive the conversion.
        assert _find_first_call_to(kernel, "tensor.slice") is None, (
            "tensor.slice on a window must be lowered, not left unconverted"
        )
        assert _find_first_call_to(kernel, "tensor.assemble") is None, (
            "tensor.assemble into the output must be lowered, not left unconverted"
        )

    def test_plain_source_slice_assign_into_window_target(self):
        """combine_ep staging idiom: stage a plain slice into a window target.

        Reverse direction — the assemble *target* is the window. Exercises the
        ``tensor.assemble`` lowering gate (op_conversion_registry.cpp:326),
        which must accept a DistributedTensorType target and emit ``tile.store``
        into the local window (the store result keeps the window's kind).
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 8], pl.FP32],
                win: pl.InOut[pld.DistributedTensor[[16, 8], pl.FP32]],
            ):
                sub = pl.tensor.slice(src, [16, 8], [0, 0])
                win[0:16, 0:8] = sub
                return  # noqa: PLR1711  (DSL return terminator)

        After = passes.convert_tensor_to_tile_ops()(Before)
        kernel = After.get_function("kernel")
        assert kernel is not None, "kernel function missing after conversion"

        store_call = _find_first_call_to(kernel, "tile.store")
        assert store_call is not None, "slice-assign into a window target must lower to tile.store"
        # The tile.store into a window keeps the DistributedTensorType kind.
        assert isinstance(store_call.type, ir.DistributedTensorType), (
            f"tile.store into a window must stay DistributedTensorType, got {type(store_call.type).__name__}"
        )
        assert _find_first_call_to(kernel, "tensor.assemble") is None, (
            "tensor.assemble with a window target must be lowered, not left unconverted"
        )

    def test_direct_window_slice_then_store(self):
        """Minimal isolation of the crash: ``pl.tensor.slice`` directly on a
        window, staged into a local tile and stored — the only DTT-sensitive op
        is the ``tensor.slice`` itself."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                data: pl.InOut[pld.DistributedTensor[[16, 8], pl.FP32]],
                out: pl.InOut[pl.Tensor[[16, 8], pl.FP32]],
            ):
                sub = pl.tensor.slice(data, [16, 8], [0, 0])
                out[0:16, 0:8] = sub
                return  # noqa: PLR1711  (DSL return terminator)

        After = passes.convert_tensor_to_tile_ops()(Before)
        kernel = After.get_function("kernel")
        assert kernel is not None, "kernel function missing after conversion"
        assert _find_first_call_to(kernel, "tile.load") is not None
        assert _find_first_call_to(kernel, "tensor.slice") is None

    def test_cast_on_window_slice(self):
        """Issue #1694 follow-on: ``pl.cast`` must be polymorphic over a window
        slice. The cast reads the window as local GM and writes fresh local
        data, lowering to ``tile.load`` + ``tile.cast`` — its result is a plain
        tile, not a window view."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                routed: pl.InOut[pld.DistributedTensor[[1, 64], pl.BF16]],
                out: pl.InOut[pl.Tensor[[1, 64], pl.FP32]],
            ):
                y_slice = pl.tensor.slice(routed, [1, 64], [0, 0])
                y_f32 = pl.cast(y_slice, pl.FP32)
                out[0:1, 0:64] = y_f32
                return  # noqa: PLR1711  (DSL return terminator)

        After = passes.convert_tensor_to_tile_ops()(Before)
        kernel = After.get_function("kernel")
        assert kernel is not None, "kernel function missing after conversion"
        cast_call = _find_first_call_to(kernel, "tile.cast")
        assert cast_call is not None, "cast on a window slice must lower to tile.cast"
        # Cast produces fresh data: the result is a plain tile, not a window view.
        assert isinstance(cast_call.type, ir.TileType)
        assert _find_first_call_to(kernel, "tensor.cast") is None

    def test_combine_ep_reduce_on_window(self):
        """Issue #1694 follow-on (combine_ep): the whole ``sh + cast(window)``
        reduce authored at tensor level — ``cast`` and ``add`` both consume a
        window-derived operand — must lower without any ``pl.load`` / ``pl.store``
        fallback (tile.load + tile.cast + tile.add + tile.store)."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                sh: pl.Tensor[[1, 64], pl.FP32],
                routed: pl.InOut[pld.DistributedTensor[[4, 64], pl.BF16]],
                out: pl.InOut[pl.Tensor[[1, 64], pl.FP32]],
            ):
                y_slice = pl.tensor.slice(routed, [1, 64], [0, 0])
                y_f32 = pl.cast(y_slice, pl.FP32)
                acc = pl.add(sh, y_f32)
                out[0:1, 0:64] = acc
                return  # noqa: PLR1711  (DSL return terminator)

        After = passes.convert_tensor_to_tile_ops()(Before)
        kernel = After.get_function("kernel")
        assert kernel is not None, "kernel function missing after conversion"
        assert _find_first_call_to(kernel, "tile.cast") is not None
        assert _find_first_call_to(kernel, "tile.add") is not None, (
            "add over a window-derived operand must lower to tile.add"
        )
        # No tensor-level compute may survive.
        assert _find_first_call_to(kernel, "tensor.cast") is None
        assert _find_first_call_to(kernel, "tensor.add") is None
        assert _find_first_call_to(kernel, "tensor.slice") is None

    def test_matmul_on_window_slice(self):
        """A window slice feeding ``pl.matmul`` must load straight into Mat.

        The consumer-driven load (``HandleConsumerDrivenLoad``) already accepts a
        window source; the gate that rejected this case was the *type* deducer.
        Locking in the lowering shape here proves the Cube operand path is the
        same one a plain GM tensor takes -- one ``tile.load`` with
        ``target_memory=Mat``, no Vec round trip.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                win: pld.DistributedTensor[[16, 32], pl.BF16],
                w: pl.Tensor[[32, 16], pl.BF16],
                out: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
            ):
                a = pl.tensor.slice(win, [16, 32], [0, 0])
                prod = pl.matmul(a, w)
                out[0:16, 0:16] = prod
                return  # noqa: PLR1711  (DSL return terminator)

        After = passes.convert_tensor_to_tile_ops()(Before)
        kernel = After.get_function("kernel")
        assert kernel is not None, "kernel function missing after conversion"
        mm = _find_first_call_to(kernel, "tile.matmul")
        assert mm is not None, "matmul over a window slice must lower to tile.matmul"
        # Both operands arrive as Mat-resident tiles.
        for operand in mm.args:
            operand_type = operand.type
            assert isinstance(operand_type, ir.TileType), (
                f"tile.matmul operand must be a tile, got {type(operand_type).__name__}"
            )
            assert operand_type.memory_space == ir.MemorySpace.Mat, (
                f"tile.matmul operand must be Mat-resident, got {operand_type.memory_space}"
            )
        assert _find_first_call_to(kernel, "tensor.matmul") is None
        assert _find_first_call_to(kernel, "tensor.slice") is None

    def test_matmul_acc_on_window_slice(self):
        """``pl.matmul_acc`` accumulates a window-derived operand (split-K idiom)."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                win: pld.DistributedTensor[[16, 32], pl.BF16],
                w: pl.Tensor[[32, 16], pl.BF16],
                out: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
            ):
                acc = pl.create_tensor([16, 16], dtype=pl.FP32)
                a = pl.tensor.slice(win, [16, 32], [0, 0])
                acc2 = pl.matmul_acc(acc, a, w, init_cond=True)
                out[0:16, 0:16] = acc2
                return  # noqa: PLR1711  (DSL return terminator)

        After = passes.convert_tensor_to_tile_ops()(Before)
        kernel = After.get_function("kernel")
        assert kernel is not None, "kernel function missing after conversion"
        assert _find_first_call_to(kernel, "tile.matmul_acc") is not None, (
            "matmul_acc over a window slice must lower to tile.matmul_acc"
        )
        assert _find_first_call_to(kernel, "tensor.matmul_acc") is None
        assert _find_first_call_to(kernel, "tensor.slice") is None

    def test_matmul_on_window_param_without_slice(self):
        """A window *parameter* fed straight to matmul must be auto-bridged.

        No ``tensor.slice`` stands between the parameter and the matmul, so the
        Mat load can only come from ``BridgeInputSpaces``. With the exact-kind
        cast there the window fell through to the tile branch and reached the
        converter unbridged, tripping its ``INTERNAL_UNREACHABLE`` guard.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                win: pld.DistributedTensor[[16, 32], pl.BF16],
                w: pl.Tensor[[32, 16], pl.BF16],
                out: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
            ):
                prod = pl.matmul(win, w)
                out[0:16, 0:16] = prod
                return  # noqa: PLR1711  (DSL return terminator)

        After = passes.convert_tensor_to_tile_ops()(Before)
        kernel = After.get_function("kernel")
        assert kernel is not None, "kernel function missing after conversion"
        mm = _find_first_call_to(kernel, "tile.matmul")
        assert mm is not None, "matmul over a window param must lower to tile.matmul"
        for operand in mm.args:
            assert isinstance(operand.type, ir.TileType), (
                "every tile.matmul operand must be bridged to a tile"
            )
        assert _find_first_call_to(kernel, "tensor.matmul") is None

    def test_non_fractal_window_operand_is_row_boxed_like_a_plain_tensor(self):
        """A window cube operand must get the same M boxing a plain GM tensor gets.

        ``ResolveCubeMAlignment`` / ``ResolveCubeNAlignment`` decide the physical extent the
        bridged load allocates. They matched only the exact ``TensorType``, so a window
        returned alignment 0 and ``emit_load`` skipped the boxing: a 17-row BF16 operand
        loaded as a physical ``[17, 32]`` tile instead of the ``[32, 32]`` box with
        ``valid_shape=[17, 32]``, and reached the Cube with a geometry ptoas rejects.
        """

        @pl.program
        class Plain:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[17, 32], pl.BF16],
                w: pl.Tensor[[32, 16], pl.BF16],
                out: pl.InOut[pl.Tensor[[17, 16], pl.FP32]],
            ):
                prod = pl.matmul(src, w)
                out[0:17, 0:16] = prod
                return  # noqa: PLR1711  (DSL return terminator)

        @pl.program
        class Window:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pld.DistributedTensor[[17, 32], pl.BF16],
                w: pl.Tensor[[32, 16], pl.BF16],
                out: pl.InOut[pl.Tensor[[17, 16], pl.FP32]],
            ):
                prod = pl.matmul(src, w)
                out[0:17, 0:16] = prod
                return  # noqa: PLR1711  (DSL return terminator)

        def lhs_physical_shape(program):
            kernel = passes.convert_tensor_to_tile_ops()(program).get_function("kernel")
            assert kernel is not None, "kernel function missing after conversion"
            mm = _find_first_call_to(kernel, "tile.matmul")
            assert mm is not None, "matmul must lower to tile.matmul"
            lhs_type = mm.args[0].type
            assert isinstance(lhs_type, ir.TileType)
            dims = []
            for dim in lhs_type.shape:
                assert isinstance(dim, ir.ConstInt), f"expected a static extent, got {dim}"
                dims.append(dim.value)
            return dims

        plain_shape = lhs_physical_shape(Plain)
        window_shape = lhs_physical_shape(Window)
        assert plain_shape == [32, 32], f"plain operand must be row-boxed, got {plain_shape}"
        assert window_shape == plain_shape, (
            f"window operand must be boxed identically to a plain tensor: "
            f"got {window_shape}, plain gets {plain_shape}"
        )

    def test_row_max_on_window_param_without_slice(self):
        """A window param feeding an op with no ``input_reqs`` needs a Phase-1 load.

        ``tensor.row_max`` declares no input space requirement, so its operand is
        loaded by the entry-load phase rather than by ``BridgeInputSpaces``. That
        phase collected only exact ``TensorType`` params, so the window reached
        the converter as a tensor and failed its ``input must be TileType`` check.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                win: pld.DistributedTensor[[16, 32], pl.FP32],
                out: pl.InOut[pl.Tensor[[16, 1], pl.FP32]],
            ):
                r = pl.row_max(win)
                out[0:16, 0:1] = r
                return  # noqa: PLR1711  (DSL return terminator)

        After = passes.convert_tensor_to_tile_ops()(Before)
        kernel = After.get_function("kernel")
        assert kernel is not None, "kernel function missing after conversion"
        assert _find_first_call_to(kernel, "tile.load") is not None, (
            "the window param must get an entry tile.load"
        )
        assert _find_first_call_to(kernel, "tile.row_max") is not None, (
            "row_max over a window param must lower to tile.row_max"
        )
        assert _find_first_call_to(kernel, "tensor.row_max") is None

    # ------------------------------------------------------------------
    # Composite intrinsic param-direction upgrade tests
    # ------------------------------------------------------------------

    def test_soft_syncall_upgrades_workspace_to_inout(self):
        """The GM counter workspace is both read and written by soft syncall."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, workspace: pl.Tensor[[16], pl.INT32]):
                pl.system.syncall(
                    mode=pl.SyncAllMode.SOFT,
                    core_type=pl.KernelType.AIV,
                    gm_workspace=workspace,
                    used_cores=0,
                )
                return  # noqa: PLR1711  (DSL return terminator)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, workspace: pl.InOut[pl.Tensor[[16], pl.INT32]]):
                pl.system.syncall(
                    mode=pl.SyncAllMode.SOFT,
                    core_type=pl.KernelType.AIV,
                    gm_workspace=workspace,
                    used_cores=0,
                )
                return  # noqa: PLR1711  (DSL return terminator)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_barrier_upgrades_signal_to_inout(self):
        """``pld.tensor.barrier(signal)`` upgrades ``signal`` from In to InOut.

        ConvertTensorToTileOps runs upstream of LowerCompositeOps (pass 13);
        without the explicit has_read|has_write marking, the param-direction
        analysis would leave the window param as In and a downstream reader
        would miss the RAW edge."""
        nr = 2

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                signal: pld.DistributedTensor[[nr, 1], pl.INT32],
            ) -> pld.DistributedTensor[[nr, 1], pl.INT32]:
                signal = pld.tensor.barrier(signal)
                return signal

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
            ) -> pld.DistributedTensor[[nr, 1], pl.INT32]:
                signal = pld.tensor.barrier(signal)
                return signal

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_notify_atomic_add_upgrades_signal_to_inout(self):
        """An AtomicAdd notify upgrades ``signal`` from In to InOut.

        AtomicAdd reads the target slot's prior value before writing the sum,
        so the target has a producer dependency even when the slot is on a peer
        rank."""
        nr = 2

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                signal: pld.DistributedTensor[[nr, 1], pl.INT32],
                peer: pl.Scalar[pl.INT32],
                tag: pl.Scalar[pl.INT32],
            ):
                pld.system.notify(
                    target=signal, peer=peer, offsets=[0, 0], value=tag, op=pld.NotifyOp.AtomicAdd
                )
                return  # noqa: PLR1711  (DSL return terminator)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
                peer: pl.Scalar[pl.INT32],
                tag: pl.Scalar[pl.INT32],
            ):
                pld.system.notify(
                    target=signal, peer=peer, offsets=[0, 0], value=tag, op=pld.NotifyOp.AtomicAdd
                )
                return  # noqa: PLR1711  (DSL return terminator)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_notify_set_upgrades_signal_to_out(self):
        """A Set notify upgrades ``signal`` from In to Out.

        Set overwrites the peer slot without reading its prior value, so a
        notify-only target remains write-only."""
        nr = 2

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                signal: pld.DistributedTensor[[nr, 1], pl.INT32],
                peer: pl.Scalar[pl.INT32],
                tag: pl.Scalar[pl.INT32],
            ):
                pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=tag, op=pld.NotifyOp.Set)
                return  # noqa: PLR1711  (DSL return terminator)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                signal: pl.Out[pld.DistributedTensor[[nr, 1], pl.INT32]],
                peer: pl.Scalar[pl.INT32],
                tag: pl.Scalar[pl.INT32],
            ):
                pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=tag, op=pld.NotifyOp.Set)
                return  # noqa: PLR1711  (DSL return terminator)

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_broadcast_upgrades_target_and_signal_to_inout(self):
        """``pld.tensor.broadcast(target, signal, root=...)`` upgrades both
        ``target`` and ``signal`` params from In to InOut."""
        SIZE = 16
        nr = 2

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                target: pld.DistributedTensor[[1, SIZE], pl.FP32],
                signal: pld.DistributedTensor[[nr, 1], pl.INT32],
            ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
                target = pld.tensor.broadcast(target, signal, root=0)
                return target

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                target: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
                signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
            ) -> tuple[pld.DistributedTensor[[1, SIZE], pl.FP32], pld.DistributedTensor[[nr, 1], pl.INT32]]:
                target = pld.tensor.broadcast(target, signal, root=0)
                return target, signal

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_allgather_writes_target_and_reads_writes_signal(self):
        """``pld.tensor.allgather(local_data, target, signal)`` (push-based 3-arg)
        lifts ``target`` to Out and ``signal`` to InOut. ``local_data`` remains In
        (read-only). The result is the ``target`` window (window-as-result,
        DistributedTensor).

        The two write differently and earn different directions. The lowering only
        pushes into ``target`` (``pld.tile.put``) and never loads from it, so no
        data moves into the kernel through it — that is ``Out``. ``signal`` is
        written by the notify phase and read by the wait phase, so it is ``InOut``.
        Declaring ``target`` ``InOut`` would stage the window host->device and
        assert a dependency on content the collective overwrites in full."""
        SIZE = 16
        nr = 2

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                local_data: pl.Tensor[[1, SIZE], pl.FP32],
                target: pld.DistributedTensor[[nr, SIZE], pl.FP32],
                signal: pld.DistributedTensor[[nr, 1], pl.INT32],
            ) -> pld.DistributedTensor[[nr, SIZE], pl.FP32]:
                result = pld.tensor.allgather(local_data, target, signal)  # type: ignore[arg-type]
                return result

        After = passes.convert_tensor_to_tile_ops()(Before)
        # The promoted signal precedes the write-only target.
        after_fn = After["kernel"]
        assert after_fn is not None
        assert ir.returned_param_indices(after_fn, After) == [1, 2]

        assert [param.name_hint for param in after_fn.params] == ["local_data", "signal", "target"]
        assert after_fn.param_directions == [
            ir.ParamDirection.In,
            ir.ParamDirection.InOut,
            ir.ParamDirection.Out,
        ]

    def test_all_to_all_v_keeps_send_counts_read_only(self):
        """``pld.tensor.all_to_all_v(input, target, signal, send_counts, recv_counts)``
        lifts ``target`` to Out and ``recv_counts`` and ``signal`` to InOut, while
        ``input`` and ``send_counts`` stay In.

        The receiver-owned reset reads old ``recv_counts`` before atomic reset
        and publication. ``target`` is written without being read; ``signal``
        is written by notify and read by wait."""
        SIZE = 16
        nr = 2
        total = nr * 2

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                inp: pl.Tensor[[total, SIZE], pl.FP32],
                counts: pl.Tensor[[nr, 1], pl.INT32],
                target: pld.DistributedTensor[[total, SIZE], pl.FP32],
                signal: pld.DistributedTensor[[nr, 1], pl.INT32],
                recv_counts: pld.DistributedTensor[[nr, 1], pl.INT32],
            ) -> pld.DistributedTensor[[total, SIZE], pl.FP32]:
                result = pld.tensor.all_to_all_v(inp, target, signal, counts, recv_counts)  # type: ignore[arg-type]
                return result

        After = passes.convert_tensor_to_tile_ops()(Before)
        after_fn = After["kernel"]
        assert after_fn is not None
        assert ir.returned_param_indices(after_fn, After) == [2, 3, 4]

        expected_directions = {
            "inp": ir.ParamDirection.In,
            "counts": ir.ParamDirection.In,
            "target": ir.ParamDirection.Out,
            "signal": ir.ParamDirection.InOut,
            "recv_counts": ir.ParamDirection.InOut,
        }
        assert {
            p.name_hint: d for p, d in zip(after_fn.params, after_fn.param_directions)
        } == expected_directions

    def test_reduce_scatter_upgrades_target_and_signal_to_inout(self):
        """``pld.tensor.reduce_scatter(target, signal, op=...)`` upgrades both
        params to InOut (same 5-phase pattern as allreduce)."""
        SIZE = 16
        nr = 2

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                target: pld.DistributedTensor[[nr, SIZE], pl.FP32],
                signal: pld.DistributedTensor[[nr, 1], pl.INT32],
            ) -> pld.DistributedTensor[[nr, SIZE], pl.FP32]:
                target = pld.tensor.reduce_scatter(target, signal, op=pld.ReduceOp.Sum)
                return target

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                target: pl.InOut[pld.DistributedTensor[[nr, SIZE], pl.FP32]],
                signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
            ) -> tuple[pld.DistributedTensor[[nr, SIZE], pl.FP32], pld.DistributedTensor[[nr, 1], pl.INT32]]:
                target = pld.tensor.reduce_scatter(target, signal, op=pld.ReduceOp.Sum)
                return target, signal

        After = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(After, Expected)


def _incore_only(program: ir.Program) -> ir.Program:
    """The program's single InCore function, as a one-function Program.

    Expected covers that function only; the Orchestration caller pass 9 mints
    alongside it is OutlineIncoreScopes' output, not this pass's.
    """
    incore = [f for f in program.functions.values() if f.func_type == ir.FunctionType.InCore]
    assert len(incore) == 1, f"expected exactly one InCore function, got {len(incore)}"
    return ir.Program([incore[0]], program.name, program.span)


class TestConvertCrossCoreSplitOps:
    """ConvertTensorToTileOps lowers the high-level split-axis ops
    ``tensor.aiv_shard`` / ``tensor.aic_gather`` (emitted by ``pl.aiv_shard`` /
    ``pl.aic_gather`` inside a ``for aiv_id in pl.split_aiv(...)`` region) 1:1 to
    ``tile.aiv_shard`` / ``tile.aic_gather``, re-attaching the Vec boundary memory
    the tile deducer drops so explicit shard/gather results retain their
    per-lane shape and producing/consuming memory-space contract.

    Each Before is authored the way a user writes one — a plain ``@pl.function``
    (Opaque) holding a ``pl.at(level=CORE_GROUP)`` scope — and the pass input is
    then **derived by running OutlineIncoreScopes** (pass 9). That is what makes
    the input the shape this pass really sees at pass 10: an InCore function
    whose region is *bare*, with the scope already consumed. Hand-writing the
    InCore function with a ``pl.at`` still around the region (as these tests
    once did) describes IR the pipeline never produces, and AivSplitValid check
    (h) now rejects it — ``pl.split_aiv`` is CORE_GROUP-level and must not be
    authored inside a core function.

    The shard operand is a cube ``pl.matmul`` result (Acc tile after
    conversion); the gather operand is a Vec vector-compute result (``pl.exp`` →
    Vec tile). The shard's ``pl.matmul`` sits OUTSIDE the region: each AIV lane
    holds only half the tile, so a cube op inside a data-parallel region cannot
    be vector-split (rejected by AivSplitValid check (a)). Inside a ``split_aiv``
    region the printer suppresses the redundant ``split=`` kwarg on the split ops
    (the parser re-stamps it from the region mode), so each Expected writes
    ``pl.tile.aiv_shard(x)`` / ``pl.tile.aic_gather(x)`` without ``split=``.

    Expected covers the InCore function only (see :func:`_incore_only`); the
    Orchestration caller pass 9 mints alongside it is OutlineIncoreScopes'
    output, not this pass's.
    """

    @staticmethod
    def _outline(source: ir.Program) -> ir.Program:
        """Derive this pass's input by running OutlineIncoreScopes (pass 9)."""
        return passes.outline_incore_scopes()(source)

    @classmethod
    def _convert(cls, source: ir.Program) -> ir.Program:
        """Outline (pass 8), then run the pass under test (pass 10).

        Runs under the ambient conftest context — property verification *and*
        the print->parse roundtrip instrument. Both stay on deliberately: the
        input here is the real post-pass-8 shape, an InCore function whose
        region is bare, and that shape round-trips.
        """
        return passes.convert_tensor_to_tile_ops()(cls._outline(source))

    @staticmethod
    def _parse_split_kernel(op: str, mode: str, out_shape: list[int]) -> ir.Program:
        """Parse an Opaque kernel running ``pl.aiv_shard`` / ``pl.aic_gather`` on a
        high-level Tensor inside a ``pl.split_aiv`` region, then outline it.

        ``op`` is ``"aiv_shard"`` or ``"aic_gather"``; ``mode`` is the
        ``pl.SplitMode`` name (``UP_DOWN`` / ``LEFT_RIGHT``); ``out_shape`` is the
        function's Tensor return shape. The producer mirrors the realistic boundary
        each op sees: a cube ``pl.matmul`` for the shard, a Vec ``pl.exp`` for the
        gather. The returned program is post-pass-8, so the InCore function is
        named ``main_incore_0`` and its region is bare.
        """
        if op == "aiv_shard":
            params = "a: pl.Tensor[[128, 128], pl.FP32], b: pl.Tensor[[128, 128], pl.FP32]"
            pre_region = "qk = pl.matmul(a, b)\n"
            body = "res = pl.aiv_shard(qk)"
        else:
            params = "x: pl.Tensor[[128, 128], pl.FP32]"
            pre_region = ""
            body = "h = pl.exp(x)\n                res = pl.aic_gather(h)"
        pre_region_line = f"            {pre_region}" if pre_region else ""
        text = (
            "import pypto.language as pl\n\n\n"
            "@pl.program\n"
            "class Before:\n"
            "    @pl.function\n"
            f"    def main(self, {params}) -> pl.Tensor[{out_shape}, pl.FP32]:\n"
            "        with pl.at(level=pl.Level.CORE_GROUP):\n"
            f"{pre_region_line}"
            f"            for aiv_id in pl.split_aiv(2, mode=pl.SplitMode.{mode}):\n"
            f"                {body}\n"
            "        return res\n"
        )
        parsed = parse(text)
        assert isinstance(parsed, ir.Program)
        return TestConvertCrossCoreSplitOps._outline(parsed)

    def _find_split_op(self, program: ir.Program, tile_op_name: str) -> ir.Call:
        call = _find_first_call_to(_require_function(program, "main_incore_0"), tile_op_name)
        assert call is not None, f"{tile_op_name} not found after conversion"
        return call

    @pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
    def test_quant_coefficient_yield_keeps_column_copy_in_split_aiv(self, ascend_backend):
        @pl.program
        class Source:
            @pl.function
            def main(
                self,
                src: pl.Tensor[[8, 64], pl.FP32],
                table: pl.Tensor[[8, 8], pl.FP32],
                fallback: pl.Tensor[[8, 1], pl.FP32],
                cond: pl.Scalar[pl.BOOL],
            ) -> pl.Tensor[[8, 64], pl.INT8]:
                with pl.at(level=pl.Level.CORE_GROUP):
                    if cond:
                        for _ in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                            computed = pl.mul(table, 2.0)
                            column = pl.slice(computed, [8, 1], [0, 1])
                        scale = pl.yield_(column)
                    else:
                        for _ in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                            other = pl.mul(fallback, 2.0)
                        scale = pl.yield_(other)
                    for _ in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                        result = pl.quant(src, scale)
                return result

        lowered = self._convert(Source)
        properties = passes.IRPropertySet()
        properties.insert(passes.IRProperty.AivSplitValid)
        assert not passes.PropertyVerifierRegistry.verify(properties, lowered)

        func = _require_function(lowered, "main_incore_0")
        assert isinstance(func.body, ir.SeqStmts)
        branch = next(stmt for stmt in func.body.stmts if isinstance(stmt, ir.IfStmt))
        scope = branch.then_body.stmts.stmts[-1]
        assert isinstance(scope, ir.SplitAivScopeStmt)

        # Packing the yielded column emits a scalar copy loop, which must run in the
        # split region where the column was produced.
        for op_name in ("tile.read", "tile.write"):
            finder = _AllCallsFinder(op_name)
            finder.visit_stmt(scope.body)
            assert finder.found, f"{op_name} missing from the trailing split_aiv region"

    # In the four shard/gather cases below, the store fills ret0__out. The
    # outlined ABI returns that exact parameter, so the structural comparison
    # must distinguish it from the store's SSA result (_ret0__store).
    def test_aiv_shard_up_down_lowers_to_tile_aiv_shard(self):
        """``pl.aiv_shard(cube_tensor)`` in an UP_DOWN ``split_aiv`` region lowers to
        ``tile.aiv_shard`` with split axis 0 halved ([128, 128] -> [64, 128]) and Vec
        memory re-attached; the matmul producer loads both operands to Mat.

        The ``for aiv_id in pl.split_aiv(...)`` region is retained in Expected, so
        ``assert_structural_equal`` proves the ``SplitAivScopeStmt`` survives this
        pass (it is erased later, by LowerAutoVectorSplit) — no separate
        region-survival test is needed.
        """

        @pl.program
        class Source:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[128, 128], pl.FP32],
                b: pl.Tensor[[128, 128], pl.FP32],
                destination: pl.Out[pl.Tensor[[64, 128], pl.FP32]],
            ) -> pl.Tensor[[64, 128], pl.FP32]:
                with pl.at(level=pl.Level.CORE_GROUP):
                    # Cube op OUTSIDE the region: a matmul cannot be vector-split.
                    qk = pl.matmul(a, b)
                    for aiv_id in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                        res = pl.aiv_shard(qk)
                return pl.assemble(destination, res, [0, 0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[128, 128], pl.FP32],
                b: pl.Tensor[[128, 128], pl.FP32],
                ret0__out: pl.Out[pl.Tensor[[64, 128], pl.FP32]],
            ) -> pl.Tensor[[64, 128], pl.FP32]:
                pl.func_attr({"split_aiv": True, "split": pl.SplitMode.UP_DOWN})
                a_mat: pl.Tile[[128, 128], pl.FP32, pl.Mem.Mat] = pl.tile.load(
                    a, [0, 0], [128, 128], [128, 128], target_memory=pl.Mem.Mat
                )
                b_mat: pl.Tile[[128, 128], pl.FP32, pl.Mem.Mat] = pl.tile.load(
                    b, [0, 0], [128, 128], [128, 128], target_memory=pl.Mem.Mat
                )
                qk__tile: pl.Tile[[128, 128], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(a_mat, b_mat)
                # split= suppressed inside the region; re-stamped from the mode.
                for aiv_id in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                    res__tile: pl.Tile[[64, 128], pl.FP32, pl.Mem.Vec] = pl.tile.aiv_shard(qk__tile)
                _ret0__store: pl.Tensor[[64, 128], pl.FP32] = pl.tile.store(res__tile, [0, 0], ret0__out)
                return ret0__out

        After = self._convert(Source)
        _assert_convert_output_equal(_incore_only(After), _incore_only(Expected))

    def test_aiv_shard_left_right_lowers_to_tile_aiv_shard(self):
        """``pl.aiv_shard(cube_tensor)`` in a LEFT_RIGHT ``split_aiv`` region lowers to
        ``tile.aiv_shard`` with split axis 1 halved ([128, 128] -> [128, 64]) and Vec
        memory re-attached."""

        @pl.program
        class Source:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[128, 128], pl.FP32],
                b: pl.Tensor[[128, 128], pl.FP32],
                destination: pl.Out[pl.Tensor[[128, 64], pl.FP32]],
            ) -> pl.Tensor[[128, 64], pl.FP32]:
                with pl.at(level=pl.Level.CORE_GROUP):
                    # Cube op OUTSIDE the region: a matmul cannot be vector-split.
                    qk = pl.matmul(a, b)
                    for aiv_id in pl.split_aiv(2, mode=pl.SplitMode.LEFT_RIGHT):
                        res = pl.aiv_shard(qk)
                return pl.assemble(destination, res, [0, 0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                a: pl.Tensor[[128, 128], pl.FP32],
                b: pl.Tensor[[128, 128], pl.FP32],
                ret0__out: pl.Out[pl.Tensor[[128, 64], pl.FP32]],
            ) -> pl.Tensor[[128, 64], pl.FP32]:
                pl.func_attr({"split_aiv": True, "split": pl.SplitMode.LEFT_RIGHT})
                a_mat: pl.Tile[[128, 128], pl.FP32, pl.Mem.Mat] = pl.tile.load(
                    a, [0, 0], [128, 128], [128, 128], target_memory=pl.Mem.Mat
                )
                b_mat: pl.Tile[[128, 128], pl.FP32, pl.Mem.Mat] = pl.tile.load(
                    b, [0, 0], [128, 128], [128, 128], target_memory=pl.Mem.Mat
                )
                qk__tile: pl.Tile[[128, 128], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(a_mat, b_mat)
                for aiv_id in pl.split_aiv(2, mode=pl.SplitMode.LEFT_RIGHT):
                    res__tile: pl.Tile[[128, 64], pl.FP32, pl.Mem.Vec] = pl.tile.aiv_shard(qk__tile)
                _ret0__store: pl.Tensor[[128, 64], pl.FP32] = pl.tile.store(res__tile, [0, 0], ret0__out)
                return ret0__out

        After = self._convert(Source)
        _assert_convert_output_equal(_incore_only(After), _incore_only(Expected))

    def test_aic_gather_up_down_lowers_to_tile_aic_gather(self):
        """``pl.aic_gather(vec_tensor)`` in an UP_DOWN ``split_aiv`` region lowers to
        ``tile.aic_gather`` with split axis 0 doubled ([128, 128] -> [256, 128]) and Mat
        memory re-attached; the exp producer loads its operand to Vec.

        The gather's declared memory is the CONSUMING (cube) lane's space: it carries a
        vector-produced half to AIC, where ExpandMixedKernel pops it into Mat."""

        @pl.program
        class Source:
            @pl.function
            def main(
                self, x: pl.Tensor[[128, 128], pl.FP32], destination: pl.Out[pl.Tensor[[256, 128], pl.FP32]]
            ) -> pl.Tensor[[256, 128], pl.FP32]:
                with pl.at(level=pl.Level.CORE_GROUP):
                    for aiv_id in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                        h = pl.exp(x)
                        res = pl.aic_gather(h)
                return pl.assemble(destination, res, [0, 0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[128, 128], pl.FP32],
                ret0__out: pl.Out[pl.Tensor[[256, 128], pl.FP32]],
            ) -> pl.Tensor[[256, 128], pl.FP32]:
                pl.func_attr({"split_aiv": True, "split": pl.SplitMode.UP_DOWN})
                x__tile: pl.Tile[[128, 128], pl.FP32] = pl.tile.load(x, [0, 0], [128, 128], [128, 128])
                for _ in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                    h__tile: pl.Tile[[128, 128], pl.FP32, pl.Mem.Vec] = pl.tile.exp(x__tile)
                    res__tile: pl.Tile[[256, 128], pl.FP32, pl.Mem.Mat] = pl.tile.aic_gather(h__tile)
                _ret0__store: pl.Tensor[[256, 128], pl.FP32] = pl.tile.store(res__tile, [0, 0], ret0__out)
                return ret0__out

        After = self._convert(Source)
        ir.assert_structural_equal(_incore_only(After), _incore_only(Expected))

    def test_aic_gather_left_right_lowers_to_tile_aic_gather(self):
        """``pl.aic_gather(vec_tensor)`` in a LEFT_RIGHT ``split_aiv`` region lowers to
        ``tile.aic_gather`` with split axis 1 doubled ([128, 128] -> [128, 256]) and Mat
        memory re-attached (the consuming cube lane's space)."""

        @pl.program
        class Source:
            @pl.function
            def main(
                self, x: pl.Tensor[[128, 128], pl.FP32], destination: pl.Out[pl.Tensor[[128, 256], pl.FP32]]
            ) -> pl.Tensor[[128, 256], pl.FP32]:
                with pl.at(level=pl.Level.CORE_GROUP):
                    for aiv_id in pl.split_aiv(2, mode=pl.SplitMode.LEFT_RIGHT):
                        h = pl.exp(x)
                        res = pl.aic_gather(h)
                return pl.assemble(destination, res, [0, 0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[128, 128], pl.FP32],
                ret0__out: pl.Out[pl.Tensor[[128, 256], pl.FP32]],
            ) -> pl.Tensor[[128, 256], pl.FP32]:
                pl.func_attr({"split_aiv": True, "split": pl.SplitMode.LEFT_RIGHT})
                x__tile: pl.Tile[[128, 128], pl.FP32] = pl.tile.load(x, [0, 0], [128, 128], [128, 128])
                for _ in pl.split_aiv(2, mode=pl.SplitMode.LEFT_RIGHT):
                    h__tile: pl.Tile[[128, 128], pl.FP32, pl.Mem.Vec] = pl.tile.exp(x__tile)
                    res__tile: pl.Tile[[128, 256], pl.FP32, pl.Mem.Mat] = pl.tile.aic_gather(h__tile)
                _ret0__store: pl.Tensor[[128, 256], pl.FP32] = pl.tile.store(res__tile, [0, 0], ret0__out)
                return ret0__out

        After = self._convert(Source)
        ir.assert_structural_equal(_incore_only(After), _incore_only(Expected))

    def test_explicit_shard_preserves_boundary_shape_and_memory(self):
        """Tensor-to-tile conversion keeps the explicit per-lane boundary type."""
        explicit = passes.convert_tensor_to_tile_ops()(
            self._parse_split_kernel("aiv_shard", "UP_DOWN", [64, 128])
        )
        call = self._find_split_op(explicit, ir.get_op("tile.aiv_shard").name)
        assert isinstance(call.type, ir.TileType)
        for dim, expected in zip(call.type.shape, [64, 128], strict=True):
            assert isinstance(dim, ir.ConstInt) and dim.value == expected
        assert call.type.memory_space == MemorySpace.Vec

    def test_explicit_gather_preserves_boundary_shape_and_memory(self):
        """The vector half becomes a full tile on the cube's consuming memory."""
        explicit = passes.convert_tensor_to_tile_ops()(
            self._parse_split_kernel("aic_gather", "UP_DOWN", [256, 128])
        )
        call = self._find_split_op(explicit, ir.get_op("tile.aic_gather").name)
        assert isinstance(call.type, ir.TileType)
        for dim, expected in zip(call.type.shape, [256, 128], strict=True):
            assert isinstance(dim, ir.ConstInt) and dim.value == expected
        assert call.type.memory_space == MemorySpace.Mat


class TestSynthesizedOpSpans:
    """Every Call the pass synthesizes carries a precise span, not the ``def`` line.

    Downstream ``CHECK_SPAN`` diagnostics, IR-trace reports and (eventually) MLIR
    ``loc()`` all read the span off the ``Call``. Stamping the enclosing
    function's span on synthesized ops silently reports the ``def`` line for
    every one of them, so the attribution is pinned here.
    """

    # A single-op InCore kernel: the pass synthesizes an entry tile.load for `x`
    # and an exit tile.store for the returned tile, and converts tensor.exp.
    _SOURCE = (
        "@pl.program\n"
        "class Before:\n"
        "    @pl.function(type=pl.FunctionType.InCore)\n"
        "    def kernel(self, x: pl.Tensor[[128, 128], pl.FP32]) -> pl.Tensor[[128, 128], pl.FP32]:\n"
        "        t = pl.tensor.exp(x)\n"
        "        return t\n"
    )

    @staticmethod
    def _parse_before() -> ir.Program:
        parsed = parse(TestSynthesizedOpSpans._SOURCE)
        assert isinstance(parsed, ir.Program)
        return parsed

    @staticmethod
    def _pos(span: ir.Span) -> tuple[int, int, int, int]:
        """Full span position — the signature is one line, so the column matters."""
        return (span.begin_line, span.begin_column, span.end_line, span.end_column)

    @staticmethod
    def _calls_by_op(func: ir.Function) -> dict[str, list[tuple[ir.Call, ir.Stmt]]]:
        """Map op name -> [(call, enclosing stmt)] over a function body."""
        found: dict[str, list[tuple[ir.Call, ir.Stmt]]] = {}

        def walk(stmt: ir.Stmt) -> None:
            if isinstance(stmt, ir.SeqStmts):
                for inner in stmt.stmts:
                    walk(inner)
                return
            value = None
            if isinstance(stmt, ir.AssignStmt):
                value = stmt.value
            elif isinstance(stmt, ir.EvalStmt):
                value = stmt.expr
            if isinstance(value, ir.Call):
                found.setdefault(value.op.name, []).append((value, stmt))
            for attr in ("body", "then_body", "else_body"):
                sub = getattr(stmt, attr, None)
                if sub is not None:
                    walk(sub)

        walk(func.body)
        return found

    def test_entry_load_and_exit_store_do_not_carry_the_function_span(self):
        """The synthesized entry ``tile.load`` / exit ``tile.store`` are attributed
        to the parameter and the ``return`` that motivated them."""
        after = passes.convert_tensor_to_tile_ops()(self._parse_before())
        func = _require_function(after, "kernel")
        calls = self._calls_by_op(func)

        # The entry load is attributed to the parameter declaration it loads.
        (load_call, load_stmt) = calls[ir.get_op("tile.load").name][0]
        assert self._pos(load_call.span) == self._pos(func.params[0].span)
        assert self._pos(load_call.span) != self._pos(func.span)
        assert self._pos(load_call.span) == self._pos(load_stmt.span)

        # The exit store is attributed to the `return` that motivated it.
        (store_call, store_stmt) = calls[ir.get_op("tile.store").name][0]
        assert self._pos(store_call.span) == self._pos(store_stmt.span)
        assert self._pos(store_call.span) != self._pos(func.span)
        assert store_call.span.begin_line > func.span.begin_line

    def test_converted_body_op_keeps_its_own_statement_span(self):
        """A converted ``tensor.*`` -> ``tile.*`` op keeps the source span of the
        statement it came from."""
        before = self._parse_before()
        exp_before = _find_first_call_to(_require_function(before, "kernel"), ir.get_op("tensor.exp").name)
        assert exp_before is not None

        after = passes.convert_tensor_to_tile_ops()(before)
        func = _require_function(after, "kernel")
        (exp_after, exp_stmt) = self._calls_by_op(func)[ir.get_op("tile.exp").name][0]

        # Unchanged from the tensor-level original, and still nested inside its
        # own statement (the Call spans the RHS, the AssignStmt spans `t = ...`).
        assert self._pos(exp_after.span) == self._pos(exp_before.span)
        assert exp_stmt.span.begin_line <= exp_after.span.begin_line
        assert exp_after.span.end_line <= exp_stmt.span.end_line
        assert exp_after.span.begin_line > func.span.begin_line


class TestCachePolicyConversion:
    """``pl.set_cache_policy`` reaches this pass as the outlined-function attr
    ``cache_policy`` — ``(param index, CachePolicy-as-int)`` pairs stamped by
    OutlineIncoreScopes (pass 9) — and leaves it as a ``cache`` kwarg on every
    ``tile.load`` that reads a declared param. The attr itself is erased here:
    its indices go stale the moment a later pass grows the param list, so
    nothing downstream may see it.

    Each Before is authored in the shape pass 8 really hands over: a *bare*
    InCore function (the scope already consumed) carrying the resolved attr via
    ``pl.func_attr``, plus the Orchestration caller pass 9 mints beside it.
    Writing the ``pl.at`` scope here instead would re-test pass 8's translation
    rather than this pass's consumption of its output.

    Precedence (a per-access kwarg beats the scope declaration) is covered from
    both sides: BYPASS stated on a load under no declaration, and an explicit
    ``cache=CachePolicy.DEFAULT`` re-caching one access inside a bypassing
    scope. The latter is why the load builder distinguishes an unstated policy
    (``None``, kwarg omitted) from an explicit ``DEFAULT`` (``0``, kwarg
    recorded) — collapsing the two would leave this pass unable to tell the
    override from an unannotated load.
    """

    _BYPASS = int(pl.CachePolicy.BYPASS)

    @staticmethod
    def _loads_by_source(func: ir.Function) -> dict[str, ir.Call]:
        """Map every ``tile.load`` in ``func`` to the name of the tensor it reads."""
        loads: dict[str, ir.Call] = {}
        for call in _find_calls_to(func, ir.get_op("tile.load").name):
            source = call.args[0]
            assert isinstance(source, ir.Var), f"tile.load source is not a Var: {source}"
            assert source.name_hint not in loads, f"more than one tile.load reads '{source.name_hint}'"
            loads[source.name_hint] = call
        return loads

    @staticmethod
    def _declared_matmul() -> ir.Program:
        """Post-pass-8 matmul kernel declaring BYPASS for param 1 (``b``)."""

        @pl.program
        class Declared:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def mm(
                a: pl.Tensor[[256, 128], pl.FP32],
                b: pl.Tensor[[128, 256], pl.FP32],
                out: pl.Out[pl.Tensor[[256, 256], pl.FP32]],
            ) -> pl.Tensor[[256, 256], pl.FP32]:
                pl.func_attr({"cache_policy": [(1, 1)]})
                c: pl.Tensor[[256, 256], pl.FP32] = pl.matmul(a, b, out_dtype=pl.FP32)
                out = pl.assemble(out, c, [0, 0])
                return out

            @pl.function(type=pl.FunctionType.Orchestration, level=pl.Level.CHIP, role=pl.Role.Orchestrator)
            def main(
                self,
                a: pl.Tensor[[256, 128], pl.FP32],
                b: pl.Tensor[[128, 256], pl.FP32],
                out: pl.Out[pl.Tensor[[256, 256], pl.FP32]],
            ) -> pl.Tensor[[256, 256], pl.FP32]:
                y: pl.Tensor[[256, 256], pl.FP32] = self.mm(a, b, out)
                return y

        return Declared

    @staticmethod
    def _undeclared_matmul() -> ir.Program:
        """The same kernel without the attr — the control the declared run is read against."""

        @pl.program
        class Undeclared:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def mm(
                a: pl.Tensor[[256, 128], pl.FP32],
                b: pl.Tensor[[128, 256], pl.FP32],
                out: pl.Out[pl.Tensor[[256, 256], pl.FP32]],
            ) -> pl.Tensor[[256, 256], pl.FP32]:
                c: pl.Tensor[[256, 256], pl.FP32] = pl.matmul(a, b, out_dtype=pl.FP32)
                out = pl.assemble(out, c, [0, 0])
                return out

            @pl.function(type=pl.FunctionType.Orchestration, level=pl.Level.CHIP, role=pl.Role.Orchestrator)
            def main(
                self,
                a: pl.Tensor[[256, 128], pl.FP32],
                b: pl.Tensor[[128, 256], pl.FP32],
                out: pl.Out[pl.Tensor[[256, 256], pl.FP32]],
            ) -> pl.Tensor[[256, 256], pl.FP32]:
                y: pl.Tensor[[256, 256], pl.FP32] = self.mm(a, b, out)
                return y

        return Undeclared

    def test_declared_param_gets_the_cache_kwarg_on_its_synthesised_load(self):
        """Only the declared param's Mat bridge load is stamped."""
        after = passes.convert_tensor_to_tile_ops()(self._declared_matmul())
        loads = self._loads_by_source(_require_function(after, "mm"))

        assert loads["b"].kwargs["cache"] == self._BYPASS
        # The other operand is untouched: a declaration names one tensor, not
        # the kernel.
        assert "cache" not in loads["a"].kwargs

    def test_undeclared_kernel_gets_no_cache_kwarg(self):
        """Control for the test above: with no attr, no load is stamped."""
        after = passes.convert_tensor_to_tile_ops()(self._undeclared_matmul())
        loads = self._loads_by_source(_require_function(after, "mm"))

        assert set(loads) == {"a", "b"}
        assert all("cache" not in load.kwargs for load in loads.values())

    def test_function_attr_is_erased_by_the_conversion(self):
        """Param indices stay valid only across passes 8..10 — later passes both
        append to param lists and prepend onto them — so the attr must not
        outlive its consumer."""
        after = passes.convert_tensor_to_tile_ops()(self._declared_matmul())

        assert "cache_policy" not in dict(_require_function(after, "mm").attrs)
        assert "cache_policy" not in dict(_require_function(after, "main").attrs)

    def test_preexisting_tile_load_of_a_declared_param_is_stamped(self):
        """A load already in the body honours the declaration exactly as a
        synthesised one does: the author wrote ``pl.load`` by hand, but the
        scope-level declaration still covers that read."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def k(
                x: pl.Tensor[[64, 64], pl.FP32],
                y: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                pl.func_attr({"cache_policy": [(0, 1)]})
                tx: pl.Tile[[64, 64], pl.FP32] = pl.load(x, [0, 0], [64, 64])
                ty: pl.Tile[[64, 64], pl.FP32] = pl.load(y, [0, 0], [64, 64])
                s: pl.Tile[[64, 64], pl.FP32] = pl.tile.add(tx, ty)
                out = pl.store(s, [0, 0], out)
                return out

            @pl.function(type=pl.FunctionType.Orchestration, level=pl.Level.CHIP, role=pl.Role.Orchestrator)
            def main(
                self,
                x: pl.Tensor[[64, 64], pl.FP32],
                y: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                z: pl.Tensor[[64, 64], pl.FP32] = self.k(x, y, out)
                return z

        loads = self._loads_by_source(_require_function(passes.convert_tensor_to_tile_ops()(Before), "k"))
        assert loads["x"].kwargs["cache"] == self._BYPASS
        assert "cache" not in loads["y"].kwargs

    def test_explicit_kwarg_survives_and_is_not_duplicated(self):
        """The per-access surface stands on its own, and coincides cleanly with
        the scope declaration.

        ``y`` is annotated at the access with no declaration behind it; ``x``
        carries both. Either way the load ends up with exactly one ``cache``
        kwarg holding BYPASS — the pass never appends a second one over a value
        the load already states.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def k(
                x: pl.Tensor[[64, 64], pl.FP32],
                y: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                pl.func_attr({"cache_policy": [(0, 1)]})
                tx: pl.Tile[[64, 64], pl.FP32] = pl.load(x, [0, 0], [64, 64], cache=pl.CachePolicy.BYPASS)
                ty: pl.Tile[[64, 64], pl.FP32] = pl.load(y, [0, 0], [64, 64], cache=pl.CachePolicy.BYPASS)
                s: pl.Tile[[64, 64], pl.FP32] = pl.tile.add(tx, ty)
                out = pl.store(s, [0, 0], out)
                return out

            @pl.function(type=pl.FunctionType.Orchestration, level=pl.Level.CHIP, role=pl.Role.Orchestrator)
            def main(
                self,
                x: pl.Tensor[[64, 64], pl.FP32],
                y: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                z: pl.Tensor[[64, 64], pl.FP32] = self.k(x, y, out)
                return z

        loads = self._loads_by_source(_require_function(passes.convert_tensor_to_tile_ops()(Before), "k"))
        for name in ("x", "y"):
            keys = [key for key, _ in loads[name].kwargs.items()]
            assert keys.count("cache") == 1, f"duplicate cache kwarg on '{name}'"
            assert loads[name].kwargs["cache"] == self._BYPASS

    def test_explicit_default_on_a_load_survives_and_beats_the_declaration(self):
        """An explicit ``cache=CachePolicy.DEFAULT`` re-caches one access.

        Regression: the load builder used to omit the kwarg on any falsy policy,
        so an explicit DEFAULT was indistinguishable from an unstated one and
        this pass stamped the scope's BYPASS over it — inverting the documented
        precedence on the one operand the author had opted back into the cache.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def k(
                x: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                pl.func_attr({"cache_policy": [(0, 1)]})
                t: pl.Tile[[64, 64], pl.FP32] = pl.load(x, [0, 0], [64, 64], cache=pl.CachePolicy.DEFAULT)
                out = pl.store(t, [0, 0], out)
                return out

            @pl.function(type=pl.FunctionType.Orchestration, level=pl.Level.CHIP, role=pl.Role.Orchestrator)
            def main(
                self,
                x: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                y: pl.Tensor[[64, 64], pl.FP32] = self.k(x, out)
                return y

        loads = self._loads_by_source(_require_function(passes.convert_tensor_to_tile_ops()(Before), "k"))
        assert loads["x"].kwargs["cache"] == int(pl.CachePolicy.DEFAULT)

    def test_an_unstated_policy_still_takes_the_declaration(self):
        """The control for the test above: no kwarg on the load means the
        declaration applies, so the sentinel did not simply disable stamping."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def k(
                x: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                pl.func_attr({"cache_policy": [(0, 1)]})
                t: pl.Tile[[64, 64], pl.FP32] = pl.load(x, [0, 0], [64, 64])
                out = pl.store(t, [0, 0], out)
                return out

            @pl.function(type=pl.FunctionType.Orchestration, level=pl.Level.CHIP, role=pl.Role.Orchestrator)
            def main(
                self,
                x: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                y: pl.Tensor[[64, 64], pl.FP32] = self.k(x, out)
                return y

        loads = self._loads_by_source(_require_function(passes.convert_tensor_to_tile_ops()(Before), "k"))
        assert loads["x"].kwargs["cache"] == self._BYPASS

    def test_a_loop_carried_source_inherits_the_declaration(self):
        """A load whose source is an ``IterArg`` still resolves to the param.

        Regression: the lookup is keyed by parameter ``Var*``, but a loop-carried
        tensor arrives as an ``IterArg`` — a distinct ObjectKind that
        ``AsVarLike`` returns as itself — so the declaration was silently missed
        and the load went out unstamped.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def k(
                x: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                pl.func_attr({"cache_policy": [(0, 1)]})
                # `x` is carried, so the load inside the body reads an IterArg,
                # not the parameter the declaration named. That is the whole
                # point of the test: the lookup has to walk back to the param.
                for _i, (carried, acc) in pl.range(2, init_values=(x, out)):
                    t: pl.Tile[[64, 64], pl.FP32] = pl.load(carried, [0, 0], [64, 64])
                    acc_next: pl.Tensor[[64, 64], pl.FP32] = pl.store(t, [0, 0], acc)
                    _carried_out, result = pl.yield_(carried, acc_next)
                return result

            @pl.function(type=pl.FunctionType.Orchestration, level=pl.Level.CHIP, role=pl.Role.Orchestrator)
            def main(
                self,
                x: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                y: pl.Tensor[[64, 64], pl.FP32] = self.k(x, out)
                return y

        after = _require_function(passes.convert_tensor_to_tile_ops()(Before), "k")
        carried_loads = _find_calls_to(after, ir.get_op("tile.load").name)
        assert carried_loads, "expected a tile.load in the loop body"
        for load in carried_loads:
            assert load.kwargs["cache"] == self._BYPASS

    @pytest.mark.parametrize(
        "policy",
        [
            pl.CachePolicy.DEFAULT,
            pl.CachePolicy.NORMAL_FIRST_VICTIM,
            pl.CachePolicy.NORMAL_LAST_VICTIM,
            pl.CachePolicy.NORMAL_PERSISTENT,
        ],
    )
    @pytest.mark.parametrize("explicit_default", [False, True])
    def test_matching_branch_result_inherits_the_scope_policy(self, policy, explicit_default):
        """A GM phi retains the common read policy after either kind of writeback."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)
        override = ", cache=pl.CachePolicy.DEFAULT" if explicit_default else ""
        before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[64], pl.FP32], out: pl.Out[pl.Tensor[[64], pl.FP32]],
               cond: pl.Scalar[pl.INT32]) -> pl.Tensor[[64], pl.FP32]:
        pl.func_attr({{"cache_policy": [(1, {int(policy)})]}})
        if cond > 0:
            value = pl.add(x, x)
            updated = pl.assemble(out, value, [0])
            merged = pl.yield_(updated)
        else:
            value = pl.load(x, [0], [64])
            updated = pl.store(value, [0], out)
            merged = pl.yield_(updated)
        second = pl.load(merged, [0], [64]{override})
        result = pl.store(second, [0], merged)
        return result
""")
        expected_policy = pl.CachePolicy.DEFAULT if explicit_default else policy
        expected = pl.parse_program(f"""
@pl.program
class Expected:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[64], pl.FP32], out: pl.Out[pl.Tensor[[64], pl.FP32]],
               cond: pl.Scalar[pl.INT32]) -> pl.Tensor[[64], pl.FP32]:
        if cond > 0:
            x_tile = pl.load(x, [0], [64])
            value_tile = pl.tile.add(x_tile, x_tile)
            updated = pl.store(value_tile, [0], out)
            merged = pl.yield_(updated)
        else:
            value = pl.load(x, [0], [64])
            updated = pl.store(value, [0], out)
            merged = pl.yield_(updated)
        second = pl.load(merged, [0], [64], cache=pl.{type(expected_policy).__name__}.{expected_policy.name})
        result = pl.store(second, [0], merged)
        return result
""")
        _assert_convert_equal(before, expected)

    @pytest.mark.parametrize(
        "other_policy",
        [
            None,
            pl.CachePolicy.DEFAULT,
            pl.CachePolicy.NORMAL_FIRST_VICTIM,
            pl.CachePolicy.NORMAL_LAST_VICTIM,
        ],
    )
    @pytest.mark.parametrize("swap_branches", [False, True])
    def test_branch_policy_join_requires_a_policy_on_both_storages(self, other_policy, swap_branches):
        """Distinct GM roots may merge only when their declared policies agree."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)
        policy = pl.CachePolicy.NORMAL_FIRST_VICTIM
        declarations = [(1, int(policy))]
        if other_policy is not None:
            declarations.append((2, int(other_policy)))
        then_storage, else_storage = ("right", "left") if swap_branches else ("left", "right")
        before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[64], pl.FP32], left: pl.Out[pl.Tensor[[64], pl.FP32]],
               right: pl.Out[pl.Tensor[[64], pl.FP32]], cond: pl.Scalar[pl.INT32]
               ) -> pl.Tensor[[64], pl.FP32]:
        pl.func_attr({{"cache_policy": {declarations}}})
        value = pl.load(x, [0], [64])
        if cond > 0:
            updated = pl.store(value, [0], {then_storage})
            merged = pl.yield_(updated)
        else:
            updated = pl.store(value, [0], {else_storage})
            merged = pl.yield_(updated)
        second = pl.load(merged, [0], [64])
        result = pl.store(second, [0], merged)
        return result
""")
        expected_cache = f", cache=pl.{type(policy).__name__}.{policy.name}" if other_policy == policy else ""
        expected = pl.parse_program(f"""
@pl.program
class Expected:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[64], pl.FP32], left: pl.Out[pl.Tensor[[64], pl.FP32]],
               right: pl.Out[pl.Tensor[[64], pl.FP32]], cond: pl.Scalar[pl.INT32]
               ) -> pl.Tensor[[64], pl.FP32]:
        value = pl.load(x, [0], [64])
        if cond > 0:
            updated = pl.store(value, [0], {then_storage})
            merged = pl.yield_(updated)
        else:
            updated = pl.store(value, [0], {else_storage})
            merged = pl.yield_(updated)
        second = pl.load(merged, [0], [64]{expected_cache})
        result = pl.store(second, [0], merged)
        return result
""")
        _assert_convert_equal(before, expected)

    def test_resultless_if_without_else_keeps_the_enclosing_policy(self):
        """An optional write has no phi and must leave the original handle usable."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
                cond: pl.Scalar[pl.INT32],
            ) -> pl.Tensor[[64], pl.FP32]:
                pl.func_attr({"cache_policy": [(1, 4)]})  # NORMAL_PERSISTENT after scope outlining.
                value = pl.load(x, [0], [64])
                if cond > 0:
                    pl.store(value, [0], out)
                second = pl.load(out, [0], [64])
                result = pl.store(second, [0], out)
                return result

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
                cond: pl.Scalar[pl.INT32],
            ) -> pl.Tensor[[64], pl.FP32]:
                value = pl.load(x, [0], [64])
                if cond > 0:
                    pl.store(value, [0], out)
                second = pl.load(out, [0], [64], cache=pl.CachePolicy.NORMAL_PERSISTENT)
                result = pl.store(second, [0], out)
                return result

        _assert_convert_equal(Before, Expected)


class TestRegistryDrivenParamDirections:
    """Parameter directions derived from registry-declared argument effects.

    The pass used to carry its own table of write operators whose default arm
    counted every argument of an unrecognised operator as a read. These pin the
    operators that table missed, and pin that the operators it did know keep
    deriving the same directions.
    """

    @staticmethod
    def _directions(program, func_name="kernel"):
        after = passes.convert_tensor_to_tile_ops()(program)[func_name]
        assert after is not None
        return {param.name_hint: d for param, d in zip(after.params, after.param_directions)}

    def test_device_flag_poll_and_payload_store_share_destination(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.AIV)
            def kernel(self, flags: pl.Tensor[[64], pl.INT32]) -> pl.Tensor[[64], pl.INT32]:
                while pl.tensor.read(flags, 63, cache=pl.CachePolicy.DCACHE_BYPASS) == 0:
                    pl.tensor.write(flags, 62, 1, cache=pl.CachePolicy.DCACHE_BYPASS)
                payload = pl.full([32], dtype=pl.INT32, value=42)
                flags[0:32] = payload
                pl.system.fence()
                pl.tensor.write(flags, 63, 0, cache=pl.CachePolicy.DCACHE_BYPASS)
                return flags

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIV)
            def kernel(self, flags: pl.InOut[pl.Tensor[[64], pl.INT32]]) -> pl.Tensor[[64], pl.INT32]:
                while pl.tensor.read(flags, 63, cache=pl.CachePolicy.DCACHE_BYPASS) == 0:
                    pl.tensor.write(flags, 62, 1, cache=pl.CachePolicy.DCACHE_BYPASS)
                payload = pl.tile.full([32], dtype=pl.INT32, value=42)
                stored = pl.tile.store(payload, [0], flags)
                pl.system.fence()
                pl.tensor.write(stored, 63, 0, cache=pl.CachePolicy.DCACHE_BYPASS)
                return stored

        _assert_convert_equal(Before, Expected)

    def test_poll_reads_carried_destination_and_computed_coordinate(self):
        @pl.program
        class BeforeComputedPoll:
            @pl.function(type=pl.FunctionType.AIV)
            def kernel(
                self, flags: pl.Tensor[[64], pl.INT32], indices: pl.Tensor[[1], pl.INT32]
            ) -> pl.Tensor[[64], pl.INT32]:
                while (
                    pl.tensor.read(
                        flags, pl.tensor.read(indices, [0]) + 1, cache=pl.CachePolicy.DCACHE_BYPASS
                    )
                    == 0
                ):
                    flags = pl.tensor.write(flags, 0, 1, cache=pl.CachePolicy.DCACHE_BYPASS)
                    pl.tensor.write(indices, 0, 0, cache=pl.CachePolicy.DCACHE_BYPASS)
                return flags

        @pl.program
        class ExpectedComputedPoll:
            @pl.function(type=pl.FunctionType.AIV)
            def kernel(
                self, flags: pl.InOut[pl.Tensor[[64], pl.INT32]], indices: pl.InOut[pl.Tensor[[1], pl.INT32]]
            ) -> tuple[pl.Tensor[[64], pl.INT32], pl.Tensor[[1], pl.INT32]]:
                while (
                    pl.tensor.read(
                        flags, pl.tensor.read(indices, [0]) + 1, cache=pl.CachePolicy.DCACHE_BYPASS
                    )
                    == 0
                ):
                    flags = pl.tensor.write(flags, 0, 1, cache=pl.CachePolicy.DCACHE_BYPASS)
                    pl.tensor.write(indices, 0, 0, cache=pl.CachePolicy.DCACHE_BYPASS)
                return flags, indices

        _assert_convert_equal(BeforeComputedPoll, ExpectedComputedPoll)

    @pytest.mark.parametrize("read_destination", [False, True])
    def test_write_through_view_tracks_only_payload_reads(self, read_destination):
        load_source = "v" if read_destination else "src"
        program = pl.parse_program(f"""
@pl.program
class ViewDirections:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, src: pl.Tensor[[2, 4], pl.FP32], dst: pl.Tensor[[4, 4], pl.FP32]):
        v = pl.tensor.view(dst, [2, 4], offsets=[1, 0])
        tile = pl.load({load_source}, [0, 0], [2, 4])
        pl.store(tile, [0, 0], v)
""")
        expected = ir.ParamDirection.InOut if read_destination else ir.ParamDirection.Out
        assert self._directions(program)["dst"] == expected

    def test_bound_window_offset_read_contributes_to_direction(self):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self, indices: pl.Tensor[[1], pl.INT32], dst: pl.Tensor[[8, 4], pl.FP32]
            ) -> pl.Tensor[[1], pl.INT32]:
                row = pl.tensor.read(indices, [0])
                v = pl.tensor.view(dst, [1, 4], offsets=[row + 1, 0])
                pl.tensor.write(v, [0, 0], pl.const(0.0, pl.FP32))
                pl.tensor.write(indices, [0], pl.const(0, pl.INT32))
                return indices

        after = passes.convert_tensor_to_tile_ops()(Program)
        kernel = _require_function(after, "kernel")
        assert ir.returned_param_indices(kernel, after) == [0, 1]
        directions = {param.name_hint: d for param, d in zip(kernel.params, kernel.param_directions)}
        assert directions["indices"] == ir.ParamDirection.InOut
        assert directions["dst"] == ir.ParamDirection.Out

    def test_window_offset_from_destination_shape_keeps_output_direction(self):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, dst: pl.Tensor[[8, 4], pl.FP32]):
                v = pl.tensor.view(dst, [1, 4], offsets=[pl.tensor.dim(dst, 0) - 1, 0])
                pl.tensor.write(v, [0, 0], pl.const(1.0, pl.FP32))

        assert self._directions(Program)["dst"] == ir.ParamDirection.Out

    def test_mscatter_destination_is_out(self):
        """A GM tensor written only by ``pl.mscatter`` is an output.

        ``tile.mscatter`` was in none of the pass's write tables, so its
        destination fell through to the read-only default and kept direction
        ``In`` — no RAW edge against a later reader, and the host treated a
        written buffer as a pure input."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 16], pl.FP32],
                idx: pl.Tensor[[16, 16], pl.INT32],
                out: pl.Tensor[[16, 16], pl.FP32],
                destination: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                s = pl.load(src, [0, 0], [16, 16])
                i = pl.load(idx, [0, 0], [16, 16])
                out = pl.mscatter(s, i, out)
                return pl.assemble(destination, out, [0, 0])

        directions = self._directions(Prog)
        assert directions["out"] == ir.ParamDirection.Out
        assert directions["src"] == ir.ParamDirection.In
        assert directions["idx"] == ir.ParamDirection.In

    def test_mscatter_matches_store(self):
        """The two write operators derive the same direction for structurally
        identical kernels. They disagreed before: ``pl.store`` yielded ``Out``
        and ``pl.mscatter`` yielded ``In``."""

        @pl.program
        class WithStore:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self, src: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                s = pl.load(src, [0, 0], [16, 16])
                out = pl.store(s, [0, 0], out)
                return out

        @pl.program
        class WithMscatter:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 16], pl.FP32],
                idx: pl.Tensor[[16, 16], pl.INT32],
                out: pl.Tensor[[16, 16], pl.FP32],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                s = pl.load(src, [0, 0], [16, 16])
                i = pl.load(idx, [0, 0], [16, 16])
                out = pl.mscatter(s, i, out)
                return out

        assert self._directions(WithStore)["out"] == ir.ParamDirection.Out
        assert self._directions(WithMscatter)["out"] == ir.ParamDirection.Out

    def test_read_then_mscatter_is_inout(self):
        """Scattering into a tensor the kernel also loads keeps it InOut — the
        write effect widens the direction, it does not replace the read."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                idx: pl.Tensor[[16, 16], pl.INT32],
                out: pl.Tensor[[16, 16], pl.FP32],
                destination: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                s = pl.load(out, [0, 0], [16, 16])
                i = pl.load(idx, [0, 0], [16, 16])
                out = pl.mscatter(s, i, out)
                return pl.assemble(destination, out, [0, 0])

        assert self._directions(Prog)["out"] == ir.ParamDirection.InOut

    def test_atomic_store_destination_is_inout(self):
        """``out += x`` reads the accumulator it adds into, so the destination
        is InOut while a plain store leaves it Out. The pass reads that from the
        operator's kwarg-dependent effect rather than re-deriving it."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, src: pl.Tensor[[16, 16], pl.FP32], out: pl.Tensor[[16, 16], pl.FP32]):
                s = pl.load(src, [0, 0], [16, 16])
                pl.store(s, [0, 0], out, atomic=pl.AtomicType.Add)

        assert self._directions(Prog)["out"] == ir.ParamDirection.InOut


class TestCalleeDirectionPropagationThroughCarries:
    """Propagating a callee's write onto the caller's own signature.

    The caller's argument is rarely the parameter itself. A loop-carried tensor
    reaches the call as an ``IterArg`` whose value is the parameter's buffer, so
    the propagation has to resolve the argument to the buffer it owns before it
    can decide which parameter the callee's write lands on.
    """

    def test_loop_carried_arg_upgrades_the_caller_parameter(self):
        """``for _ in ...: acc = kernel(x, acc)`` writes ``dst`` through a carry.

        The argument is an ``IterArg``, which is neither matched by ``As<Var>``
        nor present in the caller's parameter map, so the enclosing signature
        kept declaring ``In`` for a buffer the call chain writes — and every
        consumer of that signature (dependency analysis, distributed codegen arg
        tags, the host ABI) was told the buffer is a pure input.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self, x: pl.Tensor[[64], pl.FP32], out: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self, x: pl.Tensor[[64], pl.FP32], dst: pl.Tensor[[64], pl.FP32]):
                acc = dst
                for _ in pl.range(4):
                    acc = self.kernel(x, acc)

        before = passes.convert_to_ssa()(Prog)
        after = passes.convert_tensor_to_tile_ops()(before)["main"]
        assert after is not None

        # The whole map, not just the parameter under test: an upgrade that also
        # flipped `x` would otherwise pass.
        directions = {
            p.name_hint.split("__ssa_v")[0]: d for p, d in zip(after.params, after.param_directions)
        }
        assert directions == {"x": ir.ParamDirection.In, "dst": ir.ParamDirection.Out}, directions

        # The direction is only meaningful if the body that produced it survived.
        # An upgrade that dropped the carry, the call or an argument would still
        # satisfy the map above, so pin the shape the direction was derived from.
        text = ir.python_print(passes.convert_tensor_to_tile_ops()(before))
        assert "pl.range(" in text, text
        assert text.count("self.kernel(") == 1, text
        assert "def kernel(" in text and "def main(" in text, text

    def test_promoted_write_reorders_submit_and_preserves_entry(self):
        """The task gains a writeback before out. The host still returns just out."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                scratch: pl.Tensor[[64], pl.FP32],
                scale: pl.Scalar[pl.FP32],
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                tile = pl.tile.load(x, [0], [64])
                pl.tile.store(tile, [0], scratch)
                result = pl.tile.store(tile, [0], out)
                return result

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                scratch: pl.Tensor[[64], pl.FP32],
                scale: pl.Scalar[pl.FP32],
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.manual_scope():
                    first = pl.spmd_submit(
                        self.kernel, scratch, scale, pl.no_dep(x), out, core_num=2, sync_start=True
                    )
                    done = first[1]
                    second = pl.submit(self.kernel, scratch, scale, x, out, deps=[done])
                    result = second[0]
                return result

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                scale: pl.Scalar[pl.FP32],
                scratch: pl.Out[pl.Tensor[[64], pl.FP32]],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> tuple[pl.Tensor[[64], pl.FP32], pl.Tensor[[64], pl.FP32]]:
                tile = pl.tile.load(x, [0], [64], [64])
                pl.tile.store(tile, [0], scratch)
                result = pl.tile.store(tile, [0], out)
                return scratch, result

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                scratch: pl.Tensor[[64], pl.FP32],
                scale: pl.Scalar[pl.FP32],
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.manual_scope():
                    first = pl.spmd_submit(
                        self.kernel, pl.no_dep(x), scale, scratch, out, core_num=2, sync_start=True
                    )
                    done = first[2]
                    second = pl.submit(self.kernel, x, scale, scratch, out, deps=[done])
                    result = second[1]
                return result

        after = passes.convert_tensor_to_tile_ops()(passes.convert_to_ssa()(Before))
        ir.assert_structural_equal(after, passes.convert_to_ssa()(Expected))
        props = passes.IRPropertySet()
        props.insert(passes.IRProperty.SignatureContractValid)
        passes.verify_properties(props, after, "ConvertTensorToTileOps")
        kernel, main = after["kernel"], after["main"]
        assert kernel is not None and main is not None
        assert [p.name_hint.split("__")[0] for p in kernel.params] == ["x", "scale", "scratch", "out"]
        assert ir.returned_param_indices(kernel, after) == [2, 3]
        assert [p.name_hint.split("__")[0] for p in main.params] == ["scratch", "scale", "x", "out"]
        assert ir.returned_param_indices(main, after) == [3]

    def test_entry_retains_reversed_writebacks_after_leading_inout_promotion(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def update(self, a: pl.InOut[pl.Tensor[[8], pl.FP32]]) -> pl.Tensor[[8], pl.FP32]:
                return a

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self, a: pl.Out[pl.Tensor[[8], pl.FP32]], b: pl.Out[pl.Tensor[[8], pl.FP32]]
            ) -> tuple[pl.Tensor[[8], pl.FP32], pl.Tensor[[8], pl.FP32]]:
                ra = self.update(a)
                return b, ra

        after = passes.convert_tensor_to_tile_ops()(passes.convert_to_ssa()(Before))
        entry = after["main"]
        assert entry is not None
        assert entry.param_directions == [ir.ParamDirection.InOut, ir.ParamDirection.Out]
        assert ir.returned_param_indices(entry, after) == [1, 0]

    def test_submitted_arg_upgrades_the_caller_parameter(self):
        """A task launch forwards its arguments exactly as a plain call does.

        The base visitor does not route ``Submit`` through the ``Call`` handler
        (`.claude/rules/pass-submit-awareness.md`), so without a dedicated hook
        an orchestration function that only ever submits kept declaring ``In``
        for a buffer its tasks write — the dependency edge that buffer needs is
        then never emitted.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self, x: pl.Tensor[[64], pl.FP32], out: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self, x: pl.Tensor[[64], pl.FP32], dst: pl.Tensor[[64], pl.FP32]):
                with pl.manual_scope():
                    _res, tid = pl.submit(self.kernel, x, dst)

        after = passes.convert_tensor_to_tile_ops()(passes.convert_to_ssa()(Prog))["main"]
        assert after is not None
        directions = {
            p.name_hint.split("__ssa_v")[0]: d for p, d in zip(after.params, after.param_directions)
        }
        assert directions == {"x": ir.ParamDirection.In, "dst": ir.ParamDirection.Out}, directions

    def test_ambiguous_arg_upgrades_every_candidate_parameter(self):
        """Control flow can leave a value naming more than one buffer.

        The callee writes whichever ``t`` turned out to be, so both ``a`` and
        ``b`` may be written and both must be upgraded. Skipping the ambiguous
        var dropped the dependency for every candidate at once — the direction
        that fails silently, since an under-declared ``In`` loses the RAW edge
        and races on device where an over-declared ``Out`` only over-orders.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def writer(
                self, src: pl.Tensor[[64], pl.FP32], out: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(src, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                src: pl.Tensor[[64], pl.FP32],
                a: pl.Tensor[[64], pl.FP32],
                b: pl.Tensor[[64], pl.FP32],
                cond: pl.Scalar[pl.INT32],
            ):
                if cond > 0:
                    t: pl.Tensor[[64], pl.FP32] = a
                else:
                    t: pl.Tensor[[64], pl.FP32] = b
                _r: pl.Tensor[[64], pl.FP32] = self.writer(src, t)

        after = passes.convert_tensor_to_tile_ops()(passes.convert_to_ssa()(Prog))["main"]
        assert after is not None
        directions = {
            p.name_hint.split("__ssa_v")[0]: d for p, d in zip(after.params, after.param_directions)
        }
        assert directions["a"] == ir.ParamDirection.Out, directions
        assert directions["b"] == ir.ParamDirection.Out, directions
        # The read-only operand must not be swept up by the widening.
        assert directions["src"] == ir.ParamDirection.In, directions

    def test_direct_arg_still_upgrades_the_caller_parameter(self):
        """The un-carried shape keeps working: resolving to a buffer root is a
        generalisation of the identity lookup, not a replacement for it."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self, x: pl.Tensor[[64], pl.FP32], out: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self, x: pl.Tensor[[64], pl.FP32], dst: pl.Tensor[[64], pl.FP32]):
                _r: pl.Tensor[[64], pl.FP32] = self.kernel(x, dst)

        after = passes.convert_tensor_to_tile_ops()(passes.convert_to_ssa()(Prog))["main"]
        assert after is not None
        directions = {
            p.name_hint.split("__ssa_v")[0]: d for p, d in zip(after.params, after.param_directions)
        }
        assert directions["dst"] == ir.ParamDirection.Out

    def test_partial_write_and_history_read_through_reshape(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def write(self, x: pl.Tensor[[1, 64], pl.FP32], cache: pl.Out[pl.Tensor[[2, 64], pl.FP32]]):
                pl.store(pl.load(x, [0, 0], [1, 64]), [0, 0], cache)

            @pl.function(type=pl.FunctionType.InCore)
            def read(self, cache: pl.Tensor[[2, 64], pl.FP32], out: pl.Out[pl.Tensor[[1, 64], pl.FP32]]):
                pl.store(pl.load(cache, [1, 0], [1, 64]), [0, 0], out)

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                x: pl.Tensor[[1, 64], pl.FP32],
                cache: pl.Tensor[[128], pl.FP32],
                out: pl.Out[pl.Tensor[[1, 64], pl.FP32]],
            ):
                flat = pl.reshape(cache, [2, 64])
                self.read(flat, out)
                self.write(x, flat)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def write(self, x: pl.Tensor[[1, 64], pl.FP32], cache: pl.Out[pl.Tensor[[2, 64], pl.FP32]]):
                pl.tile.store(pl.tile.load(x, [0, 0], [1, 64], [1, 64]), [0, 0], cache)
                return  # noqa: PLR1711 - lowering materializes a void return in the IR.

            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def read(self, cache: pl.Tensor[[2, 64], pl.FP32], out: pl.Out[pl.Tensor[[1, 64], pl.FP32]]):
                pl.tile.store(pl.tile.load(cache, [1, 0], [1, 64], [1, 64]), [0, 0], out)
                return  # noqa: PLR1711 - lowering materializes a void return in the IR.

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                x: pl.Tensor[[1, 64], pl.FP32],
                cache: pl.InOut[pl.Tensor[[128], pl.FP32]],
                out: pl.Out[pl.Tensor[[1, 64], pl.FP32]],
            ):
                flat = pl.reshape(cache, [2, 64])
                self.read(flat, out)
                self.write(x, flat)

        ir.assert_structural_equal(passes.convert_tensor_to_tile_ops()(Before), Expected)

    @pytest.mark.parametrize("use_submit", [False, True])
    def test_read_returned_alias_from_reshape_write_keeps_inout(self, use_submit):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def write(
                self, x: pl.Tensor[[1, 64], pl.FP32], cache: pl.Out[pl.Tensor[[2, 64], pl.FP32]]
            ) -> pl.Tensor[[2, 64], pl.FP32]:
                return pl.store(pl.load(x, [0, 0], [1, 64]), [0, 0], cache)

            @pl.function(type=pl.FunctionType.Orchestration)
            def update(
                self, x: pl.Tensor[[1, 64], pl.FP32], cache: pl.Tensor[[2, 64], pl.FP32]
            ) -> pl.Tensor[[2, 64], pl.FP32]:
                return self.write(x, cache)

            @pl.function(type=pl.FunctionType.InCore)
            def read(self, cache: pl.Tensor[[2, 64], pl.FP32], out: pl.Out[pl.Tensor[[1, 64], pl.FP32]]):
                pl.store(pl.load(cache, [1, 0], [1, 64]), [0, 0], out)

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                x: pl.Tensor[[1, 64], pl.FP32],
                cache: pl.Tensor[[128], pl.FP32],
                out: pl.Out[pl.Tensor[[1, 64], pl.FP32]],
            ):
                flat = pl.reshape(cache, [2, 64])
                updated = self.update(x, flat)
                self.read(updated, out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def write(
                self, x: pl.Tensor[[1, 64], pl.FP32], cache: pl.Out[pl.Tensor[[2, 64], pl.FP32]]
            ) -> pl.Tensor[[2, 64], pl.FP32]:
                return pl.tile.store(pl.tile.load(x, [0, 0], [1, 64], [1, 64]), [0, 0], cache)

            @pl.function(type=pl.FunctionType.Orchestration)
            def update(
                self, x: pl.Tensor[[1, 64], pl.FP32], cache: pl.Out[pl.Tensor[[2, 64], pl.FP32]]
            ) -> pl.Tensor[[2, 64], pl.FP32]:
                return self.write(x, cache)

            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def read(self, cache: pl.Tensor[[2, 64], pl.FP32], out: pl.Out[pl.Tensor[[1, 64], pl.FP32]]):
                pl.tile.store(pl.tile.load(cache, [1, 0], [1, 64], [1, 64]), [0, 0], out)
                return  # noqa: PLR1711 - lowering materializes a void return in the IR.

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                x: pl.Tensor[[1, 64], pl.FP32],
                cache: pl.InOut[pl.Tensor[[128], pl.FP32]],
                out: pl.Out[pl.Tensor[[1, 64], pl.FP32]],
            ):
                flat = pl.reshape(cache, [2, 64])
                updated = self.update(x, flat)
                self.read(updated, out)

        def with_submit(program):
            source = ir.python_print(program)
            old = (
                "        updated: pl.Tensor[[2, 64], pl.FP32] = self.update(x, flat)\n"
                "        self.read(updated, out)"
            )
            assert old in source
            return pl.parse_program(
                source.replace(
                    old,
                    "        with pl.manual_scope():\n"
                    "            updated, tid = pl.submit(self.update, x, flat)\n"
                    "            self.read(updated, out)",
                )
            )

        before, expected = (with_submit(Before), with_submit(Expected)) if use_submit else (Before, Expected)
        after = passes.convert_tensor_to_tile_ops()(before)
        ir.assert_structural_equal(after, expected)
        update = after["update"]
        main = after["main"]
        assert update is not None and main is not None
        assert update.param_directions[1] == ir.ParamDirection.Out
        assert main.param_directions[1] == ir.ParamDirection.InOut

    @pytest.mark.parametrize("inline_return", [False, True])
    def test_unreshaped_output_return_keeps_inout_when_other_output_reshaped(self, inline_return):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def write(
                self,
                x: pl.Tensor[[1, 64], pl.FP32],
                first: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
                second: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
            ) -> pl.Tensor[[2, 64], pl.FP32]:
                value = pl.load(x, [0, 0], [1, 64])
                pl.store(value, [0, 0], first)
                pl.store(value, [0, 0], second)
                return second

            @pl.function(type=pl.FunctionType.InCore)
            def consume(self, buf: pl.InOut[pl.Tensor[[2, 64], pl.FP32]]):
                pl.store(pl.load(buf, [1, 0], [1, 64]), [0, 0], buf)

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                x: pl.Tensor[[1, 64], pl.FP32],
                a: pl.Tensor[[128], pl.FP32],
                b: pl.Tensor[[2, 64], pl.FP32],
            ):
                flat = pl.reshape(a, [2, 64])
                returned = self.write(x, flat, b)
                self.consume(returned)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def write(
                self,
                x: pl.Tensor[[1, 64], pl.FP32],
                first: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
                second: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
            ) -> pl.Tensor[[2, 64], pl.FP32]:
                value = pl.tile.load(x, [0, 0], [1, 64], [1, 64])
                pl.tile.store(value, [0, 0], first)
                pl.tile.store(value, [0, 0], second)
                return second

            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def consume(self, buf: pl.InOut[pl.Tensor[[2, 64], pl.FP32]]):
                pl.tile.store(pl.tile.load(buf, [1, 0], [1, 64], [1, 64]), [0, 0], buf)
                return  # noqa: PLR1711 - lowering materializes a void return in the IR.

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                x: pl.Tensor[[1, 64], pl.FP32],
                a: pl.InOut[pl.Tensor[[128], pl.FP32]],
                b: pl.InOut[pl.Tensor[[2, 64], pl.FP32]],
            ):
                flat = pl.reshape(a, [2, 64])
                returned = self.write(x, flat, b)
                self.consume(returned)

        def inline_store_return(program):
            source = ir.python_print(program)
            old = "        pl.tile.store(value, [0, 0], second)\n        return second"
            assert old in source
            new = "        return pl.tile.store(value, [0, 0], second)"
            return pl.parse_program(source.replace(old, new))

        before, expected = (
            (inline_store_return(Before), inline_store_return(Expected))
            if inline_return
            else (Before, Expected)
        )
        after = passes.convert_tensor_to_tile_ops()(before)
        ir.assert_structural_equal(after, expected)

    def test_two_trip_reshape_carry_preserves_both_backing_parameters(self):
        """The second iteration can return a different caller-owned buffer."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def write(
                self,
                x: pl.Tensor[[1, 64], pl.FP32],
                first: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
                second: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
                third: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
            ) -> tuple[pl.Tensor[[2, 64], pl.FP32], pl.Tensor[[2, 64], pl.FP32], pl.Tensor[[2, 64], pl.FP32]]:
                value = pl.load(x, [0, 0], [1, 64])
                pl.store(value, [0, 0], first)
                pl.store(value, [0, 0], second)
                pl.store(value, [0, 0], third)
                return first, second, third

            @pl.function(type=pl.FunctionType.InCore)
            def consume(self, buf: pl.InOut[pl.Tensor[[2, 64], pl.FP32]]):
                pl.store(pl.load(buf, [1, 0], [1, 64]), [0, 0], buf)

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                x: pl.Tensor[[1, 64], pl.FP32],
                a: pl.Tensor[[128], pl.FP32],
                b: pl.Tensor[[2, 64], pl.FP32],
            ):
                flat = pl.reshape(a, [2, 64])
                for _i, (carry,) in pl.range(2, init_values=(flat,)):
                    flat_arg = flat
                    b_arg = b
                    _write_first, _write_second, result = self.write(x, flat_arg, b_arg, carry)
                    self.consume(result)
                    _next = pl.yield_(b)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def write(
                self,
                x: pl.Tensor[[1, 64], pl.FP32],
                first: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
                second: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
                third: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
            ) -> tuple[pl.Tensor[[2, 64], pl.FP32], pl.Tensor[[2, 64], pl.FP32], pl.Tensor[[2, 64], pl.FP32]]:
                value = pl.tile.load(x, [0, 0], [1, 64], [1, 64])
                pl.tile.store(value, [0, 0], first)
                pl.tile.store(value, [0, 0], second)
                pl.tile.store(value, [0, 0], third)
                return first, second, third

            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def consume(self, buf: pl.InOut[pl.Tensor[[2, 64], pl.FP32]]):
                pl.tile.store(pl.tile.load(buf, [1, 0], [1, 64], [1, 64]), [0, 0], buf)
                return  # noqa: PLR1711 - lowering materializes a void return in the IR.

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                x: pl.Tensor[[1, 64], pl.FP32],
                a: pl.InOut[pl.Tensor[[128], pl.FP32]],
                b: pl.InOut[pl.Tensor[[2, 64], pl.FP32]],
            ):
                flat = pl.reshape(a, [2, 64])
                for _i, (carry,) in pl.range(2, init_values=(flat,)):
                    flat_arg = flat
                    b_arg = b
                    _write_first, _write_second, result = self.write(x, flat_arg, b_arg, carry)
                    self.consume(result)
                    _next = pl.yield_(b)

        after = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_graph_loop_writes_through_body_local_reshape_backedge(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def update(self, buf: pl.InOut[pl.Tensor[[2, 64], pl.FP32]]):
                pl.store(pl.load(buf, [1, 0], [1, 64]), [0, 0], buf)

            @pl.function(type=pl.FunctionType.Graph)
            def graph(self, a: pl.Tensor[[1, 128], pl.FP32], b: pl.Tensor[[1, 128], pl.FP32]):
                first = pl.reshape(a, [2, 64])
                for _i, (carry,) in pl.range(2, init_values=(first,)):
                    self.update(carry)
                    next_buf = pl.reshape(b, [2, 64])
                    _result = pl.yield_(next_buf)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def update(self, buf: pl.InOut[pl.Tensor[[2, 64], pl.FP32]]):
                pl.tile.store(pl.tile.load(buf, [1, 0], [1, 64], [1, 64]), [0, 0], buf)
                return  # noqa: PLR1711 - lowering materializes the void return.

            @pl.function(type=pl.FunctionType.Graph)
            def graph(
                self,
                a: pl.InOut[pl.Tensor[[1, 128], pl.FP32]],
                b: pl.InOut[pl.Tensor[[1, 128], pl.FP32]],
            ):
                first = pl.reshape(a, [2, 64])
                for _i, (carry,) in pl.range(2, init_values=(first,)):
                    self.update(carry)
                    next_buf = pl.reshape(b, [2, 64])
                    _result = pl.yield_(next_buf)

        ir.assert_structural_equal(passes.convert_tensor_to_tile_ops()(Before), Expected)

    def test_reshape_inout_in_child_graph_preserves_explicit_outer_out(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.Orchestration)
            def initialize(
                self, seed: pl.Tensor[[1, 128], pl.FP32], dst: pl.Out[pl.Tensor[[1, 128], pl.FP32]]
            ) -> pl.Tensor[[1, 128], pl.FP32]:
                return dst

            @pl.function(type=pl.FunctionType.Orchestration)
            def overwrite(self, dst: pl.Out[pl.Tensor[[2, 64], pl.FP32]]) -> pl.Tensor[[2, 64], pl.FP32]:
                return dst

            @pl.function(type=pl.FunctionType.Graph)
            def child(self, dst: pl.Tensor[[1, 128], pl.FP32]):
                view = pl.reshape(dst, [2, 64])
                self.overwrite(view)

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self, seed: pl.Tensor[[1, 128], pl.FP32], dst: pl.Out[pl.Tensor[[1, 128], pl.FP32]]
            ) -> pl.Tensor[[1, 128], pl.FP32]:
                ready = self.initialize(seed, dst)
                self.child(ready)
                return ready

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.Orchestration)
            def initialize(
                self, seed: pl.Tensor[[1, 128], pl.FP32], dst: pl.Out[pl.Tensor[[1, 128], pl.FP32]]
            ) -> pl.Tensor[[1, 128], pl.FP32]:
                return dst

            @pl.function(type=pl.FunctionType.Orchestration)
            def overwrite(self, dst: pl.Out[pl.Tensor[[2, 64], pl.FP32]]) -> pl.Tensor[[2, 64], pl.FP32]:
                return dst

            @pl.function(type=pl.FunctionType.Graph)
            def child(self, dst: pl.InOut[pl.Tensor[[1, 128], pl.FP32]]):
                view = pl.reshape(dst, [2, 64])
                self.overwrite(view)

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self, seed: pl.Tensor[[1, 128], pl.FP32], dst: pl.Out[pl.Tensor[[1, 128], pl.FP32]]
            ) -> pl.Tensor[[1, 128], pl.FP32]:
                ready = self.initialize(seed, dst)
                self.child(ready)
                return ready

        ir.assert_structural_equal(passes.convert_tensor_to_tile_ops()(Before), Expected)

    @pytest.mark.parametrize(
        "return_mode", ["unknown_output", "input", "reshaped_input", "reversed_tuple", "slice"]
    )
    def test_return_matching_retains_actual_backing_parameters(self, return_mode):
        """Return bindings preserve backing parameters and remain conservative for unknown storage."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def first(
                self,
                x: pl.Tensor[[1, 64], pl.FP32],
                a: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
                b: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
            ) -> pl.Tensor[[2, 64], pl.FP32]:
                value = pl.load(x, [0, 0], [1, 64])
                pl.store(value, [0, 0], a)
                pl.store(value, [0, 0], b)
                return b

            @pl.function(type=pl.FunctionType.InCore)
            def write(
                self,
                x: pl.Tensor[[1, 64], pl.FP32],
                first: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
                second: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
                third: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
            ) -> pl.Tensor[[2, 64], pl.FP32]:
                value = pl.load(x, [0, 0], [1, 64])
                pl.store(value, [0, 0], first)
                pl.store(value, [0, 0], second)
                pl.store(value, [0, 0], third)
                return third

            @pl.function(type=pl.FunctionType.InCore)
            def consume(self, buf: pl.InOut[pl.Tensor[[2, 64], pl.FP32]]):
                pl.store(pl.load(buf, [1, 0], [1, 64]), [0, 0], buf)

            @pl.function(type=pl.FunctionType.Orchestration)
            def forward(
                self,
                x: pl.Tensor[[1, 64], pl.FP32],
                value: pl.Tensor[[2, 64], pl.FP32],
                scratch: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
            ) -> pl.Tensor[[2, 64], pl.FP32]:
                self.write(x, scratch, scratch, scratch)
                return value

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                x: pl.Tensor[[1, 64], pl.FP32],
                a: pl.Tensor[[128], pl.FP32],
                b: pl.Tensor[[2, 64], pl.FP32],
            ):
                flat = pl.reshape(a, [2, 64])
                pair = (b, b)
                alias = pair[0]
                first_flat = flat
                middle = self.first(x, first_flat, alias)
                result = self.write(x, flat, b, middle)
                self.consume(result)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def first(
                self,
                x: pl.Tensor[[1, 64], pl.FP32],
                a: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
                b: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
            ) -> pl.Tensor[[2, 64], pl.FP32]:
                value = pl.tile.load(x, [0, 0], [1, 64], [1, 64])
                pl.tile.store(value, [0, 0], a)
                pl.tile.store(value, [0, 0], b)
                return b

            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def write(
                self,
                x: pl.Tensor[[1, 64], pl.FP32],
                first: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
                second: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
                third: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
            ) -> pl.Tensor[[2, 64], pl.FP32]:
                value = pl.tile.load(x, [0, 0], [1, 64], [1, 64])
                pl.tile.store(value, [0, 0], first)
                pl.tile.store(value, [0, 0], second)
                pl.tile.store(value, [0, 0], third)
                return third

            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def consume(self, buf: pl.InOut[pl.Tensor[[2, 64], pl.FP32]]):
                pl.tile.store(pl.tile.load(buf, [1, 0], [1, 64], [1, 64]), [0, 0], buf)
                return  # noqa: PLR1711 - lowering materializes a void return in the IR.

            @pl.function(type=pl.FunctionType.Orchestration)
            def forward(
                self,
                x: pl.Tensor[[1, 64], pl.FP32],
                value: pl.Tensor[[2, 64], pl.FP32],
                scratch: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
            ) -> pl.Tensor[[2, 64], pl.FP32]:
                self.write(x, scratch, scratch, scratch)
                return value

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                x: pl.Tensor[[1, 64], pl.FP32],
                a: pl.InOut[pl.Tensor[[128], pl.FP32]],
                b: pl.InOut[pl.Tensor[[2, 64], pl.FP32]],
            ):
                flat = pl.reshape(a, [2, 64])
                pair = (b, b)
                alias = pair[0]
                first_flat = flat
                middle = self.first(x, first_flat, alias)
                result = self.write(x, flat, b, middle)
                self.consume(result)

        def select_return(program):
            if return_mode == "unknown_output":
                return program
            source = ir.python_print(program)
            if return_mode == "reversed_tuple":
                start = source.index("    def first(")
                end = source.index("\n    @pl.function(", start)
                first = source[start:end]
                tensor = "pl.Tensor[[2, 64], pl.FP32]"
                first = first.replace(f"-> {tensor}:", f"-> tuple[{tensor}, {tensor}]:")
                first = first.replace("        return b", "        return b, a")
                source = source[:start] + first + source[end:]
                source = source.replace(
                    "        middle: " + tensor + " = self.first(x, first_flat, alias)",
                    "        first_b = b\n        middle, _unused = self.first(x, first_flat, first_b)",
                )
                return pl.parse_program(source)
            if return_mode == "slice":
                end = source.index("\n", source.index("    def main("))
                signature = source[:end].replace(
                    "a: pl.InOut[pl.Tensor[[128], pl.FP32]]", "a: pl.Tensor[[128], pl.FP32]"
                )
                return pl.parse_program(
                    signature
                    + "\n        part = pl.slice(b, [2, 64], [0, 0])"
                    + "\n        flat = pl.reshape(part, [2, 64])"
                    + "\n        result = self.first(x, b, flat)"
                    + "\n        self.consume(result)\n"
                )
            old_call = "self.first(x, first_flat, alias)"
            assert old_call in source
            source = source.replace(old_call, "self.forward(x, b, first_flat)")
            if return_mode == "reshaped_input":
                old_return = "        return value"
                assert old_return in source
                source = source.replace(
                    old_return, "        view = pl.reshape(value, [2, 64])\n        return view"
                )
            return pl.parse_program(source)

        before, expected = select_return(Before), select_return(Expected)
        after = passes.convert_tensor_to_tile_ops()(before)
        ir.assert_structural_equal(after, expected)

    def test_distributed_return_preserves_inout_backing_parameter(self):
        """A write through a distributed return upgrades its backing parameter."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.Orchestration)
            def produce(
                self,
                a: pl.Out[pld.DistributedTensor[[64], pl.FP32]],
                b: pl.Out[pld.DistributedTensor[[64], pl.FP32]],
            ) -> tuple[pld.DistributedTensor[[64], pl.FP32], pld.DistributedTensor[[64], pl.FP32]]:
                return a, b

            @pl.function(type=pl.FunctionType.Orchestration)
            def consume(
                self, value: pl.InOut[pld.DistributedTensor[[64], pl.FP32]]
            ) -> pld.DistributedTensor[[64], pl.FP32]:
                return value

            @pl.function(type=pl.FunctionType.Orchestration)
            def forward(
                self,
                value: pld.DistributedTensor[[64], pl.FP32],
                scratch: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pld.DistributedTensor[[64], pl.FP32]:
                return value

            @pl.function(type=pl.FunctionType.Orchestration)
            def forward_distributed(
                self,
                value: pld.DistributedTensor[[64], pl.FP32],
                out: pl.Out[pld.DistributedTensor[[64], pl.FP32]],
            ) -> pld.DistributedTensor[[64], pl.FP32]:
                return value

            @pl.function(type=pl.FunctionType.Orchestration)
            def tuple_result(
                self,
                a: pld.DistributedTensor[[64], pl.FP32],
                b: pld.DistributedTensor[[64], pl.FP32],
            ):
                u, _unused = self.produce(a, b)
                self.consume(u)

            @pl.function(type=pl.FunctionType.Orchestration)
            def single_result(
                self,
                a: pld.DistributedTensor[[64], pl.FP32],
                scratch: pl.Tensor[[1, 64], pl.FP32],
            ):
                flat = pl.reshape(scratch, [64])
                middle = self.forward(a, flat)
                _unused, u = self.produce(a, middle)
                self.consume(u)

            @pl.function(type=pl.FunctionType.Orchestration)
            def fallback_result(
                self,
                a: pld.DistributedTensor[[64], pl.FP32],
            ):
                pair = (a, a)
                alias = pair[0]
                returned = self.forward_distributed(alias, a)
                self.consume(returned)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.Orchestration)
            def produce(
                self,
                a: pl.Out[pld.DistributedTensor[[64], pl.FP32]],
                b: pl.Out[pld.DistributedTensor[[64], pl.FP32]],
            ) -> tuple[pld.DistributedTensor[[64], pl.FP32], pld.DistributedTensor[[64], pl.FP32]]:
                return a, b

            @pl.function(type=pl.FunctionType.Orchestration)
            def consume(
                self, value: pl.InOut[pld.DistributedTensor[[64], pl.FP32]]
            ) -> pld.DistributedTensor[[64], pl.FP32]:
                return value

            @pl.function(type=pl.FunctionType.Orchestration)
            def forward(
                self,
                value: pld.DistributedTensor[[64], pl.FP32],
                scratch: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pld.DistributedTensor[[64], pl.FP32]:
                return value

            @pl.function(type=pl.FunctionType.Orchestration)
            def forward_distributed(
                self,
                value: pld.DistributedTensor[[64], pl.FP32],
                out: pl.Out[pld.DistributedTensor[[64], pl.FP32]],
            ) -> pld.DistributedTensor[[64], pl.FP32]:
                return value

            @pl.function(type=pl.FunctionType.Orchestration)
            def tuple_result(
                self,
                a: pl.InOut[pld.DistributedTensor[[64], pl.FP32]],
                b: pl.Out[pld.DistributedTensor[[64], pl.FP32]],
            ):
                u, _unused = self.produce(a, b)
                self.consume(u)

            @pl.function(type=pl.FunctionType.Orchestration)
            def single_result(
                self,
                a: pl.InOut[pld.DistributedTensor[[64], pl.FP32]],
                scratch: pl.InOut[pl.Tensor[[1, 64], pl.FP32]],
            ):
                flat = pl.reshape(scratch, [64])
                middle = self.forward(a, flat)
                _unused, u = self.produce(a, middle)
                self.consume(u)

            @pl.function(type=pl.FunctionType.Orchestration)
            def fallback_result(
                self,
                a: pl.InOut[pld.DistributedTensor[[64], pl.FP32]],
            ):
                pair = (a, a)
                alias = pair[0]
                returned = self.forward_distributed(alias, a)
                self.consume(returned)

        after = passes.convert_tensor_to_tile_ops()(Before)
        ir.assert_structural_equal(after, Expected)


class TestTensorCastConversion:
    def test_saturation_mode_survives_tensor_to_tile_lowering(self):
        """tensor.cast -> tile.cast must carry an opt-out across.

        Losing it here would silently re-saturate a cast whose author asked for
        wrapping, with no diagnostic anywhere downstream.
        """
        saturation_mode = "off"

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self, x: pl.Tensor[[8, 256], pl.FP16], out: pl.Out[pl.Tensor[[8, 256], pl.INT8]]
            ) -> pl.Tensor[[8, 256], pl.INT8]:
                q: pl.Tensor[[8, 256], pl.INT8] = pl.cast(
                    x, pl.INT8, mode="trunc", saturation_mode=saturation_mode
                )
                stored_output = pl.assemble(out, q, [0, 0])
                return stored_output

            @pl.function
            def main(self, x: pl.Tensor[[8, 256], pl.FP16]):
                main_incore_0_out = pl.create_tensor([8, 256], dtype=pl.INT8)
                _q: pl.Tensor[[8, 256], pl.INT8] = self.main_incore_0(x, main_incore_0_out)

        after = passes.convert_tensor_to_tile_ops()(Before)
        cast_calls = _find_calls_to(_require_function(after, "main_incore_0"), "tile.cast")
        assert len(cast_calls) == 1
        assert cast_calls[0].kwargs["saturation_mode"] == 0
        assert cast_calls[0].kwargs["mode"] == 5

    def test_default_cast_gains_no_saturation_kwarg(self):
        """Conversion must not stamp the default onto a cast that left it implicit."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self, x: pl.Tensor[[8, 256], pl.FP16], out: pl.Out[pl.Tensor[[8, 256], pl.INT8]]
            ) -> pl.Tensor[[8, 256], pl.INT8]:
                q: pl.Tensor[[8, 256], pl.INT8] = pl.cast(x, pl.INT8, mode="trunc")
                stored_output = pl.assemble(out, q, [0, 0])
                return stored_output

            @pl.function
            def main(self, x: pl.Tensor[[8, 256], pl.FP16]):
                main_incore_0_out = pl.create_tensor([8, 256], dtype=pl.INT8)
                _q: pl.Tensor[[8, 256], pl.INT8] = self.main_incore_0(x, main_incore_0_out)

        after = passes.convert_tensor_to_tile_ops()(Before)
        cast_calls = _find_calls_to(_require_function(after, "main_incore_0"), "tile.cast")
        assert len(cast_calls) == 1
        assert "saturation_mode" not in cast_calls[0].kwargs


@pytest.mark.parametrize("rows", [1, 3, 63, 64, 65])
def test_col_sum_binary_uses_half_row_scratch(rows):
    scratch_rows = (rows + 1) // 2

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            x: pl.Tensor[[rows, 32], pl.FP32],
            out: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
        ) -> pl.Tensor[[1, 32], pl.FP32]:
            r = pl.col_sum(x, is_binary=True)
            out[0:1, 0:32] = r
            return out

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            x: pl.Tensor[[rows, 32], pl.FP32],
            out: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
        ) -> pl.Tensor[[1, 32], pl.FP32]:
            xt = pl.load(x, [0, 0], [rows, 32])
            tmp = pl.tile.create([scratch_rows, 32], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            r = pl.tile.col_sum(xt, tmp)
            stored = pl.store(r, [0, 0], out)
            return stored

    _assert_convert_equal(Before, Expected)


@pytest.mark.parametrize("mapping", ["chain", "swap", "self_expression"])
@pytest.mark.parametrize("parameter_count", [2, 256])
def test_shared_callee_instantiates_shapes_simultaneously(mapping, parameter_count):
    """Caller expressions are opaque even when they reuse a callee Var object."""
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    span = ir.Span.unknown()
    index = ir.ScalarType(DataType.INDEX)
    n, m = ir.Var("N", index, span), ir.Var("M", index, span)
    x = ir.Var("x", ir.TensorType([n], DataType.FP32), span)
    y = ir.Var("y", ir.TensorType([m], DataType.FP32), span)
    result = ir.Var("result", x.type, span)
    extra_params = [ir.Var(f"extra_{i}", x.type, span) for i in range(parameter_count - 2)]
    kernel = ir.Function(
        "shared",
        [x, y, *extra_params],
        [x.type],
        ir.SeqStmts([ir.AssignStmt(result, tensor_ops.add(x, x), span), ir.ReturnStmt([result], span)], span),
        span,
        type=ir.FunctionType.InCore,
    )
    if mapping == "chain":
        first, second = m, ir.ConstInt(128, DataType.INDEX, span)
    elif mapping == "swap":
        first, second = m, n
    else:
        first, second = n + 1, m
    a = ir.Var("a", ir.TensorType([first], DataType.FP32), span)
    b = ir.Var("b", ir.TensorType([second], DataType.FP32), span)
    output = ir.Var("output", a.type, span)
    main = ir.Function(
        "main",
        [a, b],
        [a.type],
        ir.SeqStmts(
            [
                ir.AssignStmt(
                    output,
                    ir.Call(ir.GlobalVar("shared"), [a, b, *([a] * len(extra_params))], a.type, span),
                    span,
                ),
                ir.ReturnStmt([output], span),
            ],
            span,
        ),
        span,
        type=ir.FunctionType.Orchestration,
    )
    with passes.PassContext([]):
        after = passes.convert_tensor_to_tile_ops()(ir.Program([kernel, main], "test", span))
    dispatches = []
    allocations = []

    class Collector(ir.IRVisitor):
        def visit_call(self, op):
            if isinstance(op.op, ir.GlobalVar):
                dispatches.append(op)
            elif op.op.name == ir.get_op("tensor.create").name:
                allocations.append(op)
            super().visit_call(op)

    lowered_main = after.get_function("main")
    assert lowered_main is not None
    Collector().visit_function(lowered_main)
    assert len(allocations) == 1 and len(dispatches) == 1
    call = dispatches[0]
    assert call.args[0] is a and call.args[1] is b
    ir.assert_structural_equal(call.type, a.type)
    ir.assert_structural_equal(call.args[-1].type, a.type)
    ir.assert_structural_equal(allocations[0].type, a.type)


@pytest.mark.parametrize("wrapper_type", [ir.FunctionType.Group, ir.FunctionType.Spmd])
@pytest.mark.parametrize("use_submit", [False, True])
def test_private_wrapper_output_rebinds_tensor_dim_operand(wrapper_type, use_submit):
    """A simple wrapper can acquire a richer output type from its child kernel."""
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    span = ir.Span.unknown()
    tensor_type = ir.TensorType([64], DataType.FP32)
    x = ir.Var("kernel_input", tensor_type, span)
    create = tensor_ops.create([tensor_ops.dim(x, 0)], DataType.FP32)
    result = ir.Var("result", create.type, span)
    load = tile_ops.load(x, [0], [64], target_memory=MemorySpace.Vec)
    loaded = ir.Var("loaded", load.type, span)
    kernel = ir.Function(
        "kernel",
        [x],
        [result.type],
        ir.SeqStmts(
            [
                ir.AssignStmt(result, create, span),
                ir.AssignStmt(loaded, load, span),
                ir.EvalStmt(tile_ops.store(loaded, [0], result), span),
                ir.ReturnStmt([result], span),
            ],
            span,
        ),
        span,
        type=ir.FunctionType.InCore,
    )
    w = ir.Var("wrapper_input", tensor_type, span)
    wrapped_type = ir.TensorType([tensor_ops.dim(w, 0)], DataType.FP32)
    wrapper = ir.Function(
        "wrapper",
        [w],
        [],
        ir.SeqStmts(
            [
                ir.EvalStmt(ir.Call(ir.GlobalVar("kernel"), [w], wrapped_type, span), span),
                ir.ReturnStmt([], span),
            ],
            span,
        ),
        span,
        type=wrapper_type,
    )
    a = ir.Var("caller_input", tensor_type, span)
    dispatch = (
        ir.Submit(
            ir.GlobalVar("wrapper"), [a], [], {}, {}, ir.TupleType([ir.ScalarType(DataType.TASK_ID)]), span
        )
        if use_submit
        else ir.Call(ir.GlobalVar("wrapper"), [a], ir.UnknownType(), span)
    )
    main = ir.Function(
        "main",
        [a],
        [],
        ir.SeqStmts([ir.EvalStmt(dispatch, span), ir.ReturnStmt([], span)], span),
        span,
        type=ir.FunctionType.Orchestration,
    )
    with passes.PassContext([]):
        after = passes.convert_tensor_to_tile_ops()(ir.Program([kernel, wrapper, main], "test", span))
    lowered_main = after.get_function("main")
    lowered_wrapper = after.get_function("wrapper")
    assert lowered_main is not None and lowered_wrapper is not None
    allocation = _find_first_call_to(lowered_main, "tensor.create")
    assert allocation is not None and isinstance(allocation.type, ir.TensorType)
    extent = allocation.type.shape[0]
    assert isinstance(extent, ir.Call) and extent.op.name == ir.get_op("tensor.dim").name
    assert extent.args[0] is a  # Must not reference the out-of-scope wrapper_input.
    private_type = lowered_wrapper.params[-1].type
    assert isinstance(private_type, ir.TensorType)
    private_extent = private_type.shape[0]
    assert isinstance(private_extent, ir.Call) and private_extent.args[0] is w


@pytest.mark.parametrize("returned", ["value, alias", "alias, value", "value, value"])
def test_computed_return_aliases_share_one_output_storage(returned):
    """Designated local tile roots are definitions, not rebound formals."""
    before = pl.parse_program(f"""@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[64], pl.FP32]
    ) -> tuple[pl.Tensor[[64], pl.FP32], pl.Tensor[[64], pl.FP32]]:
        value = pl.add(x, x)
        alias = value
        return {returned}
""")
    after = passes.convert_tensor_to_tile_ops()(before)
    stored = "alias" if returned.startswith("alias") else "value__tile"
    expected = pl.parse_program(f"""@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[64], pl.FP32], ret0__out: pl.Out[pl.Tensor[[64], pl.FP32]]
    ) -> pl.Tensor[[64], pl.FP32]:
        x__tile: pl.Tile[[64], pl.FP32] = pl.tile.load(x, [0], [64], [64])
        value__tile: pl.Tile[[64], pl.FP32, pl.Mem.Vec] = pl.tile.add(x__tile, x__tile)
        alias: pl.Tile[[64], pl.FP32, pl.Mem.Vec] = value__tile
        ret0__store = pl.tile.store({stored}, [0], ret0__out)
        return ret0__out
""")
    # Two logical returns share one Out parameter and one writeback.
    ir.assert_structural_equal(after, expected)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
