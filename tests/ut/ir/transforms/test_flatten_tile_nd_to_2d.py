# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for FlattenTileNdTo2D pass."""

from collections.abc import Callable, Sequence
from typing import cast

import pypto
import pypto.language as pl
import pytest
from pypto import DataType, ir, passes
from pypto.ir import IRBuilder
from pypto.ir.op import tensor as tensor_ops
from pypto.ir.op import tile as tile_ops

_OP_TENSOR_VIEW = ir.get_op("tensor.view").name
_OP_TILE_CREATE = ir.get_op("tile.create").name
_OP_TILE_LOAD = ir.get_op("tile.load").name
_OP_TILE_MOVE = ir.get_op("tile.move").name
_OP_TILE_SLICE = ir.get_op("tile.slice").name
_OP_TILE_TRANSPOSE = ir.get_op("tile.transpose").name
_OP_TILE_BATCH_MATMUL = ir.get_op("tile.batch_matmul").name
_OP_TILE_BATCH_MATMUL_ACC = ir.get_op("tile.batch_matmul_acc").name
_OP_TILE_MATMUL = ir.get_op("tile.matmul").name
_OP_TILE_MATMUL_ACC = ir.get_op("tile.matmul_acc").name
_OP_TILE_RESHAPE = ir.get_op("tile.reshape").name
_OP_TILE_STORE = ir.get_op("tile.store").name

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

# (param_name, original_shape) — dtype is shared across the program.
InSpec = tuple[str, list[int]]

# (ib, in_tiles) -> final compute tile. Body may emit intermediate ``ib.let``
# bindings; the helper wraps the final value with ``ib.let("y_tile", ...)``
# unless it is already a Var.
TileBody = Callable[[IRBuilder, list[ir.Expr]], ir.Expr]


def _load2d(
    tensor: ir.Expr,
    offsets: list,
    shapes: list,
    flat_shape: list,
    dtype: DataType,
) -> ir.Call:
    """Build tile.load that keeps tensor-rank offsets/shapes but yields a 2D TileType.

    After flattening, ``FlattenTileNdTo2D`` keeps the original tensor-rank
    offsets/shapes in ``tile.load`` but overrides the result ``TileType`` to be
    2D (with a fresh ``tile_view``/``memory_space``). This helper builds that
    expected IR shape for tests.
    """
    nd_call = tile_ops.load(tensor, offsets, shapes, span=ir.Span.unknown())
    ref_tensor = ir.Var("_ref", ir.TensorType(flat_shape, dtype), ir.Span.unknown())
    ref_call = tile_ops.load(ref_tensor, [0] * len(flat_shape), flat_shape, span=ir.Span.unknown())
    flat_type = cast(ir.TileType, ref_call.type)
    return ir.Call(nd_call.op, list(nd_call.args), nd_call.kwargs, flat_type, nd_call.span)


def _wrap_main(
    ib: IRBuilder,
    prog,
    incore_gvar: ir.GlobalVar,
    in_specs: list[InSpec],
    out_shape: list[int],
    dtype: DataType,
) -> None:
    """Append the standard ``main`` orchestration function used by every test."""
    out_type = ir.TensorType(out_shape, dtype)
    with ib.function("main") as f:
        in_vars = [f.param(name, ir.TensorType(sh, dtype)) for name, sh in in_specs]
        f.return_type(out_type)
        out_v = f.param("out_0", out_type, direction=ir.ParamDirection.Out)
        y = ib.let("y", ir.Call(incore_gvar, [*in_vars, out_v], ir.Span.unknown()))
        ib.return_stmt(y)
    prog.add_function(f.get_result())


def _emit_compute(ib: IRBuilder, in_tiles: list[ir.Expr], body: TileBody) -> ir.Expr:
    """Run ``body`` and ensure its result is bound (as ``y_tile`` if not already a Var)."""
    result = body(ib, in_tiles)
    if isinstance(result, ir.Var):
        return result
    return ib.let("y_tile", result)


def _const_int_values(exprs: Sequence[ir.Expr]) -> list[int]:
    return [cast(ir.ConstInt, expr).value for expr in exprs]


def _build_before_nd(
    in_specs: list[InSpec],
    out_shape: list[int],
    dtype: DataType,
    body: TileBody,
    *,
    func_name: str = "main_incore_0",
    func_type: ir.FunctionType = ir.FunctionType.InCore,
) -> ir.Program:
    """Build a Before program: ``tile.load(orig) -> body -> tile.store(orig)``.

    Args:
        in_specs: Tensor input parameters (name + original shape).
        out_shape: Original shape of the ``out_0`` tensor parameter.
        dtype: Element dtype shared by tensors and tiles.
        body: Callable returning the final tile expression to store.
        func_name: InCore-variant function name.
        func_type: Function type (``InCore`` / ``AIC`` / ``AIV``).
    """
    span = ir.Span.unknown()
    out_zeros = [0] * len(out_shape)
    out_type = ir.TensorType(out_shape, dtype)

    ib = IRBuilder()
    with ib.program("main") as prog:
        gvar = prog.declare_function(func_name)
        prog.declare_function("main")

        with ib.function(func_name, type=func_type) as f:
            in_vars = [f.param(name, ir.TensorType(sh, dtype)) for name, sh in in_specs]
            out_p = f.param("out_0", out_type, direction=ir.ParamDirection.Out)
            f.return_type(out_type)
            in_tiles: list[ir.Expr] = [
                ib.let(f"{name}_tile", tile_ops.load(v, [0] * len(sh), sh, span=span))
                for (name, sh), v in zip(in_specs, in_vars, strict=True)
            ]
            result = _emit_compute(ib, in_tiles, body)
            out_r = ib.let("out_0", tile_ops.store(result, out_zeros, out_p))
            ib.return_stmt(out_r)
        prog.add_function(f.get_result())

        _wrap_main(ib, prog, gvar, in_specs, out_shape, dtype)
    return prog.get_result()


def _build_expected_2d(
    in_specs: list[InSpec],
    out_shape: list[int],
    flat_in_shapes: list[list[int]],
    dtype: DataType,
    body: TileBody,
    *,
    func_name: str = "main_incore_0",
    func_type: ir.FunctionType = ir.FunctionType.InCore,
) -> ir.Program:
    """Build an Expected program after flattening: ``_load2d(...) -> body -> tile.store(orig, shapes=)``.

    For inputs whose original rank is ``<= 2``, a regular ``tile.load`` is
    emitted instead of ``_load2d``. The ``tile.store`` always carries the
    original ``out_shape`` as ``shapes=`` when ``out_shape`` is >2D.
    """
    span = ir.Span.unknown()
    out_zeros = [0] * len(out_shape)
    out_type = ir.TensorType(out_shape, dtype)

    ib = IRBuilder()
    with ib.program("main") as prog:
        gvar = prog.declare_function(func_name)
        prog.declare_function("main")

        with ib.function(func_name, type=func_type) as f:
            in_vars = [f.param(name, ir.TensorType(sh, dtype)) for name, sh in in_specs]
            out_p = f.param("out_0", out_type, direction=ir.ParamDirection.Out)
            f.return_type(out_type)
            in_tiles: list[ir.Expr] = []
            for (name, sh), v, flat in zip(in_specs, in_vars, flat_in_shapes, strict=True):
                if len(sh) > 2:
                    in_tiles.append(ib.let(f"{name}_tile", _load2d(v, [0] * len(sh), sh, flat, dtype)))
                else:
                    in_tiles.append(ib.let(f"{name}_tile", tile_ops.load(v, [0] * len(sh), sh, span=span)))
            result = _emit_compute(ib, in_tiles, body)
            store_shapes = out_shape if len(out_shape) > 2 else None
            out_r = ib.let("out_0", tile_ops.store(result, out_zeros, out_p, store_shapes))
            ib.return_stmt(out_r)
        prog.add_function(f.get_result())

        _wrap_main(ib, prog, gvar, in_specs, out_shape, dtype)
    return prog.get_result()


def _build_expected_single_op(
    orig_shape: list,
    flat_shape: list,
    dtype: DataType,
    compute_op: Callable[[ir.Expr], ir.Call],
    *,
    func_name: str = "main_incore_0",
    func_type: ir.FunctionType = ir.FunctionType.InCore,
) -> ir.Program:
    """Single-input convenience wrapper around :func:`_build_expected_2d`."""
    return _build_expected_2d(
        [("x", orig_shape)],
        orig_shape,
        [flat_shape],
        dtype,
        lambda _ib, ts: compute_op(ts[0]),
        func_name=func_name,
        func_type=func_type,
    )


# ----------------------------------------------------------------------------
# Element-wise / scalar single-input ops on ND tiles -> 2D
# ----------------------------------------------------------------------------


class TestFlattenTileNdTo2DSingleInput:
    """Single-input element-wise / unary / scalar ops on >2D tiles get flattened."""

    @pytest.mark.parametrize(
        "orig_shape, flat_shape, dtype, op_factory, func_type, func_name",
        [
            # Element-wise binary op (same operand twice)
            (
                [2, 3, 4],
                [6, 4],
                DataType.FP32,
                lambda t: tile_ops.add(t, t),
                ir.FunctionType.InCore,
                "main_incore_0",
            ),
            (
                [2, 3, 4, 5],
                [24, 5],
                DataType.FP32,
                lambda t: tile_ops.mul(t, t),
                ir.FunctionType.InCore,
                "main_incore_0",
            ),
            (
                [2, 2, 2, 2, 4],
                [16, 4],
                DataType.FP32,
                lambda t: tile_ops.add(t, t),
                ir.FunctionType.InCore,
                "main_incore_0",
            ),
            # Unary ops
            ([2, 3, 4], [6, 4], DataType.FP32, tile_ops.exp, ir.FunctionType.InCore, "main_incore_0"),
            ([4, 2, 8], [8, 8], DataType.FP32, tile_ops.neg, ir.FunctionType.InCore, "main_incore_0"),
            # Tile-scalar ops
            (
                [2, 3, 4],
                [6, 4],
                DataType.FP32,
                lambda t: tile_ops.muls(t, 2.0),
                ir.FunctionType.InCore,
                "main_incore_0",
            ),
            (
                [2, 4, 8],
                [8, 8],
                DataType.FP32,
                lambda t: tile_ops.adds(t, 1.0),
                ir.FunctionType.InCore,
                "main_incore_0",
            ),
            # AIC / AIV variants behave the same as InCore
            (
                [2, 3, 4],
                [6, 4],
                DataType.FP32,
                lambda t: tile_ops.add(t, t),
                ir.FunctionType.AIC,
                "aic_func",
            ),
            ([4, 2, 8], [8, 8], DataType.FP32, tile_ops.exp, ir.FunctionType.AIV, "aiv_func"),
            # Different element dtype
            (
                [2, 4, 8],
                [8, 8],
                DataType.FP16,
                lambda t: tile_ops.add(t, t),
                ir.FunctionType.InCore,
                "main_incore_0",
            ),
        ],
        ids=[
            "add_3d_fp32",
            "mul_4d_fp32",
            "add_5d_fp32",
            "exp_3d_fp32",
            "neg_3d_fp32",
            "muls_3d_fp32",
            "adds_3d_fp32",
            "add_3d_aic",
            "exp_3d_aiv",
            "add_3d_fp16",
        ],
    )
    def test_single_input_op(self, orig_shape, flat_shape, dtype, op_factory, func_type, func_name):
        Before = _build_before_nd(
            [("x", orig_shape)],
            orig_shape,
            dtype,
            lambda _ib, ts: op_factory(ts[0]),
            func_name=func_name,
            func_type=func_type,
        )
        Expected = _build_expected_single_op(
            orig_shape, flat_shape, dtype, op_factory, func_name=func_name, func_type=func_type
        )
        After = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_reinterpret_view_chain_is_recreated_from_flattened_source(self):
        """Auto-shaped reinterpret views re-deduce their shapes from the flattened 2D input."""

        def body(ib: IRBuilder, tiles: list[ir.Expr]) -> ir.Expr:
            as_i16 = ib.let("as_i16", tile_ops.reinterpret_view(tiles[0], DataType.INT16))
            return tile_ops.reinterpret_view(as_i16, DataType.FP32)

        Before = _build_before_nd([("x", [2, 3, 4])], [2, 3, 4], DataType.FP32, body)
        Expected = _build_expected_2d(
            [("x", [2, 3, 4])],
            [2, 3, 4],
            [[6, 4]],
            DataType.FP32,
            body,
        )

        After = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(After, Expected)


# ----------------------------------------------------------------------------
# Two-input element-wise ops on ND tiles -> 2D
# ----------------------------------------------------------------------------


class TestFlattenTileNdTo2DTwoInput:
    """Two-input element-wise ops on >2D tiles get flattened."""

    @pytest.mark.parametrize(
        "orig_shape, flat_shape, op_factory",
        [
            ([2, 3, 4], [6, 4], lambda a, b: tile_ops.add(a, b)),
            ([3, 4, 5], [12, 5], lambda a, b: tile_ops.sub(a, b)),
        ],
        ids=["add_3d", "sub_3d"],
    )
    def test_two_input_op(self, orig_shape, flat_shape, op_factory):
        in_specs: list[InSpec] = [("x", orig_shape), ("y", orig_shape)]
        body: TileBody = lambda _ib, ts: op_factory(ts[0], ts[1])  # noqa: E731
        Before = _build_before_nd(in_specs, orig_shape, DataType.FP32, body)
        Expected = _build_expected_2d(in_specs, orig_shape, [flat_shape, flat_shape], DataType.FP32, body)
        After = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(After, Expected)


# ----------------------------------------------------------------------------
# Programs that should be left unchanged by the pass
# ----------------------------------------------------------------------------


class TestFlattenTileNdTo2DUnchanged:
    """Programs the pass must not modify."""

    @pytest.mark.parametrize(
        "shape",
        [[32, 64], [64]],
        ids=["2d_tile", "1d_tile"],
    )
    def test_low_rank_tile_unchanged(self, shape):
        """≤2D tiles in InCore functions are left as-is."""
        Before = _build_before_nd(
            [("x", shape)], shape, DataType.FP32, lambda _ib, ts: tile_ops.add(ts[0], ts[0])
        )
        After = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(After, Before)

    def test_non_incore_function_unchanged(self):
        """Non-InCore (regular) functions with 2D tiles are not modified."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[32, 64], pl.FP32],
                out_0: pl.Out[pl.Tensor[[32, 64], pl.FP32]],
            ) -> pl.Tensor[[32, 64], pl.FP32]:
                x_tile: pl.Tile[[32, 64], pl.FP32] = pl.load(x, [0, 0], [32, 64])
                y_tile: pl.Tile[[32, 64], pl.FP32] = pl.tile.add(x_tile, x_tile)
                out_store: pl.Tensor[[32, 64], pl.FP32] = pl.store(y_tile, [0, 0], out_0)
                return out_store

            @pl.function
            def main(self, x: pl.Tensor[[32, 64], pl.FP32]):
                out_0: pl.Tensor[[32, 64], pl.FP32] = pl.create_tensor([32, 64], dtype=pl.FP32)
                _y: pl.Tensor[[32, 64], pl.FP32] = self.main_incore_0(x, out_0)

        After = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(After, Before)

    def test_group_function_unchanged(self):
        """Group function is not an InCore variant -> unchanged."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.Group)
            def group_func(
                self, x: pl.Tensor[[2, 3, 4], pl.FP32], out: pl.Out[pl.Tensor[[2, 3, 4], pl.FP32]]
            ) -> pl.Tensor[[2, 3, 4], pl.FP32]:
                return pl.assemble(out, x, [0, 0, 0])

            @pl.function
            def main(self, x: pl.Tensor[[2, 3, 4], pl.FP32]):
                group_func_out = pl.create_tensor([2, 3, 4], dtype=pl.FP32)
                _y: pl.Tensor[[2, 3, 4], pl.FP32] = self.group_func(x, group_func_out)

        After = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(After, Before)


# ----------------------------------------------------------------------------
# Pass-level errors (CHECK macros surface as ValueError)
# ----------------------------------------------------------------------------


class TestFlattenTileNdTo2DErrors:
    """Pass-level errors surface as ``ValueError`` from C++ ``CHECK`` macros."""

    def test_dynamic_shape_error(self):
        """Dynamic (non-ConstInt) dimension on a >2D tile -> actionable CHECK error.

        A pl.dynamic dimension has no static bound, so it cannot back a fixed-size
        hardware tile dimension. When the op is not an auto-tileable
        load -> elementwise* -> store chain (here a bare ``tile.add``), the
        dynamic-tile strip-mine leaves it untouched and the flatten precondition
        must reject it with a message that names the constraint and points to the
        two real fixes (issue #1578).
        """
        span = ir.Span.unknown()
        n_var = ir.Var("n", ir.ScalarType(DataType.INT32), span)
        dim2 = ir.ConstInt(3, DataType.INT32, span)
        dim3 = ir.ConstInt(4, DataType.INT32, span)
        dyn_tile_type = ir.TileType([n_var, dim2, dim3], DataType.FP32)
        x_tile = ir.Var("x_tile", dyn_tile_type, span)
        add_call = ir.Call(ir.Op("tile.add"), [x_tile, x_tile], dyn_tile_type, span)
        y_tile = ir.Var("y_tile", dyn_tile_type, span)
        body = ir.AssignStmt(y_tile, add_call, span)
        func = ir.Function("incore_func", [x_tile], [dyn_tile_type], body, span, type=ir.FunctionType.InCore)
        program = ir.Program([func], "test_dyn", span)

        with pytest.raises(ValueError, match="cannot be flattened to 2D") as excinfo:
            passes.flatten_tile_nd_to_2d()(program)
        # The error must be actionable: it should point to both documented fixes.
        message = str(excinfo.value)
        assert "pl.parallel" in message
        assert "reshap" in message


# ----------------------------------------------------------------------------
# Dynamic valid_shape through the 3D->2D flatten (issue #1578)
# ----------------------------------------------------------------------------


def _dyn(name: str) -> ir.Var:
    """A dynamic (symbolic) INDEX dimension, as produced by ``pl.dynamic``."""
    return ir.Var(name, ir.ScalarType(DataType.INDEX), ir.Span.unknown())


def _shape_exprs(dims: list) -> list[ir.Expr]:
    """Normalize a mixed Python shape list to the Expr-only TensorType constructor."""
    span = ir.Span.unknown()
    exprs: list[ir.Expr] = []
    for dim in dims:
        if isinstance(dim, int):
            exprs.append(ir.ConstInt(dim, DataType.INDEX, span))
        else:
            exprs.append(dim)
    return exprs


def _incore_cast_chain(shapes: list, valid: list, tensor_shape: list) -> ir.Program:
    """Bare InCore function: ``tile.load -> tile.cast -> tile.store -> return``.

    ``shapes`` is the physical tile shape (the user-provided static chunk on the
    dynamic axis); ``valid`` is the per-dim valid extent (may hold ``ir.Var``
    entries for runtime-dynamic dimensions). Built via IRBuilder so the result is
    well-formed SSA. ``tile.load`` is the 4-arg form (physical ``shapes`` +
    ``valid_shape``) the user writes when chunking a dynamic dim themselves.
    """
    span = ir.Span.unknown()
    tensor_shape_exprs = _shape_exprs(tensor_shape)
    in_type = ir.TensorType(tensor_shape_exprs, DataType.BF16)
    out_type = ir.TensorType(tensor_shape_exprs, DataType.FP32)
    zeros = [0] * len(tensor_shape)

    ib = IRBuilder()
    with ib.function("cast_incore", type=ir.FunctionType.InCore) as f:
        x = f.param("x", in_type)
        out_p = f.param("out", out_type, direction=ir.ParamDirection.Out)
        f.return_type(out_type)
        x_tile = ib.let("x_tile", tile_ops.load(x, zeros, shapes, valid_shape=valid, span=span))
        y_tile = ib.let("y_tile", tile_ops.cast(x_tile, DataType.FP32, span=span))
        out_r = ib.let("out_0", tile_ops.store(y_tile, zeros, out_p, span=span))
        ib.return_stmt(out_r)
    return ir.Program([f.get_result()], "test_dyn_valid", span)


def _tile_calls(node) -> list[ir.Call]:
    """Collect every ``ir.Call`` whose result is a ``TileType`` reachable from ``node``."""
    out: list[ir.Call] = []

    def walk(n):
        if n is None:
            return
        if isinstance(n, ir.Call):
            if isinstance(n.type, ir.TileType):
                out.append(n)
            for arg in n.args:
                walk(arg)
        elif isinstance(n, ir.SeqStmts):
            for s in n.stmts:
                walk(s)
        elif isinstance(n, ir.AssignStmt):
            walk(n.value)
        elif isinstance(n, ir.EvalStmt):
            walk(n.expr)

    walk(node)
    return out


class TestFlattenTileNdTo2DDynamicValid:
    """The user chunks a dynamic dim themselves (a static physical ``shapes`` with
    the runtime extent in ``valid_shape``); FlattenTileNdTo2D lowers the >2D
    per-chunk tile to 2D while **preserving the dynamic ``valid_shape``** so the
    runtime tail survives (issue #1578)."""

    def test_static_physical_dynamic_valid_preserved(self):
        """phys ``[1, 16, 512]`` + valid ``[1, S, 512]`` flattens to a 2D tile
        whose merged valid_shape keeps the dynamic row extent (not reset to 16)."""
        s = _dyn("S")
        before = _incore_cast_chain(shapes=[1, 16, 512], valid=[1, s, 512], tensor_shape=[1, s, 512])

        # Keep property verification but skip the print->parse roundtrip check:
        # the hand-built dynamic Var does not round-trip in this minimal program
        # (the full @pl.jit pipeline round-trips fine — see the ST test
        # tests/st/codegen/dsl/test_flatten_dynamic_tile_3d.py).
        ctx = passes.PassContext(
            [passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)],
            passes.VerificationLevel.BASIC,
        )
        with ctx:
            after = passes.flatten_tile_nd_to_2d()(before)

        after_func = after.get_function("cast_incore")
        assert after_func is not None
        tile_calls = _tile_calls(after_func.body)
        assert tile_calls, "expected flattened tile ops in the rewritten body"
        assert all(len(cast(ir.TileType, call.type).shape) == 2 for call in tile_calls)
        loads = [c for c in tile_calls if c.op.name == _OP_TILE_LOAD]
        assert loads, "expected a tile.load in the flattened body"
        load_type = cast(ir.TileType, loads[0].type)
        # Physical shape flattened to 2D and is fully static.
        assert len(load_type.shape) == 2
        assert all(isinstance(d, ir.ConstInt) for d in load_type.shape)
        # valid_shape flattened to 2D, and its row extent stays DYNAMIC (the
        # min(CHUNK, S-c)-style tail was preserved, not reset to the physical 16).
        assert load_type.tile_view is not None
        valid = load_type.tile_view.valid_shape
        assert len(valid) == 2
        assert not isinstance(valid[0], ir.ConstInt), (
            f"merged valid row must stay dynamic, got static {valid[0]}"
        )
        assert isinstance(valid[1], ir.ConstInt) and valid[1].value == 512

    def test_static_partial_valid_flattens_without_widening(self):
        """A statically *partial* 3D tile keeps its narrower region through the flatten.

        The pass synthesizes its own ``tile.reshape``, so it now runs the same
        no-widening mapping user code does. Dropping the leading unit axis is a
        coordinate-only rank change, so ``[1, 16, 512]`` valid ``[1, 10, 512]``
        must land on ``[16, 512]`` valid ``[10, 512]`` — not be rounded back up
        to the full 16 rows, which would hand codegen 6 rows of padding as if
        they were real data.
        """
        before = _incore_cast_chain(shapes=[1, 16, 512], valid=[1, 10, 512], tensor_shape=[1, 16, 512])

        after = passes.flatten_tile_nd_to_2d()(before)

        after_func = after.get_function("cast_incore")
        assert after_func is not None
        loads = [c for c in _tile_calls(after_func.body) if c.op.name == ir.get_op("tile.load").name]
        assert loads, "expected a tile.load in the flattened body"
        load_type = cast(ir.TileType, loads[0].type)
        assert [cast(ir.ConstInt, d).value for d in load_type.shape] == [16, 512]
        assert load_type.tile_view is not None
        valid = load_type.tile_view.valid_shape
        assert [cast(ir.ConstInt, d).value for d in valid] == [10, 512]

    def test_static_3d_flattens(self):
        """A fully static 3D chain flattens to 2D normally."""
        before = _incore_cast_chain(shapes=[1, 8, 512], valid=[1, 8, 512], tensor_shape=[1, 8, 512])
        after = passes.flatten_tile_nd_to_2d()(before)
        after_func = after.get_function("cast_incore")
        assert after_func is not None
        for call in _tile_calls(after_func.body):
            assert len(cast(ir.TileType, call.type).shape) <= 2

    def test_dynamic_physical_shape_errors(self):
        """A >2D tile whose *physical* shape is dynamic (the user did not slice a
        static chunk) is rejected with an actionable message."""
        s = _dyn("S")
        before = _incore_cast_chain(shapes=[1, s, 512], valid=[1, s, 512], tensor_shape=[1, s, 512])
        with pytest.raises(ValueError, match="cannot be flattened to 2D") as excinfo:
            passes.flatten_tile_nd_to_2d()(before)
        message = str(excinfo.value)
        assert "pl.parallel" in message
        assert "reshap" in message


# ----------------------------------------------------------------------------
# Chained / multi-step bodies that exercise more than one tile op
# ----------------------------------------------------------------------------


class TestFlattenTileNdTo2DChainedOps:
    """Chained sequences of tile ops on >2D tiles get flattened in lock-step."""

    def test_chained_load_exp_add_muls_store(self):
        """``load -> exp -> add -> muls -> store`` chain on a 3D tile."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[2, 3, 4], pl.FP32],
                out_0: pl.Out[pl.Tensor[[2, 3, 4], pl.FP32]],
            ) -> pl.Tensor[[2, 3, 4], pl.FP32]:
                x_tile: pl.Tile[[2, 3, 4], pl.FP32] = pl.tile.load(x, [0, 0, 0], [2, 3, 4])
                a_tile: pl.Tile[[2, 3, 4], pl.FP32] = pl.tile.exp(x_tile)
                b_tile: pl.Tile[[2, 3, 4], pl.FP32] = pl.tile.add(a_tile, x_tile)
                c_tile: pl.Tile[[2, 3, 4], pl.FP32] = pl.tile.muls(b_tile, 0.5)
                out_0: pl.Tensor[[2, 3, 4], pl.FP32] = pl.tile.store(c_tile, [0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(self, x: pl.Tensor[[2, 3, 4], pl.FP32]):
                out_0: pl.Tensor[[2, 3, 4], pl.FP32] = pl.create_tensor([2, 3, 4], dtype=pl.FP32)
                _y: pl.Tensor[[2, 3, 4], pl.FP32] = self.main_incore_0(x, out_0)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[2, 3, 4], pl.FP32],
                out_0: pl.Out[pl.Tensor[[2, 3, 4], pl.FP32]],
            ) -> pl.Tensor[[2, 3, 4], pl.FP32]:
                x_tile: pl.Tile[[6, 4], pl.FP32] = pl.tile.load(x, [0, 0, 0], [2, 3, 4], [2, 3, 4])
                a_tile = pl.tile.exp(x_tile)
                b_tile = pl.tile.add(a_tile, x_tile)
                c_tile = pl.tile.muls(b_tile, 0.5)
                out_0_1 = pl.tile.store(c_tile, [0, 0, 0], out_0, [2, 3, 4])
                return out_0_1

            @pl.function
            def main(self, x: pl.Tensor[[2, 3, 4], pl.FP32]):
                out_0 = pl.create_tensor([2, 3, 4], dtype=pl.FP32)
                _y = self.main_incore_0(x, out_0)

        After = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(After, Expected)


# ----------------------------------------------------------------------------
# tile.create / tile.full inside the chain
# ----------------------------------------------------------------------------


class TestFlattenTileNdTo2DConstantOps:
    """``tile.create`` / ``tile.full`` shapes get flattened alongside the tile."""

    @pytest.mark.parametrize(
        "constant_factory",
        [
            lambda shape: tile_ops.create(shape, DataType.FP32),
            lambda shape: tile_ops.full(shape, DataType.FP32, 0.0),
        ],
        ids=["create", "full"],
    )
    def test_constant_op_shape_flattened(self, constant_factory):
        """``tile.<create|full>([2,3,4]) -> tile.add(load, c) -> store`` is flattened to ``[6, 4]``."""

        def make_body(shape: list[int]) -> TileBody:
            def body(ib: IRBuilder, ts: list[ir.Expr]) -> ir.Expr:
                tmp = ib.let("tmp", constant_factory(shape))
                return ib.let("y_tile", tile_ops.add(ts[0], tmp))

            return body

        in_specs: list[InSpec] = [("x", [2, 3, 4])]
        Before = _build_before_nd(in_specs, [2, 3, 4], DataType.FP32, make_body([2, 3, 4]))
        Expected = _build_expected_2d(in_specs, [2, 3, 4], [[6, 4]], DataType.FP32, make_body([6, 4]))
        After = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_create_full_add_chain(self):
        """``tile.create + tile.full + tile.add`` chain (no input tile.load) on 3D tiles."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[2, 3, 4], pl.FP32],
                out_0: pl.Out[pl.Tensor[[2, 3, 4], pl.FP32]],
            ) -> pl.Tensor[[2, 3, 4], pl.FP32]:
                a_tile: pl.Tile[[2, 3, 4], pl.FP32] = pl.tile.create([2, 3, 4], dtype=pl.FP32)
                b_tile: pl.Tile[[2, 3, 4], pl.FP32] = pl.tile.full([2, 3, 4], dtype=pl.FP32, value=1.0)
                c_tile: pl.Tile[[2, 3, 4], pl.FP32] = pl.tile.add(a_tile, b_tile)
                out_0: pl.Tensor[[2, 3, 4], pl.FP32] = pl.store(c_tile, [0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(self, x: pl.Tensor[[2, 3, 4], pl.FP32]):
                out_0: pl.Tensor[[2, 3, 4], pl.FP32] = pl.create_tensor([2, 3, 4], dtype=pl.FP32)
                _y: pl.Tensor[[2, 3, 4], pl.FP32] = self.main_incore_0(x, out_0)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[2, 3, 4], pl.FP32],
                out_0: pl.Out[pl.Tensor[[2, 3, 4], pl.FP32]],
            ) -> pl.Tensor[[2, 3, 4], pl.FP32]:
                a_tile = pl.tile.create([6, 4], dtype=pl.FP32)
                b_tile = pl.tile.full([6, 4], dtype=pl.FP32, value=1.0)
                c_tile = pl.tile.add(a_tile, b_tile)
                out_store = pl.store(c_tile, [0, 0, 0], out_0, shapes=[2, 3, 4])
                return out_store

            @pl.function
            def main(self, x: pl.Tensor[[2, 3, 4], pl.FP32]):
                out_0 = pl.create_tensor([2, 3, 4], dtype=pl.FP32)
                _y = self.main_incore_0(x, out_0)

        After = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(After, Expected)


# ----------------------------------------------------------------------------
# Multi-store / mixed-rank / multi-function programs
# ----------------------------------------------------------------------------


class TestFlattenTileNdTo2DMultiOutput:
    """Programs with multiple stores, mixed ranks, or multiple InCore functions."""

    def test_mixed_2d_and_3d_tiles(self):
        """3D path is flattened, 2D path is left unchanged within the same function."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[2, 3, 4], pl.FP32],
                y: pl.Tensor[[32, 64], pl.FP32],
                out_0: pl.Out[pl.Tensor[[2, 3, 4], pl.FP32]],
                out_1: pl.Out[pl.Tensor[[32, 64], pl.FP32]],
            ) -> tuple[pl.Tensor[[2, 3, 4], pl.FP32], pl.Tensor[[32, 64], pl.FP32]]:
                x_tile: pl.Tile[[2, 3, 4], pl.FP32] = pl.load(x, [0, 0, 0], [2, 3, 4])
                a_tile: pl.Tile[[2, 3, 4], pl.FP32] = pl.tile.exp(x_tile)
                out_0: pl.Tensor[[2, 3, 4], pl.FP32] = pl.store(a_tile, [0, 0, 0], out_0)
                y_tile: pl.Tile[[32, 64], pl.FP32] = pl.load(y, [0, 0], [32, 64])
                b_tile: pl.Tile[[32, 64], pl.FP32] = pl.tile.add(y_tile, y_tile)
                out_1: pl.Tensor[[32, 64], pl.FP32] = pl.store(b_tile, [0, 0], out_1)
                return out_0, out_1

            @pl.function
            def main(
                self,
                x: pl.Tensor[[2, 3, 4], pl.FP32],
                y: pl.Tensor[[32, 64], pl.FP32],
            ):
                out_0: pl.Tensor[[2, 3, 4], pl.FP32] = pl.create_tensor([2, 3, 4], dtype=pl.FP32)
                out_1: pl.Tensor[[32, 64], pl.FP32] = pl.create_tensor([32, 64], dtype=pl.FP32)
                _r, _main_incore_0_out_1 = self.main_incore_0(x, y, out_0, out_1)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[2, 3, 4], pl.FP32],
                y: pl.Tensor[[32, 64], pl.FP32],
                out_0: pl.Out[pl.Tensor[[2, 3, 4], pl.FP32]],
                out_1: pl.Out[pl.Tensor[[32, 64], pl.FP32]],
            ) -> tuple[pl.Tensor[[2, 3, 4], pl.FP32], pl.Tensor[[32, 64], pl.FP32]]:
                x_tile: pl.Tile[[6, 4], pl.FP32] = pl.tile.load(x, [0, 0, 0], [2, 3, 4], [2, 3, 4])
                a_tile = pl.tile.exp(x_tile)
                out_0_1 = pl.tile.store(a_tile, [0, 0, 0], out_0, [2, 3, 4])
                y_tile: pl.Tile[[32, 64], pl.FP32] = pl.tile.load(y, [0, 0], [32, 64], [32, 64])
                b_tile = pl.tile.add(y_tile, y_tile)
                out_1_1 = pl.tile.store(b_tile, [0, 0], out_1)
                return out_0_1, out_1_1

            @pl.function
            def main(
                self,
                x: pl.Tensor[[2, 3, 4], pl.FP32],
                y: pl.Tensor[[32, 64], pl.FP32],
            ):
                out_0 = pl.create_tensor([2, 3, 4], dtype=pl.FP32)
                out_1 = pl.create_tensor([32, 64], dtype=pl.FP32)
                _r, _main_incore_0_out_1 = self.main_incore_0(x, y, out_0, out_1)

        After = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_two_stores_same_shape(self):
        """Two separate load-compute-store chains on the same 3D shape."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[2, 3, 4], pl.FP32],
                out_0: pl.Out[pl.Tensor[[2, 3, 4], pl.FP32]],
                out_1: pl.Out[pl.Tensor[[2, 3, 4], pl.FP32]],
            ) -> tuple[pl.Tensor[[2, 3, 4], pl.FP32], pl.Tensor[[2, 3, 4], pl.FP32]]:
                x_tile: pl.Tile[[2, 3, 4], pl.FP32] = pl.load(x, [0, 0, 0], [2, 3, 4])
                a_tile: pl.Tile[[2, 3, 4], pl.FP32] = pl.tile.add(x_tile, x_tile)
                out_0: pl.Tensor[[2, 3, 4], pl.FP32] = pl.store(a_tile, [0, 0, 0], out_0)
                b_tile: pl.Tile[[2, 3, 4], pl.FP32] = pl.tile.mul(x_tile, x_tile)
                out_1: pl.Tensor[[2, 3, 4], pl.FP32] = pl.store(b_tile, [0, 0, 0], out_1)
                return out_0, out_1

            @pl.function
            def main(self, x: pl.Tensor[[2, 3, 4], pl.FP32]):
                out_0: pl.Tensor[[2, 3, 4], pl.FP32] = pl.create_tensor([2, 3, 4], dtype=pl.FP32)
                out_1: pl.Tensor[[2, 3, 4], pl.FP32] = pl.create_tensor([2, 3, 4], dtype=pl.FP32)
                _r, _main_incore_0_out_1 = self.main_incore_0(x, out_0, out_1)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[2, 3, 4], pl.FP32],
                out_0: pl.Out[pl.Tensor[[2, 3, 4], pl.FP32]],
                out_1: pl.Out[pl.Tensor[[2, 3, 4], pl.FP32]],
            ) -> tuple[pl.Tensor[[2, 3, 4], pl.FP32], pl.Tensor[[2, 3, 4], pl.FP32]]:
                x_tile: pl.Tile[[6, 4], pl.FP32] = pl.tile.load(x, [0, 0, 0], [2, 3, 4], [2, 3, 4])
                a_tile = pl.tile.add(x_tile, x_tile)
                out_0_1 = pl.tile.store(a_tile, [0, 0, 0], out_0, [2, 3, 4])
                b_tile = pl.tile.mul(x_tile, x_tile)
                out_1_1 = pl.tile.store(b_tile, [0, 0, 0], out_1, [2, 3, 4])
                return out_0_1, out_1_1

            @pl.function
            def main(self, x: pl.Tensor[[2, 3, 4], pl.FP32]):
                out_0 = pl.create_tensor([2, 3, 4], dtype=pl.FP32)
                out_1 = pl.create_tensor([2, 3, 4], dtype=pl.FP32)
                _r, _main_incore_0_out_1 = self.main_incore_0(x, out_0, out_1)

        After = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_multiple_incore_functions(self):
        """Two sibling InCore functions are independently transformed."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def incore_a(
                self,
                x: pl.Tensor[[2, 3, 4], pl.FP32],
                out_0: pl.Out[pl.Tensor[[2, 3, 4], pl.FP32]],
            ) -> pl.Tensor[[2, 3, 4], pl.FP32]:
                x_tile: pl.Tile[[2, 3, 4], pl.FP32] = pl.load(x, [0, 0, 0], [2, 3, 4])
                y_tile: pl.Tile[[2, 3, 4], pl.FP32] = pl.tile.add(x_tile, x_tile)
                out_0: pl.Tensor[[2, 3, 4], pl.FP32] = pl.store(y_tile, [0, 0, 0], out_0)
                return out_0

            @pl.function(type=pl.FunctionType.InCore)
            def incore_b(
                self,
                x: pl.Tensor[[3, 4, 5], pl.FP32],
                out_0: pl.Out[pl.Tensor[[3, 4, 5], pl.FP32]],
            ) -> pl.Tensor[[3, 4, 5], pl.FP32]:
                x_tile: pl.Tile[[3, 4, 5], pl.FP32] = pl.load(x, [0, 0, 0], [3, 4, 5])
                y_tile: pl.Tile[[3, 4, 5], pl.FP32] = pl.tile.mul(x_tile, x_tile)
                out_0: pl.Tensor[[3, 4, 5], pl.FP32] = pl.store(y_tile, [0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(
                self,
                x: pl.Tensor[[2, 3, 4], pl.FP32],
                y: pl.Tensor[[3, 4, 5], pl.FP32],
            ):
                out_a: pl.Tensor[[2, 3, 4], pl.FP32] = pl.create_tensor([2, 3, 4], dtype=pl.FP32)
                out_b: pl.Tensor[[3, 4, 5], pl.FP32] = pl.create_tensor([3, 4, 5], dtype=pl.FP32)
                _ra: pl.Tensor[[2, 3, 4], pl.FP32] = self.incore_a(x, out_a)
                _rb: pl.Tensor[[3, 4, 5], pl.FP32] = self.incore_b(y, out_b)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def incore_a(
                self,
                x: pl.Tensor[[2, 3, 4], pl.FP32],
                out_0: pl.Out[pl.Tensor[[2, 3, 4], pl.FP32]],
            ) -> pl.Tensor[[2, 3, 4], pl.FP32]:
                x_tile: pl.Tile[[6, 4], pl.FP32] = pl.tile.load(x, [0, 0, 0], [2, 3, 4], [2, 3, 4])
                y_tile = pl.tile.add(x_tile, x_tile)
                out_0_1 = pl.tile.store(y_tile, [0, 0, 0], out_0, [2, 3, 4])
                return out_0_1

            @pl.function(type=pl.FunctionType.InCore)
            def incore_b(
                self,
                x: pl.Tensor[[3, 4, 5], pl.FP32],
                out_0: pl.Out[pl.Tensor[[3, 4, 5], pl.FP32]],
            ) -> pl.Tensor[[3, 4, 5], pl.FP32]:
                x_tile: pl.Tile[[12, 5], pl.FP32] = pl.tile.load(x, [0, 0, 0], [3, 4, 5], [3, 4, 5])
                y_tile = pl.tile.mul(x_tile, x_tile)
                out_0_1 = pl.tile.store(y_tile, [0, 0, 0], out_0, [3, 4, 5])
                return out_0_1

            @pl.function
            def main(
                self,
                x: pl.Tensor[[2, 3, 4], pl.FP32],
                y: pl.Tensor[[3, 4, 5], pl.FP32],
            ):
                out_a = pl.create_tensor([2, 3, 4], dtype=pl.FP32)
                out_b = pl.create_tensor([3, 4, 5], dtype=pl.FP32)
                _ra = self.incore_a(x, out_a)
                _rb = self.incore_b(y, out_b)

        After = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(After, Expected)


# ----------------------------------------------------------------------------
# GM tensor.view / tensor.slice metadata and definition remapping
# ----------------------------------------------------------------------------


class TestFlattenTileNdTo2DCallRemapping:
    """Call references must follow scalar remapping without unbound Vars (#3046)."""

    @staticmethod
    def _definitions(program: ir.Program) -> dict[str, ir.AssignStmt]:
        class Collector(ir.IRVisitor):
            def __init__(self) -> None:
                super().__init__()
                self.definitions: dict[str, ir.AssignStmt] = {}

            def visit_assign_stmt(self, op: ir.AssignStmt) -> None:
                self.definitions[op.var.name_hint] = op
                super().visit_assign_stmt(op)

        function = program.get_function("kernel")
        assert function is not None
        collector = Collector()
        collector.visit_stmt(function.body)
        return collector.definitions

    @staticmethod
    def _assert_consumers_use_definition(definitions: dict[str, ir.AssignStmt], name: str) -> None:
        # Structural equality alone can miss a fresh Var with the correct type
        # but no defining statement. Both consumers must use the actual binding.
        for consumer in ("first", "second"):
            call = cast(ir.Call, definitions[consumer].value)
            assert call.args[0] is definitions[name].var

    @staticmethod
    def _assert_assignment_comments(program: ir.Program, expected: list[list[str]]) -> None:
        comments: list[list[str]] = []

        class Collector(ir.IRVisitor):
            def visit_assign_stmt(self, op: ir.AssignStmt) -> None:
                if op.leading_comments:
                    comments.append(list(op.leading_comments))
                super().visit_assign_stmt(op)

        function = program.get_function("kernel")
        assert function is not None
        Collector().visit_stmt(function.body)
        assert comments == expected

    def _assert_nd_transpose_storage(self, program: ir.Program) -> ir.MemRef:
        def output_bindings(program: ir.Program) -> list[ir.AssignStmt]:
            bindings: list[ir.AssignStmt] = []

            class Collector(ir.IRVisitor):
                def visit_assign_stmt(self, op: ir.AssignStmt) -> None:
                    if op.var.name_hint == "result":
                        bindings.append(op)
                    super().visit_assign_stmt(op)

            function = program.get_function("kernel")
            assert function is not None
            Collector().visit_stmt(function.body)
            assert len(bindings) == 3  # Output allocation and two page writebacks.
            return bindings

        bindings = output_bindings(program)
        assert cast(ir.Call, bindings[0].value).op.name == _OP_TILE_CREATE
        declared = cast(ir.TileType, bindings[0].var.type).memref
        assert declared is not None
        scratch = self._definitions(program)["trans_tmp_pool"].var
        assert cast(ir.TileType, scratch.type).memref is not declared

        # Explicit bindings belong on allocations. InitMemRef must inherit the
        # storage through assemble, rather than reject a new user-bound result.
        initialized = passes.init_mem_ref()(passes.infer_tile_memory_space()(program))
        for binding in bindings[1:]:
            assert cast(ir.TileType, binding.var.type).memref is None
        initialized_bindings = output_bindings(initialized)
        allocation = cast(ir.TileType, initialized_bindings[0].var.type).memref
        assert allocation is not None
        assert allocation.slot_count_ == declared.slot_count_
        for binding in initialized_bindings:
            assert cast(ir.TileType, binding.var.type).memref is allocation
        self._assert_consumers_use_definition(self._definitions(initialized), "result")
        return declared

    @pytest.mark.parametrize("assigned", [False, True], ids=["eval", "assign"])
    @pytest.mark.parametrize("dynamic_dst", [False, True], ids=["tensor", "dynamic_view"])
    def test_store_partition_remaps_valid_shape(self, assigned: bool, dynamic_dst: bool):
        """The injected window must use the rebuilt metadata scalar in both store forms."""
        span = ir.Span.unknown()
        ib = IRBuilder()
        with ib.function("kernel", type=ir.FunctionType.InCore) as f:
            metadata = f.param("metadata", ir.TensorType([1], DataType.INT32))
            source = f.param("source", ir.TensorType([2, 16], DataType.FP32))
            out = f.param("out", ir.TensorType([2, 2, 16], DataType.FP32), direction=ir.ParamDirection.Out)
            loaded = ib.let("loaded", tile_ops.load(metadata, [0], [1]))
            value = ib.let("value", tile_ops.read(loaded, [0]))
            n = ib.let("n", ir.cast(value, DataType.INDEX, span))
            data = ib.let("data", tile_ops.load(source, [0, 0], [2, 16], valid_shape=[n, 16]))
            dst = ib.let("dst", tensor_ops.view(out, [2, n, 16])) if dynamic_dst else out
            store = tile_ops.store(data, [0, 0, 0], dst)
            if assigned:
                ib.let("stored", store)
            else:
                ib.eval_stmt(store)
        before = ir.Program([f.get_result()], "dynamic_store_partition", span)
        after = passes.flatten_tile_nd_to_2d()(before)

        properties = passes.IRPropertySet()
        properties.insert(passes.IRProperty.SSAForm)
        properties.insert(passes.IRProperty.TileOps2D)
        passes.verify_properties(properties, after, "after_flatten")

        definitions = self._definitions(after)
        new_n = definitions["n"].var
        assert new_n is not n
        leading, rows, cols = _store_partition_window(after, "kernel")
        assert leading == 1 and rows is new_n and cols == 16
        if dynamic_dst:
            assert cast(ir.TensorType, definitions["dst"].var.type).shape[1] is new_n

    def test_gm_view_remaps_dynamic_shape(self):
        """A scalar load/read/cast changes identity before a root GM tensor.view."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                source: pl.Tensor[[64], pl.FP32],
                metadata: pl.Tensor[[1], pl.INT32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                loaded = pl.tile.load(metadata, [0], [1])
                value = pl.tile.read(loaded, [0])
                pitch = pl.cast(value, pl.INDEX)
                viewed = pl.tensor.view(source, [pitch, 4])
                first = pl.tile.load(viewed, [0, 0], [1, 4])
                second = pl.tile.load(viewed, [1, 0], [1, 4])
                return pl.assemble(destination, source, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                source: pl.Tensor[[64], pl.FP32],
                metadata: pl.Tensor[[1], pl.INT32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                loaded = pl.tile.load(metadata, [0], [1])
                value = pl.tile.read(loaded, [0])
                pitch = pl.cast(value, pl.INDEX)
                viewed = pl.tensor.view(source, [pitch, 4])
                first = pl.tile.load(viewed, [0, 0], [1, 4])
                second = pl.tile.load(viewed, [1, 0], [1, 4])
                return pl.assemble(destination, source, [0])

        After = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(After, Expected)
        definitions = self._definitions(After)
        self._assert_consumers_use_definition(definitions, "viewed")
        viewed = definitions["viewed"]
        assert cast(ir.TensorType, viewed.var.type).shape[0] is definitions["pitch"].var
        assert cast(ir.TensorType, viewed.value.type).shape[0] is definitions["pitch"].var

    @pytest.mark.parametrize("alias_op", ["tensor.view", "tensor.write"])
    @pytest.mark.parametrize("dynamic_field", ["shape", "stride", "valid_shape"])
    @pytest.mark.parametrize("distributed", [False, True])
    def test_call_remaps_type_only_tensor_metadata(
        self, dynamic_field: str, distributed: bool, alias_op: str
    ):
        """Static Call arguments do not imply that its cached result type is unchanged."""
        span = ir.Span.unknown()
        tensor_type = ir.DistributedTensorType if distributed else ir.TensorType
        memref = ir.MemRef("gm_storage", span)
        ib = IRBuilder()
        with ib.function("kernel", type=ir.FunctionType.InCore) as function:
            source = function.param("source", tensor_type([16, 4], DataType.FP32, memref))
            metadata = function.param("metadata", ir.TensorType([1], DataType.INT32))
            function.return_type(source.type)
            loaded = ib.let("loaded", tile_ops.load(metadata, [0], [1], span=span))
            value = ib.let("value", tile_ops.read(loaded, [0], span=span))
            pitch = ib.let("pitch", ir.cast(value, DataType.INDEX, span))
            shape = [
                pitch if dynamic_field == "shape" else ir.ConstInt(16, DataType.INDEX, span),
                ir.ConstInt(4, DataType.INDEX, span),
            ]
            stride = [1, pitch] if dynamic_field == "stride" else [1, 16]
            valid_shape = [pitch, 4] if dynamic_field == "valid_shape" else [16, 4]
            view_type = tensor_type(
                shape,
                DataType.FP32,
                memref,
                ir.TensorView(stride, ir.TensorLayout.DN, valid_shape, ir.PadValue.zero),
            )
            call = (
                tensor_ops.view(source, [16, 4], layout=ir.TensorLayout.DN, span=span)
                if alias_op == "tensor.view"
                else tensor_ops.write(source, [0, 0], ir.ConstFloat(1.0, DataType.FP32, span), span=span)
            )
            # Cached type metadata can be richer than the shape/layout operands;
            # construct it explicitly because the DSL re-deduces tensor.view.
            typed_call = ir.Call(
                call.op, list(call.args), call.kwargs, {"alias_marker": 3046}, view_type, span
            )
            viewed = ib.let("viewed", typed_call)
            ib.let("first", tile_ops.load(viewed, [0, 0], [1, 4], span=span))
            ib.let("second", tile_ops.load(viewed, [1, 0], [1, 4], span=span))
            ib.return_stmt(source)
        Before = ir.Program([function.get_result()], "type_only_gm_view", span)

        # Flattening rank <= 2 tiles changes SSA identities, not logical IR.
        After = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(After, Before)
        definitions = self._definitions(After)
        self._assert_consumers_use_definition(definitions, "viewed")
        viewed_stmt = definitions["viewed"]
        viewed_call = cast(ir.Call, viewed_stmt.value)
        for actual_type in (viewed_stmt.var.type, viewed_call.type):
            assert isinstance(actual_type, ir.DistributedTensorType) is distributed
            actual_type = cast(ir.TensorType, actual_type)
            assert actual_type.memref is memref
            assert actual_type.tensor_view is not None
            assert actual_type.tensor_view.layout == ir.TensorLayout.DN
            assert actual_type.tensor_view.pad == ir.PadValue.zero
            dimensions = (
                actual_type.shape
                if dynamic_field == "shape"
                else getattr(actual_type.tensor_view, dynamic_field)
            )
            assert dimensions[1 if dynamic_field == "stride" else 0] is definitions["pitch"].var
        assert viewed_call.attrs["alias_marker"] == 3046
        assert viewed_call.kwargs == call.kwargs
        assert viewed_call.args[0] is source
        assert _const_int_values(cast(ir.MakeTuple, viewed_call.args[1]).elements) == (
            [16, 4] if alias_op == "tensor.view" else [0, 0]
        )

    @pytest.mark.parametrize("remap_operand", [False, True])
    @pytest.mark.parametrize("tile_call", [False, True])
    def test_call_remaps_attrs(self, tile_call: bool, remap_operand: bool):
        """Attrs are live references, both with and without operand changes."""
        span = ir.Span.unknown()
        ib = IRBuilder()
        with ib.function("kernel", type=ir.FunctionType.InCore) as function:
            source = function.param("source", ir.TensorType([1, 4], DataType.FP32))
            local = function.param("local", ir.TileType([1, 4], DataType.FP32))
            metadata = function.param("metadata", ir.TensorType([1], DataType.INT32))
            function.return_type(source.type)
            loaded = ib.let("loaded", tile_ops.load(metadata, [0], [1], span=span))
            value = ib.let("value", tile_ops.read(loaded, [0], span=span))
            pitch = ib.let("pitch", ir.cast(value, DataType.INDEX, span))
            operand = local if tile_call else source
            if remap_operand:
                operand = ib.let(
                    "operand",
                    tile_ops.load(source, [0, 0], [1, 4])
                    if tile_call
                    else tensor_ops.view(source, [pitch, 4]),
                )
            call = tile_ops.read(operand, [0, 0]) if tile_call else tensor_ops.read(operand, [0, 0])
            tagged = ir.Call(call.op, list(call.args), call.kwargs, {"dependency": pitch}, call.type, span)
            ib.let("tagged", tagged)
            untouched = ib.let("untouched", call)
            ib.return_stmt(source)
        Before = ir.Program([function.get_result()], "call_attrs", span)

        After = passes.flatten_tile_nd_to_2d()(Before)
        definitions = self._definitions(After)
        remapped = cast(ir.Call, definitions["tagged"].value)
        assert definitions["pitch"].var is not pitch
        assert remapped.attrs["dependency"] is definitions["pitch"].var
        assert remapped.args[0] is (definitions["operand"].var if remap_operand else operand)
        ir.assert_structural_equal(remapped.type, call.type)
        if not remap_operand:
            assert remapped.type is call.type
            assert definitions["untouched"].var is untouched
            assert definitions["untouched"].value is call

    def test_tile_call_remaps_type_only_valid_shape(self):
        """A static physical Tile can carry a dynamic valid_shape only in its type."""
        span = ir.Span.unknown()
        memref = ir.MemRef("local_storage", span)
        ib = IRBuilder()
        with ib.function("kernel", type=ir.FunctionType.InCore) as function:
            source = function.param("source", ir.TensorType([1, 4], DataType.FP32))
            local = function.param("local", ir.TileType([1, 4], DataType.FP32))
            metadata = function.param("metadata", ir.TensorType([1], DataType.INT32))
            function.return_type(source.type)
            loaded = ib.let("loaded", tile_ops.load(metadata, [0], [1], span=span))
            pitch = ib.let("pitch", ir.cast(tile_ops.read(loaded, [0]), DataType.INDEX, span))
            result_type = ir.TileType(
                [1, 4], DataType.FP32, memref, ir.TileView(valid_shape=[1, pitch]), ir.MemorySpace.Vec
            )
            call = tile_ops.exp(local)
            result = ib.let("result", ir.Call(call.op, list(call.args), call.kwargs, result_type, span))
            ib.let("first", tile_ops.read(result, [0, 0]))
            ib.let("second", tile_ops.read(result, [0, 0]))
            ib.return_stmt(source)
        Before = ir.Program([function.get_result()], "tile_type_only", span)

        After = passes.flatten_tile_nd_to_2d()(Before)
        definitions = self._definitions(After)
        self._assert_consumers_use_definition(definitions, "result")
        for actual_type in (definitions["result"].var.type, definitions["result"].value.type):
            actual_type = cast(ir.TileType, actual_type)
            assert actual_type.memref is memref
            assert actual_type.memory_space == ir.MemorySpace.Vec
            assert _const_int_values(actual_type.shape) == [1, 4]
            assert actual_type.tile_view is not None
            assert actual_type.tile_view.valid_shape[1] is definitions["pitch"].var

    @pytest.mark.parametrize("change", ["attrs", "type", "operands"])
    @pytest.mark.parametrize("tensor_result", [False, True])
    def test_call_preserves_lhs_only_allocation(self, change: str, tensor_result: bool):
        """Rebuilding a definition must preserve allocation metadata absent from its RHS."""
        span = ir.Span.unknown()
        pinned = ir.MemRef("pinned_result", span)
        ib = IRBuilder()
        with ib.function("kernel", type=ir.FunctionType.InCore) as function:
            source = function.param("source", ir.TensorType([1, 4], DataType.FP32))
            local = function.param("local", ir.TileType([1, 4], DataType.FP32))
            metadata = function.param("metadata", ir.TensorType([1], DataType.INT32))
            function.return_type(source.type)
            loaded = ib.let("loaded", tile_ops.load(metadata, [0], [1], span=span))
            pitch = ib.let("pitch", ir.cast(tile_ops.read(loaded, [0]), DataType.INDEX, span))
            operand = source if tensor_result else local
            if change == "operands":
                operand = ib.let(
                    "operand",
                    tensor_ops.write(source, [0, 0], ir.cast(pitch, DataType.FP32, span))
                    if tensor_result
                    else tile_ops.load(source, [0, 0], [1, 4]),
                )
            valid_shape = [1, pitch] if change == "type" else [1, 4]
            if tensor_result:
                view = ir.TensorView([4, 1], ir.TensorLayout.ND, valid_shape)
                rhs_type = ir.TensorType([1, 4], DataType.FP32, tensor_view=view)
                lhs_type = ir.TensorType([1, 4], DataType.FP32, pinned, view)
                call = tensor_ops.write(operand, [0, 0], ir.ConstFloat(1.0, DataType.FP32, span))
            else:
                tile_view = ir.TileView(valid_shape=valid_shape)
                rhs_type = ir.TileType(
                    [1, 4], DataType.FP32, tile_view=tile_view, memory_space=ir.MemorySpace.Vec
                )
                lhs_type = ir.TileType([1, 4], DataType.FP32, pinned, tile_view, ir.MemorySpace.Vec)
                call = tile_ops.exp(operand)
            attrs = {"dependency": pitch} if change == "attrs" else {}
            tagged_call = ir.Call(call.op, list(call.args), call.kwargs, attrs, rhs_type, span)
            result = ir.Var("result", lhs_type, span)
            ib.assign(result, tagged_call)
            plain = ir.Var("plain", lhs_type, span)
            if change == "attrs":
                plain_call = ir.Call(call.op, list(call.args), call.kwargs, rhs_type, span)
                ib.assign(plain, plain_call)
            if not tensor_result:
                ib.let("first", tile_ops.read(result, [0, 0]))
                ib.let("second", tile_ops.read(result, [0, 0]))
            else:
                ib.let("first", tile_ops.load(result, [0, 0], [1, 4]))
                ib.let("second", tile_ops.load(result, [0, 0], [1, 4]))
            ib.return_stmt(source)
        Before = ir.Program([function.get_result()], "lhs_allocation", span)
        assert cast(ir.ShapedType, tagged_call.type).memref is None

        After = passes.flatten_tile_nd_to_2d()(Before)
        definitions = self._definitions(After)
        self._assert_consumers_use_definition(definitions, "result")
        rebuilt = definitions["result"]
        actual_type = cast(ir.ShapedType, rebuilt.var.type)
        assert rebuilt.var is not result
        assert actual_type.memref is pinned
        assert pinned.is_pinned_
        if change == "attrs":
            assert definitions["plain"].var is plain
            assert cast(ir.ShapedType, definitions["plain"].var.type).memref is pinned
        if not tensor_result:
            assert cast(ir.TileType, actual_type).memory_space == ir.MemorySpace.Vec
        remapped_call = cast(ir.Call, rebuilt.value)
        assert cast(ir.ShapedType, remapped_call.type).memref is None
        if not tensor_result:
            assert cast(ir.TileType, remapped_call.type).memory_space == ir.MemorySpace.Vec
        if change != "operands":
            assert remapped_call.args[0] is operand
        if change == "attrs":
            assert remapped_call.attrs["dependency"] is definitions["pitch"].var
        if change == "type":
            actual_view = (
                cast(ir.TensorType, actual_type).tensor_view
                if tensor_result
                else cast(ir.TileType, actual_type).tile_view
            )
            assert actual_view is not None
            assert actual_view.valid_shape[1] is definitions["pitch"].var

    @staticmethod
    def _make_slot_test_call(
        ib: IRBuilder, producer: str, source: ir.Var, nd_source: ir.Var, local: ir.Var
    ) -> ir.Call:
        if producer == "load":
            call = tile_ops.load(source, [0, 0], [1, 4], target_memory=ir.MemorySpace.Vec)
        elif producer == "nd_load":
            call = tile_ops.load(nd_source, [0, 0, 0], [2, 1, 4], target_memory=ir.MemorySpace.Vec)
        elif producer in ("create", "nd_create"):
            shape = [2, 1, 4] if producer == "nd_create" else [1, 4]
            call = tile_ops.create(shape, DataType.FP32, target_memory=ir.MemorySpace.Vec)
        elif producer in ("reshape", "nd_reshape"):
            call = tile_ops.reshape(local, [1, 1, 4] if producer == "nd_reshape" else [1, 4])
        elif producer == "nd_assemble":
            target = ib.let(
                "target",
                tile_ops.load(nd_source, [0, 0, 0], [2, 1, 4], target_memory=ir.MemorySpace.Vec),
            )
            part = ib.let(
                "part",
                tile_ops.load(nd_source, [0, 0, 0], [1, 1, 4], target_memory=ir.MemorySpace.Vec),
            )
            call = tile_ops.assemble(target, part, [0, 0, 0])
        elif producer == "nd_transpose":
            operand = ib.let("operand", tile_ops.load(nd_source, [0, 0, 0], [2, 1, 4]))
            call = tile_ops.transpose(operand, 1, 2)
        elif producer == "transpose":
            call = tile_ops.transpose(local, 0, 1)
        else:
            operand = (
                ib.let("operand", tile_ops.load(source, [0, 0], [1, 4])) if producer == "operand" else local
            )
            call = tile_ops.exp(operand)
        return call

    @pytest.mark.parametrize(
        "producer",
        [
            "load",
            "nd_load",
            "nd_create",
            "nd_full",
            "nd_reshape",
            "nd_assemble",
            "transpose",
            "nd_transpose",
            "store",
            "nd_store",
            "eval",
        ],
    )
    def test_specialized_call_preserves_and_remaps_attrs(self, producer: str):
        """Every replacement of an original operation retains its live attributes."""
        span = ir.Span.unknown()
        ib = IRBuilder()
        with ib.function("kernel", type=ir.FunctionType.InCore) as function:
            source = function.param("source", ir.TensorType([1, 4], DataType.FP32))
            nd_source = function.param("nd_source", ir.TensorType([2, 1, 4], DataType.FP32))
            local = function.param(
                "local", ir.TileType([1, 4], DataType.FP32, memory_space=ir.MemorySpace.Vec)
            )
            metadata = function.param("metadata", ir.TensorType([1], DataType.INT32))
            function.return_type(source.type)
            loaded = ib.let("loaded", tile_ops.load(metadata, [0], [1]))
            value = ib.let("value", tile_ops.read(loaded, [0]))
            pitch = ib.let("pitch", ir.cast(value, DataType.INDEX, span))
            if producer == "nd_full":
                call = tile_ops.full([2, 1, 4], DataType.FP32, 1.0)
            elif producer == "nd_transpose":
                operand = ib.let("operand", tile_ops.load(nd_source, [0, 0, 0], [2, 1, 4]))
                call = tile_ops.transpose(operand, 1, 2)
            elif producer in ("store", "nd_store"):
                operand = local
                if producer == "nd_store":
                    operand = ib.let("operand", tile_ops.load(nd_source, [0, 0, 0], [2, 1, 4]))
                call = tile_ops.store(
                    operand,
                    [0, 0, 0] if producer == "nd_store" else [0, 0],
                    nd_source if producer == "nd_store" else source,
                )
            else:
                call = self._make_slot_test_call(ib, producer, source, nd_source, local)
            attrs = {
                "dependency": pitch,
                "scalar_expression": ir.mod(pitch, ir.ConstInt(2, DataType.INDEX, span), span),
                "audit_marker": "preserved",
            }
            tagged = ir.Call(call.op, list(call.args), call.kwargs, attrs, call.type, span)
            if producer == "eval":
                ib.eval_stmt(tagged)
            else:
                ib.emit(
                    ir.attach_leading_comments(
                        ir.AssignStmt(ir.Var("tagged", tagged.type, span), tagged, span),
                        ["original assignment", "keep both lines in order"],
                    )
                )
            ib.return_stmt(source)
        Before = ir.Program([function.get_result()], "specialized_call_attrs", span)
        properties = passes.IRPropertySet()
        for prop in (
            passes.IRProperty.SSAForm,
            passes.IRProperty.IncoreTileOps,
            passes.IRProperty.NormalizedStmtStructure,
            passes.IRProperty.AssignTypeSymmetry,
        ):
            properties.insert(prop)
        passes.PropertyVerifierRegistry.verify_or_throw(properties, Before)

        After = passes.flatten_tile_nd_to_2d()(Before)
        passes.PropertyVerifierRegistry.verify_or_throw(properties, After)
        expected_comments = (
            [] if producer == "eval" else [["original assignment", "keep both lines in order"]]
        )
        self._assert_assignment_comments(Before, expected_comments)
        self._assert_assignment_comments(After, expected_comments)
        new_pitch = self._definitions(After)["pitch"].var
        assert new_pitch is not pitch
        replacements: list[ir.Call] = []

        class Collector(ir.IRVisitor):
            def visit_call(self, op: ir.Call) -> None:
                if op.op.name == tagged.op.name and op.args[0] is not metadata:
                    replacements.append(op)
                super().visit_call(op)

        function = After.get_function("kernel")
        assert function is not None
        Collector().visit_stmt(function.body)
        assert replacements
        for replacement in replacements:
            assert replacement.attrs["audit_marker"] == "preserved"
            assert replacement.attrs["dependency"] is new_pitch
            expression = replacement.attrs["scalar_expression"]
            assert isinstance(expression, ir.FloorMod)
            assert expression.left is new_pitch
            assert cast(ir.ConstInt, expression.right).value == 2

    @pytest.mark.parametrize("lowering", ["single", "batch", "acc", "fused", "noncontiguous_load"])
    def test_page_lowering_preserves_and_remaps_attrs(self, lowering: str):
        """Page operations inherit their own original attrs, not scratch-buffer attrs."""
        span = ir.Span.unknown()
        batch = 1 if lowering == "single" else 2
        ib = IRBuilder()
        with ib.function("kernel", type=ir.FunctionType.InCore) as function:
            lhs = function.param(
                "lhs",
                ir.TensorType([batch, 32 if lowering == "noncontiguous_load" else 16, 32], DataType.BF16),
            )
            rhs = function.param("rhs", ir.TensorType([batch, 32, 16], DataType.BF16))
            output = function.param("output", ir.TensorType([batch, 16, 16], DataType.FP32))
            metadata = function.param("metadata", ir.TensorType([1], DataType.INT32))
            function.return_type(output.type)
            loaded = ib.let("loaded", tile_ops.load(metadata, [0], [1]))
            value = ib.let("value", tile_ops.read(loaded, [0]))
            pitch = ib.let("pitch", ir.cast(value, DataType.INDEX, span))

            def tagged(call: ir.Call, marker: str) -> ir.Call:
                return ir.Call(
                    call.op,
                    list(call.args),
                    call.kwargs,
                    {"dependency": pitch, "audit_marker": marker},
                    call.type,
                    span,
                )

            left = ib.let(
                "left",
                tagged(
                    tile_ops.load(lhs, [0, 0, 0], [batch, 16, 32], target_memory=ir.MemorySpace.Mat), "load"
                ),
            )
            right = ib.let(
                "right", tile_ops.load(rhs, [0, 0, 0], [batch, 32, 16], target_memory=ir.MemorySpace.Mat)
            )
            if lowering == "acc":
                acc = ib.let(
                    "acc", tile_ops.create([batch, 16, 16], DataType.FP32, target_memory=ir.MemorySpace.Acc)
                )
                compute = tile_ops.batch_matmul_acc(acc, left, right)
            else:
                compute = tile_ops.batch_matmul(left, right)
            computation = tagged(compute, "compute")
            result = ir.Var("result", computation.type, span)
            ib.emit(ir.attach_leading_comments(ir.AssignStmt(result, computation, span), ["compute comment"]))
            if lowering in ("acc", "fused"):
                store = tagged(tile_ops.store(result, [0, 0, 0], output), "store")
                stored = ir.Var("stored", store.type, span)
                ib.emit(ir.attach_leading_comments(ir.AssignStmt(stored, store, span), ["store comment"]))
                ib.return_stmt(stored)
            else:
                ib.return_stmt(output)
        Before = ir.Program([function.get_result()], "page_attrs", span)
        After = passes.flatten_tile_nd_to_2d()(Before)
        expected_comments = [["compute comment"]]
        if lowering in ("acc", "fused"):
            expected_comments.append(["store comment"])
        self._assert_assignment_comments(Before, expected_comments)
        self._assert_assignment_comments(After, expected_comments)
        new_pitch = self._definitions(After)["pitch"].var
        observed: dict[str, list[ir.Call]] = {"load": [], "compute": []}
        if lowering in ("acc", "fused"):
            observed["store"] = []

        class Collector(ir.IRVisitor):
            def visit_call(self, op: ir.Call) -> None:
                marker = op.attrs.get("audit_marker")
                if marker in observed:
                    observed[marker].append(op)
                super().visit_call(op)

        function = After.get_function("kernel")
        assert function is not None
        Collector().visit_stmt(function.body)
        expected_ops = {
            "load": "tile.load",
            "compute": "tile.matmul_acc" if lowering == "acc" else "tile.matmul",
            "store": "tile.store",
        }
        for marker, calls in observed.items():
            assert calls, marker
            expected_count = 1 if marker == "load" and lowering != "noncontiguous_load" else batch
            assert len(calls) == expected_count
            for call in calls:
                assert call.op.name == expected_ops[marker]
                assert call.attrs["dependency"] is new_pitch

    @pytest.mark.parametrize(
        "case",
        [
            "matmul",
            "single_acc",
            "single_vec",
            "multi_vec",
            "multi_acc",
            "acc_chain",
            "cast",
            "bound_store",
            "load",
            "create",
            "full",
            "exp",
            "transpose_2d",
            "transpose_nd",
            "constant",
        ],
    )
    def test_owned_result_binding_reaches_actual_allocation(self, case: str):
        """Bindings belong on owning results, then propagate through InitMemRef aliases."""
        span = ir.Span.unknown()
        single = case in ("matmul", "single_acc", "single_vec", "bound_store", "transpose_2d", "constant")
        batch = 1 if single else 2
        shape = [16, 16] if case in ("matmul", "transpose_2d") else [batch, 16, 16]
        memory = (
            ir.MemorySpace.Acc
            if case in ("matmul", "single_acc", "multi_acc", "acc_chain", "bound_store", "constant")
            else ir.MemorySpace.Vec
        )
        dtype = DataType.FP16 if case == "cast" else DataType.FP32
        ib = IRBuilder()
        with ib.function("kernel", type=ir.FunctionType.InCore) as function:
            lhs = function.param("lhs", ir.TensorType(shape, DataType.BF16))
            rhs = function.param("rhs", ir.TensorType(shape, DataType.BF16))
            data = function.param("data", ir.TensorType(shape, DataType.FP32))
            output = function.param("output", ir.TensorType(shape, dtype))
            metadata = function.param("metadata", ir.TensorType([1], DataType.INT32))
            function.return_type(output.type)
            loaded = ib.let("loaded", tile_ops.load(metadata, [0], [1]))
            value = ib.let("value", tile_ops.read(loaded, [0]))
            pitch = ib.let("pitch", ir.cast(value, DataType.INDEX, span))
            slot = ib.let("slot", ir.mod(pitch, ir.ConstInt(2, DataType.INDEX, span), span))
            index = ir.ConstInt(0, DataType.INDEX, span) if case == "constant" else slot
            pool = ir.MemRef("pinned_result", span, slots=2)
            binding = ir.MemRef(pool.base_, 0, 0, span, is_pinned=True, slots=2, slot=index)
            offsets = [0] * len(shape)
            left = ib.let("left", tile_ops.load(lhs, offsets, shape, target_memory=ir.MemorySpace.Mat))
            right = ib.let("right", tile_ops.load(rhs, offsets, shape, target_memory=ir.MemorySpace.Mat))
            if case == "load":
                call = tile_ops.load(data, offsets, shape, target_memory=ir.MemorySpace.Vec)
            elif case == "create":
                call = tile_ops.create(shape, dtype, target_memory=memory)
            elif case == "full":
                call = tile_ops.full(shape, dtype, 1.0)
            elif case in ("exp", "transpose_2d", "transpose_nd"):
                local = ib.let("local", tile_ops.load(data, offsets, shape, target_memory=ir.MemorySpace.Vec))
                call = (
                    tile_ops.exp(local)
                    if case == "exp"
                    else tile_ops.transpose(local, len(shape) - 2, len(shape) - 1)
                )
            else:
                call = (
                    tile_ops.matmul(left, right) if case == "matmul" else tile_ops.batch_matmul(left, right)
                )
            native = cast(ir.TileType, call.type)
            view = native.tile_view if memory == ir.MemorySpace.Acc else ir.TileView(valid_shape=shape)
            rhs_type = ir.TileType(shape, dtype, tile_view=view, memory_space=memory)
            call = ir.Call(call.op, list(call.args), call.kwargs, call.attrs, rhs_type, span)
            product = ir.Var("product", ir.TileType(shape, dtype, binding, view, memory), span)
            ib.assign(product, call)
            result = product
            if case == "acc_chain":
                result = ib.let("accumulated", tile_ops.batch_matmul_acc(product, left, right))
            if case != "bound_store":
                ib.let("separator", ir.ConstInt(0, DataType.INDEX, span))
            stored = ib.let("stored", tile_ops.store(result, offsets, output))
            ib.return_stmt(stored)
        Before = ir.Program([function.get_result()], "owned_result_binding", span)
        After = passes.flatten_tile_nd_to_2d()(Before)
        owners: list[ir.AssignStmt] = []

        class Collector(ir.IRVisitor):
            def visit_assign_stmt(self, op: ir.AssignStmt) -> None:
                if isinstance(op.var.type, ir.TileType) and op.var.type.memref is not None:
                    if op.var.type.memref.is_pinned_:
                        owners.append(op)
                super().visit_assign_stmt(op)

        function = After.get_function("kernel")
        assert function is not None
        Collector().visit_stmt(function.body)
        assert len(owners) == 1
        owner = owners[0]
        owner_type = cast(ir.TileType, owner.var.type)
        assert owner_type.memory_space == memory
        assert owner_type.memref is not None
        assert owner_type.memref.base_ is binding.base_
        assert owner_type.memref.slot_count_ == 2
        assert owner_type.memref.slot_index_ is (
            index if case == "constant" else self._definitions(After)["slot"].var
        )
        assert owner.var.name_hint == "product"
        owner_call = cast(ir.Call, owner.value)
        expected_owner = (
            "tile.matmul"
            if case in ("matmul", "single_acc", "bound_store", "constant")
            else call.op.name
            if case in ("load", "full", "exp", "transpose_2d")
            else "tile.create"
        )
        assert owner_call.op.name == expected_owner
        if case in ("multi_acc", "acc_chain"):
            assert _const_int_values(owner_type.shape) == [16, 32]

        Initialized = passes.init_mem_ref()(passes.infer_tile_memory_space()(After))
        initialized_owners: list[ir.AssignStmt] = []

        class OwnerCollector(ir.IRVisitor):
            def visit_assign_stmt(self, op: ir.AssignStmt) -> None:
                if (
                    op.var.name_hint == "product"
                    and isinstance(op.value, ir.Call)
                    and op.value.op.name == expected_owner
                ):
                    initialized_owners.append(op)
                super().visit_assign_stmt(op)

        function = Initialized.get_function("kernel")
        assert function is not None
        OwnerCollector().visit_stmt(function.body)
        assert len(initialized_owners) == 1
        resolved_type = cast(ir.TileType, initialized_owners[0].var.type)
        resolved = resolved_type.memref
        assert resolved is not None
        assert resolved_type.memory_space == memory
        assert resolved.base_.name_hint == "pinned_result"
        assert resolved.slot_count_ == 2
        if case != "constant":
            assert resolved.slot_index_ is self._definitions(Initialized)["slot"].var
        definitions = self._definitions(Initialized)
        final = definitions["product"].var
        assert cast(ir.TileType, final.type).memref is resolved

    @pytest.mark.parametrize("dependency", ["product", "product_list", "operand_alias", "later_use"])
    def test_fusion_requires_exclusive_argument_use(self, dependency: str):
        """A full result or a peeled operand named outside its argument must remain defined."""
        span = ir.Span.unknown()
        ib = IRBuilder()
        with ib.function("kernel", type=ir.FunctionType.InCore) as function:
            lhs = function.param("lhs", ir.TensorType([2, 16, 16], DataType.BF16))
            rhs = function.param("rhs", ir.TensorType([2, 16, 16], DataType.BF16))
            output = function.param("output", ir.TensorType([2, 16, 16], DataType.FP32))
            function.return_type(output.type)
            left = ib.let(
                "left", tile_ops.load(lhs, [0, 0, 0], [2, 16, 16], target_memory=ir.MemorySpace.Mat)
            )
            right = ib.let(
                "right", tile_ops.load(rhs, [0, 0, 0], [2, 16, 16], target_memory=ir.MemorySpace.Mat)
            )
            if dependency == "operand_alias":
                left = ib.let("left_alias", tile_ops.reshape(left, [2, 16, 16]))
            product = ib.let("product", tile_ops.batch_matmul(left, right))
            store = tile_ops.store(product, [0, 0, 0], output)
            attrs = (
                {"dump_vars": [product]}
                if dependency == "product_list"
                else {"dependency": left if dependency == "operand_alias" else product}
            )
            if dependency == "later_use":
                attrs = {}
            tagged = ir.Call(store.op, list(store.args), store.kwargs, attrs, store.type, span)
            stored = ib.let("stored", tagged)
            if dependency == "later_use":
                ib.let("later", tile_ops.exp(product))
            ib.return_stmt(stored)
        Before = ir.Program([function.get_result()], "exclusive_fusion_use", span)
        After = passes.flatten_tile_nd_to_2d()(Before)
        definitions = self._definitions(After)
        stores: list[ir.Call] = []

        class Collector(ir.IRVisitor):
            def visit_call(self, op: ir.Call) -> None:
                if op.op.name == _OP_TILE_STORE:
                    stores.append(op)
                super().visit_call(op)

        function = After.get_function("kernel")
        assert function is not None
        Collector().visit_stmt(function.body)
        assert len(stores) == (2 if dependency == "operand_alias" else 1)
        if dependency == "operand_alias":
            assert all(store.attrs["dependency"] is definitions["left_alias"].var for store in stores)
        elif dependency == "product_list":
            assert stores[0].attrs["dump_vars"][0] is definitions["product"].var
        elif dependency == "product":
            assert stores[0].attrs["dependency"] is definitions["product"].var
        else:
            assert cast(ir.Call, definitions["later"].value).args[0] is definitions["product"].var
        Initialized = passes.init_mem_ref()(passes.infer_tile_memory_space()(After))
        assert "__FREE_VAR" not in str(Initialized)

    @pytest.mark.parametrize(
        "producer,lhs_only,slot_kind",
        [
            # Exercise all slot forms and both binding locations once on the
            # generic path; specialized paths reuse the same type remapper.
            ("plain", True, "constant"),
            ("plain", True, "variable"),
            ("plain", True, "expression"),
            ("plain", False, "constant"),
            ("plain", False, "variable"),
            ("plain", False, "expression"),
            # Different reasons to rebuild a generic Call or an alias definition.
            ("attrs", True, "variable"),
            ("type", True, "variable"),
            ("operand", True, "variable"),
            ("alias", True, "variable"),
            ("alias", False, "variable"),
            # Each specialized path must carry and remap an LHS-only binding.
            ("load", True, "variable"),
            ("nd_load", True, "variable"),
            ("create", True, "variable"),
            ("nd_create", True, "variable"),
            ("reshape", True, "variable"),
            ("nd_reshape", True, "variable"),
            ("nd_assemble", True, "variable"),
            ("transpose", True, "variable"),
            # Transpose used to drop even a constant binding during rebuilding.
            ("transpose", True, "constant"),
            # ND transpose allocates and assembles a separate output buffer.
            ("nd_transpose", True, "constant"),
            ("nd_transpose", True, "variable"),
        ],
    )
    def test_pinned_slot_follows_definition_remapping(self, producer: str, lhs_only: bool, slot_kind: str):
        """A runtime slot is a live reference even when the entire RHS is unchanged."""
        span = ir.Span.unknown()
        ib = IRBuilder()
        with ib.function("kernel", type=ir.FunctionType.InCore) as function:
            source = function.param("source", ir.TensorType([1, 4], DataType.FP32))
            nd_source = function.param("nd_source", ir.TensorType([2, 1, 4], DataType.FP32))
            local = (
                function.param("local", ir.TileType([1, 4], DataType.FP32, memory_space=ir.MemorySpace.Vec))
                if producer != "nd_transpose"
                else None
            )
            metadata = function.param("metadata", ir.TensorType([1], DataType.INT32))
            function.return_type(source.type)
            if local is None:
                local = ib.let(
                    "local", tile_ops.load(source, [0, 0], [1, 4], target_memory=ir.MemorySpace.Vec)
                )
            loaded = ib.let("loaded", tile_ops.load(metadata, [0], [1]))
            value = ib.let("value", tile_ops.read(loaded, [0]))
            pitch = ib.let("pitch", ir.cast(value, DataType.INDEX, span))
            slot = ib.let("slot", ir.mod(pitch, ir.ConstInt(2, DataType.INDEX, span), span))
            index: ir.Expr
            if slot_kind == "variable":
                index = slot
            elif slot_kind == "expression":
                index = ir.mod(pitch, ir.ConstInt(2, DataType.INDEX, span), span)
            else:
                index = ir.ConstInt(0, DataType.INDEX, span)
            pool = ir.MemRef("pinned_slots", span, slots=2)
            pinned = ir.MemRef(pool.base_, 0, 0, span, is_pinned=True, slots=2, slot=index)
            rhs: ir.Expr
            if producer == "alias":
                if not lhs_only:
                    bound_type = ir.TileType([1, 4], DataType.FP32, pinned, memory_space=ir.MemorySpace.Vec)
                    base_call = tile_ops.exp(local)
                    bound = ir.Var("bound", bound_type, span)
                    ib.assign(
                        bound, ir.Call(base_call.op, list(base_call.args), base_call.kwargs, bound_type, span)
                    )
                    rhs = bound
                else:
                    rhs = local
            else:
                call = self._make_slot_test_call(ib, producer, source, nd_source, local)
                base_type = cast(ir.TileType, call.type)
                view = ir.TileView(valid_shape=[1, pitch]) if producer == "type" else base_type.tile_view
                rhs_type = ir.TileType(
                    list(base_type.shape),
                    DataType.FP32,
                    None if lhs_only else pinned,
                    view,
                    ir.MemorySpace.Vec,
                )
                attrs = {"dependency": pitch} if producer == "attrs" else {}
                rhs = ir.Call(call.op, list(call.args), call.kwargs, attrs, rhs_type, span)
            rhs_tile = cast(ir.TileType, rhs.type)
            lhs_type = ir.TileType(
                list(rhs_tile.shape), DataType.FP32, pinned, rhs_tile.tile_view, ir.MemorySpace.Vec
            )
            result = ir.Var("result", lhs_type, span)
            ib.emit(ir.attach_leading_comments(ir.AssignStmt(result, rhs, span), ["result binding comment"]))
            ib.let("first", tile_ops.exp(result))
            ib.let("second", tile_ops.exp(result))
            ib.return_stmt(source)
        Before = ir.Program([function.get_result()], "pinned_slot_remapping", span)
        properties = passes.IRPropertySet()
        for prop in (
            passes.IRProperty.SSAForm,
            passes.IRProperty.IncoreTileOps,
            passes.IRProperty.NormalizedStmtStructure,
            passes.IRProperty.AssignTypeSymmetry,
        ):
            properties.insert(prop)
        passes.PropertyVerifierRegistry.verify_or_throw(properties, Before)

        After = passes.flatten_tile_nd_to_2d()(Before)
        passes.PropertyVerifierRegistry.verify_or_throw(properties, After)
        self._assert_assignment_comments(Before, [["result binding comment"]])
        self._assert_assignment_comments(After, [["result binding comment"]])
        definitions = self._definitions(After)
        self._assert_consumers_use_definition(definitions, "result")
        actual = (
            self._assert_nd_transpose_storage(After)
            if producer == "nd_transpose"
            else cast(ir.TileType, definitions["result"].var.type).memref
        )
        assert actual is not None
        assert actual.base_ is pinned.base_
        assert actual.byte_offset_ is pinned.byte_offset_
        assert actual.size_ == pinned.size_
        assert actual.is_pinned_ and actual.slot_count_ == 2
        if slot_kind == "variable":
            assert actual.slot_index_ is definitions["slot"].var
            assert actual.slot_index_ is not slot
        elif slot_kind == "expression":
            assert isinstance(actual.slot_index_, ir.FloorMod)
            assert actual.slot_index_.left is definitions["pitch"].var
            assert cast(ir.ConstInt, actual.slot_index_.right).value == 2
        else:
            assert actual is pinned
        assert "__FREE_VAR" not in str(After)

    @pytest.mark.parametrize("dynamic_slot", [False, True])
    @pytest.mark.parametrize("distributed", [False, True])
    def test_gm_lhs_slot_only_change_remaps_definition(self, distributed: bool, dynamic_slot: bool):
        """Allocation remapping preserves GM type kind even with an unchanged RHS."""
        span = ir.Span.unknown()
        tensor_type = ir.DistributedTensorType if distributed else ir.TensorType
        ib = IRBuilder()
        with ib.function("kernel", type=ir.FunctionType.InCore) as function:
            source = function.param("source", tensor_type([1, 4], DataType.FP32))
            metadata = function.param("metadata", ir.TensorType([1], DataType.INT32))
            function.return_type(source.type)
            loaded = ib.let("loaded", tile_ops.load(metadata, [0], [1]))
            value = ib.let("value", tile_ops.read(loaded, [0]))
            pitch = ib.let("pitch", ir.cast(value, DataType.INDEX, span))
            slot = ib.let("slot", ir.mod(pitch, ir.ConstInt(2, DataType.INDEX, span), span))
            index = slot if dynamic_slot else ir.ConstInt(0, DataType.INDEX, span)
            pool = ir.MemRef("gm_slots", span, slots=2)
            pinned = ir.MemRef(pool.base_, 0, 0, span, is_pinned=True, slots=2, slot=index)
            call = tensor_ops.write(source, [0, 0], ir.ConstFloat(1.0, DataType.FP32, span))
            result = ir.Var("result", tensor_type([1, 4], DataType.FP32, pinned), span)
            ib.assign(result, call)
            ib.let("first", tile_ops.load(result, [0, 0], [1, 4]))
            ib.let("second", tile_ops.load(result, [0, 0], [1, 4]))
            ib.return_stmt(source)
        Before = ir.Program([function.get_result()], "gm_slot_remapping", span)

        # Tensor slot annotations are not accepted by the text parser yet.
        # Keep native property verification and test the rewrite independently.
        properties = passes.IRPropertySet()
        for prop in (
            passes.IRProperty.SSAForm,
            passes.IRProperty.IncoreTileOps,
            passes.IRProperty.NormalizedStmtStructure,
            passes.IRProperty.AssignTypeSymmetry,
        ):
            properties.insert(prop)
        passes.PropertyVerifierRegistry.verify_or_throw(properties, Before)
        with passes.PassContext(
            [passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)],
            passes.VerificationLevel.BASIC,
        ):
            After = passes.flatten_tile_nd_to_2d()(Before)
        passes.PropertyVerifierRegistry.verify_or_throw(properties, After)
        definitions = self._definitions(After)
        self._assert_consumers_use_definition(definitions, "result")
        actual_type = cast(ir.TensorType, definitions["result"].var.type)
        assert isinstance(actual_type, ir.DistributedTensorType) is distributed
        assert definitions["result"].value is call
        assert actual_type.memref is not None
        assert actual_type.memref.base_ is pinned.base_
        if dynamic_slot:
            assert actual_type.memref.slot_index_ is definitions["slot"].var
        else:
            assert definitions["result"].var is result
            assert actual_type.memref is pinned

    def test_re_deduced_view_preserves_call_memory_space(self):
        """An unplaced input cannot supply the output's explicitly annotated space."""
        span = ir.Span.unknown()
        pinned = ir.MemRef("pinned_view", span)
        ib = IRBuilder()
        with ib.function("kernel", type=ir.FunctionType.InCore) as function:
            source = function.param("source", ir.TensorType([1, 4], DataType.FP32))
            local = function.param("local", ir.TileType([1, 4], DataType.FP32))
            metadata = function.param("metadata", ir.TensorType([1], DataType.INT32))
            function.return_type(source.type)
            loaded = ib.let("loaded", tile_ops.load(metadata, [0], [1]))
            pitch = ib.let("pitch", ir.cast(tile_ops.read(loaded, [0]), DataType.INDEX, span))
            call = tile_ops.reshape(local, [1, pitch])
            # TileType accepts either all integer extents or all IR expressions.
            shape = [ir.ConstInt(1, DataType.INDEX, span), pitch]
            rhs_type = ir.TileType(shape, DataType.FP32, memory_space=ir.MemorySpace.Vec)
            typed_call = ir.Call(call.op, list(call.args), call.kwargs, rhs_type, span)
            result = ir.Var(
                "result",
                ir.TileType(shape, DataType.FP32, pinned, memory_space=ir.MemorySpace.Vec),
                span,
            )
            ib.assign(result, typed_call)
            ib.let("first", tile_ops.read(result, [0, 0]))
            ib.let("second", tile_ops.read(result, [0, 0]))
            ib.return_stmt(source)
        Before = ir.Program([function.get_result()], "carried_memory_space", span)

        with passes.PassContext(
            [passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)],
            passes.VerificationLevel.ROUNDTRIP,
        ):
            After = passes.flatten_tile_nd_to_2d()(Before)
        definitions = self._definitions(After)
        self._assert_consumers_use_definition(definitions, "result")
        result_stmt = definitions["result"]
        rhs = cast(ir.Call, result_stmt.value)
        assert cast(ir.TileType, rhs.type).memory_space == ir.MemorySpace.Vec
        assert cast(ir.TileType, result_stmt.var.type).memory_space == ir.MemorySpace.Vec
        assert cast(ir.TileType, result_stmt.var.type).memref is pinned
        assert cast(ir.TileType, rhs.type).memref is None
        assert cast(ir.TileType, rhs.type).shape[1] is definitions["pitch"].var

    def test_non_call_assignment_preserves_lhs_only_allocation(self):
        """The expression-assignment path must retain the same LHS allocation contract."""
        span = ir.Span.unknown()
        pinned = ir.MemRef("pinned_alias", span)
        ib = IRBuilder()
        with ib.function("kernel", type=ir.FunctionType.InCore) as function:
            source = function.param("source", ir.TensorType([1, 4], DataType.FP32))
            function.return_type(source.type)
            loaded = ib.let("loaded", tile_ops.load(source, [0, 0], [1, 4], target_memory=ir.MemorySpace.Vec))
            loaded_type = cast(ir.TileType, loaded.type)
            result = ir.Var(
                "result",
                ir.TileType([1, 4], DataType.FP32, pinned, loaded_type.tile_view, loaded_type.memory_space),
                span,
            )
            ib.assign(result, loaded)
            ib.let("first", tile_ops.read(result, [0, 0]))
            ib.let("second", tile_ops.read(result, [0, 0]))
            ib.return_stmt(source)
        Before = ir.Program([function.get_result()], "lhs_alias_allocation", span)

        After = passes.flatten_tile_nd_to_2d()(Before)
        definitions = self._definitions(After)
        self._assert_consumers_use_definition(definitions, "result")
        assert definitions["result"].value is definitions["loaded"].var
        assert cast(ir.TileType, definitions["result"].var.type).memref is pinned

    def test_dynamic_view_write_chain_remaps_definitions(self):
        """GM tensor.write remains in the real pipeline and inherits the view type."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                source: pl.Tensor[[4, 512], pl.FP32],
                metadata: pl.Tensor[[1], pl.INT32],
                destination: pl.Out[pl.Tensor[[4, 512], pl.FP32]],
            ) -> pl.Tensor[[4, 512], pl.FP32]:
                loaded = pl.tile.load(metadata, [0], [1])
                pitch = pl.cast(pl.tile.read(loaded, [0]), pl.INDEX)
                viewed = pl.tensor.view(source, [2, pitch])
                updated: pl.Tensor[[2, pitch], pl.FP32] = pl.tensor.write(
                    viewed, [0, 0], pl.const(1.0, pl.FP32)
                )
                first = pl.tile.load(updated, [0, 0], [2, 512])
                second = pl.tile.load(updated, [0, 0], [2, 512])
                return pl.assemble(destination, source, [0, 0])

        After = passes.flatten_tile_nd_to_2d()(Before)
        definitions = self._definitions(After)
        self._assert_consumers_use_definition(definitions, "updated")
        updated = definitions["updated"]
        assert cast(ir.Call, updated.value).args[0] is definitions["viewed"].var
        for actual_type in (updated.var.type, updated.value.type):
            assert cast(ir.TensorType, actual_type).shape[1] is definitions["pitch"].var

    def test_tile_reshape_remaps_dynamic_target(self):
        """Tile re-deduction must keep using the requested dynamic target shape."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                source: pl.Tensor[[4, 512], pl.FP32],
                metadata: pl.Tensor[[1], pl.INT32],
                destination: pl.Out[pl.Tensor[[4, 512], pl.FP32]],
            ) -> pl.Tensor[[4, 512], pl.FP32]:
                data = pl.tile.load(source, [0, 0], [4, 512])
                loaded = pl.tile.load(metadata, [0], [1])
                pitch = pl.cast(pl.tile.read(loaded, [0]), pl.INDEX)
                reshaped = pl.tile.reshape(data, [2, pitch])
                first = pl.tile.read(reshaped, [0, 0])
                second = pl.tile.read(reshaped, [0, 0])
                return pl.assemble(destination, source, [0, 0])

        After = passes.flatten_tile_nd_to_2d()(Before)
        definitions = self._definitions(After)
        self._assert_consumers_use_definition(definitions, "reshaped")
        reshaped = definitions["reshaped"]
        for actual_type in (reshaped.var.type, reshaped.value.type):
            assert cast(ir.TileType, actual_type).shape[1] is definitions["pitch"].var

    def test_gm_slice_view_chain_in_if_remaps_definitions(self):
        """Nested aliases inherit the enclosing scalar mapping and retain each binding."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                source: pl.Tensor[[16, 4], pl.FP32],
                metadata: pl.Tensor[[1], pl.INT32],
                destination: pl.Out[pl.Tensor[[16, 4], pl.FP32]],
            ) -> pl.Tensor[[16, 4], pl.FP32]:
                loaded = pl.tile.load(metadata, [0], [1])
                value = pl.tile.read(loaded, [0])
                pitch = pl.cast(value, pl.INDEX)
                if pitch > 0:
                    sliced = pl.tensor.slice(source, [pitch, 4], [0, 0])
                    viewed = pl.tensor.view(sliced, layout=pl.TensorLayout.DN)
                    first = pl.tile.load(viewed, [0, 0], [1, 1])
                    second = pl.tile.load(viewed, [1, 0], [1, 1])
                return pl.assemble(destination, source, [0, 0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                source: pl.Tensor[[16, 4], pl.FP32],
                metadata: pl.Tensor[[1], pl.INT32],
                destination: pl.Out[pl.Tensor[[16, 4], pl.FP32]],
            ) -> pl.Tensor[[16, 4], pl.FP32]:
                loaded = pl.tile.load(metadata, [0], [1])
                value = pl.tile.read(loaded, [0])
                pitch = pl.cast(value, pl.INDEX)
                if pitch > 0:
                    sliced = pl.tensor.slice(source, [pitch, 4], [0, 0])
                    viewed = pl.tensor.view(sliced, layout=pl.TensorLayout.DN)
                    first = pl.tile.load(viewed, [0, 0], [1, 1])
                    second = pl.tile.load(viewed, [1, 0], [1, 1])
                return pl.assemble(destination, source, [0, 0])

        # The normal pipeline lowers tensor.slice before this pass. Keep it as
        # a GM descriptor here to isolate alias rewriting from IncoreTileOps,
        # then explicitly check that the rewrite still preserves SSA.
        with passes.PassContext([], passes.VerificationLevel.NONE):
            After = passes.flatten_tile_nd_to_2d()(Before)
        properties = passes.IRPropertySet()
        properties.insert(passes.IRProperty.SSAForm)
        passes.PropertyVerifierRegistry.verify_or_throw(properties, After)
        ir.assert_structural_equal(After, Expected)
        definitions = self._definitions(After)
        self._assert_consumers_use_definition(definitions, "viewed")
        assert cast(ir.Call, definitions["viewed"].value).args[0] is definitions["sliced"].var
        assert cast(ir.TensorType, definitions["sliced"].var.type).shape[0] is definitions["pitch"].var
        assert cast(ir.TensorType, definitions["viewed"].var.type).shape[1] is definitions["pitch"].var

    def test_gm_view_slice_chain_in_for_remaps_definitions(self):
        """A loop-local scalar and view mapping must be available to subsequent aliases."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                source: pl.Tensor[[64], pl.FP32],
                metadata: pl.Tensor[[2], pl.INT32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                for i in pl.range(2):
                    loaded = pl.tile.load(metadata, [i], [1])
                    value = pl.tile.read(loaded, [0])
                    pitch = pl.cast(value, pl.INDEX)
                    viewed = pl.tensor.view(source, [pitch, 4])
                    sliced = pl.tensor.slice(viewed, [1, 4], [0, 0])
                    first = pl.tile.load(sliced, [0, 0], [1, 4])
                    second = pl.tile.load(sliced, [0, 0], [1, 4])
                return pl.assemble(destination, source, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                source: pl.Tensor[[64], pl.FP32],
                metadata: pl.Tensor[[2], pl.INT32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                for i in pl.range(2):
                    loaded = pl.tile.load(metadata, [i], [1])
                    value = pl.tile.read(loaded, [0])
                    pitch = pl.cast(value, pl.INDEX)
                    viewed = pl.tensor.view(source, [pitch, 4])
                    sliced = pl.tensor.slice(viewed, [1, 4], [0, 0])
                    first = pl.tile.load(sliced, [0, 0], [1, 4])
                    second = pl.tile.load(sliced, [0, 0], [1, 4])
                return pl.assemble(destination, source, [0])

        # The normal pipeline lowers tensor.slice before this pass. Keep it as
        # a GM descriptor here to isolate alias rewriting from IncoreTileOps,
        # then explicitly check that the rewrite still preserves SSA.
        with passes.PassContext([], passes.VerificationLevel.NONE):
            After = passes.flatten_tile_nd_to_2d()(Before)
        properties = passes.IRPropertySet()
        properties.insert(passes.IRProperty.SSAForm)
        passes.PropertyVerifierRegistry.verify_or_throw(properties, After)
        ir.assert_structural_equal(After, Expected)
        definitions = self._definitions(After)
        self._assert_consumers_use_definition(definitions, "sliced")
        assert cast(ir.Call, definitions["sliced"].value).args[0] is definitions["viewed"].var
        assert cast(ir.TensorType, definitions["viewed"].var.type).shape[0] is definitions["pitch"].var


# ----------------------------------------------------------------------------
# Rank-raising tile.reshape / tile.reinterpret_view: the shape operand is the
# only place a >2D tile can be introduced independently of any operand's type
# ----------------------------------------------------------------------------


class TestFlattenTileNdTo2DRankRaisingViews:
    """A `pl.reshape` / `pl.reinterpret_view` onto a >2D shape collapses to 2D.

    Every other tile op derives its result rank from an operand, so the pass's
    generic substitute-and-re-deduce path lowers it for free. These two read the
    rank off a literal shape tuple that no substitution touches, so the pass has
    to rewrite the tuple itself. Left alone, the >2D result reached PTO codegen,
    where ``ExtractTileTypeInfo`` types a ``tile_buf`` from ``shape_[0]`` and
    ``shape_[1]`` only: a ``[2, 8, 128]`` tile was emitted as ``rows=2, cols=8``
    -- 16 elements instead of 2048 -- and ptoas rejected the ``pto.treshape``
    that carried it for a total-byte-size mismatch.

    The collapse is the pass's own ``[product(leading), last]`` rule, which is
    exactly semantics-preserving for a reshape: a tile is one contiguous
    row-major run, so ``[2, 8, 128]`` and ``[16, 128]`` name the same elements
    in the same order.
    """

    @pytest.mark.parametrize(
        ("nd_shape", "flat_shape"),
        [
            ([2, 8, 128], [16, 128]),
            ([16, 1, 128], [16, 128]),
            ([4, 4, 128], [16, 128]),
            # A genuine 2D shape change, not an identity: [16, 128] -> [128, 16].
            ([16, 8, 16], [128, 16]),
            ([2, 2, 4, 128], [16, 128]),
        ],
    )
    def test_rank_raising_reshape_collapses_to_2d(self, nd_shape, flat_shape):
        """`pl.reshape` onto a >2D shape becomes the merged 2D reshape."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.FP32],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                t = pl.load(x, [0, 0], [16, 128])
                r = pl.tile.reshape(t, nd_shape)
                s = pl.tile.mul(r, 2.0)
                b = pl.tile.reshape(s, [16, 128])
                out_0 = pl.store(b, [0, 0], out_0)
                return out_0

            @pl.function
            def main(self, x: pl.Tensor[[16, 128], pl.FP32]):
                out_0 = pl.create_tensor([16, 128], dtype=pl.FP32)
                _result = self.main_incore_0(x, out_0)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.FP32],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                t = pl.tile.load(x, [0, 0], [16, 128], [16, 128])
                r = pl.tile.reshape(t, flat_shape)
                s = pl.tile.muls(r, 2.0)
                b = pl.tile.reshape(s, [16, 128])
                out_0_1 = pl.tile.store(b, [0, 0], out_0)
                return out_0_1

            @pl.function
            def main(self, x: pl.Tensor[[16, 128], pl.FP32]):
                out_0 = pl.create_tensor([16, 128], dtype=pl.FP32)
                _result = self.main_incore_0(x, out_0)

        After = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_rank_raising_reshape_leaves_no_nd_tile_for_the_verifier(self):
        """The `TileOps2D` postcondition holds after the pass, not just by exemption."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.FP32],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                t = pl.load(x, [0, 0], [16, 128])
                r = pl.tile.reshape(t, [2, 8, 128])
                s = pl.tile.mul(r, 2.0)
                b = pl.tile.reshape(s, [16, 128])
                out_0 = pl.store(b, [0, 0], out_0)
                return out_0

            @pl.function
            def main(self, x: pl.Tensor[[16, 128], pl.FP32]):
                out_0 = pl.create_tensor([16, 128], dtype=pl.FP32)
                _result = self.main_incore_0(x, out_0)

        # The unflattened input violates the property the pass promises...
        props = passes.IRPropertySet()
        props.insert(passes.IRProperty.TileOps2D)
        with pytest.raises(pypto.Error, match="TileOps2D"):
            passes.verify_properties(props, Before, "before_flatten")

        # ...and satisfies it afterwards.
        After = passes.flatten_tile_nd_to_2d()(Before)
        passes.verify_properties(props, After, "after_flatten")

    def test_rank_raising_reinterpret_view_collapses_to_2d(self):
        """`tile.reinterpret_view(..., shape=[4, 1, 16])` becomes `[4, 16]`."""
        span = ir.Span.unknown()
        source = ir.Var("source", ir.TileType([4, 8], DataType.FP32), span)
        view_call = tile_ops.reinterpret_view(source, DataType.INT16, shape=[4, 1, 16], span=span)
        view = ir.Var("view", view_call.type, span)
        body = ir.SeqStmts(
            [ir.AssignStmt(view, view_call, span), ir.ReturnStmt([view], span)],
            span,
        )
        func = ir.Function(
            "rank_raising_view",
            [(source, ir.ParamDirection.In)],
            [view_call.type],
            body,
            span,
            ir.FunctionType.InCore,
        )
        program = ir.Program([func], "rank_raising_view", span)

        after = passes.flatten_tile_nd_to_2d()(program)
        after_func = after.get_function("rank_raising_view")
        assert after_func is not None
        views = [
            c for c in _tile_calls(after_func.body) if c.op.name == ir.get_op("tile.reinterpret_view").name
        ]
        assert len(views) == 1
        assert _const_int_values(cast(ir.TileType, views[0].type).shape) == [4, 16]

        props = passes.IRPropertySet()
        props.insert(passes.IRProperty.TileOps2D)
        passes.verify_properties(props, after, "after_flatten")


# ----------------------------------------------------------------------------
# User-introduced rank-raising tile.reshape feeding tile.store (#1400)
# ----------------------------------------------------------------------------


class TestFlattenTileNdTo2DReshapedStore:
    """`pl.reshape(tile_2d, [..., 1, ...])` feeding `pl.assemble` into an N-D view.

    The user writes a 2D tile, then explicitly raises its rank via
    `pl.reshape` to match the N-D target tensor view's offsets (typical
    ``pl.assemble(out_3d, tile_3d, [0, s, 0])`` MTP/scatter pattern). The
    flatten pass must normalize the rank>2 tile back to 2D before the
    `tile.store`, while preserving the N-rank shape as the `shapes`
    partition operand for codegen.
    """

    def test_bare_store_preserves_middle_singleton(self):
        """A bare store needs the original reshape dimensions even after the tile becomes 2D."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def write(self, x: pl.Tensor[[2, 16], pl.FP32], out: pl.Out[pl.Tensor[[2, 2, 16], pl.FP32]]):
                data = pl.tile.load(x, [0, 0], [2, 16])
                line = pl.tile.reshape(data, [2, 1, 16])
                pl.tile.store(line, [0, 1, 0], out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def write(self, x: pl.Tensor[[2, 16], pl.FP32], out: pl.Out[pl.Tensor[[2, 2, 16], pl.FP32]]):
                data = pl.tile.load(x, [0, 0], [2, 16])
                line = pl.tile.reshape(data, [2, 16])
                pl.tile.store(line, [0, 1, 0], out, [2, 1, 16])

        ir.assert_structural_equal(passes.flatten_tile_nd_to_2d()(Before), Expected)

    def test_bare_store_of_unchanged_2d_tile(self):
        """Without a reshape, the two contiguous rows fill the second destination axis."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def write(self, x: pl.Tensor[[2, 16], pl.FP32], out: pl.Out[pl.Tensor[[2, 2, 16], pl.FP32]]):
                data = pl.tile.load(x, [0, 0], [2, 16])
                pl.tile.store(data, [0, 0, 0], out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def write(self, x: pl.Tensor[[2, 16], pl.FP32], out: pl.Out[pl.Tensor[[2, 2, 16], pl.FP32]]):
                data = pl.tile.load(x, [0, 0], [2, 16])
                pl.tile.store(data, [0, 0, 0], out, [1, 2, 16])

        ir.assert_structural_equal(passes.flatten_tile_nd_to_2d()(Before), Expected)

    @pytest.mark.parametrize("assigned", [False, True], ids=["eval", "assign"])
    @pytest.mark.parametrize("dst_type", [ir.TensorType, ir.DistributedTensorType])
    def test_tile_ops_2d_rejects_missing_store_partition(self, assigned, dst_type):
        """A 2D tile alone cannot describe a rank-3 partition for either statement form."""
        ib = IRBuilder()
        with ib.function("write", type=ir.FunctionType.InCore) as f:
            data = f.param("data", ir.TileType([2, 16], DataType.FP32, memory_space=ir.MemorySpace.Vec))
            out = f.param("out", dst_type([2, 2, 16], DataType.FP32), direction=ir.ParamDirection.Out)
            store = tile_ops.store(data, [0, 0, 0], out)
            if assigned:
                ib.let("stored", store)
            else:
                ib.eval_stmt(store)
        before = ir.Program([f.get_result()], "missing_partition", ir.Span.unknown())
        props = passes.IRPropertySet()
        props.insert(passes.IRProperty.TileOps2D)
        with pytest.raises(pypto.Error, match=r"tile\.store.*partition"):
            passes.verify_properties(props, before, "before_flatten")
        passes.verify_properties(props, passes.flatten_tile_nd_to_2d()(before), "after_flatten")

    @pytest.mark.parametrize(
        "tile_shape, partition, message",
        [([2, 1, 16], [2, 1, 16], ">2D tile"), ([2, 16], [2, 16], "partition shape")],
    )
    def test_tile_ops_2d_rejects_wrong_store_ranks(self, tile_shape, partition, message):
        """Check the transfer tile and partition independently on hand-built IR."""
        span = ir.Span.unknown()
        ib = IRBuilder()
        with ib.function("write", type=ir.FunctionType.InCore) as f:
            data = f.param("data", ir.TileType(tile_shape, DataType.FP32, memory_space=ir.MemorySpace.Vec))
            out = f.param("out", ir.TensorType([2, 2, 16], DataType.FP32), direction=ir.ParamDirection.Out)
            store = tile_ops.store(data, [0, 0, 0], out)
            args = [*store.args, ir.MakeTuple(_shape_exprs(partition), span)]
            ib.eval_stmt(ir.Call(store.op, args, store.kwargs, store.type, span))
        program = ir.Program([f.get_result()], "wrong_store_ranks", span)
        props = passes.IRPropertySet()
        props.insert(passes.IRProperty.TileOps2D)
        with pytest.raises(pypto.Error, match=message):
            passes.verify_properties(props, program, "wrong_store_ranks")

    def test_2d_tile_reshape_to_3d_then_store(self):
        """`tile.load(2D) -> tile.reshape([B, 1, D]) -> tile.store(3D tensor)`."""
        B, S, D = 4, 2, 8

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[B, D], pl.FP32],
                out_0: pl.Out[pl.Tensor[[B, S, D], pl.FP32]],
            ) -> pl.Tensor[[B, S, D], pl.FP32]:
                x_tile: pl.Tile[[B, D], pl.FP32] = pl.load(x, [0, 0], [B, D])
                r3: pl.Tile[[B, 1, D], pl.FP32] = pl.tile.reshape(x_tile, [B, 1, D])
                out_0: pl.Tensor[[B, S, D], pl.FP32] = pl.store(r3, [0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(self, x: pl.Tensor[[B, D], pl.FP32]):
                out_0: pl.Tensor[[B, S, D], pl.FP32] = pl.create_tensor([B, S, D], dtype=pl.FP32)
                _y: pl.Tensor[[B, S, D], pl.FP32] = self.main_incore_0(x, out_0)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[B, D], pl.FP32],
                out_0: pl.Out[pl.Tensor[[B, S, D], pl.FP32]],
            ) -> pl.Tensor[[B, S, D], pl.FP32]:
                # 2D tile.load is unchanged by the pass.
                x_tile = pl.tile.load(x, [0, 0], [B, D], [B, D])
                # The user's rank-raising reshape is collapsed to its 2D form: a tile
                # is one contiguous row-major run, so [B, 1, D] and [B, D] name the
                # same elements. Left at rank 3 it would reach PTO codegen, where
                # ``ExtractTileTypeInfo`` types the tile_buf from ``shape_[0]`` and
                # ``shape_[1]`` alone and drops the trailing D.
                r3 = pl.tile.reshape(x_tile, [B, D])
                # The 3D shape the user wrote still flows through as the ``shapes``
                # partition operand, which is what selects the [B, 1, D] window of the
                # [B, S, D] output tensor. No pass-inserted flattening reshape is
                # needed any more: the operand arrives 2D.
                out_0_1 = pl.tile.store(r3, [0, 0, 0], out_0, [B, 1, D])
                return out_0_1

            @pl.function
            def main(self, x: pl.Tensor[[B, D], pl.FP32]):
                out_0 = pl.create_tensor([B, S, D], dtype=pl.FP32)
                _y = self.main_incore_0(x, out_0)

        After = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(After, Expected)


# ----------------------------------------------------------------------------
# Collapsed 2D tile feeding a rank>2 tile.store: the partition window must stay
# inside the tensor
# ----------------------------------------------------------------------------


def _store_partition_window(program: ir.Program, func_name: str) -> list:
    """The ``shapes`` partition operand FlattenTileNdTo2D injects on ``tile.store``.

    Returned as plain ints where the dim is a constant, and as the Expr itself
    where it is not, so a test can assert on either.
    """
    func = program.get_function(func_name)
    assert func is not None, f"no function {func_name!r} in the rewritten program"

    found: list[ir.Call] = []

    def walk(node) -> None:
        if node is None:
            return
        if isinstance(node, ir.Call):
            if node.op.name == _OP_TILE_STORE:
                found.append(node)
            for arg in node.args:
                walk(arg)
        elif isinstance(node, ir.SeqStmts):
            for stmt in node.stmts:
                walk(stmt)
        elif isinstance(node, ir.AssignStmt):
            walk(node.value)
        elif isinstance(node, ir.EvalStmt):
            walk(node.expr)

    walk(func.body)
    assert len(found) == 1, f"expected exactly one tile.store, found {len(found)}"
    store = found[0]
    assert len(store.args) > 3, "FlattenTileNdTo2D injected no shapes operand"
    elements = cast(ir.MakeTuple, store.args[3]).elements
    return [d.value if isinstance(d, ir.ConstInt) else d for d in elements]


def _collapsed_store_into_dynamic_cols(last_dim) -> ir.Program:
    """``load [2, 3, 8] -> reshape [6, 8] -> store`` into a ``[2, 3, last_dim]`` tensor.

    The collapse is detected on the static leading axis (6 rows over an extent
    of 3), so the window has to be derived even though the innermost tensor dim
    is symbolic. Built via IRBuilder because a hand-made dynamic Var does not
    survive the ``@pl.program`` print/parse roundtrip.
    """
    span = ir.Span.unknown()
    in_type = ir.TensorType(_shape_exprs([2, 3, 8]), DataType.FP32)
    out_type = ir.TensorType(_shape_exprs([2, 3, last_dim]), DataType.FP32)

    ib = IRBuilder()
    with ib.function("collapsed_incore", type=ir.FunctionType.InCore) as f:
        x = f.param("x", in_type)
        out_p = f.param("out", out_type, direction=ir.ParamDirection.Out)
        f.return_type(out_type)
        x_tile = ib.let("x_tile", tile_ops.load(x, [0, 0, 0], [2, 3, 8], span=span))
        flat = ib.let("flat", tile_ops.reshape(x_tile, [6, 8], span=span))
        out_r = ib.let("out_0", tile_ops.store(flat, [0, 0, 0], out_p, span=span))
        ib.return_stmt(out_r)
    return ir.Program([f.get_result()], "test_collapsed_dyn_cols", span)


class TestFlattenTileNdTo2DCollapsedStore:
    """A 2D tile whose rows are a COLLAPSE of several leading tensor dims.

    ``tensor.gather`` lowering reduces a ``[2, 3, 8]`` result to a ``[6, 8]``
    tile before this pass runs, so ``tile.store`` sees a 2D tile against a
    rank-3 tensor. Padding the front with 1s and appending the tile's dims —
    the rule that is right when each tile dim IS the tensor dim it lands on —
    would emit ``shapes=[1, 6, 8]``, asking for 6 of a dim whose extent is 3.

    That window is not a sub-box of the tensor. It addresses the right bytes
    only when the outer stride happens to be contiguous, and PTOAS >= 0.61
    rejects it outright:

        error: 'pto.partition_view' op size at dim 1 (6) exceeds static
               source dim (3)

    The window must instead distribute the tile's rows over the leading tensor
    dims: ``[2, 3, 8]``.

    The distribution is not free to pick any in-bounds box. A flattened store
    writes ``rows`` CONSECUTIVE row-major positions, so an axis the row count
    consumes must be consumed whole and start at 0. Stores where that does not
    hold have no window at all and are rejected, rather than retargeted onto a
    box that fits but covers different elements.
    """

    def test_collapsed_2d_tile_store_distributes_rows_over_leading_dims(self):
        """`tile.reshape([6, 8]) -> tile.store([2, 3, 8] tensor)` keeps the window in bounds."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[2, 3, 8], pl.FP32],
                out_0: pl.Out[pl.Tensor[[2, 3, 8], pl.FP32]],
            ) -> pl.Tensor[[2, 3, 8], pl.FP32]:
                x_tile: pl.Tile[[2, 3, 8], pl.FP32] = pl.load(x, [0, 0, 0], [2, 3, 8])
                y_tile: pl.Tile[[2, 3, 8], pl.FP32] = pl.tile.exp(x_tile)
                flat: pl.Tile[[6, 8], pl.FP32] = pl.tile.reshape(y_tile, [6, 8])
                out_0: pl.Tensor[[2, 3, 8], pl.FP32] = pl.tile.store(flat, [0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(self, x: pl.Tensor[[2, 3, 8], pl.FP32]):
                out_0: pl.Tensor[[2, 3, 8], pl.FP32] = pl.create_tensor([2, 3, 8], dtype=pl.FP32)
                _y: pl.Tensor[[2, 3, 8], pl.FP32] = self.main_incore_0(x, out_0)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[2, 3, 8], pl.FP32],
                out_0: pl.Out[pl.Tensor[[2, 3, 8], pl.FP32]],
            ) -> pl.Tensor[[2, 3, 8], pl.FP32]:
                x_tile: pl.Tile[[6, 8], pl.FP32] = pl.tile.load(x, [0, 0, 0], [2, 3, 8], [2, 3, 8])
                y_tile = pl.tile.exp(x_tile)
                # Already 2D, so the pass inserts no flattening reshape of its own.
                flat = pl.tile.reshape(y_tile, [6, 8])
                # NOT [1, 6, 8]: the tile's 6 rows are dims 0 and 1 of the tensor.
                out_0_1 = pl.tile.store(flat, [0, 0, 0], out_0, [2, 3, 8])
                return out_0_1

            @pl.function
            def main(self, x: pl.Tensor[[2, 3, 8], pl.FP32]):
                out_0 = pl.create_tensor([2, 3, 8], dtype=pl.FP32)
                _y = self.main_incore_0(x, out_0)

        After = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_partial_innermost_leading_dim_keeps_the_outer_dims_at_one(self):
        """3 rows over a ``[4, 3, 8]`` tensor become ``[1, 3, 8]``.

        The row count fits inside the innermost leading axis, so it lands there
        whole and the outer axis stays 1. Nothing is redistributed outward.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[3, 8], pl.FP32],
                out_0: pl.Out[pl.Tensor[[4, 3, 8], pl.FP32]],
            ) -> pl.Tensor[[4, 3, 8], pl.FP32]:
                x_tile: pl.Tile[[3, 8], pl.FP32] = pl.load(x, [0, 0], [3, 8])
                out_0: pl.Tensor[[4, 3, 8], pl.FP32] = pl.tile.store(x_tile, [0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(self, x: pl.Tensor[[3, 8], pl.FP32]):
                out_0: pl.Tensor[[4, 3, 8], pl.FP32] = pl.create_tensor([4, 3, 8], dtype=pl.FP32)
                _y: pl.Tensor[[4, 3, 8], pl.FP32] = self.main_incore_0(x, out_0)

        After = passes.flatten_tile_nd_to_2d()(Before)
        stores = [line for line in pypto.ir.python_print(After).splitlines() if "pl.tile.store" in line]
        assert len(stores) == 1, stores
        assert "[1, 3, 8]" in stores[0], stores[0]

    def test_row_count_that_is_not_a_whole_number_of_axes_is_rejected(self):
        """A ``[12, 8]`` tile over ``[2, 2, 4, 8]`` has no window at all.

        ``[2, 2, 3, 8]`` is in bounds and multiplies back to 12 rows, so a
        purely arithmetic factorisation would accept it — but it covers flat
        positions ``{0,1,2, 4,5,6, 8,9,10, 12,13,14}`` while the store means the
        consecutive run ``{0..11}``. Writing the wrong elements silently is
        worse than refusing, so the pass refuses.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[12, 8], pl.FP32],
                out_0: pl.Out[pl.Tensor[[2, 2, 4, 8], pl.FP32]],
            ) -> pl.Tensor[[2, 2, 4, 8], pl.FP32]:
                x_tile: pl.Tile[[12, 8], pl.FP32] = pl.load(x, [0, 0], [12, 8])
                out_0: pl.Tensor[[2, 2, 4, 8], pl.FP32] = pl.tile.store(x_tile, [0, 0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(self, x: pl.Tensor[[12, 8], pl.FP32]) -> pl.Tensor[[2, 2, 4, 8], pl.FP32]:
                out_0: pl.Tensor[[2, 2, 4, 8], pl.FP32] = pl.create_tensor([2, 2, 4, 8], dtype=pl.FP32)
                y: pl.Tensor[[2, 2, 4, 8], pl.FP32] = self.main_incore_0(x, out_0)
                return y

        with pytest.raises(ValueError, match=r"must fill axis 1 \(extent 2\) a whole number of times"):
            passes.flatten_tile_nd_to_2d()(Before)

    def test_nonzero_offset_on_a_fully_consumed_axis_is_rejected(self):
        """A ``[6, 8]`` tile at ``[0, 2, 0]`` into ``[4, 4, 8]`` has no window.

        6 rows do not fill axis 1 (extent 4) a whole number of times, so the
        run it means — ``(0,2), (0,3), (1,0), (1,1), (1,2), (1,3)`` — is not a
        box. ``[3, 2, 8]`` fits and is in bounds, but it covers
        ``(0,2), (0,3), (1,2), (1,3), (2,2), (2,3)`` instead.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[6, 8], pl.FP32],
                out_0: pl.Out[pl.Tensor[[4, 4, 8], pl.FP32]],
            ) -> pl.Tensor[[4, 4, 8], pl.FP32]:
                x_tile: pl.Tile[[6, 8], pl.FP32] = pl.load(x, [0, 0], [6, 8])
                out_0: pl.Tensor[[4, 4, 8], pl.FP32] = pl.tile.store(x_tile, [0, 2, 0], out_0)
                return out_0

            @pl.function
            def main(self, x: pl.Tensor[[6, 8], pl.FP32]) -> pl.Tensor[[4, 4, 8], pl.FP32]:
                out_0: pl.Tensor[[4, 4, 8], pl.FP32] = pl.create_tensor([4, 4, 8], dtype=pl.FP32)
                y: pl.Tensor[[4, 4, 8], pl.FP32] = self.main_incore_0(x, out_0)
                return y

        with pytest.raises(ValueError, match=r"must fill axis 1 \(extent 4\) a whole number of times"):
            passes.flatten_tile_nd_to_2d()(Before)

    def test_valid_tail_block_smaller_than_the_physical_tile_is_not_rejected(self):
        """Physical ``[1, 16, 512]`` with valid ``[1, 10, 512]`` into ``[1, 10, 512]``.

        Only the valid rows are transferred — ``tile.store`` codegen sizes the
        partition from the tile's valid_shape — so the window is ``[1, 10, 512]``
        and the store is legal. Deriving it from the PHYSICAL 16 rows instead
        asks for 16 rows of an axis whose extent is 10, and ``16 % 10 != 0``
        then rejects a store the hardware performs correctly.
        """
        before = _incore_cast_chain(shapes=[1, 16, 512], valid=[1, 10, 512], tensor_shape=[1, 10, 512])
        after = passes.flatten_tile_nd_to_2d()(before)
        assert _store_partition_window(after, "cast_incore") == [1, 10, 512]

    def test_dynamic_innermost_tensor_dim_does_not_block_the_window(self):
        """A ``[6, 8]`` tile into ``[2, 3, D]``: the rows decompose over 2 x 3 whatever D is.

        The innermost axis carries the tile's columns and takes no part in the
        row decomposition, so demanding a static extent there rejects a store
        that has a perfectly good window, ``[2, 3, 8]``. The column bound is
        only checkable when both sides are static, and here D is not.
        """
        before = _collapsed_store_into_dynamic_cols(_dyn("D"))
        after = passes.flatten_tile_nd_to_2d()(before)
        assert _store_partition_window(after, "collapsed_incore") == [2, 3, 8]


# ----------------------------------------------------------------------------
# User-written ND tile.assemble: the offset must be flattened with the tiles
# ----------------------------------------------------------------------------


class TestFlattenTileNdTo2DAssemble:
    """A user-written >2D ``pl.tile.assemble`` offset folds into ``(row, col)``.

    The tile operands are flattened by their defining ops, but the offset is a
    literal tuple that no substitution touches. Left at ND rank it would be read
    positionally by codegen (``row = elements[0]``), silently placing the write
    at the wrong address, so the pass folds it with the same row-major collapse
    it applies to ``tile.load``'s tensor-rank offsets.
    """

    @pytest.mark.parametrize("control_dtype", ["FP32", "INT64", "UINT64"])
    def test_nd_assemble_preserves_scalar_control(self, control_dtype):
        Before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, scale: pl.Scalar[pl.{control_dtype}]):
        acc = pl.tile.create([1, 16, 32], pl.FP32, target_memory=pl.Mem.Acc)
        mat = pl.tile.create([2, 16, 32], pl.FP16, target_memory=pl.Mem.Mat)
        result = pl.tile.assemble(mat, acc, [1, 0, 0], pre_quant=scale)
        return result
""")
        Expected = pl.parse_program(f"""
@pl.program
class Expected:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, scale: pl.Scalar[pl.{control_dtype}]):
        acc = pl.tile.create([16, 32], pl.FP32, target_memory=pl.Mem.Acc)
        mat = pl.tile.create([32, 32], pl.FP16, target_memory=pl.Mem.Mat)
        result = pl.tile.assemble(mat, acc, [16, 0], pre_quant=scale)
        return result
""")
        After = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_nd_scaled_assemble_rejects_noncontiguous_rows(self):
        program = pl.parse_program("""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, scale: pl.Scalar[pl.FP32]):
        acc = pl.tile.create([2, 8, 32], pl.FP32, target_memory=pl.Mem.Acc)
        mat = pl.tile.create([2, 16, 32], pl.FP16, target_memory=pl.Mem.Mat)
        result = pl.tile.assemble(mat, acc, [0, 0, 0], pre_quant=scale)
        return result
""")
        with pytest.raises(ValueError, match="contiguous row band"):
            passes.flatten_tile_nd_to_2d()(program)

    def test_nd_assemble_offset_collapses_to_row(self):
        """``[2, 0, 0]`` into a ``[4, 8, 16]`` target becomes row ``2*8 = 16``."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[4, 8, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[4, 8, 16], pl.FP32]],
            ) -> pl.Tensor[[4, 8, 16], pl.FP32]:
                page: pl.Tile[[1, 8, 16], pl.FP32] = pl.tile.full([1, 8, 16], dtype=pl.FP32, value=1.0)
                acc: pl.Tile[[4, 8, 16], pl.FP32] = pl.tile.create([4, 8, 16], dtype=pl.FP32)
                # Write the page into batch slot 2.
                acc2: pl.Tile[[4, 8, 16], pl.FP32] = pl.tile.assemble(acc, page, [2, 0, 0])
                out_0: pl.Tensor[[4, 8, 16], pl.FP32] = pl.store(acc2, [0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(self, x: pl.Tensor[[4, 8, 16], pl.FP32]):
                out_0: pl.Tensor[[4, 8, 16], pl.FP32] = pl.create_tensor([4, 8, 16], dtype=pl.FP32)
                _y: pl.Tensor[[4, 8, 16], pl.FP32] = self.main_incore_0(x, out_0)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[4, 8, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[4, 8, 16], pl.FP32]],
            ) -> pl.Tensor[[4, 8, 16], pl.FP32]:
                page = pl.tile.full([8, 16], dtype=pl.FP32, value=1.0)
                acc = pl.tile.create([32, 16], dtype=pl.FP32)
                # Row-major fold of [2, 0, 0] over the target dims [4, 8, 16]:
                # row = 2*8 + 0 = 16, col = 0.
                acc2 = pl.tile.assemble(acc, page, [16, 0])
                out_store = pl.store(acc2, [0, 0, 0], out_0, shapes=[4, 8, 16])
                return out_store

            @pl.function
            def main(self, x: pl.Tensor[[4, 8, 16], pl.FP32]):
                out_0 = pl.create_tensor([4, 8, 16], dtype=pl.FP32)
                _y = self.main_incore_0(x, out_0)

        After = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_nd_assemble_zero_offset(self):
        """A whole-target assemble at ``[0, 0, 0]`` folds to ``[0, 0]``.

        The placement was already accidentally correct here (``0*8 + 0 == 0``);
        what the fold fixes is the rank, which downstream ``tile.assemble`` type
        deduction needs to run its bounds check and valid-region union at all.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[4, 8, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[4, 8, 16], pl.FP32]],
            ) -> pl.Tensor[[4, 8, 16], pl.FP32]:
                src: pl.Tile[[4, 8, 16], pl.FP32] = pl.tile.full([4, 8, 16], dtype=pl.FP32, value=1.0)
                tgt: pl.Tile[[4, 8, 16], pl.FP32] = pl.tile.create([4, 8, 16], dtype=pl.FP32)
                asm: pl.Tile[[4, 8, 16], pl.FP32] = pl.tile.assemble(tgt, src, [0, 0, 0])
                out_0: pl.Tensor[[4, 8, 16], pl.FP32] = pl.store(asm, [0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(self, x: pl.Tensor[[4, 8, 16], pl.FP32]):
                out_0: pl.Tensor[[4, 8, 16], pl.FP32] = pl.create_tensor([4, 8, 16], dtype=pl.FP32)
                _y: pl.Tensor[[4, 8, 16], pl.FP32] = self.main_incore_0(x, out_0)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[4, 8, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[4, 8, 16], pl.FP32]],
            ) -> pl.Tensor[[4, 8, 16], pl.FP32]:
                src = pl.tile.full([32, 16], dtype=pl.FP32, value=1.0)
                tgt = pl.tile.create([32, 16], dtype=pl.FP32)
                asm = pl.tile.assemble(tgt, src, [0, 0])
                out_store = pl.store(asm, [0, 0, 0], out_0, shapes=[4, 8, 16])
                return out_store

            @pl.function
            def main(self, x: pl.Tensor[[4, 8, 16], pl.FP32]):
                out_0 = pl.create_tensor([4, 8, 16], dtype=pl.FP32)
                _y = self.main_incore_0(x, out_0)

        After = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_2d_assemble_unchanged(self):
        """An already-2D ``tile.assemble`` keeps the generic re-create path."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[32, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
            ) -> pl.Tensor[[32, 16], pl.FP32]:
                page: pl.Tile[[8, 16], pl.FP32] = pl.tile.full([8, 16], dtype=pl.FP32, value=1.0)
                acc: pl.Tile[[32, 16], pl.FP32] = pl.tile.create([32, 16], dtype=pl.FP32)
                acc2: pl.Tile[[32, 16], pl.FP32] = pl.tile.assemble(acc, page, [16, 0])
                out_store: pl.Tensor[[32, 16], pl.FP32] = pl.store(acc2, [0, 0], out_0)
                return out_store

            @pl.function
            def main(self, x: pl.Tensor[[32, 16], pl.FP32]):
                out_0: pl.Tensor[[32, 16], pl.FP32] = pl.create_tensor([32, 16], dtype=pl.FP32)
                _y: pl.Tensor[[32, 16], pl.FP32] = self.main_incore_0(x, out_0)

        After = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(After, Before)

    def test_nd_assemble_non_contiguous_rejected(self):
        """A ``[2, 4, 16]`` write into ``[4, 8, 16]`` is two disjoint row strips."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[4, 8, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[4, 8, 16], pl.FP32]],
            ) -> pl.Tensor[[4, 8, 16], pl.FP32]:
                part: pl.Tile[[2, 4, 16], pl.FP32] = pl.tile.full([2, 4, 16], dtype=pl.FP32, value=1.0)
                acc: pl.Tile[[4, 8, 16], pl.FP32] = pl.tile.create([4, 8, 16], dtype=pl.FP32)
                acc2: pl.Tile[[4, 8, 16], pl.FP32] = pl.tile.assemble(acc, part, [0, 0, 0])
                out_0: pl.Tensor[[4, 8, 16], pl.FP32] = pl.store(acc2, [0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(self, x: pl.Tensor[[4, 8, 16], pl.FP32]) -> pl.Tensor[[4, 8, 16], pl.FP32]:
                out_0: pl.Tensor[[4, 8, 16], pl.FP32] = pl.create_tensor([4, 8, 16], dtype=pl.FP32)
                y: pl.Tensor[[4, 8, 16], pl.FP32] = self.main_incore_0(x, out_0)
                return y

        with pytest.raises(ValueError, match="contiguous row band"):
            passes.flatten_tile_nd_to_2d()(Before)

    def test_nd_assemble_rank_mismatched_source_rejected(self):
        """A 2D source into a 3D target has no ND coordinate space to fold in."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[4, 8, 16], pl.FP32],
                out_0: pl.Out[pl.Tensor[[4, 8, 16], pl.FP32]],
            ) -> pl.Tensor[[4, 8, 16], pl.FP32]:
                flat: pl.Tile[[8, 16], pl.FP32] = pl.tile.full([8, 16], dtype=pl.FP32, value=1.0)
                acc: pl.Tile[[4, 8, 16], pl.FP32] = pl.tile.create([4, 8, 16], dtype=pl.FP32)
                acc2: pl.Tile[[4, 8, 16], pl.FP32] = pl.tile.assemble(acc, flat, [2, 0, 0])
                out_0: pl.Tensor[[4, 8, 16], pl.FP32] = pl.store(acc2, [0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(self, x: pl.Tensor[[4, 8, 16], pl.FP32]) -> pl.Tensor[[4, 8, 16], pl.FP32]:
                out_0: pl.Tensor[[4, 8, 16], pl.FP32] = pl.create_tensor([4, 8, 16], dtype=pl.FP32)
                y: pl.Tensor[[4, 8, 16], pl.FP32] = self.main_incore_0(x, out_0)
                return y

        with pytest.raises(ValueError, match="rank-2 source"):
            passes.flatten_tile_nd_to_2d()(Before)


# ----------------------------------------------------------------------------
# Pass property declarations and TileOps2D verifier
# ----------------------------------------------------------------------------


class TestFlattenTileNdTo2DPassProperties:
    """Pass declarations and the ``TileOps2D`` property verifier."""

    def test_pass_properties(self):
        """Verify the pass declares correct required/produced properties."""
        p = passes.flatten_tile_nd_to_2d()
        required = p.get_required_properties()
        assert required.contains(passes.IRProperty.SSAForm)
        assert required.contains(passes.IRProperty.IncoreTileOps)

        produced = p.get_produced_properties()
        assert produced.contains(passes.IRProperty.SSAForm)
        assert produced.contains(passes.IRProperty.TileOps2D)

    def test_pass_name(self):
        """Verify the pass name."""
        p = passes.flatten_tile_nd_to_2d()
        assert p.get_name() == "FlattenTileNdTo2D"

    def test_verifier_passes_after_flatten(self):
        """``TileOps2D`` verifier passes on a correctly flattened program."""
        Before = _build_before_nd(
            [("x", [2, 3, 4])], [2, 3, 4], DataType.FP32, lambda _ib, ts: tile_ops.add(ts[0], ts[0])
        )
        After = passes.flatten_tile_nd_to_2d()(Before)
        props = passes.IRPropertySet()
        props.insert(passes.IRProperty.TileOps2D)
        passes.verify_properties(props, After, "test_verifier")

    def test_verifier_fails_on_unflatten_program(self):
        """``TileOps2D`` verifier fails on a program with >2D tile ops."""
        Unflatten = _build_before_nd(
            [("x", [2, 3, 4])], [2, 3, 4], DataType.FP32, lambda _ib, ts: tile_ops.add(ts[0], ts[0])
        )
        props = passes.IRPropertySet()
        props.insert(passes.IRProperty.TileOps2D)
        with pytest.raises(pypto.Error, match="TileOps2D"):
            passes.verify_properties(props, Unflatten, "test_verifier_fails")

    @pytest.mark.parametrize("has_scale", [False, True])
    def test_verifier_flags_nd_offset_on_2d_assemble(self, has_scale):
        """A 2D ``tile.assemble`` carrying a leftover ND offset is reported.

        Codegen reads the offset positionally (``row = elements[0]``) and ignores
        anything past index 1, so an unflattened offset is a silent misplacement
        rather than a hard failure — the verifier has to catch it, and the
        TileType arg scan cannot, because the offset is a ``TupleType``.
        """
        span = ir.Span.unknown()
        target = ir.Var("target", ir.TileType([32, 16], DataType.FP32), span)
        source = ir.Var("source", ir.TileType([8, 16], DataType.FP32), span)
        scale = ir.Var("scale", ir.ScalarType(DataType.FP32), span)
        asm_call = tile_ops.assemble(
            target, source, [2, 0, 0], pre_quant=scale if has_scale else None, span=span
        )
        asm = ir.Var("asm", asm_call.type, span)
        body = ir.SeqStmts(
            [ir.AssignStmt(asm, asm_call, span), ir.ReturnStmt([asm], span)],
            span,
        )
        func = ir.Function(
            "nd_offset_assemble",
            [(target, ir.ParamDirection.In), (source, ir.ParamDirection.In), (scale, ir.ParamDirection.In)],
            [asm_call.type],
            body,
            span,
            ir.FunctionType.InCore,
        )
        program = ir.Program([func], "nd_offset_assemble", span)
        props = passes.IRPropertySet()
        props.insert(passes.IRProperty.TileOps2D)

        with pytest.raises(pypto.Error, match="TileOps2D"):
            passes.verify_properties(props, program, "test_nd_offset_assemble")

    def test_verifier_flags_non_literal_assemble_offset(self):
        """An offset that is not a literal tuple leaves ``(row, col)`` unestablished.

        Type deduction requires a ``MakeTuple`` offset, so this shape only reaches
        the verifier from hand-built or re-parsed IR — which is exactly what a
        property verifier exists to check.
        """
        span = ir.Span.unknown()
        target = ir.Var("target", ir.TileType([32, 16], DataType.FP32), span)
        source = ir.Var("source", ir.TileType([8, 16], DataType.FP32), span)
        offset = ir.Var("offset", ir.TupleType([ir.ScalarType(DataType.INDEX)] * 2), span)
        asm_call = ir.Call(
            ir.get_op("tile.assemble"),
            [target, source, offset],
            {},
            target.type,
            span,
        )
        asm = ir.Var("asm", asm_call.type, span)
        body = ir.SeqStmts(
            [ir.AssignStmt(asm, asm_call, span), ir.ReturnStmt([asm], span)],
            span,
        )
        func = ir.Function(
            "non_literal_offset_assemble",
            [
                (target, ir.ParamDirection.In),
                (source, ir.ParamDirection.In),
                (offset, ir.ParamDirection.In),
            ],
            [asm_call.type],
            body,
            span,
            ir.FunctionType.InCore,
        )
        program = ir.Program([func], "non_literal_offset_assemble", span)
        props = passes.IRPropertySet()
        props.insert(passes.IRProperty.TileOps2D)

        with pytest.raises(pypto.Error, match="TileOps2D"):
            passes.verify_properties(props, program, "test_non_literal_offset_assemble")

    def test_verifier_rejects_rank_raising_reinterpret_view(self):
        """A rank-raising metadata view is a >2D tile like any other.

        `tile.reinterpret_view` and `tile.reshape` used to be exempt from the
        result-rank check, on the reading that an explicit rank-raising view is
        the author's intent. It is not something PTO can hold: `tile_buf` is 2D,
        and `ExtractTileTypeInfo` types one from `shape_[0]` / `shape_[1]` alone,
        so the exemption only meant the wrong-sized tile was found later (or, on
        the `memory_planner=PYPTO` path, never). The pass collapses these two ops
        like every other; the verifier holds them to it.
        """
        span = ir.Span.unknown()
        source = ir.Var("source", ir.TileType([4, 8], DataType.FP32), span)
        view_call = tile_ops.reinterpret_view(source, DataType.INT16, shape=[4, 1, 16], span=span)
        view = ir.Var("view", view_call.type, span)
        body = ir.SeqStmts(
            [ir.AssignStmt(view, view_call, span), ir.ReturnStmt([view], span)],
            span,
        )
        func = ir.Function(
            "rank_raising_view",
            [(source, ir.ParamDirection.In)],
            [view_call.type],
            body,
            span,
            ir.FunctionType.InCore,
        )
        program = ir.Program([func], "rank_raising_view", span)
        props = passes.IRPropertySet()
        props.insert(passes.IRProperty.TileOps2D)

        with pytest.raises(pypto.Error, match="TileOps2D"):
            passes.verify_properties(props, program, "test_rank_raising_reinterpret_view")


# ----------------------------------------------------------------------------
# Control-flow regression coverage (#648: return_vars matched by identity)
# ----------------------------------------------------------------------------


class TestFlattenTileNdTo2DControlFlow:
    """Tests for ``ForStmt`` / ``IfStmt`` / ``WhileStmt`` with 3D tile carriers."""

    @pytest.mark.parametrize(
        "loop_kind",
        ["for", "while"],
    )
    def test_loop_with_tile_iter_arg(self, loop_kind):
        """``ForStmt`` / ``WhileStmt`` with 3D tile iter_arg -> verifier reports ``TileOps2D``."""

        if loop_kind == "for":

            @pl.program
            class BeforeForLoop:
                @pl.function(type=pl.FunctionType.InCore)
                def main_incore_0(
                    self,
                    x: pl.Tensor[[2, 3, 4], pl.FP32],
                    out_0: pl.Out[pl.Tensor[[2, 3, 4], pl.FP32]],
                ) -> pl.Tensor[[2, 3, 4], pl.FP32]:
                    t = pl.load(x, [0, 0, 0], [2, 3, 4])
                    for i in pl.range(4):
                        t = pl.tile.add(t, t)
                    out_0 = pl.store(t, [0, 0, 0], out_0)
                    return out_0

                @pl.function
                def main(self, x: pl.Tensor[[2, 3, 4], pl.FP32]):
                    out_0 = pl.create_tensor([2, 3, 4], dtype=pl.FP32)
                    _y = self.main_incore_0(x, out_0)

            Before = BeforeForLoop

        else:

            @pl.program
            class BeforeWhileLoop:
                @pl.function(type=pl.FunctionType.InCore)
                def main_incore_0(
                    self,
                    x: pl.Tensor[[2, 3, 4], pl.FP32],
                    out_0: pl.Out[pl.Tensor[[2, 3, 4], pl.FP32]],
                ) -> pl.Tensor[[2, 3, 4], pl.FP32]:
                    t = pl.load(x, [0, 0, 0], [2, 3, 4])
                    cond = True
                    while cond:
                        t = pl.tile.add(t, t)
                        cond = False
                    out_0 = pl.store(t, [0, 0, 0], out_0)
                    return out_0

                @pl.function
                def main(self, x: pl.Tensor[[2, 3, 4], pl.FP32]):
                    out_0 = pl.create_tensor([2, 3, 4], dtype=pl.FP32)
                    _y = self.main_incore_0(x, out_0)

            Before = BeforeWhileLoop

        Before = passes.convert_to_ssa()(Before)
        After = passes.flatten_tile_nd_to_2d()(Before)
        props = passes.IRPropertySet()
        props.insert(passes.IRProperty.TileOps2D)
        passes.verify_properties(props, After, f"test_{loop_kind}_stmt_tile_iter_arg")

    def test_for_stmt_tile_iter_arg_structural(self):
        """``ForStmt`` with 3D tile iter_arg -> structural equality with explicit 2D Expected."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[2, 3, 4], pl.FP32],
                out_0: pl.Out[pl.Tensor[[2, 3, 4], pl.FP32]],
            ) -> pl.Tensor[[2, 3, 4], pl.FP32]:
                t: pl.Tile[[2, 3, 4], pl.FP32] = pl.tile.load(x, [0, 0, 0], [2, 3, 4])
                for _i, (acc,) in pl.range(4, init_values=(t,)):
                    r: pl.Tile[[2, 3, 4], pl.FP32] = pl.tile.add(acc, acc)
                    acc_out = pl.yield_(r)
                out_0: pl.Tensor[[2, 3, 4], pl.FP32] = pl.tile.store(acc_out, [0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(self, x: pl.Tensor[[2, 3, 4], pl.FP32]):
                out_0: pl.Tensor[[2, 3, 4], pl.FP32] = pl.create_tensor([2, 3, 4], dtype=pl.FP32)
                _y: pl.Tensor[[2, 3, 4], pl.FP32] = self.main_incore_0(x, out_0)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[2, 3, 4], pl.FP32],
                out_0: pl.Out[pl.Tensor[[2, 3, 4], pl.FP32]],
            ) -> pl.Tensor[[2, 3, 4], pl.FP32]:
                t: pl.Tile[[6, 4], pl.FP32] = pl.tile.load(x, [0, 0, 0], [2, 3, 4], [2, 3, 4])
                for _i, (acc,) in pl.range(4, init_values=(t,)):
                    r = pl.tile.add(acc, acc)
                    acc_out = pl.yield_(r)
                out_0_1 = pl.tile.store(acc_out, [0, 0, 0], out_0, [2, 3, 4])
                return out_0_1

            @pl.function
            def main(self, x: pl.Tensor[[2, 3, 4], pl.FP32]):
                out_0 = pl.create_tensor([2, 3, 4], dtype=pl.FP32)
                _y = self.main_incore_0(x, out_0)

        After = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_while_stmt_tile_iter_arg_structural(self):
        """``WhileStmt`` with a 3D tile iter_arg -> structural equality with explicit 2D Expected.

        Mirrors ``test_for_stmt_tile_iter_arg_structural`` for the ``WhileStmt``
        branch of ``TransformBody`` (flatten_tile_nd_to_2d_pass.cpp:1501-1543).
        The pass substitutes the iter_arg's ``initValue`` (now the flattened
        ``[6, 4]`` load), rebuilds the ``IterArg`` with the new 2D type, walks
        the body in that context, and rewrites the loop ``return_vars`` to the
        flattened type via positional matching against the new iter_args. The
        scalar ``cond`` carrier is untouched. ``tile.store`` to the rank>2 ``out``
        tensor still gets the original tensor-rank ``shapes=[2, 3, 4]`` injected.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[2, 3, 4], pl.FP32],
                out_0: pl.Out[pl.Tensor[[2, 3, 4], pl.FP32]],
            ) -> pl.Tensor[[2, 3, 4], pl.FP32]:
                t: pl.Tile[[2, 3, 4], pl.FP32] = pl.tile.load(x, [0, 0, 0], [2, 3, 4])
                count: pl.Scalar[pl.INDEX] = 0
                for acc, count_iter in pl.while_(init_values=(t, count)):
                    pl.cond(count_iter < 4)
                    r: pl.Tile[[2, 3, 4], pl.FP32] = pl.tile.add(acc, acc)
                    next_count: pl.Scalar[pl.INDEX] = count_iter + 1
                    acc_out, count_out = pl.yield_(r, next_count)
                out_0: pl.Tensor[[2, 3, 4], pl.FP32] = pl.tile.store(acc_out, [0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(
                self, x: pl.Tensor[[2, 3, 4], pl.FP32], destination: pl.Out[pl.Tensor[[2, 3, 4], pl.FP32]]
            ) -> pl.Tensor[[2, 3, 4], pl.FP32]:
                out_0: pl.Tensor[[2, 3, 4], pl.FP32] = pl.create_tensor([2, 3, 4], dtype=pl.FP32)
                y: pl.Tensor[[2, 3, 4], pl.FP32] = self.main_incore_0(x, out_0)
                return pl.assemble(destination, y, [0, 0, 0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[2, 3, 4], pl.FP32],
                out_0: pl.Out[pl.Tensor[[2, 3, 4], pl.FP32]],
            ) -> pl.Tensor[[2, 3, 4], pl.FP32]:
                t: pl.Tile[[6, 4], pl.FP32] = pl.tile.load(x, [0, 0, 0], [2, 3, 4], [2, 3, 4])
                count: pl.Scalar[pl.INDEX] = 0
                for acc, count_iter in pl.while_(init_values=(t, count)):
                    pl.cond(count_iter < 4)
                    r = pl.tile.add(acc, acc)
                    next_count: pl.Scalar[pl.INDEX] = count_iter + 1
                    acc_out, count_out = pl.yield_(r, next_count)
                out_0_1 = pl.tile.store(acc_out, [0, 0, 0], out_0, [2, 3, 4])
                return out_0_1

            @pl.function
            def main(
                self, x: pl.Tensor[[2, 3, 4], pl.FP32], destination: pl.Out[pl.Tensor[[2, 3, 4], pl.FP32]]
            ) -> pl.Tensor[[2, 3, 4], pl.FP32]:
                out_0 = pl.create_tensor([2, 3, 4], dtype=pl.FP32)
                y = self.main_incore_0(x, out_0)
                return pl.assemble(destination, y, [0, 0, 0])

        After = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_if_stmt_tile_return_var(self):
        """``IfStmt`` with 3D tile return_vars -> flattened to 2D via yield-type matching."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[2, 3, 4], pl.FP32],
                cond: pl.Scalar[pl.BOOL],
                out_0: pl.Out[pl.Tensor[[2, 3, 4], pl.FP32]],
            ) -> pl.Tensor[[2, 3, 4], pl.FP32]:
                t: pl.Tile[[2, 3, 4], pl.FP32] = pl.tile.load(x, [0, 0, 0], [2, 3, 4])
                if cond:
                    a: pl.Tile[[2, 3, 4], pl.FP32] = pl.tile.add(t, t)
                    rv = pl.yield_(a)
                else:
                    b: pl.Tile[[2, 3, 4], pl.FP32] = pl.tile.mul(t, t)
                    rv = pl.yield_(b)
                out_0: pl.Tensor[[2, 3, 4], pl.FP32] = pl.tile.store(rv, [0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(
                self,
                x: pl.Tensor[[2, 3, 4], pl.FP32],
                cond: pl.Scalar[pl.BOOL],
            ) -> pl.Tensor[[2, 3, 4], pl.FP32]:
                out_0: pl.Tensor[[2, 3, 4], pl.FP32] = pl.create_tensor([2, 3, 4], dtype=pl.FP32)
                y: pl.Tensor[[2, 3, 4], pl.FP32] = self.main_incore_0(x, cond, out_0)
                return y

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[2, 3, 4], pl.FP32],
                cond: pl.Scalar[pl.BOOL],
                out_0: pl.Out[pl.Tensor[[2, 3, 4], pl.FP32]],
            ) -> pl.Tensor[[2, 3, 4], pl.FP32]:
                t: pl.Tile[[6, 4], pl.FP32] = pl.tile.load(x, [0, 0, 0], [2, 3, 4], [2, 3, 4])
                if cond:
                    a = pl.tile.add(t, t)
                    rv = pl.yield_(a)
                else:
                    b = pl.tile.mul(t, t)
                    rv = pl.yield_(b)
                out_0_1 = pl.tile.store(rv, [0, 0, 0], out_0, [2, 3, 4])
                return out_0_1

            @pl.function
            def main(
                self,
                x: pl.Tensor[[2, 3, 4], pl.FP32],
                cond: pl.Scalar[pl.BOOL],
            ) -> pl.Tensor[[2, 3, 4], pl.FP32]:
                out_0 = pl.create_tensor([2, 3, 4], dtype=pl.FP32)
                y = self.main_incore_0(x, cond, out_0)
                return y

        After = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(After, Expected)


# ----------------------------------------------------------------------------
# tile.batch_matmul lowering
# ----------------------------------------------------------------------------


class TestFlattenTileNdTo2DBatchMatmul:
    """Tests for ``tile.batch_matmul`` lowering inside ``FlattenTileNdTo2D``."""

    @staticmethod
    def _flattened_incore(before: ir.Program) -> ir.Function:
        """Run ``FlattenTileNdTo2D`` and return ``main_incore_0``."""
        after = passes.flatten_tile_nd_to_2d()(before)
        after_func = after.get_function("main_incore_0")
        assert after_func is not None
        return after_func

    @staticmethod
    def _top_level_calls(func: ir.Function) -> list[ir.Call]:
        """Return top-level ``AssignStmt`` call values from a function body."""
        body = cast(ir.SeqStmts, func.body)
        return [
            stmt.value
            for stmt in body.stmts
            if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
        ]

    @staticmethod
    def _tuple_const_values(expr: ir.Expr) -> list[int]:
        """Extract integer values from a ``MakeTuple`` of ``ConstInt`` expressions."""
        tup = cast(ir.MakeTuple, expr)
        return [cast(ir.ConstInt, elem).value for elem in tup.elements]

    @pytest.mark.parametrize("scale_dtype", [pl.FP32, pl.INT64, pl.UINT64])
    def test_fused_batch_store_keeps_fixpipe_operand_on_every_page(self, scale_dtype):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                lhs: pl.Tensor[[2, 16, 32], pl.FP16],
                rhs: pl.Tensor[[2, 32, 32], pl.FP16],
                scale: pl.Scalar[scale_dtype],
                out: pl.InOut[pl.Tensor[[3, 16, 32], pl.FP16]],
            ) -> pl.Tensor[[3, 16, 32], pl.FP16]:
                a = pl.tile.load(lhs, [0, 0, 0], [2, 16, 32], target_memory=pl.Mem.Mat)
                b = pl.tile.load(rhs, [0, 0, 0], [2, 32, 32], target_memory=pl.Mem.Mat)
                acc = pl.tile.batch_matmul(a, b)
                out = pl.tile.store(acc, [1, 0, 0], out, pre_quant=scale)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                lhs: pl.Tensor[[2, 16, 32], pl.FP16],
                rhs: pl.Tensor[[2, 32, 32], pl.FP16],
                scale: pl.Scalar[scale_dtype],
                out: pl.InOut[pl.Tensor[[3, 16, 32], pl.FP16]],
            ) -> pl.Tensor[[3, 16, 32], pl.FP16]:
                lhs_view = pl.tensor.view(lhs, [32, 32])
                a = pl.tile.load(lhs_view, [0, 0], [32, 32], [32, 32], target_memory=pl.Mem.Mat)
                rhs_view = pl.tensor.view(rhs, [64, 32])
                b = pl.tile.load(rhs_view, [0, 0], [64, 32], [64, 32], target_memory=pl.Mem.Mat)
                a0 = pl.tile.slice(a, [16, 32], [0, 0])
                b0 = pl.tile.slice(b, [32, 32], [0, 0])
                acc0 = pl.tile.matmul(a0, b0)
                out0 = pl.tile.store(acc0, [1, 0, 0], out, [1, 16, 32], pre_quant=scale)
                a1 = pl.tile.slice(a, [16, 32], [16, 0])
                b1 = pl.tile.slice(b, [32, 32], [32, 0])
                acc1 = pl.tile.matmul(a1, b1)
                out1 = pl.tile.store(acc1, [2, 0, 0], out0, [1, 16, 32], pre_quant=scale)
                return out1

        ir.assert_structural_equal(passes.flatten_tile_nd_to_2d()(Before), Expected)

    def test_batch_matmul_default_load_keeps_whole_fit_path(self):
        """Batch-matmul-only default loads use whole-load slicing in the fit path, staged in Mat.

        With no ``target_memory`` on the ``pl.load``, the tile's memory space is left
        unset for the compiler to place, and the batch-matmul-only demand resolves it
        to ``Mat``: L1 is the only buffer a ``tload`` can fill that MTE1 can then move
        into L0A / L0B. Each rank-3 load is therefore materialized as a ``tensor.view``
        collapsing the batch axis plus a 2D ``tile.load`` into ``Mat``.

        The *fit* path itself is unchanged and is what this test guards: one whole
        load per operand, row-sliced per batch, rather than a re-emitted load per
        batch.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                lhs: pl.Tensor[[2, 16, 128], pl.FP16],
                rhs: pl.Tensor[[2, 128, 64], pl.FP16],
                out_0: pl.Out[pl.Tensor[[2, 16, 64], pl.FP16]],
            ) -> pl.Tensor[[2, 16, 64], pl.FP16]:
                lhs_tile: pl.Tile[[2, 16, 128], pl.FP16] = pl.load(lhs, [0, 0, 0], [2, 16, 128])
                rhs_tile: pl.Tile[[2, 128, 64], pl.FP16] = pl.load(rhs, [0, 0, 0], [2, 128, 64])
                out_tile = pl.tile.batch_matmul(lhs_tile, rhs_tile)
                out_1 = pl.store(out_tile, [0, 0, 0], out_0)
                return out_1

        func = self._flattened_incore(Before)
        calls = self._top_level_calls(func)
        assert [call.op.name for call in calls[:4]] == [
            _OP_TENSOR_VIEW,
            _OP_TILE_LOAD,
            _OP_TENSOR_VIEW,
            _OP_TILE_LOAD,
        ]
        load_calls = [call for call in calls if call.op.name == _OP_TILE_LOAD]
        assert len(load_calls) == 2
        assert [cast(ir.TileType, call.type).memory_space for call in load_calls] == [
            ir.MemorySpace.Mat,
            ir.MemorySpace.Mat,
        ]
        assert all(call.kwargs.get("target_memory") == ir.MemorySpace.Mat for call in load_calls)
        # The batch axis is folded into the row axis by the ``tensor.view``, so the
        # loads are 2D whole-operand loads over the collapsed view.
        assert [self._tuple_const_values(call.args[1]) for call in load_calls] == [[0, 0], [0, 0]]
        assert [self._tuple_const_values(call.args[2]) for call in load_calls] == [
            [32, 128],
            [256, 64],
        ]
        slice_calls = [call for call in calls if call.op.name == _OP_TILE_SLICE]
        assert [cast(ir.TileType, call.type).shape for call in slice_calls[:2]] == [[16, 128], [128, 64]]

    def test_batch_matmul_broadcasts_and_unrolls(self):
        """Broadcasted ``[2,1,M,K] x [1,3,K,N]`` expands to 6 per-batch 2D ``tile.matmul``.

        Both operands keep their whole 2D-collapsed load (lhs ``[B*M,K]=[32,128]``,
        rhs ``[B*N,K]=[384,64]``) and are row-sliced per batch: lhs at ``[b_lhs*M,0]``
        (reused across the 3 broadcast N-batches) and rhs at ``[n*N,0]``.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                lhs: pl.Tensor[[2, 1, 16, 128], pl.FP16],
                rhs: pl.Tensor[[1, 3, 128, 64], pl.FP16],
                out_0: pl.Out[pl.Tensor[[2, 3, 16, 64], pl.FP16]],
            ) -> pl.Tensor[[2, 3, 16, 64], pl.FP16]:
                lhs_tile: pl.Tile[[2, 1, 16, 128], pl.FP16] = pl.load(
                    lhs, [0, 0, 0, 0], [2, 1, 16, 128], target_memory=pl.MemorySpace.Mat
                )
                rhs_tile: pl.Tile[[1, 3, 128, 64], pl.FP16] = pl.load(
                    rhs, [0, 0, 0, 0], [1, 3, 128, 64], target_memory=pl.MemorySpace.Mat
                )
                out_tile: pl.Tile[[2, 3, 16, 64], pl.FP32] = pl.tile.batch_matmul(lhs_tile, rhs_tile)
                out_0 = pl.store(out_tile, [0, 0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(
                self,
                lhs: pl.Tensor[[2, 1, 16, 128], pl.FP16],
                rhs: pl.Tensor[[1, 3, 128, 64], pl.FP16],
            ):
                out_0 = pl.create_tensor([2, 3, 16, 64], dtype=pl.FP16)
                _y = self.main_incore_0(lhs, rhs, out_0)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                lhs: pl.Tensor[[2, 1, 16, 128], pl.FP16],
                rhs: pl.Tensor[[1, 3, 128, 64], pl.FP16],
                out_0: pl.Out[pl.Tensor[[2, 3, 16, 64], pl.FP16]],
            ) -> pl.Tensor[[2, 3, 16, 64], pl.FP16]:
                lhs_2d: pl.Tensor[[32, 128], pl.FP16] = pl.tensor.view(lhs, [32, 128])
                lhs_tile: pl.Tile[[32, 128], pl.FP16, pl.Mem.Mat] = pl.load(
                    lhs_2d,
                    [0, 0],
                    [32, 128],
                    [32, 128],
                    target_memory=pl.Mem.Mat,
                )
                rhs_2d: pl.Tensor[[384, 64], pl.FP16] = pl.tensor.view(rhs, [384, 64])
                rhs_tile: pl.Tile[[384, 64], pl.FP16, pl.Mem.Mat] = pl.load(
                    rhs_2d,
                    [0, 0],
                    [384, 64],
                    [384, 64],
                    target_memory=pl.Mem.Mat,
                )
                lhs_slice_0: pl.Tile[[16, 128], pl.FP16, pl.Mem.Mat] = pl.tile.slice(
                    lhs_tile, [16, 128], [0, 0]
                )
                rhs_slice_0: pl.Tile[[128, 64], pl.FP16, pl.Mem.Mat] = pl.tile.slice(
                    rhs_tile, [128, 64], [0, 0]
                )
                matmul_0 = pl.tile.matmul(lhs_slice_0, rhs_slice_0)
                out_0_0 = pl.store(matmul_0, [0, 0, 0, 0], out_0, shapes=[1, 1, 16, 64])

                lhs_slice_0_1: pl.Tile[[16, 128], pl.FP16, pl.Mem.Mat] = pl.tile.slice(
                    lhs_tile, [16, 128], [0, 0]
                )
                rhs_slice_1: pl.Tile[[128, 64], pl.FP16, pl.Mem.Mat] = pl.tile.slice(
                    rhs_tile, [128, 64], [128, 0]
                )
                matmul_1 = pl.tile.matmul(lhs_slice_0_1, rhs_slice_1)
                out_0_1 = pl.store(matmul_1, [0, 1, 0, 0], out_0_0, shapes=[1, 1, 16, 64])

                lhs_slice_0_2: pl.Tile[[16, 128], pl.FP16, pl.Mem.Mat] = pl.tile.slice(
                    lhs_tile, [16, 128], [0, 0]
                )
                rhs_slice_2: pl.Tile[[128, 64], pl.FP16, pl.Mem.Mat] = pl.tile.slice(
                    rhs_tile, [128, 64], [256, 0]
                )
                matmul_2 = pl.tile.matmul(lhs_slice_0_2, rhs_slice_2)
                out_0_2 = pl.store(matmul_2, [0, 2, 0, 0], out_0_1, shapes=[1, 1, 16, 64])

                lhs_slice_1: pl.Tile[[16, 128], pl.FP16, pl.Mem.Mat] = pl.tile.slice(
                    lhs_tile, [16, 128], [16, 0]
                )
                rhs_slice_0_1: pl.Tile[[128, 64], pl.FP16, pl.Mem.Mat] = pl.tile.slice(
                    rhs_tile, [128, 64], [0, 0]
                )
                matmul_3 = pl.tile.matmul(lhs_slice_1, rhs_slice_0_1)
                out_0_3 = pl.store(matmul_3, [1, 0, 0, 0], out_0_2, shapes=[1, 1, 16, 64])

                lhs_slice_1_1: pl.Tile[[16, 128], pl.FP16, pl.Mem.Mat] = pl.tile.slice(
                    lhs_tile, [16, 128], [16, 0]
                )
                rhs_slice_1_1: pl.Tile[[128, 64], pl.FP16, pl.Mem.Mat] = pl.tile.slice(
                    rhs_tile, [128, 64], [128, 0]
                )
                matmul_4 = pl.tile.matmul(lhs_slice_1_1, rhs_slice_1_1)
                out_0_4 = pl.store(matmul_4, [1, 1, 0, 0], out_0_3, shapes=[1, 1, 16, 64])

                lhs_slice_1_2: pl.Tile[[16, 128], pl.FP16, pl.Mem.Mat] = pl.tile.slice(
                    lhs_tile, [16, 128], [16, 0]
                )
                rhs_slice_2_1: pl.Tile[[128, 64], pl.FP16, pl.Mem.Mat] = pl.tile.slice(
                    rhs_tile, [128, 64], [256, 0]
                )
                matmul_5 = pl.tile.matmul(lhs_slice_1_2, rhs_slice_2_1)
                out_0_5 = pl.store(matmul_5, [1, 2, 0, 0], out_0_4, shapes=[1, 1, 16, 64])
                return out_0_5

            @pl.function
            def main(
                self,
                lhs: pl.Tensor[[2, 1, 16, 128], pl.FP16],
                rhs: pl.Tensor[[1, 3, 128, 64], pl.FP16],
            ):
                out_0 = pl.create_tensor([2, 3, 16, 64], dtype=pl.FP16)
                _y = self.main_incore_0(lhs, rhs, out_0)

        after_func = self._flattened_incore(Before)
        expected_func = Expected.get_function("main_incore_0")
        assert expected_func is not None
        ir.assert_structural_equal(after_func, expected_func)

    def test_batch_matmul_noncontiguous_operand_reemits_per_batch_load(self):
        """A multi-batch operand whose load also cuts the matrix-row dim is
        non-contiguous when flattened, so it is re-emitted per batch (a ``[1, X, Y]``
        window per batch) rather than kept as one non-collapsible whole load.

        ``rhs`` loads ``[2, 2, 5]`` (K=2) from ``rhs_src [2, 4, 5]`` (K_full=4): batch=2
        and the middle K dim is partially sliced, so the flattened rows are not
        contiguous (a ``[2*K, N]`` whole load would read across the K gap). It must
        become two per-batch ``[1, 2, 5]`` loads at offsets ``[0,0,0]`` / ``[1,0,0]``;
        the contiguous ``lhs`` (``[2, 3, 2]``, full) stays a single whole load.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                lhs: pl.Tensor[[2, 3, 2], pl.FP16],
                rhs_src: pl.Tensor[[2, 4, 5], pl.FP16],
                out_0: pl.Out[pl.Tensor[[2, 3, 5], pl.FP16]],
            ) -> pl.Tensor[[2, 3, 5], pl.FP16]:
                lhs_tile: pl.Tile[[2, 3, 2], pl.FP16] = pl.load(
                    lhs, [0, 0, 0], [2, 3, 2], target_memory=pl.MemorySpace.Mat
                )
                rhs_tile: pl.Tile[[2, 2, 5], pl.FP16] = pl.load(
                    rhs_src, [0, 0, 0], [2, 2, 5], target_memory=pl.MemorySpace.Mat
                )
                out_tile: pl.Tile[[2, 3, 5], pl.FP32] = pl.tile.batch_matmul(lhs_tile, rhs_tile)
                out_0 = pl.store(out_tile, [0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(
                self,
                lhs: pl.Tensor[[2, 3, 2], pl.FP16],
                rhs_src: pl.Tensor[[2, 4, 5], pl.FP16],
            ):
                out_0 = pl.create_tensor([2, 3, 5], dtype=pl.FP16)
                _y = self.main_incore_0(lhs, rhs_src, out_0)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                lhs: pl.Tensor[[2, 3, 2], pl.FP16],
                rhs_src: pl.Tensor[[2, 4, 5], pl.FP16],
                out_0: pl.Out[pl.Tensor[[2, 3, 5], pl.FP16]],
            ) -> pl.Tensor[[2, 3, 5], pl.FP16]:
                # lhs (contiguous, [2,3,2] -> [6,2]) kept whole and row-sliced per batch;
                # rhs (non-contiguous: B=2 + partial K) re-emitted as per-batch [1,2,5] loads.
                lhs_2d: pl.Tensor[[6, 2], pl.FP16] = pl.tensor.view(lhs, [6, 2])
                lhs_tile: pl.Tile[[6, 2], pl.FP16, pl.Mem.Mat] = pl.load(
                    lhs_2d, [0, 0], [6, 2], [6, 2], target_memory=pl.Mem.Mat
                )
                lhs_slice_0: pl.Tile[[3, 2], pl.FP16, pl.Mem.Mat] = pl.tile.slice(lhs_tile, [3, 2], [0, 0])
                rhs_pbview2d_0: pl.Tensor[
                    [8, 5], pl.FP16, pl.TensorView(stride=[5, 1], layout=pl.TensorLayout.ND)
                ] = pl.tensor.view(rhs_src, [8, 5])
                rhs_pbload_0: pl.Tile[[2, 5], pl.FP16, pl.Mem.Mat] = pl.load(
                    rhs_pbview2d_0, [0, 0], [2, 5], [2, 5], target_memory=pl.Mem.Mat
                )
                matmul_0 = pl.tile.matmul(lhs_slice_0, rhs_pbload_0)
                out_0_0 = pl.store(matmul_0, [0, 0, 0], out_0, shapes=[1, 3, 5])

                lhs_slice_1: pl.Tile[[3, 2], pl.FP16, pl.Mem.Mat] = pl.tile.slice(lhs_tile, [3, 2], [3, 0])
                rhs_pbview2d_1: pl.Tensor[
                    [8, 5], pl.FP16, pl.TensorView(stride=[5, 1], layout=pl.TensorLayout.ND)
                ] = pl.tensor.view(rhs_src, [8, 5])
                rhs_pbload_1: pl.Tile[[2, 5], pl.FP16, pl.Mem.Mat] = pl.load(
                    rhs_pbview2d_1, [4, 0], [2, 5], [2, 5], target_memory=pl.Mem.Mat
                )
                matmul_1 = pl.tile.matmul(lhs_slice_1, rhs_pbload_1)
                out_0_1 = pl.store(matmul_1, [1, 0, 0], out_0_0, shapes=[1, 3, 5])
                return out_0_1

            @pl.function
            def main(
                self,
                lhs: pl.Tensor[[2, 3, 2], pl.FP16],
                rhs_src: pl.Tensor[[2, 4, 5], pl.FP16],
            ):
                out_0 = pl.create_tensor([2, 3, 5], dtype=pl.FP16)
                _y = self.main_incore_0(lhs, rhs_src, out_0)

        after_func = self._flattened_incore(Before)
        expected_func = Expected.get_function("main_incore_0")
        assert expected_func is not None
        ir.assert_structural_equal(after_func, expected_func)

    def test_batch_matmul_both_operands_trans_view_unrolls_per_batch_column_slice(self):
        """Both operands transposed (natural load + ``tile.transpose_view``) unroll per
        batch via column slices of each kept whole-batch view — no per-batch transpose op.

        The lhs whole-load ``[2, 128, 16]`` collapses to 2D ``[B*K, M] = [256, 16]`` and
        its view ``[16, 256]`` column-slices at ``[0, b*K]`` -> ``[M, K] = [16, 128]``;
        the rhs whole-load ``[2, 64, 128]`` collapses to ``[B*N, K] = [128, 128]`` and its
        view column-slices at ``[0, b*N]`` -> ``[K, N] = [128, 64]``. Both feed the
        per-batch ``tile.matmul`` (issue #1776 / ND extension).
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                lhs: pl.Tensor[[2, 128, 16], pl.FP16],
                rhs: pl.Tensor[[2, 64, 128], pl.FP16],
                out_0: pl.Out[pl.Tensor[[2, 16, 64], pl.FP16]],
            ) -> pl.Tensor[[2, 16, 64], pl.FP16]:
                lhs_tile: pl.Tile[[2, 128, 16], pl.FP16] = pl.load(
                    lhs, [0, 0, 0], [2, 128, 16], target_memory=pl.MemorySpace.Mat
                )
                lhs_view: pl.Tile[
                    [2, 16, 128],
                    pl.FP16,
                    pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.col_major),
                ] = pl.tile.transpose_view(lhs_tile)
                rhs_tile: pl.Tile[[2, 64, 128], pl.FP16] = pl.load(
                    rhs, [0, 0, 0], [2, 64, 128], target_memory=pl.MemorySpace.Mat
                )
                rhs_view: pl.Tile[
                    [2, 128, 64],
                    pl.FP16,
                    pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.col_major),
                ] = pl.tile.transpose_view(rhs_tile)
                out_tile: pl.Tile[[2, 16, 64], pl.FP32] = pl.tile.batch_matmul(lhs_view, rhs_view)
                out_0 = pl.store(out_tile, [0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(
                self,
                lhs: pl.Tensor[[2, 128, 16], pl.FP16],
                rhs: pl.Tensor[[2, 64, 128], pl.FP16],
            ):
                out_0 = pl.create_tensor([2, 16, 64], dtype=pl.FP16)
                _y = self.main_incore_0(lhs, rhs, out_0)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                lhs: pl.Tensor[[2, 128, 16], pl.FP16],
                rhs: pl.Tensor[[2, 64, 128], pl.FP16],
                out_0: pl.Out[pl.Tensor[[2, 16, 64], pl.FP16]],
            ) -> pl.Tensor[[2, 16, 64], pl.FP16]:
                lhs_2d: pl.Tensor[[256, 16], pl.FP16] = pl.tensor.view(lhs, [256, 16])
                lhs_tile: pl.Tile[[256, 16], pl.FP16, pl.Mem.Mat] = pl.load(
                    lhs_2d, [0, 0], [256, 16], [256, 16], target_memory=pl.Mem.Mat
                )
                lhs_view: pl.Tile[
                    [16, 256],
                    pl.FP16,
                    pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.col_major),
                ] = pl.tile.transpose_view(lhs_tile)
                rhs_2d: pl.Tensor[[128, 128], pl.FP16] = pl.tensor.view(rhs, [128, 128])
                rhs_tile: pl.Tile[[128, 128], pl.FP16, pl.Mem.Mat] = pl.load(
                    rhs_2d, [0, 0], [128, 128], [128, 128], target_memory=pl.Mem.Mat
                )
                rhs_view: pl.Tile[
                    [128, 128],
                    pl.FP16,
                    pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.col_major),
                ] = pl.tile.transpose_view(rhs_tile)
                lhs_slice_0: pl.Tile[
                    [16, 128],
                    pl.FP16,
                    pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.col_major),
                ] = pl.tile.slice(lhs_view, [16, 128], [0, 0])
                rhs_slice_0: pl.Tile[
                    [128, 64],
                    pl.FP16,
                    pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.col_major),
                ] = pl.tile.slice(rhs_view, [128, 64], [0, 0])
                matmul_0 = pl.tile.matmul(lhs_slice_0, rhs_slice_0)
                out_0_0 = pl.store(matmul_0, [0, 0, 0], out_0, shapes=[1, 16, 64])

                lhs_slice_1: pl.Tile[
                    [16, 128],
                    pl.FP16,
                    pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.col_major),
                ] = pl.tile.slice(lhs_view, [16, 128], [0, 128])
                rhs_slice_1: pl.Tile[
                    [128, 64],
                    pl.FP16,
                    pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.col_major),
                ] = pl.tile.slice(rhs_view, [128, 64], [0, 64])
                matmul_1 = pl.tile.matmul(lhs_slice_1, rhs_slice_1)
                out_0_1 = pl.store(matmul_1, [1, 0, 0], out_0_0, shapes=[1, 16, 64])
                return out_0_1

            @pl.function
            def main(
                self,
                lhs: pl.Tensor[[2, 128, 16], pl.FP16],
                rhs: pl.Tensor[[2, 64, 128], pl.FP16],
            ):
                out_0 = pl.create_tensor([2, 16, 64], dtype=pl.FP16)
                _y = self.main_incore_0(lhs, rhs, out_0)

        after_func = self._flattened_incore(Before)
        expected_func = Expected.get_function("main_incore_0")
        assert expected_func is not None
        ir.assert_structural_equal(after_func, expected_func)

    @pytest.mark.parametrize(
        "case",
        [
            # 3D no transpose, 2 batches. Each operand keeps ONE whole 2D load
            # (lhs [B*M,K]=[32,128], rhs [B*N,K]=[256,64]); per-batch operands
            # are recovered by row slices of those whole loads.
            {
                "lhs_shape": [2, 16, 128],
                "rhs_shape": [2, 128, 64],
                "out_shape": [2, 16, 64],
                "lhs_transpose": False,
                "rhs_transpose": False,
                "expected_op_seq": [_OP_TENSOR_VIEW, _OP_TILE_LOAD, _OP_TENSOR_VIEW, _OP_TILE_LOAD]
                + [_OP_TILE_SLICE, _OP_TILE_SLICE, _OP_TILE_MATMUL, _OP_TILE_STORE] * 2,
                "expected_lhs_load_offsets": [[0, 0]],
                "expected_rhs_load_offsets": [[0, 0]],
                "expected_lhs_load_shapes": [[32, 128]],
                "expected_rhs_load_shapes": [[256, 64]],
                "expected_lhs_slice_offsets": [[0, 0], [16, 0]],
                "expected_rhs_slice_offsets": [[0, 0], [128, 0]],
                "expected_lhs_slice_shapes": [[16, 128], [16, 128]],
                "expected_rhs_slice_shapes": [[128, 64], [128, 64]],
                "expected_store_offsets": [[0, 0, 0], [1, 0, 0]],
                "expected_store_shapes": [[1, 16, 64], [1, 16, 64]],
                "expected_lhs_t_seq": [False],
                "expected_rhs_t_seq": [False],
            },
            # 3D, single batch. The single batch dim collapses away, so the whole
            # loads are already [M,K] / [K,N] and each is sliced once at [0,0].
            {
                "lhs_shape": [1, 16, 128],
                "rhs_shape": [1, 128, 64],
                "out_shape": [1, 16, 64],
                "lhs_transpose": False,
                "rhs_transpose": False,
                "expected_op_seq": [
                    _OP_TENSOR_VIEW,
                    _OP_TILE_LOAD,
                    _OP_TENSOR_VIEW,
                    _OP_TILE_LOAD,
                    _OP_TILE_SLICE,
                    _OP_TILE_SLICE,
                    _OP_TILE_MATMUL,
                    _OP_TILE_STORE,
                ],
                "expected_lhs_load_offsets": [[0, 0]],
                "expected_rhs_load_offsets": [[0, 0]],
                "expected_lhs_load_shapes": [[16, 128]],
                "expected_rhs_load_shapes": [[128, 64]],
                "expected_lhs_slice_offsets": [[0, 0]],
                "expected_rhs_slice_offsets": [[0, 0]],
                "expected_lhs_slice_shapes": [[16, 128]],
                "expected_rhs_slice_shapes": [[128, 64]],
                "expected_store_offsets": [[0, 0, 0]],
                "expected_store_shapes": [[1, 16, 64]],
                "expected_lhs_t_seq": [False],
                "expected_rhs_t_seq": [False],
            },
        ],
        ids=["3d_no_transpose", "single_batch"],
    )
    def test_batch_matmul_unrolls_kwargs(self, case):
        """Per-batch ``tile.load``/``tile.store`` kwargs match the broadcast/transpose plan."""
        lhs_shape = case["lhs_shape"]
        rhs_shape = case["rhs_shape"]
        out_shape = case["out_shape"]
        lhs_transpose = case["lhs_transpose"]
        rhs_transpose = case["rhs_transpose"]

        # The DSL hard-codes shapes/types so we synthesize Before via IRBuilder
        # to keep this test parametrizable across batch / transpose variants.
        span = ir.Span.unknown()
        ib = IRBuilder()
        with ib.program("main") as prog:
            incore_gvar = prog.declare_function("main_incore_0")
            prog.declare_function("main")

            with ib.function("main_incore_0", type=ir.FunctionType.InCore) as f:
                lhs = f.param("lhs", ir.TensorType(lhs_shape, DataType.FP16))
                rhs = f.param("rhs", ir.TensorType(rhs_shape, DataType.FP16))
                out_p = f.param(
                    "out_0", ir.TensorType(out_shape, DataType.FP16), direction=ir.ParamDirection.Out
                )
                f.return_type(ir.TensorType(out_shape, DataType.FP16))

                # Inferred logical lhs tile shape: same as rhs[K]/[N]; if transposed
                # in load, last two dims swap.
                def load_tile_shape(shape: list[int], transpose: bool) -> list[int]:
                    if transpose:
                        return [*shape[:-2], shape[-1], shape[-2]]
                    return shape

                lhs_tile_shape = load_tile_shape(lhs_shape, lhs_transpose)
                rhs_tile_shape = load_tile_shape(rhs_shape, rhs_transpose)

                lhs_load = tile_ops.load(
                    lhs,
                    [0] * len(lhs_shape),
                    lhs_shape,
                    target_memory=ir.MemorySpace.Mat,
                    span=span,
                )
                lhs_call = ir.Call(
                    lhs_load.op,
                    list(lhs_load.args),
                    lhs_load.kwargs,
                    ir.TileType(lhs_tile_shape, DataType.FP16, memory_space=ir.MemorySpace.Mat),
                    lhs_load.span,
                )
                lhs_tile = ib.let("lhs_tile", lhs_call)

                rhs_load = tile_ops.load(
                    rhs,
                    [0] * len(rhs_shape),
                    rhs_shape,
                    target_memory=ir.MemorySpace.Mat,
                    span=span,
                )
                rhs_call = ir.Call(
                    rhs_load.op,
                    list(rhs_load.args),
                    rhs_load.kwargs,
                    ir.TileType(rhs_tile_shape, DataType.FP16, memory_space=ir.MemorySpace.Mat),
                    rhs_load.span,
                )
                rhs_tile = ib.let("rhs_tile", rhs_call)

                bmm_op = ir.Op("tile.batch_matmul")
                out_tile = ib.let(
                    "out_tile",
                    ir.Call(bmm_op, [lhs_tile, rhs_tile], ir.TileType(out_shape, DataType.FP32), span),
                )
                out_r = ib.let(
                    "out_0",
                    tile_ops.store(
                        out_tile,
                        [0] * len(out_shape),
                        out_p,
                        atomic=int(ir.AtomicType.Add),
                    ),
                )
                ib.return_stmt(out_r)
            prog.add_function(f.get_result())

            with ib.function("main") as f:
                lhs = f.param("lhs", ir.TensorType(lhs_shape, DataType.FP16))
                rhs = f.param("rhs", ir.TensorType(rhs_shape, DataType.FP16))
                f.return_type(ir.TensorType(out_shape, DataType.FP16))
                out_v = ib.let("out_0", tensor_ops.create(out_shape, DataType.FP16))
                y = ib.let("y", ir.Call(incore_gvar, [lhs, rhs, out_v], span))
                ib.return_stmt(y)
            prog.add_function(f.get_result())
        Before = prog.get_result()

        func = self._flattened_incore(Before)
        calls = self._top_level_calls(func)
        assert [call.op.name for call in calls] == case["expected_op_seq"]

        # Each operand keeps ONE whole 2D-collapsed load; per-batch operands are
        # recovered by row slices of those whole loads. The two whole loads
        # appear first (lhs then rhs), then the per-batch slices alternate
        # lhs, rhs, lhs, rhs, ...
        load_calls = [call for call in calls if call.op.name == _OP_TILE_LOAD]
        slice_calls = [call for call in calls if call.op.name == _OP_TILE_SLICE]
        lhs_load, rhs_load = load_calls[0], load_calls[1]
        actual_lhs_load_offsets = [self._tuple_const_values(lhs_load.args[1])]
        actual_rhs_load_offsets = [self._tuple_const_values(rhs_load.args[1])]
        actual_lhs_load_shapes = [self._tuple_const_values(lhs_load.args[2])]
        actual_rhs_load_shapes = [self._tuple_const_values(rhs_load.args[2])]
        actual_lhs_t = [lhs_load.kwargs.get("transpose", False)]
        actual_rhs_t = [rhs_load.kwargs.get("transpose", False)]
        assert actual_lhs_load_offsets == case["expected_lhs_load_offsets"]
        assert actual_rhs_load_offsets == case["expected_rhs_load_offsets"]
        assert actual_lhs_load_shapes == case["expected_lhs_load_shapes"]
        assert actual_rhs_load_shapes == case["expected_rhs_load_shapes"]
        assert actual_lhs_t == case["expected_lhs_t_seq"]
        assert actual_rhs_t == case["expected_rhs_t_seq"]

        # tile.slice args: (src, shape, offset). Slices alternate lhs, rhs, ...
        actual_lhs_slice_shapes = [self._tuple_const_values(call.args[1]) for call in slice_calls[0::2]]
        actual_rhs_slice_shapes = [self._tuple_const_values(call.args[1]) for call in slice_calls[1::2]]
        actual_lhs_slice_offsets = [self._tuple_const_values(call.args[2]) for call in slice_calls[0::2]]
        actual_rhs_slice_offsets = [self._tuple_const_values(call.args[2]) for call in slice_calls[1::2]]
        assert actual_lhs_slice_offsets == case["expected_lhs_slice_offsets"]
        assert actual_rhs_slice_offsets == case["expected_rhs_slice_offsets"]
        assert actual_lhs_slice_shapes == case["expected_lhs_slice_shapes"]
        assert actual_rhs_slice_shapes == case["expected_rhs_slice_shapes"]

        store_calls = [call for call in calls if call.op.name == ir.get_op("tile.store").name]
        assert [self._tuple_const_values(call.args[1]) for call in store_calls] == case[
            "expected_store_offsets"
        ]
        assert [self._tuple_const_values(call.args[3]) for call in store_calls] == case[
            "expected_store_shapes"
        ]
        assert [call.kwargs for call in store_calls] == [{"atomic": int(ir.AtomicType.Add)}] * len(
            store_calls
        )

    def test_batch_matmul_a_trans_view_unrolls_per_batch_column_slice(self):
        """An a_trans lhs (natural load + ``tile.transpose_view``) unrolls per batch via
        column slices of the kept whole-batch view, while the natural rhs unrolls via
        row slices of its kept whole-batch load.

        Mirrors the b_trans column-slice case for the a_trans operand: the lhs
        whole-load of ``[2, 128, 16]`` collapses to 2D ``[B*K, M] = [256, 16]``, the
        ``tile.transpose_view`` is kept once as ``[16, 256]``, and each batch
        COLUMN-slices it at offset ``[0, b*K]`` to recover the ``[M, K] = [16, 128]``
        operand. The natural rhs whole-load collapses to ``[B*K, N] = [256, 64]`` and
        each batch ROW-slices it at ``[b*K, 0]`` to recover ``[K, N] = [128, 64]``. Both
        feed the per-batch ``tile.matmul``.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                lhs: pl.Tensor[[2, 128, 16], pl.FP16],
                rhs: pl.Tensor[[2, 128, 64], pl.FP16],
                out_0: pl.Out[pl.Tensor[[2, 16, 64], pl.FP16]],
            ) -> pl.Tensor[[2, 16, 64], pl.FP16]:
                lhs_tile: pl.Tile[[2, 128, 16], pl.FP16] = pl.load(
                    lhs, [0, 0, 0], [2, 128, 16], target_memory=pl.MemorySpace.Mat
                )
                lhs_view: pl.Tile[
                    [2, 16, 128],
                    pl.FP16,
                    pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.col_major),
                ] = pl.tile.transpose_view(lhs_tile)
                rhs_tile: pl.Tile[[2, 128, 64], pl.FP16] = pl.load(
                    rhs, [0, 0, 0], [2, 128, 64], target_memory=pl.MemorySpace.Mat
                )
                out_tile: pl.Tile[[2, 16, 64], pl.FP32] = pl.tile.batch_matmul(lhs_view, rhs_tile)
                out_0 = pl.store(out_tile, [0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(
                self,
                lhs: pl.Tensor[[2, 128, 16], pl.FP16],
                rhs: pl.Tensor[[2, 128, 64], pl.FP16],
            ):
                out_0 = pl.create_tensor([2, 16, 64], dtype=pl.FP16)
                _y = self.main_incore_0(lhs, rhs, out_0)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                lhs: pl.Tensor[[2, 128, 16], pl.FP16],
                rhs: pl.Tensor[[2, 128, 64], pl.FP16],
                out_0: pl.Out[pl.Tensor[[2, 16, 64], pl.FP16]],
            ) -> pl.Tensor[[2, 16, 64], pl.FP16]:
                lhs_2d: pl.Tensor[[256, 16], pl.FP16] = pl.tensor.view(lhs, [256, 16])
                lhs_tile: pl.Tile[[256, 16], pl.FP16, pl.Mem.Mat] = pl.load(
                    lhs_2d, [0, 0], [256, 16], [256, 16], target_memory=pl.Mem.Mat
                )
                lhs_view: pl.Tile[
                    [16, 256],
                    pl.FP16,
                    pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.col_major),
                ] = pl.tile.transpose_view(lhs_tile)
                rhs_2d: pl.Tensor[[256, 64], pl.FP16] = pl.tensor.view(rhs, [256, 64])
                rhs_tile: pl.Tile[[256, 64], pl.FP16, pl.Mem.Mat] = pl.load(
                    rhs_2d, [0, 0], [256, 64], [256, 64], target_memory=pl.Mem.Mat
                )
                lhs_slice_0: pl.Tile[
                    [16, 128],
                    pl.FP16,
                    pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.col_major),
                ] = pl.tile.slice(lhs_view, [16, 128], [0, 0])
                rhs_slice_0: pl.Tile[[128, 64], pl.FP16, pl.Mem.Mat] = pl.tile.slice(
                    rhs_tile, [128, 64], [0, 0]
                )
                matmul_0 = pl.tile.matmul(lhs_slice_0, rhs_slice_0)
                out_0_0 = pl.store(matmul_0, [0, 0, 0], out_0, shapes=[1, 16, 64])

                lhs_slice_1: pl.Tile[
                    [16, 128],
                    pl.FP16,
                    pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.col_major),
                ] = pl.tile.slice(lhs_view, [16, 128], [0, 128])
                rhs_slice_1: pl.Tile[[128, 64], pl.FP16, pl.Mem.Mat] = pl.tile.slice(
                    rhs_tile, [128, 64], [128, 0]
                )
                matmul_1 = pl.tile.matmul(lhs_slice_1, rhs_slice_1)
                out_0_1 = pl.store(matmul_1, [1, 0, 0], out_0_0, shapes=[1, 16, 64])
                return out_0_1

            @pl.function
            def main(
                self,
                lhs: pl.Tensor[[2, 128, 16], pl.FP16],
                rhs: pl.Tensor[[2, 128, 64], pl.FP16],
            ):
                out_0 = pl.create_tensor([2, 16, 64], dtype=pl.FP16)
                _y = self.main_incore_0(lhs, rhs, out_0)

        after_func = self._flattened_incore(Before)
        expected_func = Expected.get_function("main_incore_0")
        assert expected_func is not None
        ir.assert_structural_equal(after_func, expected_func)

    def test_batch_matmul_peels_safe_batch_only_reshape(self):
        """Regression for #1233: peel a `tile.reshape` that only reinterprets
        batch dims so `batch_matmul` reuses the upstream `tile.load` directly.

        Without peeling, the rank-4 operand fell into `ExtractBatchPage`
        Strategy 3 (slice + reshape per batch), which produced degenerate
        rank-N tiles that broke codegen for zero-valid sub-blocks.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                lhs: pl.Tensor[[1, 16, 128], pl.FP16],
                rhs: pl.Tensor[[1, 1, 128, 64], pl.FP16],
                out_0: pl.Out[pl.Tensor[[1, 1, 16, 64], pl.FP16]],
            ) -> pl.Tensor[[1, 1, 16, 64], pl.FP16]:
                lhs_3d: pl.Tile[[1, 16, 128], pl.FP16] = pl.load(
                    lhs, [0, 0, 0], [1, 16, 128], target_memory=pl.MemorySpace.Mat
                )
                lhs_tile: pl.Tile[[1, 1, 16, 128], pl.FP16] = pl.tile.reshape(lhs_3d, [1, 1, 16, 128])
                rhs_tile: pl.Tile[[1, 1, 128, 64], pl.FP16] = pl.load(
                    rhs, [0, 0, 0, 0], [1, 1, 128, 64], target_memory=pl.MemorySpace.Mat
                )
                out_tile: pl.Tile[[1, 1, 16, 64], pl.FP32] = pl.tile.batch_matmul(lhs_tile, rhs_tile)
                out_0 = pl.store(out_tile, [0, 0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(
                self,
                lhs: pl.Tensor[[1, 16, 128], pl.FP16],
                rhs: pl.Tensor[[1, 1, 128, 64], pl.FP16],
            ):
                out_0 = pl.create_tensor([1, 1, 16, 64], dtype=pl.FP16)
                _result = self.main_incore_0(lhs, rhs, out_0)

        after_func = self._flattened_incore(Before)
        op_names = [call.op.name for call in self._top_level_calls(after_func)]
        # Peeling drops the upstream `tile.reshape` (and the degenerate per-batch
        # reshape chain). The single batch then unrolls into the unified
        # whole-load + per-batch-slice form: both operands keep their whole 2D
        # load and are sliced once at [0, 0] before the matmul + store. No
        # `tile.reshape` survives.
        assert op_names == [
            _OP_TENSOR_VIEW,
            _OP_TILE_LOAD,
            _OP_TENSOR_VIEW,
            _OP_TILE_LOAD,
            _OP_TILE_SLICE,
            _OP_TILE_SLICE,
            _OP_TILE_MATMUL,
            _OP_TILE_STORE,
        ]
        assert _OP_TILE_RESHAPE not in op_names

    def test_rank3_mat_load_under_if_preserves_explicit_tile_view(self):
        """Regression for #1540: a rank>2 ``tile.load`` whose downstream
        ``tile.batch_matmul`` use is hidden inside an ``if/else`` block must
        still carry its explicit ``TileView`` (blayout=row_major,
        slayout=col_major) onto the flattened 2D load.

        The pre-scan at the top of ``TransformBody`` walks only top-level
        statements, so when the matmul lives inside an ``IfStmt`` body the
        load is not added to ``batch_matmul_only_vars`` and Strategy 1 cannot
        re-emit per-batch loads. The load instead takes the fallback rewrite
        path. Before #1540 that path computed a fresh implicit ``TileView``
        from (shape, memory_space), clobbering the ZN-layout annotation on a
        DN-source Mat load. Downstream codegen then emitted ``pto.tload
        DN→ND``, which ``pto-isa`` rejects.
        """
        T, K, N = 16, 128, 64

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                h: pl.Tensor[[T, K], pl.BF16],
                # DN-source weight: a natural Mat load of a DN tensor yields a
                # ZN (blayout=row_major, slayout=col_major) tile — the layout a
                # transposed matmul rhs operand carries.
                w: pl.Tensor[[1, K, N], pl.BF16, pl.TensorView(stride=[], layout=pl.TensorLayout.DN)],
                cond: pl.Scalar[pl.INDEX],
                out_0: pl.Out[pl.Tensor[[1, T, N], pl.FP32]],
            ) -> pl.Tensor[[1, T, N], pl.FP32]:
                lhs: pl.Tile[[T, K], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    h, [0, 0], [T, K], target_memory=pl.Mem.Mat
                )
                rhs: pl.Tile[
                    [1, K, N],
                    pl.BF16,
                    pl.Mem.Mat,
                    pl.TileView(
                        blayout=pl.TileLayout.row_major,
                        slayout=pl.TileLayout.col_major,
                    ),
                ] = pl.tile.load(w, [0, 0, 0], [1, K, N], target_memory=pl.Mem.Mat)
                # The use lives inside an if/else; the pre-scan does not see it,
                # so the fallback rewrite path runs on ``rhs``.
                if cond == 0:
                    mm0: pl.Tile[[1, T, N], pl.FP32] = pl.tile.batch_matmul(lhs, rhs)
                    out_tile = pl.yield_(mm0)
                else:
                    mm1: pl.Tile[[1, T, N], pl.FP32] = pl.tile.batch_matmul(lhs, rhs)
                    out_tile = pl.yield_(mm1)
                out_0 = pl.tile.store(out_tile, [0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(
                self,
                h: pl.Tensor[[T, K], pl.BF16],
                w: pl.Tensor[[1, K, N], pl.BF16, pl.TensorView(stride=[], layout=pl.TensorLayout.DN)],
                cond: pl.Scalar[pl.INDEX],
            ):
                out_0 = pl.create_tensor([1, T, N], dtype=pl.FP32)
                _result = self.main_incore_0(h, w, cond, out_0)

        After = passes.flatten_tile_nd_to_2d()(Before)
        after_func = After.get_function("main_incore_0")
        assert after_func is not None

        # Locate the rhs load — the ZN (slayout=col_major) Mat ``tile.load``.
        rhs_loads = [
            stmt
            for stmt in cast(ir.SeqStmts, after_func.body).stmts
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == _OP_TILE_LOAD
            and cast(ir.TileType, stmt.value.type).get_effective_tile_view().slayout
            == ir.TileLayout.col_major
        ]
        assert len(rhs_loads) == 1, (
            f"expected exactly one ZN rhs tile.load after flatten, got {len(rhs_loads)}"
        )
        rhs_load = rhs_loads[0]
        result_type = cast(ir.TileType, rhs_load.value.type)

        # Result must be 2D (rank>2 was the input).
        assert len(result_type.shape) == 2

        # Use the effective view to compare layouts robustly against
        # canonicalization (implicit views collapse to ``tile_view is None``).
        eff = result_type.get_effective_tile_view()
        assert eff.blayout == ir.TileLayout.row_major, (
            f"flattened rhs Mat tile lost NZ blayout (#1540): blayout={eff.blayout}, slayout={eff.slayout}"
        )
        assert eff.slayout == ir.TileLayout.col_major, (
            f"flattened rhs Mat tile lost NZ slayout (#1540): blayout={eff.blayout}, slayout={eff.slayout}"
        )

    def test_rank3_mat_load_fallback_preserves_explicit_tile_view_2d(self):
        """#1540 fallback path: a rank>2 Mat ``tile.load`` carrying an explicit
        ``TileView`` whose consumer is *not* ``tile.batch_matmul`` (here a
        ``tile.move``) must keep that view, with the trailing matrix layout
        intact, on the flattened 2D load.

        This complements ``test_rank3_mat_load_under_if_preserves_explicit_tile_view``
        (which routes through the batch_matmul-under-if path) by exercising the
        plain fallback rewrite branch in ``TransformBody`` at
        ``flatten_tile_nd_to_2d_pass.cpp:1616-1648``. Because the load is consumed
        by ``tile.move`` (not ``tile.batch_matmul``) it stays out of
        ``batch_matmul_only_vars``, so the ``result_tile->tile_view_.has_value()``
        branch (lines 1632-1635) fires: the pass rebuilds the result ``TileType``
        as 2D but copies ``blayout``/``slayout``/``fractal``/``pad`` from the
        source view, only replacing ``valid_shape`` with the merged 2D shape.

        The Expected ``TileType`` is derived by hand from that branch, NOT by
        snapshotting pass output:
          * shape: ``[1, 128, 64]`` merges all-but-last -> ``[1*128, 64] = [128, 64]``
          * dtype/memory_space: unchanged (``BF16`` / ``Mat``)
          * tile_view: ``valid_shape=[128, 64]`` with the source's
            ``blayout=row_major, slayout=col_major`` (and default ``fractal=512``,
            ``pad=null``, empty stride / no start_offset).
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                # DN-source weight: a natural Mat load yields a ZN tile
                # (blayout=row_major, slayout=col_major) without a swap.
                w: pl.Tensor[[1, 128, 64], pl.BF16, pl.TensorView(stride=[], layout=pl.TensorLayout.DN)],
                out_0: pl.Out[pl.Tensor[[1, 128, 64], pl.BF16]],
            ) -> pl.Tensor[[1, 128, 64], pl.BF16]:
                rhs: pl.Tile[
                    [1, 128, 64],
                    pl.BF16,
                    pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.col_major),
                ] = pl.tile.load(w, [0, 0, 0], [1, 128, 64], target_memory=pl.Mem.Mat)
                # tile.move (not batch_matmul) keeps `rhs` on the fallback path.
                moved = pl.tile.move(rhs, target_memory=pl.Mem.Left)
                out_0 = pl.tile.store(moved, [0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(
                self,
                w: pl.Tensor[[1, 128, 64], pl.BF16, pl.TensorView(stride=[], layout=pl.TensorLayout.DN)],
            ):
                out_0 = pl.create_tensor([1, 128, 64], dtype=pl.BF16)
                _result = self.main_incore_0(w, out_0)

        After = passes.flatten_tile_nd_to_2d()(Before)
        after_func = After.get_function("main_incore_0")
        assert after_func is not None

        body = cast(ir.SeqStmts, after_func.body)
        flat_load = next(
            stmt
            for stmt in body.stmts
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == _OP_TILE_LOAD
        )
        actual_type = cast(ir.TileType, flat_load.value.type)

        span = ir.Span.unknown()
        expected_view = ir.TileView(
            valid_shape=[128, 64],
            blayout=ir.TileLayout.row_major,
            slayout=ir.TileLayout.col_major,
        )
        expected_type = ir.TileType(
            [ir.ConstInt(128, DataType.INDEX, span), ir.ConstInt(64, DataType.INDEX, span)],
            DataType.BF16,
            None,
            expected_view,
            ir.MemorySpace.Mat,
        )
        # Both the Var binding and the Call result must carry the canonical 2D type.
        ir.assert_structural_equal(actual_type, expected_type)
        ir.assert_structural_equal(cast(ir.TileType, flat_load.var.type), expected_type)


# ----------------------------------------------------------------------------
# tile.batch_matmul_acc lowering
# ----------------------------------------------------------------------------


class TestFlattenTileNdTo2DBatchMatmulAcc:
    """Tests for ``tile.batch_matmul_acc`` lowering inside ``FlattenTileNdTo2D``.

    The single-batch fast path is covered end-to-end in
    ``TestNdTensorMatmulConversion`` (convert + flatten); the test below
    targets the general ``batch_count > 1`` path, which is structurally
    different (per-batch ``tile.slice`` + ``tile.matmul_acc`` +
    ``tile.assemble``, plus the Vec→Acc round-trip on the loop-carried
    accumulator).
    """

    @staticmethod
    def _build_batch_two_acc_program() -> ir.Program:
        """batch=2 tensor.matmul (init) → tensor.matmul_acc (final) → assemble.

        Constructed once and reused by the flatten-only test and the
        flatten+infer end-to-end test.
        """
        ib = IRBuilder()
        with ib.program("main") as prog:
            prog.declare_function("main_incore_0")

            with ib.function("main_incore_0", type=ir.FunctionType.InCore) as f:
                h0 = f.param("h0", ir.TensorType([2, 16, 256], DataType.BF16))
                w0 = f.param("w0", ir.TensorType([2, 64, 256], DataType.BF16))
                h1 = f.param("h1", ir.TensorType([2, 16, 256], DataType.BF16))
                w1 = f.param("w1", ir.TensorType([2, 64, 256], DataType.BF16))
                out_p = f.param(
                    "out_0",
                    ir.TensorType([2, 16, 64], DataType.FP32),
                    direction=ir.ParamDirection.Out,
                )
                f.return_type(ir.TensorType([2, 16, 64], DataType.FP32))

                acc_init = ib.let(
                    "acc_init",
                    tensor_ops.matmul(h0, w0, b_trans=True, out_dtype=DataType.FP32),
                )
                acc_final = ib.let(
                    "acc_final",
                    tensor_ops.matmul_acc(acc_init, h1, w1, b_trans=True),
                )
                out_r = ib.let("out_0", tensor_ops.assemble(out_p, acc_final, [0, 0, 0]))
                ib.return_stmt(out_r)
            prog.add_function(f.get_result())
        return prog.get_result()

    @staticmethod
    def _collect_calls_recursive(node) -> list[ir.Call]:
        """Recursively collect every ``ir.Call`` reachable from ``node``.

        Walks all container-like Stmt subtypes (SeqStmts, ScopeStmt, ForStmt,
        WhileStmt, IfStmt, EvalStmt, AssignStmt) and recurses into Expr
        positions (AssignStmt value, EvalStmt expr, control-flow conditions /
        loop bounds / iter_arg inits, nested Call args) so a Call buried
        inside an expression or condition is not missed. IR is a tree of Stmts
        with shared Var leaves; no visited-set is needed since Var/leaf nodes
        cannot contain further Calls and Stmt nesting is acyclic.
        """
        out: list[ir.Call] = []

        def walk(n):
            if isinstance(n, ir.ControlFlowBody):
                walk(n.stmts)
                for value in n.yield_values:
                    walk(value)
                return

            # Expressions
            if isinstance(n, ir.Call):
                out.append(n)
                for arg in n.args:
                    walk(arg)
                return
            if isinstance(n, ir.IterArg):
                walk(n.initValue)
                return

            # Statements
            if isinstance(n, ir.SeqStmts):
                for s in n.stmts:
                    walk(s)
            elif isinstance(n, ir.AssignStmt):
                walk(n.value)
            elif isinstance(n, ir.EvalStmt):
                walk(n.expr)
            elif isinstance(n, ir.ForStmt):
                walk(n.start)
                walk(n.stop)
                walk(n.step)
                for ia in n.iter_args:
                    walk(ia)
                walk(n.body)
            elif isinstance(n, ir.WhileStmt):
                walk(n.condition)
                for ia in n.iter_args:
                    walk(ia)
                walk(n.body)
            elif isinstance(n, ir.IfStmt):
                walk(n.condition)
                walk(n.then_body)
                walk(n.else_body)
            elif isinstance(n, ir.ScopeStmt):
                walk(n.body)

        walk(node)
        return out

    @staticmethod
    def _acc_windows(calls: list[ir.Call], packed_shape: list[int]) -> list[ir.Call]:
        """Every ``tile.slice`` that takes a window of the packed accumulator."""
        return [
            c
            for c in calls
            if c.op.name == _OP_TILE_SLICE
            and isinstance(c.args[0].type, ir.TileType)
            and _const_int_values(cast(ir.TileType, c.args[0].type).shape) == packed_shape
        ]

    @staticmethod
    def _tuple_ints(expr: ir.Expr) -> list[int]:
        return _const_int_values(cast(ir.MakeTuple, expr).elements)

    def test_batch_two_acc_packs_pages_along_columns(self):
        """batch=2 accumulator: ONE ``[M, B*N]`` Acc tile, page ``b`` at column ``b*N``.

        L0C is NZ-boxed, so box ``(r_b, c_b)`` of an ``[M, N]`` tile starts at
        ``(c_b * M/16 + r_b) * 1024`` bytes: a ROW window of a multi-block-column
        accumulator is strided, and the hardware MAD writes its destination
        compactly with no destination stride. Stacking the pages along rows
        therefore has no correct lowering at all. Packing them along COLUMNS gives
        every page the parent's full row extent, so the window's compact geometry
        and the parent's coincide.

        The producer changes shape too: it can no longer emit ``tile.matmul`` into
        a fresh Acc tile and evacuate it to Vec, because the accumulator must stay
        in the one space ``tile.matmul_acc`` accepts. It writes page ``b`` straight
        into its column window with ``tile.matmul_acc(..., init_cond=True)``, which
        folds to a plain non-accumulating ``pto.tmatmul`` at codegen.
        """
        before = self._build_batch_two_acc_program()
        after = passes.flatten_tile_nd_to_2d()(passes.convert_tensor_to_tile_ops()(before))
        fn = after.get_function("main_incore_0")
        assert fn is not None
        calls = self._collect_calls_recursive(fn.body)
        names = [c.op.name for c in calls]

        # Both batch ops are fully unrolled.
        assert _OP_TILE_BATCH_MATMUL not in names
        assert _OP_TILE_BATCH_MATMUL_ACC not in names

        # 2 producer pages + 2 consumer pages, every one of them an in-place write
        # into a window of the packed accumulator. No plain tile.matmul survives:
        # a destination-less matmul cannot write a sub-region.
        assert names.count(_OP_TILE_MATMUL) == 0, f"got call sequence {names}"
        assert names.count(_OP_TILE_MATMUL_ACC) == 4, f"got call sequence {names}"

        # Exactly one accumulator allocation, [M, B*N] = [16, 128], stated as Acc
        # here rather than left to InferTileMemorySpace so the page windows are an
        # Acc parent's windows from this pass onward.
        creates = [c for c in calls if c.op.name == _OP_TILE_CREATE]
        assert len(creates) == 1, f"expected one accumulator tile.create, got {len(creates)}"
        assert self._tuple_ints(creates[0].args[0]) == [16, 128]
        assert creates[0].kwargs.get("target_memory") == pl.MemorySpace.Acc

        # Every page window: full row extent, row origin 0, box-aligned column
        # origin -- the exact predicate GetSliceAccumulatorGeometry admits and
        # CanonicalizeTileSlice accepts as a MAD destination.
        windows = self._acc_windows(calls, [16, 128])
        assert len(windows) == 6, f"expected 2 producer + 2 consumer + 2 drain windows, got {len(windows)}"
        column_origins = set()
        for window in windows:
            assert self._tuple_ints(window.args[1]) == [16, 64]
            offset = self._tuple_ints(window.args[2])
            assert offset[0] == 0, (
                f"an accumulator window must start at row 0 and span the parent's full row "
                f"extent; got offset {offset}"
            )
            assert offset[1] % 16 == 0, f"page column origin must be box-aligned, got {offset}"
            column_origins.add(offset[1])
        assert sorted(column_origins) == [0, 64]

        # The drain is one store per page, straight out of L0C: the packed tile is
        # not the row-major collapse of the [2, 16, 64] output window, so a single
        # whole-tile store would write garbage.
        stores = [c for c in calls if c.op.name == _OP_TILE_STORE]
        assert len(stores) == 2
        assert [self._tuple_ints(s.args[1]) for s in stores] == [[0, 0, 0], [1, 0, 0]]
        assert [self._tuple_ints(s.args[3]) for s in stores] == [[1, 16, 64], [1, 16, 64]]

        # Core invariant: the accumulator never leaves Acc. The old lowering staged
        # it in Vec, which forced tile.matmul_acc's acc operand into a space only
        # the matrix unit can write.
        assert _OP_TILE_MOVE not in names, f"got call sequence {names}"

    def test_batch_two_acc_stays_in_acc_after_infer_memory(self):
        """End-to-end ``flatten + infer_tile_memory_space``: no move touches the
        accumulator.

        The previous lowering needed an *illegal* Vec->Acc repair here, because the
        producer had already evacuated the accumulator to Vec. With the pages
        packed along columns the chain is Acc from its ``tile.create`` to its
        per-page store, so the only moves left are the Mat->Left / Mat->Right
        operand moves ``tile.matmul_acc`` demands.
        """
        before = self._build_batch_two_acc_program()
        after = passes.infer_tile_memory_space()(
            passes.flatten_tile_nd_to_2d()(passes.convert_tensor_to_tile_ops()(before))
        )
        fn = after.get_function("main_incore_0")
        assert fn is not None
        calls = self._collect_calls_recursive(fn.body)
        names = [c.op.name for c in calls]

        assert _OP_TILE_BATCH_MATMUL not in names
        assert _OP_TILE_BATCH_MATMUL_ACC not in names

        creates = [c for c in calls if c.op.name == _OP_TILE_CREATE]
        assert len(creates) == 1
        assert self._tuple_ints(creates[0].args[0]) == [16, 128]
        assert creates[0].kwargs.get("target_memory") == pl.MemorySpace.Acc

        move_targets = {c.kwargs.get("target_memory") for c in calls if c.op.name == _OP_TILE_MOVE}
        assert move_targets <= {pl.MemorySpace.Left, pl.MemorySpace.Right}, (
            f"the accumulator chain must stay in Acc end to end; only the matmul operands "
            f"may be moved. Got move_targets={move_targets}"
        )

    def test_batch_two_acc_survives_canonicalize_tile_slice(self):
        """The emitted windows pass ``CanonicalizeTileSlice``'s L0C contiguity guard.

        That guard rejects a strided accumulator window with a ``ValueError``, and
        it is what turned the old row-packed lowering into a hard compile error for
        any batched accumulator wider than 16 columns. Running it here is the
        acceptance test for the packing: reaching the end without raising is the
        assertion.
        """
        before = self._build_batch_two_acc_program()
        after = passes.canonicalize_tile_slice()(
            passes.infer_tile_memory_space()(
                passes.flatten_tile_nd_to_2d()(passes.convert_tensor_to_tile_ops()(before))
            )
        )
        fn = after.get_function("main_incore_0")
        assert fn is not None
        names = [c.op.name for c in self._collect_calls_recursive(fn.body)]
        assert names.count(_OP_TILE_MATMUL_ACC) == 4, f"got call sequence {names}"

    def test_batch_two_acc_carried_through_loop_packs_columns(self):
        """A split-K accumulator carried by ``pl.range`` packs columns too, as ONE
        iter_arg.

        This is the canonical accumulator shape, and the reason the packing
        decision cannot be block-local: the ``tile.create`` is flattened in the
        outer block, long before the ``tile.batch_matmul_acc`` inside the loop is
        seen. It is also why the pages stay in a single tile rather than becoming
        one carry each -- B separate iter_args would change the loop's arity.
        """
        T, K, N = 16, 128, 64

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                h: pl.Tensor[[2, T, K], pl.BF16],
                w: pl.Tensor[[2, N, K], pl.BF16],
                out_0: pl.Out[pl.Tensor[[2, T, N], pl.FP32]],
            ) -> pl.Tensor[[2, T, N], pl.FP32]:
                acc_init = pl.tile.create([2, T, N], dtype=pl.FP32)
                for k, (acc,) in pl.range(2, init_values=(acc_init,)):
                    lhs = pl.tile.load(h, [0, 0, 0], [2, T, K], target_memory=pl.Mem.Mat)
                    rhs_load = pl.tile.load(w, [0, 0, 0], [2, N, K], target_memory=pl.Mem.Mat)
                    rhs = pl.tile.transpose_view(rhs_load)
                    acc_next = pl.tile.batch_matmul_acc(acc, lhs, rhs, k == 0)
                    acc_final = pl.yield_(acc_next)
                out_0 = pl.tile.store(acc_final, [0, 0, 0], out_0)
                return out_0

        after = passes.flatten_tile_nd_to_2d()(Before)
        fn = after.get_function("main_incore_0")
        assert fn is not None
        calls = self._collect_calls_recursive(fn.body)
        names = [c.op.name for c in calls]

        assert _OP_TILE_BATCH_MATMUL_ACC not in names
        assert names.count(_OP_TILE_MATMUL_ACC) == 2

        creates = [c for c in calls if c.op.name == _OP_TILE_CREATE]
        assert len(creates) == 1
        assert self._tuple_ints(creates[0].args[0]) == [16, 128]
        assert creates[0].kwargs.get("target_memory") == pl.MemorySpace.Acc

        # The whole packed accumulator is ONE loop carry, retyped to the 2D shape.
        body = cast(ir.SeqStmts, fn.body)
        loops = [stmt for stmt in body.stmts if isinstance(stmt, ir.ForStmt)]
        assert len(loops) == 1
        assert len(loops[0].iter_args) == 1
        carry_type = cast(ir.TileType, loops[0].iter_args[0].type)
        assert _const_int_values(carry_type.shape) == [16, 128]

        windows = self._acc_windows(calls, [16, 128])
        offsets = [self._tuple_ints(w.args[2]) for w in windows]
        assert offsets == [[0, 0], [0, 64], [0, 0], [0, 64]], (
            f"expected 2 accumulate windows + 2 drain windows at columns 0 and 64, got {offsets}"
        )

        # The init_cond predicate reaches every page: each window is the sole
        # writer of its own columns, so "overwrite instead of accumulate" applies
        # page by page. Dropping it would accumulate into an uninitialized tile on
        # the k == 0 step.
        acc_calls = [c for c in calls if c.op.name == _OP_TILE_MATMUL_ACC]
        assert all(len(c.args) == 4 for c in acc_calls), (
            f"every unrolled page must carry the init_cond predicate, got {[len(c.args) for c in acc_calls]}"
        )

        stores = [c for c in calls if c.op.name == _OP_TILE_STORE]
        assert [self._tuple_ints(s.args[1]) for s in stores] == [[0, 0, 0], [1, 0, 0]]

    def test_batch_acc_rejects_pages_that_cannot_be_column_packed(self):
        """A page width that is not a whole number of 16-column L0C blocks is
        refused, with the DSL workaround named.

        ``GetSliceAccumulatorGeometry`` silently declines such a window and
        ``InitMemRef`` falls back to row-major arithmetic, which is the wrong
        address for an NZ-boxed tile. Emitting it would be a silent miscompute, so
        the pass reports it instead.
        """
        T, K, N = 16, 64, 24

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                h: pl.Tensor[[2, T, K], pl.BF16],
                w: pl.Tensor[[2, K, N], pl.BF16],
                out_0: pl.Out[pl.Tensor[[2, T, N], pl.FP32]],
            ) -> pl.Tensor[[2, T, N], pl.FP32]:
                acc_init = pl.tile.create([2, T, N], dtype=pl.FP32)
                lhs = pl.tile.load(h, [0, 0, 0], [2, T, K], target_memory=pl.Mem.Mat)
                rhs = pl.tile.load(w, [0, 0, 0], [2, K, N], target_memory=pl.Mem.Mat)
                acc = pl.tile.batch_matmul_acc(acc_init, lhs, rhs)
                out_0 = pl.tile.store(acc, [0, 0, 0], out_0)
                return out_0

        with pytest.raises(ValueError) as excinfo:
            passes.flatten_tile_nd_to_2d()(Before)
        message = str(excinfo.value)
        assert "N=24 is not a multiple of 16" in message, message
        assert "packed along COLUMNS" in message, message
        assert "write the batch loop out in the kernel" in message, message

    def test_batch_acc_two_allocations_merged_by_control_flow_is_rejected(self):
        """Two allocating definitions joined by an ``IfStmt`` are refused here.

        One chain is one buffer: the whole packing rests on every member naming
        the same allocation. When a ``tile.create`` and a ``tile.batch_matmul``
        both root the same chain, reconciling them at the merge would need an
        L0C-to-L0C copy the ISA does not have, and row packing cannot express it
        either. Without this check the program survives to ``MemoryReuse``'s
        YieldFixup twenty passes later and dies there with an *internal* error,
        which ``.claude/rules/error-checking.md`` reserves for compiler bugs.

        The reject is unconditional on page width, and its message must offer
        the single-allocation remedy rather than the column-packing one --
        neither "keep the pages 16 wide" nor "write the batch loop out" fixes a
        second allocation.
        """
        T, K, N = 16, 128, 64

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                h: pl.Tensor[[2, T, K], pl.BF16],
                w: pl.Tensor[[2, K, N], pl.BF16],
                flag: pl.Scalar[pl.INT32],
                out_0: pl.Out[pl.Tensor[[2, T, N], pl.FP32]],
            ) -> pl.Tensor[[2, T, N], pl.FP32]:
                lhs = pl.tile.load(h, [0, 0, 0], [2, T, K], target_memory=pl.Mem.Mat)
                rhs = pl.tile.load(w, [0, 0, 0], [2, K, N], target_memory=pl.Mem.Mat)
                acc_init = pl.tile.create([2, T, N], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                if flag > 0:
                    produced = pl.tile.batch_matmul(lhs, rhs)
                    merged = pl.yield_(produced)
                else:
                    merged = pl.yield_(acc_init)
                acc = pl.tile.batch_matmul_acc(merged, lhs, rhs)
                out_0 = pl.tile.store(acc, [0, 0, 0], out_0)
                return out_0

        with pytest.raises(ValueError) as excinfo:
            passes.flatten_tile_nd_to_2d()(Before)
        message = str(excinfo.value)
        assert "allocated by 2 separate definitions" in message, message
        assert "L0C-to-L0C copy" in message, message
        assert "single allocation" in message, message
        # Geometry is irrelevant here, so neither geometry remedy may appear.
        assert "packed along COLUMNS" not in message, message
        assert "write the batch loop out in the kernel" not in message, message

    def test_batch_acc_produced_by_non_acc_op_reports_the_real_cause(self):
        """A definition that cannot write ``Acc`` is reported as such, not as packing.

        ``tile.load`` cannot write L0C at any batch size, so the same
        accumulator fails identically at batch 1. The message must name that
        cause and must not offer either batch-packing remedy -- a user who
        followed "write the batch loop out" would just hit the same wall with
        2-D operands.
        """
        T, K, N = 16, 128, 64

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                h: pl.Tensor[[2, T, K], pl.BF16],
                w: pl.Tensor[[2, K, N], pl.BF16],
                out_0: pl.Out[pl.Tensor[[2, T, N], pl.FP32]],
            ) -> pl.Tensor[[2, T, N], pl.FP32]:
                lhs = pl.tile.load(h, [0, 0, 0], [2, T, K], target_memory=pl.Mem.Mat)
                rhs = pl.tile.load(w, [0, 0, 0], [2, K, N], target_memory=pl.Mem.Mat)
                acc_init = pl.tile.load(out_0, [0, 0, 0], [2, T, N])
                acc = pl.tile.batch_matmul_acc(acc_init, lhs, rhs)
                out_0 = pl.tile.store(acc, [0, 0, 0], out_0)
                return out_0

        with pytest.raises(ValueError) as excinfo:
            passes.flatten_tile_nd_to_2d()(Before)
        message = str(excinfo.value)
        assert "produced by tile.load" in message, message
        assert "cannot write Acc (L0C) at all" in message, message
        assert "fails the same way at batch 1" in message, message
        assert "packed along COLUMNS" not in message, message

    def test_batch_acc_drained_by_move_names_the_layout_limit(self):
        """A ``tile.move`` drain is refused for the reason that actually blocks it.

        Splitting the move page-wise is easy; GATHERING the pages afterwards is
        not. A moved page keeps L0C's ``col_major``/1024 block layout, and
        ``tile.assemble`` cannot write that into the ``row_major`` vector tile
        the generic ``[B*M, N]`` collapse expects. That limit is not specific to
        accumulators -- a plain ``batch > 1`` ``tile.batch_matmul`` followed by
        any vector op fails at the same check, at every page width -- so the
        message must say so instead of blaming page granularity.
        """
        T, K, N = 16, 128, 64

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                h: pl.Tensor[[2, T, K], pl.BF16],
                w: pl.Tensor[[2, K, N], pl.BF16],
                out_0: pl.Out[pl.Tensor[[2, T, N], pl.FP32]],
            ) -> pl.Tensor[[2, T, N], pl.FP32]:
                acc_init = pl.tile.create([2, T, N], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                lhs = pl.tile.load(h, [0, 0, 0], [2, T, K], target_memory=pl.Mem.Mat)
                rhs = pl.tile.load(w, [0, 0, 0], [2, K, N], target_memory=pl.Mem.Mat)
                acc = pl.tile.batch_matmul_acc(acc_init, lhs, rhs)
                moved = pl.tile.move(acc, target_memory=pl.Mem.Vec)
                out_0 = pl.tile.store(moved, [0, 0, 0], out_0)
                return out_0

        with pytest.raises(ValueError) as excinfo:
            passes.flatten_tile_nd_to_2d()(Before)
        message = str(excinfo.value)
        assert "drained by tile.move" in message, message
        assert "keep L0C's block layout" in message, message
        assert "not specific to accumulators" in message, message

    def test_batch_acc_narrow_unaligned_pages_stay_row_packed(self):
        """A page at most 16 columns wide keeps the legacy row-packed lowering.

        Column packing needs ``M % 16 == 0``, which is stricter than row packing's
        ``B*M % 16 == 0``. A narrow page fits a single L0C block column, which
        ``CanonicalizeTileSlice`` explicitly whitelists as a legal MAD destination,
        so the row-packed form is still correct there and must keep working.
        """
        T, K, N = 8, 32, 16

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                h: pl.Tensor[[2, T, K], pl.BF16],
                w: pl.Tensor[[2, K, N], pl.BF16],
                out_0: pl.Out[pl.Tensor[[2, T, N], pl.FP32]],
            ) -> pl.Tensor[[2, T, N], pl.FP32]:
                acc_init = pl.tile.create([2, T, N], dtype=pl.FP32)
                lhs = pl.tile.load(h, [0, 0, 0], [2, T, K], target_memory=pl.Mem.Mat)
                rhs = pl.tile.load(w, [0, 0, 0], [2, K, N], target_memory=pl.Mem.Mat)
                acc = pl.tile.batch_matmul_acc(acc_init, lhs, rhs)
                out_0 = pl.tile.store(acc, [0, 0, 0], out_0)
                return out_0

        after = passes.flatten_tile_nd_to_2d()(Before)
        fn = after.get_function("main_incore_0")
        assert fn is not None
        calls = self._collect_calls_recursive(fn.body)

        creates = [c for c in calls if c.op.name == _OP_TILE_CREATE]
        assert len(creates) == 1
        assert self._tuple_ints(creates[0].args[0]) == [16, 16], (
            "an M % 16 != 0 accumulator must keep the row-packed [B*M, N] shape"
        )

        windows = self._acc_windows(calls, [16, 16])
        assert [self._tuple_ints(w.args[2]) for w in windows] == [[0, 0], [8, 0]]

        # Row packing drains as one whole-tile store, unchanged.
        stores = [c for c in calls if c.op.name == _OP_TILE_STORE]
        assert len(stores) == 1

        # The row windows above are the ONE place this pass still writes a row
        # window onto an Acc tile, and the docstring's claim that they are legal
        # rests entirely on CanonicalizeTileSlice's single-block-column
        # whitelist. Assert that directly, the way the column-packed sibling
        # test does -- otherwise widening the fallback predicate (say to
        # ``cols <= 32``) would still pass here while emitting a window the
        # guard rejects. Reaching the end without raising is the assertion.
        canonicalized = passes.canonicalize_tile_slice()(passes.infer_tile_memory_space()(after))
        canon_fn = canonicalized.get_function("main_incore_0")
        assert canon_fn is not None
        canon_names = [c.op.name for c in self._collect_calls_recursive(canon_fn.body)]
        assert canon_names.count(_OP_TILE_MATMUL_ACC) == 2, f"got call sequence {canon_names}"

    def test_singleton_batch_create_iter_arg_no_inline_move_after_flatten(self):
        """Issue #1235 regression: 3D ``pl.tile.create([1, M, N])`` carried
        through ``iter_arg`` into a batch=1 ``pl.tile.batch_matmul_acc`` must
        flatten without any inline ``tile.move`` (no cross-core Vec→Acc).
        """
        T, K, N = 16, 128, 64

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                h: pl.Tensor[[T, K], pl.BF16],
                w: pl.Tensor[[1, N, K], pl.BF16],
                out_0: pl.Out[pl.Tensor[[1, T, N], pl.FP32]],
            ) -> pl.Tensor[[1, T, N], pl.FP32]:
                acc_init = pl.tile.create([1, T, N], dtype=pl.FP32)
                for _, (acc,) in pl.range(2, init_values=(acc_init,)):
                    lhs = pl.tile.load(h, [0, 0], [T, K], target_memory=pl.Mem.Mat)
                    rhs_load = pl.tile.load(w, [0, 0, 0], [1, N, K], target_memory=pl.Mem.Mat)
                    rhs = pl.tile.transpose_view(rhs_load)
                    acc_next = pl.tile.batch_matmul_acc(acc, lhs, rhs)
                    acc_final = pl.yield_(acc_next)
                out_0 = pl.tile.store(acc_final, [0, 0, 0], out_0)
                return out_0

        after = passes.flatten_tile_nd_to_2d()(Before)
        fn = after.get_function("main_incore_0")
        assert fn is not None
        calls = self._collect_calls_recursive(fn.body)
        names = [c.op.name for c in calls]

        # batch_matmul_acc was unrolled into a single 2D matmul_acc (batch=1 fast path).
        assert _OP_TILE_BATCH_MATMUL_ACC not in names
        assert names.count(_OP_TILE_MATMUL_ACC) == 1

        # Core invariant: no Vec/Acc round-trip emitted by FlattenTileNdTo2D.
        # This is what previously triggered "cross-core move destination must
        # be Vec, Mat, Left, or Right, got Acc" in mixed CUBE/VECTOR kernels.
        assert _OP_TILE_MOVE not in names, (
            f"FlattenTileNdTo2D must not emit tile.move around the singleton "
            f"batch matmul_acc accumulator. Got call sequence: {names}"
        )

    def test_singleton_batch_create_iter_arg_acc_promoted_after_infer(self):
        """Issue #1235 end-to-end: ``flatten + infer_tile_memory_space`` promotes
        the dummy ``tile.create`` accumulator init to ``target_memory=Acc`` via
        the existing ForStmt back-propagation in ``InferTileMemorySpace``.

        Validates that the principled separation of concerns works: the dummy
        ``tile.create`` defaults to Vec at the DSL layer, flatten passes the
        shape lowering through untouched, and infer rewrites the kwarg + the
        TileView to Acc — with zero ``tile.move`` calls anywhere in the
        function body.
        """
        T, K, N = 16, 128, 64

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                h: pl.Tensor[[T, K], pl.BF16],
                w: pl.Tensor[[1, N, K], pl.BF16],
                out_0: pl.Out[pl.Tensor[[1, T, N], pl.FP32]],
            ) -> pl.Tensor[[1, T, N], pl.FP32]:
                acc_init = pl.tile.create([1, T, N], dtype=pl.FP32)
                for _, (acc,) in pl.range(2, init_values=(acc_init,)):
                    lhs = pl.tile.load(h, [0, 0], [T, K], target_memory=pl.Mem.Mat)
                    rhs_load = pl.tile.load(w, [0, 0, 0], [1, N, K], target_memory=pl.Mem.Mat)
                    rhs = pl.tile.transpose_view(rhs_load)
                    acc_next = pl.tile.batch_matmul_acc(acc, lhs, rhs)
                    acc_final = pl.yield_(acc_next)
                out_0 = pl.tile.store(acc_final, [0, 0, 0], out_0)
                return out_0

        after = passes.infer_tile_memory_space()(passes.flatten_tile_nd_to_2d()(Before))
        fn = after.get_function("main_incore_0")
        assert fn is not None
        body = cast(ir.SeqStmts, fn.body)
        top_level = [
            stmt.value
            for stmt in body.stmts
            if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
        ]
        creates = [c for c in top_level if c.op.name == _OP_TILE_CREATE]
        assert len(creates) == 1, f"expected exactly one tile.create, got {len(creates)}"
        assert creates[0].kwargs.get("target_memory") == pl.MemorySpace.Acc, (
            f"InferTileMemorySpace should back-propagate the matmul_acc Acc "
            f"requirement onto the dummy tile.create init. Got kwargs="
            f"{dict(creates[0].kwargs)}"
        )

        # No tile.move targeting Acc anywhere — the accumulator chain (create →
        # iter_arg → matmul_acc.acc) is already promoted to Acc by Phase 1
        # back-propagation, so there is no Vec→Acc move on the accumulator.
        # MoveCollector still inserts Mat→Left and Mat→Right moves on the
        # lhs/rhs operands to satisfy tile.matmul_acc's input_constraints[1,2];
        # those are unrelated to issue #1235.
        all_calls = self._collect_calls_recursive(fn.body)
        all_move_targets = [c.kwargs.get("target_memory") for c in all_calls if c.op.name == _OP_TILE_MOVE]
        assert pl.MemorySpace.Acc not in all_move_targets, (
            f"the dummy create accumulator chain must not require any Vec→Acc "
            f"move after flatten+infer (back-propagation should land the create "
            f"directly in Acc). Got move_targets={all_move_targets}"
        )


# ----------------------------------------------------------------------------
# tensor.matmul / tensor.matmul_acc → tile.batch_matmul[_acc] dispatch
# ----------------------------------------------------------------------------


class TestNdTensorMatmulConversion:
    """End-to-end test: tensor.matmul[_acc] with ND inputs lowers via batch ops."""

    def test_nd_tensor_matmul_dispatch(self):
        """tensor.matmul with 2D × 3D operand emits tile.batch_matmul (then unrolls)."""
        ib = IRBuilder()
        with ib.program("main") as prog:
            prog.declare_function("main_incore_0")

            with ib.function("main_incore_0", type=ir.FunctionType.InCore) as f:
                h = f.param("h", ir.TensorType([16, 256], DataType.BF16))
                w = f.param("w", ir.TensorType([1, 64, 256], DataType.BF16))
                out_p = f.param(
                    "out_0", ir.TensorType([16, 64], DataType.FP32), direction=ir.ParamDirection.Out
                )
                f.return_type(ir.TensorType([16, 64], DataType.FP32))

                y_acc = ib.let(
                    "y_acc",
                    tensor_ops.matmul(h, w, b_trans=True, out_dtype=DataType.FP32),
                )
                # Squeeze batch=1 result via assemble into 2D out_0.
                # Use tensor.assemble with [0, 0] offset; flatten lowers to per-batch store.
                out_r = ib.let("out_0", tensor_ops.assemble(out_p, y_acc, [0, 0, 0]))
                ib.return_stmt(out_r)
            prog.add_function(f.get_result())
        Before = prog.get_result()

        # Run conversion + flatten passes.
        after = passes.convert_tensor_to_tile_ops()(Before)
        names = []
        fn = after.get_function("main_incore_0")
        assert fn is not None
        body = cast(ir.SeqStmts, fn.body)
        for stmt in body.stmts:
            if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call):
                names.append(stmt.value.op.name)
        # ND tensor.matmul should have become tile.batch_matmul (not tile.matmul).
        assert _OP_TILE_BATCH_MATMUL in names
        assert _OP_TILE_MATMUL not in names

    def test_nd_tensor_matmul_acc_dispatch_and_flatten(self):
        """tensor.matmul_acc with 2D × 3D operand emits tile.batch_matmul_acc, then flattens.

        The acc is produced by an earlier ND tensor.matmul (which the conversion
        pass remaps to a tile.batch_matmul result) so the acc operand is already
        a TileType when matmul_acc is converted.

        End-to-end: convert + flatten leaves no batch ops and emits exactly one
        tile.matmul + one tile.matmul_acc (batch=1 fast path).
        """
        ib = IRBuilder()
        with ib.program("main") as prog:
            prog.declare_function("main_incore_0")

            with ib.function("main_incore_0", type=ir.FunctionType.InCore) as f:
                h0 = f.param("h0", ir.TensorType([16, 256], DataType.BF16))
                w0 = f.param("w0", ir.TensorType([1, 64, 256], DataType.BF16))
                h1 = f.param("h1", ir.TensorType([16, 256], DataType.BF16))
                w1 = f.param("w1", ir.TensorType([1, 64, 256], DataType.BF16))
                out_p = f.param(
                    "out_0",
                    ir.TensorType([1, 16, 64], DataType.FP32),
                    direction=ir.ParamDirection.Out,
                )
                f.return_type(ir.TensorType([1, 16, 64], DataType.FP32))

                y_acc = ib.let(
                    "y_acc",
                    tensor_ops.matmul(h0, w0, b_trans=True, out_dtype=DataType.FP32),
                )
                y_acc_2 = ib.let(
                    "y_acc_2",
                    tensor_ops.matmul_acc(y_acc, h1, w1, b_trans=True),
                )
                out_r = ib.let("out_0", tensor_ops.assemble(out_p, y_acc_2, [0, 0, 0]))
                ib.return_stmt(out_r)
            prog.add_function(f.get_result())
        Before = prog.get_result()

        after_convert = passes.convert_tensor_to_tile_ops()(Before)

        def collect_names(prog: ir.Program) -> list[str]:
            fn = prog.get_function("main_incore_0")
            assert fn is not None
            body = cast(ir.SeqStmts, fn.body)
            return [
                stmt.value.op.name
                for stmt in body.stmts
                if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
            ]

        # After conversion: ND ops dispatch to the batch variants.
        names_convert = collect_names(after_convert)
        assert _OP_TILE_BATCH_MATMUL in names_convert
        assert _OP_TILE_BATCH_MATMUL_ACC in names_convert
        assert _OP_TILE_MATMUL not in names_convert
        assert _OP_TILE_MATMUL_ACC not in names_convert

        # After flatten: batch ops disappear; one per-batch tile.matmul (from
        # batch_matmul) and one per-batch tile.matmul_acc (from batch_matmul_acc)
        # remain (batch=1 fast path).
        after_flatten = passes.flatten_tile_nd_to_2d()(after_convert)
        names_flatten = collect_names(after_flatten)
        assert _OP_TILE_BATCH_MATMUL not in names_flatten
        assert _OP_TILE_BATCH_MATMUL_ACC not in names_flatten
        assert names_flatten.count(_OP_TILE_MATMUL) == 1
        assert names_flatten.count(_OP_TILE_MATMUL_ACC) == 1

    def test_nd_tensor_matmul_acc_forwards_init_cond(self):
        """A grouped (rank-3, batch=1) ``tensor.matmul_acc`` carries ``init_cond``.

        The predicate's domain is exactly ``matmul_acc``'s own: an operand shape
        that accumulates without a predicate accumulates with one. Conversion
        routes the rank-3 call to ``tile.batch_matmul_acc``, which forwards the
        predicate to the single 2D ``tile.matmul_acc`` the batch=1 fast path
        emits — the accumulator is a whole tile there, so there is no slice and
        no per-band bookkeeping.

        ``Expected`` pins the whole lowered function, not just the predicated
        call: the accumulator must thread from the seeding ``tile.matmul`` into
        ``tile.matmul_acc``'s operand 0, the grouped ``[1, 64, 256]`` weight must
        collapse through ``tensor.view`` + ``transpose_view`` to a ``[256, 64]``
        Mat operand, and the result must stay a ``[16, 64]`` Acc tile. Only the
        trailing operand differs between the two parametrizations.

        A *runtime* predicate is used deliberately: it pins that the predicate
        arrives as a live SSA expression over ``k``, which a literal could not
        distinguish from a constant the pass invented. The literal spelling is
        covered end to end in ``tests/ut/codegen/test_matmul_init_cond.py``,
        where it must fold to a single MAD.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def main_incore_0(
                self,
                h0: pl.Tensor[[16, 256], pl.BF16],
                w0: pl.Tensor[[1, 64, 256], pl.BF16],
                h1: pl.Tensor[[16, 256], pl.BF16],
                w1: pl.Tensor[[1, 64, 256], pl.BF16],
                k: pl.Scalar[pl.INDEX],
                out_0: pl.Out[pl.Tensor[[1, 16, 64], pl.FP32]],
            ) -> pl.Tensor[[1, 16, 64], pl.FP32]:
                acc_: pl.Tensor[[1, 16, 64], pl.FP32] = pl.tensor.matmul(
                    h0, w0, b_trans=True, out_dtype=pl.FP32
                )
                acc_2: pl.Tensor[[1, 16, 64], pl.FP32] = pl.tensor.matmul_acc(
                    acc_, h1, w1, b_trans=True, init_cond=(k == 0)
                )
                out_r: pl.Tensor[[1, 16, 64], pl.FP32] = pl.tensor.assemble(out_0, acc_2, [0, 0, 0])
                return out_r

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def main_incore_0(
                self,
                h0: pl.Tensor[[16, 256], pl.BF16],
                w0: pl.Tensor[[1, 64, 256], pl.BF16],
                h1: pl.Tensor[[16, 256], pl.BF16],
                w1: pl.Tensor[[1, 64, 256], pl.BF16],
                k: pl.Scalar[pl.INDEX],
                out_0: pl.Out[pl.Tensor[[1, 16, 64], pl.FP32]],
            ) -> pl.Tensor[[1, 16, 64], pl.FP32]:
                h0_mat: pl.Tile[[16, 256], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    h0,
                    [0, 0],
                    [16, 256],
                    [16, 256],
                    target_memory=pl.Mem.Mat,
                    attrs={"__compiler_tensor_to_tile_mat_bridge": True},
                )
                w0_mat_view2d: pl.Tensor[
                    [64, 256], pl.BF16, pl.TensorView(stride=[256, 1], layout=pl.TensorLayout.ND)
                ] = pl.tensor.view(w0, [64, 256])
                w0_mat: pl.Tile[[64, 256], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    w0_mat_view2d,
                    [0, 0],
                    [64, 256],
                    [64, 256],
                    target_memory=pl.Mem.Mat,
                    attrs={"__compiler_tensor_to_tile_mat_bridge": True},
                )
                w0_mat_t: pl.Tile[
                    [256, 64],
                    pl.BF16,
                    pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.col_major),
                ] = pl.tile.transpose_view(w0_mat)
                lhs_slice_0: pl.Tile[[16, 256], pl.BF16, pl.Mem.Mat] = pl.tile.slice(
                    h0_mat, [16, 256], [0, 0]
                )
                rhs_slice_0: pl.Tile[
                    [256, 64],
                    pl.BF16,
                    pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.col_major),
                ] = pl.tile.slice(w0_mat_t, [256, 64], [0, 0])
                acc__tile: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lhs_slice_0, rhs_slice_0)
                h1_mat: pl.Tile[[16, 256], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    h1,
                    [0, 0],
                    [16, 256],
                    [16, 256],
                    target_memory=pl.Mem.Mat,
                    attrs={"__compiler_tensor_to_tile_mat_bridge": True},
                )
                w1_mat_view2d: pl.Tensor[
                    [64, 256], pl.BF16, pl.TensorView(stride=[256, 1], layout=pl.TensorLayout.ND)
                ] = pl.tensor.view(w1, [64, 256])
                w1_mat: pl.Tile[[64, 256], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    w1_mat_view2d,
                    [0, 0],
                    [64, 256],
                    [64, 256],
                    target_memory=pl.Mem.Mat,
                    attrs={"__compiler_tensor_to_tile_mat_bridge": True},
                )
                w1_mat_t: pl.Tile[
                    [256, 64],
                    pl.BF16,
                    pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.col_major),
                ] = pl.tile.transpose_view(w1_mat)
                lhs_slice_0_1: pl.Tile[[16, 256], pl.BF16, pl.Mem.Mat] = pl.tile.slice(
                    h1_mat, [16, 256], [0, 0]
                )
                rhs_slice_0_1: pl.Tile[
                    [256, 64],
                    pl.BF16,
                    pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.col_major),
                ] = pl.tile.slice(w1_mat_t, [256, 64], [0, 0])
                # The forwarded predicate — the whole point of the test. Without
                # the forwarding this is a 3-operand call, and the k == 0 step
                # would accumulate into an uninitialized accumulator.
                acc__tile_1: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul_acc(
                    acc__tile, lhs_slice_0_1, rhs_slice_0_1, k == 0
                )
                out_0__tile: pl.Tensor[[1, 16, 64], pl.FP32] = pl.tile.store(
                    acc__tile_1, [0, 0, 0], out_0, [1, 16, 64]
                )
                return out_0__tile

        After = passes.flatten_tile_nd_to_2d()(passes.convert_tensor_to_tile_ops()(Before))
        ir.assert_structural_equal(After, Expected)


# ----------------------------------------------------------------------------
# Regression coverage for #1278 — TileType memory_space presence mismatch on
# print/parse roundtrip after auto-flatten of a Mat tile.load.
#
# Why CI didn't catch the original issue:
#   The bug requires a rank>2 ``tile.load`` with ``target_memory=Mat`` whose
#   result is NOT exclusively consumed by ``tile.batch_matmul[_acc]``. When the
#   var is in ``batch_matmul_only_vars`` (every existing test's pattern), the
#   ``FlattenTileNdTo2D`` pass skips Form A construction and lets Strategy 1
#   reconstruct per-batch loads instead. Layered on top of that,
#   ``OpRegistry::Create`` already backfills ``memory_space`` from the
#   ``target_memory`` kwarg via ``set_output_memory_from_kwarg``
#   (issue #553's fix), so even when Form A fires it reads a coherent
#   ``result_tile->memory_space_``. The dormant scenario surfaces only when a
#   future pass / IRBuilder bypasses ``OpRegistry::Create`` for tile.load
#   construction.
#
# The tests below close the structural coverage gap. Both go through the
# public ``OpRegistry::Create`` path and so cannot probe the deducer in
# isolation — they assert the end-to-end invariant (target_memory in,
# coherent canonical TileType out) and exercise the previously-uncovered
# Form A construction in ``FlattenTileNdTo2D`` under the autouse
# ``RoundtripInstrument``.
# ----------------------------------------------------------------------------


class TestFlattenTileNdTo2DMatLoadRoundtrip:
    """Layered regression coverage for #1278."""

    @pytest.mark.parametrize(
        "target_memory",
        [pl.Mem.Mat, pl.Mem.Vec],
    )
    def test_tile_load_emits_coherent_memory_space(self, target_memory):
        """``tile.load`` result type's ``memory_space`` must match ``target_memory``.

        End-to-end op-creation invariant. The call goes through
        ``tile_ops.load`` -> ``ir.create_op_call`` -> ``OpRegistry::Create``,
        so it exercises the full public construction path. Two layers protect
        this invariant: ``DeduceTileLoadType`` (passes ``target_memory_opt``
        into the ``TileType`` constructor) and ``OpRegistry::Create``'s
        ``set_output_memory_from_kwarg`` backfill. Either alone is sufficient
        for the assertion to hold, so this test fires only if BOTH layers
        regress simultaneously — the deducer self-consistency invariant
        cannot be probed in isolation through this Python entry point.
        """
        x_var = ir.Var("x", ir.TensorType([16, 128], DataType.FP16), ir.Span.unknown())
        call = tile_ops.load(x_var, [0, 0], [16, 128], target_memory=target_memory)
        result = cast(ir.TileType, call.type)
        assert result.memory_space == target_memory
        # Canonical encoding: the implicit Mat-style / Vec-style tile_view
        # collapses to None. Any future change that lets the explicit Mat
        # tile_view linger here would re-introduce the asymmetry between
        # what the printer emits (annotation only) and what the re-parser
        # rebuilds (explicit tile_view).
        assert result.tile_view is None

    def test_rank3_mat_load_consumed_by_move_roundtrips(self):
        """Rank-3 Mat ``tile.load`` -> ``tile.move`` exercises the Form A path.

        The autouse ``pass_verification_context`` fixture (see
        ``tests/ut/conftest.py``) wraps every pass execution with
        ``RoundtripInstrument``, which prints the post-pass IR, re-parses it,
        and asserts structural equality. ``tile.move`` (rather than
        ``tile.batch_matmul``) keeps ``x_mat`` out of
        ``batch_matmul_only_vars`` so the rank>2 Form A construction at
        ``flatten_tile_nd_to_2d_pass.cpp:1523-1526`` is the active branch — the
        scenario the issue reports.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[1, 16, 128], pl.FP16],
                out_0: pl.Out[pl.Tensor[[1, 16, 128], pl.FP16]],
            ) -> pl.Tensor[[1, 16, 128], pl.FP16]:
                x_mat = pl.tile.load(x, [0, 0, 0], [1, 16, 128], target_memory=pl.Mem.Mat)
                x_left = pl.tile.move(x_mat, target_memory=pl.Mem.Left)
                out_0 = pl.tile.store(x_left, [0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(self, x: pl.Tensor[[1, 16, 128], pl.FP16]):
                out_0 = pl.create_tensor([1, 16, 128], dtype=pl.FP16)
                _y = self.main_incore_0(x, out_0)

        # The autouse fixture supplies RoundtripInstrument; this call would
        # raise ``[RoundtripInstrument] Structural equality failed after pass
        # 'FlattenTileNdTo2D'`` if the post-pass IR did not round-trip.
        After = passes.flatten_tile_nd_to_2d()(Before)

        after_func = After.get_function("main_incore_0")
        assert after_func is not None
        body = cast(ir.SeqStmts, after_func.body)
        flat_load = next(
            stmt
            for stmt in body.stmts
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == _OP_TILE_LOAD
        )
        flat_var_type = cast(ir.TileType, flat_load.var.type)
        flat_call_type = cast(ir.TileType, flat_load.value.type)

        # Form A's flat_tile_type — both Var and Call must share the canonical
        # 2D encoding for Mat (issue #1278 specifically reported this
        # asymmetry on print/parse roundtrip).
        assert flat_var_type.shape == [16, 128]
        assert flat_var_type.memory_space == ir.MemorySpace.Mat
        assert flat_var_type.tile_view is None
        assert flat_call_type.memory_space == flat_var_type.memory_space
        assert flat_call_type.tile_view == flat_var_type.tile_view

    def test_rank3_mat_load_materializes_2d_tensor_view(self):
        """Natural NZ Mat loads collapse the GM tensor in IR via tensor.view."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[2, 16, 128], pl.FP16],
                out_0: pl.Out[pl.Tensor[[2, 16, 128], pl.FP16]],
            ) -> pl.Tensor[[2, 16, 128], pl.FP16]:
                x_mat = pl.tile.load(x, [1, 0, 0], [1, 16, 128], target_memory=pl.Mem.Mat)
                x_left = pl.tile.move(x_mat, target_memory=pl.Mem.Left)
                out_0 = pl.tile.store(x_left, [1, 0, 0], out_0)
                return out_0

        After = passes.flatten_tile_nd_to_2d()(Before)
        after_func = After.get_function("main_incore_0")
        assert after_func is not None
        body = cast(ir.SeqStmts, after_func.body)

        view_stmt = next(
            stmt
            for stmt in body.stmts
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == _OP_TENSOR_VIEW
        )
        view_type = cast(ir.TensorType, view_stmt.var.type)
        assert view_type.shape == [32, 128]

        flat_load = next(
            stmt
            for stmt in body.stmts
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == _OP_TILE_LOAD
        )
        load_call = cast(ir.Call, flat_load.value)
        load_source = cast(ir.Var, load_call.args[0])
        assert load_source.unique_id == view_stmt.var.unique_id
        offsets = cast(ir.MakeTuple, load_call.args[1])
        shapes = cast(ir.MakeTuple, load_call.args[2])
        valid_shape = cast(ir.MakeTuple, load_call.args[3])
        assert _const_int_values(offsets.elements) == [16, 0]
        assert _const_int_values(shapes.elements) == [16, 128]
        assert _const_int_values(valid_shape.elements) == [16, 128]

    @pytest.mark.parametrize("distributed", [False, True])
    def test_rank3_mat_load_preserves_partial_source_view(self, distributed: bool):
        """Compiler-generated 2D aliases preserve partial validity and tensor kind."""
        span = ir.Span.unknown()
        source_view = ir.TensorView(
            stride=[
                ir.ConstInt(2048, DataType.INDEX, span),
                ir.ConstInt(128, DataType.INDEX, span),
                ir.ConstInt(1, DataType.INDEX, span),
            ],
            layout=ir.TensorLayout.ND,
            valid_shape=[
                ir.ConstInt(1, DataType.INDEX, span),
                ir.ConstInt(16, DataType.INDEX, span),
                ir.ConstInt(128, DataType.INDEX, span),
            ],
        )
        source_type_cls = ir.DistributedTensorType if distributed else ir.TensorType
        source_type = source_type_cls(
            [
                ir.ConstInt(2, DataType.INDEX, span),
                ir.ConstInt(16, DataType.INDEX, span),
                ir.ConstInt(128, DataType.INDEX, span),
            ],
            DataType.FP16,
            None,
            source_view,
        )

        ib = IRBuilder()
        with ib.function("main_incore_0", type=ir.FunctionType.InCore) as f:
            x = f.param("x", source_type)
            loaded = ib.let(
                "x_mat",
                tile_ops.load(
                    x,
                    [0, 0, 0],
                    [1, 16, 128],
                    [1, 16, 128],
                    target_memory=ir.MemorySpace.Mat,
                ),
            )
            f.return_type(loaded.type)
            ib.return_stmt(loaded)

        Before = ir.Program([f.get_result()], "partial_source_view", span)
        After = passes.flatten_tile_nd_to_2d()(Before)
        func = After.get_function("main_incore_0")
        assert func is not None
        body = cast(ir.SeqStmts, func.body)
        view_stmt = next(
            stmt
            for stmt in body.stmts
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == _OP_TENSOR_VIEW
        )
        view_type = cast(ir.TensorType, view_stmt.var.type)
        assert isinstance(view_stmt.value, ir.Call)
        assert len(view_stmt.value.args) == 3
        assert isinstance(view_type, ir.DistributedTensorType) is distributed
        assert view_type.shape == [32, 128]
        assert view_type.tensor_view is not None
        assert view_type.tensor_view.valid_shape == [16, 128]


# ----------------------------------------------------------------------------
# Standalone N-D tile.transpose lowering (#1651)
# ----------------------------------------------------------------------------


class TestFlattenTileNdTo2DStandaloneTranspose:
    """A standalone >2D ``tile.transpose`` (last-two-axes swap with leading batch
    dims) lowers to per-batch 2D ``tile.transpose`` calls.

    Regression for #1651. High-level transposes arrive in the 3-arg form (no
    scratch); this pass is the sole owner of pto.ttrans scratch materialization,
    emitting the codegen-ready 4-arg form for both 2D and per-page >2D transposes.
    """

    @staticmethod
    def _all_calls(func: ir.Function) -> list[ir.Call]:
        """Collect every ``AssignStmt`` call value in the (flat) function body."""
        body = cast(ir.SeqStmts, func.body)
        return [
            stmt.value
            for stmt in body.stmts
            if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
        ]

    @pytest.mark.parametrize(
        "shape, dtype, message",
        [
            ([1, 0, 8], DataType.FP32, "must be positive"),
            ([1, 8, 0], DataType.FP32, "must be positive"),
            ([1, -1, 8], DataType.FP32, "must be positive"),
            ([1, 8, -1], DataType.FP32, "must be positive"),
            ([1, 16, 8], DataType.INT64, "requires a 1-, 2-, or 4-byte element type"),
            ([1, (1 << 63) - 1, 1], DataType.FP32, "overflow.*scratch row alignment"),
            ([1, 1, 1 << 59], DataType.FP32, "overflow.*scratch page elements"),
            ([1 << 59, 1, 1], DataType.FP32, "overflow.*scratch pool rows"),
            ([1, 1, 1 << 57], DataType.FP32, "overflow.*scratch pool bytes"),
        ],
    )
    def test_nd_transpose_rejects_invalid_workspace(self, shape, dtype, message):
        """Reject invalid or overflowing workspaces before unrolling the batches."""
        ib = IRBuilder()
        with ib.function("main_incore_0", type=ir.FunctionType.InCore) as f:
            source = f.param("x", ir.TileType(shape, dtype))
            result = ib.let("result", tile_ops.transpose(source, 1, 2))
            f.return_type(result.type)
            ib.return_stmt(result)
        before = ir.Program([f.get_result()], "invalid_transpose_workspace", ir.Span.unknown())

        with pytest.raises(ValueError, match=message):
            passes.flatten_tile_nd_to_2d()(before)

    @pytest.mark.parametrize(
        "dtype, rows, cols, scratch_page_rows",
        [
            (DataType.FP32, 24, 8, 32),
            (DataType.FP32, 8, 8, 16),
            (DataType.FP32, 16, 8, 16),
            (DataType.FP32, 24, 24, 32),
            (DataType.FP16, 16, 16, 32),
            (DataType.FP16, 32, 16, 64),
            (DataType.FP16, 32, 32, 32),
            (DataType.INT8, 48, 32, 64),
        ],
    )
    def test_nd_transpose_scratch_pages_cover_isa_workspace(self, dtype, rows, cols, scratch_page_rows):
        """Keep source-shaped views while reserving non-overlapping ISA workspaces."""
        batches = 4
        Before = _build_before_nd(
            [("x", [batches, rows, cols])],
            [batches, cols, rows],
            dtype,
            lambda _ib, tiles: tile_ops.transpose(tiles[0], 1, 2),
        )
        After = passes.flatten_tile_nd_to_2d()(Before)
        func = After.get_function("main_incore_0")
        assert func is not None
        definitions = {
            stmt.var.unique_id: stmt.value
            for stmt in cast(ir.SeqStmts, func.body).stmts
            if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
        }
        transposes = [call for call in definitions.values() if call.op.name == _OP_TILE_TRANSPOSE]
        assert len(transposes) == batches
        pool_id = None
        for batch, transpose in enumerate(transposes):
            source = cast(ir.TileType, transpose.args[0].type)
            scratch = cast(ir.Var, transpose.args[3])
            assert cast(ir.TileType, scratch.type).shape == source.shape == [rows, cols]
            assert cast(ir.TileType, transpose.type).shape == [cols, rows]
            scratch_slice = definitions[scratch.unique_id]
            assert scratch_slice.op.name == _OP_TILE_SLICE
            assert _const_int_values(cast(ir.MakeTuple, scratch_slice.args[1]).elements) == [rows, cols]
            assert _const_int_values(cast(ir.MakeTuple, scratch_slice.args[2]).elements) == [
                batch * scratch_page_rows,
                0,
            ]
            pool = cast(ir.Var, scratch_slice.args[0])
            assert pool_id is None or pool.unique_id == pool_id
            pool_id = pool.unique_id
            assert cast(ir.TileType, pool.type).shape == [batches * scratch_page_rows, cols]

    def test_nd_transpose_unrolls_to_2d_transposes(self):
        """``transpose([2,3,8], 1, 2) -> [2,8,3]`` unrolls into 2 per-batch 2D transposes.

        The trailing dim is 8 (32-byte aligned for FP32: 8 * 4 = 32) so the
        per-page source/scratch tiles need no padding — this exercises the plain
        (non-padded) unroll path of ``LowerNdTranspose``. A 32-byte-misaligned
        trailing dim (e.g. 4) would instead route through the padded path
        (extra create+assemble per batch); that is covered separately.

        The program class is uniquely named (not ``Before``) on purpose: many
        tests in this file declare a class named ``Before``, and ``@pl.program``
        resolves the class body via ``inspect.getsource`` by name — duplicate
        names can make it compile the wrong class, so the assertions below would
        silently validate an unrelated program.
        """

        @pl.program
        class ProgNdTransUnroll:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[2, 3, 8], pl.FP32],
                out_0: pl.Out[pl.Tensor[[2, 8, 3], pl.FP32]],
            ) -> pl.Tensor[[2, 8, 3], pl.FP32]:
                x_tile: pl.Tile[[2, 3, 8], pl.FP32] = pl.tile.load(x, [0, 0, 0], [2, 3, 8])
                xt_tile: pl.Tile[[2, 8, 3], pl.FP32] = pl.transpose(x_tile, axis1=1, axis2=2)
                out_0: pl.Tensor[[2, 8, 3], pl.FP32] = pl.tile.store(xt_tile, [0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(self, x: pl.Tensor[[2, 3, 8], pl.FP32]):
                out_0: pl.Tensor[[2, 8, 3], pl.FP32] = pl.create_tensor([2, 8, 3], dtype=pl.FP32)
                _y: pl.Tensor[[2, 8, 3], pl.FP32] = self.main_incore_0(x, out_0)

        after = passes.flatten_tile_nd_to_2d()(ProgNdTransUnroll)
        after_func = after.get_function("main_incore_0")
        assert after_func is not None
        calls = self._all_calls(after_func)

        # Every emitted tile.transpose must be a genuine 2D transpose: the
        # input page [A=3, B=8] -> [B=8, A=3], so input/tmp ranks agree (2 == 2).
        transposes = [c for c in calls if c.op.name == _OP_TILE_TRANSPOSE]
        assert len(transposes) == 2, f"expected 2 per-batch transposes, got {len(transposes)}"
        for t in transposes:
            in_type = cast(ir.TileType, t.args[0].type)
            tmp_type = cast(ir.TileType, t.args[3].type)
            res_type = cast(ir.TileType, t.type)
            assert in_type.shape == [3, 8]
            assert tmp_type.shape == [3, 8]
            assert res_type.shape == [8, 3]

        # Non-padded path: exactly one tile.assemble per batch (no per-batch
        # padding copy), assembling each [8, 3] page into the merged flat output
        # [batch*B, A] = [2*8, 3] = [16, 3].
        assembles = [c for c in calls if c.op.name == ir.get_op("tile.assemble").name]
        assert len(assembles) == 2
        final_out_type = cast(ir.TileType, assembles[-1].type)
        assert final_out_type.shape == [16, 3]

    def test_2d_transpose_materializes_scratch(self):
        """A 2D ``transpose([3,8], 0, 1) -> [8,3]`` gains its pto.ttrans scratch here.

        Scratch ownership moved into this pass (#1651): the 3-arg high-level
        transpose becomes a 4-arg codegen-ready form, preceded by a tile.create
        whose shape matches the SOURCE page [3, 8] (not the transposed output).
        """

        @pl.program
        class ProgTwoDTransScratch:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[3, 8], pl.FP32],
                out_0: pl.Out[pl.Tensor[[8, 3], pl.FP32]],
            ) -> pl.Tensor[[8, 3], pl.FP32]:
                x_tile: pl.Tile[[3, 8], pl.FP32] = pl.tile.load(x, [0, 0], [3, 8])
                xt_tile: pl.Tile[[8, 3], pl.FP32] = pl.transpose(x_tile, axis1=0, axis2=1)
                out_0: pl.Tensor[[8, 3], pl.FP32] = pl.tile.store(xt_tile, [0, 0], out_0)
                return out_0

            @pl.function
            def main(self, x: pl.Tensor[[3, 8], pl.FP32]):
                out_0: pl.Tensor[[8, 3], pl.FP32] = pl.create_tensor([8, 3], dtype=pl.FP32)
                _y: pl.Tensor[[8, 3], pl.FP32] = self.main_incore_0(x, out_0)

        after = passes.flatten_tile_nd_to_2d()(ProgTwoDTransScratch)
        after_func = after.get_function("main_incore_0")
        assert after_func is not None
        calls = self._all_calls(after_func)

        transposes = [c for c in calls if c.op.name == _OP_TILE_TRANSPOSE]
        assert len(transposes) == 1, f"expected 1 transpose, got {len(transposes)}"
        t = transposes[0]
        # Codegen-ready 4-arg form with a materialized scratch operand.
        assert len(t.args) == 4
        in_type = cast(ir.TileType, t.args[0].type)
        scratch_type = cast(ir.TileType, t.args[3].type)
        res_type = cast(ir.TileType, t.type)
        assert in_type.shape == [3, 8]
        assert scratch_type.shape == [3, 8]  # scratch matches SOURCE, not output
        assert res_type.shape == [8, 3]

        # The scratch is a freshly created tile (shape == source page).
        creates = [c for c in calls if c.op.name == _OP_TILE_CREATE]
        assert any(cast(ir.TileType, c.type).shape == [3, 8] for c in creates)

    def test_batch_axis_transpose_rejected(self):
        """Transposing a batch axis (axes not {ndim-2, ndim-1}) is a clear user error."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[2, 3, 4], pl.FP32],
                out_0: pl.Out[pl.Tensor[[3, 2, 4], pl.FP32]],
            ) -> pl.Tensor[[3, 2, 4], pl.FP32]:
                x_tile: pl.Tile[[2, 3, 4], pl.FP32] = pl.tile.load(x, [0, 0, 0], [2, 3, 4])
                xt_tile: pl.Tile[[3, 2, 4], pl.FP32] = pl.transpose(x_tile, axis1=0, axis2=1)
                out_0: pl.Tensor[[3, 2, 4], pl.FP32] = pl.tile.store(xt_tile, [0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(self, x: pl.Tensor[[2, 3, 4], pl.FP32]) -> pl.Tensor[[3, 2, 4], pl.FP32]:
                out_0: pl.Tensor[[3, 2, 4], pl.FP32] = pl.create_tensor([3, 2, 4], dtype=pl.FP32)
                y: pl.Tensor[[3, 2, 4], pl.FP32] = self.main_incore_0(x, out_0)
                return y

        with pytest.raises(ValueError, match=r"only last-two-axes tile\.transpose"):
            passes.flatten_tile_nd_to_2d()(Before)


def _collect_def_use(fn) -> tuple[set[int], set[int], list[tuple[ir.Var, str]]]:
    """Collect def/use sets and tile.load bindings of a function body.

    Uses the stable ``Var.unique_id`` as identity (NOT ``name_hint``, which this
    pass can repeat across distinct SSA values, e.g. ``lhs_load_0``). Returns:

    - ``defined``: ``unique_id`` of every bound Var — params, ``AssignStmt`` LHS,
      loop vars, iter-arg vars, and loop/if return vars (recursively).
    - ``used``: ``unique_id`` of every Var referenced in an expression position
      (call args, yields, returns, conditions, loop bounds, iter-arg inits),
      recursing into nested ``ScopeStmt``/``ForStmt``/``WhileStmt``/``IfStmt`` bodies.
    - ``loads``: ``(bound_var, source_tensor_name)`` for each ``tile.load``.
    """
    defined: set[int] = set()
    used: set[int] = set()
    loads: list[tuple[ir.Var, str]] = []
    view_sources: dict[int, str] = {}

    def use_expr(expr) -> None:
        if isinstance(expr, ir.Var):
            used.add(expr.unique_id)
        elif isinstance(expr, ir.MakeTuple):
            for e in expr.elements:
                use_expr(e)
        elif isinstance(expr, ir.Call):
            for a in expr.args:
                use_expr(a)

    def walk_loop(node) -> None:
        # ForStmt / WhileStmt: bind the loop var (for) + iter-arg vars + return
        # vars; collect bound / init / condition uses; recurse into the body.
        if isinstance(node, ir.ForStmt):
            defined.add(node.loop_var.unique_id)
            use_expr(node.start)
            use_expr(node.stop)
            use_expr(node.step)
        else:
            use_expr(node.condition)
        for ia in node.iter_args:
            defined.add(ia.unique_id)
            use_expr(ia.initValue)
        for rv in node.return_vars:
            defined.add(rv.unique_id)
        walk(node.body)

    def walk_leaf(node) -> None:
        # assignments, returns, yields and evaluations.
        if isinstance(node, ir.AssignStmt):
            defined.add(node.var.unique_id)
            if isinstance(node.value, ir.Call) and node.value.op.name == _OP_TENSOR_VIEW:
                src = node.value.args[0]
                if isinstance(src, ir.Var):
                    view_sources[node.var.unique_id] = view_sources.get(src.unique_id, src.name_hint)
            elif isinstance(node.value, ir.Call) and node.value.op.name == _OP_TILE_LOAD:
                src = node.value.args[0]
                if isinstance(src, ir.Var):
                    loads.append((node.var, view_sources.get(src.unique_id, src.name_hint)))
                else:
                    loads.append((node.var, "<expr>"))
            use_expr(node.value)
        elif isinstance(node, ir.ReturnStmt):
            for v in node.value:
                use_expr(v)
        elif isinstance(node, ir.EvalStmt):
            use_expr(node.expr)

    def walk(node) -> None:
        if node is None:
            return
        if isinstance(node, ir.ControlFlowBody):
            walk(node.stmts)
            for value in node.yield_values:
                use_expr(value)
        elif isinstance(node, ir.SeqStmts):
            for s in node.stmts:
                walk(s)
        elif isinstance(node, ir.ScopeStmt):
            walk(node.body)
        elif isinstance(node, (ir.ForStmt, ir.WhileStmt)):
            walk_loop(node)
        elif isinstance(node, ir.IfStmt):
            for rv in node.return_vars:
                defined.add(rv.unique_id)
            use_expr(node.condition)
            walk(node.then_body)
            walk(node.else_body)
        else:
            walk_leaf(node)

    for p in fn.params:
        defined.add(p.unique_id)
    walk(fn.body)
    return defined, used, loads


class TestFlattenTileNdTo2DSharedBatchMatmulOperand:
    """A ``tile.batch_matmul`` operand shared by multiple matmuls must not be
    left behind as a dead ``tile.load`` once Strategy 1 re-emits per-matmul loads,
    and a shared operand also consumed inside a nested block must NOT be dropped.

    Regression for the SwiGLU / gate-up FFN pattern: the activation ``X`` is the
    common LHS of both the gate (``X@W1``) and up (``X@W3``) matmuls, so its load
    has ``use_count == 2``. The skip-load pre-scan previously only dropped
    single-use operands, leaving the shared ``X`` load dangling as dead code — a
    wasted MTE2 load that survives into the generated matmul kernel and reuses a
    live weight buffer, serializing it on the load pipeline.
    """

    def test_shared_lhs_load_not_left_dead(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[1, 16, 128], pl.INT8],
                w1: pl.Tensor[[1, 64, 128], pl.INT8],
                w3: pl.Tensor[[1, 64, 128], pl.INT8],
                gate__out: pl.Out[pl.Tensor[[1, 16, 64], pl.INT32]],
                up__out: pl.Out[pl.Tensor[[1, 16, 64], pl.INT32]],
            ) -> tuple[pl.Tensor[[1, 16, 64], pl.INT32], pl.Tensor[[1, 16, 64], pl.INT32]]:
                # x_mat is the SHARED LHS of both matmuls (use_count == 2).
                x_mat: pl.Tile[[1, 16, 128], pl.INT8, pl.Mem.Mat] = pl.load(
                    x, [0, 0, 0], [1, 16, 128], [1, 16, 128], target_memory=pl.Mem.Mat
                )
                w1_load: pl.Tile[[1, 64, 128], pl.INT8, pl.Mem.Mat] = pl.load(
                    w1, [0, 0, 0], [1, 64, 128], [1, 64, 128], target_memory=pl.Mem.Mat
                )
                w1_mat = pl.tile.transpose_view(w1_load)
                w3_load: pl.Tile[[1, 64, 128], pl.INT8, pl.Mem.Mat] = pl.load(
                    w3, [0, 0, 0], [1, 64, 128], [1, 64, 128], target_memory=pl.Mem.Mat
                )
                w3_mat = pl.tile.transpose_view(w3_load)
                gate__tile = pl.tile.batch_matmul(x_mat, w1_mat)
                up__tile = pl.tile.batch_matmul(x_mat, w3_mat)
                gate__store = pl.store(gate__tile, [0, 0, 0], gate__out)
                up__store = pl.store(up__tile, [0, 0, 0], up__out)
                return gate__store, up__store

            @pl.function
            def main(
                self,
                x: pl.Tensor[[1, 16, 128], pl.INT8],
                w1: pl.Tensor[[1, 64, 128], pl.INT8],
                w3: pl.Tensor[[1, 64, 128], pl.INT8],
            ):
                gate__out = pl.create_tensor([1, 16, 64], dtype=pl.INT32, layout=pl.TensorLayout.ND)
                up__out = pl.create_tensor([1, 16, 64], dtype=pl.INT32, layout=pl.TensorLayout.ND)
                _result = self.main_incore_0(x, w1, w3, gate__out, up__out)

        after = passes.flatten_tile_nd_to_2d()(Before)
        fn = after.get_function("main_incore_0")
        assert fn is not None

        _defined, used, loads = _collect_def_use(fn)

        # 1. No tile.load result is dead: every load is consumed downstream. Under
        #    the unified whole-load + per-batch-slice model the shared `x_mat`
        #    load is consumed by the per-matmul `tile.slice`s, so it must not be
        #    left dead. Identity is by Var.unique_id.
        dead = [v.name_hint for v, _ in loads if v.unique_id not in used]
        assert not dead, f"dead tile.load(s) left after flatten: {dead}"

        # 2. The shared activation X keeps a SINGLE whole load that is consumed by
        #    both matmuls via `tile.slice` (one slice each) — NOT re-emitted per
        #    matmul, and NOT left as a dead extra load.
        x_loads = [v for v, src in loads if src == "x"]
        assert len(x_loads) == 1, (
            f"expected 1 shared x load, got {len(x_loads)}: {[v.name_hint for v in x_loads]}"
        )
        assert x_loads[0].unique_id in used, "shared x load is not consumed (left dead)"

        # 3. Every tile op is flattened to 2D.
        for call in _tile_calls(fn.body):
            assert len(cast(ir.TileType, call.type).shape) == 2

    def test_shared_operand_with_nested_use_not_dropped(self):
        """A batch_matmul operand also used inside a nested loop must NOT be skipped.

        The skip pre-scan counts only top-level uses; if it ignored nested uses,
        the new shared-operand rule would drop ``x_mat``'s load even though the
        nested ``tile.batch_matmul`` (lowered via Strategy 2 -> ``tile.slice(x_mat)``)
        still references it, leaving a dangling Var. The fix counts uses
        recursively and only skips a load with no nested use.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[1, 16, 128], pl.INT8],
                w1: pl.Tensor[[1, 64, 128], pl.INT8],
                gate__out: pl.Out[pl.Tensor[[1, 16, 64], pl.INT32]],
            ) -> pl.Tensor[[1, 16, 64], pl.INT32]:
                # x_mat is a top-level batch_matmul operand AND reused inside the loop.
                x_mat: pl.Tile[[1, 16, 128], pl.INT8, pl.Mem.Mat] = pl.load(
                    x, [0, 0, 0], [1, 16, 128], [1, 16, 128], target_memory=pl.Mem.Mat
                )
                w1_load: pl.Tile[[1, 64, 128], pl.INT8, pl.Mem.Mat] = pl.load(
                    w1, [0, 0, 0], [1, 64, 128], [1, 64, 128], target_memory=pl.Mem.Mat
                )
                w1_mat = pl.tile.transpose_view(w1_load)
                acc_init = pl.tile.batch_matmul(x_mat, w1_mat)  # top-level use
                for _i, (acc,) in pl.range(2, init_values=(acc_init,)):
                    # Nested use of x_mat / w1_mat: accumulate into the carried Acc tile.
                    acc2 = pl.tile.batch_matmul_acc(acc, x_mat, w1_mat)
                    acc = pl.yield_(acc2)
                return pl.store(acc, [0, 0, 0], gate__out)

            @pl.function
            def main(
                self,
                x: pl.Tensor[[1, 16, 128], pl.INT8],
                w1: pl.Tensor[[1, 64, 128], pl.INT8],
            ):
                gate__out = pl.create_tensor([1, 16, 64], dtype=pl.INT32, layout=pl.TensorLayout.ND)
                _result = self.main_incore_0(x, w1, gate__out)

        after = passes.flatten_tile_nd_to_2d()(Before)
        fn = after.get_function("main_incore_0")
        assert fn is not None

        defined, used, loads = _collect_def_use(fn)

        # No dangling Var: every used Var is defined. If the pre-scan ignored the
        # nested use of x_mat/w1_mat, their loads would be dropped while the
        # nested tile.slice still referenced them.
        dangling = used - defined
        assert not dangling, f"dangling Var unique_ids after flatten: {sorted(dangling)}"

        # The shared operand load survives because of its nested consumer.
        assert any(src == "x" and v.unique_id in used for v, src in loads), (
            "x_mat load was dropped despite a nested use"
        )

        # The pass still produces only 2D tile ops.
        props = passes.IRPropertySet()
        props.insert(passes.IRProperty.TileOps2D)
        passes.verify_properties(props, after, "test_shared_operand_with_nested_use_not_dropped")


class TestFlattenTileNdTo2DSpans:
    """Re-created tile ops keep the span of the statement they came from.

    The pass rebuilds every tile op it touches through ``OpRegistry::Create``.
    Handing those rebuilds the enclosing function's span would report the ``def``
    line for the whole InCore body — degrading every later ``CHECK_SPAN``
    diagnostic, IR-trace report and MLIR ``loc()``, and merging distinct source
    sites in span-keyed consumers such as the PH001 perf hint.
    """

    @staticmethod
    def _assigned_calls(func: ir.Function) -> list[tuple[ir.Call, ir.Stmt]]:
        """Every ``AssignStmt``-bound ``Call`` in ``func``, paired with its statement."""
        found: list[tuple[ir.Call, ir.Stmt]] = []

        def walk(stmt: ir.Stmt) -> None:
            if isinstance(stmt, ir.SeqStmts):
                for inner in stmt.stmts:
                    walk(inner)
                return
            if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call):
                found.append((stmt.value, stmt))
            for attr in ("body", "then_body", "else_body"):
                sub = getattr(stmt, attr, None)
                if sub is not None:
                    walk(sub)

        walk(func.body)
        return found

    def test_rebuilt_ops_keep_their_statement_span(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[2, 3, 4], pl.FP32],
                out_0: pl.Out[pl.Tensor[[2, 3, 4], pl.FP32]],
            ) -> pl.Tensor[[2, 3, 4], pl.FP32]:
                x_tile: pl.Tile[[2, 3, 4], pl.FP32] = pl.tile.load(x, [0, 0, 0], [2, 3, 4])
                a_tile: pl.Tile[[2, 3, 4], pl.FP32] = pl.tile.exp(x_tile)
                b_tile: pl.Tile[[2, 3, 4], pl.FP32] = pl.tile.add(a_tile, x_tile)
                out_0: pl.Tensor[[2, 3, 4], pl.FP32] = pl.tile.store(b_tile, [0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(self, x: pl.Tensor[[2, 3, 4], pl.FP32]):
                out_0: pl.Tensor[[2, 3, 4], pl.FP32] = pl.create_tensor([2, 3, 4], dtype=pl.FP32)
                _y: pl.Tensor[[2, 3, 4], pl.FP32] = self.main_incore_0(x, out_0)

        after = passes.flatten_tile_nd_to_2d()(Before)
        fn = after.get_function("main_incore_0")
        assert fn is not None

        seen = [(call.op.name, call.span, stmt.span) for call, stmt in self._assigned_calls(fn)]
        assert seen, "no tile Calls found after flatten"

        for op_name, call_span, stmt_span in seen:
            # Nested inside its own statement — and therefore not the `def` line,
            # since every body statement sits strictly below the signature.
            assert stmt_span.begin_line <= call_span.begin_line, (
                f"{op_name} span {call_span} escapes its statement {stmt_span}"
            )
            assert call_span.end_line <= stmt_span.end_line, (
                f"{op_name} span {call_span} escapes its statement {stmt_span}"
            )
            assert call_span.begin_line > fn.span.begin_line, (
                f"{op_name} was stamped with the function span {fn.span}"
            )

        # The rewritten body ops land on distinct source lines rather than all
        # collapsing onto one — the property span-keyed consumers depend on.
        body_lines = {call_span.begin_line for _, call_span, _ in seen}
        assert len(body_lines) == len(seen), f"tile ops share source lines: {sorted(body_lines)}"

    def test_rebuilt_op_keeps_the_rhs_call_span_not_the_statement_span(self):
        """A rebuilt op takes the RHS ``Call``'s span, not the ``AssignStmt``'s.

        The two coincide only when the RHS starts at the assignment. Wrapping the
        RHS in parentheses puts the Call on a *later line* than the statement, so
        attributing rebuilt ops to the statement would move them off the operator
        they came from.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[2, 3, 4], pl.FP32],
                out_0: pl.Out[pl.Tensor[[2, 3, 4], pl.FP32]],
            ) -> pl.Tensor[[2, 3, 4], pl.FP32]:
                x_tile: pl.Tile[[2, 3, 4], pl.FP32] = pl.tile.load(x, [0, 0, 0], [2, 3, 4])
                a_tile: pl.Tile[[2, 3, 4], pl.FP32] = (
                    # The Call starts here, one line below the assignment.
                    pl.tile.exp(x_tile)
                )
                out_0: pl.Tensor[[2, 3, 4], pl.FP32] = pl.tile.store(a_tile, [0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(self, x: pl.Tensor[[2, 3, 4], pl.FP32]):
                out_0: pl.Tensor[[2, 3, 4], pl.FP32] = pl.create_tensor([2, 3, 4], dtype=pl.FP32)
                _y: pl.Tensor[[2, 3, 4], pl.FP32] = self.main_incore_0(x, out_0)

        before_fn = Before.get_function("main_incore_0")
        assert before_fn is not None
        exp_before, exp_stmt_before = next(
            (call, stmt)
            for call, stmt in self._assigned_calls(before_fn)
            if call.op.name == ir.get_op("tile.exp").name
        )
        # The fixture only means anything if the two spans really differ by line.
        assert exp_before.span.begin_line > exp_stmt_before.span.begin_line, (
            "fixture must put the RHS Call on a later line than its AssignStmt"
        )

        after = passes.flatten_tile_nd_to_2d()(Before)
        fn = after.get_function("main_incore_0")
        assert fn is not None
        exp_after, exp_stmt_after = next(
            (call, stmt)
            for call, stmt in self._assigned_calls(fn)
            if call.op.name == ir.get_op("tile.exp").name
        )

        assert exp_after.span.begin_line == exp_before.span.begin_line, (
            f"rebuilt tile.exp reported line {exp_after.span.begin_line}, expected the "
            f"RHS Call's line {exp_before.span.begin_line} (statement is at "
            f"{exp_stmt_before.span.begin_line})"
        )
        # The statement itself still carries the statement's own span.
        assert exp_stmt_after.span.begin_line == exp_stmt_before.span.begin_line

    def test_auxiliary_synthesized_statements_keep_the_assignment_span(self):
        """Statements the lowering inserts alongside an op keep the assignment span.

        A natural rank-N Mat ``tile.load`` lowers to ND2NZ, which needs a 2D source,
        so the lowering materialises its own ``tensor.view`` statement. That
        statement is not the operator — statement-level verifiers and
        ``INTERNAL_CHECK_SPAN(..., assign->span_)`` consumers read it — so it must
        report the assignment, even though the ``tensor.view`` *Call* inside it
        correctly follows the load's RHS Call.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                lhs: pl.Tensor[[2, 16, 128], pl.FP16],
                rhs: pl.Tensor[[2, 128, 64], pl.FP16],
                out_0: pl.Out[pl.Tensor[[2, 16, 64], pl.FP32]],
            ) -> pl.Tensor[[2, 16, 64], pl.FP32]:
                lhs_tile: pl.Tile[[2, 16, 128], pl.FP16] = (
                    # Keep this comment: it stops `ruff format` collapsing the
                    # wrapper that puts the Call on a later line than its
                    # assignment. The test asserts that premise below.
                    pl.load(lhs, [0, 0, 0], [2, 16, 128], target_memory=pl.MemorySpace.Mat)
                )
                rhs_tile: pl.Tile[[2, 128, 64], pl.FP16] = pl.load(
                    rhs, [0, 0, 0], [2, 128, 64], target_memory=pl.MemorySpace.Mat
                )
                mm_tile: pl.Tile[[2, 16, 64], pl.FP32] = pl.tile.batch_matmul(lhs_tile, rhs_tile)
                out_0 = pl.store(mm_tile, [0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(
                self,
                lhs: pl.Tensor[[2, 16, 128], pl.FP16],
                rhs: pl.Tensor[[2, 128, 64], pl.FP16],
            ):
                out_0 = pl.create_tensor([2, 16, 64], dtype=pl.FP32)
                _y = self.main_incore_0(lhs, rhs, out_0)

        before_fn = Before.get_function("main_incore_0")
        assert before_fn is not None
        load_before, load_stmt_before = next(
            (c, s) for c, s in self._assigned_calls(before_fn) if c.op.name == ir.get_op("tile.load").name
        )
        assert load_before.span.begin_line > load_stmt_before.span.begin_line, (
            "fixture must put the load's RHS Call on a later line than its assignment"
        )

        after = passes.flatten_tile_nd_to_2d()(Before)
        fn = after.get_function("main_incore_0")
        assert fn is not None

        views = [(c, s) for c, s in self._assigned_calls(fn) if c.op.name == ir.get_op("tensor.view").name]
        assert views, "a natural rank-3 Mat load should materialise a tensor.view"
        matched = [(c, s) for c, s in views if s.span.begin_line == load_stmt_before.span.begin_line]
        assert matched, (
            "no synthesized tensor.view statement reported the wrapped load's assignment line "
            f"{load_stmt_before.span.begin_line}; got "
            f"{sorted(s.span.begin_line for _, s in views)}"
        )
        for view_call, view_stmt in matched:
            assert view_stmt.span.begin_line == load_stmt_before.span.begin_line, (
                f"synthesized tensor.view statement reported line {view_stmt.span.begin_line}, "
                f"expected the assignment's line {load_stmt_before.span.begin_line}"
            )
            assert view_call.span.begin_line == load_before.span.begin_line, (
                f"synthesized tensor.view op reported line {view_call.span.begin_line}, "
                f"expected the RHS Call's line {load_before.span.begin_line}"
            )

    def test_delegated_lowering_statements_keep_the_assignment_span(self):
        """Statements the delegated lowering helpers emit keep the assignment span.

        ``LowerBatchMatmul`` / ``LowerBatchMatmulAcc`` / ``ExtractBatchPage`` /
        ``LowerNdTranspose`` receive the Call span for the ops they synthesize, but
        each ``AssignStmt`` they emit is a statement and must report the source
        assignment. This wraps the batch-matmul RHS so the two are on different
        lines, then checks *every* statement the lowering produced — the helpers
        emit slices, moves, casts, matmuls and assembles, so a single site slipping
        back to the Call span is caught here rather than one review round at a time.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                lhs: pl.Tensor[[2, 16, 128], pl.FP16],
                rhs: pl.Tensor[[2, 128, 64], pl.FP16],
                out_0: pl.Out[pl.Tensor[[2, 16, 64], pl.FP32]],
            ) -> pl.Tensor[[2, 16, 64], pl.FP32]:
                lhs_tile: pl.Tile[[2, 16, 128], pl.FP16] = pl.load(
                    lhs, [0, 0, 0], [2, 16, 128], target_memory=pl.MemorySpace.Mat
                )
                rhs_tile: pl.Tile[[2, 128, 64], pl.FP16] = pl.load(
                    rhs, [0, 0, 0], [2, 128, 64], target_memory=pl.MemorySpace.Mat
                )
                mm_tile: pl.Tile[[2, 16, 64], pl.FP32] = (
                    # Keep this comment: it stops `ruff format` collapsing the
                    # wrapper that puts the Call on a later line than its
                    # assignment. The test asserts that premise below.
                    pl.tile.batch_matmul(lhs_tile, rhs_tile)
                )
                out_0 = pl.store(mm_tile, [0, 0, 0], out_0)
                return out_0

            @pl.function
            def main(
                self,
                lhs: pl.Tensor[[2, 16, 128], pl.FP16],
                rhs: pl.Tensor[[2, 128, 64], pl.FP16],
            ):
                out_0 = pl.create_tensor([2, 16, 64], dtype=pl.FP32)
                _y = self.main_incore_0(lhs, rhs, out_0)

        before_fn = Before.get_function("main_incore_0")
        assert before_fn is not None
        mm_before, mm_stmt_before = next(
            (c, s)
            for c, s in self._assigned_calls(before_fn)
            if c.op.name == ir.get_op("tile.batch_matmul").name
        )
        mm_call_line = mm_before.span.begin_line
        mm_stmt_line = mm_stmt_before.span.begin_line
        assert mm_call_line > mm_stmt_line, (
            "fixture must put the batch_matmul RHS Call on a later line than its assignment"
        )

        after = passes.flatten_tile_nd_to_2d()(Before)
        fn = after.get_function("main_incore_0")
        assert fn is not None

        # Statements the batch-matmul lowering emitted, identified by carrying a
        # span from that source statement's line range.
        lowered = [
            (c, s) for c, s in self._assigned_calls(fn) if s.span.begin_line in (mm_stmt_line, mm_call_line)
        ]
        assert lowered, "batch_matmul lowering should emit statements"
        offenders = [(c.op.name, s.span.begin_line) for c, s in lowered if s.span.begin_line != mm_stmt_line]
        assert not offenders, (
            f"these lowered statements reported the Call line {mm_call_line} instead of the "
            f"assignment line {mm_stmt_line}: {offenders}"
        )

    def test_fused_batch_matmul_stores_keep_the_consumed_store_span(self):
        """Per-batch stores fused into a batch_matmul keep the *store's* span.

        ``LowerBatchMatmul`` folds a consuming ``tile.store`` into per-batch
        stores and the caller then skips the original store statement, so the
        skipped statement's location must survive on what replaces it —
        attributing it to the matmul line would drop it for the whole fused path.

        Within that, the op/statement split applies: synthesized ops and their
        argument expressions (including the optional tensor-rank shape tuple and
        each of its elements) follow the store's ``Call`` span, while synthesized
        ``AssignStmt`` nodes follow its assignment. The fixture wraps the store's
        RHS so the two are on different lines and the split is observable.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                lhs: pl.Tensor[[2, 16, 128], pl.FP16],
                rhs: pl.Tensor[[2, 128, 64], pl.FP16],
                out_0: pl.Out[pl.Tensor[[2, 16, 64], pl.FP32]],
            ) -> pl.Tensor[[2, 16, 64], pl.FP32]:
                lhs_tile: pl.Tile[[2, 16, 128], pl.FP16] = pl.load(
                    lhs, [0, 0, 0], [2, 16, 128], target_memory=pl.MemorySpace.Mat
                )
                rhs_tile: pl.Tile[[2, 128, 64], pl.FP16] = pl.load(
                    rhs, [0, 0, 0], [2, 128, 64], target_memory=pl.MemorySpace.Mat
                )
                mm_tile: pl.Tile[[2, 16, 64], pl.FP32] = pl.tile.batch_matmul(lhs_tile, rhs_tile)
                out_0 = (
                    # Keep this comment: it is what stops `ruff format` collapsing
                    # the wrapper, which is what puts the store's Call on a later
                    # line than its assignment. The test asserts that premise, so a
                    # collapse fails loudly rather than silently passing.
                    pl.store(mm_tile, [0, 0, 0], out_0)
                )
                return out_0

            @pl.function
            def main(
                self,
                lhs: pl.Tensor[[2, 16, 128], pl.FP16],
                rhs: pl.Tensor[[2, 128, 64], pl.FP16],
            ):
                out_0 = pl.create_tensor([2, 16, 64], dtype=pl.FP32)
                _y = self.main_incore_0(lhs, rhs, out_0)

        # Expected line comes from the pre-pass IR, so it is not derived from the
        # pass output it is checking.
        before_fn = Before.get_function("main_incore_0")
        assert before_fn is not None
        before_calls = self._assigned_calls(before_fn)
        store_before, store_stmt_before = next(
            (c, s) for c, s in before_calls if c.op.name == ir.get_op("tile.store").name
        )
        matmul_before = next(c for c, _ in before_calls if c.op.name == ir.get_op("tile.batch_matmul").name)
        assert store_before.span.begin_line != matmul_before.span.begin_line, (
            "fixture must put the store and the matmul on different lines"
        )
        # The op-vs-statement split is only observable when these differ.
        assert store_before.span.begin_line > store_stmt_before.span.begin_line, (
            "fixture must put the store's RHS Call on a later line than its assignment"
        )

        after = passes.flatten_tile_nd_to_2d()(Before)
        fn = after.get_function("main_incore_0")
        assert fn is not None

        fused_stmts = [s for c, s in self._assigned_calls(fn) if c.op.name == ir.get_op("tile.store").name]
        for stmt in fused_stmts:
            assert stmt.span.begin_line == store_stmt_before.span.begin_line, (
                f"fused store statement reported line {stmt.span.begin_line}, expected the "
                f"consumed assignment's line {store_stmt_before.span.begin_line}"
            )

        fused_stores = [c for c, _ in self._assigned_calls(fn) if c.op.name == ir.get_op("tile.store").name]
        assert len(fused_stores) == 2, f"expected one fused store per batch, got {len(fused_stores)}"
        for store in fused_stores:
            assert store.span.begin_line == store_before.span.begin_line, (
                f"fused store reported line {store.span.begin_line}, expected the consumed "
                f"store's line {store_before.span.begin_line} (matmul is at "
                f"{matmul_before.span.begin_line})"
            )

            # A rank>2 target adds the optional tensor-rank shape tuple. Its
            # elements are synthesized too, so they must not keep the matmul span
            # while the tuple around them carries the store's.
            assert len(store.args) == 4, (
                f"rank-3 fused store should carry the optional shape tuple, got {len(store.args)} args"
            )
            shape_tuple = store.args[3]
            assert isinstance(shape_tuple, ir.MakeTuple)
            assert shape_tuple.span.begin_line == store_before.span.begin_line
            assert shape_tuple.elements, "shape tuple must not be empty"
            for element in shape_tuple.elements:
                assert element.span.begin_line == store_before.span.begin_line, (
                    f"fused store shape element reported line {element.span.begin_line}, "
                    f"expected the consumed store's line {store_before.span.begin_line}"
                )


class TestRowWindowAccumulatorPacking:
    @pytest.mark.parametrize(
        "read_row,write_row,message",
        [(8, 8, "aligned row offset"), (0, 16, "original window")],
    )
    def test_row_window_packing_rejects_unrepresentable_writeback(self, read_row, write_row, message):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a: pl.Tile[[16, 64], pl.FP16, pl.Mem.Mat],
                b: pl.Tile[[64, 32], pl.FP16, pl.Mem.Mat],
                out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                acc = pl.tile.create([32, 32], pl.FP32)
                win = pl.tile.slice(acc, [16, 32], [read_row, 0])
                part = pl.tile.matmul_acc(win, a, b, init_cond=True)
                acc_updated = pl.tile.assemble(acc, part, [write_row, 0])
                result = pl.tile.store(acc_updated, [0, 0], out)
                return result

        with pytest.raises(ValueError, match=message):
            passes.flatten_tile_nd_to_2d()(Before)

    def test_row_windows_pack_columns_and_restore_store_rows(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a: pl.Tile[[16, 64], pl.FP16, pl.Mem.Mat],
                b: pl.Tile[[64, 32], pl.FP16, pl.Mem.Mat],
                out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                acc = pl.tile.create([32, 32], pl.FP32)
                win = pl.tile.slice(acc, [16, 32], [16, 0])
                part = pl.tile.matmul_acc(win, a, b, init_cond=True)
                acc_updated = pl.tile.assemble(acc, part, [16, 0])
                result = pl.tile.store(acc_updated, [0, 0], out)
                return result

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a: pl.Tile[[16, 64], pl.FP16, pl.Mem.Mat],
                b: pl.Tile[[64, 32], pl.FP16, pl.Mem.Mat],
                out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                acc = pl.tile.create([16, 64], pl.FP32, target_memory=pl.Mem.Acc)
                win = pl.tile.slice(acc, [16, 32], [0, 32])
                part = pl.tile.matmul_acc(win, a, b, init_cond=True)
                acc_updated = pl.tile.assemble(acc, part, [0, 32])
                page0 = pl.tile.slice(acc_updated, [16, 32], [0, 0])
                out0 = pl.tile.store(page0, [0, 0], out)
                page1 = pl.tile.slice(acc_updated, [16, 32], [0, 32])
                out1 = pl.tile.store(page1, [16, 0], out0)
                return out1

        after = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(after, Expected)

    def test_narrow_accumulator_row_windows_are_left_unpacked(self):
        """A window at most one 16-column box wide needs no packing at all.

        pto-isa's ``MadAccStrideCompatible`` returns true on ``Cols <= 16``
        before it looks at ``ValidRow``: there is no second block column for
        the compact write to mis-stride. Packing such a chain is unnecessary,
        and seeding it would subject a kernel the hardware already accepts to
        the packer's rejection rules.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a: pl.Tile[[16, 64], pl.FP16, pl.Mem.Mat],
                b: pl.Tile[[64, 16], pl.FP16, pl.Mem.Mat],
                out: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
            ) -> pl.Tensor[[32, 16], pl.FP32]:
                acc = pl.tile.create([32, 16], pl.FP32)
                win = pl.tile.slice(acc, [16, 16], [16, 0])
                part = pl.tile.matmul_acc(win, a, b, init_cond=True)
                acc_updated = pl.tile.assemble(acc, part, [16, 0])
                result = pl.tile.store(acc_updated, [0, 0], out)
                return result

        after = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(after, Before)

    def test_narrow_accumulator_accepts_mixed_row_window_heights(self):
        """Windows of different heights have no single packed shape, but a
        single-block-column accumulator does not need one — the pass must leave
        it alone rather than reject it."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a16: pl.Tile[[16, 64], pl.FP16, pl.Mem.Mat],
                a32: pl.Tile[[32, 64], pl.FP16, pl.Mem.Mat],
                b: pl.Tile[[64, 16], pl.FP16, pl.Mem.Mat],
                out: pl.Out[pl.Tensor[[48, 16], pl.FP32]],
            ) -> pl.Tensor[[48, 16], pl.FP32]:
                acc = pl.tile.create([48, 16], pl.FP32)
                lo = pl.tile.slice(acc, [32, 16], [0, 0])
                lo_part = pl.tile.matmul_acc(lo, a32, b, init_cond=True)
                acc1 = pl.tile.assemble(acc, lo_part, [0, 0])
                hi = pl.tile.slice(acc1, [16, 16], [32, 0])
                hi_part = pl.tile.matmul_acc(hi, a16, b, init_cond=True)
                acc2 = pl.tile.assemble(acc1, hi_part, [32, 0])
                result = pl.tile.store(acc2, [0, 0], out)
                return result

        after = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(after, Before)

    def test_narrow_windows_of_a_wide_parent_are_left_unpacked(self):
        """The exemption reads the window's column extent, not the parent's.

        ptoas resolves a row window to the parent's physical ``Rows`` but the
        window's ``Cols``, so a 16-column window inside one block is a single
        L0C block column however wide its parent is. Two such windows in
        separate blocks of a ``[48, 32]`` accumulator are addressable at unequal
        heights, and ``CheckAccWindowContiguous`` accepts them downstream.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a16: pl.Tile[[16, 64], pl.FP16, pl.Mem.Mat],
                a32: pl.Tile[[32, 64], pl.FP16, pl.Mem.Mat],
                b: pl.Tile[[64, 16], pl.FP16, pl.Mem.Mat],
                out: pl.Out[pl.Tensor[[48, 32], pl.FP32]],
            ) -> pl.Tensor[[48, 32], pl.FP32]:
                acc = pl.tile.create([48, 32], pl.FP32)
                lo = pl.tile.slice(acc, [32, 16], [0, 0])
                lo_part = pl.tile.matmul_acc(lo, a32, b, init_cond=True)
                acc1 = pl.tile.assemble(acc, lo_part, [0, 0])
                hi = pl.tile.slice(acc1, [16, 16], [32, 16])
                hi_part = pl.tile.matmul_acc(hi, a16, b, init_cond=True)
                acc2 = pl.tile.assemble(acc1, hi_part, [32, 16])
                result = pl.tile.store(acc2, [0, 0], out)
                return result

        after = passes.flatten_tile_nd_to_2d()(Before)
        ir.assert_structural_equal(after, Before)

    def test_mixed_row_window_heights_are_reported_as_row_windows(self):
        """A row-window chain carries no batch dimension: the rejection must not
        blame ``tile.batch_matmul_acc`` or a batch geometry the kernel never had."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a16: pl.Tile[[16, 64], pl.FP16, pl.Mem.Mat],
                a32: pl.Tile[[32, 64], pl.FP16, pl.Mem.Mat],
                b: pl.Tile[[64, 32], pl.FP16, pl.Mem.Mat],
                out: pl.Out[pl.Tensor[[64, 32], pl.FP32]],
            ) -> pl.Tensor[[64, 32], pl.FP32]:
                acc = pl.tile.create([64, 32], pl.FP32)
                lo = pl.tile.slice(acc, [32, 32], [0, 0])
                lo_part = pl.tile.matmul_acc(lo, a32, b, init_cond=True)
                acc1 = pl.tile.assemble(acc, lo_part, [0, 0])
                hi = pl.tile.slice(acc1, [16, 32], [32, 0])
                hi_part = pl.tile.matmul_acc(hi, a16, b, init_cond=True)
                acc2 = pl.tile.assemble(acc1, hi_part, [32, 0])
                result = pl.tile.store(acc2, [0, 0], out)
                return result

        with pytest.raises(ValueError, match="row windows of different heights") as exc:
            passes.flatten_tile_nd_to_2d()(Before)
        assert "batch_matmul_acc" not in str(exc.value)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
