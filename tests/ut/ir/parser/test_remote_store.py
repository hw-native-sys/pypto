# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: F722, F821

"""Parser tests for ``pld.tile.remote_store`` / ``pld.tensor.remote_store``.

``remote_store(src, target=..., peer=..., offsets=[...])`` is the cross-rank
store: it writes a local value into a sub-region of the peer rank's window-bound
distributed tensor. The op is side-effect-only (no SSA result for downstream
consumers).

It exists at both IR levels — ``pld.tile.remote_store`` for a tile-level kernel
and ``pld.tensor.remote_store`` for a tensor-level one (lowered 1:1 by
ConvertTensorToTileOps) — with the short form ``pld.remote_store`` dispatching
between them on the kind of ``src``.

The parser dispatches via the generic 3-segment ``pld.<category>.<op>`` path
(``ast_parser.py:_parse_pld_category_op``) and the 2-segment short form; these
tests cover both the positive DSL→IR lifting and the parser-level rejection of
malformed call sites.
"""

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto.language.parser.diagnostics import InvalidOperationError
from pypto.pypto_core import ir


def _get_func(program: ir.Program, name: str) -> ir.Function:
    gvar = program.get_global_var(name)
    assert gvar is not None
    return program.functions[gvar]


def _find_call(func: ir.Function, op_name: str) -> ir.Call:
    """Return the first ``op_name`` call found in ``func``'s body."""
    found: list[ir.Call] = []

    def visit_expr(expr: ir.Expr | None) -> None:
        if expr is None or not isinstance(expr, ir.Call):
            return
        if expr.op.name == op_name:
            found.append(expr)
        for sub in expr.args:
            visit_expr(sub)

    def walk(stmt: ir.Stmt) -> None:
        if isinstance(stmt, ir.AssignStmt):
            visit_expr(stmt.value)
        if isinstance(stmt, ir.EvalStmt):
            visit_expr(stmt.expr)
        if isinstance(stmt, ir.SeqStmts):
            for s in stmt.stmts:
                walk(s)
        if isinstance(stmt, ir.ForStmt):
            walk(stmt.body.stmts)

    walk(func.body)
    assert found, f"no {op_name} call found in function body"
    return found[0]


# ---------------------------------------------------------------------------
# Positive: DSL lifts to ir.Call('pld.tile.remote_store', ...)
# ---------------------------------------------------------------------------


def test_remote_store_lifts_to_op_call_with_unknown_return_type():
    """``pld.tile.remote_store`` parses to an IR call whose return type is
    UnknownType (side-effect only)."""

    @pl.program
    class P:
        @pl.function
        def kernel(
            self,
            data: pld.DistributedTensor[[64, 32], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            tile = pld.tile.remote_load(data, peer=peer, offsets=[0, 0], shape=[32, 16])
            pld.tile.remote_store(tile, target=data, peer=peer, offsets=[0, 0])

    func = _get_func(P, "kernel")
    call = _find_call(func, "pld.tile.remote_store")
    assert isinstance(call.type, ir.UnknownType)


def test_remote_store_threads_args_positionally():
    """The parser packs ``[src_tile, target, peer, offsets]`` as positional args
    on the IR call (kwargs collapsed)."""

    @pl.program
    class P:
        @pl.function
        def kernel(
            self,
            data: pld.DistributedTensor[[64, 32], pl.FP32],
            peer: pl.Scalar[pl.INT32],
        ):
            tile = pld.tile.remote_load(data, peer=peer, offsets=[0, 0], shape=[16, 8])
            pld.tile.remote_store(tile, target=data, peer=peer, offsets=[0, 0])

    func = _get_func(P, "kernel")
    call = _find_call(func, "pld.tile.remote_store")
    assert call.kwargs == {}
    assert len(call.args) == 4
    src_arg, target_arg, peer_arg, offsets_arg = call.args
    assert isinstance(src_arg.type, ir.TileType)
    assert isinstance(target_arg, ir.Var)
    assert isinstance(target_arg.type, ir.DistributedTensorType)
    assert target_arg.name_hint == "data"
    assert isinstance(peer_arg, ir.Var)
    assert isinstance(peer_arg.type, ir.ScalarType)
    assert isinstance(offsets_arg, ir.MakeTuple)


def test_remote_store_round_trips_through_printer():
    """Printed IR round-trips through the parser: print → parse → print yields
    the same text for the kernel containing ``remote_store``."""

    @pl.program
    class Before:
        @pl.function
        def kernel(
            self,
            data: pld.DistributedTensor[[64, 32], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            tile = pld.tile.remote_load(data, peer=peer, offsets=[0, 0], shape=[32, 16])
            pld.tile.remote_store(tile, target=data, peer=peer, offsets=[0, 0])

    text1 = ir.python_print(Before)
    After = pl.parse_program(text1)
    text2 = ir.python_print(After)
    assert text1 == text2, f"round-trip mismatch:\n--- before:\n{text1}\n--- after:\n{text2}"
    # The call still lifts to the same op name post-parse.
    after_func = _get_func(After, "kernel")
    after_call = _find_call(after_func, "pld.tile.remote_store")
    assert after_call.op.name == ir.get_op("pld.tile.remote_store").name


def test_remote_store_atomic_round_trips_through_printer():
    """The ``atomic`` attr survives print → parse → print.

    A plain store prints without the attr at all (so existing IR is unchanged);
    an atomic-add store carries it explicitly.
    """

    @pl.program
    class Before:
        @pl.function
        def kernel(
            self,
            data: pld.DistributedTensor[[64, 32], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            tile = pld.tile.remote_load(data, peer=peer, offsets=[0, 0], shape=[32, 16])
            pld.tile.remote_store(tile, target=data, peer=peer, offsets=[0, 0], atomic=pld.AtomicType.Add)

    text1 = ir.python_print(Before)
    After = pl.parse_program(text1)
    text2 = ir.python_print(After)
    assert text1 == text2, f"round-trip mismatch:\n--- before:\n{text1}\n--- after:\n{text2}"
    after_call = _find_call(_get_func(After, "kernel"), "pld.tile.remote_store")
    assert after_call.kwargs["atomic"] == int(pld.AtomicType.Add)


# ---------------------------------------------------------------------------
# Positive: the tensor-level twin, pld.tensor.remote_store (issue #2349)
# ---------------------------------------------------------------------------


def test_tensor_remote_store_lifts_to_op_call():
    """``pld.tensor.remote_store`` lifts to its own op with the same four args."""

    @pl.program
    class P:
        @pl.function
        def kernel(
            self,
            x: pl.Tensor[[16, 8], pl.FP16],
            data: pld.DistributedTensor[[64, 32], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.tensor.remote_store(x, data, peer, [0, 0])

    call = _find_call(_get_func(P, "kernel"), "pld.tensor.remote_store")
    assert isinstance(call.type, ir.UnknownType)
    assert call.kwargs == {}
    assert len(call.args) == 4
    src_arg, target_arg, peer_arg, offsets_arg = call.args
    assert isinstance(src_arg.type, ir.TensorType)
    assert isinstance(target_arg, ir.Var)
    assert isinstance(target_arg.type, ir.DistributedTensorType)
    assert isinstance(peer_arg, ir.Var)
    assert isinstance(peer_arg.type, ir.ScalarType)
    assert isinstance(offsets_arg, ir.MakeTuple)


def test_tensor_remote_store_round_trips_through_printer():
    """print → parse → print is stable for the tensor-level form."""

    @pl.program
    class Before:
        @pl.function
        def kernel(
            self,
            x: pl.Tensor[[16, 8], pl.FP16],
            data: pld.DistributedTensor[[64, 32], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.tensor.remote_store(x, data, peer, [0, 0])

    text1 = ir.python_print(Before)
    After = pl.parse_program(text1)
    text2 = ir.python_print(After)
    assert text1 == text2, f"round-trip mismatch:\n--- before:\n{text1}\n--- after:\n{text2}"
    after_call = _find_call(_get_func(After, "kernel"), "pld.tensor.remote_store")
    assert after_call.op.name == ir.get_op("pld.tensor.remote_store").name


def test_tensor_remote_store_atomic_round_trips_through_printer():
    """The tensor form's ``atomic`` attr survives print → parse → print too."""

    @pl.program
    class Before:
        @pl.function
        def kernel(
            self,
            x: pl.Tensor[[16, 8], pl.FP16],
            data: pld.DistributedTensor[[64, 32], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.tensor.remote_store(x, data, peer, [0, 0], atomic=pld.AtomicType.Add)

    text1 = ir.python_print(Before)
    After = pl.parse_program(text1)
    text2 = ir.python_print(After)
    assert text1 == text2, f"round-trip mismatch:\n--- before:\n{text1}\n--- after:\n{text2}"
    after_call = _find_call(_get_func(After, "kernel"), "pld.tensor.remote_store")
    assert after_call.kwargs["atomic"] == int(pld.AtomicType.Add)


def test_short_form_remote_store_dispatches_on_operand_level():
    """``pld.remote_store`` picks the tile or tensor op from its src operand.

    Both spellings are written the same way; only the level of ``src`` differs.
    """

    @pl.program
    class P:
        @pl.function
        def tile_level(
            self,
            data: pld.DistributedTensor[[64, 32], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            tile = pld.tile.remote_load(data, peer=peer, offsets=[0, 0], shape=[32, 16])
            pld.remote_store(tile, data, peer, [0, 0])

        @pl.function
        def tensor_level(
            self,
            x: pl.Tensor[[16, 8], pl.FP16],
            data: pld.DistributedTensor[[64, 32], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.remote_store(x, data, peer, [0, 0])

    assert _find_call(_get_func(P, "tile_level"), "pld.tile.remote_store") is not None
    assert _find_call(_get_func(P, "tensor_level"), "pld.tensor.remote_store") is not None


# ---------------------------------------------------------------------------
# Negative: shape / target / offsets mistakes surface at parse or verify time
# ---------------------------------------------------------------------------


def test_tensor_remote_store_rejects_tile_src():
    """A tile operand in a tensor-level call names the tile-level entry point."""
    with pytest.raises(InvalidOperationError, match=r"pld\.tile\.remote_store"):

        @pl.program
        class P:  # noqa: F841
            @pl.function
            def kernel(
                self,
                data: pld.DistributedTensor[[64, 32], pl.FP16],
                peer: pl.Scalar[pl.INT32],
            ):
                tile = pld.tile.remote_load(data, peer=peer, offsets=[0, 0], shape=[32, 16])
                pld.tensor.remote_store(tile, data, peer, [0, 0])  # type: ignore[arg-type]


def test_tensor_remote_store_rejects_out_of_bounds_push():
    """The pushed region must fit inside the peer's slice at ``offsets``."""
    with pytest.raises(InvalidOperationError, match="push exceeds the peer's target region"):

        @pl.program
        class P:  # noqa: F841
            @pl.function
            def kernel(
                self,
                x: pl.Tensor[[16, 8], pl.FP16],
                data: pld.DistributedTensor[[64, 32], pl.FP16],
                peer: pl.Scalar[pl.INT32],
            ):
                pld.tensor.remote_store(x, data, peer, [56, 0])


def test_remote_store_rejects_plain_tensor_target():
    """The parser refuses a ``pl.Tensor`` target — must be window-bound."""
    with pytest.raises(InvalidOperationError, match="DistributedTensor"):

        @pl.program
        class P:  # noqa: F841
            @pl.function
            def kernel(
                self,
                data: pl.Tensor[[64], pl.FP32],
                peer: pl.Scalar[pl.INT32],
            ):
                tile = pl.tile.load(data, [0], [32])
                pld.tile.remote_store(tile, target=data, peer=peer, offsets=[0])  # type: ignore[arg-type]


def test_remote_store_rejects_unknown_subop():
    """``pld.tile.<other>`` is rejected at 3-segment dispatch."""
    with pytest.raises(InvalidOperationError, match=r"pld\.tile"):

        @pl.program
        class P:  # noqa: F841
            @pl.function
            def kernel(
                self,
                data: pld.DistributedTensor[[64], pl.FP32],
                peer: pl.Scalar[pl.INT32],
            ):
                tile = pld.tile.remote_load(data, peer=peer, offsets=[0], shape=[32])
                pld.tile.no_such_op(tile, target=data, peer=peer, offsets=[0])  # type: ignore[attr-defined]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
