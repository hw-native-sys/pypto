# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Round-trip tests for the FIXPIPE ``pre_quant`` / ``pre_relu`` kwargs.

``pre_quant`` is the project's first ``set_attr<double>`` operator kwarg, so the
real-valued kwarg path through printer and parser has no other coverage. A scale
that survives print -> parse only approximately is worse than one that fails:
the emitted instruction still assembles, and the kernel quietly computes with a
different multiplier. These tests therefore assert the recovered value is
*exactly* equal, including for a scale with no finite binary expansion.

The FP32 narrowing that ``EncodeFixpipePreQuant`` performs happens at codegen,
not here — the IR keeps the author's ``double`` so a reprint is byte-stable.
"""

import math

import pypto.language as pl
import pytest
from pypto import ir
from pypto.ir.op._tile_memory import _fixpipe_epilogue_kwargs

M, N, K = 128, 128, 64


@pytest.mark.parametrize("value", [2, -2])
def test_ordinary_integer_multiplier_matches_parser_folded_literal(value):
    for literal in (value, ir.ConstInt(value, pl.INDEX, ir.Span.unknown())):
        args = []
        kwargs = _fixpipe_epilogue_kwargs("tile.store", literal, False, args=args)
        assert kwargs == {"pre_quant": float(value)}
        assert not args


@pytest.mark.parametrize("dtype", [pl.INT64, pl.UINT64])
def test_explicit_64bit_constant_remains_a_packed_word(dtype):
    # Above the exact integer range of double, with a significant low bit.
    word = ir.ConstInt((1 << 54) | 0x3E800001, dtype, ir.Span.unknown())
    args = []
    assert _fixpipe_epilogue_kwargs("tile.store", word, False, args=args) == {}
    assert args == [word]


def _reparse(prog):
    """print -> parse, asserting the reprint is a fixpoint. Returns the reparsed program."""
    text = ir.python_print(prog)
    reparsed = pl.parse_program(text)
    reprinted = ir.python_print(reparsed)
    assert reprinted == text, (
        f"round-trip is not a fixpoint\n--- first ---\n{text}\n--- second ---\n{reprinted}"
    )
    return reparsed


@pytest.mark.parametrize("dtype", [pl.FP32, pl.INT64, pl.UINT64])
def test_runtime_scaled_move_roundtrip(dtype):
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.AIC)
        def kernel(self, x: pl.Tensor[[32, 32], pl.INT8], scale: pl.Scalar[dtype]):
            mat = pl.tile.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            acc = pl.tile.matmul(pl.tile.move(mat, pl.Mem.Left), pl.tile.move(mat, pl.Mem.Right))
            pl.tile.move(acc, pl.Mem.Mat, dtype=pl.FP16, pre_quant=scale)

    assert "pre_quant=scale" in ir.python_print(_reparse(Prog))


@pytest.mark.parametrize("dtype", [pl.INT64, pl.UINT64])
def test_packed_constant_move_roundtrip(dtype):
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.AIC)
        def kernel(self, x: pl.Tensor[[32, 32], pl.INT8]):
            mat = pl.tile.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            acc = pl.tile.matmul(pl.tile.move(mat, pl.Mem.Left), pl.tile.move(mat, pl.Mem.Right))
            pl.tile.move(acc, pl.Mem.Mat, dtype=pl.FP16, pre_quant=pl.const(0x3E800000, dtype))

    _reparse(Prog)


def test_folded_fp32_move_operand_preserves_call_structure():
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.AIC)
        def kernel(self, acc: pl.Tile[[32, 32], pl.INT32, pl.Mem.Acc]):
            pl._dump.call(
                "tile.move",
                [acc, pl.const(0.5, pl.FP32)],
                pl.Tile[[32, 32], pl.FP16, pl.Mem.Mat],
                kwargs={"target_memory": pl.Mem.Mat, "dtype": pl.FP16},
            )

    ir.assert_structural_equal(Prog, _reparse(Prog))


def _assemble_program(scale, relu):
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            k: pl.Tensor[[M, K], pl.INT8],
            q: pl.Tensor[[N, K], pl.INT8],
            out: pl.Out[pl.Tensor[[M, N], pl.FP16]],
        ) -> pl.Tensor[[M, N], pl.FP16]:
            k_mat = pl.tile.load(k, [0, 0], [M, K], target_memory=pl.Mem.Mat)
            q_mat = pl.tile.load(q, [0, 0], [N, K], target_memory=pl.Mem.Mat)
            acc = pl.tile.matmul(
                pl.tile.move(k_mat, target_memory=pl.Mem.Left),
                pl.tile.move(pl.tile.transpose_view(q_mat), target_memory=pl.Mem.Right),
            )
            s_mat = pl.tile.create([M, N], pl.FP16, target_memory=pl.Mem.Mat)
            s_mat = pl.tile.assemble(s_mat, acc, [0, 0], pre_quant=scale, pre_relu=relu)
            vec = pl.tile.move(s_mat, target_memory=pl.Mem.Vec)
            return pl.tile.store(vec, [0, 0], out)

    return Prog


def _store_program(scale, relu):
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            k: pl.Tensor[[M, K], pl.INT8],
            q: pl.Tensor[[N, K], pl.INT8],
            out: pl.Out[pl.Tensor[[M, N], pl.FP16]],
        ) -> pl.Tensor[[M, N], pl.FP16]:
            k_mat = pl.tile.load(k, [0, 0], [M, K], target_memory=pl.Mem.Mat)
            q_mat = pl.tile.load(q, [0, 0], [N, K], target_memory=pl.Mem.Mat)
            acc = pl.tile.matmul(
                pl.tile.move(k_mat, target_memory=pl.Mem.Left),
                pl.tile.move(pl.tile.transpose_view(q_mat), target_memory=pl.Mem.Right),
            )
            return pl.tile.store(acc, [0, 0], out, pre_quant=scale, pre_relu=relu)

    return Prog


def _epilogue_kwargs(prog, op_name):
    """Collect ``(pre_quant, pre_relu)`` from every ``op_name`` call in the program."""
    found: list[tuple[float | None, bool]] = []
    target = ir.get_op(op_name).name

    class _Collect(ir.IRVisitor):
        def visit_call(self, op):
            if op.op.name == target:
                kwargs = dict(op.kwargs)
                found.append((kwargs.get("pre_quant"), bool(kwargs.get("pre_relu", False))))
            super().visit_call(op)

    _Collect().visit_program(prog)
    return found


@pytest.mark.parametrize(
    "scale",
    [
        # Exactly representable: the indexer's 2**-10, whose FP32 word (0x3A800000)
        # is the constant CANN writes for the same kernel.
        1.0 / 1024,
        # No finite binary expansion, so a decimal round-trip that drops digits
        # changes the value rather than the spelling.
        0.1,
        # Negative: legal, and the one case where fusing ReLU *before* the scale
        # would differ, so the value's sign has to survive intact.
        -2.5,
    ],
    ids=["pow2", "inexact", "negative"],
)
@pytest.mark.parametrize("builder", [_assemble_program, _store_program], ids=["assemble", "store"])
def test_pre_quant_survives_print_parse_exactly(builder, scale):
    prog = builder(scale, True)
    op_name = "tile.assemble" if builder is _assemble_program else "tile.store"

    before = _epilogue_kwargs(prog, op_name)
    assert before == [(scale, True)], before

    after = _epilogue_kwargs(_reparse(prog), op_name)
    assert after == before, f"pre_quant changed across a round-trip: {before} -> {after}"
    # `==` on floats is the point here, but spell the intent out: a scale that
    # comes back "close enough" is a silently different kernel.
    assert after[0][0] is not None and math.isclose(after[0][0], scale, rel_tol=0.0, abs_tol=0.0)


def test_absent_epilogue_emits_no_kwargs():
    """``pre_relu=False`` and no scale must leave the call bare, so ordinary tile
    IR keeps printing and comparing exactly as before this feature existed.

    Written on a same-dtype Vec assemble and a plain store rather than on the
    programs above: without a scale, an INT32-into-FP16 assemble is no longer a
    legal op at all, so the epilogue-free spelling has to be exercised on IR that
    stands on its own.
    """

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            x: pl.Tensor[[16, 16], pl.FP32],
            out: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
        ) -> pl.Tensor[[32, 16], pl.FP32]:
            src = pl.tile.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
            dst = pl.tile.create([32, 16], pl.FP32, target_memory=pl.Mem.Vec)
            dst = pl.tile.assemble(dst, src, [0, 0])
            return pl.tile.store(dst, [0, 0], out)

    assert _epilogue_kwargs(Prog, "tile.assemble") == [(None, False)]
    assert _epilogue_kwargs(Prog, "tile.store") == [(None, False)]
    printed = ir.python_print(Prog)
    assert "pre_quant" not in printed
    assert "pre_relu" not in printed
    _reparse(Prog)


def test_channel_scale_roundtrip_as_keyword_operand():
    """The scale is an SSA operand. Store's fourth positional slot belongs to shapes."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            acc: pl.Tile[[32, 64], pl.INT32, pl.Mem.Acc],
            scale: pl.Tile[[1, 64], pl.UINT64, pl.Mem.Scaling],
            out: pl.Out[pl.Tensor[[32, 64], pl.FP16]],
        ):
            local = pl.tile.move(acc, pl.Mem.Mat, dtype=pl.FP16, pre_quant=scale)
            out = pl.tile.store(acc, [0, 0], out, pre_quant=scale, pre_relu=True)
            panel = pl.tile.create([64, 64], pl.FP16, target_memory=pl.Mem.Mat)
            panel = pl.tile.assemble(panel, acc, [32, 0], pre_quant=scale)
            return out, local, panel

    text = ir.python_print(Prog, format=False)
    assert text.count("pre_quant=scale") == 3
    ir.assert_structural_equal(Prog, _reparse(Prog))


def test_runtime_scalar_store_roundtrips_with_explicit_partition_shape():
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            acc: pl.Tile[[32, 64], pl.INT32, pl.Mem.Acc],
            scale: pl.Scalar[pl.FP32],
            out: pl.Out[pl.Tensor[[2, 32, 64], pl.FP16]],
        ):
            return pl.tile.store(acc, [1, 0, 0], out, shapes=[1, 32, 64], pre_quant=scale)

    text = ir.python_print(Prog, format=False)
    assert "pre_quant=scale" in text
    ir.assert_structural_equal(Prog, _reparse(Prog))


def test_blocked_nz_store_roundtrips_scaling_tile_after_partition():
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            acc: pl.Tile[[32, 32], pl.INT32, pl.Mem.Acc],
            words: pl.Tile[[1, 32], pl.INT64, pl.Mem.Scaling],
            out: pl.Out[pl.Tensor[[1, 6, 2, 16, 16], pl.FP16, pl.NZ]],
        ):
            return pl.tile.store(acc, [0, 2, 0, 0, 0], out, shapes=[1, 2, 2, 16, 16], pre_quant=words)

    text = ir.python_print(Prog, format=False)
    assert "pre_quant=words" in text
    ir.assert_structural_equal(Prog, _reparse(Prog))


def test_folded_fp32_store_operand_preserves_call_structure():
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.AIC)
        def kernel(
            self,
            acc: pl.Tile[[32, 32], pl.INT32, pl.Mem.Acc],
            out: pl.Out[pl.Tensor[[32, 32], pl.FP16]],
        ):
            return pl._dump.call(
                "tile.store",
                [acc, (0, 0), out, pl.const(0.5, pl.FP32)],
                pl.Tensor[[32, 32], pl.FP16],
            )

    ir.assert_structural_equal(Prog, _reparse(Prog))


def test_direct_push_printer_preserves_final_scalar_keyword():
    span = ir.Span.unknown()
    acc = ir.Var("acc", ir.TileType([16, 32], pl.INT32, memory_space=ir.MemorySpace.Acc), span)
    dst = ir.Var("dst", ir.TileType([16, 32], pl.FP16, memory_space=ir.MemorySpace.Vec), span)
    offset = ir.MakeTuple([ir.ConstInt(0, pl.INDEX, span), ir.ConstInt(0, pl.INDEX, span)], span)
    scale = ir.Var("scale", ir.ScalarType(pl.FP32), span)
    call = ir.Call(ir.get_op("tile.tpush_to_aiv_direct"), [acc, dst, offset, scale], ir.TupleType([]), span)
    assert "pre_quant=scale)" in ir.python_print(call, format=False)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
