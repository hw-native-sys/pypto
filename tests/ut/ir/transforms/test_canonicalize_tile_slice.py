# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Before / After / Expected tests for the CanonicalizeTileSlice pass.

The pass lowers Mat-resident ``tile.slice`` into ``tile.extract``:

* a ``tile.slice`` consumed by ``tile.extract`` is folded away — the extract
  reads the slice's source directly, with the slice offset added into the
  extract index;
* a ``tile.slice`` consumed by a ``tile.matmul`` family operand is replaced by
  a ``tile.extract(target_memory=Left|Right)``;
* a Vec ``tile.slice`` consumed by a ``tile.col_expand_*`` op is replaced by a
  ``tile.extract(target_memory=Vec)`` whenever codegen's lazy ``pto.textract``
  materialization into the slice's own (source-aliasing) buffer would not be an
  identity copy — i.e. the offset is dynamic (issue #1640: the address falls back
  to the bare source base) or the window is not contiguous in the source (issue
  #2010: a column slice of a multi-row tile repacks strided -> dense on top of
  its own live source). An identity-copy slice — const offset AND a contiguous
  window (single row, or full source width) — is left untouched so it keeps
  sharing the source buffer.

The now-dead ``tile.slice`` is dropped. ``ir.assert_structural_equal`` with
auto-mapping compares After against a hand-written Expected, so intermediate
Var names may differ — only types and structure must match.

Coverage:
* offset folding — zero / nonzero-row / nonzero-col / chained slices;
* a slice consumed across a scope boundary (defined outside a pipelined loop,
  extracted inside it);
* a slice with multiple ``tile.extract`` consumers;
* a slice consumed directly by ``tile.matmul`` and ``tile.matmul_acc``;
* Vec slices into ``col_expand_mul`` / ``col_expand_add`` — materialized when
  hazardous (dynamic offset; static-offset column slice of a multi-row tile),
  left untouched when the textract is an identity copy (const ``[0,0]``
  full-shape; single-row ``[5,0]``; full-width multi-row ``[16,0]``);
* Vec operand alignment — materialization for unaligned or unprovable call
  operands in ``AssignStmt`` and ``EvalStmt``, plus plain aliases and loop
  carries; provably aligned static, constant-SSA, dynamic-row, and dynamic
  known-multiple slices stay zero-copy;
* Vec extract placement — the extract replaces the slice definition (staying in
  the author's ``pl.split_aiv`` region, one copy for several consumers, chained
  slices rebased onto it) unless the source is written in place, which keeps
  the consumer-site extract;
* no-op cases — no Mat slice, and safe Vec-resident slices left untouched;
* Acc accumulator contiguity — the strided-window rejection and the two shapes
  it accepts, both where the operand *is* the slice result and where it only
  names that window (loop carry, plain SSA alias, shape-preserving
  ``tile.reshape``, and an unassigned ``EvalStmt`` accumulator call).
"""

import time

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import ir, passes
from pypto.backend import BackendType, reset_for_testing, set_backend_type


def _run_pass(program: ir.Program) -> ir.Program:
    return passes.canonicalize_tile_slice()(program)


class TestSliceIntoExtract:
    """A Mat tile.slice consumed by tile.extract is folded into the extract."""

    @staticmethod
    def _fixpipe_extract(control, origin, scale_words, *, folded=False, bare=False, valid_cols=None):
        base = "acc" if folded else "sub"
        valid = "" if valid_cols is None else f", valid_shape=[16, {valid_cols}]"
        source = "" if folded else f"        sub = pl.tile.slice(acc, [16, 32], [16, {origin}]{valid})\n"
        row, col = (16, origin) if folded else (0, 0)
        call = (
            f"pl.tile.extract({base}, {row}, {col}, [16, 16], target_memory=pl.Mem.Mat, "
            f"dtype=pl.FP16, pre_quant={control}, pre_relu=True)"
        )
        action = f"        {call}" if bare else f"        return {call}"
        return_type = "" if bare else " -> pl.Tile[[16, 16], pl.FP16, pl.Mem.Mat]"
        return pl.parse_program(
            "@pl.program\n"
            "class Program:\n"
            "    @pl.function(type=pl.FunctionType.InCore)\n"
            "    def kernel(self, acc: pl.Tile[[32, 64], pl.INT32, pl.Mem.Acc], "
            f"words: pl.Tile[[1, {scale_words}], pl.INT64, pl.Mem.Scaling], "
            f"factor: pl.Scalar[pl.FP32]){return_type}:\n{source}{action}\n"
        )

    @pytest.mark.parametrize("control", ["words", "factor", "pl.const(1065353216, pl.UINT64)"])
    @pytest.mark.parametrize("bare", [False, True], ids=["return", "eval"])
    def test_scaled_acc_extract_uses_absolute_window_and_preserves_control(self, control, bare):
        before = self._fixpipe_extract(control, 16, 32, bare=bare)
        expected = self._fixpipe_extract(control, 16, 32, folded=True, bare=bare)
        # Packed words keep their original column indices when the data window is rebased.
        ir.assert_structural_equal(_run_pass(before), expected)

    @pytest.mark.parametrize(
        "input_slice", [None, "", ", valid_shape=[8, 32]"], ids=["root", "slice", "partial"]
    )
    @pytest.mark.parametrize("final_slice", [False, True])
    def test_fixpipe_extract_rejects_shape_changing_acc_alias(self, input_slice, final_slice):
        # Changing the origin's shape changes which physical accumulator columns an apparent row spans.
        # A final slice or even a full new extent cannot restore the original coordinates.
        origin = (
            "        origin = pl.tile.reshape(acc, [64, 32])\n"
            if input_slice is None
            else f"        origin = pl.tile.slice(acc, [16, 32], [16, 16]{input_slice})\n"
        )
        new_shape = "[64, 32]" if input_slice is None else "[32, 16]"
        source = "sub" if final_slice else "reshaped"
        last = "        sub = pl.tile.slice(reshaped, [16, 16], [0, 0])\n" if final_slice else ""
        program = pl.parse_program(
            "@pl.program\n"
            "class Program:\n"
            "    @pl.function(type=pl.FunctionType.InCore)\n"
            "    def kernel(self, acc: pl.Tile[[32, 64], pl.INT32, pl.Mem.Acc], "
            "factor: pl.Scalar[pl.FP32]):\n"
            f"{origin}        reshaped = pl.tile.reshape(origin, {new_shape})\n"
            f"{last}        pl.tile.extract({source}, 0, 0, [16, 16], target_memory=pl.Mem.Mat, "
            "dtype=pl.FP16, pre_quant=factor)\n"
        )
        with pytest.raises(ValueError, match="requires an exact accumulator window"):
            _run_pass(program)

    def test_reshaped_sibling_does_not_invalidate_original_accumulator(self):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, acc: pl.Tile[[32, 64], pl.INT32, pl.Mem.Acc], factor: pl.Scalar[pl.FP32]):
                sibling = pl.tile.reshape(acc, [64, 32])
                pl.tile.extract(
                    acc, 16, 16, [16, 16], target_memory=pl.Mem.Mat, dtype=pl.FP16, pre_quant=factor
                )
                return sibling

        ir.assert_structural_equal(_run_pass(Program), Program)

    def test_scaled_acc_extract_explicit_valid_extent(self):
        expected = self._fixpipe_extract("words", 16, 32, folded=True)
        # All 32 valid columns preserve the exact slice. Twelve cannot provide the requested 16 columns.
        full = self._fixpipe_extract("words", 16, 32, valid_cols=32)
        ir.assert_structural_equal(_run_pass(full), expected)
        narrowed = self._fixpipe_extract("factor", 16, 32, valid_cols=12)
        with pytest.raises(ValueError, match="requires an exact accumulator window"):
            _run_pass(narrowed)

    @pytest.mark.parametrize(
        ("control", "origin", "words", "message"),
        [
            ("words", 3, 32, "aligned to 16 words"),
            ("factor", 3, 32, "must be a multiple of 16"),
            ("words", 16, 16, "cover the destination window"),
        ],
    )
    def test_scaled_acc_extract_validates_absolute_column(self, control, origin, words, message):
        program = self._fixpipe_extract(control, origin, words)
        with pytest.raises(ValueError, match=message):
            _run_pass(program)

    def test_zero_offset_slice_folded(self):
        """An offset-0 full-shape Mat ``tile.slice`` feeding ``tile.extract``
        is dropped; the extract reads the slice's source directly."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 256], pl.BF16],
                rhs: pl.Tensor[[256, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[16, 256], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 256], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[256, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [256, 64], target_memory=pl.Mem.Mat
                )
                lhs_slice: pl.Tile[[16, 256], pl.BF16, pl.Mem.Mat] = pl.tile.slice(lhs_mat, [16, 256], [0, 0])
                rhs_slice: pl.Tile[[256, 64], pl.BF16, pl.Mem.Mat] = pl.tile.slice(rhs_mat, [256, 64], [0, 0])
                a: pl.Tile[[16, 256], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                    lhs_slice, 0, 0, shape=[16, 256], target_memory=pl.Mem.Left
                )
                b: pl.Tile[[256, 64], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                    rhs_slice, 0, 0, shape=[256, 64], target_memory=pl.Mem.Right
                )
                c: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(a, b)
                out = pl.store(c, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 256], pl.BF16],
                rhs: pl.Tensor[[256, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[16, 256], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 256], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[256, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [256, 64], target_memory=pl.Mem.Mat
                )
                a: pl.Tile[[16, 256], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                    lhs_mat, 0, 0, shape=[16, 256], target_memory=pl.Mem.Left
                )
                b: pl.Tile[[256, 64], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                    rhs_mat, 0, 0, shape=[256, 64], target_memory=pl.Mem.Right
                )
                c: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(a, b)
                out = pl.store(c, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_nonzero_row_offset_folded_into_index(self):
        """A Mat ``tile.slice`` at row offset 16 is dropped; the offset is
        folded into the extract's row index."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[32, 256], pl.BF16],
                rhs: pl.Tensor[[256, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[32, 256], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [32, 256], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[256, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [256, 64], target_memory=pl.Mem.Mat
                )
                lhs_slice: pl.Tile[[16, 256], pl.BF16, pl.Mem.Mat] = pl.tile.slice(
                    lhs_mat, [16, 256], [16, 0]
                )
                a: pl.Tile[[16, 256], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                    lhs_slice, 0, 0, shape=[16, 256], target_memory=pl.Mem.Left
                )
                b: pl.Tile[[256, 64], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                    rhs_mat, 0, 0, shape=[256, 64], target_memory=pl.Mem.Right
                )
                c: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(a, b)
                out = pl.store(c, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[32, 256], pl.BF16],
                rhs: pl.Tensor[[256, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[32, 256], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [32, 256], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[256, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [256, 64], target_memory=pl.Mem.Mat
                )
                a: pl.Tile[[16, 256], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                    lhs_mat, 16, 0, shape=[16, 256], target_memory=pl.Mem.Left
                )
                b: pl.Tile[[256, 64], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                    rhs_mat, 0, 0, shape=[256, 64], target_memory=pl.Mem.Right
                )
                c: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(a, b)
                out = pl.store(c, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_nonzero_col_offset_folded_into_index(self):
        """A Mat ``tile.slice`` at column offset 256 folds into the extract's
        column index."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 512], pl.BF16],
                rhs: pl.Tensor[[256, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[16, 512], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 512], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[256, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [256, 64], target_memory=pl.Mem.Mat
                )
                lhs_slice: pl.Tile[[16, 256], pl.BF16, pl.Mem.Mat] = pl.tile.slice(
                    lhs_mat, [16, 256], [0, 256]
                )
                a: pl.Tile[[16, 256], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                    lhs_slice, 0, 0, shape=[16, 256], target_memory=pl.Mem.Left
                )
                b: pl.Tile[[256, 64], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                    rhs_mat, 0, 0, shape=[256, 64], target_memory=pl.Mem.Right
                )
                c: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(a, b)
                out = pl.store(c, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 512], pl.BF16],
                rhs: pl.Tensor[[256, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[16, 512], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 512], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[256, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [256, 64], target_memory=pl.Mem.Mat
                )
                a: pl.Tile[[16, 256], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                    lhs_mat, 0, 256, shape=[16, 256], target_memory=pl.Mem.Left
                )
                b: pl.Tile[[256, 64], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                    rhs_mat, 0, 0, shape=[256, 64], target_memory=pl.Mem.Right
                )
                c: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(a, b)
                out = pl.store(c, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_chained_slices_peeled(self):
        """A slice of a slice is peeled to the root Mat tile; the two offsets
        accumulate into the extract index (8 + 4 = 12)."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[32, 256], pl.BF16],
                rhs: pl.Tensor[[256, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[32, 256], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [32, 256], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[256, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [256, 64], target_memory=pl.Mem.Mat
                )
                s1: pl.Tile[[24, 256], pl.BF16, pl.Mem.Mat] = pl.tile.slice(lhs_mat, [24, 256], [8, 0])
                s2: pl.Tile[[16, 256], pl.BF16, pl.Mem.Mat] = pl.tile.slice(s1, [16, 256], [4, 0])
                a: pl.Tile[[16, 256], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                    s2, 0, 0, shape=[16, 256], target_memory=pl.Mem.Left
                )
                b: pl.Tile[[256, 64], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                    rhs_mat, 0, 0, shape=[256, 64], target_memory=pl.Mem.Right
                )
                c: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(a, b)
                out = pl.store(c, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[32, 256], pl.BF16],
                rhs: pl.Tensor[[256, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[32, 256], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [32, 256], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[256, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [256, 64], target_memory=pl.Mem.Mat
                )
                a: pl.Tile[[16, 256], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                    lhs_mat, 12, 0, shape=[16, 256], target_memory=pl.Mem.Left
                )
                b: pl.Tile[[256, 64], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                    rhs_mat, 0, 0, shape=[256, 64], target_memory=pl.Mem.Right
                )
                c: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(a, b)
                out = pl.store(c, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_simultaneous_row_and_col_offset_folded(self):
        """A Mat ``tile.slice`` offset at both row 8 and col 128 folds *both*
        offsets into the extract indices (doc lines 31-32 / pass lines 205-206:
        ``extract(slice(src, _, [or, oc]), ir, ic) -> extract(src, ir+or, ic+oc)``).
        With ``ir == ic == 0`` constant-folding leaves the bare offsets 8 / 128."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[32, 512], pl.BF16],
                rhs: pl.Tensor[[256, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[32, 512], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [32, 512], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[256, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [256, 64], target_memory=pl.Mem.Mat
                )
                lhs_slice: pl.Tile[[16, 256], pl.BF16, pl.Mem.Mat] = pl.tile.slice(
                    lhs_mat, [16, 256], [8, 128]
                )
                a: pl.Tile[[16, 256], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                    lhs_slice, 0, 0, shape=[16, 256], target_memory=pl.Mem.Left
                )
                b: pl.Tile[[256, 64], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                    rhs_mat, 0, 0, shape=[256, 64], target_memory=pl.Mem.Right
                )
                c: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(a, b)
                out = pl.store(c, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[32, 512], pl.BF16],
                rhs: pl.Tensor[[256, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[32, 512], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [32, 512], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[256, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [256, 64], target_memory=pl.Mem.Mat
                )
                a: pl.Tile[[16, 256], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                    lhs_mat, 8, 128, shape=[16, 256], target_memory=pl.Mem.Left
                )
                b: pl.Tile[[256, 64], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                    rhs_mat, 0, 0, shape=[256, 64], target_memory=pl.Mem.Right
                )
                c: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(a, b)
                out = pl.store(c, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_symbolic_extract_index_with_const_offset_folded(self):
        """When the consumer ``tile.extract`` index is symbolic (loop var ``ko``)
        and the Mat slice carries a non-zero *constant* column offset 256, the
        offsets cannot constant-fold: ``MakeCanonicalIndexAdd`` falls through to
        the symbolic ``MakeAdd`` path (pass lines 84-92), so the extract column
        index becomes ``ko + 256`` reading the loaded Mat tile directly."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 1024], pl.BF16],
                rhs: pl.Tensor[[512, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[16, 1024], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 1024], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[512, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [512, 64], target_memory=pl.Mem.Mat
                )
                # Mat slice into the right half of lhs_mat (col offset 256).
                lhs_slice: pl.Tile[[16, 512], pl.BF16, pl.Mem.Mat] = pl.tile.slice(
                    lhs_mat, [16, 512], [0, 256]
                )
                c_init: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.create(
                    [16, 64], dtype=pl.FP32, target_memory=pl.Mem.Acc
                )
                for ko, (c_iter,) in pl.pipeline(0, 512, 256, init_values=(c_init,), stage=2):
                    a: pl.Tile[[16, 256], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                        lhs_slice, 0, ko, shape=[16, 256], target_memory=pl.Mem.Left
                    )
                    b: pl.Tile[[256, 64], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                        rhs_mat, ko, 0, shape=[256, 64], target_memory=pl.Mem.Right
                    )
                    cc: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul_acc(c_iter, a, b)
                    c: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.yield_(cc)
                out = pl.store(c, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 1024], pl.BF16],
                rhs: pl.Tensor[[512, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[16, 1024], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 1024], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[512, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [512, 64], target_memory=pl.Mem.Mat
                )
                c_init: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.create(
                    [16, 64], dtype=pl.FP32, target_memory=pl.Mem.Acc
                )
                for ko, (c_iter,) in pl.pipeline(0, 512, 256, init_values=(c_init,), stage=2):
                    a: pl.Tile[[16, 256], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                        lhs_mat, 0, ko + 256, shape=[16, 256], target_memory=pl.Mem.Left
                    )
                    b: pl.Tile[[256, 64], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                        rhs_mat, ko, 0, shape=[256, 64], target_memory=pl.Mem.Right
                    )
                    cc: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul_acc(c_iter, a, b)
                    c: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.yield_(cc)
                out = pl.store(c, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_slice_consumed_inside_pipelined_loop(self):
        """A slice defined in the function body, extracted inside a nested
        pipelined-loop body — exercises the function-wide collector and the
        recursive consumer rewrite across the scope boundary."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 512], pl.BF16],
                rhs: pl.Tensor[[512, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[16, 512], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 512], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[512, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [512, 64], target_memory=pl.Mem.Mat
                )
                lhs_slice: pl.Tile[[16, 512], pl.BF16, pl.Mem.Mat] = pl.tile.slice(lhs_mat, [16, 512], [0, 0])
                rhs_slice: pl.Tile[[512, 64], pl.BF16, pl.Mem.Mat] = pl.tile.slice(rhs_mat, [512, 64], [0, 0])
                c_init: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.create(
                    [16, 64], dtype=pl.FP32, target_memory=pl.Mem.Acc
                )
                for ko, (c_iter,) in pl.pipeline(0, 512, 256, init_values=(c_init,), stage=2):
                    a: pl.Tile[[16, 256], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                        lhs_slice, 0, ko, shape=[16, 256], target_memory=pl.Mem.Left
                    )
                    b: pl.Tile[[256, 64], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                        rhs_slice, ko, 0, shape=[256, 64], target_memory=pl.Mem.Right
                    )
                    cc: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul_acc(c_iter, a, b)
                    c: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.yield_(cc)
                out = pl.store(c, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 512], pl.BF16],
                rhs: pl.Tensor[[512, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[16, 512], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 512], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[512, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [512, 64], target_memory=pl.Mem.Mat
                )
                c_init: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.create(
                    [16, 64], dtype=pl.FP32, target_memory=pl.Mem.Acc
                )
                for ko, (c_iter,) in pl.pipeline(0, 512, 256, init_values=(c_init,), stage=2):
                    a: pl.Tile[[16, 256], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                        lhs_mat, 0, ko, shape=[16, 256], target_memory=pl.Mem.Left
                    )
                    b: pl.Tile[[256, 64], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                        rhs_mat, ko, 0, shape=[256, 64], target_memory=pl.Mem.Right
                    )
                    cc: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul_acc(c_iter, a, b)
                    c: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.yield_(cc)
                out = pl.store(c, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_slice_with_multiple_extract_consumers(self):
        """One Mat ``tile.slice`` feeding two ``tile.extract`` ops: both
        extracts are folded and the slice is dropped once dead."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 512], pl.BF16],
                rhs: pl.Tensor[[512, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[16, 512], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 512], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[512, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [512, 64], target_memory=pl.Mem.Mat
                )
                lhs_slice: pl.Tile[[16, 512], pl.BF16, pl.Mem.Mat] = pl.tile.slice(lhs_mat, [16, 512], [0, 0])
                rhs_slice: pl.Tile[[512, 64], pl.BF16, pl.Mem.Mat] = pl.tile.slice(rhs_mat, [512, 64], [0, 0])
                a0: pl.Tile[[16, 256], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                    lhs_slice, 0, 0, shape=[16, 256], target_memory=pl.Mem.Left
                )
                b0: pl.Tile[[256, 64], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                    rhs_slice, 0, 0, shape=[256, 64], target_memory=pl.Mem.Right
                )
                a1: pl.Tile[[16, 256], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                    lhs_slice, 0, 256, shape=[16, 256], target_memory=pl.Mem.Left
                )
                b1: pl.Tile[[256, 64], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                    rhs_slice, 256, 0, shape=[256, 64], target_memory=pl.Mem.Right
                )
                c0: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(a0, b0)
                c1: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul_acc(c0, a1, b1)
                out = pl.store(c1, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 512], pl.BF16],
                rhs: pl.Tensor[[512, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[16, 512], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 512], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[512, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [512, 64], target_memory=pl.Mem.Mat
                )
                a0: pl.Tile[[16, 256], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                    lhs_mat, 0, 0, shape=[16, 256], target_memory=pl.Mem.Left
                )
                b0: pl.Tile[[256, 64], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                    rhs_mat, 0, 0, shape=[256, 64], target_memory=pl.Mem.Right
                )
                a1: pl.Tile[[16, 256], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                    lhs_mat, 0, 256, shape=[16, 256], target_memory=pl.Mem.Left
                )
                b1: pl.Tile[[256, 64], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                    rhs_mat, 256, 0, shape=[256, 64], target_memory=pl.Mem.Right
                )
                c0: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(a0, b0)
                c1: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul_acc(c0, a1, b1)
                out = pl.store(c1, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)


class TestSliceIntoMatmul:
    """A Mat tile.slice consumed directly by a matmul operand becomes a
    Mat→Left/Right tile.extract."""

    def test_matmul_operands_become_left_right_extracts(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 256], pl.BF16],
                rhs: pl.Tensor[[256, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[16, 256], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 256], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[256, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [256, 64], target_memory=pl.Mem.Mat
                )
                lhs_slice: pl.Tile[[16, 256], pl.BF16, pl.Mem.Mat] = pl.tile.slice(lhs_mat, [16, 256], [0, 0])
                rhs_slice: pl.Tile[[256, 64], pl.BF16, pl.Mem.Mat] = pl.tile.slice(rhs_mat, [256, 64], [0, 0])
                c: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lhs_slice, rhs_slice)
                out = pl.store(c, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 256], pl.BF16],
                rhs: pl.Tensor[[256, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[16, 256], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 256], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[256, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [256, 64], target_memory=pl.Mem.Mat
                )
                lhs_left: pl.Tile[[16, 256], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                    lhs_mat, 0, 0, shape=[16, 256], target_memory=pl.Mem.Left
                )
                rhs_right: pl.Tile[[256, 64], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                    rhs_mat, 0, 0, shape=[256, 64], target_memory=pl.Mem.Right
                )
                c: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lhs_left, rhs_right)
                out = pl.store(c, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_matmul_acc_operands_become_left_right_extracts(self):
        """``tile.matmul_acc`` operands lhs/rhs (indices 1, 2) are rewritten;
        the accumulator operand (index 0) is untouched."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 256], pl.BF16],
                rhs: pl.Tensor[[256, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[16, 256], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 256], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[256, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [256, 64], target_memory=pl.Mem.Mat
                )
                acc0: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.create(
                    [16, 64], dtype=pl.FP32, target_memory=pl.Mem.Acc
                )
                lhs_slice: pl.Tile[[16, 256], pl.BF16, pl.Mem.Mat] = pl.tile.slice(lhs_mat, [16, 256], [0, 0])
                rhs_slice: pl.Tile[[256, 64], pl.BF16, pl.Mem.Mat] = pl.tile.slice(rhs_mat, [256, 64], [0, 0])
                c: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul_acc(acc0, lhs_slice, rhs_slice)
                out = pl.store(c, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 256], pl.BF16],
                rhs: pl.Tensor[[256, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[16, 256], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 256], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[256, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [256, 64], target_memory=pl.Mem.Mat
                )
                acc0: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.create(
                    [16, 64], dtype=pl.FP32, target_memory=pl.Mem.Acc
                )
                lhs_left: pl.Tile[[16, 256], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                    lhs_mat, 0, 0, shape=[16, 256], target_memory=pl.Mem.Left
                )
                rhs_right: pl.Tile[[256, 64], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                    rhs_mat, 0, 0, shape=[256, 64], target_memory=pl.Mem.Right
                )
                c: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul_acc(acc0, lhs_left, rhs_right)
                out = pl.store(c, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_matmul_bias_operands_become_left_right_extracts(self):
        """``tile.matmul_bias`` lhs/rhs (operand indices 0, 1 — pass lines
        219-220) Mat slices are rewritten to Left/Right extracts; the bias
        operand (index 2) is *not* in the rewrite set, so a plain Mat bias
        tile is carried through untouched."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 256], pl.BF16],
                rhs: pl.Tensor[[256, 64], pl.BF16],
                bias: pl.Tensor[[1, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[16, 256], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 256], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[256, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [256, 64], target_memory=pl.Mem.Mat
                )
                bias_mat: pl.Tile[[1, 64], pl.FP32, pl.Mem.Mat] = pl.tile.load(
                    bias, [0, 0], [1, 64], target_memory=pl.Mem.Mat
                )
                lhs_slice: pl.Tile[[16, 256], pl.BF16, pl.Mem.Mat] = pl.tile.slice(lhs_mat, [16, 256], [0, 0])
                rhs_slice: pl.Tile[[256, 64], pl.BF16, pl.Mem.Mat] = pl.tile.slice(rhs_mat, [256, 64], [0, 0])
                c: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul_bias(
                    lhs_slice, rhs_slice, bias_mat
                )
                out = pl.store(c, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 256], pl.BF16],
                rhs: pl.Tensor[[256, 64], pl.BF16],
                bias: pl.Tensor[[1, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[16, 256], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 256], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[256, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [256, 64], target_memory=pl.Mem.Mat
                )
                bias_mat: pl.Tile[[1, 64], pl.FP32, pl.Mem.Mat] = pl.tile.load(
                    bias, [0, 0], [1, 64], target_memory=pl.Mem.Mat
                )
                lhs_left: pl.Tile[[16, 256], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                    lhs_mat, 0, 0, shape=[16, 256], target_memory=pl.Mem.Left
                )
                rhs_right: pl.Tile[[256, 64], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                    rhs_mat, 0, 0, shape=[256, 64], target_memory=pl.Mem.Right
                )
                c: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul_bias(lhs_left, rhs_right, bias_mat)
                out = pl.store(c, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)


class TestUnalignedVecSlice:
    """Vec slice operands are materialized when their inherited address is not
    provably 32-byte aligned (issue #1789)."""

    def test_unaligned_fp32_column_slice_into_muls_materialized(self):
        """Column 1 of an FP32 tile starts four bytes past the aligned source."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 8], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                local: pl.Tile[[16, 8], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [16, 8], target_memory=pl.Mem.Vec
                )
                head: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.slice(local, [16, 1], [0, 1])
                scaled: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.muls(head, 0.5)
                out = pl.store(scaled, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 8], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                local: pl.Tile[[16, 8], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [16, 8], target_memory=pl.Mem.Vec
                )
                head_ext: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    local, 0, 1, shape=[16, 1], target_memory=pl.Mem.Vec
                )
                scaled: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.muls(head_ext, 0.5)
                out = pl.store(scaled, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_aligned_fp32_column_slice_into_muls_left_untouched(self):
        """Column 8 of an FP32 tile starts at the next 32-byte boundary."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                local: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [16, 16], target_memory=pl.Mem.Vec
                )
                head: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.slice(local, [16, 1], [0, 8])
                scaled: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.muls(head, 0.5)
                out = pl.store(scaled, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Before)

    def test_dynamic_row_with_aligned_stride_left_untouched(self):
        """A dynamic row is safe when every source row begins 32-byte aligned."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[32, 8], pl.FP32],
                row_off: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[1, 1], pl.FP32]],
            ) -> pl.Tensor[[1, 1], pl.FP32]:
                local: pl.Tile[[32, 8], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [32, 8], target_memory=pl.Mem.Vec
                )
                item: pl.Tile[[1, 1], pl.FP32, pl.Mem.Vec] = pl.tile.slice(local, [1, 1], [row_off, 0])
                scaled: pl.Tile[[1, 1], pl.FP32, pl.Mem.Vec] = pl.tile.muls(item, 0.5)
                out = pl.store(scaled, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Before)

    def test_aligned_row_offset_through_constant_ssa_left_untouched(self):
        """A ConstInt stored in an SSA scalar remains a static offset.

        For a ``[32, 1]`` FP32 tile, row 16 begins 64 bytes from the aligned
        base. This mirrors the DeepSeek qk/pv store pattern that previously
        received an unnecessary Vec-to-Vec extract.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[32, 1], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                local: pl.Tile[[32, 1], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [32, 1], target_memory=pl.Mem.Vec
                )
                row_off: pl.Scalar[pl.INDEX] = 16
                tail: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.slice(local, [16, 1], [row_off, 0])
                out = pl.store(tail, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Before)

    def test_unaligned_row_offset_through_constant_ssa_materialized(self):
        """Constant propagation must still materialize a genuinely unaligned
        SSA row offset."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[17, 1], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                local: pl.Tile[[17, 1], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [17, 1], target_memory=pl.Mem.Vec
                )
                row_off: pl.Scalar[pl.INDEX] = 1
                tail: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.slice(local, [16, 1], [row_off, 0])
                scaled: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.muls(tail, 0.5)
                out = pl.store(scaled, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[17, 1], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                local: pl.Tile[[17, 1], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [17, 1], target_memory=pl.Mem.Vec
                )
                row_off: pl.Scalar[pl.INDEX] = 1  # noqa: F841
                tail_ext: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    local, 1, 0, shape=[16, 1], target_memory=pl.Mem.Vec
                )
                scaled: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.muls(tail_ext, 0.5)
                out = pl.store(scaled, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_dynamic_column_with_aligned_ssa_multiple_left_untouched(self):
        """A dynamic INT32 column known to be a multiple of 32 is aligned.

        This mirrors ``prefill_csa/rope_cs``. Materializing this store would
        also be illegal on A2/A3 because TEXTRACT does not support INT32.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 64], pl.INT32],
                out: pl.Out[pl.Tensor[[16, 64], pl.INT32]],
                block_idx: pl.Scalar[pl.INDEX],
            ) -> pl.Tensor[[16, 64], pl.INT32]:
                local: pl.Tile[[16, 64], pl.INT32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [16, 64], target_memory=pl.Mem.Vec
                )
                block_base: pl.Scalar[pl.INDEX] = block_idx * 16
                col_off: pl.Scalar[pl.INDEX] = block_base * 2
                half: pl.Tile[[16, 32], pl.INT32, pl.Mem.Vec] = pl.tile.slice(local, [16, 32], [0, col_off])
                out = pl.store(half, [0, col_off], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Before)

    def test_dynamic_column_into_muls_materialized(self):
        """A dynamic column cannot be proved aligned and is materialized."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 8], pl.FP32],
                col_off: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                local: pl.Tile[[16, 8], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [16, 8], target_memory=pl.Mem.Vec
                )
                head: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.slice(local, [16, 1], [0, col_off])
                scaled: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.muls(head, 0.5)
                out = pl.store(scaled, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 8], pl.FP32],
                col_off: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                local: pl.Tile[[16, 8], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [16, 8], target_memory=pl.Mem.Vec
                )
                head_ext: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    local, 0, col_off, shape=[16, 1], target_memory=pl.Mem.Vec
                )
                scaled: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.muls(head_ext, 0.5)
                out = pl.store(scaled, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_unaligned_slice_in_eval_stmt_materialized(self):
        """An EvalStmt call such as remote_store must not receive an unaligned
        slice subview directly."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 8], pl.FP32],
                target: pld.DistributedTensor[[16, 1], pl.FP32],
                peer: pl.Scalar[pl.INT32],
            ):
                local: pl.Tile[[16, 8], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [16, 8], target_memory=pl.Mem.Vec
                )
                head: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.slice(local, [16, 1], [0, 1])
                pld.tile.remote_store(head, target=target, peer=peer, offsets=[0, 0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 8], pl.FP32],
                target: pld.DistributedTensor[[16, 1], pl.FP32],
                peer: pl.Scalar[pl.INT32],
            ):
                local: pl.Tile[[16, 8], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [16, 8], target_memory=pl.Mem.Vec
                )
                head_ext: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    local, 0, 1, shape=[16, 1], target_memory=pl.Mem.Vec
                )
                pld.tile.remote_store(head_ext, target=target, peer=peer, offsets=[0, 0])

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_unaligned_slice_through_plain_alias_materialized(self):
        """A plain SSA alias must not hide an unaligned slice from the pass.

        The extract replaces the slice's definition, so the alias forwards the
        aligned copy to its consumer."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 8], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                local: pl.Tile[[16, 8], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [16, 8], target_memory=pl.Mem.Vec
                )
                head: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.slice(local, [16, 1], [0, 1])
                head_alias: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = head
                scaled: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.muls(head_alias, 0.5)
                out = pl.store(scaled, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 8], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                local: pl.Tile[[16, 8], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [16, 8], target_memory=pl.Mem.Vec
                )
                head_ext: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    local, 0, 1, shape=[16, 1], target_memory=pl.Mem.Vec
                )
                head_alias: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = head_ext
                scaled: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.muls(head_alias, 0.5)
                out = pl.store(scaled, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_unaligned_slice_loop_initializer_materialized(self):
        """A slice carried through an IterArg is aligned before it enters the
        loop, so every iteration sees a safe buffer."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 8], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                local: pl.Tile[[16, 8], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [16, 8], target_memory=pl.Mem.Vec
                )
                head: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.slice(local, [16, 1], [0, 1])
                for _i, (carried,) in pl.range(1, init_values=(head,)):
                    scaled: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.muls(carried, 0.5)
                    result: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.yield_(scaled)
                out = pl.store(result, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 8], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                local: pl.Tile[[16, 8], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [16, 8], target_memory=pl.Mem.Vec
                )
                head_ext: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    local, 0, 1, shape=[16, 1], target_memory=pl.Mem.Vec
                )
                for _i, (carried,) in pl.range(1, init_values=(head_ext,)):
                    scaled: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.muls(carried, 0.5)
                    result: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.yield_(scaled)
                out = pl.store(result, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_unaligned_slice_yield_materialized(self):
        """A newly created unaligned slice is materialized before a loop yield
        carries it to the next iteration."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 8], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                local: pl.Tile[[16, 8], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [16, 8], target_memory=pl.Mem.Vec
                )
                seed: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.create(
                    [16, 1], dtype=pl.FP32, target_memory=pl.Mem.Vec
                )
                for _i, (carried,) in pl.range(1, init_values=(seed,)):
                    head: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.slice(local, [16, 1], [0, 1])
                    result: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.yield_(head)
                out = pl.store(result, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 8], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                local: pl.Tile[[16, 8], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [16, 8], target_memory=pl.Mem.Vec
                )
                seed: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.create(
                    [16, 1], dtype=pl.FP32, target_memory=pl.Mem.Vec
                )
                for _i, (carried,) in pl.range(1, init_values=(seed,)):
                    head_ext: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                        local, 0, 1, shape=[16, 1], target_memory=pl.Mem.Vec
                    )
                    result: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.yield_(head_ext)
                out = pl.store(result, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)


class TestSliceIntoColExpand:
    """A Vec tile.slice consumed by tile.col_expand_mul / tile.col_expand_add is
    materialized through a fresh tile.extract (issue #1640) so the lazy
    pto.textract no longer writes into the slice's (source-aliasing) result
    buffer."""

    def test_dynamic_offset_vec_slice_into_col_expand_mul_materialized(self):
        """A dynamic-offset Vec ``tile.slice`` feeding ``tile.col_expand_mul`` is
        replaced by a fresh ``tile.extract(target_memory=Vec)`` and dropped."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                scores: pl.Tensor[[16, 256], pl.FP32],
                gamma: pl.Tensor[[1, 256], pl.FP32],
                row_off: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[1, 256], pl.FP32]],
            ) -> pl.Tensor[[1, 256], pl.FP32]:
                local: pl.Tile[[16, 256], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    scores, [0, 0], [16, 256], target_memory=pl.Mem.Vec
                )
                gamma_t: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    gamma, [0, 0], [1, 256], target_memory=pl.Mem.Vec
                )
                row: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.slice(local, [1, 256], [row_off, 0])
                scaled: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(row, gamma_t)
                out = pl.store(scaled, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                scores: pl.Tensor[[16, 256], pl.FP32],
                gamma: pl.Tensor[[1, 256], pl.FP32],
                row_off: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[1, 256], pl.FP32]],
            ) -> pl.Tensor[[1, 256], pl.FP32]:
                local: pl.Tile[[16, 256], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    scores, [0, 0], [16, 256], target_memory=pl.Mem.Vec
                )
                gamma_t: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    gamma, [0, 0], [1, 256], target_memory=pl.Mem.Vec
                )
                row_ext: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    local, row_off, 0, shape=[1, 256], target_memory=pl.Mem.Vec
                )
                scaled: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(row_ext, gamma_t)
                out = pl.store(scaled, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_dynamic_offset_vec_slice_into_col_expand_add_materialized(self):
        """``tile.col_expand_add`` shares the lazy ``pto.textract`` materialization
        with ``col_expand_mul``, so a dynamic-offset Vec slice operand is likewise
        replaced by a fresh ``tile.extract(target_memory=Vec)`` and dropped."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                scores: pl.Tensor[[16, 256], pl.FP32],
                gamma: pl.Tensor[[1, 256], pl.FP32],
                row_off: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[1, 256], pl.FP32]],
            ) -> pl.Tensor[[1, 256], pl.FP32]:
                local: pl.Tile[[16, 256], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    scores, [0, 0], [16, 256], target_memory=pl.Mem.Vec
                )
                gamma_t: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    gamma, [0, 0], [1, 256], target_memory=pl.Mem.Vec
                )
                row: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.slice(local, [1, 256], [row_off, 0])
                scaled: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_add(row, gamma_t)
                out = pl.store(scaled, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                scores: pl.Tensor[[16, 256], pl.FP32],
                gamma: pl.Tensor[[1, 256], pl.FP32],
                row_off: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[1, 256], pl.FP32]],
            ) -> pl.Tensor[[1, 256], pl.FP32]:
                local: pl.Tile[[16, 256], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    scores, [0, 0], [16, 256], target_memory=pl.Mem.Vec
                )
                gamma_t: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    gamma, [0, 0], [1, 256], target_memory=pl.Mem.Vec
                )
                row_ext: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    local, row_off, 0, shape=[1, 256], target_memory=pl.Mem.Vec
                )
                scaled: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_add(row_ext, gamma_t)
                out = pl.store(scaled, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_static_offset_column_slice_of_multirow_tile_materialized(self):
        """Regression for #2010: a *static*-offset COLUMN slice of a multi-row Vec
        tile feeding ``tile.col_expand_mul`` is a hazard even though the offset is
        const. Its own buffer is dense (row pitch 64) but aliases the source (row
        pitch 128), so the lazy ``pto.textract`` would repack strided -> dense on
        top of its own live source. The window is not contiguous (16 rows, 64 of
        the source's 128 columns), so the pass materializes it through a fresh
        ``tile.extract(target_memory=Vec)`` and drops the slice."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 128], pl.FP32],
                gamma: pl.Tensor[[1, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                local: pl.Tile[[16, 128], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [16, 128], target_memory=pl.Mem.Vec
                )
                gamma_t: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    gamma, [0, 0], [1, 64], target_memory=pl.Mem.Vec
                )
                hi: pl.Tile[[16, 64], pl.FP32, pl.Mem.Vec] = pl.tile.slice(local, [16, 64], [0, 64])
                scaled: pl.Tile[[16, 64], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(hi, gamma_t)
                out = pl.store(scaled, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 128], pl.FP32],
                gamma: pl.Tensor[[1, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                local: pl.Tile[[16, 128], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [16, 128], target_memory=pl.Mem.Vec
                )
                gamma_t: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    gamma, [0, 0], [1, 64], target_memory=pl.Mem.Vec
                )
                hi_ext: pl.Tile[[16, 64], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    local, 0, 64, shape=[16, 64], target_memory=pl.Mem.Vec
                )
                scaled: pl.Tile[[16, 64], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(hi_ext, gamma_t)
                out = pl.store(scaled, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_static_row_slice_full_width_left_untouched(self):
        """A static-offset multi-row slice spanning *every* column of its source is
        contiguous in the source buffer: the slice's dense row pitch equals the
        source's, so the lazy ``pto.textract`` is an identity copy that leaves the
        source intact. The pass leaves it untouched (no duplicate buffer). This is
        the boundary case against #2010's column slice."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                scores: pl.Tensor[[32, 64], pl.FP32],
                gamma: pl.Tensor[[1, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                local: pl.Tile[[32, 64], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    scores, [0, 0], [32, 64], target_memory=pl.Mem.Vec
                )
                gamma_t: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    gamma, [0, 0], [1, 64], target_memory=pl.Mem.Vec
                )
                rows: pl.Tile[[16, 64], pl.FP32, pl.Mem.Vec] = pl.tile.slice(local, [16, 64], [16, 0])
                scaled: pl.Tile[[16, 64], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(rows, gamma_t)
                out = pl.store(scaled, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Before)

    def test_const_zero_offset_vec_slice_into_col_expand_left_untouched(self):
        """A const-``[0,0]`` full-shape Vec ``tile.slice`` feeding
        ``tile.col_expand_mul`` is not a hazard: the offset is const (so
        ``AllocateMemoryAddr`` folds it into ``base + 0``) and the window covers the
        whole source (so the dense result pitch equals the source's). The lazy
        ``pto.textract`` is a safe identity copy and the pass leaves the slice
        untouched."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                scores: pl.Tensor[[16, 64], pl.FP32],
                gamma: pl.Tensor[[1, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                local: pl.Tile[[16, 64], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    scores, [0, 0], [16, 64], target_memory=pl.Mem.Vec
                )
                gamma_t: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    gamma, [0, 0], [1, 64], target_memory=pl.Mem.Vec
                )
                full: pl.Tile[[16, 64], pl.FP32, pl.Mem.Vec] = pl.tile.slice(local, [16, 64], [0, 0])
                scaled: pl.Tile[[16, 64], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(full, gamma_t)
                out = pl.store(scaled, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Before)

    def test_static_nonzero_offset_single_row_slice_left_untouched(self):
        """A *static non-zero* offset **single-row** Vec ``tile.slice`` feeding
        ``tile.col_expand_mul`` is not a hazard either: the const offset folds into
        ``base + off``, and a one-row window is contiguous whatever its width, so
        the lazy ``pto.textract`` materializes the row into its own offset-correct
        address — an identity copy that leaves the source intact. The pass must
        leave this sub-window static slice untouched."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                scores: pl.Tensor[[16, 64], pl.FP32],
                gamma: pl.Tensor[[1, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[1, 64], pl.FP32]],
            ) -> pl.Tensor[[1, 64], pl.FP32]:
                local: pl.Tile[[16, 64], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    scores, [0, 0], [16, 64], target_memory=pl.Mem.Vec
                )
                gamma_t: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    gamma, [0, 0], [1, 64], target_memory=pl.Mem.Vec
                )
                row: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec] = pl.tile.slice(local, [1, 64], [5, 0])
                scaled: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(row, gamma_t)
                out = pl.store(scaled, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Before)

    def test_dynamic_row_slice_feeding_narrowed_valid_slice_materializes(self):
        """A dynamic-offset Vec ``tile.slice`` feeding a 4-arg narrowed
        ``tile.slice`` (e.g. from ``ConvertTensorMul`` valid-column narrowing)
        must still materialize into a fresh ``tile.extract``."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[8, 32], pl.FP32],
                table: pl.Tensor[[4, 32], pl.FP32],
                row_off: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
            ) -> pl.Tensor[[8, 32], pl.FP32]:
                x_t: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [8, 32], valid_shape=[8, 16], target_memory=pl.Mem.Vec
                )
                table_t: pl.Tile[[4, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    table, [0, 0], [4, 32], target_memory=pl.Mem.Vec
                )
                c_row: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.slice(
                    table_t, [1, 32], [row_off, 0]
                )
                c_narrow: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.slice(
                    c_row, [1, 32], [0, 0], valid_shape=[1, 16]
                )
                prod: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(x_t, c_narrow)
                out = pl.store(prod, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[8, 32], pl.FP32],
                table: pl.Tensor[[4, 32], pl.FP32],
                row_off: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
            ) -> pl.Tensor[[8, 32], pl.FP32]:
                x_t: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [8, 32], valid_shape=[8, 16], target_memory=pl.Mem.Vec
                )
                table_t: pl.Tile[[4, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    table, [0, 0], [4, 32], target_memory=pl.Mem.Vec
                )
                c_narrow_ext: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    table_t, row_off, 0, shape=[1, 32], target_memory=pl.Mem.Vec
                )
                c_narrow_valid: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.set_validshape(
                    c_narrow_ext, 1, 16
                )
                prod: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(x_t, c_narrow_valid)
                out = pl.store(prod, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_mutable_dynamic_row_slice_feeding_narrowed_valid_slice_materializes_at_col_expand(self):
        """When the source tile is written between the narrowed 4-arg slice and
        ``tile.col_expand_mul``, materialization must happen after the write at
        the ``col_expand_mul`` consumer site (preserving valid_shape)."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[8, 32], pl.FP32],
                table: pl.Tensor[[4, 32], pl.FP32],
                row_off: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
            ) -> pl.Tensor[[8, 32], pl.FP32]:
                x_t: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [8, 32], valid_shape=[8, 16], target_memory=pl.Mem.Vec
                )
                table_t: pl.Tile[[4, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    table, [0, 0], [4, 32], target_memory=pl.Mem.Vec
                )
                c_row: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.slice(
                    table_t, [1, 32], [row_off, 0]
                )
                c_narrow: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.slice(
                    c_row, [1, 32], [0, 0], valid_shape=[1, 16]
                )
                _padded = pl.tile.fillpad_inplace(table_t, pad_value=0)
                prod: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(x_t, c_narrow)
                out = pl.store(prod, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[8, 32], pl.FP32],
                table: pl.Tensor[[4, 32], pl.FP32],
                row_off: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
            ) -> pl.Tensor[[8, 32], pl.FP32]:
                x_t: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [8, 32], valid_shape=[8, 16], target_memory=pl.Mem.Vec
                )
                table_t: pl.Tile[[4, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    table, [0, 0], [4, 32], target_memory=pl.Mem.Vec
                )
                _padded = pl.tile.fillpad_inplace(table_t, pad_value=0)
                c_narrow_ext: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    table_t, row_off, 0, shape=[1, 32], target_memory=pl.Mem.Vec
                )
                c_narrow_valid: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.set_validshape(
                    c_narrow_ext, 1, 16
                )
                prod: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(x_t, c_narrow_valid)
                out = pl.store(prod, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_mutable_unaligned_slice_feeding_narrowed_valid_muls_materializes_after_write(self):
        """An unaligned Vec slice feeding a narrowed 4-arg slice on mutable
        storage must materialize after an intervening write at the consumer."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                table: pl.Tensor[[1, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
            ) -> pl.Tensor[[1, 16], pl.FP32]:
                table_t: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    table, [0, 0], [1, 32], target_memory=pl.Mem.Vec
                )
                c_row: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.slice(table_t, [1, 16], [0, 1])
                c_narrow: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.slice(
                    c_row, [1, 16], [0, 0], valid_shape=[1, 8]
                )
                _padded = pl.tile.fillpad_inplace(table_t, pad_value=0)
                scaled: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.muls(c_narrow, 0.5)
                out = pl.store(scaled, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                table: pl.Tensor[[1, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
            ) -> pl.Tensor[[1, 16], pl.FP32]:
                table_t: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    table, [0, 0], [1, 32], target_memory=pl.Mem.Vec
                )
                _padded = pl.tile.fillpad_inplace(table_t, pad_value=0)
                c_narrow_ext: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    table_t, 0, 1, shape=[1, 16], target_memory=pl.Mem.Vec
                )
                c_narrow_valid: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.set_validshape(
                    c_narrow_ext, 1, 8
                )
                scaled: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.muls(c_narrow_valid, 0.5)
                out = pl.store(scaled, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_static_aligned_slice_feeding_narrowed_valid_slice_materializes_for_col_expand(self):
        """A narrowed 4-arg Vec ``tile.slice`` feeding ``tile.col_expand_mul``
        must materialize into a fresh ``tile.extract`` + ``tile.set_validshape``
        even when aligned and contiguous, so ``memory_planner=PTOAS`` does not
        merge away the narrowing and MemRef-less/parameter tiles do not emit an
        undefined lazy target."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[8, 32], pl.FP32],
                table: pl.Tensor[[4, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
            ) -> pl.Tensor[[8, 32], pl.FP32]:
                x_t: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [8, 32], valid_shape=[8, 16], target_memory=pl.Mem.Vec
                )
                table_t: pl.Tile[[4, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    table, [0, 0], [4, 32], target_memory=pl.Mem.Vec
                )
                c_row: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.slice(table_t, [1, 32], [2, 0])
                c_narrow: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.slice(
                    c_row, [1, 32], [0, 0], valid_shape=[1, 16]
                )
                prod: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(x_t, c_narrow)
                out = pl.store(prod, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[8, 32], pl.FP32],
                table: pl.Tensor[[4, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
            ) -> pl.Tensor[[8, 32], pl.FP32]:
                x_t: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [8, 32], valid_shape=[8, 16], target_memory=pl.Mem.Vec
                )
                table_t: pl.Tile[[4, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    table, [0, 0], [4, 32], target_memory=pl.Mem.Vec
                )
                c_narrow_ext: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    table_t, 2, 0, shape=[1, 32], target_memory=pl.Mem.Vec
                )
                c_narrow_valid: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.set_validshape(
                    c_narrow_ext, 1, 16
                )
                prod: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(x_t, c_narrow_valid)
                out = pl.store(prod, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_aligned_noncontiguous_slice_feeding_narrowed_valid_muls_left_untouched(self):
        """An aligned non-contiguous Vec slice feeding a narrowed 4-arg
        ``tile.slice`` and an ordinary elementwise op must not detach."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 128], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                local: pl.Tile[[16, 128], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [16, 128], target_memory=pl.Mem.Vec
                )
                hi: pl.Tile[[16, 64], pl.FP32, pl.Mem.Vec] = pl.tile.slice(local, [16, 64], [0, 64])
                hi_narrow: pl.Tile[[16, 64], pl.FP32, pl.Mem.Vec] = pl.tile.slice(
                    hi, [16, 64], [0, 0], valid_shape=[16, 32]
                )
                scaled: pl.Tile[[16, 64], pl.FP32, pl.Mem.Vec] = pl.tile.muls(hi_narrow, 0.5)
                out = pl.store(scaled, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Before)

    def test_non_canonical_through_canonical_to_non_canonical_materializes_col_expand(self):
        """A 4-arg -> 3-arg -> 4-arg Vec slice chain whose middle 3-arg slice is
        not rebased must preserve the outer non-contiguous base tile and
        accumulated offsets, materializing before ``tile.col_expand_mul``."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                table: pl.Tensor[[4, 32], pl.FP32],
                vec: pl.Tensor[[1, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[4, 16], pl.FP32]],
            ) -> pl.Tensor[[4, 16], pl.FP32]:
                table_t: pl.Tile[[4, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    table, [0, 0], [4, 32], target_memory=pl.Mem.Vec
                )
                v_t: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    vec, [0, 0], [1, 16], valid_shape=[1, 8], target_memory=pl.Mem.Vec
                )
                nc1: pl.Tile[[4, 24], pl.FP32, pl.Mem.Vec] = pl.tile.slice(
                    table_t, [4, 24], [0, 8], valid_shape=[4, 24]
                )
                s2: pl.Tile[[4, 16], pl.FP32, pl.Mem.Vec] = pl.tile.slice(nc1, [4, 16], [0, 8])
                nc3: pl.Tile[[4, 16], pl.FP32, pl.Mem.Vec] = pl.tile.slice(
                    s2, [4, 16], [0, 0], valid_shape=[4, 8]
                )
                prod: pl.Tile[[4, 16], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(nc3, v_t)
                out = pl.store(prod, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                table: pl.Tensor[[4, 32], pl.FP32],
                vec: pl.Tensor[[1, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[4, 16], pl.FP32]],
            ) -> pl.Tensor[[4, 16], pl.FP32]:
                table_t: pl.Tile[[4, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    table, [0, 0], [4, 32], target_memory=pl.Mem.Vec
                )
                v_t: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    vec, [0, 0], [1, 16], valid_shape=[1, 8], target_memory=pl.Mem.Vec
                )
                nc3_textract: pl.Tile[[4, 16], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    table_t, 0, 16, shape=[4, 16], target_memory=pl.Mem.Vec
                )
                nc3_valid: pl.Tile[[4, 16], pl.FP32, pl.Mem.Vec] = pl.tile.set_validshape(
                    nc3_textract, 4, 8
                )
                prod: pl.Tile[[4, 16], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(nc3_valid, v_t)
                out = pl.store(prod, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_narrowed_slice_of_fp16_iter_arg_does_not_peel_past_carry(self):
        """A narrowed 4-arg ``tile.slice`` chained from a non-FP32 loop
        ``IterArg`` must extract from the loop carry, not peel past it to the
        pre-loop initializer's base tile."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                table: pl.Tensor[[8, 32], pl.FP16],
                vec: pl.Tensor[[1, 16], pl.FP16],
                out: pl.Out[pl.Tensor[[4, 16], pl.FP16]],
            ) -> pl.Tensor[[4, 16], pl.FP16]:
                table_t: pl.Tile[[8, 32], pl.FP16, pl.Mem.Vec] = pl.tile.load(
                    table, [0, 0], [8, 32], target_memory=pl.Mem.Vec
                )
                v_t: pl.Tile[[1, 16], pl.FP16, pl.Mem.Vec] = pl.tile.load(
                    vec, [0, 0], [1, 16], valid_shape=[1, 8], target_memory=pl.Mem.Vec
                )
                s0: pl.Tile[[4, 32], pl.FP16, pl.Mem.Vec] = pl.tile.slice(table_t, [4, 32], [4, 0])
                init_raw: pl.Tile[[4, 16], pl.FP16, pl.Mem.Vec] = pl.tile.full(
                    [4, 16], dtype=pl.FP16, value=0.0
                )
                init_out: pl.Tile[[4, 16], pl.FP16, pl.Mem.Vec] = pl.tile.set_validshape(
                    init_raw, 4, 8
                )
                for _i, (carry, acc) in pl.range(2, init_values=(s0, init_out)):
                    s1: pl.Tile[[4, 32], pl.FP16, pl.Mem.Vec] = pl.tile.slice(carry, [4, 32], [0, 0])
                    nc2: pl.Tile[[4, 16], pl.FP16, pl.Mem.Vec] = pl.tile.slice(
                        s1, [4, 16], [0, 0], valid_shape=[4, 8]
                    )
                    prod: pl.Tile[[4, 16], pl.FP16, pl.Mem.Vec] = pl.tile.col_expand_mul(nc2, v_t)
                    next_carry: pl.Tile[[4, 32], pl.FP16, pl.Mem.Vec] = pl.tile.adds(carry, 1.0)
                    carry_end, acc_end = pl.yield_(next_carry, prod)
                out = pl.store(acc_end, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                table: pl.Tensor[[8, 32], pl.FP16],
                vec: pl.Tensor[[1, 16], pl.FP16],
                out: pl.Out[pl.Tensor[[4, 16], pl.FP16]],
            ) -> pl.Tensor[[4, 16], pl.FP16]:
                table_t: pl.Tile[[8, 32], pl.FP16, pl.Mem.Vec] = pl.tile.load(
                    table, [0, 0], [8, 32], target_memory=pl.Mem.Vec
                )
                v_t: pl.Tile[[1, 16], pl.FP16, pl.Mem.Vec] = pl.tile.load(
                    vec, [0, 0], [1, 16], valid_shape=[1, 8], target_memory=pl.Mem.Vec
                )
                s0: pl.Tile[[4, 32], pl.FP16, pl.Mem.Vec] = pl.tile.slice(table_t, [4, 32], [4, 0])
                init_raw: pl.Tile[[4, 16], pl.FP16, pl.Mem.Vec] = pl.tile.full(
                    [4, 16], dtype=pl.FP16, value=0.0
                )
                init_out: pl.Tile[[4, 16], pl.FP16, pl.Mem.Vec] = pl.tile.set_validshape(
                    init_raw, 4, 8
                )
                for _i, (carry, acc) in pl.range(2, init_values=(s0, init_out)):
                    nc2_textract: pl.Tile[[4, 16], pl.FP16, pl.Mem.Vec] = pl.tile.extract(
                        carry, 0, 0, shape=[4, 16], target_memory=pl.Mem.Vec
                    )
                    nc2_valid: pl.Tile[[4, 16], pl.FP16, pl.Mem.Vec] = pl.tile.set_validshape(
                        nc2_textract, 4, 8
                    )
                    prod: pl.Tile[[4, 16], pl.FP16, pl.Mem.Vec] = pl.tile.col_expand_mul(nc2_valid, v_t)
                    next_carry: pl.Tile[[4, 32], pl.FP16, pl.Mem.Vec] = pl.tile.adds(carry, 1.0)
                    carry_end, acc_end = pl.yield_(next_carry, prod)
                out = pl.store(acc_end, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_canonical_slice_of_narrowed_slice_preserves_valid_shape_and_materializes(self):
        """A 3-arg ``tile.slice`` chained on a narrowed 4-arg Vec slice must
        peel to the root tile, materialize before ``tile.col_expand_mul``, and
        preserve its inherited narrowed ``valid_shape``."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                table: pl.Tensor[[4, 32], pl.FP32],
                vec: pl.Tensor[[1, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[4, 16], pl.FP32]],
            ) -> pl.Tensor[[4, 16], pl.FP32]:
                table_t: pl.Tile[[4, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    table, [0, 0], [4, 32], target_memory=pl.Mem.Vec
                )
                v_t: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    vec, [0, 0], [1, 16], valid_shape=[1, 8], target_memory=pl.Mem.Vec
                )
                nc1: pl.Tile[[4, 24], pl.FP32, pl.Mem.Vec] = pl.tile.slice(
                    table_t, [4, 24], [0, 8], valid_shape=[4, 8]
                )
                s2: pl.Tile[[4, 16], pl.FP32, pl.Mem.Vec] = pl.tile.slice(nc1, [4, 16], [0, 0])
                prod: pl.Tile[[4, 16], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(s2, v_t)
                out = pl.store(prod, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                table: pl.Tensor[[4, 32], pl.FP32],
                vec: pl.Tensor[[1, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[4, 16], pl.FP32]],
            ) -> pl.Tensor[[4, 16], pl.FP32]:
                table_t: pl.Tile[[4, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    table, [0, 0], [4, 32], target_memory=pl.Mem.Vec
                )
                v_t: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    vec, [0, 0], [1, 16], valid_shape=[1, 8], target_memory=pl.Mem.Vec
                )
                s2_textract: pl.Tile[[4, 16], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    table_t, 0, 8, shape=[4, 16], target_memory=pl.Mem.Vec
                )
                s2_valid: pl.Tile[[4, 16], pl.FP32, pl.Mem.Vec] = pl.tile.set_validshape(
                    s2_textract, 4, 8
                )
                prod: pl.Tile[[4, 16], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(s2_valid, v_t)
                out = pl.store(prod, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_unaligned_narrowed_slice_write_destination_preserves_source_storage(self):
        """A scalar write (`tile.write`) to an unaligned 4-arg slice must stay on
        the source-aliasing view rather than writing into a detached extract."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                table: pl.Tensor[[1, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
            ) -> pl.Tensor[[1, 32], pl.FP32]:
                table_t: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    table, [0, 0], [1, 32], target_memory=pl.Mem.Vec
                )
                c: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.slice(
                    table_t, [1, 16], [0, 1], valid_shape=[1, 8]
                )
                _written = pl.tile.write(c, [0, 0], 42.0)
                out = pl.store(table_t, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Before)

    def test_mutable_plain_alias_of_unaligned_narrowed_slice_materializes_at_read(self):
        """A plain SSA alias of a mutable unaligned 4-arg slice must not snapshot
        at alias assignment; it must materialize at the read site after any root write."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                table: pl.Tensor[[1, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
            ) -> pl.Tensor[[1, 16], pl.FP32]:
                table_t: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    table, [0, 0], [1, 32], target_memory=pl.Mem.Vec
                )
                n: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.slice(
                    table_t, [1, 16], [0, 1], valid_shape=[1, 8]
                )
                a: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = n
                _written = pl.tile.write(table_t, [0, 1], 42.0)
                scaled: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.muls(a, 0.5)
                out = pl.store(scaled, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                table: pl.Tensor[[1, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
            ) -> pl.Tensor[[1, 16], pl.FP32]:
                table_t: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    table, [0, 0], [1, 32], target_memory=pl.Mem.Vec
                )
                _written = pl.tile.write(table_t, [0, 1], 42.0)
                a_ext: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    table_t, 0, 1, shape=[1, 16], target_memory=pl.Mem.Vec
                )
                a_valid: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.set_validshape(a_ext, 1, 8)
                scaled: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.muls(a_valid, 0.5)
                out = pl.store(scaled, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_unaligned_narrowed_slice_loop_init_remaps_only_iter_arg(self):
        """Materializing an unaligned 4-arg slice loop initializer must replace
        only the ``IterArg`` init value so direct body reads of the slice after
        a root write still materialize against live storage."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                table: pl.Tensor[[1, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
            ) -> pl.Tensor[[1, 16], pl.FP32]:
                table_t: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    table, [0, 0], [1, 32], target_memory=pl.Mem.Vec
                )
                n: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.slice(
                    table_t, [1, 16], [0, 1], valid_shape=[1, 8]
                )
                for _i, (carry,) in pl.range(2, init_values=(n,)):
                    _written = pl.tile.write(table_t, [0, 1], 42.0)
                    fresh: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.muls(n, 0.5)
                    summed: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.add(carry, fresh)
                    res: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.yield_(summed)
                out = pl.store(res, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                table: pl.Tensor[[1, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
            ) -> pl.Tensor[[1, 16], pl.FP32]:
                table_t: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    table, [0, 0], [1, 32], target_memory=pl.Mem.Vec
                )
                n_init_ext: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    table_t, 0, 1, shape=[1, 16], target_memory=pl.Mem.Vec
                )
                n_init_valid: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.set_validshape(
                    n_init_ext, 1, 8
                )
                for _i, (carry,) in pl.range(2, init_values=(n_init_valid,)):
                    _written = pl.tile.write(table_t, [0, 1], 42.0)
                    n_body_ext: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                        table_t, 0, 1, shape=[1, 16], target_memory=pl.Mem.Vec
                    )
                    n_body_valid: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.set_validshape(
                        n_body_ext, 1, 8
                    )
                    fresh: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.muls(n_body_valid, 0.5)
                    summed: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.add(carry, fresh)
                    res: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.yield_(summed)
                out = pl.store(res, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_slice_of_unaligned_loop_carry_uses_remapped_iter_arg(self):
        """Slicing a loop ``IterArg`` whose initializer was materialized from an
        unaligned Vec slice must extract from the remapped ``IterArg`` (no stale SSA)."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                table: pl.Tensor[[8, 32], pl.FP16],
                vec: pl.Tensor[[1, 16], pl.FP16],
                out: pl.Out[pl.Tensor[[4, 16], pl.FP16]],
            ) -> pl.Tensor[[4, 16], pl.FP16]:
                table_t: pl.Tile[[8, 32], pl.FP16, pl.Mem.Vec] = pl.tile.load(
                    table, [0, 0], [8, 32], target_memory=pl.Mem.Vec
                )
                v_t: pl.Tile[[1, 16], pl.FP16, pl.Mem.Vec] = pl.tile.load(
                    vec, [0, 0], [1, 16], valid_shape=[1, 8], target_memory=pl.Mem.Vec
                )
                s0: pl.Tile[[4, 24], pl.FP16, pl.Mem.Vec] = pl.tile.slice(table_t, [4, 24], [0, 1])
                init_raw: pl.Tile[[4, 16], pl.FP16, pl.Mem.Vec] = pl.tile.full(
                    [4, 16], dtype=pl.FP16, value=0.0
                )
                init_out: pl.Tile[[4, 16], pl.FP16, pl.Mem.Vec] = pl.tile.set_validshape(
                    init_raw, 4, 8
                )
                for _i, (carry, acc) in pl.range(2, init_values=(s0, init_out)):
                    _w = pl.tile.write(table_t, [0, 1], pl.cast(1.0, pl.FP16))
                    nc2: pl.Tile[[4, 16], pl.FP16, pl.Mem.Vec] = pl.tile.slice(
                        carry, [4, 16], [0, 0], valid_shape=[4, 8]
                    )
                    prod: pl.Tile[[4, 16], pl.FP16, pl.Mem.Vec] = pl.tile.col_expand_mul(nc2, v_t)
                    next_carry: pl.Tile[[4, 24], pl.FP16, pl.Mem.Vec] = pl.tile.adds(carry, 1.0)
                    carry_end, acc_end = pl.yield_(next_carry, prod)
                out = pl.store(acc_end, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                table: pl.Tensor[[8, 32], pl.FP16],
                vec: pl.Tensor[[1, 16], pl.FP16],
                out: pl.Out[pl.Tensor[[4, 16], pl.FP16]],
            ) -> pl.Tensor[[4, 16], pl.FP16]:
                table_t: pl.Tile[[8, 32], pl.FP16, pl.Mem.Vec] = pl.tile.load(
                    table, [0, 0], [8, 32], target_memory=pl.Mem.Vec
                )
                v_t: pl.Tile[[1, 16], pl.FP16, pl.Mem.Vec] = pl.tile.load(
                    vec, [0, 0], [1, 16], valid_shape=[1, 8], target_memory=pl.Mem.Vec
                )
                init_raw: pl.Tile[[4, 16], pl.FP16, pl.Mem.Vec] = pl.tile.full(
                    [4, 16], dtype=pl.FP16, value=0.0
                )
                init_out: pl.Tile[[4, 16], pl.FP16, pl.Mem.Vec] = pl.tile.set_validshape(
                    init_raw, 4, 8
                )
                s0_ext: pl.Tile[[4, 24], pl.FP16, pl.Mem.Vec] = pl.tile.extract(
                    table_t, 0, 1, shape=[4, 24], target_memory=pl.Mem.Vec
                )
                for _i, (carry, acc) in pl.range(2, init_values=(s0_ext, init_out)):
                    _w = pl.tile.write(table_t, [0, 1], pl.cast(1.0, pl.FP16))
                    nc2_ext: pl.Tile[[4, 16], pl.FP16, pl.Mem.Vec] = pl.tile.extract(
                        carry, 0, 0, shape=[4, 16], target_memory=pl.Mem.Vec
                    )
                    nc2_valid: pl.Tile[[4, 16], pl.FP16, pl.Mem.Vec] = pl.tile.set_validshape(
                        nc2_ext, 4, 8
                    )
                    prod: pl.Tile[[4, 16], pl.FP16, pl.Mem.Vec] = pl.tile.col_expand_mul(nc2_valid, v_t)
                    next_carry: pl.Tile[[4, 24], pl.FP16, pl.Mem.Vec] = pl.tile.adds(carry, 1.0)
                    carry_end, acc_end = pl.yield_(next_carry, prod)
                out = pl.store(acc_end, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_chained_slice_through_plain_alias_preserves_unaligned_and_narrowed_provenance(self):
        """A 3-arg ``tile.slice`` taken over a plain SSA alias of a narrowed 4-arg
        Vec slice must inherit non-canonical provenance and materialize for
        ``tile.col_expand_mul``."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[8, 32], pl.FP32],
                vec: pl.Tensor[[1, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
            ) -> pl.Tensor[[8, 32], pl.FP32]:
                x_t: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [8, 32], valid_shape=[8, 16], target_memory=pl.Mem.Vec
                )
                vec_t: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    vec, [0, 0], [1, 32], target_memory=pl.Mem.Vec
                )
                n: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.slice(
                    vec_t, [1, 32], [0, 0], valid_shape=[1, 16]
                )
                a: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = n
                s2: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.slice(a, [1, 32], [0, 0])
                prod: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(x_t, s2)
                out = pl.store(prod, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[8, 32], pl.FP32],
                vec: pl.Tensor[[1, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
            ) -> pl.Tensor[[8, 32], pl.FP32]:
                x_t: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [8, 32], valid_shape=[8, 16], target_memory=pl.Mem.Vec
                )
                vec_t: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    vec, [0, 0], [1, 32], target_memory=pl.Mem.Vec
                )
                s2_ext: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    vec_t, 0, 0, shape=[1, 32], target_memory=pl.Mem.Vec
                )
                s2_valid: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.set_validshape(s2_ext, 1, 16)
                prod: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(x_t, s2_valid)
                out = pl.store(prod, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_narrowed_slice_inheriting_int32_valid_extent_casts_to_index(self):
        """Materializing a 4-arg Vec slice that inherits an INT32 valid extent
        on the non-narrowed axis must cast that extent to INDEX before calling
        ``tile.set_validshape``."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[8, 32], pl.FP32],
                vec: pl.Tensor[[1, 32], pl.FP32],
                n: pl.Scalar[pl.INT32],
                out: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
            ) -> pl.Tensor[[8, 32], pl.FP32]:
                x_t: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x,
                    [0, 0],
                    [8, 32],
                    valid_shape=[8, pl.min(n, pl.cast(16, pl.INT32))],
                    target_memory=pl.Mem.Vec,
                )
                vec_t: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    vec,
                    [0, 0],
                    [1, 32],
                    valid_shape=[1, pl.min(n, pl.cast(16, pl.INT32))],
                    target_memory=pl.Mem.Vec,
                )
                x_narrow: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.slice(
                    x_t, [8, 32], [0, 0], valid_shape=[4, 24]
                )
                prod: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(x_narrow, vec_t)
                out = pl.store(prod, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[8, 32], pl.FP32],
                vec: pl.Tensor[[1, 32], pl.FP32],
                n: pl.Scalar[pl.INT32],
                out: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
            ) -> pl.Tensor[[8, 32], pl.FP32]:
                x_t: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x,
                    [0, 0],
                    [8, 32],
                    valid_shape=[8, pl.min(n, pl.cast(16, pl.INT32))],
                    target_memory=pl.Mem.Vec,
                )
                vec_t: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    vec,
                    [0, 0],
                    [1, 32],
                    valid_shape=[1, pl.min(n, pl.cast(16, pl.INT32))],
                    target_memory=pl.Mem.Vec,
                )
                x_ext: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    x_t, 0, 0, shape=[8, 32], target_memory=pl.Mem.Vec
                )
                v_idx = pl.cast(pl.min(n, pl.cast(16, pl.INT32)), pl.INDEX)
                x_valid: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.set_validshape(x_ext, 4, v_idx)
                prod: pl.Tile[
                    [8, 32],
                    pl.FP32,
                    pl.Mem.Vec,
                    pl.TileView(valid_shape=[4, pl.min(n, pl.cast(16, pl.INT32))]),
                ] = pl.tile.col_expand_mul(x_valid, vec_t)
                out = pl.store(prod, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_extract_folding_over_slice_of_remapped_loop_carry_uses_new_iter_arg(self):
        """Folding ``tile.extract`` over a canonical slice of a remapped loop
        ``IterArg`` must substitute the remapped ``IterArg`` rather than emitting
        a stale reference to the pre-remap ``IterArg``."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                table: pl.Tensor[[8, 32], pl.FP16],
                out: pl.Out[pl.Tensor[[4, 16], pl.FP16]],
            ) -> pl.Tensor[[4, 16], pl.FP16]:
                table_t: pl.Tile[[8, 32], pl.FP16, pl.Mem.Vec] = pl.tile.load(
                    table, [0, 0], [8, 32], target_memory=pl.Mem.Vec
                )
                s0: pl.Tile[[4, 24], pl.FP16, pl.Mem.Vec] = pl.tile.slice(table_t, [4, 24], [0, 1])
                init_out: pl.Tile[[4, 16], pl.FP16, pl.Mem.Vec] = pl.tile.full(
                    [4, 16], dtype=pl.FP16, value=0.0
                )
                for _i, (carry, acc) in pl.range(2, init_values=(s0, init_out)):
                    _w = pl.tile.write(table_t, [0, 1], pl.cast(1.0, pl.FP16))
                    s1: pl.Tile[[4, 16], pl.FP16, pl.Mem.Vec] = pl.tile.slice(carry, [4, 16], [0, 0])
                    ext: pl.Tile[[4, 16], pl.FP16, pl.Mem.Vec] = pl.tile.extract(
                        s1, 0, 0, shape=[4, 16], target_memory=pl.Mem.Vec
                    )
                    next_carry: pl.Tile[[4, 24], pl.FP16, pl.Mem.Vec] = pl.tile.adds(carry, 1.0)
                    carry_end, acc_end = pl.yield_(next_carry, ext)
                out = pl.store(acc_end, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                table: pl.Tensor[[8, 32], pl.FP16],
                out: pl.Out[pl.Tensor[[4, 16], pl.FP16]],
            ) -> pl.Tensor[[4, 16], pl.FP16]:
                table_t: pl.Tile[[8, 32], pl.FP16, pl.Mem.Vec] = pl.tile.load(
                    table, [0, 0], [8, 32], target_memory=pl.Mem.Vec
                )
                init_out: pl.Tile[[4, 16], pl.FP16, pl.Mem.Vec] = pl.tile.full(
                    [4, 16], dtype=pl.FP16, value=0.0
                )
                s0_ext: pl.Tile[[4, 24], pl.FP16, pl.Mem.Vec] = pl.tile.extract(
                    table_t, 0, 1, shape=[4, 24], target_memory=pl.Mem.Vec
                )
                for _i, (carry, acc) in pl.range(2, init_values=(s0_ext, init_out)):
                    _w = pl.tile.write(table_t, [0, 1], pl.cast(1.0, pl.FP16))
                    ext: pl.Tile[[4, 16], pl.FP16, pl.Mem.Vec] = pl.tile.extract(
                        carry, 0, 0, shape=[4, 16], target_memory=pl.Mem.Vec
                    )
                    next_carry: pl.Tile[[4, 24], pl.FP16, pl.Mem.Vec] = pl.tile.adds(carry, 1.0)
                    carry_end, acc_end = pl.yield_(next_carry, ext)
                out = pl.store(acc_end, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_immutable_narrowed_slice_consumed_via_plain_alias_materializes_at_definition(self):
        """An immutable aligned 4-arg Vec slice consumed only through a plain SSA
        alias must materialize once at its definition site (no duplicate extracts)."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[8, 32], pl.FP32],
                vec: pl.Tensor[[1, 32], pl.FP32],
                out0: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
                out1: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
            ) -> tuple[pl.Tensor[[8, 32], pl.FP32], pl.Tensor[[8, 32], pl.FP32]]:
                x_t: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [8, 32], valid_shape=[8, 16], target_memory=pl.Mem.Vec
                )
                vec_t: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    vec, [0, 0], [1, 32], target_memory=pl.Mem.Vec
                )
                n: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.slice(
                    vec_t, [1, 32], [0, 0], valid_shape=[1, 16]
                )
                a: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = n
                prod0: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(x_t, a)
                prod1: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_add(x_t, a)
                s0 = pl.store(prod0, [0, 0], out0)
                s1 = pl.store(prod1, [0, 0], out1)
                return s0, s1

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[8, 32], pl.FP32],
                vec: pl.Tensor[[1, 32], pl.FP32],
                out0: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
                out1: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
            ) -> tuple[pl.Tensor[[8, 32], pl.FP32], pl.Tensor[[8, 32], pl.FP32]]:
                x_t: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [8, 32], valid_shape=[8, 16], target_memory=pl.Mem.Vec
                )
                vec_t: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    vec, [0, 0], [1, 32], target_memory=pl.Mem.Vec
                )
                n_ext: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    vec_t, 0, 0, shape=[1, 32], target_memory=pl.Mem.Vec
                )
                n_valid: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.set_validshape(n_ext, 1, 16)
                a: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = n_valid
                prod0: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(x_t, a)
                prod1: pl.Tile[[8, 32], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_add(x_t, a)
                s0 = pl.store(prod0, [0, 0], out0)
                s1 = pl.store(prod1, [0, 0], out1)
                return s0, s1

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_slice_of_tile_write_result_defers_materialization_past_subsequent_write(self):
        """``tile.write`` aliases its result to its destination, so slicing the
        write result and later mutating the original tile must defer
        materialization to the ``col_expand_mul`` consumer rather than
        snapshotting stale data at the slice definition."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[8, 16], pl.FP32],
                t_in: pl.Tensor[[1, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[8, 16], pl.FP32]],
            ) -> pl.Tensor[[8, 16], pl.FP32]:
                x_t: pl.Tile[[8, 16], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [8, 16], valid_shape=[8, 8], target_memory=pl.Mem.Vec
                )
                t: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    t_in, [0, 0], [1, 32], target_memory=pl.Mem.Vec
                )
                w: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.write(t, [0, 0], 1.0)
                v: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.slice(
                    w, [1, 16], [0, 8], valid_shape=[1, 8]
                )
                pl.tile.write(t, [0, 8], 42.0)
                y: pl.Tile[[8, 16], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(x_t, v)
                out = pl.store(y, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[8, 16], pl.FP32],
                t_in: pl.Tensor[[1, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[8, 16], pl.FP32]],
            ) -> pl.Tensor[[8, 16], pl.FP32]:
                x_t: pl.Tile[[8, 16], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [8, 16], valid_shape=[8, 8], target_memory=pl.Mem.Vec
                )
                t: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    t_in, [0, 0], [1, 32], target_memory=pl.Mem.Vec
                )
                w: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.write(t, [0, 0], 1.0)
                pl.tile.write(t, [0, 8], 42.0)
                v_ext: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    w, 0, 8, shape=[1, 16], target_memory=pl.Mem.Vec
                )
                v_valid: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.set_validshape(v_ext, 1, 8)
                y: pl.Tile[[8, 16], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(x_t, v_valid)
                out = pl.store(y, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_write_through_reshaped_unaligned_slice_preserves_aliasing(self):
        """A zero-copy ``tile.reshape`` over an unaligned 4-arg slice must not
        materialize its operand when writing through the reshaped view."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                t_in: pl.Tensor[[1, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
            ) -> pl.Tensor[[1, 32], pl.FP32]:
                t: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    t_in, [0, 0], [1, 32], target_memory=pl.Mem.Vec
                )
                n: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.slice(
                    t, [1, 16], [0, 1], valid_shape=[1, 8]
                )
                a: pl.Tile[[2, 8], pl.FP32, pl.Mem.Vec] = pl.tile.reshape(n, [2, 8])
                pl.tile.write(a, [0, 0], 42.0)
                out = pl.store(t, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Before)

    def test_write_and_read_through_reshaped_unaligned_slice_materializes_at_read(self):
        """When an unaligned slice is reshaped, written through, and then read,
        the reshape stays zero-copy for the write and materializes + replays at
        the read consumer after the write."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                t_in: pl.Tensor[[1, 32], pl.FP32],
                out0: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
                out1: pl.Out[pl.Tensor[[2, 8], pl.FP32]],
            ) -> tuple[pl.Tensor[[1, 32], pl.FP32], pl.Tensor[[2, 8], pl.FP32]]:
                t: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    t_in, [0, 0], [1, 32], target_memory=pl.Mem.Vec
                )
                n: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.slice(
                    t, [1, 16], [0, 1], valid_shape=[1, 8]
                )
                a: pl.Tile[[2, 8], pl.FP32, pl.Mem.Vec] = pl.tile.reshape(n, [2, 8])
                pl.tile.write(a, [0, 0], 42.0)
                y: pl.Tile[[2, 8], pl.FP32, pl.Mem.Vec] = pl.tile.muls(a, 2.0)
                s0 = pl.store(t, [0, 0], out0)
                s1 = pl.store(y, [0, 0], out1)
                return s0, s1

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                t_in: pl.Tensor[[1, 32], pl.FP32],
                out0: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
                out1: pl.Out[pl.Tensor[[2, 8], pl.FP32]],
            ) -> tuple[pl.Tensor[[1, 32], pl.FP32], pl.Tensor[[2, 8], pl.FP32]]:
                t: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    t_in, [0, 0], [1, 32], target_memory=pl.Mem.Vec
                )
                n: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.slice(
                    t, [1, 16], [0, 1], valid_shape=[1, 8]
                )
                a: pl.Tile[[2, 8], pl.FP32, pl.Mem.Vec] = pl.tile.reshape(n, [2, 8])
                pl.tile.write(a, [0, 0], 42.0)
                n_ext: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    t, 0, 1, shape=[1, 16], target_memory=pl.Mem.Vec
                )
                n_valid: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.set_validshape(n_ext, 1, 8)
                a_mat = pl.tile.reshape(n_valid, [2, 8])
                y: pl.Tile[[2, 8], pl.FP32, pl.Mem.Vec] = pl.tile.muls(a_mat, 2.0)
                s0 = pl.store(t, [0, 0], out0)
                s1 = pl.store(y, [0, 0], out1)
                return s0, s1

        ir.assert_structural_equal(_run_pass(Before), Expected)

    @pytest.mark.parametrize("dtype", [pl.INT16, pl.INT32], ids=["int16", "int32"])
    @pytest.mark.parametrize(
        "backend_type", [BackendType.Ascend910, BackendType.Ascend950], ids=["a2a3", "a5"]
    )
    def test_narrowed_integer_col_expand_uses_arch_supported_copy_op(self, dtype, backend_type):
        """A2/A3 ``pto.textract`` rejects INT16/INT32, so materializing an
        aligned INT16/INT32 narrowed Vec slice for ``tile.col_expand_mul`` uses
        ``tile.adds(..., 0)`` on A2/A3 and ``tile.extract`` on A5."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[8, 32], dtype],
                c: pl.Tensor[[1, 32], dtype],
                out: pl.Out[pl.Tensor[[8, 32], dtype]],
            ) -> pl.Tensor[[8, 32], dtype]:
                x_t: pl.Tile[[8, 32], dtype, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [8, 32], valid_shape=[8, 16], target_memory=pl.Mem.Vec
                )
                c_t: pl.Tile[[1, 32], dtype, pl.Mem.Vec] = pl.tile.load(
                    c, [0, 0], [1, 32], target_memory=pl.Mem.Vec
                )
                c_narrow: pl.Tile[[1, 32], dtype, pl.Mem.Vec] = pl.tile.slice(
                    c_t, [1, 32], [0, 0], valid_shape=[1, 16]
                )
                prod: pl.Tile[[8, 32], dtype, pl.Mem.Vec] = pl.tile.col_expand_mul(x_t, c_narrow)
                out = pl.store(prod, [0, 0], out)
                return out

        @pl.program
        class ExpectedA2A3:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[8, 32], dtype],
                c: pl.Tensor[[1, 32], dtype],
                out: pl.Out[pl.Tensor[[8, 32], dtype]],
            ) -> pl.Tensor[[8, 32], dtype]:
                x_t: pl.Tile[[8, 32], dtype, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [8, 32], valid_shape=[8, 16], target_memory=pl.Mem.Vec
                )
                c_t: pl.Tile[[1, 32], dtype, pl.Mem.Vec] = pl.tile.load(
                    c, [0, 0], [1, 32], target_memory=pl.Mem.Vec
                )
                c_copy = pl.tile.adds(c_t, pl.const(0, dtype))
                c_valid = pl.tile.set_validshape(c_copy, 1, 16)
                prod: pl.Tile[[8, 32], dtype, pl.Mem.Vec] = pl.tile.col_expand_mul(x_t, c_valid)
                out = pl.store(prod, [0, 0], out)
                return out

        @pl.program
        class ExpectedA5:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[8, 32], dtype],
                c: pl.Tensor[[1, 32], dtype],
                out: pl.Out[pl.Tensor[[8, 32], dtype]],
            ) -> pl.Tensor[[8, 32], dtype]:
                x_t: pl.Tile[[8, 32], dtype, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [8, 32], valid_shape=[8, 16], target_memory=pl.Mem.Vec
                )
                c_t: pl.Tile[[1, 32], dtype, pl.Mem.Vec] = pl.tile.load(
                    c, [0, 0], [1, 32], target_memory=pl.Mem.Vec
                )
                c_ext: pl.Tile[[1, 32], dtype, pl.Mem.Vec] = pl.tile.extract(
                    c_t, 0, 0, shape=[1, 32], target_memory=pl.Mem.Vec
                )
                c_valid: pl.Tile[[1, 32], dtype, pl.Mem.Vec] = pl.tile.set_validshape(c_ext, 1, 16)
                prod: pl.Tile[[8, 32], dtype, pl.Mem.Vec] = pl.tile.col_expand_mul(x_t, c_valid)
                out = pl.store(prod, [0, 0], out)
                return out

        reset_for_testing()
        set_backend_type(backend_type)
        try:
            expected = ExpectedA2A3 if backend_type == BackendType.Ascend910 else ExpectedA5
            ir.assert_structural_equal(_run_pass(Before), expected)
        finally:
            reset_for_testing()

    @pytest.mark.parametrize(
        ("dtype", "carrier"),
        [(pl.INT16, pl.FP16), (pl.INT32, pl.FP32)],
        ids=["int16", "int32"],
    )
    def test_unaligned_integer_slice_a2a3_extracts_via_equal_width_carrier(self, dtype, carrier):
        """An unaligned INT16/INT32 Vec slice on A2/A3 cannot use ``tile.adds``
        on an unaligned subview or ``pto.textract`` directly on i16/i32; it
        must reinterpret through an equal-width A2/A3 textract carrier dtype."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[8, 16], dtype],
                table: pl.Tensor[[1, 32], dtype],
                out: pl.Out[pl.Tensor[[8, 16], dtype]],
            ) -> pl.Tensor[[8, 16], dtype]:
                x_t: pl.Tile[[8, 16], dtype, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [8, 16], valid_shape=[8, 8], target_memory=pl.Mem.Vec
                )
                table_t: pl.Tile[[1, 32], dtype, pl.Mem.Vec] = pl.tile.load(
                    table, [0, 0], [1, 32], target_memory=pl.Mem.Vec
                )
                v: pl.Tile[[1, 16], dtype, pl.Mem.Vec] = pl.tile.slice(
                    table_t, [1, 16], [0, 1], valid_shape=[1, 8]
                )
                prod: pl.Tile[[8, 16], dtype, pl.Mem.Vec] = pl.tile.col_expand_mul(x_t, v)
                out = pl.store(prod, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[8, 16], dtype],
                table: pl.Tensor[[1, 32], dtype],
                out: pl.Out[pl.Tensor[[8, 16], dtype]],
            ) -> pl.Tensor[[8, 16], dtype]:
                x_t: pl.Tile[[8, 16], dtype, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [8, 16], valid_shape=[8, 8], target_memory=pl.Mem.Vec
                )
                table_t: pl.Tile[[1, 32], dtype, pl.Mem.Vec] = pl.tile.load(
                    table, [0, 0], [1, 32], target_memory=pl.Mem.Vec
                )
                src_carrier = pl.tile.reinterpret_view(table_t, dtype=carrier)
                ext: pl.Tile[[1, 16], carrier, pl.Mem.Vec] = pl.tile.extract(
                    src_carrier, 0, 1, shape=[1, 16], target_memory=pl.Mem.Vec
                )
                ext_valid = pl.tile.set_validshape(ext, 1, 8)
                reinterp = pl.tile.reinterpret_view(ext_valid, dtype=dtype)
                prod: pl.Tile[[8, 16], dtype, pl.Mem.Vec] = pl.tile.col_expand_mul(x_t, reinterp)
                out = pl.store(prod, [0, 0], out)
                return out

        reset_for_testing()
        set_backend_type(BackendType.Ascend910)
        try:
            ir.assert_structural_equal(_run_pass(Before), Expected)
        finally:
            reset_for_testing()

    @pytest.mark.parametrize(
        ("dtype", "carrier"),
        [(pl.INT16, pl.FP16), (pl.INT32, pl.FP32)],
        ids=["int16", "int32"],
    )
    @pytest.mark.parametrize(
        "backend_type", [BackendType.Ascend910, BackendType.Ascend950], ids=["a2a3", "a5"]
    )
    def test_canonical_aligned_shifted_integer_col_expand_avoids_illegal_a2a3_lazy_textract(
        self, dtype, carrier, backend_type
    ):
        """A canonical 3-arg aligned contiguous shifted INT16/INT32 Vec slice
        feeding ``tile.col_expand_mul`` must materialize via equal-width carrier
        ``tile.extract`` on A2/A3 (never falling through to illegal lazy
        ``i16``/``i32`` ``pto.textract`` or inplace-safe ``tile.adds``), while
        staying zero-copy on A5."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[8, 32], dtype],
                c: pl.Tensor[[2, 32], dtype],
                out: pl.Out[pl.Tensor[[8, 32], dtype]],
            ) -> pl.Tensor[[8, 32], dtype]:
                x_t: pl.Tile[[8, 32], dtype, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [8, 32], target_memory=pl.Mem.Vec
                )
                c_t: pl.Tile[[2, 32], dtype, pl.Mem.Vec] = pl.tile.load(
                    c, [0, 0], [2, 32], target_memory=pl.Mem.Vec
                )
                row: pl.Tile[[1, 32], dtype, pl.Mem.Vec] = pl.tile.slice(c_t, [1, 32], [1, 0])
                prod: pl.Tile[[8, 32], dtype, pl.Mem.Vec] = pl.tile.col_expand_mul(x_t, row)
                out = pl.store(prod, [0, 0], out)
                return out

        @pl.program
        class ExpectedA2A3:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[8, 32], dtype],
                c: pl.Tensor[[2, 32], dtype],
                out: pl.Out[pl.Tensor[[8, 32], dtype]],
            ) -> pl.Tensor[[8, 32], dtype]:
                x_t: pl.Tile[[8, 32], dtype, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [8, 32], target_memory=pl.Mem.Vec
                )
                c_t: pl.Tile[[2, 32], dtype, pl.Mem.Vec] = pl.tile.load(
                    c, [0, 0], [2, 32], target_memory=pl.Mem.Vec
                )
                src_carrier = pl.tile.reinterpret_view(c_t, dtype=carrier)
                ext: pl.Tile[[1, 32], carrier, pl.Mem.Vec] = pl.tile.extract(
                    src_carrier, 1, 0, shape=[1, 32], target_memory=pl.Mem.Vec
                )
                reinterp = pl.tile.reinterpret_view(ext, dtype=dtype)
                prod: pl.Tile[[8, 32], dtype, pl.Mem.Vec] = pl.tile.col_expand_mul(x_t, reinterp)
                out = pl.store(prod, [0, 0], out)
                return out

        reset_for_testing()
        set_backend_type(backend_type)
        try:
            expected = ExpectedA2A3 if backend_type == BackendType.Ascend910 else Before
            ir.assert_structural_equal(_run_pass(Before), expected)
        finally:
            reset_for_testing()

    def test_non_contiguous_aligned_int32_col_expand_a2a3_uses_not_inplace_safe_carrier_extract(self):
        """A non-contiguous aligned INT32 window (`[8, 16]` at `[0, 8]` of
        `[8, 32]`) on A2/A3 must not use inplace-safe ``tile.adds`` (whose
        result MemoryReuse can overlap onto base, #2010); it must use the
        ``.not_inplace_safe()`` equal-width carrier ``tile.extract``."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                t_in: pl.Tensor[[8, 32], pl.INT32],
                c: pl.Tensor[[1, 16], pl.INT32],
                out: pl.Out[pl.Tensor[[8, 16], pl.INT32]],
            ) -> pl.Tensor[[8, 16], pl.INT32]:
                t: pl.Tile[[8, 32], pl.INT32, pl.Mem.Vec] = pl.tile.load(
                    t_in, [0, 0], [8, 32], target_memory=pl.Mem.Vec
                )
                c_t: pl.Tile[[1, 16], pl.INT32, pl.Mem.Vec] = pl.tile.load(
                    c, [0, 0], [1, 16], target_memory=pl.Mem.Vec
                )
                sub: pl.Tile[[8, 16], pl.INT32, pl.Mem.Vec] = pl.tile.slice(t, [8, 16], [0, 8])
                prod: pl.Tile[[8, 16], pl.INT32, pl.Mem.Vec] = pl.tile.col_expand_mul(sub, c_t)
                out = pl.store(prod, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                t_in: pl.Tensor[[8, 32], pl.INT32],
                c: pl.Tensor[[1, 16], pl.INT32],
                out: pl.Out[pl.Tensor[[8, 16], pl.INT32]],
            ) -> pl.Tensor[[8, 16], pl.INT32]:
                t: pl.Tile[[8, 32], pl.INT32, pl.Mem.Vec] = pl.tile.load(
                    t_in, [0, 0], [8, 32], target_memory=pl.Mem.Vec
                )
                c_t: pl.Tile[[1, 16], pl.INT32, pl.Mem.Vec] = pl.tile.load(
                    c, [0, 0], [1, 16], target_memory=pl.Mem.Vec
                )
                src_carrier = pl.tile.reinterpret_view(t, dtype=pl.FP32)
                ext: pl.Tile[[8, 16], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    src_carrier, 0, 8, shape=[8, 16], target_memory=pl.Mem.Vec
                )
                reinterp = pl.tile.reinterpret_view(ext, dtype=pl.INT32)
                prod: pl.Tile[[8, 16], pl.INT32, pl.Mem.Vec] = pl.tile.col_expand_mul(reinterp, c_t)
                out = pl.store(prod, [0, 0], out)
                return out

        reset_for_testing()
        set_backend_type(BackendType.Ascend910)
        try:
            ir.assert_structural_equal(_run_pass(Before), Expected)
        finally:
            reset_for_testing()

    @staticmethod
    def _build_four_arg_slice_chain_program(
        chain_len: int,
        consumer_count: int,
        *,
        col_offset: int,
        prefix_canonical: bool = False,
    ) -> ir.Program:
        """Build an InCore program with a chain of ``chain_len`` tracked 4-arg
        Vec slices followed by ``consumer_count`` ordinary ``tile.muls`` uses of
        the final slice."""
        lines = [
            "@pl.program",
            "class Program:",
            "    @pl.function(type=pl.FunctionType.InCore)",
            "    def kernel(",
            "        self,",
            "        table: pl.Tensor[[1, 32], pl.FP32],",
            "        out: pl.Out[pl.Tensor[[1, 16], pl.FP32]],",
            "    ) -> pl.Tensor[[1, 16], pl.FP32]:",
            "        table_t: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec] = pl.tile.load(",
            "            table, [0, 0], [1, 32], target_memory=pl.Mem.Vec",
            "        )",
        ]
        prev = "table_t"
        first_col = col_offset
        if prefix_canonical:
            lines.append(
                f"        c0: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = "
                f"pl.tile.slice(table_t, [1, 16], [0, {col_offset}])"
            )
            prev = "c0"
            first_col = 0
        for idx in range(chain_len):
            step_col = first_col if idx == 0 else 0
            valid_cols = 8 if idx == chain_len - 1 else 16
            cur = f"s_{idx}"
            lines.append(
                f"        {cur}: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = "
                f"pl.tile.slice({prev}, [1, 16], [0, {step_col}], valid_shape=[1, {valid_cols}])"
            )
            prev = cur
        for idx in range(consumer_count):
            lines.append(
                f"        m_{idx}: pl.Tile[[1, 16], pl.FP32, pl.Mem.Vec] = pl.tile.muls({prev}, 0.5)"
            )
        lines.append(f"        out = pl.store(m_{consumer_count - 1}, [0, 0], out)")
        lines.append("        return out")
        return pl.parse_program("\n".join(lines) + "\n")

    @pytest.mark.parametrize("prefix_canonical", [False, True], ids=["direct", "with-canonical-ancestor"])
    def test_unaligned_four_arg_slice_chain_materializes_once_and_drops_chain(self, prefix_canonical):
        """A chain of tracked 4-arg Vec slices with many ordinary consumers of
        the tail slice materializes once at the tail definition and drops every
        dead slice in the chain."""
        before = self._build_four_arg_slice_chain_program(
            chain_len=16,
            consumer_count=16,
            col_offset=1,
            prefix_canonical=prefix_canonical,
        )
        after = _run_pass(before)
        kernel = after.get_function("kernel")
        assert kernel is not None
        assert isinstance(kernel.body, ir.SeqStmts)

        tile_slice_op = ir.get_op("tile.slice").name
        tile_extract_op = ir.get_op("tile.extract").name
        tile_set_validshape_op = ir.get_op("tile.set_validshape").name
        tile_muls_op = ir.get_op("tile.muls").name

        op_names = [
            stmt.value.op.name
            for stmt in kernel.body.stmts
            if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
        ]
        assert op_names.count(tile_slice_op) == 0
        assert op_names.count(tile_extract_op) == 1
        assert op_names.count(tile_set_validshape_op) == 1
        assert op_names.count(tile_muls_op) == 16

        set_valid_stmts = [
            stmt
            for stmt in kernel.body.stmts
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == tile_set_validshape_op
        ]
        assert len(set_valid_stmts) == 1
        materialized_var = set_valid_stmts[0].var
        muls_stmts = [
            stmt
            for stmt in kernel.body.stmts
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == tile_muls_op
        ]
        for stmt in muls_stmts:
            assert isinstance(stmt.value, ir.Call)
            ir.assert_structural_equal(stmt.value.args[0], materialized_var)

    def test_aligned_four_arg_slice_chain_left_untouched_and_scales_linearly(self):
        """An aligned chain of K tracked 4-arg Vec slices with K ordinary
        consumers (no canonical ancestor) stays untouched and runs without
        quadratic ancestor-walk blowup."""

        def run_timed(size: int, repeats: int = 3) -> float:
            before = self._build_four_arg_slice_chain_program(
                chain_len=size,
                consumer_count=size,
                col_offset=0,
                prefix_canonical=False,
            )
            best = float("inf")
            for _ in range(repeats):
                with passes.PassContext([], passes.VerificationLevel.NONE):
                    start = time.perf_counter()
                    after = passes.canonicalize_tile_slice()(before)
                    best = min(best, time.perf_counter() - start)
            if size <= 100:
                ir.assert_structural_equal(after, before)
            return best

        run_timed(32, repeats=1)
        small = run_timed(100)
        large = run_timed(800)
        # An 8x size increase is ~8x under O(N) vs ~64x under O(N^2).
        assert large < small * 24 + 0.1, (small, large)


class TestVecExtractPlacement:
    """A Vec slice is materialized by replacing its DEFINITION when nothing in the
    function writes its storage, so the extract stays where the author wrote the
    slice. A slice whose storage may be written keeps the consumer-site extract,
    which is the only placement that reads what the view would have read."""

    def test_deferred_yield_extract_stays_inside_trailing_split_aiv_scope(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self, x: pl.Tensor[[16, 8], pl.FP32], out: pl.Out[pl.Tensor[[16, 1], pl.FP32]]
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                pl.func_attr({"split_aiv": True})
                local = pl.tile.load(x, [0, 0], [16, 8], target_memory=pl.Mem.Vec)
                seed = pl.tile.load(x, [0, 0], [16, 1], target_memory=pl.Mem.Vec)
                for _i, (_carry,) in pl.range(2, init_values=(seed,)):
                    for _lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                        head = pl.tile.slice(local, [16, 1], [0, 1])
                        _padded = pl.tile.fillpad_inplace(local, pad_value=0)
                    result = pl.yield_(head)
                return pl.tile.store(result, [0, 0], out)

        # The source write requires a consumer-site copy. The yield reads the
        # slice after the write, while the copy still executes in the split region.
        after = _run_pass(Before)
        props = passes.IRPropertySet()
        props.insert(passes.IRProperty.AivSplitValid)
        assert [d.message for d in passes.PropertyVerifierRegistry.verify(props, after)] == []
        kernel = after.get_function("kernel")
        assert kernel is not None
        assert isinstance(kernel.body, ir.SeqStmts)
        loop = kernel.body.stmts[2]
        assert isinstance(loop, ir.ForStmt)
        (region,) = loop.body.stmts.stmts
        assert isinstance(region, ir.SplitAivScopeStmt)
        assert isinstance(region.body, ir.SeqStmts)
        extract = region.body.stmts[-1]
        assert isinstance(extract, ir.AssignStmt)
        assert isinstance(extract.value, ir.Call)
        assert extract.value.op.name == ir.get_op("tile.extract").name
        ir.assert_structural_equal(loop.body.yield_values[0], extract.var)

    def test_extract_stays_in_the_split_aiv_region_that_defines_the_slice(self):
        """A slice written in a ``NONE`` region and consumed in the next
        ``UP_DOWN`` region is extracted inside ``NONE``. A consumer-site extract
        would move the read into ``UP_DOWN``, where LowerAutoVectorSplit sees a
        full-width vector op the author never wrote there."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                scores: pl.Tensor[[16, 256], pl.FP32],
                meta: pl.Tensor[[4, 256], pl.FP32],
                row_off: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[16, 256], pl.FP32]],
            ) -> pl.Tensor[[16, 256], pl.FP32]:
                local: pl.Tile[[16, 256], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    scores, [0, 0], [16, 256], target_memory=pl.Mem.Vec
                )
                meta_t: pl.Tile[[4, 256], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    meta, [0, 0], [4, 256], target_memory=pl.Mem.Vec
                )
                for _lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                    coeff: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.slice(
                        meta_t, [1, 256], [row_off, 0]
                    )
                for _aiv_id in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                    scaled: pl.Tile[[16, 256], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(local, coeff)
                    out = pl.store(scaled, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                scores: pl.Tensor[[16, 256], pl.FP32],
                meta: pl.Tensor[[4, 256], pl.FP32],
                row_off: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[16, 256], pl.FP32]],
            ) -> pl.Tensor[[16, 256], pl.FP32]:
                local: pl.Tile[[16, 256], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    scores, [0, 0], [16, 256], target_memory=pl.Mem.Vec
                )
                meta_t: pl.Tile[[4, 256], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    meta, [0, 0], [4, 256], target_memory=pl.Mem.Vec
                )
                for _lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                    coeff_ext: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                        meta_t, row_off, 0, shape=[1, 256], target_memory=pl.Mem.Vec
                    )
                for _aiv_id in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                    scaled: pl.Tile[[16, 256], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(local, coeff_ext)
                    out = pl.store(scaled, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_slice_with_multiple_consumers_extracted_once(self):
        """Every consumer reads the one definition-site extract instead of each
        receiving its own copy."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                scores: pl.Tensor[[16, 256], pl.FP32],
                gamma: pl.Tensor[[1, 256], pl.FP32],
                row_off: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[1, 256], pl.FP32]],
            ) -> pl.Tensor[[1, 256], pl.FP32]:
                local: pl.Tile[[16, 256], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    scores, [0, 0], [16, 256], target_memory=pl.Mem.Vec
                )
                gamma_t: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    gamma, [0, 0], [1, 256], target_memory=pl.Mem.Vec
                )
                row: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.slice(local, [1, 256], [row_off, 0])
                scaled: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(row, gamma_t)
                shifted: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_add(row, gamma_t)
                stored = pl.store(scaled, [0, 0], out)
                out = pl.store(shifted, [0, 0], stored)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                scores: pl.Tensor[[16, 256], pl.FP32],
                gamma: pl.Tensor[[1, 256], pl.FP32],
                row_off: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[1, 256], pl.FP32]],
            ) -> pl.Tensor[[1, 256], pl.FP32]:
                local: pl.Tile[[16, 256], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    scores, [0, 0], [16, 256], target_memory=pl.Mem.Vec
                )
                gamma_t: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    gamma, [0, 0], [1, 256], target_memory=pl.Mem.Vec
                )
                row_ext: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    local, row_off, 0, shape=[1, 256], target_memory=pl.Mem.Vec
                )
                scaled: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(row_ext, gamma_t)
                shifted: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_add(row_ext, gamma_t)
                stored = pl.store(scaled, [0, 0], out)
                out = pl.store(shifted, [0, 0], stored)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_written_source_keeps_consumer_site_extract(self):
        """An in-place write to the source between the slice and its consumer
        makes a definition-site copy read stale rows, so the extract is placed
        immediately before the consumer, after the write."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                scores: pl.Tensor[[16, 256], pl.FP32],
                gamma: pl.Tensor[[1, 256], pl.FP32],
                row_off: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[1, 256], pl.FP32]],
            ) -> pl.Tensor[[1, 256], pl.FP32]:
                local: pl.Tile[[16, 256], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    scores, [0, 0], [16, 256], target_memory=pl.Mem.Vec
                )
                gamma_t: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    gamma, [0, 0], [1, 256], target_memory=pl.Mem.Vec
                )
                row: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.slice(local, [1, 256], [row_off, 0])
                _padded: pl.Tile[[16, 256], pl.FP32, pl.Mem.Vec] = pl.tile.fillpad_inplace(local, pad_value=0)
                scaled: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(row, gamma_t)
                out = pl.store(scaled, [0, 0], out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                scores: pl.Tensor[[16, 256], pl.FP32],
                gamma: pl.Tensor[[1, 256], pl.FP32],
                row_off: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[1, 256], pl.FP32]],
            ) -> pl.Tensor[[1, 256], pl.FP32]:
                local: pl.Tile[[16, 256], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    scores, [0, 0], [16, 256], target_memory=pl.Mem.Vec
                )
                gamma_t: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    gamma, [0, 0], [1, 256], target_memory=pl.Mem.Vec
                )
                _padded: pl.Tile[[16, 256], pl.FP32, pl.Mem.Vec] = pl.tile.fillpad_inplace(local, pad_value=0)
                row_ext: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    local, row_off, 0, shape=[1, 256], target_memory=pl.Mem.Vec
                )
                scaled: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec] = pl.tile.col_expand_mul(row_ext, gamma_t)
                out = pl.store(scaled, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_chained_slice_rebased_onto_definition_site_extract(self):
        """A slice of a materialized slice is rebased onto the extract. Relative
        to the original source, column 1 + 7 = 8 is 32-byte aligned; relative to
        the extract's fresh buffer the chained column 7 is not, so the chained
        slice must be materialized from the extract too."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 8], pl.FP32]],
            ) -> pl.Tensor[[16, 8], pl.FP32]:
                local: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [16, 16], target_memory=pl.Mem.Vec
                )
                wide: pl.Tile[[16, 8], pl.FP32, pl.Mem.Vec] = pl.tile.slice(local, [16, 8], [0, 1])
                wide_scaled: pl.Tile[[16, 8], pl.FP32, pl.Mem.Vec] = pl.tile.muls(wide, 0.5)
                col: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.slice(wide, [16, 1], [0, 7])
                col_scaled: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.muls(col, 0.5)
                stored = pl.store(wide_scaled, [0, 0], out)
                out = pl.store(col_scaled, [0, 0], stored)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 8], pl.FP32]],
            ) -> pl.Tensor[[16, 8], pl.FP32]:
                local: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [16, 16], target_memory=pl.Mem.Vec
                )
                wide_ext: pl.Tile[[16, 8], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    local, 0, 1, shape=[16, 8], target_memory=pl.Mem.Vec
                )
                wide_scaled: pl.Tile[[16, 8], pl.FP32, pl.Mem.Vec] = pl.tile.muls(wide_ext, 0.5)
                col_ext: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.extract(
                    wide_ext, 0, 7, shape=[16, 1], target_memory=pl.Mem.Vec
                )
                col_scaled: pl.Tile[[16, 1], pl.FP32, pl.Mem.Vec] = pl.tile.muls(col_ext, 0.5)
                stored = pl.store(wide_scaled, [0, 0], out)
                out = pl.store(col_scaled, [0, 0], stored)
                return out

        ir.assert_structural_equal(_run_pass(Before), Expected)


class TestNoOp:
    """Cases the pass must leave untouched."""

    def test_rank_reduced_packed_column_keeps_its_original_window(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.AIV)
            def kernel(
                self, src: pl.Tensor[[32, 128], pl.FP4E2M1X2], out: pl.Out[pl.Tensor[[1, 64], pl.BF16]]
            ) -> pl.Tensor[[1, 64], pl.BF16]:
                packed = pl.tile.load(src, [0, 0], [32, 128])
                column = pl.tile.slice(packed, [32, 1], [0, 1], drop_dims=[1])
                return pl.tile.store(pl.cast(column, pl.BF16), [0, 0], out)

        ir.assert_structural_equal(_run_pass(Before), Before)

    def test_program_without_mat_slice_unchanged(self):
        """A matmul kernel with no ``tile.slice`` at all is returned as-is."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 256], pl.BF16],
                rhs: pl.Tensor[[256, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[16, 256], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 256], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[256, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [256, 64], target_memory=pl.Mem.Mat
                )
                c: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lhs_mat, rhs_mat)
                out = pl.store(c, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Before)

    def test_vec_resident_slice_left_untouched(self):
        """A ``tile.slice`` whose result is Vec-resident (not Mat) is not a
        canonicalization target — the pass leaves it intact."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                x_vec: pl.Tile[[16, 64], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [16, 64], target_memory=pl.Mem.Vec
                )
                x_slice: pl.Tile[[16, 64], pl.FP32, pl.Mem.Vec] = pl.tile.slice(x_vec, [16, 64], [0, 0])
                out = pl.store(x_slice, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Before)

    def test_non_canonical_4arg_mat_slice_left_untouched(self):
        """A Mat ``tile.slice`` carrying a ``valid_shape`` is a 4-argument IR
        call — not a plain window. ``ParseCanonicalSlice`` rejects it
        (``if (call->args_.size() != 3) return nullopt``), so it is never
        collected and both the slice and its ``tile.extract`` consumer survive
        unchanged."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 256], pl.BF16],
                rhs: pl.Tensor[[256, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                lhs_mat: pl.Tile[[16, 256], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    lhs, [0, 0], [16, 256], target_memory=pl.Mem.Mat
                )
                rhs_mat: pl.Tile[[256, 64], pl.BF16, pl.Mem.Mat] = pl.tile.load(
                    rhs, [0, 0], [256, 64], target_memory=pl.Mem.Mat
                )
                # 4-arg slice (carries valid_shape) — not a plain window.
                lhs_slice: pl.Tile[[16, 256], pl.BF16, pl.Mem.Mat] = pl.tile.slice(
                    lhs_mat, [16, 256], [0, 0], valid_shape=[16, 256]
                )
                a: pl.Tile[[16, 256], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                    lhs_slice, 0, 0, shape=[16, 256], target_memory=pl.Mem.Left
                )
                b: pl.Tile[[256, 64], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                    rhs_mat, 0, 0, shape=[256, 64], target_memory=pl.Mem.Right
                )
                c: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(a, b)
                out = pl.store(c, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Before)

    def test_mat_slice_with_non_extract_non_matmul_consumer_left_untouched(self):
        """A canonical 3-arg Mat ``tile.slice`` consumed by ``tile.move``
        (Mat→Vec) — not by ``tile.extract`` or a matmul — survives the pass
        unchanged. The slice lowers to a valid ``pto.subview`` in codegen."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[32, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                x_mat: pl.Tile[[32, 64], pl.FP32, pl.Mem.Mat] = pl.tile.load(
                    x, [0, 0], [32, 64], target_memory=pl.Mem.Mat
                )
                x_slice: pl.Tile[[16, 64], pl.FP32, pl.Mem.Mat] = pl.tile.slice(x_mat, [16, 64], [16, 0])
                x_vec: pl.Tile[[16, 64], pl.FP32, pl.Mem.Vec] = pl.tile.move(
                    x_slice, target_memory=pl.Mem.Vec
                )
                out = pl.store(x_vec, [0, 0], out)
                return out

        ir.assert_structural_equal(_run_pass(Before), Before)


class TestAccAccumulatorSliceContiguity:
    """A matmul accumulator that is a strided window of an Acc (L0C) tile is
    rejected.

    L0C is NZ with block ``(r_b, c_b)`` of an ``[M, N]`` tile at
    ``(c_b * M/16 + r_b) * fractal``, so a window is contiguous only when it
    spans the parent's full row extent or occupies a single 16-column block.
    The MAD writes its destination compactly from a bare pointer and has no
    destination stride, so a strided window silently miscompiles — only the
    first 16 columns of each row tile land correctly.
    """

    def _kernel(self, acc_shape, slice_shape, offset, valid_shape=None):
        """`acc[offset]` of shape `slice_shape` accumulates `a[M, K] @ b[K, N]`,
        with M/N taken from `slice_shape` so the matmul's own shape check passes
        and the contiguity guard is what decides the outcome.

        `valid_shape` selects the 4-arg `tile.slice` form, which is not
        rewrite-eligible. The branch is resolved here in Python rather than in
        the kernel body: a `None` closure variable and an `is` comparison are
        both outside what the DSL parser accepts.
        """
        rows, cols = slice_shape
        k = 64

        if valid_shape is None:

            @pl.program
            class ProgPlainSlice:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    x: pl.Tensor[[rows, k], pl.FP16],
                    w: pl.Tensor[[k, cols], pl.FP16],
                    out: pl.Out[pl.Tensor[acc_shape, pl.FP32]],
                ) -> pl.Tensor[acc_shape, pl.FP32]:
                    x_mat: pl.Tile[[rows, k], pl.FP16, pl.Mem.Mat] = pl.tile.load(
                        x, [0, 0], [rows, k], target_memory=pl.Mem.Mat
                    )
                    a: pl.Tile[[rows, k], pl.FP16, pl.Mem.Left] = pl.tile.move(
                        x_mat, target_memory=pl.Mem.Left
                    )
                    w_mat: pl.Tile[[k, cols], pl.FP16, pl.Mem.Mat] = pl.tile.load(
                        w, [0, 0], [k, cols], target_memory=pl.Mem.Mat
                    )
                    b: pl.Tile[[k, cols], pl.FP16, pl.Mem.Right] = pl.tile.move(
                        w_mat, target_memory=pl.Mem.Right
                    )
                    acc = pl.tile.create(acc_shape, pl.FP32, target_memory=pl.Mem.Acc)
                    acc_win = pl.tile.slice(acc, slice_shape, offset)
                    acc_new = pl.tile.matmul_acc(acc_win, a, b)
                    out = pl.tile.store(acc_new, [0, 0], out)
                    return out

            return ProgPlainSlice

        else:

            @pl.program
            class ProgValidShapeSlice:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    x: pl.Tensor[[rows, k], pl.FP16],
                    w: pl.Tensor[[k, cols], pl.FP16],
                    out: pl.Out[pl.Tensor[acc_shape, pl.FP32]],
                ) -> pl.Tensor[acc_shape, pl.FP32]:
                    x_mat: pl.Tile[[rows, k], pl.FP16, pl.Mem.Mat] = pl.tile.load(
                        x, [0, 0], [rows, k], target_memory=pl.Mem.Mat
                    )
                    a: pl.Tile[[rows, k], pl.FP16, pl.Mem.Left] = pl.tile.move(
                        x_mat, target_memory=pl.Mem.Left
                    )
                    w_mat: pl.Tile[[k, cols], pl.FP16, pl.Mem.Mat] = pl.tile.load(
                        w, [0, 0], [k, cols], target_memory=pl.Mem.Mat
                    )
                    b: pl.Tile[[k, cols], pl.FP16, pl.Mem.Right] = pl.tile.move(
                        w_mat, target_memory=pl.Mem.Right
                    )
                    acc = pl.tile.create(acc_shape, pl.FP32, target_memory=pl.Mem.Acc)
                    acc_win = pl.tile.slice(acc, slice_shape, offset, valid_shape)
                    acc_new = pl.tile.matmul_acc(acc_win, a, b)
                    out = pl.tile.store(acc_new, [0, 0], out)
                    return out

            return ProgValidShapeSlice

    def test_row_window_of_multi_block_column_acc_rejected(self):
        """A [16, 32] row window of a [32, 32] Acc tile spans neither the full
        row extent (16 != 32) nor a single block column (32 > 16)."""
        prog = self._kernel([32, 32], [16, 32], [16, 0])
        with pytest.raises(ValueError, match="not contiguous in L0C's block layout"):
            _run_pass(prog)

    def test_full_row_extent_window_accepted(self):
        """A column window spans every row, so compact and parent strides
        coincide and the discarded geometry does not matter."""
        prog = self._kernel([16, 64], [16, 32], [0, 32])
        _run_pass(prog)

    def test_single_block_column_window_accepted(self):
        """A 16-column window occupies one block column, so there is no second
        block column to mis-stride."""
        prog = self._kernel([32, 16], [16, 16], [16, 0])
        _run_pass(prog)

    def test_narrow_window_straddling_two_blocks_rejected(self):
        """Width alone does not make a window safe. A [16, 16] window at column
        offset 8 covers columns 8-23, straddling two 16-column L0C blocks, so
        the MAD's compact write still mis-strides the second one."""
        prog = self._kernel([32, 32], [16, 16], [16, 8])
        with pytest.raises(ValueError, match="not contiguous in L0C's block layout"):
            _run_pass(prog)

    def test_row_window_with_explicit_valid_shape_rejected(self):
        """A slice carrying an explicit valid_shape is not rewrite-eligible, but
        it reaches the MAD with the same broken stride, so the guard must still
        see it."""
        prog = self._kernel([32, 32], [16, 32], [16, 0], valid_shape=[16, 32])
        with pytest.raises(ValueError, match="not contiguous in L0C's block layout"):
            _run_pass(prog)


class TestAccAccumulatorWindowResolution:
    """The accumulator operand is resolved back to the window it *names*.

    Every case in ``TestAccAccumulatorSliceContiguity`` slices in the same block
    that consumes the slice, so the operand Var *is* the slice result. Real
    kernels rarely look like that: hoisting the slice out of the K loop — the
    natural spelling, since the window does not change per K step — makes the
    in-body operand a loop ``IterArg``, and a shape-preserving ``tile.reshape``
    is another SSA name for the same bytes. Both used to walk straight past the
    guard.

    The rejection boundary must not move: a window reached through a carry is
    accepted on exactly the rules a directly-sliced one is, because
    ``FlattenTileNdTo2D`` will emit the accepted full-row-extent shape under a
    loop carry.
    """

    def _carried_kernel(self, acc_shape, slice_shape, offset):
        """`acc[offset]` of shape `slice_shape` is sliced *outside* a loop and
        accumulated inside it, so the operand is the loop's ``IterArg`` rather
        than the slice result."""
        rows, cols = slice_shape
        k = 64

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[rows, k], pl.FP16],
                w: pl.Tensor[[k, cols], pl.FP16],
                out: pl.Out[pl.Tensor[acc_shape, pl.FP32]],
            ) -> pl.Tensor[acc_shape, pl.FP32]:
                x_mat: pl.Tile[[rows, k], pl.FP16, pl.Mem.Mat] = pl.tile.load(
                    x, [0, 0], [rows, k], target_memory=pl.Mem.Mat
                )
                a: pl.Tile[[rows, k], pl.FP16, pl.Mem.Left] = pl.tile.move(x_mat, target_memory=pl.Mem.Left)
                w_mat: pl.Tile[[k, cols], pl.FP16, pl.Mem.Mat] = pl.tile.load(
                    w, [0, 0], [k, cols], target_memory=pl.Mem.Mat
                )
                b: pl.Tile[[k, cols], pl.FP16, pl.Mem.Right] = pl.tile.move(w_mat, target_memory=pl.Mem.Right)
                acc = pl.tile.create(acc_shape, pl.FP32, target_memory=pl.Mem.Acc)
                acc_win = pl.tile.slice(acc, slice_shape, offset)
                for _k0, (carried,) in pl.range(2, init_values=(acc_win,)):
                    stepped = pl.tile.matmul_acc(carried, a, b)
                    settled = pl.yield_(stepped)
                out = pl.tile.store(settled, [0, 0], out)
                return out

        return Prog

    def test_loop_carried_row_window_rejected(self):
        """The confirmed defect: the same [16, 32] row window of a [32, 32] Acc
        tile that ``test_row_window_of_multi_block_column_acc_rejected`` catches
        inline reaches the MAD unchecked once the slice is hoisted out of the
        loop, and miscomputes on device."""
        prog = self._carried_kernel([32, 32], [16, 32], [16, 0])
        with pytest.raises(ValueError, match="not contiguous in L0C's block layout"):
            _run_pass(prog)

    def test_loop_carried_full_row_extent_window_accepted(self):
        """The shape the guard must keep ACCEPTING, reached through the very
        edge the rejection above travels.

        This is the load-bearing non-regression case: ``FlattenTileNdTo2D`` will
        emit exactly this column window for every batched accumulator, and under
        a loop carry.

        The accepted half alone would be vacuous — it is equally green against a
        guard that never resolves the ``IterArg`` at all. The control below is
        what gives it meaning: the *same* carry spelling over a parent with a
        second block row must be rejected, and the rejection must name the bad
        parent. So the test fails in both directions — silence (no resolution)
        and over-rejection (the first call raises)."""
        _run_pass(self._carried_kernel([16, 64], [16, 32], [0, 32]))
        with pytest.raises(ValueError, match=r"16x32 row window of a 32x32"):
            _run_pass(self._carried_kernel([32, 32], [16, 32], [16, 0]))

    def test_loop_carried_single_block_column_window_accepted(self):
        """The second accepted shape — a 16-column window inside one block
        column — reached through a loop carry.

        Paired with the straddling control for the same reason as above: same
        carry, same 16-column width, only the column offset differs, so a green
        accept cannot be explained by the guard never looking."""
        _run_pass(self._carried_kernel([32, 16], [16, 16], [16, 0]))
        with pytest.raises(ValueError, match=r"16x16 row window of a 32x32"):
            _run_pass(self._carried_kernel([32, 32], [16, 16], [16, 8]))

    def test_loop_carried_accept_and_reject_are_told_apart(self):
        """One kernel, two carried windows: resolution must reject the strided
        one and stay silent on the full-row-extent one.

        The assertion is on the *dimensions the diagnostic names*, so the test
        fails three different ways: silently compiling (no resolution at all,
        i.e. the pre-fix behaviour), rejecting the legal column window (the
        message would name ``16x32 ... of a 16x64``), or resolving to the wrong
        parent."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 64], pl.FP16],
                w: pl.Tensor[[64, 32], pl.FP16],
                out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                x_mat: pl.Tile[[16, 64], pl.FP16, pl.Mem.Mat] = pl.tile.load(
                    x, [0, 0], [16, 64], target_memory=pl.Mem.Mat
                )
                a: pl.Tile[[16, 64], pl.FP16, pl.Mem.Left] = pl.tile.move(x_mat, target_memory=pl.Mem.Left)
                w_mat: pl.Tile[[64, 32], pl.FP16, pl.Mem.Mat] = pl.tile.load(
                    w, [0, 0], [64, 32], target_memory=pl.Mem.Mat
                )
                b: pl.Tile[[64, 32], pl.FP16, pl.Mem.Right] = pl.tile.move(w_mat, target_memory=pl.Mem.Right)
                # Legal: the window spans every row of its [16, 64] parent.
                acc_ok = pl.tile.create([16, 64], pl.FP32, target_memory=pl.Mem.Acc)
                win_ok = pl.tile.slice(acc_ok, [16, 32], [0, 32])
                for _i, (carried_ok,) in pl.range(2, init_values=(win_ok,)):
                    stepped_ok = pl.tile.matmul_acc(carried_ok, a, b)
                    settled_ok = pl.yield_(stepped_ok)
                # Illegal: a row window of a two-block-column [32, 32] parent.
                acc_bad = pl.tile.create([32, 32], pl.FP32, target_memory=pl.Mem.Acc)
                win_bad = pl.tile.slice(acc_bad, [16, 32], [16, 0])
                for _j, (carried_bad,) in pl.range(2, init_values=(win_bad,)):
                    stepped_bad = pl.tile.matmul_acc(carried_bad, a, b)
                    settled_bad = pl.yield_(stepped_bad)
                stored_ok = pl.tile.store(settled_ok, [0, 0], out)
                stored_all = pl.tile.store(settled_bad, [0, 0], stored_ok)
                return stored_all

        with pytest.raises(ValueError, match=r"16x32 row window of a 32x32"):
            _run_pass(Prog)

    def test_reshape_of_row_window_rejected(self):
        """A shape-preserving ``tile.reshape`` is another SSA name for the same
        window bytes, so it must not launder a strided accumulator past the
        guard."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 64], pl.FP16],
                w: pl.Tensor[[64, 32], pl.FP16],
                out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                x_mat: pl.Tile[[16, 64], pl.FP16, pl.Mem.Mat] = pl.tile.load(
                    x, [0, 0], [16, 64], target_memory=pl.Mem.Mat
                )
                a: pl.Tile[[16, 64], pl.FP16, pl.Mem.Left] = pl.tile.move(x_mat, target_memory=pl.Mem.Left)
                w_mat: pl.Tile[[64, 32], pl.FP16, pl.Mem.Mat] = pl.tile.load(
                    w, [0, 0], [64, 32], target_memory=pl.Mem.Mat
                )
                b: pl.Tile[[64, 32], pl.FP16, pl.Mem.Right] = pl.tile.move(w_mat, target_memory=pl.Mem.Right)
                acc = pl.tile.create([32, 32], pl.FP32, target_memory=pl.Mem.Acc)
                acc_win = pl.tile.slice(acc, [16, 32], [16, 0])
                acc_alias = pl.tile.reshape(acc_win, [16, 32])
                acc_new = pl.tile.matmul_acc(acc_alias, a, b)
                out = pl.tile.store(acc_new, [0, 0], out)
                return out

        with pytest.raises(ValueError, match="not contiguous in L0C's block layout"):
            _run_pass(Prog)

    def test_plain_ssa_alias_of_row_window_rejected(self):
        """A bare rebinding produces a real ``AssignStmt`` that survives
        ConvertToSSA and Simplify, so it is an SSA identity the guard must see
        through."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 64], pl.FP16],
                w: pl.Tensor[[64, 32], pl.FP16],
                out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                x_mat: pl.Tile[[16, 64], pl.FP16, pl.Mem.Mat] = pl.tile.load(
                    x, [0, 0], [16, 64], target_memory=pl.Mem.Mat
                )
                a: pl.Tile[[16, 64], pl.FP16, pl.Mem.Left] = pl.tile.move(x_mat, target_memory=pl.Mem.Left)
                w_mat: pl.Tile[[64, 32], pl.FP16, pl.Mem.Mat] = pl.tile.load(
                    w, [0, 0], [64, 32], target_memory=pl.Mem.Mat
                )
                b: pl.Tile[[64, 32], pl.FP16, pl.Mem.Right] = pl.tile.move(w_mat, target_memory=pl.Mem.Right)
                acc = pl.tile.create([32, 32], pl.FP32, target_memory=pl.Mem.Acc)
                acc_win = pl.tile.slice(acc, [16, 32], [16, 0])
                acc_alias = acc_win
                acc_new = pl.tile.matmul_acc(acc_alias, a, b)
                out = pl.tile.store(acc_new, [0, 0], out)
                return out

        with pytest.raises(ValueError, match="not contiguous in L0C's block layout"):
            _run_pass(Prog)

    def test_unassigned_accumulator_call_rejected(self):
        """An accumulator written as a bare statement — the spelling the public
        ``pl.tile.matmul_acc`` docstring uses — parses to an ``EvalStmt``, which
        the collector used to skip entirely. It reaches the MAD with the same
        destination, so it must reach the same guard."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 64], pl.FP16],
                w: pl.Tensor[[64, 32], pl.FP16],
                out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                x_mat: pl.Tile[[16, 64], pl.FP16, pl.Mem.Mat] = pl.tile.load(
                    x, [0, 0], [16, 64], target_memory=pl.Mem.Mat
                )
                a: pl.Tile[[16, 64], pl.FP16, pl.Mem.Left] = pl.tile.move(x_mat, target_memory=pl.Mem.Left)
                w_mat: pl.Tile[[64, 32], pl.FP16, pl.Mem.Mat] = pl.tile.load(
                    w, [0, 0], [64, 32], target_memory=pl.Mem.Mat
                )
                b: pl.Tile[[64, 32], pl.FP16, pl.Mem.Right] = pl.tile.move(w_mat, target_memory=pl.Mem.Right)
                acc = pl.tile.create([32, 32], pl.FP32, target_memory=pl.Mem.Acc)
                acc_win = pl.tile.slice(acc, [16, 32], [16, 0])
                pl.tile.matmul_acc(acc_win, a, b)
                out = pl.tile.store(acc, [0, 0], out)
                return out

        with pytest.raises(ValueError, match="not contiguous in L0C's block layout"):
            _run_pass(Prog)

    def test_rejection_explains_the_compiler_generated_window(self):
        """The rejected window is not always spelled in the kernel, so the
        diagnostic may not tell the reader to edit a slice as if one existed —
        it has to state the rule, offer the column-packed replacement, and say
        that a pass can produce this shape on its own.

        ``FlattenTileNdTo2D`` used to be that pass; it now packs the pages of a
        batched accumulator along columns and reports the batch shapes it cannot
        pack itself, so the note names it as the lowering that already does the
        right thing rather than as a pending fix."""
        prog = self._carried_kernel([32, 32], [16, 32], [16, 0])
        with pytest.raises(ValueError) as excinfo:
            _run_pass(prog)
        message = str(excinfo.value)
        assert "span every row of its parent tile" in message
        assert "Pack the accumulator along columns rather than rows" in message
        # The column-packed replacement for a 16x32 window of a 32x32 parent.
        assert "allocate 16x64" in message
        assert "may not appear in the kernel source" in message
        assert "FlattenTileNdTo2D packs the pages of a batched accumulator along columns" in message
        assert "batch_matmul_acc" in message


class TestAccAccumulatorLoopEdges:
    """Edges a carried accumulator travels that the initializer does not cover.

    ``VisitExpr_(IterArgPtr)`` binds a carry to its initializer's window, which
    is the destination on iteration 0. Two other edges decide the destination on
    the remaining iterations and after the loop, and both are only resolvable
    once the body has been visited:

    * the **back edge** — from iteration 1 the carry holds the window the body's
      trailing ``pl.yield_`` names, and the MAD writes that one;
    * the **exit edge** — ``ForStmt::return_vars_`` takes the final yielded
      value, so an accumulator consumed after the loop resolves through it.
    """

    def _back_edge_kernel(self, big_acc_shape, win_shape, win_offset, trip):
        """A carry whose *initializer* is a whole tile but whose *yield* names a
        window of a second, larger accumulator. Iteration 0 writes the whole
        tile; every later iteration writes the window."""
        rows, cols = win_shape

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[rows, 64], pl.FP16],
                w: pl.Tensor[[64, cols], pl.FP16],
                out: pl.Out[pl.Tensor[big_acc_shape, pl.FP32]],
            ) -> pl.Tensor[big_acc_shape, pl.FP32]:
                x_mat: pl.Tile[[rows, 64], pl.FP16, pl.Mem.Mat] = pl.tile.load(
                    x, [0, 0], [rows, 64], target_memory=pl.Mem.Mat
                )
                a: pl.Tile[[rows, 64], pl.FP16, pl.Mem.Left] = pl.tile.move(x_mat, target_memory=pl.Mem.Left)
                w_mat: pl.Tile[[64, cols], pl.FP16, pl.Mem.Mat] = pl.tile.load(
                    w, [0, 0], [64, cols], target_memory=pl.Mem.Mat
                )
                b: pl.Tile[[64, cols], pl.FP16, pl.Mem.Right] = pl.tile.move(
                    w_mat, target_memory=pl.Mem.Right
                )
                acc_small = pl.tile.create(win_shape, pl.FP32, target_memory=pl.Mem.Acc)
                acc_big = pl.tile.create(big_acc_shape, pl.FP32, target_memory=pl.Mem.Acc)
                big_win = pl.tile.slice(acc_big, win_shape, win_offset)
                for _k0, (carried,) in pl.range(trip, init_values=(acc_small,)):
                    stepped = pl.tile.matmul_acc(carried, a, b)
                    settled = pl.yield_(big_win)
                out = pl.tile.store(acc_big, [0, 0], out)
                return out

        return Prog

    def test_back_edge_row_window_rejected(self):
        """The yielded window is the MAD's destination from iteration 1 onward,
        so a strided one is just as wrong as a strided initializer."""
        prog = self._back_edge_kernel([32, 32], [16, 32], [16, 0], trip=2)
        with pytest.raises(ValueError, match=r"16x32 row window of a 32x32"):
            _run_pass(prog)

    def test_back_edge_full_row_extent_window_accepted(self):
        """Same spelling, legal window — the back edge must not widen what the
        guard rejects."""
        _run_pass(self._back_edge_kernel([16, 64], [16, 32], [0, 32], trip=2))

    def test_back_edge_of_single_trip_loop_not_checked(self):
        """A loop that runs once never takes its back edge, so the yielded
        window is never a destination and rejecting it would be a false
        positive. Identical to ``test_back_edge_row_window_rejected`` but for the
        trip count."""
        _run_pass(self._back_edge_kernel([32, 32], [16, 32], [16, 0], trip=1))

    def _exit_edge_kernel(self, acc_shape, win_shape, win_offset):
        """The accumulator is consumed *after* the loop, through the ForStmt's
        return var rather than the ``IterArg``."""
        rows, cols = win_shape

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[rows, 64], pl.FP16],
                w: pl.Tensor[[64, cols], pl.FP16],
                out: pl.Out[pl.Tensor[acc_shape, pl.FP32]],
            ) -> pl.Tensor[acc_shape, pl.FP32]:
                x_mat: pl.Tile[[rows, 64], pl.FP16, pl.Mem.Mat] = pl.tile.load(
                    x, [0, 0], [rows, 64], target_memory=pl.Mem.Mat
                )
                a: pl.Tile[[rows, 64], pl.FP16, pl.Mem.Left] = pl.tile.move(x_mat, target_memory=pl.Mem.Left)
                w_mat: pl.Tile[[64, cols], pl.FP16, pl.Mem.Mat] = pl.tile.load(
                    w, [0, 0], [64, cols], target_memory=pl.Mem.Mat
                )
                b: pl.Tile[[64, cols], pl.FP16, pl.Mem.Right] = pl.tile.move(
                    w_mat, target_memory=pl.Mem.Right
                )
                acc = pl.tile.create(acc_shape, pl.FP32, target_memory=pl.Mem.Acc)
                acc_win = pl.tile.slice(acc, win_shape, win_offset)
                for _k0, (carried,) in pl.range(2, init_values=(acc_win,)):
                    settled = pl.yield_(carried)
                final = pl.tile.matmul_acc(settled, a, b)
                out = pl.tile.store(acc, [0, 0], out)
                return out

        return Prog

    def test_exit_edge_row_window_rejected(self):
        """``return_vars_`` takes the final yielded value; when the carry is the
        canonical one, that value names the initializer's window, so the guard
        can follow it out of the loop."""
        prog = self._exit_edge_kernel([32, 32], [16, 32], [16, 0])
        with pytest.raises(ValueError, match=r"16x32 row window of a 32x32"):
            _run_pass(prog)

    def test_exit_edge_full_row_extent_window_accepted(self):
        """Same spelling, legal window."""
        _run_pass(self._exit_edge_kernel([16, 64], [16, 32], [0, 32]))

    def _if_merge_kernel(self, acc_shape, win_shape, win_offset):
        """Both arms of an ``if`` yield the same window under different SSA
        names, so the merged Var provably names that one window."""
        rows, cols = win_shape

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                flag: pl.Scalar[pl.INT32],
                x: pl.Tensor[[rows, 64], pl.FP16],
                w: pl.Tensor[[64, cols], pl.FP16],
                out: pl.Out[pl.Tensor[acc_shape, pl.FP32]],
            ) -> pl.Tensor[acc_shape, pl.FP32]:
                x_mat: pl.Tile[[rows, 64], pl.FP16, pl.Mem.Mat] = pl.tile.load(
                    x, [0, 0], [rows, 64], target_memory=pl.Mem.Mat
                )
                a: pl.Tile[[rows, 64], pl.FP16, pl.Mem.Left] = pl.tile.move(x_mat, target_memory=pl.Mem.Left)
                w_mat: pl.Tile[[64, cols], pl.FP16, pl.Mem.Mat] = pl.tile.load(
                    w, [0, 0], [64, cols], target_memory=pl.Mem.Mat
                )
                b: pl.Tile[[64, cols], pl.FP16, pl.Mem.Right] = pl.tile.move(
                    w_mat, target_memory=pl.Mem.Right
                )
                acc = pl.tile.create(acc_shape, pl.FP32, target_memory=pl.Mem.Acc)
                win = pl.tile.slice(acc, win_shape, win_offset)
                if flag > 0:
                    chosen = pl.yield_(win)
                else:
                    aliased = pl.tile.reshape(win, win_shape)
                    chosen = pl.yield_(aliased)
                done = pl.tile.matmul_acc(chosen, a, b)
                out = pl.tile.store(acc, [0, 0], out)
                return out

        return Prog

    def test_if_merge_of_one_window_row_window_rejected(self):
        prog = self._if_merge_kernel([32, 32], [16, 32], [16, 0])
        with pytest.raises(ValueError, match=r"16x32 row window of a 32x32"):
            _run_pass(prog)

    def test_if_merge_of_one_window_full_row_extent_accepted(self):
        _run_pass(self._if_merge_kernel([16, 64], [16, 32], [0, 32]))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
