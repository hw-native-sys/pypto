# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for ResolveBackendOpLayouts pass."""

import pypto.language as pl
import pytest
from pypto import backend, ir, passes
from pypto.backend import BackendType


def _run_pass(program):
    """Run ResolveBackendOpLayouts with the Ascend910 backend active."""
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    try:
        return passes.resolve_backend_op_layouts()(program)
    finally:
        backend.reset_for_testing()


def _run_pass_without_backend(program):
    """Run ResolveBackendOpLayouts with no backend configured.

    `RewriteFunction` bails out (returns the function unchanged) when
    `BackendConfig::IsConfigured()` is false, so the pass must be a no-op
    even for IR that would otherwise be repaired.
    """
    backend.reset_for_testing()
    assert not backend.is_backend_configured()
    return passes.resolve_backend_op_layouts()(program)


class TestResolveBackendOpLayouts:
    """Test backend-driven layout repair for constrained tile ops.

    On Ascend910, elementwise tile ops on `[N, 1]` column vectors are
    repaired by reshaping to `[1, N]` row-major before the op and
    reshaping back to `[N, 1]` afterwards.
    """

    def test_row_expand_add_keeps_col_major_row_vector(self):
        """Only src0/dst have PTOAS row-major hints; a [M, 1] src1 remains DN."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(
                self,
                out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
            ) -> pl.Tensor[[16, 32], pl.FP32]:
                src: pl.Tile[[16, 32], pl.FP32] = pl.tile.create(
                    [16, 32], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                row: pl.Tile[[16, 1], pl.FP32] = pl.tile.create(
                    [16, 1], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                result: pl.Tile[[16, 32], pl.FP32] = pl.tile.row_expand_add(src, row)
                stored: pl.Tensor[[16, 32], pl.FP32] = pl.store(result, [0, 0], out)
                return stored

        After = _run_pass(Before)
        ir.assert_structural_equal(After, Before)

    def test_rewrites_column_vector_add_through_row_major_reshape(self):
        """`tile.add` on `[N, 1]` vectors should be repaired through `[1, N] row_major`."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(
                self,
                data: pl.Tensor[[16, 256], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                acc_0: pl.Tile[[16, 1], pl.FP32] = pl.tile.create(
                    [16, 1], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                acc_1: pl.Tile[[16, 1], pl.FP32] = pl.tile.muls(acc_0, 0.0)
                chunk: pl.Tile[[16, 256], pl.FP32] = pl.load(
                    data, [0, 0], [16, 256], target_memory=pl.MemorySpace.Vec
                )
                tmp: pl.Tile[[16, 256], pl.FP32] = pl.tile.create(
                    [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                partial: pl.Tile[[16, 1], pl.FP32] = pl.tile.row_sum(chunk, tmp)
                updated: pl.Tile[[16, 1], pl.FP32] = pl.tile.add(acc_1, partial)
                stored: pl.Tensor[[16, 1], pl.FP32] = pl.store(updated, [0, 0], out)
                return stored

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(
                self,
                data: pl.Tensor[[16, 256], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                acc_0: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
                    [16, 1], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                acc_0_rm: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(acc_0, [1, 16])
                acc_1_rm: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.muls(acc_0_rm, 0.0)
                acc_1: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(acc_1_rm, [16, 1])
                chunk: pl.Tile[[16, 256], pl.FP32, pl.MemorySpace.Vec] = pl.load(
                    data, [0, 0], [16, 256], target_memory=pl.MemorySpace.Vec
                )
                tmp: pl.Tile[[16, 256], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
                    [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                partial: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.row_sum(chunk, tmp)
                acc_1_rm2: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(acc_1, [1, 16])
                partial_rm: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(partial, [1, 16])
                updated_rm: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.add(acc_1_rm2, partial_rm)
                updated: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(updated_rm, [16, 1])
                stored: pl.Tensor[[16, 1], pl.FP32] = pl.store(updated, [0, 0], out)
                return stored

        After = _run_pass(Before)
        ir.assert_structural_equal(After, Expected)

    def test_rewrites_column_vector_abs_through_row_major_reshape(self):
        """`tile.abs` (unary) on `[N, 1]` col_major vector should be repaired."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(
                self,
                data: pl.Tensor[[16, 256], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                chunk: pl.Tile[[16, 256], pl.FP32] = pl.tile.create(
                    [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                tmp: pl.Tile[[16, 256], pl.FP32] = pl.tile.create(
                    [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                partial: pl.Tile[[16, 1], pl.FP32] = pl.tile.row_sum(chunk, tmp)
                result: pl.Tile[[16, 1], pl.FP32] = pl.tile.abs(partial)
                stored: pl.Tensor[[16, 1], pl.FP32] = pl.store(result, [0, 0], out)
                return stored

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(
                self,
                data: pl.Tensor[[16, 256], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                chunk: pl.Tile[[16, 256], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
                    [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                tmp: pl.Tile[[16, 256], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
                    [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                partial: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.row_sum(chunk, tmp)
                partial_rm: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(partial, [1, 16])
                result_rm: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.abs(partial_rm)
                result: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(result_rm, [16, 1])
                stored: pl.Tensor[[16, 1], pl.FP32] = pl.store(result, [0, 0], out)
                return stored

        After = _run_pass(Before)
        ir.assert_structural_equal(After, Expected)

    def test_rewrites_column_vector_cast_through_row_major_reshape(self):
        """`tile.cast` narrowing on a `[N, 1]` col_major vector must be repaired.

        Regression for #1549: `pto.tcvt` mis-orders elements when its source tile
        is col_major (e.g. a reshaped `[n, 1]` index vector narrowed `i32 -> i16`).
        The repair reshapes the source to `[1, N] row_major`, casts in row-major
        form, then reshapes the result back to `[N, 1]`.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(
                self,
                out: pl.Out[pl.Tensor[[16, 1], pl.INT16]],
            ) -> pl.Tensor[[16, 1], pl.INT16]:
                src: pl.Tile[[16, 1], pl.INT32] = pl.tile.create(
                    [16, 1], dtype=pl.INT32, target_memory=pl.MemorySpace.Vec
                )
                narrowed: pl.Tile[[16, 1], pl.INT16] = pl.tile.cast(src, target_type=pl.INT16)
                stored: pl.Tensor[[16, 1], pl.INT16] = pl.store(narrowed, [0, 0], out)
                return stored

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(
                self,
                out: pl.Out[pl.Tensor[[16, 1], pl.INT16]],
            ) -> pl.Tensor[[16, 1], pl.INT16]:
                src: pl.Tile[[16, 1], pl.INT32, pl.MemorySpace.Vec] = pl.tile.create(
                    [16, 1], dtype=pl.INT32, target_memory=pl.MemorySpace.Vec
                )
                src_rm: pl.Tile[[1, 16], pl.INT32, pl.MemorySpace.Vec] = pl.tile.reshape(src, [1, 16])
                narrowed_rm: pl.Tile[[1, 16], pl.INT16, pl.MemorySpace.Vec] = pl.tile.cast(
                    src_rm, target_type=pl.INT16
                )
                narrowed: pl.Tile[[16, 1], pl.INT16, pl.MemorySpace.Vec] = pl.tile.reshape(
                    narrowed_rm, [16, 1]
                )
                stored: pl.Tensor[[16, 1], pl.INT16] = pl.store(narrowed, [0, 0], out)
                return stored

        After = _run_pass(Before)
        ir.assert_structural_equal(After, Expected)

    def test_rewrites_column_vector_muls_through_row_major_reshape(self):
        """`tile.muls` (tile x scalar) on `[N, 1]` col_major should repair only the tile input."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(
                self,
                data: pl.Tensor[[16, 256], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                chunk: pl.Tile[[16, 256], pl.FP32] = pl.tile.create(
                    [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                tmp: pl.Tile[[16, 256], pl.FP32] = pl.tile.create(
                    [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                partial: pl.Tile[[16, 1], pl.FP32] = pl.tile.row_sum(chunk, tmp)
                scaled: pl.Tile[[16, 1], pl.FP32] = pl.tile.muls(partial, 2.0)
                stored: pl.Tensor[[16, 1], pl.FP32] = pl.store(scaled, [0, 0], out)
                return stored

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(
                self,
                data: pl.Tensor[[16, 256], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                chunk: pl.Tile[[16, 256], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
                    [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                tmp: pl.Tile[[16, 256], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
                    [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                partial: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.row_sum(chunk, tmp)
                partial_rm: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(partial, [1, 16])
                scaled_rm: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.muls(partial_rm, 2.0)
                scaled: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(scaled_rm, [16, 1])
                stored: pl.Tensor[[16, 1], pl.FP32] = pl.store(scaled, [0, 0], out)
                return stored

        After = _run_pass(Before)
        ir.assert_structural_equal(After, Expected)

    def test_rewrites_column_vector_subs_through_row_major_reshape(self):
        """`tile.subs` repairs a col-major vector before reaching PTOAS."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(
                self,
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                chunk: pl.Tile[[16, 256], pl.FP32] = pl.tile.create(
                    [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                tmp: pl.Tile[[16, 256], pl.FP32] = pl.tile.create(
                    [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                partial: pl.Tile[[16, 1], pl.FP32] = pl.tile.row_sum(chunk, tmp)
                shifted: pl.Tile[[16, 1], pl.FP32] = pl.tile.subs(partial, 2.0)
                stored: pl.Tensor[[16, 1], pl.FP32] = pl.store(shifted, [0, 0], out)
                return stored

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(
                self,
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                chunk: pl.Tile[[16, 256], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
                    [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                tmp: pl.Tile[[16, 256], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
                    [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                partial: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.row_sum(chunk, tmp)
                partial_rm: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(partial, [1, 16])
                shifted_rm: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.subs(partial_rm, 2.0)
                shifted: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(shifted_rm, [16, 1])
                stored: pl.Tensor[[16, 1], pl.FP32] = pl.store(shifted, [0, 0], out)
                return stored

        After = _run_pass(Before)
        ir.assert_structural_equal(After, Expected)

    def test_rewrites_column_vector_minimums_through_row_major_reshape(self):
        """`tile.minimums` repairs a col-major vector, exactly like `tile.maximums`.

        The two are one operator family — `pto.tmins` and `pto.tmaxs` address
        their operands identically — but only `tile.maximums` used to declare the
        row-major requirement. An `[M, 1]` carrier put through `pl.minimum` was
        therefore handed to PTOAS still `col_major`, and every row but the first
        came back holding whatever the flat reading found there. Nothing faulted:
        a downstream `pl.row_expand_*` broadcast the wrong values and the kernel
        returned wrong numbers.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(
                self,
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                chunk: pl.Tile[[16, 256], pl.FP32] = pl.tile.create(
                    [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                tmp: pl.Tile[[16, 256], pl.FP32] = pl.tile.create(
                    [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                partial: pl.Tile[[16, 1], pl.FP32] = pl.tile.row_sum(chunk, tmp)
                clipped: pl.Tile[[16, 1], pl.FP32] = pl.tile.minimums(partial, 2.0)
                stored: pl.Tensor[[16, 1], pl.FP32] = pl.store(clipped, [0, 0], out)
                return stored

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(
                self,
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                chunk: pl.Tile[[16, 256], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
                    [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                tmp: pl.Tile[[16, 256], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
                    [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                partial: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.row_sum(chunk, tmp)
                partial_rm: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(partial, [1, 16])
                clipped_rm: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.minimums(partial_rm, 2.0)
                clipped: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(clipped_rm, [16, 1])
                stored: pl.Tensor[[16, 1], pl.FP32] = pl.store(clipped, [0, 0], out)
                return stored

        After = _run_pass(Before)
        ir.assert_structural_equal(After, Expected)

    @pytest.mark.parametrize(
        "op_name",
        [
            "tile.addc",
            "tile.ands",
            "tile.minimums",
            "tile.neg",
            "tile.ors",
            "tile.selc",
            "tile.shls",
            "tile.shrs",
            "tile.subc",
            "tile.xors",
        ],
    )
    def test_linear_elementwise_family_declares_row_major(self, op_name):
        """Every linearly addressed elementwise operator must constrain arg 0.

        These all shipped without the requirement their own siblings declared —
        `tile.minimums` beside `tile.maximums`, `tile.ands` beside `tile.and`,
        `tile.neg` beside `tile.abs`. Asserting the declaration rather than a
        rewritten program keeps operators in reach whose dtype rules (the bitwise
        family) or arity (the carry family) make a full DSL program awkward.
        """
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        try:
            assert backend.get_input_tile_layout(op_name, 0) == pl.TileLayout.row_major
        finally:
            backend.reset_for_testing()

    @pytest.mark.parametrize("op_name", ["tile.cmp", "tile.cmps"])
    def test_packed_mask_column_vector_repairs_through_move_not_reshape(self, op_name):
        """A packed-predicate result must keep its shape across the repair.

        The `[M, 1] -> [1, M]` operand reshape is a shortcut that assumes the
        operator's result shape is transparent to it. `tile.cmp` / `tile.cmps`
        derive their mask width from the operand's *column* count, so reshaping
        a `[16, 1]` operand turns the `[16, 32]` mask into a `[1, 32]` one that
        neither restoration path can put back — the pass used to assign that
        differently-shaped value straight to the `[16, 32]` target. The repair
        must fall back to the shape-preserving `tile.move`.
        """
        src = f"""
import pypto.language as pl


@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def repro(out: pl.Out[pl.Tensor[[16, 32], pl.UINT8]]) -> pl.Tensor[[16, 32], pl.UINT8]:
        chunk: pl.Tile[[16, 256], pl.FP32] = pl.tile.create(
            [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
        )
        tmp: pl.Tile[[16, 256], pl.FP32] = pl.tile.create(
            [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
        )
        a: pl.Tile[[16, 1], pl.FP32] = pl.tile.row_sum(chunk, tmp)
        m: pl.Tile[[16, 32], pl.UINT8] = {
            "pl.tile.cmp(a, a, cmp_type=0)" if op_name == "tile.cmp" else "pl.tile.cmps(a, 0.0, cmp_type=0)"
        }
        stored: pl.Tensor[[16, 32], pl.UINT8] = pl.store(m, [0, 0], out)
        return stored
"""
        After = _run_pass(pl.parse_program(src))
        printed = str(After)
        # No column-vector reshape shortcut: the operands stay [16, 1].
        assert "pl.tile.reshape" not in printed
        assert "pl.tile.move" in printed
        # Every packed mask in the repaired body keeps the target's [16, 32] shape.
        assert "[1, 32]" not in printed

    @pytest.mark.parametrize("op_name", ["tile.row_expand_sub", "tile.row_sum", "tile.matmul"])
    def test_layout_aware_op_declares_no_input_constraint(self, op_name):
        """A matrix-only requirement does not impose a layout on all operand shapes.

        A `row_expand` carrier's layout selects the broadcast rule, a reduction
        produces a `col_major` column, and matmul addresses fractals — rewriting
        any of them to row-major would change what the operator computes.
        """
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        try:
            assert backend.get_input_tile_layout(op_name, 0) is None
            assert backend.get_input_tile_layout(op_name, 1) is None
        finally:
            backend.reset_for_testing()

    def test_flat_exp_stores_reuse_both_layouts(self):
        """Keep the partial extent and use the row-major result directly for the ND store."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(
                self,
                a: pl.Tensor[[16, 32], pl.FP32],
                nd: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
                dn: pl.Out[
                    pl.Tensor[[32, 16], pl.FP32, pl.TensorView(stride=[1, 32], layout=pl.TensorLayout.DN)]
                ],
            ):
                t = pl.load(a, [0, 0], [16, 32], valid_shape=[13, 25], target_memory=pl.Mem.Vec)
                v = pl.tile.transpose_view(t)
                result: pl.Tile[[32, 16], pl.FP32, pl.Mem.Vec] = pl.tile.exp(v)
                pl.store(result, [0, 0], nd)
                pl.store(result, [0, 0], dn)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(
                self,
                a: pl.Tensor[[16, 32], pl.FP32],
                nd: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
                dn: pl.Out[
                    pl.Tensor[[32, 16], pl.FP32, pl.TensorView(stride=[1, 32], layout=pl.TensorLayout.DN)]
                ],
            ):
                t = pl.load(a, [0, 0], [16, 32], valid_shape=[13, 25], target_memory=pl.Mem.Vec)
                v = pl.tile.transpose_view(t)
                row = pl.tile.transpose_view(v)
                tmp = pl.tile.create([16, 32], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                x: pl.Tile[[32, 16], pl.FP32, pl.Mem.Vec] = pl.tile.transpose(row, 0, 1, tmp)
                y: pl.Tile[[32, 16], pl.FP32, pl.Mem.Vec] = pl.tile.exp(x)
                tmp2 = pl.tile.create([32, 16], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                z: pl.Tile[[16, 32], pl.FP32, pl.Mem.Vec] = pl.tile.transpose(y, 0, 1, tmp2)
                restored = pl.tile.transpose_view(z)
                pl.store(y, [0, 0], nd)
                pl.store(restored, [0, 0], dn)

        after = _run_pass(Before)
        ir.assert_structural_equal(after, Expected)
        ir.assert_structural_equal(_run_pass(after), after)

    def test_flat_unary_chain_reuses_nd_result(self):
        """Keep the swapped valid extents through the chain and the final ND store."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(self, a: pl.Tensor[[16, 32], pl.FP32], out: pl.Out[pl.Tensor[[32, 16], pl.FP32]]):
                t = pl.load(a, [0, 0], [16, 32], valid_shape=[13, 25], target_memory=pl.Mem.Vec)
                v = pl.tile.transpose_view(t)
                b: pl.Tile[[32, 16], pl.FP32, pl.Mem.Vec] = pl.tile.exp(v)
                c: pl.Tile[[32, 16], pl.FP32, pl.Mem.Vec] = pl.tile.sqrt(b)
                d: pl.Tile[[32, 16], pl.FP32, pl.Mem.Vec] = pl.tile.abs(c)
                pl.store(d, [0, 0], out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(self, a: pl.Tensor[[16, 32], pl.FP32], out: pl.Out[pl.Tensor[[32, 16], pl.FP32]]):
                t = pl.load(a, [0, 0], [16, 32], valid_shape=[13, 25], target_memory=pl.Mem.Vec)
                v = pl.tile.transpose_view(t)
                row = pl.tile.transpose_view(v)
                tmp = pl.tile.create([16, 32], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                x: pl.Tile[[32, 16], pl.FP32, pl.Mem.Vec] = pl.tile.transpose(row, 0, 1, tmp)
                b: pl.Tile[[32, 16], pl.FP32, pl.Mem.Vec] = pl.tile.exp(x)
                c: pl.Tile[[32, 16], pl.FP32, pl.Mem.Vec] = pl.tile.sqrt(b)
                d: pl.Tile[[32, 16], pl.FP32, pl.Mem.Vec] = pl.tile.abs(c)
                pl.store(d, [0, 0], out)

        after = _run_pass(Before)
        ir.assert_structural_equal(after, Expected)
        ir.assert_structural_equal(_run_pass(after), after)

    def test_flat_unary_chain_preserves_shared_dn_result(self):
        """An additional use after sqrt still observes the original DN result of exp."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(
                self,
                a: pl.Tensor[[16, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
                dn: pl.Out[
                    pl.Tensor[[32, 16], pl.FP32, pl.TensorView(stride=[1, 32], layout=pl.TensorLayout.DN)]
                ],
            ):
                t = pl.load(a, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
                v = pl.tile.transpose_view(t)
                b: pl.Tile[[32, 16], pl.FP32, pl.Mem.Vec] = pl.tile.exp(v)
                c: pl.Tile[[32, 16], pl.FP32, pl.Mem.Vec] = pl.tile.sqrt(b)
                pl.store(c, [0, 0], out)
                pl.store(b, [0, 0], dn)

        after = _run_pass(Before)
        # The input repair, exp restoration and sqrt input repair must all remain.
        assert str(after).count("pl.tile.transpose(") == 3
        ir.assert_structural_equal(_run_pass(after), after)

    def test_flat_unary_chain_preserves_explicit_allocation(self):
        """A single SSA use cannot rule out other readers of an explicitly bound buffer."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(self, a: pl.Tensor[[16, 32], pl.FP32], out: pl.Out[pl.Tensor[[32, 16], pl.FP32]]):
                buf: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 2048)
                t = pl.load(a, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
                v = pl.tile.transpose_view(t)
                b: pl.Tile[[32, 16], pl.FP32, pl.MemRef(buf, 0, 2048), pl.Mem.Vec] = pl.tile.exp(v)
                c: pl.Tile[[32, 16], pl.FP32, pl.Mem.Vec] = pl.tile.sqrt(b)
                pl.store(c, [0, 0], out)

        after = _run_pass(Before)
        func = after.get_function("repro")
        assert func is not None and isinstance(func.body, ir.SeqStmts)
        # A transpose with a bound result type is printed as pl._dump.call.
        transposes = [
            s.var.type
            for s in func.body.stmts
            if isinstance(s, ir.AssignStmt)
            and isinstance(s.value, ir.Call)
            and s.value.op.name == ir.get_op("tile.transpose").name
        ]
        assert len(transposes) == 3
        restored = transposes[1]
        assert isinstance(restored, ir.TileType) and restored.memref is not None
        assert restored.memref.base_.name_hint == "buf"
        bound = [
            s.var.type for s in func.body.stmts if isinstance(s, ir.AssignStmt) and s.var.name_hint == "b"
        ]
        assert len(bound) == 1 and isinstance(bound[0], ir.TileType) and bound[0].memref is not None
        ir.assert_structural_equal(bound[0].memref, restored.memref)
        ir.assert_structural_equal(_run_pass(after), after)

    @pytest.mark.parametrize(
        ("dtype", "expr"),
        [
            ("FP32", "pl.tile.exp(pl.tile.transpose_view(t))"),
            ("FP32", "pl.tile.move(t, target_memory=pl.Mem.Vec, blayout=pl.TileLayout.col_major)"),
            ("FP8E4M3FN", "pl.tile.move(t, target_memory=pl.Mem.Vec, blayout=pl.TileLayout.col_major)"),
        ],
    )
    def test_layout_repair_binds_physical_write(self, dtype, expr):
        """The final view and its backing transpose must use the declared slot."""
        program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(x: pl.Tensor[[32, 32], pl.{dtype}], out: pl.Out[pl.Tensor[[32, 32], pl.{dtype}]]):
        t = pl.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
        bound: pl.Tile[[32, 32], pl.{dtype}, pl.MemRef("stage"), pl.Mem.Vec] = {expr}
        pl.store(bound, [0, 0], out)
""")
        after = passes.init_mem_ref()(_run_pass(program))
        func = after.get_function("kernel")
        assert func is not None and isinstance(func.body, ir.SeqStmts)
        bound = [
            stmt
            for stmt in func.body.stmts
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.var.type, ir.TileType)
            and stmt.var.type.memref is not None
            and stmt.var.type.memref.base_.name_hint == "stage"
        ]
        assert any(stmt.var.name_hint == "bound" for stmt in bound)
        writes = [
            stmt
            for stmt in bound
            if isinstance(stmt.value, ir.Call) and stmt.value.op.name == ir.get_op("tile.transpose").name
        ]
        assert len(writes) == 1

    def test_restored_flat_result_refreshes_padding_and_consumers(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, x: pl.Tensor[[16, 32], pl.FP32], out: pl.Out[pl.Tensor[[32, 16], pl.FP32]]):
                a = pl.load(x, [0, 0], [16, 32], valid_shape=[12, 32], target_memory=pl.Mem.Vec)
                padded = pl.fillpad(a, pad_value=pl.PadValue.zero)
                view = pl.tile.transpose_view(padded)
                b = pl.tile.exp(view)
                pl.store(b, [0, 0], out)
                _other = pl.tile.abs(b)

        after = _run_pass(Before)
        props = passes.IRPropertySet()
        props.insert(passes.IRProperty.AssignTypeSymmetry)
        diagnostics = passes.PropertyVerifierRegistry.verify(props, after)
        assert not diagnostics, [d.message for d in diagnostics]
        ir.assert_structural_equal(_run_pass(after), after)

    def test_layout_move_refreshes_padding_and_consumers(self):
        """The physical transpose drops the old pad descriptor on both sides of the assignment."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(self, x: pl.Tensor[[16, 32], pl.FP32], out: pl.Out[pl.Tensor[[16, 32], pl.FP32]]):
                a = pl.load(x, [0, 0], [16, 32], valid_shape=[12, 32], target_memory=pl.Mem.Vec)
                p = pl.fillpad(a, pad_value=pl.PadValue.zero)
                b = pl.tile.move(p, target_memory=pl.Mem.Vec, blayout=pl.TileLayout.col_major)
                pl.store(b, [0, 0], out)

        after = _run_pass(Before)
        func = after.get_function("repro")
        assert func is not None and isinstance(func.body, ir.SeqStmts)
        assignments = [stmt for stmt in func.body.stmts if isinstance(stmt, ir.AssignStmt)]
        bound = next(stmt for stmt in assignments if stmt.var.name_hint == "b")
        assert isinstance(bound.var.type, ir.TileType) and bound.var.type.tile_view is not None
        assert bound.var.type.tile_view.pad == pl.PadValue.null
        ir.assert_structural_equal(bound.var.type, bound.value.type)
        # The ND store needs a second conversion. Its view must read the updated binding.
        assert any(
            isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == ir.get_op("tile.transpose_view").name
            and stmt.value.args[0] is bound.var
            for stmt in assignments
        )
        ir.assert_structural_equal(_run_pass(after), after)

    @pytest.mark.parametrize("mask", [False, True])
    def test_dn_gather_vector_binding(self, mask):
        """Rebuilding the call with an ND source must preserve its vector result type."""
        cols = 2 if mask else 16
        expr = (
            "pl.tile.gather_mask(t, mask_pattern=pl.tile.MaskPattern.P0101)"
            if mask
            else "pl.tile.gather(t, idx, tmp)"
        )
        before = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        x: pl.Tensor[[16, {cols}], pl.FP32, pl.TensorView(stride=[1, 16], layout=pl.TensorLayout.DN)],
        out: pl.Out[pl.Tensor[[{"16, 1" if mask else "1, 16"}], pl.FP32]],
    ):
        t = pl.load(x, [0, 0], [16, {cols}], target_memory=pl.Mem.Vec)
        idx = pl.tile.full([1, 16], pl.INT32, 0)
        tmp = pl.tile.create([1, 16], pl.INT32)
        a = {expr}
        pl.store(a, [0, 0], out)
""")
        after = _run_pass(before)
        func = after.get_function("kernel")
        assert func is not None and isinstance(func.body, ir.SeqStmts)
        result = next(s for s in func.body.stmts if isinstance(s, ir.AssignStmt) and s.var.name_hint == "a")
        ir.assert_structural_equal(result.var.type, result.value.type)
        ir.assert_structural_equal(_run_pass(after), after)

    @pytest.mark.parametrize("assigned", [False, True])
    def test_scatter_updates_original_dn_destination(self, assigned):
        """A later read of the destination must observe the scatter, even without a result binding."""
        program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        x: pl.Tensor[[16, 32], pl.FP32, pl.TensorView(stride=[1, 16], layout=pl.TensorLayout.DN)],
        y: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
    ):
        dst = pl.load(x, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
        src = pl.load(y, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
        {"b = " if assigned else ""}pl.tile.scatter_mask(dst, src, mask_pattern=pl.tile.MaskPattern.P0101)
        pl.store(dst, [0, 0], out)
""")
        after = _run_pass(program)
        func = after.get_function("kernel")
        assert func is not None and isinstance(func.body, ir.SeqStmts)
        writes = [
            stmt.value
            for stmt in func.body.stmts
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == ir.get_op("tile.assemble").name
        ]
        assert len(writes) == 1 and isinstance(writes[0].args[0], ir.Var)
        assert writes[0].args[0].name_hint == "dst"
        ir.assert_structural_equal(_run_pass(after), after)

    def test_flat_unary_chain_stops_at_branch(self):
        """Even a single use in a nested block cannot elide the outer DN binding."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(
                self,
                flag: pl.Scalar[pl.BOOL],
                a: pl.Tensor[[16, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
            ):
                t = pl.load(a, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
                v = pl.tile.transpose_view(t)
                b: pl.Tile[[32, 16], pl.FP32, pl.Mem.Vec] = pl.tile.exp(v)
                if flag:
                    c: pl.Tile[[32, 16], pl.FP32, pl.Mem.Vec] = pl.tile.sqrt(b)
                    pl.store(c, [0, 0], out)

        after = _run_pass(Before)
        assert str(after).count("pl.tile.transpose(") == 3
        ir.assert_structural_equal(_run_pass(after), after)

    def test_explicit_flat_layout_move_permutes_bytes(self):
        """A Vec copy cannot implement a change in matrix order."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(self, a: pl.Tensor[[16, 32], pl.FP32], out: pl.Out[pl.Tensor[[32, 16], pl.FP32]]):
                t = pl.load(a, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
                v = pl.tile.transpose_view(t)
                y = pl.tile.move(v, target_memory=pl.Mem.Vec, blayout=pl.TileLayout.row_major)
                pl.store(y, [0, 0], out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(self, a: pl.Tensor[[16, 32], pl.FP32], out: pl.Out[pl.Tensor[[32, 16], pl.FP32]]):
                t = pl.load(a, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
                v = pl.tile.transpose_view(t)
                row = pl.tile.transpose_view(v)
                tmp = pl.tile.create([16, 32], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                y: pl.Tile[[32, 16], pl.FP32, pl.Mem.Vec] = pl.tile.transpose(row, 0, 1, tmp)
                pl.store(y, [0, 0], out)

        ir.assert_structural_equal(_run_pass(Before), Expected)

    def test_rewrites_matrix_exp_through_row_major_move(self):
        """`tile.exp` on a boxed col_major tile still uses `tile.move`."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(
                self,
                out: pl.Out[pl.Tensor[[16, 256], pl.FP32]],
            ) -> pl.Tensor[[16, 256], pl.FP32]:
                src: pl.Tile[[16, 256], pl.FP32] = pl.tile.create(
                    [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                col_major: pl.Tile[
                    [16, 256],
                    pl.FP32,
                    pl.MemorySpace.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
                ] = pl.tile.move(
                    src,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.row_major,
                )
                result: pl.Tile[
                    [16, 256],
                    pl.FP32,
                    pl.MemorySpace.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
                ] = pl.tile.exp(col_major)
                stored: pl.Tensor[[16, 256], pl.FP32] = pl.store(result, [0, 0], out)
                return stored

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(
                self,
                out: pl.Out[pl.Tensor[[16, 256], pl.FP32]],
            ) -> pl.Tensor[[16, 256], pl.FP32]:
                src: pl.Tile[[16, 256], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
                    [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                col_major: pl.Tile[
                    [16, 256],
                    pl.FP32,
                    pl.MemorySpace.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
                ] = pl.tile.move(
                    src,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.row_major,
                )
                col_major_rm: pl.Tile[[16, 256], pl.FP32, pl.MemorySpace.Vec] = pl.tile.move(
                    col_major,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.row_major,
                    slayout=pl.TileLayout.none_box,
                )
                result_rm: pl.Tile[[16, 256], pl.FP32, pl.MemorySpace.Vec] = pl.tile.exp(col_major_rm)
                result: pl.Tile[
                    [16, 256],
                    pl.FP32,
                    pl.MemorySpace.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
                ] = pl.tile.move(
                    result_rm,
                    target_memory=pl.MemorySpace.Vec,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.row_major,
                )
                stored: pl.Tensor[[16, 256], pl.FP32] = pl.store(result, [0, 0], out)
                return stored

        After = _run_pass(Before)
        ir.assert_structural_equal(After, Expected)

    def test_assigned_mscatter_repairs_vec_inputs_and_preserves_gm_result(self):
        """An assigned scatter to GM returns a tensor, so only its two inputs need conversion."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 32], pl.FP32],
                idx: pl.Tensor[[16, 32], pl.INT32],
                out: pl.Out[pl.Tensor[[512], pl.FP32]],
            ) -> pl.Tensor[[512], pl.FP32]:
                a = pl.load(src, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
                b = pl.load(idx, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
                values = pl.tile.transpose_view(a)
                indices = pl.tile.transpose_view(b)
                stored = pl.tile.mscatter(values, indices, out)
                return stored

        after = _run_pass(Before)
        assert str(after).count("pl.tile.transpose(") == 2
        func = after.get_function("kernel")
        assert func is not None and isinstance(func.body, ir.SeqStmts)
        result = next(
            s for s in func.body.stmts if isinstance(s, ir.AssignStmt) and s.var.name_hint == "stored"
        )
        assert isinstance(result.var.type, ir.TensorType)
        ir.assert_structural_equal(result.var.type, result.value.type)
        ir.assert_structural_equal(_run_pass(after), after)

    def test_repairs_eval_stmt_mscatter_inputs_through_row_major_reshape(self):
        """`tile.mscatter` as a bare statement repairs its col-major tile inputs.

        Covers the `EvalStmt` branch (`VisitStmt_(const EvalStmtPtr&)`): a
        discarded `tile.mscatter(src, idx, out)` call has no result var, so
        only input repair runs (no output restoration). `tile.mscatter`
        constrains arg0 (`src`) and arg1 (`idx`) to `row_major` (see
        `pto_ops_common.cpp`), and both are `[16, 1]` col-major vectors, so
        each is reshaped to `[1, 16] row_major` before the call. The `out`
        tensor argument is non-tile and left untouched.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(
                self,
                out: pl.Out[pl.Tensor[[256], pl.FP32]],
            ) -> pl.Tensor[[256], pl.FP32]:
                src: pl.Tile[[16, 1], pl.FP32] = pl.tile.create(
                    [16, 1], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                idx: pl.Tile[[16, 1], pl.INT32] = pl.tile.create(
                    [16, 1], dtype=pl.INT32, target_memory=pl.MemorySpace.Vec
                )
                pl.tile.mscatter(src, idx, out)
                return out

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(
                self,
                out: pl.Out[pl.Tensor[[256], pl.FP32]],
            ) -> pl.Tensor[[256], pl.FP32]:
                src: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
                    [16, 1], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                idx: pl.Tile[[16, 1], pl.INT32, pl.MemorySpace.Vec] = pl.tile.create(
                    [16, 1], dtype=pl.INT32, target_memory=pl.MemorySpace.Vec
                )
                src_rm: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(src, [1, 16])
                idx_rm: pl.Tile[[1, 16], pl.INT32, pl.MemorySpace.Vec] = pl.tile.reshape(idx, [1, 16])
                pl.tile.mscatter(src_rm, idx_rm, out)
                return out

        After = _run_pass(Before)
        ir.assert_structural_equal(After, Expected)

    @pytest.mark.parametrize("source_space", ["Mat", "Vec"])
    def test_scatter_matrix_gets_one_unboxed_move(self, source_space):
        """Mat placement and in-Vec repair should produce the same scatter input.

        Only the boxed source needs conversion. Its partial valid region must
        survive and the row-major indices should pass through unchanged.
        """
        signature = f"""
import pypto.language as pl


@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        src: pl.Tile[[16, 32], pl.FP32, pl.Mem.{source_space}, pl.TileView(
            blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, valid_shape=[8, 32]
        )],
        indices: pl.Tensor[[16, 32], pl.INT32],
        out: pl.Out[pl.Tensor[[512], pl.FP32]],
    ):
        idx = pl.load(indices, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
"""
        before = pl.parse_program(signature + "        pl.tile.mscatter(src, idx, out)")
        expected = pl.parse_program(
            signature
            + """
        row = pl.move(
            src, target_memory=pl.Mem.Vec, blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.none_box
        )
        pl.tile.mscatter(row, idx, out)
"""
        )
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        try:
            placed = passes.infer_tile_memory_space()(before)
            ir.assert_structural_equal(placed, expected if source_space == "Mat" else before)
            repaired = passes.resolve_backend_op_layouts()(placed)
            ir.assert_structural_equal(repaired, expected)
            ir.assert_structural_equal(passes.resolve_backend_op_layouts()(repaired), repaired)
        finally:
            backend.reset_for_testing()

    def test_non_incore_function_is_left_unchanged(self):
        """Non-`InCore` functions are skipped entirely (`RewriteFunction` guard).

        Layout constraints apply only to per-core elementwise execution, so
        `RewriteFunction` returns Group / Orchestration functions verbatim.
        The same `tile.abs` on a `[16, 1]` col-major vector that gets repaired
        in an `InCore` function must be a no-op here.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.Group)
            def repro(
                self,
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                src: pl.Tile[[16, 1], pl.FP32] = pl.tile.create(
                    [16, 1], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                result: pl.Tile[[16, 1], pl.FP32] = pl.tile.abs(src)
                stored: pl.Tensor[[16, 1], pl.FP32] = pl.store(result, [0, 0], out)
                return stored

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.Group)
            def repro(
                self,
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                src: pl.Tile[[16, 1], pl.FP32] = pl.tile.create(
                    [16, 1], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                result: pl.Tile[[16, 1], pl.FP32] = pl.tile.abs(src)
                stored: pl.Tensor[[16, 1], pl.FP32] = pl.store(result, [0, 0], out)
                return stored

        After = _run_pass(Before)
        ir.assert_structural_equal(After, Expected)

    def test_unconfigured_backend_is_left_unchanged(self):
        """With no backend configured the pass is a no-op (`RewriteFunction` guard).

        `RewriteFunction` returns early when `BackendConfig::IsConfigured()`
        is false. The same `tile.abs` on a `[16, 1]` col-major vector that
        gets repaired under Ascend910 must pass through unchanged when no
        backend is selected.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(
                self,
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                src: pl.Tile[[16, 1], pl.FP32] = pl.tile.create(
                    [16, 1], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                result: pl.Tile[[16, 1], pl.FP32] = pl.tile.abs(src)
                stored: pl.Tensor[[16, 1], pl.FP32] = pl.store(result, [0, 0], out)
                return stored

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def repro(
                self,
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                src: pl.Tile[[16, 1], pl.FP32] = pl.tile.create(
                    [16, 1], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                result: pl.Tile[[16, 1], pl.FP32] = pl.tile.abs(src)
                stored: pl.Tensor[[16, 1], pl.FP32] = pl.store(result, [0, 0], out)
                return stored

        After = _run_pass_without_backend(Before)
        ir.assert_structural_equal(After, Expected)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
