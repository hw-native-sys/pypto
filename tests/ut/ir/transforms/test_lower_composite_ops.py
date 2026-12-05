# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tests for the LowerCompositeOps pass.

The LowerCompositeOps pass decomposes composite tile ops into primitive
arithmetic tile ops. Today it covers ``tile.sin`` / ``tile.cos`` (Cody-Waite
range reduction + degree-9 odd Horner polynomial). The decomposition uses
only ``tile.muls``, ``tile.adds``, ``tile.add``, ``tile.sub``, ``tile.mul``
and ``tile.cast`` — no sin/cos remain after the pass.

Decomposition tests use the Before/Expected pattern: the ``Expected`` program
pins the full decomposed primitive tree so any change to the lowering surfaces
as a structural diff.
"""

import re

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import DataType, backend, ir, passes
from pypto.backend import BackendType
from pypto.ir import OptimizationStrategy, PassManager
from pypto.ir.op import tile as _ir_ops_tile
from pypto.language.parser.diagnostics import ParserError
from pypto.pypto_core import ir as _ir_core

_OP_PLD_TILE_REMOTE_LOAD = ir.get_op("pld.tile.remote_load").name
_OP_TILE_LOAD = ir.get_op("tile.load").name
_OP_TILE_TQUANT_MX = ir.get_op("tile.tquant_mx").name
_OP_TILE_TQUANT_MX_RAW = ir.get_op("tile.tquant_mx_raw").name
_OP_TILE_TMOV_X2ZZ = ir.get_op("tile.tmov_x2zz").name
_OP_TILE_TRANSPOSE = ir.get_op("tile.transpose").name
_OP_TILE_CAST = ir.get_op("tile.cast").name

# Primitive tile ops the decomposition is allowed to emit (besides framework
# infrastructure ops like tile.load / tile.store / tile.move that wrap the
# decomposed body).
_DECOMP_PRIMITIVES = {
    ir.get_op("tile.muls").name,
    ir.get_op("tile.adds").name,
    ir.get_op("tile.add").name,
    ir.get_op("tile.sub").name,
    ir.get_op("tile.mul").name,
    ir.get_op("tile.cast").name,
}


class _OpNameCollector(ir.IRVisitor):
    """Walk the IR and record the ``op.name`` of every Call encountered."""

    def __init__(self) -> None:
        super().__init__()
        self.op_names: list[str] = []

    def visit_call(self, op: ir.Call) -> None:
        self.op_names.append(op.op.name)
        super().visit_call(op)


def _collect_op_names(prog) -> list[str]:
    collector = _OpNameCollector()
    collector.visit_program(prog)
    return collector.op_names


def test_lower_composite_ops_pass_factory_exists():
    """The factory returns a Pass instance with the expected name."""
    p = passes.lower_composite_ops()
    assert p is not None
    assert p.get_name() == "LowerCompositeOps"


def test_lower_composite_ops_noop_on_no_trig():
    """Pass must leave programs without sin/cos unchanged."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main_incore_0(
            self,
            x: pl.Tensor[[16, 16], pl.FP32],
            out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            x_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(x, [0, 0], [16, 16])
            y_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.exp(x_tile)
            out_0: pl.Tensor[[16, 16], pl.FP32] = pl.store(y_tile, [0, 0], out_0)
            return out_0

        @pl.function
        def main(self, x: pl.Tensor[[16, 16], pl.FP32]) -> pl.Tensor[[16, 16], pl.FP32]:
            out_0: pl.Tensor[[16, 16], pl.FP32] = pl.create_tensor([16, 16], dtype=pl.FP32)
            r: pl.Tensor[[16, 16], pl.FP32] = self.main_incore_0(x, out_0)
            return r

    After = passes.lower_composite_ops()(Before)
    ir.assert_structural_equal(After, Before)


def test_sin_is_decomposed_to_primitives():
    """``tile.sin`` is decomposed into the full Cody-Waite + Horner primitive tree."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main_incore_0(
            self,
            x: pl.Tensor[[16, 16], pl.FP32],
            out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            x_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(x, [0, 0], [16, 16])
            y_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.sin(x_tile)
            out_0: pl.Tensor[[16, 16], pl.FP32] = pl.store(y_tile, [0, 0], out_0)
            return out_0

        @pl.function
        def main(self, x: pl.Tensor[[16, 16], pl.FP32]) -> pl.Tensor[[16, 16], pl.FP32]:
            out_0: pl.Tensor[[16, 16], pl.FP32] = pl.create_tensor([16, 16], dtype=pl.FP32)
            r: pl.Tensor[[16, 16], pl.FP32] = self.main_incore_0(x, out_0)
            return r

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
        def main_incore_0(
            x: pl.Tensor[[16, 16], pl.FP32], out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]]
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            x_tile = pl.tile.load(x, [0, 0], [16, 16], [16, 16])
            y_tile__pi_inv_x_tmp_v0 = pl.tile.muls(x_tile, 0.31830987334251404)
            y_tile__k_i_tmp_v1 = pl.tile.cast(y_tile__pi_inv_x_tmp_v0, target_type=pl.INT32, mode="round")
            y_tile__k_f_tmp_v2 = pl.tile.cast(y_tile__k_i_tmp_v1, target_type=pl.FP32, mode="none")
            y_tile__k_pi_v2_tmp_v3 = pl.tile.muls(y_tile__k_f_tmp_v2, 3.140625)
            y_tile__t0_tmp_v4 = pl.tile.sub(x_tile, y_tile__k_pi_v2_tmp_v3)
            y_tile__k_pi_c1_tmp_v5 = pl.tile.muls(y_tile__k_f_tmp_v2, 0.0009670257568359375)
            y_tile__t1_tmp_v6 = pl.tile.sub(y_tile__t0_tmp_v4, y_tile__k_pi_c1_tmp_v5)
            y_tile__k_pi_c2_tmp_v7 = pl.tile.muls(y_tile__k_f_tmp_v2, 6.2771141529083252e-07)
            y_tile__t2_tmp_v8 = pl.tile.sub(y_tile__t1_tmp_v6, y_tile__k_pi_c2_tmp_v7)
            y_tile__k_pi_c3_tmp_v9 = pl.tile.muls(y_tile__k_f_tmp_v2, 1.2164491636212915e-10)
            y_tile__t3_tmp_v10 = pl.tile.sub(y_tile__t2_tmp_v8, y_tile__k_pi_c3_tmp_v9)
            y_tile__k_pi_c4_tmp_v11 = pl.tile.muls(y_tile__k_f_tmp_v2, -1.0290622927356871e-13)
            y_tile__t4_tmp_v12 = pl.tile.sub(y_tile__t3_tmp_v10, y_tile__k_pi_c4_tmp_v11)
            y_tile__half_k_tmp_v13 = pl.tile.muls(y_tile__k_f_tmp_v2, 0.5)
            y_tile__floor_hk_i_tmp_v14 = pl.tile.cast(
                y_tile__half_k_tmp_v13, target_type=pl.INT32, mode="floor"
            )
            y_tile__floor_hk_f_tmp_v15 = pl.tile.cast(
                y_tile__floor_hk_i_tmp_v14, target_type=pl.FP32, mode="none"
            )
            y_tile__floor_x4_tmp_v16 = pl.tile.muls(y_tile__floor_hk_f_tmp_v15, 4.0)
            y_tile__neg2_k_tmp_v17 = pl.tile.muls(y_tile__k_f_tmp_v2, -2.0)
            y_tile__sign_pre_tmp_v18 = pl.tile.add(y_tile__floor_x4_tmp_v16, y_tile__neg2_k_tmp_v17)
            y_tile__sign_tmp_v19 = pl.tile.adds(y_tile__sign_pre_tmp_v18, 1.0)
            y_tile__t2sq_tmp_v20 = pl.tile.mul(y_tile__t4_tmp_v12, y_tile__t4_tmp_v12)
            y_tile__p_r0_tmp_v21 = pl.tile.muls(y_tile__t2sq_tmp_v20, 2.6049265215988271e-06)
            y_tile__p_r1_tmp_v22 = pl.tile.adds(y_tile__p_r0_tmp_v21, -0.00019808944489341229)
            y_tile__p_t2_r1_tmp_v23 = pl.tile.mul(y_tile__p_r1_tmp_v22, y_tile__t2sq_tmp_v20)
            y_tile__p_r2_tmp_v24 = pl.tile.adds(y_tile__p_t2_r1_tmp_v23, 0.0083330497145652771)
            y_tile__p_t2_r2_tmp_v25 = pl.tile.mul(y_tile__p_r2_tmp_v24, y_tile__t2sq_tmp_v20)
            y_tile__p_r3_tmp_v26 = pl.tile.adds(y_tile__p_t2_r2_tmp_v25, -0.16666658222675323)
            y_tile__p_t2_r3_tmp_v27 = pl.tile.mul(y_tile__p_r3_tmp_v26, y_tile__t2sq_tmp_v20)
            y_tile__p_one_tmp_v28 = pl.tile.adds(y_tile__p_t2_r3_tmp_v27, 1.0)
            y_tile__t_p_tmp_v29 = pl.tile.mul(y_tile__t4_tmp_v12, y_tile__p_one_tmp_v28)
            y_tile = pl.tile.mul(y_tile__sign_tmp_v19, y_tile__t_p_tmp_v29)
            out_0 = pl.tile.store(y_tile, [0, 0], out_0)
            return out_0

        @pl.function
        def main(self, x: pl.Tensor[[16, 16], pl.FP32]) -> pl.Tensor[[16, 16], pl.FP32]:
            out_0 = pl.tensor.create([16, 16], dtype=pl.FP32, layout=pl.TensorLayout.ND)
            r = self.main_incore_0(x, out_0)
            return r

    After = passes.lower_composite_ops()(Before)
    ir.assert_structural_equal(After, Expected)


def test_cos_is_decomposed_to_primitives():
    """``tile.cos`` is decomposed into the full Cody-Waite + Horner primitive tree."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main_incore_0(
            self,
            x: pl.Tensor[[16, 16], pl.FP32],
            out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            x_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(x, [0, 0], [16, 16])
            y_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.cos(x_tile)
            out_0: pl.Tensor[[16, 16], pl.FP32] = pl.store(y_tile, [0, 0], out_0)
            return out_0

        @pl.function
        def main(self, x: pl.Tensor[[16, 16], pl.FP32]) -> pl.Tensor[[16, 16], pl.FP32]:
            out_0: pl.Tensor[[16, 16], pl.FP32] = pl.create_tensor([16, 16], dtype=pl.FP32)
            r: pl.Tensor[[16, 16], pl.FP32] = self.main_incore_0(x, out_0)
            return r

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
        def main_incore_0(
            x: pl.Tensor[[16, 16], pl.FP32], out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]]
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            x_tile = pl.tile.load(x, [0, 0], [16, 16], [16, 16])
            y_tile__pi_inv_x_tmp_v0 = pl.tile.muls(x_tile, 0.31830987334251404)
            y_tile__k_pre_tmp_v1 = pl.tile.adds(y_tile__pi_inv_x_tmp_v0, 0.5)
            y_tile__k_i_tmp_v2 = pl.tile.cast(y_tile__k_pre_tmp_v1, target_type=pl.INT32, mode="rint")
            y_tile__k_f_tmp_v3 = pl.tile.cast(y_tile__k_i_tmp_v2, target_type=pl.FP32, mode="none")
            y_tile__k_pi_v2_tmp_v4 = pl.tile.muls(y_tile__k_f_tmp_v3, 3.140625)
            y_tile__t0_tmp_v5 = pl.tile.sub(x_tile, y_tile__k_pi_v2_tmp_v4)
            y_tile__k_pi_c1_tmp_v6 = pl.tile.muls(y_tile__k_f_tmp_v3, 0.0009670257568359375)
            y_tile__t1_tmp_v7 = pl.tile.sub(y_tile__t0_tmp_v5, y_tile__k_pi_c1_tmp_v6)
            y_tile__t1h_tmp_v8 = pl.tile.adds(y_tile__t1_tmp_v7, 1.5707963705062866)
            y_tile__k_pi_c2_tmp_v9 = pl.tile.muls(y_tile__k_f_tmp_v3, 6.2771141529083252e-07)
            y_tile__t2_tmp_v10 = pl.tile.sub(y_tile__t1h_tmp_v8, y_tile__k_pi_c2_tmp_v9)
            y_tile__k_pi_c3_tmp_v11 = pl.tile.muls(y_tile__k_f_tmp_v3, 1.2164491636212915e-10)
            y_tile__t3_tmp_v12 = pl.tile.sub(y_tile__t2_tmp_v10, y_tile__k_pi_c3_tmp_v11)
            y_tile__k_pi_c4_tmp_v13 = pl.tile.muls(y_tile__k_f_tmp_v3, -1.0290622927356871e-13)
            y_tile__t4_tmp_v14 = pl.tile.sub(y_tile__t3_tmp_v12, y_tile__k_pi_c4_tmp_v13)
            y_tile__t4t_tmp_v15 = pl.tile.adds(y_tile__t4_tmp_v14, -4.3711388286737929e-08)
            y_tile__half_k_tmp_v16 = pl.tile.muls(y_tile__k_f_tmp_v3, 0.5)
            y_tile__floor_hk_i_tmp_v17 = pl.tile.cast(
                y_tile__half_k_tmp_v16, target_type=pl.INT32, mode="floor"
            )
            y_tile__floor_hk_f_tmp_v18 = pl.tile.cast(
                y_tile__floor_hk_i_tmp_v17, target_type=pl.FP32, mode="none"
            )
            y_tile__floor_x4_tmp_v19 = pl.tile.muls(y_tile__floor_hk_f_tmp_v18, 4.0)
            y_tile__neg2_k_tmp_v20 = pl.tile.muls(y_tile__k_f_tmp_v3, -2.0)
            y_tile__sign_pre_tmp_v21 = pl.tile.add(y_tile__floor_x4_tmp_v19, y_tile__neg2_k_tmp_v20)
            y_tile__sign_tmp_v22 = pl.tile.adds(y_tile__sign_pre_tmp_v21, 1.0)
            y_tile__t2sq_tmp_v23 = pl.tile.mul(y_tile__t4t_tmp_v15, y_tile__t4t_tmp_v15)
            y_tile__p_r0_tmp_v24 = pl.tile.muls(y_tile__t2sq_tmp_v23, 2.6049265215988271e-06)
            y_tile__p_r1_tmp_v25 = pl.tile.adds(y_tile__p_r0_tmp_v24, -0.00019808944489341229)
            y_tile__p_t2_r1_tmp_v26 = pl.tile.mul(y_tile__p_r1_tmp_v25, y_tile__t2sq_tmp_v23)
            y_tile__p_r2_tmp_v27 = pl.tile.adds(y_tile__p_t2_r1_tmp_v26, 0.0083330497145652771)
            y_tile__p_t2_r2_tmp_v28 = pl.tile.mul(y_tile__p_r2_tmp_v27, y_tile__t2sq_tmp_v23)
            y_tile__p_r3_tmp_v29 = pl.tile.adds(y_tile__p_t2_r2_tmp_v28, -0.16666658222675323)
            y_tile__p_t2_r3_tmp_v30 = pl.tile.mul(y_tile__p_r3_tmp_v29, y_tile__t2sq_tmp_v23)
            y_tile__p_one_tmp_v31 = pl.tile.adds(y_tile__p_t2_r3_tmp_v30, 1.0)
            y_tile__t_p_tmp_v32 = pl.tile.mul(y_tile__t4t_tmp_v15, y_tile__p_one_tmp_v31)
            y_tile = pl.tile.mul(y_tile__sign_tmp_v22, y_tile__t_p_tmp_v32)
            out_0 = pl.tile.store(y_tile, [0, 0], out_0)
            return out_0

        @pl.function
        def main(self, x: pl.Tensor[[16, 16], pl.FP32]) -> pl.Tensor[[16, 16], pl.FP32]:
            out_0 = pl.tensor.create([16, 16], dtype=pl.FP32, layout=pl.TensorLayout.ND)
            r = self.main_incore_0(x, out_0)
            return r

    After = passes.lower_composite_ops()(Before)
    ir.assert_structural_equal(After, Expected)


def test_sin_lowering_is_idempotent():
    """Running the pass twice gives the same IR as running it once."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def main_incore_0(
            self,
            x: pl.Tensor[[16, 16], pl.FP32],
            out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            x_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(x, [0, 0], [16, 16])
            y_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.sin(x_tile)
            out_0: pl.Tensor[[16, 16], pl.FP32] = pl.store(y_tile, [0, 0], out_0)
            return out_0

        @pl.function
        def main(self, x: pl.Tensor[[16, 16], pl.FP32]) -> pl.Tensor[[16, 16], pl.FP32]:
            out_0: pl.Tensor[[16, 16], pl.FP32] = pl.create_tensor([16, 16], dtype=pl.FP32)
            r: pl.Tensor[[16, 16], pl.FP32] = self.main_incore_0(x, out_0)
            return r

    once = passes.lower_composite_ops()(Prog)
    twice = passes.lower_composite_ops()(once)
    ir.assert_structural_equal(twice, once)


def test_cos_lowering_is_idempotent():
    """Running the pass twice on a cos program gives the same IR as once."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def main_incore_0(
            self,
            x: pl.Tensor[[16, 16], pl.FP32],
            out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            x_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(x, [0, 0], [16, 16])
            y_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.cos(x_tile)
            out_0: pl.Tensor[[16, 16], pl.FP32] = pl.store(y_tile, [0, 0], out_0)
            return out_0

        @pl.function
        def main(self, x: pl.Tensor[[16, 16], pl.FP32]) -> pl.Tensor[[16, 16], pl.FP32]:
            out_0: pl.Tensor[[16, 16], pl.FP32] = pl.create_tensor([16, 16], dtype=pl.FP32)
            r: pl.Tensor[[16, 16], pl.FP32] = self.main_incore_0(x, out_0)
            return r

    once = passes.lower_composite_ops()(Prog)
    twice = passes.lower_composite_ops()(once)
    ir.assert_structural_equal(twice, once)


def _collect_op_names(program):
    names = []

    class Collector(ir.IRVisitor):
        def visit_call(self, op):
            names.append(op.op.name)
            super().visit_call(op)

    Collector().visit_program(program)
    return names


@pytest.mark.parametrize(
    ("group_axis", "src_rows", "src_cols", "quant_rows", "quant_cols"),
    [
        (1, 16, 64, 16, 64),
        (0, 32, 64, 64, 32),
    ],
)
def test_tquant_mx_is_decomposed_to_value_returning_ops(
    group_axis, src_rows, src_cols, quant_rows, quant_cols
):
    """``tile.tquant_mx`` lowers to Bind of ``tquant_mx_raw`` + ``tmov_x2zz`` (not Eval)."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main_incore_0(
            self,
            src: pl.Tensor[[src_rows, src_cols], pl.FP16],
            out: pl.Out[pl.Tensor[[quant_rows, quant_cols], pl.FP8E4M3FN]],
        ) -> pl.Tensor[[quant_rows, quant_cols], pl.FP8E4M3FN]:
            quant, _scale = pl.quant_mx(
                pl.load(src, [0, 0], [src_rows, src_cols]),
                group_axis=group_axis,
            )
            return pl.store(quant, [0, 0], out)

        @pl.function
        def main(
            self, src: pl.Tensor[[src_rows, src_cols], pl.FP16]
        ) -> pl.Tensor[[quant_rows, quant_cols], pl.FP8E4M3FN]:
            out = pl.create_tensor([quant_rows, quant_cols], dtype=pl.FP8E4M3FN)
            return self.main_incore_0(src, out)

    After = passes.lower_composite_ops()(Before)
    names = _collect_op_names(After)
    assert _OP_TILE_TQUANT_MX not in names
    assert _OP_TILE_TQUANT_MX_RAW in names
    assert _OP_TILE_TMOV_X2ZZ in names
    assert (_OP_TILE_TRANSPOSE in names) == (group_axis == 0)

    class FormCollector(ir.IRVisitor):
        def __init__(self):
            super().__init__()
            self.eval_raw = 0
            self.assign_raw = 0
            self.assign_x2zz = 0

        def visit_eval_stmt(self, op):
            if isinstance(op.expr, ir.Call) and op.expr.op.name == _OP_TILE_TQUANT_MX_RAW:
                self.eval_raw += 1
            super().visit_eval_stmt(op)

        def visit_assign_stmt(self, op):
            if isinstance(op.value, ir.Call):
                if op.value.op.name == _OP_TILE_TQUANT_MX_RAW:
                    self.assign_raw += 1
                elif op.value.op.name == _OP_TILE_TMOV_X2ZZ:
                    self.assign_x2zz += 1
            super().visit_assign_stmt(op)

    forms = FormCollector()
    forms.visit_program(After)
    assert (forms.eval_raw, forms.assign_raw, forms.assign_x2zz) == (0, 1, 1)

    twice = passes.lower_composite_ops()(After)
    ir.assert_structural_equal(twice, After)


@pytest.mark.parametrize("dtype", [DataType.FP8E4M3FN, DataType.FP8E5M2])
@pytest.mark.parametrize("group_axis", [0, 1])
@pytest.mark.parametrize("destinations", [("quantized", "scale"), ("quantized", None), (None, "scale")])
def test_tquant_mx_forwards_bound_tuple_storage_to_allocating_lowerings(dtype, group_axis, destinations):
    """Both quantization recipes preserve complete and partial result placements."""
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    span = ir.Span.unknown()
    source_type = ir.TileType([32, 64], DataType.FP32, None, None, ir.MemorySpace.Vec)
    source = ir.Var("source", source_type, span)
    call = _ir_ops_tile.tquant_mx(source, group_axis=group_axis, dtype=dtype, span=span)
    bound = ir.bind_result_storage(call, [ir.MemRef(name) if name else None for name in destinations])
    result = ir.Var("result", bound.type, span)
    function = ir.Function(
        "main",
        [source],
        [],
        ir.AssignStmt(result, bound, span),
        span,
        ir.FunctionType.InCore,
    )

    lowered = passes.lower_composite_ops()(ir.Program([function], "BoundTQuant", span))
    bound_calls: dict[str, list[str]] = {}

    class Collector(ir.IRVisitor):
        def visit_call(self, op):
            if op.op.name not in {_OP_TILE_TQUANT_MX_RAW, _OP_TILE_TMOV_X2ZZ, _OP_TILE_CAST}:
                return super().visit_call(op)
            types = op.type.types if isinstance(op.type, ir.TupleType) else [op.type]
            for index, type_ in enumerate(types):
                if isinstance(type_, ir.TileType) and type_.memref is not None:
                    bound_calls.setdefault(op.op.name, []).append(f"{index}:{type_.memref.base_.name_hint}")
            super().visit_call(op)

    Collector().visit_program(lowered)
    payload_op = _OP_TILE_CAST if dtype == DataType.FP8E5M2 else _OP_TILE_TQUANT_MX_RAW
    assert bound_calls.get(payload_op, []) == (["0:quantized"] if destinations[0] else [])
    assert bound_calls.get(_OP_TILE_TMOV_X2ZZ, []) == (["0:scale"] if destinations[1] else [])
    # Allocation/alias validation must also accept the lowered views, rather
    # than only preserving the spelling of MemRefs in an intermediate type.
    passes.init_mem_ref()(passes.flatten_tile_nd_to_2d()(lowered))


def test_both_sin_and_cos_in_same_function():
    """Verify sin and cos lowering don't interfere when both appear in one function."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main_incore_0(
            self,
            x: pl.Tensor[[16, 16], pl.FP32],
            out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            x_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(x, [0, 0], [16, 16])
            a: pl.Tile[[16, 16], pl.FP32] = pl.tile.sin(x_tile)
            b: pl.Tile[[16, 16], pl.FP32] = pl.tile.cos(x_tile)
            y_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.add(a, b)
            out_0: pl.Tensor[[16, 16], pl.FP32] = pl.store(y_tile, [0, 0], out_0)
            return out_0

        @pl.function
        def main(self, x: pl.Tensor[[16, 16], pl.FP32]) -> pl.Tensor[[16, 16], pl.FP32]:
            out_0: pl.Tensor[[16, 16], pl.FP32] = pl.create_tensor([16, 16], dtype=pl.FP32)
            r: pl.Tensor[[16, 16], pl.FP32] = self.main_incore_0(x, out_0)
            return r

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
        def main_incore_0(
            x: pl.Tensor[[16, 16], pl.FP32], out_0: pl.Out[pl.Tensor[[16, 16], pl.FP32]]
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            x_tile = pl.tile.load(x, [0, 0], [16, 16], [16, 16])
            a__pi_inv_x_tmp_v0 = pl.tile.muls(x_tile, 0.31830987334251404)
            a__k_i_tmp_v1 = pl.tile.cast(a__pi_inv_x_tmp_v0, target_type=pl.INT32, mode="round")
            a__k_f_tmp_v2 = pl.tile.cast(a__k_i_tmp_v1, target_type=pl.FP32, mode="none")
            a__k_pi_v2_tmp_v3 = pl.tile.muls(a__k_f_tmp_v2, 3.140625)
            a__t0_tmp_v4 = pl.tile.sub(x_tile, a__k_pi_v2_tmp_v3)
            a__k_pi_c1_tmp_v5 = pl.tile.muls(a__k_f_tmp_v2, 0.0009670257568359375)
            a__t1_tmp_v6 = pl.tile.sub(a__t0_tmp_v4, a__k_pi_c1_tmp_v5)
            a__k_pi_c2_tmp_v7 = pl.tile.muls(a__k_f_tmp_v2, 6.2771141529083252e-07)
            a__t2_tmp_v8 = pl.tile.sub(a__t1_tmp_v6, a__k_pi_c2_tmp_v7)
            a__k_pi_c3_tmp_v9 = pl.tile.muls(a__k_f_tmp_v2, 1.2164491636212915e-10)
            a__t3_tmp_v10 = pl.tile.sub(a__t2_tmp_v8, a__k_pi_c3_tmp_v9)
            a__k_pi_c4_tmp_v11 = pl.tile.muls(a__k_f_tmp_v2, -1.0290622927356871e-13)
            a__t4_tmp_v12 = pl.tile.sub(a__t3_tmp_v10, a__k_pi_c4_tmp_v11)
            a__half_k_tmp_v13 = pl.tile.muls(a__k_f_tmp_v2, 0.5)
            a__floor_hk_i_tmp_v14 = pl.tile.cast(a__half_k_tmp_v13, target_type=pl.INT32, mode="floor")
            a__floor_hk_f_tmp_v15 = pl.tile.cast(a__floor_hk_i_tmp_v14, target_type=pl.FP32, mode="none")
            a__floor_x4_tmp_v16 = pl.tile.muls(a__floor_hk_f_tmp_v15, 4.0)
            a__neg2_k_tmp_v17 = pl.tile.muls(a__k_f_tmp_v2, -2.0)
            a__sign_pre_tmp_v18 = pl.tile.add(a__floor_x4_tmp_v16, a__neg2_k_tmp_v17)
            a__sign_tmp_v19 = pl.tile.adds(a__sign_pre_tmp_v18, 1.0)
            a__t2sq_tmp_v20 = pl.tile.mul(a__t4_tmp_v12, a__t4_tmp_v12)
            a__p_r0_tmp_v21 = pl.tile.muls(a__t2sq_tmp_v20, 2.6049265215988271e-06)
            a__p_r1_tmp_v22 = pl.tile.adds(a__p_r0_tmp_v21, -0.00019808944489341229)
            a__p_t2_r1_tmp_v23 = pl.tile.mul(a__p_r1_tmp_v22, a__t2sq_tmp_v20)
            a__p_r2_tmp_v24 = pl.tile.adds(a__p_t2_r1_tmp_v23, 0.0083330497145652771)
            a__p_t2_r2_tmp_v25 = pl.tile.mul(a__p_r2_tmp_v24, a__t2sq_tmp_v20)
            a__p_r3_tmp_v26 = pl.tile.adds(a__p_t2_r2_tmp_v25, -0.16666658222675323)
            a__p_t2_r3_tmp_v27 = pl.tile.mul(a__p_r3_tmp_v26, a__t2sq_tmp_v20)
            a__p_one_tmp_v28 = pl.tile.adds(a__p_t2_r3_tmp_v27, 1.0)
            a__t_p_tmp_v29 = pl.tile.mul(a__t4_tmp_v12, a__p_one_tmp_v28)
            a = pl.tile.mul(a__sign_tmp_v19, a__t_p_tmp_v29)
            b__pi_inv_x_tmp_v30 = pl.tile.muls(x_tile, 0.31830987334251404)
            b__k_pre_tmp_v31 = pl.tile.adds(b__pi_inv_x_tmp_v30, 0.5)
            b__k_i_tmp_v32 = pl.tile.cast(b__k_pre_tmp_v31, target_type=pl.INT32, mode="rint")
            b__k_f_tmp_v33 = pl.tile.cast(b__k_i_tmp_v32, target_type=pl.FP32, mode="none")
            b__k_pi_v2_tmp_v34 = pl.tile.muls(b__k_f_tmp_v33, 3.140625)
            b__t0_tmp_v35 = pl.tile.sub(x_tile, b__k_pi_v2_tmp_v34)
            b__k_pi_c1_tmp_v36 = pl.tile.muls(b__k_f_tmp_v33, 0.0009670257568359375)
            b__t1_tmp_v37 = pl.tile.sub(b__t0_tmp_v35, b__k_pi_c1_tmp_v36)
            b__t1h_tmp_v38 = pl.tile.adds(b__t1_tmp_v37, 1.5707963705062866)
            b__k_pi_c2_tmp_v39 = pl.tile.muls(b__k_f_tmp_v33, 6.2771141529083252e-07)
            b__t2_tmp_v40 = pl.tile.sub(b__t1h_tmp_v38, b__k_pi_c2_tmp_v39)
            b__k_pi_c3_tmp_v41 = pl.tile.muls(b__k_f_tmp_v33, 1.2164491636212915e-10)
            b__t3_tmp_v42 = pl.tile.sub(b__t2_tmp_v40, b__k_pi_c3_tmp_v41)
            b__k_pi_c4_tmp_v43 = pl.tile.muls(b__k_f_tmp_v33, -1.0290622927356871e-13)
            b__t4_tmp_v44 = pl.tile.sub(b__t3_tmp_v42, b__k_pi_c4_tmp_v43)
            b__t4t_tmp_v45 = pl.tile.adds(b__t4_tmp_v44, -4.3711388286737929e-08)
            b__half_k_tmp_v46 = pl.tile.muls(b__k_f_tmp_v33, 0.5)
            b__floor_hk_i_tmp_v47 = pl.tile.cast(b__half_k_tmp_v46, target_type=pl.INT32, mode="floor")
            b__floor_hk_f_tmp_v48 = pl.tile.cast(b__floor_hk_i_tmp_v47, target_type=pl.FP32, mode="none")
            b__floor_x4_tmp_v49 = pl.tile.muls(b__floor_hk_f_tmp_v48, 4.0)
            b__neg2_k_tmp_v50 = pl.tile.muls(b__k_f_tmp_v33, -2.0)
            b__sign_pre_tmp_v51 = pl.tile.add(b__floor_x4_tmp_v49, b__neg2_k_tmp_v50)
            b__sign_tmp_v52 = pl.tile.adds(b__sign_pre_tmp_v51, 1.0)
            b__t2sq_tmp_v53 = pl.tile.mul(b__t4t_tmp_v45, b__t4t_tmp_v45)
            b__p_r0_tmp_v54 = pl.tile.muls(b__t2sq_tmp_v53, 2.6049265215988271e-06)
            b__p_r1_tmp_v55 = pl.tile.adds(b__p_r0_tmp_v54, -0.00019808944489341229)
            b__p_t2_r1_tmp_v56 = pl.tile.mul(b__p_r1_tmp_v55, b__t2sq_tmp_v53)
            b__p_r2_tmp_v57 = pl.tile.adds(b__p_t2_r1_tmp_v56, 0.0083330497145652771)
            b__p_t2_r2_tmp_v58 = pl.tile.mul(b__p_r2_tmp_v57, b__t2sq_tmp_v53)
            b__p_r3_tmp_v59 = pl.tile.adds(b__p_t2_r2_tmp_v58, -0.16666658222675323)
            b__p_t2_r3_tmp_v60 = pl.tile.mul(b__p_r3_tmp_v59, b__t2sq_tmp_v53)
            b__p_one_tmp_v61 = pl.tile.adds(b__p_t2_r3_tmp_v60, 1.0)
            b__t_p_tmp_v62 = pl.tile.mul(b__t4t_tmp_v45, b__p_one_tmp_v61)
            b = pl.tile.mul(b__sign_tmp_v52, b__t_p_tmp_v62)
            y_tile = pl.tile.add(a, b)
            out_0 = pl.tile.store(y_tile, [0, 0], out_0)
            return out_0

        @pl.function
        def main(self, x: pl.Tensor[[16, 16], pl.FP32]) -> pl.Tensor[[16, 16], pl.FP32]:
            out_0 = pl.tensor.create([16, 16], dtype=pl.FP32, layout=pl.TensorLayout.ND)
            r = self.main_incore_0(x, out_0)
            return r

    After = passes.lower_composite_ops()(Before)
    ir.assert_structural_equal(After, Expected)


def test_sin_in_return_stmt_is_decomposed():
    """A ``tile.sin`` Call placed directly inside ``ReturnStmt::value_`` (i.e.
    not pre-bound to an AssignStmt — the shape pre-SSA / standalone callers can
    surface) must still be decomposed by the pass.

    SSA-form programs never produce this shape (every Call is bound to an
    AssignStmt), so the test constructs the IR programmatically via the IR
    builder API to exercise the ``VisitStmt_(ReturnStmtPtr)`` override.
    """
    span = ir.Span.unknown()
    tile_type = ir.TileType([16, 16], ir.DataType.FP32)

    x_param = ir.Var("x", tile_type, span)
    sin_call = ir.create_op_call("tile.sin", [x_param], {}, span)
    body = ir.ReturnStmt([sin_call], span)
    func = ir.Function("trig_return", [x_param], [tile_type], body, span, ir.FunctionType.InCore)
    prog = ir.Program([func], "test_program", span)

    after = passes.lower_composite_ops()(prog)
    op_names = set(_collect_op_names(after))

    # The trig op embedded directly in ReturnStmt must be lowered.
    assert "tile.sin" not in op_names

    # Decomposition primitives must appear in the lowered IR.
    assert _DECOMP_PRIMITIVES & op_names, "lowering produced no primitive ops"


def test_cos_in_return_stmt_is_decomposed():
    """Mirror of ``test_sin_in_return_stmt_is_decomposed`` for ``tile.cos``."""
    span = ir.Span.unknown()
    tile_type = ir.TileType([16, 16], ir.DataType.FP32)

    x_param = ir.Var("x", tile_type, span)
    cos_call = ir.create_op_call("tile.cos", [x_param], {}, span)
    body = ir.ReturnStmt([cos_call], span)
    func = ir.Function("trig_return", [x_param], [tile_type], body, span, ir.FunctionType.InCore)
    prog = ir.Program([func], "test_program", span)

    after = passes.lower_composite_ops()(prog)
    op_names = set(_collect_op_names(after))

    assert "tile.cos" not in op_names
    assert _DECOMP_PRIMITIVES & op_names, "lowering produced no primitive ops"


# ============================================================================
# pld.tensor.allreduce lowering
#
# The allreduce rule is the first composite-op rule that uses LoweringBuilder's
# structured control-flow primitives (EmitFor / EmitForReduce / EmitIf /
# EmitIfExpr). These tests pin the invariants of the lowering — primitive op
# set, presence of For / If structure, in-place rebind semantics, and
# idempotency — without hand-mirroring every temp name.
# ============================================================================

_ALLREDUCE_SIZE = 16
_ALLREDUCE_NRANKS = 2
_ALLREDUCE_FP32_CHUNK = 4096
_ALLREDUCE_REDUCE_CASES = [
    (pld.ReduceOp.Sum, ir.get_op("tile.add").name),
    (pld.ReduceOp.Max, ir.get_op("tile.maximum").name),
    (pld.ReduceOp.Min, ir.get_op("tile.minimum").name),
    (pld.ReduceOp.Prod, ir.get_op("tile.mul").name),
]

# Ops the chunked mesh decomposition must emit.
_ALLREDUCE_REQUIRED_OPS = {
    ir.get_op("pld.system.get_comm_ctx").name,
    ir.get_op("pld.system.nranks").name,
    ir.get_op("pld.system.rank").name,
    ir.get_op("pld.system.notify").name,  # Ready and per-chunk read-complete barriers
    ir.get_op("pld.system.wait").name,  # Ready and per-chunk read-complete barriers
    ir.get_op("pld.tile.remote_load").name,  # Peer chunk load
    ir.get_op("tile.fillpad_inplace").name,  # Zero ragged padding before accumulation
    ir.get_op("tile.add").name,  # Accumulate peer chunks
    ir.get_op("tile.load").name,  # Self chunk load + user-side load
    ir.get_op("tile.set_validshape").name,  # Narrow the final ragged chunk
    ir.get_op("tile.store").name,  # Per-chunk result + user-side store
}


class _StmtKindCollector(ir.IRVisitor):
    """Walk IR and tally the kinds of every Stmt encountered."""

    def __init__(self) -> None:
        super().__init__()
        self.for_count = 0
        self.if_count = 0

    def visit_for_stmt(self, op: ir.ForStmt) -> None:
        self.for_count += 1
        self._walk_stmt(op.body.stmts)

    def visit_if_stmt(self, op: ir.IfStmt) -> None:
        self.if_count += 1
        self._walk_stmt(op.then_body.stmts)
        if op.has_else():
            self._walk_stmt(op.else_body.stmts)

    def _walk_stmt(self, stmt: ir.Stmt) -> None:
        # The nanobind trampoline's base implementation does not redispatch
        # nested statement callbacks to Python overrides.
        if isinstance(stmt, ir.SeqStmts):
            for child in stmt.stmts:
                self._walk_stmt(child)
        elif isinstance(stmt, ir.ForStmt):
            self.visit_for_stmt(stmt)
        elif isinstance(stmt, ir.IfStmt):
            self.visit_if_stmt(stmt)


def _build_allreduce_before(
    size: int = _ALLREDUCE_SIZE,
    reduce_op: pld.ReduceOp = pld.ReduceOp.Sum,
):
    """Build a minimal Before program that calls ``pld.tensor.allreduce``."""
    SIZE = size
    nr = _ALLREDUCE_NRANKS
    REDUCE_OP = reduce_op

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            inp: pl.Tensor[[1, SIZE], pl.FP32],
            out: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
            data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pl.Tensor[[1, SIZE], pl.FP32]:
            local = pl.load(inp, [0, 0], [1, SIZE])
            data = pl.store(local, [0, 0], data)
            data = pld.tensor.allreduce(data, signal, op=REDUCE_OP)
            acc = pl.load(data, [0, 0], [1, SIZE])
            return pl.store(acc, [0, 0], out)

    return Before


def test_allreduce_is_decomposed_to_primitives():
    """The composite call is replaced by its chunked mesh decomposition."""
    Before = _build_allreduce_before()
    After = passes.lower_composite_ops()(Before)
    op_names = set(_collect_op_names(After))

    assert "pld.tensor.allreduce" not in op_names, (
        "lower_composite_ops must remove the composite allreduce call entirely"
    )
    missing = _ALLREDUCE_REQUIRED_OPS - op_names
    assert not missing, f"lowered IR missing expected ops: {missing}"


def test_allreduce_in_host_orchestrator_is_left_for_host_collective_lowering():
    """Host-level allreduce is lowered by LowerHostTensorCollectives, not here."""
    SIZE = _ALLREDUCE_SIZE

    @pl.program
    class HostAllreduce:
        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(
            self,
            data: pld.DistributedTensor[[1, SIZE], pl.FP32],
            signal: pld.DistributedTensor[[2, 1], pl.INT32],
        ):
            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            return 0

    After = passes.lower_composite_ops()(HostAllreduce)
    op_names = set(_collect_op_names(After))

    assert "pld.tensor.allreduce" in op_names
    assert "pld.system.notify" not in op_names
    assert "pld.tile.remote_load" not in op_names


def test_new_host_collectives_in_host_orchestrator_are_left_for_host_collective_lowering():
    """HOST collectives are skipped by LowerCompositeOps (left for host lower)."""
    SIZE = 64
    NR = 2

    @pl.program
    class HostCollectives:
        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(
            self,
            ag_stage: pld.DistributedTensor[[1, SIZE], pl.FP32],
            stage: pld.DistributedTensor[[NR, SIZE], pl.FP32],
            data: pld.DistributedTensor[[NR, SIZE], pl.FP32],
            signal: pld.DistributedTensor[[NR, 1], pl.INT32],
        ):
            pld.tensor.barrier(signal)
            data = pld.tensor.broadcast(data, signal, root=0)
            data = pld.tensor.allgather(ag_stage, data, signal)
            data = pld.tensor.all_to_all(stage, data, signal)
            data = pld.tensor.reduce_scatter(data, signal)
            return 0

    After = passes.lower_composite_ops()(HostCollectives)
    op_names = set(_collect_op_names(After))

    for op_name in (
        "pld.tensor.barrier",
        "pld.tensor.broadcast",
        "pld.tensor.allgather",
        "pld.tensor.all_to_all",
        "pld.tensor.reduce_scatter",
    ):
        assert op_name in op_names, f"HOST collective {op_name!r} should survive LowerCompositeOps"
    assert "pld.system.notify" not in op_names


class _StmtProbe(ir.IRVisitor):
    """Collect loop bounds, assignments, and evaluated expressions in order."""

    def __init__(self) -> None:
        super().__init__()
        self.for_stops: list[ir.Expr] = []
        self.assign_values: list[ir.Expr] = []
        self.assignments: list[ir.AssignStmt] = []
        self.values: list[ir.Expr] = []

    def visit_for_stmt(self, op: ir.ForStmt) -> None:
        self.for_stops.append(op.stop)
        self._walk_stmt(op.body.stmts)

    def visit_if_stmt(self, op: ir.IfStmt) -> None:
        self._walk_stmt(op.then_body.stmts)
        if op.has_else():
            self._walk_stmt(op.else_body.stmts)

    def visit_assign_stmt(self, op: ir.AssignStmt) -> None:
        self.assign_values.append(op.value)
        self.assignments.append(op)
        self.values.append(op.value)

    def visit_eval_stmt(self, op: ir.EvalStmt) -> None:
        self.values.append(op.expr)

    def _walk_stmt(self, stmt: ir.Stmt) -> None:
        # The nanobind trampoline does not redispatch nested statement
        # callbacks to Python overrides (see _StmtKindCollector).
        if isinstance(stmt, ir.SeqStmts):
            for child in stmt.stmts:
                self._walk_stmt(child)
        elif isinstance(stmt, ir.ForStmt):
            self.visit_for_stmt(stmt)
        elif isinstance(stmt, ir.IfStmt):
            self.visit_if_stmt(stmt)
        elif isinstance(stmt, ir.AssignStmt):
            self.visit_assign_stmt(stmt)
        elif isinstance(stmt, ir.EvalStmt):
            self.visit_eval_stmt(stmt)


def _probe_stmts(prog) -> _StmtProbe:
    probe = _StmtProbe()
    probe.visit_program(prog)
    return probe


_AAV_SIZE = 16
_AAV_NRANKS = 2
_AAV_MAX_RECV = 2
_AAV_TOTAL = _AAV_NRANKS * _AAV_MAX_RECV


def _build_all_to_all_v_before(size: int = _AAV_SIZE):
    """InCore program calling ``pld.tensor.all_to_all_v`` with runtime counts."""
    SIZE = size
    nr = _AAV_NRANKS
    total = _AAV_TOTAL

    @pl.program
    class AllToAllV:
        @pl.function(type=pl.FunctionType.InCore)
        def exchange_step(
            self,
            inp: pl.Tensor[[total, SIZE], pl.FP32],
            counts: pl.Tensor[[nr, 1], pl.INT32],
            out: pl.Out[pl.Tensor[[total, SIZE], pl.FP32]],
            data: pl.InOut[pld.DistributedTensor[[total, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
            recv_counts: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pl.Tensor[[total, SIZE], pl.FP32]:
            result = pld.tensor.all_to_all_v(inp, data, signal, counts, recv_counts)
            row = pl.load(result, [0, 0], [1, SIZE])
            return pl.store(row, [0, 0], out)

    return AllToAllV


def _min_clamps(values: list) -> list:
    """``ir.Min`` nodes among ``values``, looking through an enclosing ``ir.Max``.

    The send-count clamp is two-sided — ``max(min(count, MAX_RECV), 0)`` — so the
    Min bounding against capacity is nested inside the Max flooring at zero, and
    is not the top-level value of the AssignStmt.
    """
    found = []
    for value in values:
        if isinstance(value, ir.Min):
            found.append(value)
        elif isinstance(value, ir.Max):
            found.extend(o for o in (value.left, value.right) if isinstance(o, ir.Min))
    return found


def test_all_to_all_v_push_loop_is_bounded_by_runtime_send_counts():
    """The push loop is bounded by ``send_counts[dest]`` read at runtime, not by
    the compile-time MAX_RECV capacity — a capacity-bounded loop would transfer
    padding rows the destination never asked for."""
    After = passes.lower_composite_ops()(_build_all_to_all_v_before())
    op_names = set(_collect_op_names(After))

    assert "pld.tensor.all_to_all_v" not in op_names, "composite op must be fully lowered"
    assert "tensor.read" in op_names, "send_counts must be read at runtime to bound the push loop"
    assert "pld.tile.put" in op_names, "rows are pushed to peers via TPUT"
    assert "pld.system.notify" in op_names
    assert "pld.system.wait" in op_names

    probe = _probe_stmts(After)

    # No loop may be bounded by the MAX_RECV capacity constant: the row loop's
    # bound is the (clamped) runtime count.
    const_stops = [s.value for s in probe.for_stops if isinstance(s, ir.ConstInt)]
    assert _AAV_MAX_RECV not in const_stops, (
        f"a loop is still bounded by the MAX_RECV capacity ({_AAV_MAX_RECV}); "
        f"constant loop bounds found: {const_stops}"
    )

    # The runtime count is clamped against the capacity, so a count larger than
    # MAX_RECV cannot push into the next destination's slice of the peer window.
    clamps = _min_clamps(probe.assign_values)
    assert clamps, "the runtime send count must be clamped (min) against the MAX_RECV capacity"
    clamp_operands = [
        operand.value
        for clamp in clamps
        for operand in (clamp.left, clamp.right)
        if isinstance(operand, ir.ConstInt)
    ]
    assert _AAV_MAX_RECV in clamp_operands, (
        f"the clamp must bound the count by MAX_RECV ({_AAV_MAX_RECV}); "
        f"constant clamp operands found: {clamp_operands}"
    )


class _GuardProbe(ir.IRVisitor):
    """Record calls and their enclosing conditions and destination loops."""

    def __init__(self) -> None:
        super().__init__()
        self.guarded: list[str] = []
        self.unguarded: list[str] = []
        self.guarded_calls: list[ir.Call] = []
        self.unguarded_calls: list[ir.Call] = []
        self.call_guards: dict[int, tuple[ir.Expr, ...]] = {}
        self.call_loops: dict[int, tuple[ir.ForStmt, ...]] = {}
        self._guards: list[ir.Expr] = []
        self._loops: list[ir.ForStmt] = []

    def visit_for_stmt(self, op: ir.ForStmt) -> None:
        self._loops.append(op)
        self._walk_stmt(op.body.stmts)
        self._loops.pop()

    def visit_if_stmt(self, op: ir.IfStmt) -> None:
        self._guards.append(op.condition)
        self._walk_stmt(op.then_body.stmts)
        if op.has_else():
            self._walk_stmt(op.else_body.stmts)
        self._guards.pop()

    def visit_assign_stmt(self, op: ir.AssignStmt) -> None:
        value = op.value
        if isinstance(value, ir.Call):
            bucket = self.guarded if self._guards else self.unguarded
            bucket.append(value.op.name)
            self.call_guards[id(value)] = tuple(self._guards)
            self.call_loops[id(value)] = tuple(self._loops)
            if self._guards:
                self.guarded_calls.append(value)
            else:
                self.unguarded_calls.append(value)

    def _walk_stmt(self, stmt: ir.Stmt) -> None:
        # Same trampoline caveat as _StmtProbe: nested statement callbacks are
        # not redispatched to Python overrides, so recurse explicitly.
        if isinstance(stmt, ir.SeqStmts):
            for child in stmt.stmts:
                self._walk_stmt(child)
        elif isinstance(stmt, ir.ForStmt):
            self.visit_for_stmt(stmt)
        elif isinstance(stmt, ir.IfStmt):
            self.visit_if_stmt(stmt)
        elif isinstance(stmt, ir.AssignStmt):
            self.visit_assign_stmt(stmt)


def _collect_tile_puts(prog) -> list:
    """Every ``pld.tile.put`` call in the lowered program, guarded or not."""
    put_op = ir.get_op("pld.tile.put").name
    return [
        value
        for value in _probe_stmts(prog).assign_values
        if isinstance(value, ir.Call) and value.op.name == put_op
    ]


def test_all_to_all_v_transfer_shape_is_the_runtime_row_count():
    """The TPUT transfer extent is the runtime row count, not MAX_RECV.

    Regression lock. The transfer shape used to be the compile-time
    ``[MAX_RECV, SIZE]``, so every peer got the full capacity block and the
    padding rows crossed the interconnect regardless of how few rows were
    actually being sent.

    Nothing else in the suite pins this down: the shape can silently revert to a
    constant and every other test still passes, because correctness is
    unaffected (the receiver uses ``recv_counts`` either way). Only the bytes on
    the wire change, which no functional test observes.
    """
    After = passes.lower_composite_ops()(_build_all_to_all_v_before())
    puts = _collect_tile_puts(After)
    assert puts, "expected a pld.tile.put per destination"

    for put in puts:
        transfer_shape = put.args[6]
        assert isinstance(transfer_shape, ir.MakeTuple), "transfer shape must be a shape tuple"
        rows, cols = transfer_shape.elements[0], transfer_shape.elements[1]
        assert not isinstance(rows, ir.ConstInt), (
            "transfer rows regressed to the compile-time constant "
            f"{rows.value}; the full MAX_RECV capacity would cross the wire again"
        )
        assert isinstance(cols, ir.ConstInt) and cols.value == _AAV_SIZE, (
            f"transfer cols must stay the static row width ({_AAV_SIZE})"
        )


def test_all_to_all_v_row_count_is_clamped_below_by_zero():
    """``rows`` is clamped on both sides, not just against MAX_RECV.

    The lower clamp only became load-bearing once ``rows`` started sizing the
    transfer. Before that a negative ``send_counts`` merely produced a negative
    TNOTIFY payload; now it would be a negative transfer extent.
    """
    After = passes.lower_composite_ops()(_build_all_to_all_v_before())
    probe = _probe_stmts(After)

    floors = [v for v in probe.assign_values if isinstance(v, ir.Max)]
    assert floors, "the runtime send count must be clamped below by 0 (max)"
    floor_operands = [
        operand.value
        for floor in floors
        for operand in (floor.left, floor.right)
        if isinstance(operand, ir.ConstInt)
    ]
    assert 0 in floor_operands, (
        f"the lower clamp must floor the count at 0; constant operands found: {floor_operands}"
    )


def test_all_to_all_v_zero_rows_skip_count_publication_and_payload():
    """Receiver reset preserves zero when the sender skips an empty transfer."""
    After = passes.lower_composite_ops()(_build_all_to_all_v_before())
    probe = _GuardProbe()
    probe.visit_program(After)

    put_op = ir.get_op("pld.tile.put").name
    notify_op = ir.get_op("pld.system.notify").name

    assert put_op in probe.guarded, "the pld.tile.put must sit inside the rows > 0 guard"
    count_notifies = [
        call
        for call in probe.unguarded_calls
        if call.op.name == notify_op
        and isinstance(call.args[0], ir.Var)
        and call.args[0].name_hint == "recv_counts"
    ]
    assert len(count_notifies) == 1, "receiver reset must execute even for an empty transfer"
    publications = [
        call
        for call in probe.guarded_calls
        if call.op.name == notify_op
        and isinstance(call.args[0], ir.Var)
        and call.args[0].name_hint == "recv_counts"
    ]
    assert len(publications) == 1, "count publication must be guarded together with the payload"
    put = next(call for call in probe.guarded_calls if call.op.name == put_op)
    guards = probe.call_guards[id(publications[0])]
    assert len(guards) == 1 and isinstance(guards[0], ir.Gt)
    assert isinstance(guards[0].right, ir.ConstInt) and guards[0].right.value == 0
    shape = put.args[6]
    assert isinstance(shape, ir.MakeTuple)
    ir.assert_structural_equal(guards[0].left, shape.elements[0])
    assert probe.call_guards[id(put)] == guards, "the same rows > 0 guard must cover both operations"
    assert all(call.kwargs["op"] == int(pld.NotifyOp.AtomicAdd) for call in (*count_notifies, *publications))


def test_all_to_all_v_resets_counts_before_atomic_publication():
    """Announce every reset before waiting only for the current destination."""
    After = passes.lower_composite_ops()(_build_all_to_all_v_before())
    probe = _probe_stmts(After)
    calls = [value for value in probe.values if isinstance(value, ir.Call)]
    notify_op = ir.get_op("pld.system.notify").name
    wait_op = ir.get_op("pld.system.wait").name
    read_op = ir.get_op("tensor.read").name
    count_updates = [
        call
        for call in calls
        if call.op.name == notify_op
        and isinstance(call.args[0], ir.Var)
        and call.args[0].name_hint == "recv_counts"
    ]
    assert len(count_updates) == 2
    reset, publish = count_updates

    def definition(expr: ir.Expr) -> ir.Expr:
        while isinstance(expr, ir.Var):
            value = next((stmt.value for stmt in probe.assignments if stmt.var is expr), None)
            if value is None:
                break
            expr = value
        return expr

    # Negating INT32_MIN in INT32 would overflow before the atomic delta is
    # formed. The reset must widen the old value before negation, then narrow.
    delta = definition(reset.args[3])
    assert isinstance(delta, ir.Cast)
    assert isinstance(delta.type, ir.ScalarType) and delta.type.dtype == DataType.INT32
    negated = definition(delta.operand)
    assert isinstance(negated, ir.Neg)
    assert isinstance(negated.type, ir.ScalarType) and negated.type.dtype == DataType.INT64
    widened = definition(negated.operand)
    assert isinstance(widened, ir.Cast)
    assert isinstance(widened.type, ir.ScalarType) and widened.type.dtype == DataType.INT64
    old_count = definition(widened.operand)
    assert isinstance(old_count, ir.Call) and old_count.op.name == read_op
    assert old_count.args[0] is reset.args[0]
    ir.assert_structural_equal(old_count.args[1], reset.args[2])
    rank = definition(reset.args[1])
    assert isinstance(rank, ir.Call) and rank.op.name == ir.get_op("pld.system.rank").name

    invalidations = [call for call in calls if call.op.name == ir.get_op("system.cacheinvalid").name]
    assert len(invalidations) == 1 and not invalidations[0].args, "invalidate all cached GM reads"
    waits = [call for call in calls if call.op.name == wait_op]
    assert _static_wait_expectations(After) == [1, 2]
    put = next(call for call in calls if call.op.name == ir.get_op("pld.tile.put").name)
    ready = next(
        call
        for call in calls
        if call.op.name == notify_op
        and isinstance(call.args[0], ir.Var)
        and call.args[0].name_hint == "signal"
    )
    guards = _GuardProbe()
    guards.visit_program(After)
    destination_loop = guards.call_loops[id(publish)][-1]
    assert guards.call_loops[id(waits[0])][-1] is destination_loop
    assert guards.call_loops[id(ready)][-1] is not destination_loop, (
        "all peers must be notified before entering the destination wait/send loop"
    )
    ready_offsets = waits[0].args[1]
    assert isinstance(ready_offsets, ir.MakeTuple)
    assert ready_offsets.elements[0] is publish.args[1], (
        "readiness must be checked for the destination being written"
    )
    positions = {id(call): i for i, call in enumerate(calls)}
    assert (
        positions[id(invalidations[0])]
        < positions[id(old_count)]
        < positions[id(reset)]
        < positions[id(ready)]
        < positions[id(waits[0])]
        < positions[id(publish)]
        < positions[id(put)]
        < positions[id(waits[1])]
    )
    assert all(call.kwargs["op"] == int(pld.NotifyOp.AtomicAdd) for call in count_updates)
    assert ir.get_op("tensor.write").name not in {call.op.name for call in calls}
    epilogue = [call for call in calls if call.op.name == notify_op][-1]
    assert epilogue.kwargs["op"] == int(pld.NotifyOp.AtomicAdd)
    assert isinstance(epilogue.args[3], ir.ConstInt) and epilogue.args[3].value == -2


def test_all_to_all_v_waits_preserve_acquires_and_put_release():
    """Readiness and completion waits retain the standard acquire behavior."""
    lowered = passes.lower_composite_ops()(_build_all_to_all_v_before())

    reparsed = pl.parse_program(ir.python_print(lowered))
    ir.assert_structural_equal(lowered, reparsed)

    fenced = passes.insert_comm_fence()(reparsed)
    calls = [value for value in _probe_stmts(fenced).values if isinstance(value, ir.Call)]
    invalidations = [
        call for call in calls if call.op.name == ir.get_op("system.cacheinvalid").name and not call.args
    ]
    assert len(invalidations) == 3, "entry reset, readiness wait, and completion wait must invalidate GM"
    put_position = next(i for i, call in enumerate(calls) if call.op.name == ir.get_op("pld.tile.put").name)
    assert calls[put_position + 1].op.name == ir.get_op("system.fence").name, (
        "outgoing payload must retain its release fence"
    )
    ready_wait, final_wait = _collect_barrier_calls(fenced).waits
    positions = {id(call): i for i, call in enumerate(calls)}
    assert calls[positions[id(ready_wait)] + 1] is invalidations[1]
    assert (
        positions[id(invalidations[0])]
        < positions[id(ready_wait)]
        < positions[id(invalidations[1])]
        < put_position
        < positions[id(final_wait)]
        < positions[id(invalidations[2])]
    )


def test_all_to_all_v_in_host_orchestrator_is_left_for_host_collective_lowering():
    """Host-level all_to_all_v is lowered by LowerHostTensorCollectives (via its
    builtin.tensor.all_to_all_v rule), not here — LowerCompositeOps must defer
    it unchanged rather than reject it."""
    SIZE = _AAV_SIZE
    nr = _AAV_NRANKS
    total = _AAV_TOTAL

    @pl.program
    class HostAllToAllV:
        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(
            self,
            inp: pl.Tensor[[total, SIZE], pl.FP32],
            counts: pl.Tensor[[nr, 1], pl.INT32],
            data: pld.DistributedTensor[[total, SIZE], pl.FP32],
            signal: pld.DistributedTensor[[nr, 1], pl.INT32],
            recv_counts: pld.DistributedTensor[[nr, 1], pl.INT32],
        ):
            data = pld.tensor.all_to_all_v(inp, data, signal, counts, recv_counts)  # type: ignore[arg-type]
            return 0

    After = passes.lower_composite_ops()(HostAllToAllV)
    op_names = set(_collect_op_names(After))

    assert "pld.tensor.all_to_all_v" in op_names
    assert "pld.system.notify" not in op_names
    assert "pld.tile.put" not in op_names


def test_all_to_all_v_in_chip_orchestrator_is_left_for_l2_collective_lowering():
    """A CHIP orchestration body is the managed L2 rail's, not this one's.

    Expanding the composite there would emit tensor-level put/notify/wait into
    an orchestration body, which is not a legal place for them;
    LowerL2TensorCollectives turns the call into one local AIV task instead.
    """
    SIZE = _AAV_SIZE
    nr = _AAV_NRANKS
    total = _AAV_TOTAL

    @pl.program
    class ChipAllToAllV:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_pipeline(
            self,
            inp: pl.InOut[pld.DistributedTensor[[total, SIZE], pl.FP32]],
            counts: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
            data: pl.InOut[pld.DistributedTensor[[total, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
            recv_counts: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[total, SIZE], pl.FP32]:
            return pld.tensor.all_to_all_v(inp, data, signal, counts, recv_counts)

    After = passes.lower_composite_ops()(ChipAllToAllV)
    op_names = set(_collect_op_names(After))

    assert "pld.tensor.all_to_all_v" in op_names
    assert "pld.system.notify" not in op_names
    assert "pld.tile.put" not in op_names


def test_incore_all_to_all_v_rejects_multi_core_request():
    """The composite rail runs inside one kernel, so it is single-core.

    A multi-AIV request must name the rail that can honour it rather than
    silently lowering to a single-block exchange.
    """
    SIZE = _AAV_SIZE
    nr = _AAV_NRANKS
    total = _AAV_TOTAL

    @pl.program
    class MultiCoreInCore:
        @pl.function(type=pl.FunctionType.InCore)
        def exchange_step(
            self,
            inp: pl.Tensor[[total, SIZE], pl.FP32],
            counts: pl.Tensor[[nr, 1], pl.INT32],
            out: pl.Out[pl.Tensor[[total, SIZE], pl.FP32]],
            data: pl.InOut[pld.DistributedTensor[[total, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
            recv_counts: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pl.Tensor[[total, SIZE], pl.FP32]:
            result = pld.tensor.all_to_all_v(inp, data, signal, counts, recv_counts, core_num=4)
            row = pl.load(result, [0, 0], [1, SIZE])
            return pl.store(row, [0, 0], out)

    with pytest.raises(ValueError, match="requires a compile-time core_num=1"):
        passes.lower_composite_ops()(MultiCoreInCore)


def test_allreduce_without_signal_is_rejected_outside_host_orchestrator():
    SIZE = _ALLREDUCE_SIZE

    @pl.program
    class MissingSignal:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            inp: pl.Tensor[[1, SIZE], pl.FP32],
            out: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
            data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
        ) -> pl.Tensor[[1, SIZE], pl.FP32]:
            local = pl.load(inp, [0, 0], [1, SIZE])
            data = pl.store(local, [0, 0], data)
            data = pld.tensor.allreduce(data, op=pld.ReduceOp.Sum)
            acc = pl.load(data, [0, 0], [1, SIZE])
            return pl.store(acc, [0, 0], out)

    with pytest.raises(ValueError, match="requires an explicit signal outside host orchestrator"):
        passes.lower_composite_ops()(MissingSignal)


def test_allreduce_eval_stmt_without_signal_is_rejected_outside_host_orchestrator():
    SIZE = _ALLREDUCE_SIZE

    @pl.program
    class MissingSignalEval:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
        ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
            pld.tensor.allreduce(data, op=pld.ReduceOp.Sum)
            return data

    with pytest.raises(ValueError, match="requires an explicit signal outside host orchestrator"):
        passes.lower_composite_ops()(MissingSignalEval)


def test_allreduce_eval_stmt_with_signal_is_decomposed():
    SIZE = _ALLREDUCE_SIZE
    nr = _ALLREDUCE_NRANKS

    @pl.program
    class EvalAllreduce:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
            pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            return data

    After = passes.lower_composite_ops()(EvalAllreduce)
    op_names = set(_collect_op_names(After))

    assert ir.get_op("pld.tensor.allreduce").name not in op_names
    missing = _ALLREDUCE_REQUIRED_OPS - op_names
    assert not missing, f"lowered IR missing expected ops: {missing}"


def test_incore_allreduce_rejects_local_multicore_request():
    SIZE = _ALLREDUCE_SIZE
    nr = _ALLREDUCE_NRANKS

    @pl.program
    class MultiCoreAllreduce:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 4], pl.INT32]],
        ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
            data = pld.tensor.allreduce(data, signal, core_num=4)
            return data

    with pytest.raises(ValueError, match="supported only in a HOST orchestrator"):
        passes.lower_composite_ops()(MultiCoreAllreduce)


def test_allreduce_in_for_loop_now_succeeds():
    """A dynamic trip count used to have no compile-time generation to wait for,
    so this was rejected. The self-clearing epilogue (each call restarts at
    all-zero) removes that restriction — see ``lower_composite_ops_pass.cpp``'s
    deleted ``CheckCollectiveLoopUse``.
    """
    SIZE = _ALLREDUCE_SIZE
    nr = _ALLREDUCE_NRANKS

    @pl.program
    class LoopAllreduce:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
            for _ in pl.range(2):
                data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            return data

    After = passes.lower_composite_ops()(LoopAllreduce)
    assert _static_wait_expectations(After) == [1]


def test_allreduce_in_while_loop_now_succeeds():
    SIZE = _ALLREDUCE_SIZE
    nr = _ALLREDUCE_NRANKS

    @pl.program
    class LoopAllreduce:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
            while True:
                data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            return data

    After = passes.lower_composite_ops()(LoopAllreduce)
    assert _static_wait_expectations(After) == [1]


def test_all_to_all_v_in_for_loop_now_succeeds():
    """The self-clearing epilogue (each call restarts at all-zero) removes the
    old loop restriction for all collectives.  all_to_all_v lowers through
    the same barrier path as the other six — see the deleted
    ``CheckCollectiveLoopUse`` in ``lower_composite_ops_pass.cpp``.
    """
    SIZE = _AAV_SIZE
    nr = _AAV_NRANKS
    total = _AAV_TOTAL

    @pl.program
    class LoopAllToAllV:
        @pl.function(type=pl.FunctionType.InCore)
        def exchange_step(
            self,
            inp: pl.Tensor[[total, SIZE], pl.FP32],
            counts: pl.Tensor[[nr, 1], pl.INT32],
            data: pl.InOut[pld.DistributedTensor[[total, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
            recv_counts: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[total, SIZE], pl.FP32]:
            for _ in pl.range(2):
                data = pld.tensor.all_to_all_v(inp, data, signal, counts, recv_counts)
            return data

    passes.lower_composite_ops()(LoopAllToAllV)


def test_all_to_all_v_in_while_loop_now_succeeds():
    """Same as above — while loops are legal under the self-clearing protocol."""
    SIZE = _AAV_SIZE
    nr = _AAV_NRANKS
    total = _AAV_TOTAL

    @pl.program
    class LoopAllToAllV:
        @pl.function(type=pl.FunctionType.InCore)
        def exchange_step(
            self,
            inp: pl.Tensor[[total, SIZE], pl.FP32],
            counts: pl.Tensor[[nr, 1], pl.INT32],
            data: pl.InOut[pld.DistributedTensor[[total, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
            recv_counts: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[total, SIZE], pl.FP32]:
            while True:
                data = pld.tensor.all_to_all_v(inp, data, signal, counts, recv_counts)
            return data

    passes.lower_composite_ops()(LoopAllToAllV)


def test_allreduce_emits_for_and_if_control_flow():
    """The chunked recipe emits six ForStmts and five IfStmts:

    * Phase 2a (notify all peers) — for + if
    * Phase 2b (wait on all peers) — for + if
    * Phase 3 chunk traversal — one for loop
    * Phase 3 peer reduction — for + if
    * Per-chunk Phase 3.5 re-notify — for + if
    * Per-chunk Phase 3.5 re-wait — for + if

    Phase 3.5 is a second cross-rank barrier inserted between Phase 3
    (read peers via ``pld.tile.remote_load``) and Phase 4 (write reduced
    value back into ``target``). Without it, a fast rank could overwrite
    its slot while slower ranks are still reading the staged Phase-1 data
    — a write-after-read race that manifests as off-by-N*peer drift on
    slower ranks at P>=4.

    This pins the structured control-flow shape so a refactor that
    collapses or drops any of the loops surfaces here."""
    Before = _build_allreduce_before()
    After = passes.lower_composite_ops()(Before)
    collector = _StmtKindCollector()
    collector.visit_program(After)

    assert collector.for_count == 7, (
        f"expected 7 ForStmts (notify,wait,chunk,reduce,renotify,rewait,epilogue), got {collector.for_count}"
    )
    assert collector.if_count == 6, f"expected 6 peer-filter IfStmts, got {collector.if_count}"


def test_allreduce_flattens_target_to_2d_view_for_mesh_lowering():
    """Fully-valid mesh allreduce treats packed ND storage as one linear stream."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[pld.DistributedTensor[[2, 3, 4], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[2, 3, 4], pl.FP32]:
            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            return data

    After = passes.lower_composite_ops()(Before)
    op_names = _collect_op_names(After)
    assert "pld.tensor.allreduce" not in op_names
    assert "tensor.view" in op_names

    func = After.get_function("reduce_step")
    assert func is not None
    body = func.body
    assert isinstance(body, ir.SeqStmts)
    view_stmt = next(
        stmt
        for stmt in body.stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == ir.get_op("tensor.view").name
    )
    view_type = view_stmt.var.type
    assert isinstance(view_type, ir.DistributedTensorType)
    assert view_type.shape == [1, 24]


def test_allreduce_mesh_lowering_preserves_partial_valid_shape():
    """Mesh allreduce operates only on the target's representable valid rectangle."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[
                pld.DistributedTensor[
                    [2, 3, 4],
                    pl.FP32,
                    pl.TensorView(valid_shape=[1, 3, 2], stride=[], layout=pl.TensorLayout.ND),
                ]
            ],
            signal: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        ) -> pld.DistributedTensor[
            [2, 3, 4],
            pl.FP32,
            pl.TensorView(valid_shape=[1, 3, 2], stride=[], layout=pl.TensorLayout.ND),
        ]:
            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            return data

    After = passes.lower_composite_ops()(Before)
    func = After.get_function("reduce_step")
    assert func is not None
    assert isinstance(func.body, ir.SeqStmts)

    view_stmt = next(
        stmt
        for stmt in func.body.stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == ir.get_op("tensor.view").name
    )
    view_type = view_stmt.var.type
    assert isinstance(view_stmt.value, ir.Call)
    assert len(view_stmt.value.args) == 3
    assert isinstance(view_type, ir.DistributedTensorType)
    assert view_type.shape == [6, 4]
    assert view_type.tensor_view is not None
    assert view_type.tensor_view.valid_shape == [3, 2]

    class CallCollector(ir.IRVisitor):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[ir.Call] = []

        def visit_call(self, op: ir.Call) -> None:
            self.calls.append(op)
            super().visit_call(op)

    collector = CallCollector()
    collector.visit_program(After)
    load = next(call for call in collector.calls if call.op.name == _OP_TILE_LOAD)
    remote_load = next(call for call in collector.calls if call.op.name == _OP_PLD_TILE_REMOTE_LOAD)
    load_shape = load.args[2]
    load_valid_shape = load.args[3]
    remote_shape = remote_load.args[3]
    assert isinstance(load_shape, ir.MakeTuple)
    assert isinstance(load_valid_shape, ir.MakeTuple)
    assert isinstance(remote_shape, ir.MakeTuple)
    assert load_shape.elements == [3, 2]
    assert load_valid_shape.elements == [3, 2]
    assert remote_shape.elements == [3, 2]


@pytest.mark.parametrize("size", [1, 3, 17, 4096, 4097, 65537])
def test_allreduce_mesh_chunks_non_aligned_and_larger_than_ub(size):
    """Chunk bounds, widths, and offsets cover every logical element exactly."""
    Before = _build_allreduce_before(size)
    After = passes.lower_composite_ops()(Before)
    aligned_chunk = min(_ALLREDUCE_FP32_CHUNK, ((size + 7) // 8) * 8)
    expected_step = aligned_chunk
    expected_rows = 1
    expected_cols = aligned_chunk
    assert expected_rows * expected_cols * 4 % 32 == 0

    class CallCollector(ir.IRVisitor):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[ir.Call] = []

        def visit_call(self, op: ir.Call) -> None:
            self.calls.append(op)
            super().visit_call(op)

    collector = CallCollector()
    collector.visit_program(After)
    lowered_load = next(
        call
        for call in collector.calls
        if call.op.name == ir.get_op("tile.load").name
        and isinstance(call.args[0].type, ir.DistributedTensorType)
        and isinstance(call.args[2], ir.MakeTuple)
        and isinstance(call.args[2].elements[0], ir.ConstInt)
        and call.args[2].elements[0].value == expected_rows
        and isinstance(call.args[2].elements[1], ir.ConstInt)
        and call.args[2].elements[1].value == expected_cols
        and isinstance(call.args[3], ir.MakeTuple)
        and isinstance(call.args[3].elements[1], ir.Min)
    )
    remote_load = next(
        call for call in collector.calls if call.op.name == ir.get_op("pld.tile.remote_load").name
    )

    loops: list[ir.ForStmt] = []

    def collect_loops(stmt: ir.Stmt) -> None:
        if isinstance(stmt, ir.SeqStmts):
            for child in stmt.stmts:
                collect_loops(child)
        elif isinstance(stmt, ir.ForStmt):
            loops.append(stmt)
            collect_loops(stmt.body.stmts)
        elif isinstance(stmt, ir.IfStmt):
            collect_loops(stmt.then_body.stmts)
            if stmt.has_else():
                collect_loops(stmt.else_body.stmts)

    func = After.get_function("reduce_step")
    assert func is not None
    collect_loops(func.body)
    chunk_loop = next(
        loop for loop in loops if isinstance(loop.stop, ir.ConstInt) and loop.stop.value == size
    )

    assert len(remote_load.args) == 5
    assert isinstance(chunk_loop.start, ir.ConstInt) and chunk_loop.start.value == 0
    assert isinstance(chunk_loop.step, ir.ConstInt) and chunk_loop.step.value == expected_step
    assert isinstance(lowered_load.args[3], ir.MakeTuple)
    assert isinstance(remote_load.args[4], ir.MakeTuple)
    assert isinstance(lowered_load.args[3].elements[1], ir.Min)
    ir.assert_structural_equal(remote_load.args[4], lowered_load.args[3])
    assert isinstance(lowered_load.args[1], ir.MakeTuple)
    assert isinstance(remote_load.args[2], ir.MakeTuple)
    ir.assert_structural_equal(remote_load.args[2], lowered_load.args[1])
    assert isinstance(lowered_load.args[1].elements[0], ir.ConstInt)
    assert lowered_load.args[1].elements[0].value == 0
    ir.assert_structural_equal(lowered_load.args[1].elements[1], chunk_loop.loop_var)


def test_allreduce_rejects_oversized_partial_valid_shape():
    """A partial rectangle cannot use a single tile larger than the chunk budget."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[
                pld.DistributedTensor[
                    [2, 65537],
                    pl.FP32,
                    pl.TensorView(valid_shape=[1, 65537], stride=[], layout=pl.TensorLayout.ND),
                ]
            ],
            signal: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        ) -> pld.DistributedTensor[
            [2, 65537],
            pl.FP32,
            pl.TensorView(valid_shape=[1, 65537], stride=[], layout=pl.TensorLayout.ND),
        ]:
            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            return data

    with pytest.raises(ValueError, match="partial valid_shape must fit within one 16384-byte mesh chunk"):
        passes.lower_composite_ops()(Before)


def test_allreduce_dynamic_partial_valid_shape_uses_bounded_physical_rectangle(
    default_pass_manager, ascend_backend
):
    """A symbolic valid extent reaches PTO with a bounded physical rectangle."""
    m = pl.dynamic("ALLREDUCE_VALID_M")

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[
                pld.DistributedTensor[
                    [64, 64],
                    pl.FP32,
                    pl.TensorView(valid_shape=[1, m], stride=[], layout=pl.TensorLayout.ND),
                ]
            ],
            shape_anchor: pl.Tensor[[1, m], pl.FP32],
            signal: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        ) -> pld.DistributedTensor[
            [64, 64],
            pl.FP32,
            pl.TensorView(valid_shape=[1, m], stride=[], layout=pl.TensorLayout.ND),
        ]:
            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            return data

    # First pin the LowerCompositeOps contract directly: the source rectangle
    # stays statically bounded while only its valid width remains symbolic.
    After = passes.lower_composite_ops()(Before)

    class CallCollector(ir.IRVisitor):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[ir.Call] = []

        def visit_call(self, op: ir.Call) -> None:
            self.calls.append(op)
            super().visit_call(op)

    collector = CallCollector()
    collector.visit_program(After)
    load = next(
        call
        for call in collector.calls
        if call.op.name == ir.get_op("tile.load").name
        and isinstance(call.args[0].type, ir.DistributedTensorType)
    )
    remote_load = next(
        call for call in collector.calls if call.op.name == ir.get_op("pld.tile.remote_load").name
    )

    assert isinstance(load.args[2], ir.MakeTuple)
    assert load.args[2].elements == [64, 64]
    assert isinstance(load.args[3], ir.MakeTuple)
    assert load.args[3].elements[0] == 1
    assert isinstance(load.args[3].elements[1], ir.Var)
    assert load.args[3].elements[1].name_hint == "ALLREDUCE_VALID_M"
    assert len(remote_load.args) == 5
    ir.assert_structural_equal(remote_load.args[3], load.args[2])
    ir.assert_structural_equal(remote_load.args[4], load.args[3])

    # Also exercise the real default pass pipeline and PTO codegen. The
    # shape_anchor parameter supplies the runtime binding for ``m``.
    from pypto import codegen  # noqa: PLC0415

    optimized = default_pass_manager.run_passes(Before)
    func = optimized.get_function("reduce_step")
    assert func is not None
    single = ir.Program([func], func.name, optimized.span)
    mlir = codegen.PTOCodegen().generate(single)
    assert "pto.tload" in mlir
    remote_partition = next(
        line for line in mlir.splitlines() if "pto.partition_view" in line and "_peer" in line
    )
    assert re.search(r"sizes = \[%c1_index, %[A-Za-z0-9_.$]+\]", remote_partition), remote_partition


def test_allreduce_mesh_lowering_rejects_noncontiguous_partial_valid_shape():
    """A partial box spanning disjoint flattened row ranges cannot use one 2D view."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[
                pld.DistributedTensor[
                    [2, 3, 4],
                    pl.FP32,
                    pl.TensorView(valid_shape=[2, 2, 4], stride=[], layout=pl.TensorLayout.ND),
                ]
            ],
            signal: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        ) -> pld.DistributedTensor[
            [2, 3, 4],
            pl.FP32,
            pl.TensorView(valid_shape=[2, 2, 4], stride=[], layout=pl.TensorLayout.ND),
        ]:
            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            return data

    with pytest.raises(ValueError, match="valid_shape cannot be represented by a single 2D view"):
        passes.lower_composite_ops()(Before)


def test_allreduce_mesh_lowering_rejects_strided_target_collapse():
    """Flattening must not replace a legal strided-family view with packed storage."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[
                pld.DistributedTensor[
                    [2, 3, 4],
                    pl.FP32,
                    pl.TensorView(stride=[100, 10, 1], layout=pl.TensorLayout.ND),
                ]
            ],
            signal: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        ) -> pld.DistributedTensor[
            [2, 3, 4],
            pl.FP32,
            pl.TensorView(stride=[100, 10, 1], layout=pl.TensorLayout.ND),
        ]:
            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            return data

    with pytest.raises(ValueError, match="requires a packed source"):
        passes.lower_composite_ops()(Before)


def test_allreduce_mesh_lowering_accepts_explicit_packed_nd_stride():
    """An explicitly materialized packed ND stride is still flattenable."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[
                pld.DistributedTensor[
                    [2, 3, 4],
                    pl.FP32,
                    pl.TensorView(stride=[12, 4, 1], layout=pl.TensorLayout.ND),
                ]
            ],
            signal: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        ) -> pld.DistributedTensor[
            [2, 3, 4],
            pl.FP32,
            pl.TensorView(stride=[12, 4, 1], layout=pl.TensorLayout.ND),
        ]:
            return pld.tensor.allreduce(data, signal)

    After = passes.lower_composite_ops()(Before)
    op_names = _collect_op_names(After)
    assert ir.get_op("pld.tensor.allreduce").name not in op_names
    assert ir.get_op("tensor.view").name in op_names


def test_allreduce_mesh_lowering_rejects_fully_valid_dn_target():
    """A fully-valid DN view is not a row-major linear stream."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[
                pld.DistributedTensor[
                    [2, 3, 4],
                    pl.FP32,
                    pl.TensorView(stride=[12, 1, 3], layout=pl.TensorLayout.DN),
                ]
            ],
            signal: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        ) -> pld.DistributedTensor[
            [2, 3, 4],
            pl.FP32,
            pl.TensorView(stride=[12, 1, 3], layout=pl.TensorLayout.DN),
        ]:
            return pld.tensor.allreduce(data, signal)

    with pytest.raises(ValueError, match="only supports ND layout"):
        passes.lower_composite_ops()(Before)


def test_allreduce_mesh_lowering_rejects_partial_dn_target_collapse():
    """The row-major partial-valid collapse is not valid for DN addresses."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[
                pld.DistributedTensor[
                    [2, 3, 4],
                    pl.FP32,
                    pl.TensorView(valid_shape=[1, 3, 2], stride=[12, 1, 3], layout=pl.TensorLayout.DN),
                ]
            ],
            signal: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        ) -> pld.DistributedTensor[
            [2, 3, 4],
            pl.FP32,
            pl.TensorView(valid_shape=[1, 3, 2], stride=[12, 1, 3], layout=pl.TensorLayout.DN),
        ]:
            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            return data

    with pytest.raises(ValueError, match="only supports ND layout"):
        passes.lower_composite_ops()(Before)


def test_allreduce_flattened_mesh_lowering_reaches_pto_codegen(default_pass_manager, ascend_backend):
    """Default pipeline codegens the three-arg partial-valid target view."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[
                pld.DistributedTensor[
                    [2, 3, 4],
                    pl.FP32,
                    pl.TensorView(valid_shape=[1, 3, 2], stride=[], layout=pl.TensorLayout.ND),
                ]
            ],
            signal: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        ) -> pld.DistributedTensor[
            [2, 3, 4],
            pl.FP32,
            pl.TensorView(valid_shape=[1, 3, 2], stride=[], layout=pl.TensorLayout.ND),
        ]:
            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            return data

    from pypto import codegen  # noqa: PLC0415

    optimized = default_pass_manager.run_passes(Before)
    func = optimized.get_function("reduce_step")
    assert func is not None
    view_stmt = next(
        stmt
        for stmt in func.body.stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == ir.get_op("tensor.view").name
    )
    assert isinstance(view_stmt.value, ir.Call)
    assert len(view_stmt.value.args) == 3
    assert isinstance(view_stmt.var.type, ir.DistributedTensorType)
    assert view_stmt.var.type.shape == [6, 4]
    assert view_stmt.var.type.tensor_view is not None
    assert view_stmt.var.type.tensor_view.valid_shape == [3, 2]
    single = ir.Program([func], func.name, optimized.span)
    mlir = codegen.PTOCodegen().generate(single)
    assert "tile.store tile valid_shape must be 2D" not in mlir


def test_allreduce_large_ragged_mesh_lowering_reaches_pto_codegen(default_pass_manager, ascend_backend):
    """A larger-than-UB ragged length emits dominance-safe PTO."""
    from pypto import codegen  # noqa: PLC0415

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[pld.DistributedTensor[[1, 65537], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[1, 65537], pl.FP32]:
            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            return data

    optimized = default_pass_manager.run_passes(Before)
    func = optimized.get_function("reduce_step")
    assert func is not None
    single = ir.Program([func], func.name, optimized.span)
    mlir = codegen.PTOCodegen().generate(single)

    assert "scf.for" in mlir
    assert "4096" in mlir
    assert "pto.tload" in mlir
    assert "pto.tfillpad" in mlir
    assert "pto.set_validshape" in mlir
    assert "pto.tstore" in mlir

    # Regression: alloc_tile declarations are sometimes emitted outside the
    # control-flow region that produced the corresponding tile. A dynamic
    # valid_col from inside the chunk/peer loop must never leak into such a
    # hoisted declaration (PTOAS reports "operand does not dominate this use").
    definitions: dict[str, int] = {}
    lines = mlir.splitlines()
    for line_number, line in enumerate(lines):
        for argument in re.findall(r"(%[A-Za-z0-9_.$]+)\s*:", line) if "func.func" in line else ():
            definitions.setdefault(argument, line_number)
        definition = re.search(r"(?:^\s*|scf\.for\s+)(%[A-Za-z0-9_.$]+)\s*=", line)
        if definition:
            definitions.setdefault(definition.group(1), line_number)

    for line_number, line in enumerate(lines):
        if "pto.alloc_tile" not in line:
            continue
        for operand in re.findall(r"valid_(?:row|col)\s*=\s*(%[A-Za-z0-9_.$]+)", line):
            assert operand in definitions, f"missing definition for {operand}: {line}"
            assert definitions[operand] < line_number, (
                f"{operand} is defined at line {definitions[operand] + 1} after alloc_tile "
                f"use at line {line_number + 1}: {line}"
            )


def test_allreduce_dynamic_mesh_lowering_reaches_pto_codegen(default_pass_manager, ascend_backend):
    """A fully dynamic packed target is chunked by the real default pipeline."""
    from pypto import codegen  # noqa: PLC0415

    n = pl.dynamic("ALLREDUCE_DYNAMIC_N")

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[pld.DistributedTensor[[1, n], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[1, n], pl.FP32]:
            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            return data

    # A dynamic dimension that appears only on DistributedTensor is not yet
    # self-contained in Python printer roundtrips. Keep pass verification, but
    # skip the unrelated RoundtripInstrument limitation for this pipeline test.
    from pypto.pypto_core import passes as _core_passes  # noqa: PLC0415

    ctx = _core_passes.PassContext(
        [_core_passes.VerificationInstrument(_core_passes.VerificationMode.BEFORE_AND_AFTER)]
    )
    with ctx:
        optimized = default_pass_manager.run_passes(Before)
    func = optimized.get_function("reduce_step")
    assert func is not None
    single = ir.Program([func], func.name, optimized.span)
    mlir = codegen.PTOCodegen().generate(single)

    assert "scf.for" in mlir
    assert "4096" in mlir
    assert "arith.minsi" in mlir
    assert "pto.tload" in mlir
    remote_partition = next(
        line for line in mlir.splitlines() if "pto.partition_view" in line and "_peer" in line
    )
    assert re.search(r"sizes = \[%c1_index, %[A-Za-z0-9_.$]+\]", remote_partition), remote_partition


def test_allreduce_lowering_is_idempotent():
    """Running the pass on already-lowered IR is a no-op — the second pass
    has nothing left to rewrite."""
    Before = _build_allreduce_before()
    once = passes.lower_composite_ops()(Before)
    twice = passes.lower_composite_ops()(once)
    ir.assert_structural_equal(twice, once)


def test_allreduce_noop_when_only_user_call_chain():
    """Programs that never call ``pld.tensor.allreduce`` are left
    structurally unchanged (sanity check the dispatch table)."""

    @pl.program
    class NoAllreduce:
        @pl.function(type=pl.FunctionType.InCore)
        def main_incore_0(
            self,
            x: pl.Tensor[[1, 16], pl.FP32],
            out_0: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
        ) -> pl.Tensor[[1, 16], pl.FP32]:
            tile = pl.load(x, [0, 0], [1, 16])
            return pl.store(tile, [0, 0], out_0)

        @pl.function
        def main(self, x: pl.Tensor[[1, 16], pl.FP32]) -> pl.Tensor[[1, 16], pl.FP32]:
            out_0: pl.Tensor[[1, 16], pl.FP32] = pl.create_tensor([1, 16], dtype=pl.FP32)
            r: pl.Tensor[[1, 16], pl.FP32] = self.main_incore_0(x, out_0)
            return r

    After = passes.lower_composite_ops()(NoAllreduce)
    ir.assert_structural_equal(After, NoAllreduce)


def test_allreduce_deducer_rejects_plain_tensor():
    """Passing a plain :class:`pl.Tensor` as the ``target`` argument must
    fail at IR-construction time — the deducer enforces window-bound
    semantics so misuse cannot reach the lowering pass."""
    SIZE = _ALLREDUCE_SIZE

    with pytest.raises((ValueError, TypeError, ParserError)):

        @pl.program
        class Bad:
            @pl.function(type=pl.FunctionType.InCore)
            def f(
                self,
                local: pl.Tensor[[1, SIZE], pl.FP32],  # plain tensor — not distributed
                signal: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
            ) -> pl.Tensor[[1, SIZE], pl.FP32]:
                # Intentional type misuse — verifies the runtime deducer
                # rejects a plain Tensor where a DistributedTensor is expected.
                local = pld.tensor.allreduce(local, signal, op=pld.ReduceOp.Sum)  # pyright: ignore[reportArgumentType]
                return local


@pytest.mark.parametrize(("reduce_op", "expected_tile_op"), _ALLREDUCE_REDUCE_CASES)
def test_allreduce_lowers_every_reduce_op(reduce_op, expected_tile_op):
    Before = _build_allreduce_before(reduce_op=reduce_op)
    After = passes.lower_composite_ops()(Before)
    op_names = set(_collect_op_names(After))

    assert ir.get_op("pld.tensor.allreduce").name not in op_names
    assert expected_tile_op in op_names
    for _, other_tile_op in _ALLREDUCE_REDUCE_CASES:
        if other_tile_op != expected_tile_op:
            assert other_tile_op not in op_names


# ============================================================================
# pld.tensor.barrier lowering
# ============================================================================

_BARRIER_NRANKS = 2
_BARRIER_REQUIRED_OPS = {
    ir.get_op("pld.system.get_comm_ctx").name,
    ir.get_op("pld.system.nranks").name,
    ir.get_op("pld.system.rank").name,
    ir.get_op("pld.system.notify").name,
    ir.get_op("pld.system.wait").name,
}


def _build_barrier_before():
    """Build a minimal Before program that calls ``pld.tensor.barrier``."""
    nr = _BARRIER_NRANKS

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def barrier_step(
            self,
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[nr, 1], pl.INT32]:
            signal = pld.tensor.barrier(signal)
            return signal

    return Before


def test_barrier_is_decomposed_to_primitives():
    """The composite ``pld.tensor.barrier`` Call is replaced by notify-all +
    wait-all; no occurrence survives the pass."""
    Before = _build_barrier_before()
    After = passes.lower_composite_ops()(Before)
    op_names = set(_collect_op_names(After))

    assert "pld.tensor.barrier" not in op_names, (
        "lower_composite_ops must remove the composite barrier call entirely"
    )
    missing = _BARRIER_REQUIRED_OPS - op_names
    assert not missing, f"lowered IR missing expected ops: {missing}"


def test_barrier_emits_for_and_if_control_flow():
    """Barrier emits 2 ForStmts + 2 IfStmts: notify-all + wait-all."""
    Before = _build_barrier_before()
    After = passes.lower_composite_ops()(Before)
    collector = _StmtKindCollector()
    collector.visit_program(After)

    assert collector.for_count == 3, (
        f"expected 3 ForStmts (notify, wait, epilogue), got {collector.for_count}"
    )
    assert collector.if_count == 3, f"expected 3 IfStmts (one per ForStmt body), got {collector.if_count}"


def test_barrier_lowering_is_idempotent():
    """Running the pass on already-lowered barrier IR is a no-op."""
    Before = _build_barrier_before()
    once = passes.lower_composite_ops()(Before)
    twice = passes.lower_composite_ops()(once)
    ir.assert_structural_equal(twice, once)


# ============================================================================
# pld.tensor.broadcast lowering
# ============================================================================

_BROADCAST_SIZE = 16
_BROADCAST_NRANKS = 2
_BROADCAST_REQUIRED_OPS = {
    ir.get_op("pld.system.get_comm_ctx").name,
    ir.get_op("pld.system.nranks").name,
    ir.get_op("pld.system.rank").name,
    ir.get_op("pld.system.notify").name,
    ir.get_op("pld.system.wait").name,
    ir.get_op("tile.create").name,
    ir.get_op("pld.tile.get").name,
}


def _build_broadcast_before():
    """Build a minimal Before program that calls ``pld.tensor.broadcast``."""
    SIZE = _BROADCAST_SIZE
    nr = _BROADCAST_NRANKS

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def broadcast_step(
            self,
            data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
            data = pld.tensor.broadcast(data, signal, root=0)
            return data

    return Before


def test_broadcast_is_decomposed_to_primitives():
    """The composite ``pld.tensor.broadcast`` Call is replaced by its
    3-phase decomposition; no occurrence survives the pass."""
    Before = _build_broadcast_before()
    After = passes.lower_composite_ops()(Before)
    op_names = set(_collect_op_names(After))

    assert "pld.tensor.broadcast" not in op_names, (
        "lower_composite_ops must remove the composite broadcast call entirely"
    )
    missing = _BROADCAST_REQUIRED_OPS - op_names
    assert not missing, f"lowered IR missing expected ops: {missing}"


def test_broadcast_emits_for_and_if_control_flow():
    """Broadcast emits 2 ForStmts + 2 IfStmts: notify-all + wait-all.
    Phase 3 (tile.create + pld.tile.get) has no loop."""
    Before = _build_broadcast_before()
    After = passes.lower_composite_ops()(Before)
    collector = _StmtKindCollector()
    collector.visit_program(After)

    assert collector.for_count == 3, (
        f"expected 3 ForStmts (notify, wait, epilogue), got {collector.for_count}"
    )
    assert collector.if_count == 3, f"expected 3 IfStmts (one per ForStmt body), got {collector.if_count}"


def test_broadcast_lowering_is_idempotent():
    """Running the pass on already-lowered broadcast IR is a no-op."""
    Before = _build_broadcast_before()
    once = passes.lower_composite_ops()(Before)
    twice = passes.lower_composite_ops()(once)
    ir.assert_structural_equal(twice, once)


# ============================================================================
# pld.tensor.allgather lowering
# ============================================================================

_ALLGATHER_SIZE = 16
_ALLGATHER_NRANKS = 2
_ALLGATHER_REQUIRED_OPS = {
    ir.get_op("pld.system.get_comm_ctx").name,
    ir.get_op("pld.system.nranks").name,
    ir.get_op("pld.system.rank").name,
    ir.get_op("pld.system.notify").name,
    ir.get_op("pld.system.wait").name,
    ir.get_op("pld.tile.put").name,
    ir.get_op("tile.create").name,
}


def _build_allgather_before():
    """Build a minimal Before program that calls ``pld.tensor.allgather``."""
    SIZE = _ALLGATHER_SIZE
    nr = _ALLGATHER_NRANKS

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def gather_step(
            self,
            inp: pl.Tensor[[1, SIZE], pl.FP32],
            data: pl.InOut[pld.DistributedTensor[[nr, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[nr, SIZE], pl.FP32]:
            result = pld.tensor.allgather(inp, data, signal)
            return result

    return Before


def test_allgather_is_decomposed_to_primitives():
    """The composite ``pld.tensor.allgather`` Call is replaced by its
    decompose; no occurrence survives the pass."""
    Before = _build_allgather_before()
    After = passes.lower_composite_ops()(Before)
    op_names = set(_collect_op_names(After))

    assert "pld.tensor.allgather" not in op_names, (
        "lower_composite_ops must remove the composite allgather call entirely"
    )
    missing = _ALLGATHER_REQUIRED_OPS - op_names
    assert not missing, f"lowered IR missing expected ops: {missing}"


def test_allgather_emits_for_and_if_control_flow():
    """Push-based allgather emits 3 ForStmts + 2 IfStmts: push loop, notify-all, wait-all.

    Phase 1 (push) uses a runtime ForStmt over nranks_idx — every peer gets a
    pld.tile.put (self-store via HCCL identity mapping, no per-rank IfStmt).
    Phase 2a/2b are the standard notify-all/wait-all loops with per-peer IfStmts."""
    Before = _build_allgather_before()
    After = passes.lower_composite_ops()(Before)
    collector = _StmtKindCollector()
    collector.visit_program(After)

    assert collector.for_count == 4, (
        f"expected 4 ForStmts (push, notify, wait, epilogue), got {collector.for_count}"
    )
    assert collector.if_count == 3, (
        f"expected 3 IfStmts (notify-all + wait-all + epilogue), got {collector.if_count}"
    )


def test_allgather_lowering_is_idempotent():
    """Running the pass on already-lowered allgather IR is a no-op."""
    Before = _build_allgather_before()
    once = passes.lower_composite_ops()(Before)
    twice = passes.lower_composite_ops()(once)
    ir.assert_structural_equal(twice, once)


def test_incore_allgather_rejects_local_multicore_request():
    """The InCore composite path is single-block by construction; a user call
    with ``core_num > 1`` must be rejected at compile time rather than silently
    ignored (otherwise the multicore knob looks effective but has no effect)."""
    SIZE = _ALLGATHER_SIZE
    nr = _ALLGATHER_NRANKS

    @pl.program
    class MultiCoreAllGather:
        @pl.function(type=pl.FunctionType.InCore)
        def gather_step(
            self,
            inp: pl.Tensor[[1, SIZE], pl.FP32],
            data: pl.InOut[pld.DistributedTensor[[nr, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[nr, SIZE], pl.FP32]:
            result = pld.tensor.allgather(inp, data, signal, core_num=4)
            return result

    with pytest.raises(ValueError, match="supported only in a HOST orchestrator"):
        passes.lower_composite_ops()(MultiCoreAllGather)


def test_incore_all_to_all_rejects_local_multicore_request():
    """Same rationale as the allgather rejection above: InCore ``all_to_all`` is
    single-block and must reject ``core_num > 1`` at the composite lowering.

    `inp` is a plain Tensor on the InCore path (not a DistributedTensor) — the
    composite rule reads it via `AsTensorType` and rejects the DistributedTensor
    form before reaching the `core_num` check.
    """
    SIZE = _ALLGATHER_SIZE
    nr = _ALLGATHER_NRANKS

    @pl.program
    class MultiCoreAllToAll:
        @pl.function(type=pl.FunctionType.InCore)
        def exchange_step(
            self,
            inp: pl.Tensor[[nr, SIZE], pl.FP32],
            data: pl.InOut[pld.DistributedTensor[[nr, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[nr, SIZE], pl.FP32]:
            result = pld.tensor.all_to_all(inp, data, signal, core_num=4)
            return result

    with pytest.raises(ValueError, match="supported only in a HOST orchestrator"):
        passes.lower_composite_ops()(MultiCoreAllToAll)


# ============================================================================
# pld.tensor.reduce_scatter lowering
# ============================================================================

_REDUCE_SCATTER_SIZE = 16
_REDUCE_SCATTER_NRANKS = 2
_REDUCE_SCATTER_REQUIRED_OPS = {
    ir.get_op("pld.system.get_comm_ctx").name,
    ir.get_op("pld.system.nranks").name,
    ir.get_op("pld.system.rank").name,
    ir.get_op("pld.system.notify").name,
    ir.get_op("pld.system.wait").name,
    ir.get_op("pld.tile.remote_load").name,
    ir.get_op("tile.add").name,
    ir.get_op("tile.load").name,
    ir.get_op("tile.store").name,
}


def _build_reduce_scatter_before():
    """Build a minimal Before program that calls ``pld.tensor.reduce_scatter``."""
    SIZE = _REDUCE_SCATTER_SIZE
    nr = _REDUCE_SCATTER_NRANKS

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[pld.DistributedTensor[[nr, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[nr, SIZE], pl.FP32]:
            data = pld.tensor.reduce_scatter(data, signal, op=pld.ReduceOp.Sum)
            return data

    return Before


def test_reduce_scatter_is_decomposed_to_primitives():
    """The composite ``pld.tensor.reduce_scatter`` Call is replaced by its
    5-phase decomposition; no occurrence survives the pass."""
    Before = _build_reduce_scatter_before()
    After = passes.lower_composite_ops()(Before)
    op_names = set(_collect_op_names(After))

    assert "pld.tensor.reduce_scatter" not in op_names, (
        "lower_composite_ops must remove the composite reduce_scatter call entirely"
    )
    missing = _REDUCE_SCATTER_REQUIRED_OPS - op_names
    assert not missing, f"lowered IR missing expected ops: {missing}"


def test_reduce_scatter_emits_for_and_if_control_flow():
    """Reduce-scatter emits 5 ForStmts + 5 IfStmts (same shape as allreduce):
    notify, wait, reduce, re-notify, re-wait."""
    Before = _build_reduce_scatter_before()
    After = passes.lower_composite_ops()(Before)
    collector = _StmtKindCollector()
    collector.visit_program(After)

    assert collector.for_count == 6, (
        f"expected 6 ForStmts (notify, wait, reduce, re-notify, re-wait, epilogue), got {collector.for_count}"
    )
    assert collector.if_count == 6, f"expected 6 IfStmts (one per ForStmt body), got {collector.if_count}"


def test_reduce_scatter_lowering_is_idempotent():
    """Running the pass on already-lowered reduce_scatter IR is a no-op."""
    Before = _build_reduce_scatter_before()
    once = passes.lower_composite_ops()(Before)
    twice = passes.lower_composite_ops()(once)
    ir.assert_structural_equal(twice, once)


def _build_reduce_scatter_op_program(reduce_op):
    """Build a minimal Before program for a given ``pld.tensor.reduce_scatter`` op."""
    SIZE = _REDUCE_SCATTER_SIZE
    nr = _REDUCE_SCATTER_NRANKS

    @pl.program
    class ReduceScatterOp:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[pld.DistributedTensor[[nr, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[nr, SIZE], pl.FP32]:
            data = pld.tensor.reduce_scatter(data, signal, op=reduce_op)
            return data

    return ReduceScatterOp


def test_reduce_scatter_supports_all_reduce_ops():
    """All four reduce ops decompose; the accumulate step uses the matching
    tile op (add / maximum / minimum / mul) instead of a hard-coded tile.add."""
    op_to_tile_op = {
        pld.ReduceOp.Sum: "tile.add",
        pld.ReduceOp.Max: "tile.maximum",
        pld.ReduceOp.Min: "tile.minimum",
        pld.ReduceOp.Prod: "tile.mul",
    }
    for reduce_op, tile_op in op_to_tile_op.items():
        After = passes.lower_composite_ops()(_build_reduce_scatter_op_program(reduce_op))
        op_names = set(_collect_op_names(After))
        assert "pld.tensor.reduce_scatter" not in op_names, (
            "lower_composite_ops must remove the composite reduce_scatter call entirely"
        )
        assert tile_op in op_names, (
            f"reduce_scatter({reduce_op}) expected {tile_op} in lowered IR, got {sorted(op_names)}"
        )


def _build_reduce_scatter_sized(size, dtype=pl.FP32):
    """Build an InCore reduce_scatter with a literal extent ``size``."""
    nr = _REDUCE_SCATTER_NRANKS

    @pl.program
    class ReduceScatterSized:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[pld.DistributedTensor[[nr, size], dtype]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[nr, size], dtype]:
            data = pld.tensor.reduce_scatter(data, signal, op=pld.ReduceOp.Sum)
            return data

    return ReduceScatterSized


def test_reduce_scatter_chunks_an_extent_larger_than_one_chunk(default_pass_manager, ascend_backend):
    """An extent past one 16-KiB chunk walks the row in chunks.

    The single-tile path loads the whole ``[1, SIZE]`` row into one Vec tile. For
    FP32 the chunk budget is 4096 elements, so SIZE=8192 would reserve 32 KiB; the
    chunked path must bound the tile at one chunk and loop instead. The
    small-static path stays on the old route and is pinned separately by
    ``test_reduce_scatter_emits_for_and_if_control_flow`` (SIZE=16 -> 6 ForStmts).
    """
    from pypto import codegen  # noqa: PLC0415

    # 8192 FP32 elements = two 16-KiB chunks.
    After = _run_default_pipeline(default_pass_manager, _build_reduce_scatter_sized(8192))

    op_names = set(_collect_op_names(After))
    assert "pld.tensor.reduce_scatter" not in op_names
    # Markers of the chunked route: a ragged load whose padding is zeroed and a
    # narrowed alias before store. Neither appears on the single-tile path.
    assert "tile.fillpad_inplace" in op_names
    assert "tile.set_validshape" in op_names

    # 7 ForStmts against the single-tile path's 6: the chunk loop is added, and the
    # two whole-row barriers collapse into one ready barrier plus one per chunk.
    collector = _StmtKindCollector()
    collector.visit_program(After)
    assert collector.for_count == 7, f"expected 7 ForStmts, got {collector.for_count}"

    func = After.get_function("reduce_step")
    assert func is not None
    mlir = codegen.PTOCodegen().generate(ir.Program([func], func.name, After.span))

    # The accumulator is one chunk wide, not SIZE wide -- this is the whole fix.
    assert "cols=4096" in mlir, mlir
    assert "cols=8192" not in mlir, mlir
    assert "scf.for" in mlir


def test_reduce_scatter_rounds_a_small_unaligned_extent(default_pass_manager, ascend_backend):
    """A sub-chunk extent that is not 32-byte aligned must leave the single-tile path.

    The single-tile allocation is ``SIZE``-wide, so 1001 FP32 elements (4004 B) is not a
    legal PTO tile row and PTOAS rejects it. The chunked route rounds the physical width
    up to 1008 elements and declares 1001 as its valid extent, so the allocation is legal
    and the data moved is exact.
    """
    from pypto import codegen  # noqa: PLC0415

    After = _run_default_pipeline(default_pass_manager, _build_reduce_scatter_sized(1001))

    op_names = set(_collect_op_names(After))
    assert "pld.tensor.reduce_scatter" not in op_names
    assert "tile.fillpad_inplace" in op_names
    assert "tile.set_validshape" in op_names

    func = After.get_function("reduce_step")
    assert func is not None
    mlir = codegen.PTOCodegen().generate(ir.Program([func], func.name, After.span))
    assert "cols=1008" in mlir, mlir
    assert "cols=1001" not in mlir, mlir
    assert "scf.for" in mlir


def _collect_calls_named(prog, wanted):
    """Collect every ``Call`` whose operator name is in ``wanted``."""

    class _NamedCallCollector(ir.IRVisitor):
        def __init__(self):
            super().__init__()
            self.calls = []

        def visit_call(self, op: ir.Call) -> None:
            if op.op.name in wanted:
                self.calls.append(op)
            super().visit_call(op)

    collector = _NamedCallCollector()
    collector.visit_program(prog)
    return collector.calls


def test_reduce_scatter_fp16_tail_widens_the_remote_read(default_pass_manager, ascend_backend):
    """An FP16 ragged tail reads at the tile alignment, not its logical width.

    A2/A3 peer MTE transfers must end on a 32-byte boundary, so the final FP16
    chunk -- a single element at ``SIZE = 8193`` -- cannot be remote-loaded at
    its logical width. The chunked path must widen the physical read to the
    aligned element count, let it spill into the window's reserved tail, and
    re-narrow before reduction.

    This is invisible to an FP32 sweep: 32 bytes divides evenly by an FP32
    element, so the FP32 path needs no widening and stays correct without it.
    Comparing the two dtypes is what makes the guard real rather than assumed.
    """
    # FP16 chunk budget is 8192 elements (16 KiB / 2 B); 8193 is chunk + 1, so
    # the final chunk has a one-element tail -- the reported failure shape.
    fp16 = _run_default_pipeline(default_pass_manager, _build_reduce_scatter_sized(8193, dtype=pl.FP16))
    fp32 = _run_default_pipeline(default_pass_manager, _build_reduce_scatter_sized(8193, dtype=pl.FP32))

    fp16_loads = _collect_calls_named(fp16, {"pld.tile.remote_load"})
    assert fp16_loads, "chunked FP16 lowering emitted no remote_load"
    assert all(call.kwargs.get("allow_physical_tail_padding") is True for call in fp16_loads), (
        f"FP16 remote_load must declare the physical tail: {[call.kwargs for call in fp16_loads]}"
    )

    # FP32 depends on the widening NOT happening: an unaligned FP32 span is
    # already valid, and padding it would read past a window that reserves none.
    fp32_loads = _collect_calls_named(fp32, {"pld.tile.remote_load"})
    assert fp32_loads, "chunked FP32 lowering emitted no remote_load"
    assert all("allow_physical_tail_padding" not in call.kwargs for call in fp32_loads), (
        f"FP32 remote_load must not widen its read: {[call.kwargs for call in fp32_loads]}"
    )


def test_reduce_scatter_accepts_a_dynamic_extent(default_pass_manager, ascend_backend):
    """A symbolic extent lowers instead of requiring a static, chunk-sized SIZE.

    Modelled on ``test_allreduce_dynamic_mesh_lowering_reaches_pto_codegen``: a
    runtime extent takes the full chunk bound and reaches PTO codegen with a
    dynamic transfer, so the caller no longer has to know the extent at compile
    time.
    """
    from pypto import codegen  # noqa: PLC0415

    n = pl.dynamic("REDUCE_SCATTER_DYNAMIC_N")
    nr = _REDUCE_SCATTER_NRANKS

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[pld.DistributedTensor[[nr, n], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[nr, n], pl.FP32]:
            data = pld.tensor.reduce_scatter(data, signal, op=pld.ReduceOp.Sum)
            return data

    After = _run_default_pipeline(default_pass_manager, Before)

    assert "pld.tensor.reduce_scatter" not in set(_collect_op_names(After))

    func = After.get_function("reduce_step")
    assert func is not None
    mlir = codegen.PTOCodegen().generate(ir.Program([func], func.name, After.span))

    assert "scf.for" in mlir
    # A runtime extent takes the full chunk bound.
    assert "cols=4096" in mlir, mlir


# ============================================================================
# pld.tensor.allreduce ring mode lowering
#
# Ring allreduce decomposes ``pld.tensor.allreduce(data, signal, mode="ring")``
# into an NCCL-style chunked reduce-scatter + allgather schedule with 2(P−1)
# per-round barriers.  The signal shape is [2*(NR−1), NR] (one row per ring
# round, one cell per rank).  These tests pin the ring-specific invariants
# without hand-mirroring every temp name.
# ============================================================================

_RING_ALLREDUCE_SIZE = 16
_RING_ALLREDUCE_NRANKS = 2

# Ops the ring decomposition must emit.
_RING_ALLREDUCE_REQUIRED_OPS = {
    ir.get_op(name).name
    for name in (
        "pld.system.get_comm_ctx",
        "pld.system.nranks",
        "pld.system.rank",
        "pld.system.notify",  # per-round barrier (2(P−1) rounds)
        "pld.system.wait",  # per-round barrier
        "pld.tile.put",  # TPUT push of each ring step's chunk to the right neighbour
        "tile.add",  # reduce-scatter accumulation
        "tile.load",  # reduce-scatter local accumulation
        "tile.fillpad_inplace",  # promote ragged subchunks for fixed-shape arithmetic
        "tile.set_validshape",  # narrow the tail again before storing
        "tile.store",  # reduce-scatter + allgather chunk writes
    )
}


def _build_ring_allreduce_before(
    size: int = _RING_ALLREDUCE_SIZE,
    n_ranks: int = _RING_ALLREDUCE_NRANKS,
    reduce_op: pld.ReduceOp = pld.ReduceOp.Sum,
    dtype=pl.FP32,
):
    """Build a minimal Before program that calls allreduce(mode="ring")."""
    SIZE = size
    nr = n_ranks
    total_rounds = 2 * (nr - 1)
    REDUCE_OP = reduce_op
    DTYPE = dtype

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            inp: pl.Tensor[[1, SIZE], DTYPE],
            out: pl.Out[pl.Tensor[[1, SIZE], DTYPE]],
            data: pl.InOut[pld.DistributedTensor[[1, SIZE], DTYPE]],
            signal: pl.InOut[pld.DistributedTensor[[total_rounds, nr], pl.INT32]],
        ) -> pl.Tensor[[1, SIZE], DTYPE]:
            local = pl.load(inp, [0, 0], [1, SIZE])
            data = pl.store(local, [0, 0], data)
            data = pld.tensor.allreduce(data, signal, op=REDUCE_OP, mode="ring")
            acc = pl.load(data, [0, 0], [1, SIZE])
            return pl.store(acc, [0, 0], out)

    return Before


def test_ring_allreduce_is_decomposed_to_primitives():
    """The composite ring allreduce Call is replaced by the ring primitive
    tree; no ``pld.tensor.allreduce`` survives."""
    Before = _build_ring_allreduce_before()
    After = passes.lower_composite_ops()(Before)
    op_names = set(_collect_op_names(After))

    assert ir.get_op("pld.tensor.allreduce").name not in op_names, (
        "lower_composite_ops must remove the composite allreduce call entirely"
    )
    assert ir.get_op("tile.create").name in op_names, (
        "the TPUT push path must emit the tile.create staging tile"
    )
    missing = _RING_ALLREDUCE_REQUIRED_OPS - op_names
    assert not missing, f"ring-lowered IR missing expected ops: {missing}"


def test_ring_allreduce_emits_ring_control_flow():
    """Ring lowering emits phase, subchunk, and two-phase barrier loops.

    For P=2 and one subchunk, each RS/AG phase has one outer loop, one
    subchunk loop, four peer loops, one guarded data path, and one guarded
    store."""
    Before = _build_ring_allreduce_before()
    After = passes.lower_composite_ops()(Before)
    collector = _StmtKindCollector()
    collector.visit_program(After)

    assert collector.for_count == 14, f"expected 14 ForStmts for P=2 ring, got {collector.for_count}"
    assert collector.if_count == 14, f"expected 14 IfStmts for P=2 ring, got {collector.if_count}"


@pytest.mark.parametrize("size", [1, 3, 17, 8193, 65537])
@pytest.mark.parametrize("n_ranks", [2, 4])
def test_ring_allreduce_accepts_arbitrary_lengths(size, n_ranks):
    """Non-divisible, shorter-than-rank, and larger-than-UB sizes lower safely."""
    Before = _build_ring_allreduce_before(size=size, n_ranks=n_ranks)
    After = passes.lower_composite_ops()(Before)
    ssa_before = passes.convert_to_ssa()(Before)
    ssa_lowered = passes.lower_composite_ops()(ssa_before)
    flattened = passes.flatten_tile_nd_to_2d()(ssa_lowered)
    assert "__FREE_VAR" not in ir.python_print(flattened)

    class CallCollector(ir.IRVisitor):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[ir.Call] = []

        def visit_call(self, op: ir.Call) -> None:
            self.calls.append(op)
            super().visit_call(op)

    collector = CallCollector()
    collector.visit_program(After)
    puts = [call for call in collector.calls if call.op.name == ir.get_op("pld.tile.put").name]
    stage_creates = [call for call in collector.calls if call.op.name == ir.get_op("tile.create").name]
    loads = [call for call in collector.calls if call.op.name == ir.get_op("tile.load").name]
    set_valid_shapes = [
        call for call in collector.calls if call.op.name == ir.get_op("tile.set_validshape").name
    ]

    assert puts, "ring-lowered IR must emit pld.tile.put pushes"
    assert stage_creates, "ring-lowered IR must emit the TPUT staging tile"
    assert loads
    assert set_valid_shapes
    # pld.tile.put(dst, peer, src, stage, dst_offsets, src_offsets, shape)
    assert all(len(call.args) == 7 for call in puts)

    loops: list[ir.ForStmt] = []

    def collect_loops(stmt: ir.Stmt) -> None:
        if isinstance(stmt, ir.SeqStmts):
            for child in stmt.stmts:
                collect_loops(child)
        elif isinstance(stmt, ir.ForStmt):
            loops.append(stmt)
            collect_loops(stmt.body.stmts)
        elif isinstance(stmt, ir.IfStmt):
            collect_loops(stmt.then_body.stmts)
            if stmt.has_else():
                collect_loops(stmt.else_body.stmts)

    func = After.get_function("reduce_step")
    assert func is not None
    collect_loops(func.body)

    max_segment = (size + n_ranks - 1) // n_ranks
    expected_chunk = min(4096, ((max_segment + 7) // 8) * 8)
    subchunk_loops = [
        loop
        for loop in loops
        if ("rs_col" in loop.loop_var.name_hint or "ag_col" in loop.loop_var.name_hint)
        and isinstance(loop.step, ir.ConstInt)
        and loop.step.value == expected_chunk
    ]
    assert len(subchunk_loops) == 2
    for loop in subchunk_loops:
        assert isinstance(loop.start, ir.ConstInt) and loop.start.value == 0
        assert isinstance(loop.stop, ir.ConstInt) and loop.stop.value == max_segment

    # The static TPUT staging tile carries the UB-bounded, 32-byte-aligned
    # chunk width (tile.create shape [1, chunk_cols]).
    chunk_shapes = [call.args[0] for call in stage_creates]
    for shape in chunk_shapes:
        assert isinstance(shape, ir.MakeTuple)
        chunk_rows = shape.elements[0]
        chunk_cols = shape.elements[1]
        assert isinstance(chunk_rows, ir.ConstInt)
        assert isinstance(chunk_cols, ir.ConstInt)
        chunk_bytes = chunk_rows.value * chunk_cols.value * 4
        assert chunk_bytes <= 16 * 1024
        assert chunk_bytes % 32 == 0


@pytest.mark.parametrize("size", [1, 17, 33, 8193, 65537])
@pytest.mark.parametrize("n_ranks", [2, 4])
def test_ring_allreduce_fp16_uses_aligned_ring_schedule(size, n_ranks):
    """FP16 stays on the ring path with a 16-element-aligned TPUT staging tile."""
    Before = _build_ring_allreduce_before(
        size=size,
        n_ranks=n_ranks,
        dtype=pl.FP16,
    )
    After = passes.lower_composite_ops()(Before)

    class CallCollector(ir.IRVisitor):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[ir.Call] = []

        def visit_call(self, op: ir.Call) -> None:
            self.calls.append(op)
            super().visit_call(op)

    collector = CallCollector()
    collector.visit_program(After)
    puts = [call for call in collector.calls if call.op.name == ir.get_op("pld.tile.put").name]
    stage_creates = [call for call in collector.calls if call.op.name == ir.get_op("tile.create").name]
    assert puts
    assert stage_creates
    assert all(len(call.args) == 7 for call in puts)

    stmt_collector = _StmtKindCollector()
    stmt_collector.visit_program(After)
    assert stmt_collector.for_count == 14, (
        f"FP16 mode=ring must use the ring schedule, got {stmt_collector.for_count} loops"
    )

    max_segment = min(size, (size + n_ranks - 1) // n_ranks + 15)
    expected_chunk = min(8192, ((max_segment + 15) // 16) * 16)
    chunk_shapes = [call.args[0] for call in stage_creates]
    for shape in chunk_shapes:
        assert isinstance(shape, ir.MakeTuple)
        chunk_cols = shape.elements[1]
        assert isinstance(chunk_cols, ir.ConstInt)
        assert chunk_cols.value == expected_chunk
        assert chunk_cols.value * 2 <= 16 * 1024
        assert chunk_cols.value % 16 == 0


def test_ring_allreduce_fp16_lowered_ir_round_trips():
    """The push-based ring schedule (pld.tile.put) survives print and reparse."""
    Before = _build_ring_allreduce_before(size=17, n_ranks=2, dtype=pl.FP16)
    After = passes.lower_composite_ops()(Before)

    text = ir.python_print(After)
    assert "pld.tile.put(" in text
    reparsed = pl.parse_program(text)
    ir.assert_structural_equal(After, reparsed)


def test_ring_allreduce_flattens_packed_nd_target():
    """Ring mode reinterprets packed ND storage as one linear stream."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[pld.DistributedTensor[[2, 3, 17], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[2, 2], pl.INT32]],
        ) -> pld.DistributedTensor[[2, 3, 17], pl.FP32]:
            return pld.tensor.allreduce(data, signal, mode="ring")

    After = passes.lower_composite_ops()(Before)
    func = After.get_function("reduce_step")
    assert func is not None
    assert isinstance(func.body, ir.SeqStmts)

    view_stmt = next(
        stmt
        for stmt in func.body.stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == ir.get_op("tensor.view").name
    )
    assert isinstance(view_stmt.var.type, ir.DistributedTensorType)
    assert view_stmt.var.type.shape == [1, 102]


def test_ring_allreduce_preserves_contiguous_partial_valid_prefix(
    default_pass_manager,
    ascend_backend,
):
    """A row-major prefix stays valid through the default PTO pipeline."""
    from pypto import codegen  # noqa: PLC0415
    from pypto.pypto_core import passes as _core_passes  # noqa: PLC0415

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[
                pld.DistributedTensor[
                    [2, 3, 4],
                    pl.FP32,
                    pl.TensorView(valid_shape=[1, 3, 4], stride=[], layout=pl.TensorLayout.ND),
                ]
            ],
            signal: pl.InOut[pld.DistributedTensor[[2, 2], pl.INT32]],
        ) -> pld.DistributedTensor[
            [2, 3, 4],
            pl.FP32,
            pl.TensorView(valid_shape=[1, 3, 4], stride=[], layout=pl.TensorLayout.ND),
        ]:
            return pld.tensor.allreduce(data, signal, mode="ring")

    After = passes.lower_composite_ops()(Before)
    func = After.get_function("reduce_step")
    assert func is not None
    assert isinstance(func.body, ir.SeqStmts)
    assert ir.get_op("tensor.slice").name not in _collect_op_names(After)
    view_stmt = next(
        stmt
        for stmt in func.body.stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == ir.get_op("tensor.view").name
    )
    view_type = view_stmt.var.type
    assert isinstance(view_type, ir.DistributedTensorType)
    assert view_type.shape == [1, 24]
    assert view_type.tensor_view is not None
    assert view_type.tensor_view.valid_shape == [1, 12]
    before_func = Before.get_function("reduce_step")
    assert before_func is not None
    before_type = before_func.params[0].type
    assert isinstance(before_type, ir.DistributedTensorType)
    assert view_type.window_buffer == before_type.window_buffer

    ctx = _core_passes.PassContext(
        [_core_passes.VerificationInstrument(_core_passes.VerificationMode.BEFORE_AND_AFTER)]
    )
    with ctx:
        optimized = default_pass_manager.run_passes(Before)
    optimized_func = optimized.get_function("reduce_step")
    assert optimized_func is not None
    mlir = codegen.PTOCodegen().generate(ir.Program([optimized_func], optimized_func.name, optimized.span))
    assert "pto.tload" in mlir
    assert "pto.tstore" in mlir


def test_ring_allreduce_rejects_noncontiguous_partial_valid_box():
    """A rectangular valid box with row gaps is not one linear prefix."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[
                pld.DistributedTensor[
                    [2, 3, 4],
                    pl.FP32,
                    pl.TensorView(valid_shape=[1, 3, 2], stride=[], layout=pl.TensorLayout.ND),
                ]
            ],
            signal: pl.InOut[pld.DistributedTensor[[2, 2], pl.INT32]],
        ) -> pld.DistributedTensor[
            [2, 3, 4],
            pl.FP32,
            pl.TensorView(valid_shape=[1, 3, 2], stride=[], layout=pl.TensorLayout.ND),
        ]:
            return pld.tensor.allreduce(data, signal, mode="ring")

    with pytest.raises(ValueError, match="contiguous row-major prefix"):
        passes.lower_composite_ops()(Before)


def test_ring_allreduce_rejects_strided_target():
    """Linear ring addressing must not discard explicit row gaps."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[
                pld.DistributedTensor[
                    [2, 3, 4],
                    pl.FP32,
                    pl.TensorView(stride=[100, 10, 1], layout=pl.TensorLayout.ND),
                ]
            ],
            signal: pl.InOut[pld.DistributedTensor[[2, 2], pl.INT32]],
        ) -> pld.DistributedTensor[
            [2, 3, 4],
            pl.FP32,
            pl.TensorView(stride=[100, 10, 1], layout=pl.TensorLayout.ND),
        ]:
            return pld.tensor.allreduce(data, signal, mode="ring")

    with pytest.raises(ValueError, match="requires a packed source"):
        passes.lower_composite_ops()(Before)


def test_ring_allreduce_rejects_dn_target():
    """A DN view cannot be flattened with row-major ring offsets."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[
                pld.DistributedTensor[
                    [2, 3, 4],
                    pl.FP32,
                    pl.TensorView(stride=[12, 1, 3], layout=pl.TensorLayout.DN),
                ]
            ],
            signal: pl.InOut[pld.DistributedTensor[[2, 2], pl.INT32]],
        ) -> pld.DistributedTensor[
            [2, 3, 4],
            pl.FP32,
            pl.TensorView(stride=[12, 1, 3], layout=pl.TensorLayout.DN),
        ]:
            return pld.tensor.allreduce(data, signal, mode="ring")

    with pytest.raises(ValueError, match="only supports ND layout"):
        passes.lower_composite_ops()(Before)


def test_ring_allreduce_dynamic_nd_reaches_pto_codegen(default_pass_manager, ascend_backend):
    """The default pipeline binds a dynamic packed ND ring extent."""
    from pypto import codegen  # noqa: PLC0415
    from pypto.pypto_core import passes as _core_passes  # noqa: PLC0415

    n = pl.dynamic("RING_ALLREDUCE_DYNAMIC_N")

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_step(
            self,
            data: pl.InOut[pld.DistributedTensor[[2, 3, n], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[2, 2], pl.INT32]],
        ) -> pld.DistributedTensor[[2, 3, n], pl.FP32]:
            return pld.tensor.allreduce(data, signal, mode="ring")

    ctx = _core_passes.PassContext(
        [_core_passes.VerificationInstrument(_core_passes.VerificationMode.BEFORE_AND_AFTER)]
    )
    with ctx:
        optimized = default_pass_manager.run_passes(Before)
    func = optimized.get_function("reduce_step")
    assert func is not None
    mlir = codegen.PTOCodegen().generate(ir.Program([func], func.name, optimized.span))

    assert "scf.for" in mlir
    assert "pto.tload" in mlir
    assert "pto.tstore" in mlir
    assert "pto.partition_view" in mlir


def test_ring_allreduce_fp16_ragged_tail_reaches_pto_codegen(
    default_pass_manager,
    ascend_backend,
):
    """The default pipeline preserves an aligned physical FP16 ring tail."""
    from pypto import codegen  # noqa: PLC0415
    from pypto.pypto_core import passes as _core_passes  # noqa: PLC0415

    Before = _build_ring_allreduce_before(size=17, n_ranks=2, dtype=pl.FP16)
    ctx = _core_passes.PassContext(
        [_core_passes.VerificationInstrument(_core_passes.VerificationMode.BEFORE_AND_AFTER)]
    )
    with ctx:
        optimized = default_pass_manager.run_passes(Before)
    func = optimized.get_function("reduce_step")
    assert func is not None
    mlir = codegen.PTOCodegen().generate(ir.Program([func], func.name, optimized.span))

    assert "scf.for" in mlir
    assert "pto.tload" in mlir
    assert "pto.tstore" in mlir
    assert "f16" in mlir


def test_ring_allreduce_lowering_is_idempotent():
    """Running the pass on already-lowered ring IR is a no-op."""
    Before = _build_ring_allreduce_before()
    once = passes.lower_composite_ops()(Before)
    twice = passes.lower_composite_ops()(once)
    ir.assert_structural_equal(twice, once)


def test_ring_allreduce_invalid_signal_shape_is_rejected():
    """Ring mode validates signal type — rejects non-DistributedTensor or
    non-INT32 signals at lowering time.  The exact shape [2*(NR−1), NR]
    is checked for dimensionality (must be 2D) but exact dimension values
    are validated at runtime when NR is dynamic."""
    SIZE = _RING_ALLREDUCE_SIZE
    nr = _RING_ALLREDUCE_NRANKS

    # Wrong dtype: signal must be INT32 for notify/wait counters.
    with pytest.raises((ValueError, TypeError, ParserError)):

        @pl.program
        class BadDtype:
            @pl.function(type=pl.FunctionType.InCore)
            def reduce_step(
                self,
                data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
                signal: pl.InOut[pld.DistributedTensor[[2 * (nr - 1), nr], pl.FP32]],
            ) -> pl.Tensor[[1, SIZE], pl.FP32]:
                data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, mode="ring")
                return data

        passes.lower_composite_ops()(BadDtype)


def test_ring_allreduce_mesh_default_unchanged():
    """Existing mesh allreduce (mode omitted) still decomposes to the mesh
    recipe — no ring primitives leak in."""
    Before = _build_allreduce_before()
    After = passes.lower_composite_ops()(Before)
    op_names = set(_collect_op_names(After))

    assert ir.get_op("pld.tensor.allreduce").name not in op_names
    missing = _ALLREDUCE_REQUIRED_OPS - op_names
    assert not missing, f"mesh-lowered IR missing expected ops: {missing}"

    # Mesh-specific: ready barrier + chunk traversal + peer reduction +
    # per-chunk read-complete barrier.
    collector = _StmtKindCollector()
    collector.visit_program(After)
    assert collector.for_count == 7, f"mesh allreduce must produce 7 ForStmts, got {collector.for_count}"


@pytest.mark.parametrize(("reduce_op", "expected_tile_op"), _ALLREDUCE_REDUCE_CASES)
def test_ring_allreduce_lowers_every_reduce_op(reduce_op, expected_tile_op):
    Before = _build_ring_allreduce_before(reduce_op=reduce_op)
    After = passes.lower_composite_ops()(Before)
    op_names = set(_collect_op_names(After))

    assert ir.get_op("pld.tensor.allreduce").name not in op_names
    assert expected_tile_op in op_names
    for _, other_tile_op in _ALLREDUCE_REDUCE_CASES:
        if other_tile_op != expected_tile_op:
            assert other_tile_op not in op_names


# ============================================================================
# Self-clearing credit-barrier protocol (issue #2156)
#
# Every ``pld.tensor.*`` collective barriers through one shared protocol:
# ``AtomicAdd(1)`` into each peer's cell for every barrier this call issues,
# then ``Wait(>= g)`` where ``g`` counts up *within this call only* — every
# fresh call restarts at 1. A per-call epilogue then subtracts the total
# credit count back out of every cell it touched (``AtomicAdd(-N)``), so the
# signal is provably all-zero again once every rank has finished its
# epilogue. The next call on the same signal therefore starts over at
# generation 1 too, with no cross-call bookkeeping required.
#
# These tests pin the protocol itself, which is the deterministic regression
# guard: functional back-to-back coverage lives in the distributed STs, where a
# stale-signal barrier only *races* rather than reliably failing.
# ============================================================================

_PROTOCOL_SIZE = 16
_PROTOCOL_NRANKS = 2


# Route the operator literals through the registry getter so a typo raises at
# import instead of silently never matching.
_NOTIFY_OP_NAME = ir.get_op("pld.system.notify").name
_WAIT_OP_NAME = ir.get_op("pld.system.wait").name


class _CollectiveCallCollector(ir.IRVisitor):
    """Collect every ``pld.system.notify`` / ``pld.system.wait`` Call in order."""

    def __init__(self) -> None:
        super().__init__()
        self.notifies: list[ir.Call] = []
        self.waits: list[ir.Call] = []

    def visit_call(self, op: ir.Call) -> None:
        if op.op.name == _NOTIFY_OP_NAME:
            self.notifies.append(op)
        elif op.op.name == _WAIT_OP_NAME:
            self.waits.append(op)
        super().visit_call(op)


def _collect_barrier_calls(prog) -> _CollectiveCallCollector:
    collector = _CollectiveCallCollector()
    collector.visit_program(prog)
    return collector


def _static_wait_expectations(prog) -> list[int]:
    """Expected values of every ``pld.system.wait`` with a constant expectation.

    The mesh allreduce's per-chunk barrier derives its expectation from the
    chunk loop variable, so it is skipped here — only compile-time constants
    (one per straight-line barrier) are returned, in emission order.
    """
    values = []
    for wait in _collect_barrier_calls(prog).waits:
        expected = wait.args[2]
        if isinstance(expected, ir.ConstInt):
            values.append(expected.value)
    return values


def _build_two_barriers_program():
    nr = _PROTOCOL_NRANKS

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def barrier_twice(
            self,
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[nr, 1], pl.INT32]:
            signal = pld.tensor.barrier(signal)
            signal = pld.tensor.barrier(signal)
            return signal

    return Before


def _build_two_all_to_all_program():
    SIZE = _PROTOCOL_SIZE
    nr = _PROTOCOL_NRANKS

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def exchange_twice(
            self,
            first: pl.Tensor[[nr, SIZE], pl.FP32],
            second: pl.Tensor[[nr, SIZE], pl.FP32],
            data: pl.InOut[pld.DistributedTensor[[nr, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[nr, SIZE], pl.FP32]:
            data = pld.tensor.all_to_all(first, data, signal)
            data = pld.tensor.all_to_all(second, data, signal)
            return data

    return Before


def _build_two_all_to_all_v_program():
    SIZE = _AAV_SIZE
    nr = _AAV_NRANKS
    total = _AAV_TOTAL

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def exchange_twice(
            self,
            first: pl.Tensor[[total, SIZE], pl.FP32],
            second: pl.Tensor[[total, SIZE], pl.FP32],
            first_counts: pl.Tensor[[nr, 1], pl.INT32],
            second_counts: pl.Tensor[[nr, 1], pl.INT32],
            data: pl.InOut[pld.DistributedTensor[[total, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
            recv_counts: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[total, SIZE], pl.FP32]:
            data = pld.tensor.all_to_all_v(first, data, signal, first_counts, recv_counts)
            data = pld.tensor.all_to_all_v(second, data, signal, second_counts, recv_counts)
            return data

    return Before


def _build_two_allgather_program():
    SIZE = _PROTOCOL_SIZE
    nr = _PROTOCOL_NRANKS

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def gather_twice(
            self,
            first: pl.Tensor[[1, SIZE], pl.FP32],
            second: pl.Tensor[[1, SIZE], pl.FP32],
            data: pl.InOut[pld.DistributedTensor[[nr, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[nr, SIZE], pl.FP32]:
            data = pld.tensor.allgather(first, data, signal)
            data = pld.tensor.allgather(second, data, signal)
            return data

    return Before


def _build_two_reduce_scatter_program():
    SIZE = _PROTOCOL_SIZE
    nr = _PROTOCOL_NRANKS

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def scatter_twice(
            self,
            data: pl.InOut[pld.DistributedTensor[[nr, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[nr, SIZE], pl.FP32]:
            data = pld.tensor.reduce_scatter(data, signal, op=pld.ReduceOp.Sum)
            data = pld.tensor.reduce_scatter(data, signal, op=pld.ReduceOp.Sum)
            return data

    return Before


def _build_two_broadcast_program():
    SIZE = _PROTOCOL_SIZE
    nr = _PROTOCOL_NRANKS

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def broadcast_twice(
            self,
            data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
            data = pld.tensor.broadcast(data, signal, root=0)
            data = pld.tensor.broadcast(data, signal, root=0)
            return data

    return Before


def _build_two_ring_allreduce_program():
    SIZE = _RING_ALLREDUCE_SIZE
    nr = _RING_ALLREDUCE_NRANKS
    total_rounds = 2 * (nr - 1)

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_twice(
            self,
            data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[total_rounds, nr], pl.INT32]],
        ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, mode="ring")
            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, mode="ring")
            return data

    return Before


# One builder per collective, with the wait expectations each back-to-back pair
# must produce. Every call restarts at generation 1 — the epilogue removes the
# call's own credits while preserving early next-call credits — so two calls
# repeat the same sequence rather than accumulating. all_to_all_v (destination readiness +
# completion) and reduce_scatter (ready + post-reduce) use two credit rounds
# per call: [1, 2, 1, 2].
# The ring allreduce's arbitrary-length schedule (#2161) barriers twice per
# subchunk (ready + read-complete); at
# NR=2 there is one reduce-scatter round and one allgather round, each with
# one subchunk, so one call already produces [1, 2, 1, 2] and two calls repeat
# it.
_BACK_TO_BACK_CASES = {
    "barrier": (_build_two_barriers_program, [1, 1]),
    "all_to_all": (_build_two_all_to_all_program, [1, 1]),
    "all_to_all_v": (_build_two_all_to_all_v_program, [1, 2, 1, 2]),
    "allgather": (_build_two_allgather_program, [1, 1]),
    "broadcast": (_build_two_broadcast_program, [1, 1]),
    "reduce_scatter": (_build_two_reduce_scatter_program, [1, 2, 1, 2]),
    "ring_allreduce": (_build_two_ring_allreduce_program, []),
}


def test_all_to_all_v_two_calls_retire_both_barrier_credits():
    After = passes.lower_composite_ops()(_build_two_all_to_all_v_program())
    resets = [
        call.args[3].value
        for call in _collect_barrier_calls(After).notifies
        if isinstance(call.args[3], ir.ConstInt) and call.args[3].value < 0
    ]
    assert resets == [-2, -2], "each call must remove both reset and completion credits"


@pytest.mark.parametrize("collective", sorted(_BACK_TO_BACK_CASES))
def test_back_to_back_collective_restarts_at_generation_one(collective):
    """A signal reused by two consecutive collectives always restarts at 1.

    Regression guard for issue #2156: the self-clearing epilogue
    (``AtomicAdd(-N)``) restores every cell to zero at the end of each call,
    so the *next* call's first barrier safely waits for ``>= 1`` again —
    unlike the old ``Set(1)`` / ``Wait(>= 1)`` protocol, which left every cell
    at 1 and let the second call's waits pass on stale state.
    """
    build, expected_generations = _BACK_TO_BACK_CASES[collective]
    After = passes.lower_composite_ops()(build())

    assert _static_wait_expectations(After) == expected_generations, (
        f"{collective} back-to-back must restart at generation 1 each call, expecting "
        f"{expected_generations}, got {_static_wait_expectations(After)}"
    )


@pytest.mark.parametrize("collective", sorted(_BACK_TO_BACK_CASES))
def test_collective_barriers_use_atomic_add_and_ge(collective):
    """Every barrier notifies with ``AtomicAdd`` and waits with ``Ge``.

    ``Set`` must never appear: mixing it with ``AtomicAdd`` on the same cells
    can clobber an already-advanced counter. ``Ge`` (not ``Eq``) is required
    because a fast peer can advance a cell past the value the waiter is
    looking for. The credit epilogue's reset notify is itself an ``AtomicAdd``
    (of a negative value) — never a ``Set`` — so this invariant covers it too.
    """
    build, _ = _BACK_TO_BACK_CASES[collective]
    After = passes.lower_composite_ops()(build())
    calls = _collect_barrier_calls(After)

    assert calls.notifies, f"{collective} lowering emitted no notify"
    assert calls.waits, f"{collective} lowering emitted no wait"
    for notify in calls.notifies:
        assert notify.kwargs["op"] == int(pld.NotifyOp.AtomicAdd), (
            f"{collective} must notify with AtomicAdd, got op={notify.kwargs['op']}"
        )
    for wait in calls.waits:
        assert wait.kwargs["cmp"] == int(pld.WaitCmp.Ge), (
            f"{collective} must wait with Ge, got cmp={wait.kwargs['cmp']}"
        )


def test_barrier_chain_restarts_generation_through_the_rebind_idiom():
    """``sig = pld.tensor.barrier(sig)`` renames the signal on every call.

    Generations are call-local under the self-clearing protocol, so a chain
    of rebound barriers restarts at 1 on every call instead of continuing to
    count up — the rebind idiom no longer needs cross-call alias tracking.
    """
    nr = _PROTOCOL_NRANKS

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def barrier_thrice(
            self,
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[nr, 1], pl.INT32]:
            signal = pld.tensor.barrier(signal)
            signal = pld.tensor.barrier(signal)
            signal = pld.tensor.barrier(signal)
            return signal

    After = passes.lower_composite_ops()(Before)
    assert _static_wait_expectations(After) == [1, 1, 1]


def test_mesh_allreduce_epilogue_resets_signal_for_the_next_collective():
    """A later collective is unaffected by an earlier allreduce's barriers.

    The [1, 16] FP32 target is one chunk, so the mesh recipe issues one ready
    barrier (generation 1) plus one chunk-complete barrier (a runtime-derived
    expected value, not a compile-time constant) and then subtracts both
    credits back out via the epilogue. The following barrier therefore waits
    for 1 again, not for a value that accounts for the allreduce's barriers.
    """
    SIZE = _PROTOCOL_SIZE
    nr = _PROTOCOL_NRANKS

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_then_barrier(
            self,
            data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[nr, 1], pl.INT32]:
            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            signal = pld.tensor.barrier(signal)
            return signal

    After = passes.lower_composite_ops()(Before)
    # The ready barrier waits for 1; the chunk barrier's expectation is derived
    # from the chunk loop variable (not a constant, so _static_wait_expectations
    # skips it); the epilogue resets the signal, so the trailing barrier waits
    # for 1 again rather than accounting for the allreduce's barriers.
    assert _static_wait_expectations(After) == [1, 1]


def test_dynamic_mesh_allreduce_signal_is_reusable():
    """A symbolic reduction extent no longer poisons the signal for reuse.

    The self-clearing epilogue's credit total may itself be a runtime-computed
    scalar expression (``pld.system.notify``'s value only requires
    ``ScalarType``), so a mesh allreduce over a symbolic extent can still reset
    its signal correctly even though the chunk count is unknown at compile
    time.
    """
    n = pl.dynamic("REUSE_DYNAMIC_N")
    nr = _PROTOCOL_NRANKS

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_then_barrier(
            self,
            data: pl.InOut[pld.DistributedTensor[[1, n], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[nr, 1], pl.INT32]:
            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            signal = pld.tensor.barrier(signal)
            return signal

    After = passes.lower_composite_ops()(Before)
    assert _static_wait_expectations(After) == [1, 1]

    # The allreduce's epilogue reset must carry a symbolic (non-ConstInt)
    # credit total, since the chunk count depends on the runtime extent n.
    notifies = _collect_barrier_calls(After).notifies
    symbolic_value_notifies = [call for call in notifies if not isinstance(call.args[3], ir.ConstInt)]
    assert symbolic_value_notifies, (
        "expected at least one symbolic-value notify (the allreduce epilogue reset)"
    )


def test_mixing_ring_and_mesh_barrier_protocols_on_one_signal_is_rejected():
    """Ring's signal is [2*(NR-1), NR] (one row per round); mesh's is [NR, 1]
    (one cell per rank). Sharing one buffer between the two is now a plain
    shape mismatch rather than a generation-table protocol conflict."""
    SIZE = _RING_ALLREDUCE_SIZE
    nr = _RING_ALLREDUCE_NRANKS
    total_rounds = 2 * (nr - 1)

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def ring_then_barrier(
            self,
            data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[total_rounds, nr], pl.INT32]],
        ) -> pld.DistributedTensor[[total_rounds, nr], pl.INT32]:
            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, mode="ring")
            signal = pld.tensor.barrier(signal)
            return signal

    with pytest.raises(ValueError, match=r"signal shape\[1\] must be 1"):
        passes.lower_composite_ops()(Before)


def _build_barrier_in_loop_program():
    nr = _PROTOCOL_NRANKS

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def loop_step(
            self,
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[nr, 1], pl.INT32]:
            for _ in pl.range(2):
                signal = pld.tensor.barrier(signal)
            return signal

    return Before


def _build_broadcast_in_loop_program():
    SIZE = _PROTOCOL_SIZE
    nr = _PROTOCOL_NRANKS

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def loop_step(
            self,
            data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
            for _ in pl.range(2):
                data = pld.tensor.broadcast(data, signal, root=0)
            return data

    return Before


def _build_allgather_in_loop_program():
    SIZE = _PROTOCOL_SIZE
    nr = _PROTOCOL_NRANKS

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def loop_step(
            self,
            inp: pl.Tensor[[1, SIZE], pl.FP32],
            data: pl.InOut[pld.DistributedTensor[[nr, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[nr, SIZE], pl.FP32]:
            for _ in pl.range(2):
                data = pld.tensor.allgather(inp, data, signal)
            return data

    return Before


def _build_all_to_all_in_loop_program():
    SIZE = _PROTOCOL_SIZE
    nr = _PROTOCOL_NRANKS

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def loop_step(
            self,
            inp: pl.Tensor[[nr, SIZE], pl.FP32],
            data: pl.InOut[pld.DistributedTensor[[nr, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[nr, SIZE], pl.FP32]:
            for _ in pl.range(2):
                data = pld.tensor.all_to_all(inp, data, signal)
            return data

    return Before


def _build_reduce_scatter_in_loop_program():
    SIZE = _PROTOCOL_SIZE
    nr = _PROTOCOL_NRANKS

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def loop_step(
            self,
            data: pl.InOut[pld.DistributedTensor[[nr, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[nr, SIZE], pl.FP32]:
            for _ in pl.range(2):
                data = pld.tensor.reduce_scatter(data, signal, op=pld.ReduceOp.Sum)
            return data

    return Before


_IN_LOOP_BUILDERS = {
    "barrier": _build_barrier_in_loop_program,
    "broadcast": _build_broadcast_in_loop_program,
    "allgather": _build_allgather_in_loop_program,
    "all_to_all": _build_all_to_all_in_loop_program,
    "reduce_scatter": _build_reduce_scatter_in_loop_program,
}


_IN_LOOP_EXPECTED = {
    "barrier": [1],
    "broadcast": [1],
    "allgather": [1],
    "all_to_all": [1],
    "reduce_scatter": [1, 2],
}


@pytest.mark.parametrize("collective", sorted(_IN_LOOP_BUILDERS))
def test_collective_in_for_loop_now_succeeds(collective):
    """Collectives are legal inside for/while/if now.

    Each call is a self-contained, stateless cycle starting from all-zero, so
    the compiler lowers the loop body's collective call once and the same
    compile-time expected values are safely reused on every runtime iteration
    — unlike the old compile-time generation scheme, which had no fixed
    generation for a dynamic trip count to wait for.
    """
    Before = _IN_LOOP_BUILDERS[collective]()
    After = passes.lower_composite_ops()(Before)
    assert _static_wait_expectations(After) == _IN_LOOP_EXPECTED[collective]


def test_unrolled_loop_collective_restarts_each_call():
    """``pl.unroll`` still produces straight-line back-to-back calls.

    ``UnrollLoops`` runs before ``LowerCompositeOps`` in the default pipeline,
    so a compile-time trip count becomes 3 independent calls on one signal —
    each restarting at generation 1, since the self-clearing epilogue resets
    the signal between them.
    """
    nr = _PROTOCOL_NRANKS

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def barrier_unrolled(
            self,
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[nr, 1], pl.INT32]:
            for _ in pl.unroll(3):
                signal = pld.tensor.barrier(signal)
            return signal

    After = passes.lower_composite_ops()(passes.unroll_loops()(Before))
    assert _static_wait_expectations(After) == [1, 1, 1]


def test_stateless_signal_round_trip_across_many_calls():
    """A dynamic (non-unrolled) loop issuing many barrier calls on one signal
    compiles to exactly one barrier + epilogue reset, reused at runtime for
    every iteration — proof that the protocol needs no per-iteration or
    per-call compile-time state.
    """
    nr = _PROTOCOL_NRANKS

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def loop_step(
            self,
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[nr, 1], pl.INT32]:
            for _ in pl.range(5):
                signal = pld.tensor.barrier(signal)
            return signal

    After = passes.lower_composite_ops()(Before)
    calls = _collect_barrier_calls(After)
    assert len(calls.waits) == 1, (
        "the loop body's barrier must be lowered exactly once, regardless of trip count"
    )
    expected = calls.waits[0].args[2]
    assert isinstance(expected, ir.ConstInt)
    assert expected.value == 1


def test_epilogue_emits_negative_atomic_add():
    """Every collective's final notify is its self-clearing epilogue reset:

    an ``AtomicAdd`` of a negated credit total — either ``Neg(wrapped)`` for
    runtime expressions, or ``ConstInt(negative)`` for compile-time constants
    (the lowering helper folds ``Neg(ConstInt(N))`` to ``ConstInt(-N)`` so
    the PyPTO printer→parser roundtrip stays stable).
    """
    for collective, (build, _) in sorted(_BACK_TO_BACK_CASES.items()):
        After = passes.lower_composite_ops()(build())
        notifies = _collect_barrier_calls(After).notifies
        assert notifies, f"{collective} emitted no notify"
        last_notify = notifies[-1]
        assert last_notify.kwargs["op"] == int(pld.NotifyOp.AtomicAdd), (
            f"{collective} epilogue must notify with AtomicAdd"
        )
        value = last_notify.args[3]
        is_negative = isinstance(value, ir.Neg) or (isinstance(value, ir.ConstInt) and value.value < 0)
        assert is_negative, f"{collective} epilogue must carry a negative value, got {type(value)}"


def test_ring_allreduce_epilogue_resets_every_row():
    """Ring's epilogue must reset every one of the signal's rows, not just a
    single cell — each round credited a distinct row.
    """
    SIZE = _RING_ALLREDUCE_SIZE
    nr = _RING_ALLREDUCE_NRANKS
    total_rounds = 2 * (nr - 1)

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def reduce_once(
            self,
            data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[total_rounds, nr], pl.INT32]],
        ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, mode="ring")
            return data

    After = passes.lower_composite_ops()(Before)
    notifies = _collect_barrier_calls(After).notifies
    # The epilogue resets are the AtomicAdd notifies whose value is negative
    # (either Neg(wrapped) for runtime expressions, or ConstInt(negative) when
    # the lowering helper folds Neg(ConstInt(N)) to ConstInt(-N) for roundtrip
    # stability). Every earlier round-barrier notify uses a plain +1 ConstInt.
    epilogue_notifies = [
        call
        for call in notifies
        if isinstance(call.args[3], ir.Neg)
        or (isinstance(call.args[3], ir.ConstInt) and call.args[3].value < 0)
    ]
    assert epilogue_notifies, "expected at least one epilogue reset notify"
    # Every epilogue notify targets a 2-element [row, rank] offset tuple (the
    # 2D signal overload), confirming the reset is row-indexed rather than a
    # single [rank, 0] cell.
    for notify in epilogue_notifies:
        offsets = notify.args[2]
        assert isinstance(offsets, ir.MakeTuple)
        assert len(offsets.elements) == 2


class _StageShapeCollector(ir.IRVisitor):
    """Record the static shape of every ``tile.create`` Call encountered."""

    def __init__(self) -> None:
        super().__init__()
        self.shapes: list[tuple[int, ...]] = []

    def visit_call(self, op: ir.Call) -> None:
        if op.op.name == _ir_core.get_op("tile.create").name and op.args:
            shape = op.args[0]
            if isinstance(shape, ir.MakeTuple):
                dims = [d.value for d in shape.elements if isinstance(d, ir.ConstInt)]
                if len(dims) == len(shape.elements):
                    self.shapes.append(tuple(dims))
        super().visit_call(op)


def _stage_tile_shapes(prog) -> list[tuple[int, ...]]:
    collector = _StageShapeCollector()
    collector.visit_program(prog)
    return collector.shapes


def _expected_chunk_cols(size: int, chunk_elements: int = 4096, alignment: int = 8) -> int:
    """Mirrors ``MakeCollectiveStageShape``'s column pick: a short extent
    rounds DOWN to the nearest ``alignment``-element width — the stage is a
    literal pld.tile.put/get bounce buffer and can never exceed the transfer
    (ValidateStageFitsTransfer), so alignment can only come from shrinking it,
    never padding past ``size`` — while anything at or past the chunk budget
    takes the full chunk width. Only meaningful for ``size >= alignment``; a
    shorter transfer has no valid aligned width that still fits within it.
    """
    if size >= chunk_elements:
        return chunk_elements
    if size >= alignment:
        return (size // alignment) * alignment
    return size


@pytest.mark.parametrize("size", [17, 64, 65537])
def test_broadcast_stage_tile_is_capped_to_one_chunk(size):
    """The broadcast staging tile is a bounded bounce buffer, not a copy of the
    transfer: pld.tile.get slides the full extent through it, so a large SIZE
    must not scale the tile (a [1, 65537] FP32 stage is 256 KiB and overflows UB).
    A short, non-tile-aligned SIZE (17) must round DOWN to a 32-byte-aligned
    column width (never up -- the stage can never exceed the transfer) instead
    of reserving that exact odd byte count.
    """
    nr = 2

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def broadcast_step(
            self,
            data: pl.InOut[pld.DistributedTensor[[1, size], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[1, size], pl.FP32]:
            data = pld.tensor.broadcast(data, signal, root=0)
            return data

    After = passes.lower_composite_ops()(Before)
    # 16 KiB budget / 4 B per FP32 = 4096 elements.
    assert (1, _expected_chunk_cols(size)) in _stage_tile_shapes(After)


def test_broadcast_accepts_dynamic_target_shape():
    """The stage no longer derives from the target's static extent, so a dynamic
    trailing dim lowers instead of tripping "broadcast target shape must be static".
    """
    nr = 2
    n = pl.dynamic("BROADCAST_DYNAMIC_N")

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def broadcast_step(
            self,
            data: pl.InOut[pld.DistributedTensor[[1, n], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[1, n], pl.FP32]:
            data = pld.tensor.broadcast(data, signal, root=0)
            return data

    # A dynamic dimension that appears only on DistributedTensor is not yet
    # self-contained in Python printer roundtrips. Keep pass verification, but
    # skip the unrelated RoundtripInstrument limitation (same workaround as
    # test_allreduce_dynamic_mesh_lowering_reaches_pto_codegen).
    from pypto.pypto_core import passes as _core_passes  # noqa: PLC0415

    ctx = _core_passes.PassContext(
        [_core_passes.VerificationInstrument(_core_passes.VerificationMode.BEFORE_AND_AFTER)]
    )
    with ctx:
        After = passes.lower_composite_ops()(Before)

    assert "pld.tensor.broadcast" not in set(_collect_op_names(After))
    # A dynamic extent takes the full chunk bound.
    assert (1, 4096) in _stage_tile_shapes(After)


def test_broadcast_stage_row_product_saturates_without_overflow():
    """Huge static leading dimensions saturate at the row budget safely."""
    nr = 2
    huge = 1 << 62

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def broadcast_step(
            self,
            data: pl.InOut[pld.DistributedTensor[[huge, 4, 64], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[huge, 4, 64], pl.FP32]:
            return pld.tensor.broadcast(data, signal, root=0)

    After = passes.lower_composite_ops()(Before)
    # 4096 FP32 elements / 64 columns = 64 stage rows.
    assert (64, 64) in _stage_tile_shapes(After)


@pytest.mark.parametrize("size", [17, 64, 65537])
def test_allgather_stage_tile_is_capped_to_one_chunk(size):
    """Same cap on the allgather push stage; chunk_shape stays the transfer extent.
    A short, non-tile-aligned SIZE (17) must round DOWN to a 32-byte-aligned
    column width (never up -- the stage can never exceed the transfer) instead
    of reserving that exact odd byte count.
    """
    nr = 2

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def gather_step(
            self,
            inp: pl.Tensor[[1, size], pl.FP32],
            data: pl.InOut[pld.DistributedTensor[[nr, size], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[nr, size], pl.FP32]:
            result = pld.tensor.allgather(inp, data, signal)
            return result

    After = passes.lower_composite_ops()(Before)
    assert (1, _expected_chunk_cols(size)) in _stage_tile_shapes(After)


@pytest.mark.parametrize(
    "size,expected_cols",
    [
        (17, 17),  # below one 32-byte carrier row: retain the short transfer extent
        (33, 32),  # floor to one 32-byte carrier row
        (65536, 16384),  # one 16-KiB chunk contains 16384 byte carriers
    ],
)
@pytest.mark.parametrize("dtype", [pl.fp4e2m1x2, pl.fp4e1m2x2])
def test_allgather_fp4_stage_uses_carrier_storage_width(size, expected_cols, dtype):
    """A 16-KiB stage stores 16384 byte carriers of either packed format."""
    nr = 2

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def gather_step(
            self,
            inp: pl.Tensor[[1, size], dtype],
            data: pl.InOut[pld.DistributedTensor[[nr, size], dtype]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[nr, size], dtype]:
            return pld.tensor.allgather(inp, data, signal)

    After = passes.lower_composite_ops()(Before)
    assert (1, expected_cols) in _stage_tile_shapes(After)


@pytest.mark.parametrize("size", [17, 64, 65537])
def test_all_to_all_v_stage_tile_is_capped_to_one_chunk(size):
    """Same cap on the all_to_all_v per-destination push stage — a 2D budget
    trade-off, unlike the ``[1, SIZE]`` stage the other siblings use: rows
    (MAX_RECV) shrink once the chosen column width alone saturates the chunk
    byte budget (``MakeCollectiveStageShape``'s ``rows_budget = chunk_elements
    // cols_val``). A short, non-tile-aligned SIZE (17) must also round its
    column width DOWN to a 32-byte-aligned count, same as the other siblings.

    all_to_all_v's own divisibility constraint stays a compile-time
    ``[MAX_RECV, SIZE]`` (deliberately not relaxed — see Correction 3), but it
    shares the same per-destination staging-tile bug as allgather/broadcast/
    all_to_all: before this fix the stage was sized directly from ``SIZE``, so
    a ``[MAX_RECV, 65537]`` FP32 stage still reserved 256 KiB and overflowed UB.
    """
    # 16 KiB budget / 4 B per FP32 = 4096 elements — mirrors MakeCollectiveStageShape's
    # row/col trade-off exactly, rather than assuming rows stays fixed at MAX_RECV.
    chunk_elements = 4096
    cols = _expected_chunk_cols(size, chunk_elements=chunk_elements)
    rows = min(_AAV_MAX_RECV, max(1, chunk_elements // cols))

    After = passes.lower_composite_ops()(_build_all_to_all_v_before(size=size))
    assert (rows, cols) in _stage_tile_shapes(After)


_OP_TILE_SELECT = ir.get_op("tile.select").name
_OP_TILE_SEL = ir.get_op("tile.sel").name
_OP_TILE_SELS = ir.get_op("tile.sels").name
_OP_TILE_CMPS = ir.get_op("tile.cmps").name
_OP_TILE_CMP = ir.get_op("tile.cmp").name
_OP_TILE_FULL = ir.get_op("tile.full").name
_OP_TILE_CREATE = ir.get_op("tile.create").name


def _build_select_before(*, rows=16, cols=128, dtype=pl.FP32, batch=None, form="mask-tile-scalar"):
    """A one-``tile.select`` InCore program in each of the operand forms.

    ``batch`` prepends a leading axis, giving rank-3 operands; leaving it None
    keeps everything 2D. The body cannot branch on ``form`` -- the DSL parser has
    no way to capture a ``str`` closure variable -- so each form gets its own
    program and the caller picks one by name.
    """
    # LowerCompositeOps rewrites statement-level calls; in the real pipeline
    # FlattenCallExpr (pass 06) has already bound every nested call by then, so
    # these programs bind their intermediates the same way.
    mask_cols = ((cols + 7) // 8 + 31) // 32 * 32
    shape = [rows, cols] if batch is None else [batch, rows, cols]
    mask_shape = [rows, mask_cols] if batch is None else [batch, rows, mask_cols]
    zeros = [0] * len(shape)

    @pl.program
    class MaskTileScalar:
        @pl.function(type=pl.FunctionType.InCore)
        def main_incore_0(
            self, src: pl.Tensor[shape, dtype], out: pl.Out[pl.Tensor[shape, dtype]]
        ) -> pl.Tensor[shape, dtype]:
            tv: pl.Tile[shape, dtype] = pl.load(src, zeros, shape)
            mask: pl.Tile[mask_shape, pl.UINT8] = pl.tile.cmps(tv, 0, cmp_type=4)
            selected: pl.Tile[shape, dtype] = pl.tile.select(mask, tv, 1)
            return pl.store(selected, zeros, out)

        @pl.function
        def main(self, src: pl.Tensor[shape, dtype]) -> pl.Tensor[shape, dtype]:
            out = pl.create_tensor(shape, dtype=dtype)
            return self.main_incore_0(src, out)

    @pl.program
    class MaskScalarTile:
        @pl.function(type=pl.FunctionType.InCore)
        def main_incore_0(
            self, src: pl.Tensor[shape, dtype], out: pl.Out[pl.Tensor[shape, dtype]]
        ) -> pl.Tensor[shape, dtype]:
            tv: pl.Tile[shape, dtype] = pl.load(src, zeros, shape)
            mask: pl.Tile[mask_shape, pl.UINT8] = pl.tile.cmps(tv, 0, cmp_type=4)
            selected: pl.Tile[shape, dtype] = pl.tile.select(mask, 1, tv)
            return pl.store(selected, zeros, out)

        @pl.function
        def main(self, src: pl.Tensor[shape, dtype]) -> pl.Tensor[shape, dtype]:
            out = pl.create_tensor(shape, dtype=dtype)
            return self.main_incore_0(src, out)

    @pl.program
    class MaskTileTile:
        @pl.function(type=pl.FunctionType.InCore)
        def main_incore_0(
            self, src: pl.Tensor[shape, dtype], out: pl.Out[pl.Tensor[shape, dtype]]
        ) -> pl.Tensor[shape, dtype]:
            tv: pl.Tile[shape, dtype] = pl.load(src, zeros, shape)
            mask: pl.Tile[mask_shape, pl.UINT8] = pl.tile.cmp(tv, tv, cmp_type=4)
            selected: pl.Tile[shape, dtype] = pl.tile.select(mask, tv, tv)
            return pl.store(selected, zeros, out)

        @pl.function
        def main(self, src: pl.Tensor[shape, dtype]) -> pl.Tensor[shape, dtype]:
            out = pl.create_tensor(shape, dtype=dtype)
            return self.main_incore_0(src, out)

    return {
        "mask-tile-scalar": MaskTileScalar,
        "mask-scalar-tile": MaskScalarTile,
        "mask-tile-tile": MaskTileTile,
    }[form]


def _select_scratch_shapes(prog):
    """(rows, cols, dtype) of every ``tile.create`` result in the program."""
    shapes = []

    class Collector(ir.IRVisitor):
        def visit_call(self, op: ir.Call) -> None:
            if op.op.name == _OP_TILE_CREATE and isinstance(op.type, ir.TileType):
                dims = [d.value for d in op.type.shape if isinstance(d, ir.ConstInt)]
                shapes.append((tuple(dims), op.type.dtype))
            super().visit_call(op)

    Collector().visit_program(prog)
    return shapes


@pytest.mark.parametrize(
    ("form", "expected_select_op", "materializes_scalar"),
    [
        ("mask-tile-scalar", _OP_TILE_SELS, False),
        ("mask-scalar-tile", _OP_TILE_SEL, True),
        ("mask-tile-tile", _OP_TILE_SEL, False),
    ],
)
def test_tile_select_lowers_to_the_matching_pto_form(form, expected_select_op, materializes_scalar):
    """Each operand form picks its one-instruction PTO counterpart where one exists.

    ``dst = mask ? src : scalar`` is exactly TSELS. A scalar on the *true* side
    has no TSELS form, so the scalar is materialized with ``tile.full`` and the
    selection becomes TSEL.
    """
    After = passes.lower_composite_ops()(_build_select_before(form=form))
    names = _collect_op_names(After)

    assert _OP_TILE_SELECT not in names
    assert expected_select_op in names
    assert (_OP_TILE_FULL in names) == materializes_scalar
    # The scratch operand tile.select does not carry is synthesized here.
    assert _OP_TILE_CREATE in names


@pytest.mark.parametrize("form", ["mask-tile-scalar", "mask-scalar-tile", "mask-tile-tile"])
def test_tile_select_never_synthesizes_a_compare(form):
    """The condition is already the mask both TSEL and TSELS take.

    `tile.select` accepts only the packed predicate mask, so the lowering reuses
    it verbatim and the compare count is unchanged. Asserting on the *delta*
    rather than the total keeps this sharp: each program already contains exactly
    one compare, so a total-count assertion would still hold if the lowering
    re-derived a mask it had been handed.
    """
    Before = _build_select_before(form=form)

    def compares(prog):
        names = _collect_op_names(prog)
        return names.count(_OP_TILE_CMPS) + names.count(_OP_TILE_CMP)

    After = passes.lower_composite_ops()(Before)

    assert compares(After) == compares(Before)


def test_tile_select_keeps_a_narrowed_tail_on_a_materialized_scalar_branch():
    """The materialized branch must carry the tail of the branch it stands in for.

    ``tile.full`` stamps its result fully valid and ``tile.sel`` reads the result's
    valid extents from its ``lhs``, so a scalar on the *true* side would otherwise
    widen a tail-narrowed select back to the full tile.
    """
    rows, cols, valid_cols = 16, 128, 100
    span = ir.Span.unknown()
    view = ir.TileView(valid_shape=[rows, valid_cols], stride=[], start_offset=None)
    src = ir.Var("src", ir.TileType([rows, cols], DataType.FP32, tile_view=view), span)
    mask = _ir_ops_tile.cmps(src, 0.0, cmp_type=4)
    # Scalar on the true side: no TSELS form, so this takes the tile.full path.
    selected = _ir_ops_tile.select(mask, 0.0, src)
    body = ir.SeqStmts(
        [
            ir.AssignStmt(ir.Var("m", mask.type, span), mask, span),
            ir.AssignStmt(ir.Var("o", selected.type, span), selected, span),
        ],
        span,
    )
    Before = ir.Program([ir.Function("f", [src], [], body, span)], "f", span)

    After = passes.lower_composite_ops()(Before)
    names = _collect_op_names(After)
    assert _OP_TILE_SELECT not in names
    assert _OP_TILE_FULL in names

    full_valids = []

    class Collector(ir.IRVisitor):
        def visit_call(self, op: ir.Call) -> None:
            if op.op.name == _OP_TILE_FULL and isinstance(op.type, ir.TileType):
                valid = op.type.get_effective_tile_view().valid_shape
                full_valids.append([d.value for d in valid if isinstance(d, ir.ConstInt)])
            super().visit_call(op)

    Collector().visit_program(After)
    assert full_valids == [[rows, valid_cols]]


@pytest.mark.parametrize("form", ["mask-tile-scalar", "mask-scalar-tile", "mask-tile-tile"], ids=lambda f: f)
@pytest.mark.parametrize("enabled", [None, False])
def test_tile_select_survives_the_default_pipeline(form, ascend_backend, enabled):
    """Every operand form reaches the end of the pipeline, not just this pass.

    `LowerCompositeOps` runs at slot 13 and `FlattenTileNdTo2D` at 14, so an
    operand shape this rule emits has to be one the rest of the pipeline accepts.
    Checking this pass in isolation is not enough -- the rank-3 case below lowers
    cleanly here and only the full run proves the flattener takes what it emits.
    """
    options = {} if enabled is None else {"enable_buffer_ir": enabled}
    with passes.PassContext([], **options):
        manager = PassManager.get_strategy(OptimizationStrategy.Default)
        optimized = manager.run_passes(_build_select_before(form=form))
    names = _collect_op_names(optimized)

    assert _OP_TILE_SELECT not in names
    # Supported FP32 composite selections now reach Buffer IR by default;
    # disabling Buffer keeps the original Tile lowering contract observable.
    use_buffer = enabled is not False and ascend_backend == BackendType.Ascend910
    stage = ir.FunctionIRStage.Buffer if use_buffer else ir.FunctionIRStage.Functional
    kernels = [f for f in optimized.functions.values() if ir.is_incore_type(f.func_type)]
    assert kernels and all(f.ir_stage == stage for f in kernels)
    dialect = "buffer" if use_buffer else "tile"
    suffix = "sels" if form == "mask-tile-scalar" else "sel"
    assert ir.get_op(f"{dialect}.{suffix}").name in names


@pytest.mark.parametrize("form", ["mask-tile-scalar", "mask-scalar-tile", "mask-tile-tile"], ids=lambda f: f)
def test_tile_select_rank_3_falls_back_to_tsel_and_survives_the_pipeline(
    form, default_pass_manager, ascend_backend
):
    """A rank-3 select routes around TSELS's rank-2 limit and still flattens.

    `DeduceTileSelsType` hard-requires rank 2 (its mask-coverage arithmetic
    indexes ``valid_shape[0]`` / ``[1]`` directly), and this pass runs *before*
    `FlattenTileNdTo2D`, so ND is still ND here. The rule therefore declines
    TSELS for ND and uses ``tile.full`` + ``tile.sel``, neither of which
    restricts rank, leaving the flattener to collapse the result.

    Asserting through the **full** pipeline is the point: the materialized
    ``tile.full`` is re-typed with the other branch's view, and only a complete
    run proves `FlattenTileNdTo2D` accepts that hand-typed call.
    """
    optimized = default_pass_manager.run_passes(_build_select_before(batch=2, form=form))
    names = _collect_op_names(optimized)

    assert _OP_TILE_SELECT not in names
    # TSELS is rank-2 only, so every ND form lands on TSEL.
    assert _OP_TILE_SELS not in names
    assert _OP_TILE_SEL in names


@pytest.mark.parametrize(
    ("ascend_backend", "expected_scratch"),
    [
        (BackendType.Ascend910, ((1, 128), pl.FP16)),
        (BackendType.Ascend950, ((1, 32), pl.UINT8)),
    ],
    indirect=["ascend_backend"],
    ids=["a2a3", "a5"],
)
def test_tile_select_takes_the_tsels_scratch_geometry_from_the_backend(ascend_backend, expected_scratch):
    """A2/A3 sizes the TSELS scratch against one complete physical source row, in
    the source dtype; A5 uses one fixed 32-byte block."""
    After = passes.lower_composite_ops()(_build_select_before(cols=128, dtype=pl.FP16))

    assert _OP_TILE_SELS in _collect_op_names(After)
    assert expected_scratch in _select_scratch_shapes(After)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910], indirect=True, ids=["a2a3"])
def test_tile_select_rejects_8bit_on_a2a3_where_no_instruction_exists(ascend_backend):
    """A2/A3 has no 8-bit select at all, so say so instead of emitting dead IR.

    `pto.tsels`, `pto.tsel`, and the `pto.texpands` behind `tile.full` all start
    at 16 bits on this arch, so the TSELS-ineligible fallback cannot carry 8-bit
    either. Without this the pass emitted a lowering ptoas rejected much later
    with `expects A2/A3 texpands dst element type to be i16/i32/f16/bf16/f32`.
    """
    with pytest.raises(ValueError, match=r"cannot select int8 values on backend 'a2a3'"):
        passes.lower_composite_ops()(_build_select_before(dtype=pl.INT8, form="mask-scalar-tile"))


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True, ids=["a5"])
def test_tile_select_keeps_8bit_on_tsels_on_a5(ascend_backend):
    """A5 is the only arch with an 8-bit select, and it goes straight to TSELS.

    The A2/A3 counterpart is not "the same program via the fallback" -- that arch
    has no 8-bit form for `tsel` or `texpands` either, so there is nothing to
    fall back to; see the rejection test above.
    """
    After = passes.lower_composite_ops()(_build_select_before(dtype=pl.INT8))
    names = _collect_op_names(After)

    assert _OP_TILE_SELS in names
    assert _OP_TILE_FULL not in names
    assert ((1, 32), pl.UINT8) in _select_scratch_shapes(After)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910, BackendType.Ascend950], indirect=True)
def test_tile_select_bf16_uses_registered_tsel_fallback(ascend_backend):
    """Neither TSELS implementation accepts BF16; a scalar must be materialized."""
    after = passes.lower_composite_ops()(_build_select_before(dtype=pl.BF16))
    names = _collect_op_names(after)
    assert ir.get_op("tile.sels").name not in names
    assert ir.get_op("tile.sel").name in names
    assert ir.get_op("tile.full").name in names
    target = backend.get_backend_instance(backend.get_backend_type())
    plan = target.plan_op_scratch("tile.sel", DataType.BF16)
    assert plan is not None and plan.spec is not None
    assert ((plan.spec.rows, plan.spec.cols), plan.spec.dtype) in _select_scratch_shapes(after)


# ---------------------------------------------------------------------------
# pld.tensor.allgather over a runtime extent
#
# The InCore allgather deducer compares ``input.shape[1]`` with ``target.shape[1]``
# structurally rather than requiring a compile-time constant, so one symbol shared
# by both sides is expected to satisfy it. Nothing tested that: the allgather
# coverage was static-only (``test_allgather_stage_tile_is_capped_to_one_chunk``),
# while allreduce and broadcast each already had a dynamic counterpart.
# ---------------------------------------------------------------------------

_ALLGATHER_DYNAMIC_NR = 2


def _run_default_pipeline(pm, program):
    """Run the production Default strategy with pass verification.

    A dynamic dimension that appears only on ``DistributedTensor`` is not yet
    self-contained in Python printer roundtrips, so the global RoundtripInstrument
    is replaced with a before/after verification instrument -- the same workaround
    ``test_allreduce_dynamic_mesh_lowering_reaches_pto_codegen`` and
    ``test_broadcast_accepts_dynamic_target_shape`` already rely on.
    """
    from pypto.pypto_core import passes as _core_passes  # noqa: PLC0415

    ctx = _core_passes.PassContext(
        [_core_passes.VerificationInstrument(_core_passes.VerificationMode.BEFORE_AND_AFTER)]
    )
    with ctx:
        return pm.run_passes(program)


def test_allgather_accepts_runtime_transfer_extent(default_pass_manager, ascend_backend):
    """An InCore allgather over a runtime transfer extent reaches PTO codegen.

    Written in the re-viewed-window form rather than as a bare symbolic target,
    because that is what a caller actually needs: the rail declares a
    ``[TP * width, D]`` window and views it as ``[TP, width * D]``, where
    ``width`` is known only at run time (``attention_tp.py::decode_tp_input_all_gather``).
    Routing it through ``tensor.view`` still covers the plain symbolic-extent case,
    since the view's trailing dim is the same symbol product the deducer compares,
    and additionally pins that the view keeps its window binding.
    """
    d = 64
    nr = _ALLGATHER_DYNAMIC_NR
    w = pl.dynamic("ALLGATHER_RUNTIME_W")

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def gather_step(
            self,
            inp: pl.Tensor[[1, w * d], pl.BF16],
            data: pl.InOut[pld.DistributedTensor[[nr * w, d], pl.BF16]],
            signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[nr, w * d], pl.BF16]:
            viewed = pl.tensor.view(data, [nr, w * d])
            result = pld.tensor.allgather(inp, viewed, signal)
            return result

    After = _run_default_pipeline(default_pass_manager, Before)

    # A runtime extent takes the full chunk bound rather than a rounded-down
    # width: 16 KiB / 2 B per BF16 element.
    assert (1, 8192) in _stage_tile_shapes(After)
    assert "pld.tensor.allgather" not in set(_collect_op_names(After))
    # The lowering is push-based; nothing pulls.
    assert _OP_PLD_TILE_REMOTE_LOAD not in set(_collect_op_names(After))

    from pypto import codegen  # noqa: PLC0415

    func = After.get_function("gather_step")
    assert func is not None
    single = ir.Program([func], func.name, After.span)
    mlir = codegen.PTOCodegen().generate(single)

    # The runtime extent survives the view and reaches the transfer: source and
    # peer destination both carry a dynamic extent, the bounce stage is bounded
    # with a dynamic valid extent, and `tput` still targets the original window
    # rather than a fresh buffer.
    remote_put = next(line for line in mlir.splitlines() if "pto.comm.tput" in line)
    assert len(re.findall(r"1x\?xbf16", remote_put)) == 2, remote_put
    assert "cols=8192" in remote_put, remote_put
    assert "v_row=?" in remote_put and "v_col=?" in remote_put, remote_put

    # Every loop in the emission is a rank loop, not a chunk loop: the transfer is
    # a single `tput` per peer over the whole runtime extent, so all of the loops
    # share one bound -- the rank count. A chunk loop would add a distinct second
    # bound. Assert it that way rather than against a specific SSA name, which
    # shifts with the program's value numbering.
    loop_bounds = re.findall(r"scf\.for [^=]+= %c0_index to (%\w+) step", mlir)
    assert loop_bounds, mlir
    assert len(set(loop_bounds)) == 1, loop_bounds


# A composite collective inside a multi-block SPMD launch is rejected: each of
# the N blocks would repeat the whole collective and desync the barrier credits.

_SPMD_S = _ALLREDUCE_SIZE
_SPMD_NR = _ALLREDUCE_NRANKS
_SPMD_KERNEL = f"""
    @pl.function(type=pl.FunctionType.InCore)
    def reduce_step(
        self,
        inp: pl.Tensor[[1, {_SPMD_S}], pl.FP32],
        out: pl.Out[pl.Tensor[[1, {_SPMD_S}], pl.FP32]],
        data: pl.InOut[pld.DistributedTensor[[1, {_SPMD_S}], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[{_SPMD_NR}, 1], pl.INT32]],
    ) -> pl.Tensor[[1, {_SPMD_S}], pl.FP32]:
        local = pl.load(inp, [0, 0], [1, {_SPMD_S}])
        data = pl.store(local, [0, 0], data)
        data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
        acc = pl.load(data, [0, 0], [1, {_SPMD_S}])
        return pl.store(acc, [0, 0], out)
"""
_SPMD_CALL = "self.reduce_step(inp, out, data, signal)"


def _spmd_program(body: str, params: str = "", orch_kwargs: str = "", kernels: str = ""):
    """An orchestration ``main`` whose ``body`` (8-space indented) dispatches ``reduce_step``."""
    return pl.parse_program(f"""
import pypto.language as pl
import pypto.language.distributed as pld

@pl.program
class Prog:
{_SPMD_KERNEL}{kernels}
    @pl.function(type=pl.FunctionType.Orchestration{orch_kwargs})
    def main(
        self,
        inp: pl.Tensor[[1, {_SPMD_S}], pl.FP32],
        out: pl.Out[pl.Tensor[[1, {_SPMD_S}], pl.FP32]],
        data: pl.InOut[pld.DistributedTensor[[1, {_SPMD_S}], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[{_SPMD_NR}, 1], pl.INT32]],{params}
    ) -> pl.Tensor[[1, {_SPMD_S}], pl.FP32]:
{body}
        return out
""")


def _lower_through_composites(program):
    """Run the Default pipeline up to and including LowerCompositeOps (after the SPMD outlining)."""
    manager = PassManager(OptimizationStrategy.Default)
    stop = manager.pass_names.index("LowerCompositeOps")
    for pass_obj in manager.passes[: stop + 1]:
        pipeline = passes.PassPipeline()
        pipeline.add_pass(pass_obj)
        program = pipeline.run(program)
    return program


_SPMD_REJECTED = {
    "scope_dispatch": (f"        with pl.spmd(4):\n            out = {_SPMD_CALL}\n", "", "", "4 blocks"),
    "spmd_submit": (
        "        with pl.manual_scope():\n"
        "            out, _tid = pl.spmd_submit(self.reduce_step, inp, out, data, signal, core_num=4)\n",
        "",
        ", auto_scope=False",
        "4 blocks",
    ),
    "cluster_nested_spmd": (
        f"        with pl.cluster():\n            with pl.spmd(4):\n                out = {_SPMD_CALL}\n",
        "",
        "",
        "4 blocks",
    ),
    # The loop body is auto-outlined into an InCore kernel holding the composite itself.
    "spmd_for_loop_body": (
        f"""        for _ in pl.spmd(4):
            local = pl.load(inp, [0, 0], [1, {_SPMD_S}])
            data = pl.store(local, [0, 0], data)
            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            acc = pl.load(data, [0, 0], [1, {_SPMD_S}])
            out = pl.store(acc, [0, 0], out)
""",
        "",
        "",
        "4 blocks",
    ),
    # A runtime width cannot be proven to be 1.
    "runtime_width": (
        f"        with pl.spmd(n):\n            out = {_SPMD_CALL}\n",
        "\n        n: pl.Scalar[pl.INDEX],",
        "",
        "a runtime number of blocks",
    ),
    # The launched kernel holds no collective itself but calls one that does.
    "nested_incore_call": (
        "        with pl.spmd(4):\n            out = self.outer(inp, out, data, signal)\n",
        "",
        "",
        "4 blocks",
        f"""
    @pl.function(type=pl.FunctionType.InCore)
    def outer(
        self,
        inp: pl.Tensor[[1, {_SPMD_S}], pl.FP32],
        out: pl.Out[pl.Tensor[[1, {_SPMD_S}], pl.FP32]],
        data: pl.InOut[pld.DistributedTensor[[1, {_SPMD_S}], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[{_SPMD_NR}, 1], pl.INT32]],
    ) -> pl.Tensor[[1, {_SPMD_S}], pl.FP32]:
        out = {_SPMD_CALL}
        return out
""",
    ),
}


@pytest.mark.parametrize("case", list(_SPMD_REJECTED))
def test_composite_in_multi_block_spmd_launch_is_rejected(case):
    body, params, orch_kwargs, width, *kernels = _SPMD_REJECTED[case]
    with pytest.raises(ValueError, match=f"pld.tensor.allreduce runs inside an SPMD launch of {width}"):
        _lower_through_composites(_spmd_program(body, params, orch_kwargs, *kernels))


_SPMD_PLAIN_KERNEL = f"""
    @pl.function(type=pl.FunctionType.InCore)
    def plain_step(
        self,
        inp: pl.Tensor[[1, {_SPMD_S}], pl.FP32],
        out: pl.Out[pl.Tensor[[1, {_SPMD_S}], pl.FP32]],
    ) -> pl.Tensor[[1, {_SPMD_S}], pl.FP32]:
        x = pl.load(inp, [0, 0], [1, {_SPMD_S}])
        return pl.store(x, [0, 0], out)
"""


@pytest.mark.parametrize("width", [1, 4])
def test_composite_in_spmd_wrapper_body_is_rejected(width):
    """A collective in the wrapper body is dropped by codegen, so it is rejected at any width."""
    body = (
        f"        with pl.spmd({width}):\n"
        "            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)\n"
        "            out = self.plain_step(inp, out)\n"
    )
    with pytest.raises(ValueError, match="runs directly in the SPMD launch wrapper body"):
        _lower_through_composites(_spmd_program(body, "", "", _SPMD_PLAIN_KERNEL))


@pytest.mark.parametrize("width", [1, 4])
def test_composite_in_nested_cluster_wrapper_body_is_rejected(width):
    """The wrapper walk also follows a nested Group (cluster) body."""
    body = (
        f"        with pl.spmd({width}):\n"
        "            with pl.cluster():\n"
        "                data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)\n"
        "                out = self.plain_step(inp, out)\n"
    )
    with pytest.raises(ValueError, match="runs directly in the SPMD launch wrapper body"):
        _lower_through_composites(_spmd_program(body, "", "", _SPMD_PLAIN_KERNEL))


_SPMD_ACCEPTED = {
    # One block runs the collective once, exactly as an unlaunched kernel does.
    "single_block_spmd": f"        with pl.spmd(1):\n            out = {_SPMD_CALL}\n",
    "plain_dispatch": f"        out = {_SPMD_CALL}\n",
}


@pytest.mark.parametrize("case", list(_SPMD_ACCEPTED))
def test_composite_outside_a_multi_block_launch_is_lowered(case):
    lowered = _lower_through_composites(_spmd_program(_SPMD_ACCEPTED[case]))
    op_names = set(_collect_op_names(lowered))
    # Require the decomposition primitives, not just absence, so a deleted
    # collective cannot pass.
    assert "pld.tensor.allreduce" not in op_names
    missing = _ALLREDUCE_REQUIRED_OPS - op_names
    assert not missing, f"lowered IR missing expected ops: {missing}"


# The same rejection before OutlineClusterScopes, when the width is still on the
# raw SpmdScopeStmt rather than the dispatch.

_UNOUTLINED_SCOPE = f"        with pl.spmd({{width}}):\n            out = {_SPMD_CALL}\n"


def test_unoutlined_spmd_scope_rejects_a_composite_launched_from_it():
    program = _spmd_program(_UNOUTLINED_SCOPE.format(width=4))
    with pytest.raises(ValueError, match="pld.tensor.allreduce runs inside an SPMD launch of 4 blocks"):
        passes.lower_composite_ops()(program)


def test_unoutlined_spmd_scope_rejects_a_runtime_width():
    program = _spmd_program(
        "        with pl.spmd(n):\n" + f"            out = {_SPMD_CALL}\n",
        params="\n        n: pl.Scalar[pl.INDEX],",
    )
    with pytest.raises(ValueError, match="runs inside an SPMD launch of a runtime number of blocks"):
        passes.lower_composite_ops()(program)


_UNOUTLINED_OWN_BODY = (
    "        with pl.spmd({width}):\n"
    "            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)\n"
    "            out = self.plain_step(inp, out)\n"
)


def _inline_scope_program(width: int):
    """`for _ in pl.spmd(N):` with the collective inline — an InCore (kernel) body, not a wrapper."""
    s = _SPMD_S
    body = (
        f"        for _ in pl.spmd({width}):\n"
        f"            local = pl.load(inp, [0, 0], [1, {s}])\n"
        "            data = pl.store(local, [0, 0], data)\n"
        "            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)\n"
        f"            acc = pl.load(data, [0, 0], [1, {s}])\n"
        "            out = pl.store(acc, [0, 0], out)\n"
    )
    return _spmd_program(body)


def test_unoutlined_inline_incore_body_is_accepted_at_one_block():
    lowered = passes.lower_composite_ops()(_inline_scope_program(1))
    # Accepted at one block *and* actually lowered in place: that body becomes a
    # kernel after outlining, so the pass must lower it even pre-outline.
    assert "pld.tensor.allreduce" not in set(_collect_op_names(lowered))
    _lower_through_composites(_inline_scope_program(1))


def test_unoutlined_inline_incore_body_rejects_a_multi_block_launch():
    with pytest.raises(ValueError, match="pld.tensor.allreduce runs inside an SPMD launch of 4 blocks"):
        passes.lower_composite_ops()(_inline_scope_program(4))


def test_unoutlined_scope_width_outranks_a_spec_on_the_child_dispatch():
    """The scope width outranks a stale ``core_num=1`` on the child dispatch."""
    body = (
        "        with pl.spmd(4):\n"
        "            out = self.reduce_step(inp, out, data, signal, attrs={'core_num': 1})\n"
    )
    with pytest.raises(ValueError, match="runs inside an SPMD launch of 4 blocks"):
        passes.lower_composite_ops()(_spmd_program(body))


def test_outlined_child_spec_is_not_a_second_launch_site():
    """Outlining retains the inner call's ``core_num`` inside the wrapper body; it
    must not be scanned as a second launch, or a safe one-block launch is rejected."""
    body = (
        "        with pl.spmd(1):\n"
        "            out = self.reduce_step(inp, out, data, signal, attrs={'core_num': 4})\n"
    )
    lowered = _lower_through_composites(_spmd_program(body))
    assert "pld.tensor.allreduce" not in set(_collect_op_names(lowered))


def test_outlined_child_spec_of_one_does_not_mask_a_multi_block_launch():
    """The outer dispatch width wins; a retained ``core_num=1`` must not hide it."""
    body = (
        "        with pl.spmd(4):\n"
        "            out = self.reduce_step(inp, out, data, signal, attrs={'core_num': 1})\n"
    )
    with pytest.raises(ValueError, match="pld.tensor.allreduce runs inside an SPMD launch of 4 blocks"):
        _lower_through_composites(_spmd_program(body))


@pytest.mark.parametrize("width", [1, 4])
def test_unoutlined_spmd_scope_rejects_a_composite_in_its_own_body(width):
    """A collective in the scope's own body becomes the wrapper body — rejected at any width."""
    with pytest.raises(ValueError, match="runs directly in the SPMD launch wrapper body"):
        passes.lower_composite_ops()(
            _spmd_program(_UNOUTLINED_OWN_BODY.format(width=width), "", "", _SPMD_PLAIN_KERNEL)
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
