# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""PTO codegen tests for MX quantization operators."""

import re
import subprocess
from pathlib import Path

import pypto.language as pl
import pytest
from pypto import backend, codegen, ir, passes
from pypto.backend import BackendType
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.ir import IRBuilder
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.runtime import RunConfig

_TQUANT_MX_RAW = ir.get_op("tile.tquant_mx_raw").name
_TMOV_X2ZZ = ir.get_op("tile.tmov_x2zz").name


def _optimize(program):
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    return PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)


def _generate_mlir(program, planner=passes.MemoryPlanner.PYPTO):
    with passes.PassContext([], memory_planner=planner):
        optimized = _optimize(program)
    target = next(
        function for function in optimized.functions.values() if ir.is_incore_type(function.func_type)
    )
    return codegen.PTOCodegen().generate(
        ir.Program([target], target.name, optimized.span),
        emit_tile_addr=planner != passes.MemoryPlanner.PTOAS,
    )


def _assemble_a5(mlir, tmp_path):
    ptoas = find_ptoas_binary()
    if ptoas is None:
        pytest.skip("PTOAS is not installed")
    path = tmp_path / "kernel.pto"
    path.write_text(mlir)
    result = subprocess.run(
        [str(ptoas), "--pto-arch=a5", "--pto-level=level3", str(path), "-o", "-"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def _allocation_range(mlir, name_fragment):
    line = next(line for line in mlir.splitlines() if name_fragment in line and "pto.alloc_tile" in line)
    match = re.search(r"addr = %c(\d+)_i64.*dtype=([^,]+), rows=(\d+), cols=(\d+)", line)
    assert match is not None, line
    address, dtype, rows, cols = match.groups()
    element_bytes = {"i8": 1, "ui8": 1, "f16": 2, "bf16": 2, "f32": 4, "!pto.f4E2M1x2": 1}[dtype]
    return int(address), int(address) + int(rows) * int(cols) * element_bytes


class TestQuantMxCodegen:
    @pytest.mark.parametrize("dtype", [pl.FP8E4M3FN, pl.FP8E5M2])
    @pytest.mark.parametrize("axis", [0, 1])
    def test_explicit_tuple_storage_through_default_pipeline(self, dtype, axis):
        """Public builder placements survive normal lowering and PTO emission."""
        quant_shape = [32, 64] if axis == 1 else [64, 32]
        builder = IRBuilder()
        span = ir.Span.unknown()
        with builder.function("kernel", type=ir.FunctionType.InCore) as function:
            src = builder.func_arg("src", ir.TensorType([32, 64], pl.FP32))
            out = builder.func_arg("out", ir.TensorType(quant_shape, dtype), direction=ir.ParamDirection.Out)
            values = builder.let(
                "values", ir.op.tile.load(src, [0, 0], [32, 64], target_memory=ir.MemorySpace.Vec)
            )
            pair = builder.let(
                "pair",
                ir.bind_result_storage(
                    ir.op.tile.tquant_mx(values, group_axis=axis, dtype=dtype),
                    [ir.MemRef("quantized"), ir.MemRef("scale")],
                ),
            )
            payload = builder.let("payload", ir.TupleGetItemExpr(pair, 0, span))
            stored = builder.let("stored", ir.op.tile.store(payload, [0, 0], out))
            builder.return_type(stored.type)
            builder.return_stmt(stored)

        program = ir.Program([function.get_result()], "BoundQuant", span)
        mlir = _generate_mlir(program)
        assert "pto.tmov" in mlir
        assert ("pto.tquant.mx" in mlir) == (dtype == pl.FP8E4M3FN)
        if dtype == pl.FP8E5M2:
            assert "pto.tcvt" in mlir

    @pytest.mark.ptoas_compile
    def test_raw_dn_source_preserves_tuple_outputs(self, tmp_path):
        """Only the source needs materialization. Both outputs retain their own extents."""

        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                src: pl.Tensor[[64, 16], pl.FP32],
                out_quant: pl.Tensor[[16, 64], pl.INT8],
                out_exp: pl.Tensor[[16, 32], pl.UINT8],
            ):
                src_tile = pl.load(src, [0, 0], [64, 16], target_memory=pl.Mem.Vec)
                values = pl.tile.transpose_view(src_tile)
                amax = pl.tile.create([1, 32], pl.FP32)
                scaling = pl.tile.create([1, 32], pl.FP32)
                quant, exp = pl.tile.quant_mx_raw(values, amax, scaling, group_axis=1, canonical_axis1=True)
                pl.store(quant, [0, 0], out_quant)
                pl.store(exp, [0, 0], out_exp)

        mlir = _generate_mlir(Program)
        assert mlir.count("pto.ttrans ") == 1
        operation = next(line for line in mlir.splitlines() if "pto.tquant.mx" in line)
        assert "blayout=col_major" not in operation
        assert "dtype=i8, rows=16, cols=64" in operation
        assert "dtype=ui8, rows=16, cols=32, v_row=16, v_col=2" in operation
        assert mlir.count("pto.tstore ") == 2
        _assemble_a5(mlir, tmp_path)

    def test_fp4_raw_small_tile_codegen(self):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                src: pl.Tensor[[3, 64], pl.BF16],
                out: pl.Tensor[[3, 32], pl.FP4E2M1X2],
            ):
                values = pl.load(src, [0, 0], [3, 64])
                max_workspace = pl.tile.set_validshape(pl.tile.create([1, 128], pl.BF16), 1, 6)
                scaling_workspace = pl.tile.set_validshape(pl.tile.create([1, 128], pl.BF16), 1, 6)
                quant, _exp = pl.tile.quant_mx_raw(
                    values, max_workspace, scaling_workspace, group_axis=1, dtype=pl.FP4E2M1X2
                )
                pl.store(quant, [0, 0], out)

        mlir = _generate_mlir(Program)
        assert "quant_type MXFP4_E2M1" in mlir
        assert "dtype=!pto.f4E2M1x2, rows=3, cols=32, v_row=3, v_col=32" in mlir
        assert "dtype=ui8, rows=1, cols=32, v_row=1, v_col=6" in mlir

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize(
        ("dtype", "rows", "axis", "scratch_rows", "scratch_cols", "scale_cols", "algorithm"),
        [
            (pl.BF16, 3, 1, 1, 128, 16, "ocp"),
            (pl.BF16, 16, 1, 1, 128, 32, "ocp"),
            (pl.BF16, 16, 1, 1, 128, 128, "ocp"),
            (pl.BF16, 16, 1, 1, 64, 128, "nv"),
            (pl.FP16, 16, 1, 1, 64, 128, "nv"),
            (pl.FP32, 32, 1, 1, 64, 128, "ocp"),
            (pl.BF16, 64, 0, 3, 64, 64, "ocp"),
            (pl.BF16, 64, 0, 2, 96, 96, "ocp"),
            (pl.BF16, 64, 0, 1, 192, 224, "ocp"),
            (pl.BF16, 64, 0, 1, 224, 224, "ocp"),
            (pl.BF16, 16, 1, 2, 64, 32, "ocp"),
            (pl.BF16, 16, 1, 2, 64, 64, "ocp"),
        ],
    )
    def test_raw_workspace_geometry_assembles(
        self, dtype, rows, axis, scratch_rows, scratch_cols, scale_cols, algorithm, tmp_path
    ):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def raw_workspace_kernel(
                self, src: pl.Tensor[[rows, 64], dtype], out: pl.Tensor[[rows, 64], pl.INT8]
            ):
                values = pl.tile.load(src, [0, 0], [rows, 64])
                amax = pl.tile.create([scratch_rows, scratch_cols], dtype)
                scaling = pl.tile.set_validshape(pl.tile.create([scratch_rows, scale_cols], dtype), 1, 8)
                quant, _exp = pl.tile.quant_mx_raw(
                    values, amax, scaling, group_axis=axis, quant_scale_alg=algorithm
                )
                pl.tile.store(quant, [0, 0], out)

        cpp = _assemble_a5(_generate_mlir(Program), tmp_path)
        enum = {"ocp": "OcpMxFp8E4M3", "nv": "NvMxFp8E4M3"}[algorithm]
        assert f"TQUANT<{axis}, pto::MxQuantAlg::{enum}>" in cpp

    @pytest.mark.ptoas_compile
    def test_axis0_covers_partial_last_vector_at_source_pitch(self, tmp_path):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(self, src: pl.Tensor[[96, 64], pl.BF16], out: pl.Tensor[[64, 96], pl.FP8E4M3FN]):
                values = pl.load(src, [0, 0], [96, 64])
                quant, _ = pl.quant_mx(values, group_axis=0)
                pl.store(quant, [0, 0], out)

        # After transpose the second group starts at element 96. A full
        # vector ends at 224, so the descriptor needs a third row of pitch 96.
        mlir = _generate_mlir(Program)
        for name in ("tq_max", "tq_scaling"):
            start, end = _allocation_range(mlir, name)
            assert end - start == 3 * 96 * 2
        quant = next(line for line in mlir.splitlines() if "pto.tquant.mx" in line)
        assert quant.count("dtype=bf16, rows=3, cols=96, v_row=2, v_col=96") == 2
        assert "dtype=ui8, rows=2, cols=96, v_row=2, v_col=96" in quant
        assert "TQUANT<0, pto::MxQuantAlg::OcpMxFp8E4M3>" in _assemble_a5(mlir, tmp_path)

    @pytest.mark.parametrize(
        "rows,cols,message",
        [(1, 8, "32-byte aligned physical row width"), (2, 8, "32-byte aligned contiguous extent")],
    )
    def test_raw_workspace_rejects_unaligned_rows(self, rows, cols, message):
        # Six groups fit even in [1, 8], but each BF16 row still needs a full 32-byte block.
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(self, src: pl.Tensor[[3, 64], pl.BF16], out: pl.Tensor[[3, 64], pl.INT8]):
                values = pl.tile.load(src, [0, 0], [3, 64])
                amax = pl.tile.create([1, 128], pl.BF16)
                scaling = pl.tile.create([rows, cols], pl.BF16)
                quant, _ = pl.tile.quant_mx_raw(values, amax, scaling, group_axis=1)
                pl.tile.store(quant, [0, 0], out)

        with pytest.raises(ValueError, match=message):
            _generate_mlir(Program)

    @pytest.mark.parametrize("offset", [2048, 2050])
    def test_raw_workspace_checks_local_base_address(self, offset):
        # Exercise explicit addresses directly, before any planner can realign them.
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)
        builder = IRBuilder()
        span = ir.Span.unknown()

        def local(name, expr, address, size, view=None):
            ty = expr.type
            assert isinstance(ty, ir.TileType)
            tile = ir.TileType(
                ty.shape, ty.dtype, ir.MemRef(name, address, size), view or ty.tile_view, ir.MemorySpace.Vec
            )
            return builder.let(name, expr, type=tile)

        with builder.function("workspace_address", span=span, type=ir.FunctionType.AIV) as function:
            values = local("values", ir.op.tile.full([3, 64], pl.BF16, 1), 0, 384)
            amax = local("amax", ir.op.tile.create([1, 128], pl.BF16), offset, 256)
            # A logical [1, 8] vector is legal when its physical pitch spans 32 bytes.
            scaling = local(
                "scaling", ir.op.tile.create([1, 8], pl.BF16), 2336, 32, ir.TileView([1, 8], [16, 1])
            )
            pair = builder.let("pair", ir.op.tile.tquant_mx_raw(values, amax, scaling, group_axis=1))
            local("quant", ir.TupleGetItemExpr(pair, 0, span), 2400, 192)
            local("exp", ir.TupleGetItemExpr(pair, 1, span), 2592, 32)

        program = ir.Program([function.get_result()], "WorkspaceAlignment", span)
        if offset % 32:
            with pytest.raises(ValueError, match="32-byte aligned local base address"):
                codegen.PTOCodegen().generate(program)
        else:
            mlir = codegen.PTOCodegen().generate(program)
            operation = next(line for line in mlir.splitlines() if "pto.tquant.mx" in line)
            assert "dtype=bf16, rows=1, cols=16, v_row=1, v_col=6" in operation

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize(
        "planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP, passes.MemoryPlanner.PTOAS]
    )
    @pytest.mark.parametrize(
        ("height", "rows", "cols", "row", "col", "displacement"),
        [(32, 16, 32, 16, 0, 1024), (16, 16, 16, 0, 16, 512), (32, 16, 16, 0, 16, 512)],
    )
    def test_raw_uses_boxed_workspace_storage(
        self, planner, height, rows, cols, row, col, displacement, tmp_path
    ):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def boxed_scratch(self, src: pl.Tensor[[16, 64], pl.BF16], out: pl.Tensor[[16, 64], pl.INT8]):
                values = pl.tile.load(src, [0, 0], [16, 64])
                amax: pl.Tile[
                    [height, 32],
                    pl.BF16,
                    pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major),
                ] = pl.tile.create([height, 32], pl.BF16, target_memory=pl.Mem.Vec)
                scales: pl.Tile[
                    [32, 32],
                    pl.BF16,
                    pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
                ] = pl.tile.create([32, 32], pl.BF16, target_memory=pl.Mem.Vec)
                window = pl.tile.slice(amax, [rows, cols], [row, col])
                scaling = pl.tile.slice(scales, [32, 16], [0, 16])
                quant, _ = pl.tile.quant_mx_raw(values, window, scaling, group_axis=1)
                pl.tile.store(quant, [0, 0], out)

        if planner == passes.MemoryPlanner.PTOAS:
            with pytest.raises(ValueError, match="level2 cannot rebind boxed TQUANT scratch"):
                _generate_mlir(Program, planner)
            return
        mlir = _generate_mlir(Program, planner)
        # The slice MemRef uses dense offsets. Measure the physical box displacement
        # from the parent allocation independently of that logical address.
        base, end = _allocation_range(mlir, "%amax")
        start, limit = _allocation_range(mlir, "tquant_max_static")
        assert (start, limit) == (base + displacement, base + displacement + rows * cols * 2)
        assert limit <= end
        scale_base, scale_end = _allocation_range(mlir, "%scales")
        assert _allocation_range(mlir, "tquant_scaling_static") == (scale_base + 1024, scale_end)
        assert "TQUANT<1, pto::MxQuantAlg::OcpMxFp8E4M3>" in _assemble_a5(mlir, tmp_path)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    @pytest.mark.parametrize("col,width", [(32, 16), (16, 32)])
    def test_raw_row_plus_one_scratch_panel(self, planner, col, width):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(self, src: pl.Tensor[[16, 64], pl.BF16], out: pl.Tensor[[16, 64], pl.INT8]):
                values = pl.tile.load(src, [0, 0], [16, 64])
                parent: pl.Tile[
                    [32, 48],
                    pl.BF16,
                    pl.Mem.Vec,
                    pl.TileView(
                        blayout=pl.TileLayout.col_major,
                        slayout=pl.TileLayout.row_major,
                        compact=pl.CompactMode.row_plus_one,
                    ),
                ] = pl.tile.create([32, 48], pl.BF16, target_memory=pl.Mem.Vec)
                window = pl.tile.slice(parent, [32, width], [0, col])
                scaling = pl.tile.create([1, 32], pl.BF16)
                quant, _ = pl.tile.quant_mx_raw(values, window, scaling, group_axis=1)
                pl.tile.store(quant, [0, 0], out)

        if width > 16:
            with pytest.raises(ValueError, match="one NZ panel"):
                _generate_mlir(Program, planner)
            return
        mlir = _generate_mlir(Program, planner)
        base, _ = _allocation_range(mlir, "%parent")
        start, end = _allocation_range(mlir, "tquant_max_static")
        # Each preceding panel includes one extra 32-byte row.
        assert start == base + col * 33 * 2
        assert end == start + 32 * width * 2

    @pytest.mark.parametrize(
        "planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP, passes.MemoryPlanner.PTOAS]
    )
    @pytest.mark.parametrize(
        "source,valid_cols", [(pl.BF16, 64), (pl.FP16, 64), (pl.BF16, 128), (pl.FP32, 64)]
    )
    def test_raw_quant_preserves_live_parent(self, planner, source, valid_cols):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                src: pl.Tensor[[2, 128], source],
                out: pl.Tensor[[2, 128], pl.INT8],
                copy: pl.Tensor[[2, 128], source],
            ):
                parent = pl.tile.load(src, [0, 0], [2, 128])
                window = pl.tile.slice(parent, [2, 128], [0, 0], valid_shape=[2, valid_cols])
                amax = pl.tile.create([1, 16], source)
                scaling = pl.tile.create([1, 16], source)
                quant, _ = pl.tile.quant_mx_raw(window, amax, scaling, group_axis=1, canonical_axis1=True)
                pl.tile.store(quant, [0, 0], out)
                pl.tile.store(parent, [0, 0], copy)

        mlir = _generate_mlir(Program, planner)
        if source == pl.FP32 or valid_cols == 128:
            assert "pto.tmov " not in mlir
            return
        move = re.search(r"pto\.tmov ins\(.*?\) outs\((%\w+) :", mlir)
        assert move is not None
        assert f"tquant_src_static = pto.treshape {move[1]} :" in mlir
        if planner != passes.MemoryPlanner.PTOAS:
            parent, parent_end = _allocation_range(mlir, "%parent")
            start, end = _allocation_range(mlir, move[1])
            assert start >= parent_end or end <= parent

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize("algorithm", ["ocp", "nv"])
    @pytest.mark.parametrize("source,element,rows", [(pl.FP32, "f32", 16), (pl.BF16, "bf16", 2)])
    def test_canonical_axis1_compiles_with_padded_source(self, algorithm, source, element, rows, tmp_path):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                src: pl.Tensor[[rows, 128], source],
                out_quant: pl.Tensor[[rows, 128], pl.INT8],
                out_exp: pl.Tensor[[rows, 32], pl.UINT8],
            ):
                values = pl.tile.set_validshape(pl.load(src, [0, 0], [rows, 128]), rows, 64)
                amax = pl.tile.create([1, 32], source)
                scaling = pl.tile.create([1, 32], source)
                quant, exp = pl.tile.quant_mx_raw(
                    values, amax, scaling, group_axis=1, quant_scale_alg=algorithm, canonical_axis1=True
                )
                pl.store(quant, [0, 0], out_quant)
                pl.store(exp, [0, 0], out_exp)

        mlir = _generate_mlir(Program)
        operation = next(line for line in mlir.splitlines() if "pto.tquant.mx" in line)
        assert f"dtype={element}, rows={rows}, cols=128, v_row={rows}, v_col=64" in operation
        assert f"dtype=i8, rows={rows}, cols=128, v_row={rows}, v_col=64" in operation
        # With four BF16 groups, the exponent row also holds 16 bytes of scale staging.
        assert f"dtype=ui8, rows={rows}, cols=32, v_row={rows}, v_col=2" in operation

        cpp = _assemble_a5(mlir, tmp_path)
        enum = {"ocp": "OcpMxFp8E4M3", "nv": "NvMxFp8E4M3"}[algorithm]
        assert f"TQUANT<1, pto::MxQuantAlg::{enum}>" in cpp

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize("dn,explicit", [(True, True), (True, False), (False, False)])
    def test_e5m2_groups_logical_row_elements(self, tmp_path, dn, explicit):
        view = ", pl.TensorView(stride=[1, 64], layout=pl.TensorLayout.DN)" if dn else ""
        placement = ", target_memory=pl.Mem.Vec" if explicit else ""
        program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(x: pl.Tensor[[64, 64], pl.FP32{view}], out: pl.Out[pl.Tensor[[64, 64], pl.FP8E5M2]]):
        t = pl.load(x, [0, 0], [64, 64]{placement})
        q, _scale = pl.quant_mx(t, group_axis=1, dtype=pl.FP8E5M2)
        pl.store(q, [0, 0], out)
""")
        mlir = _generate_mlir(program)
        before_max = mlir.split("pto.trowmax ", 1)[0]
        assert before_max.count("pto.ttrans ") == int(dn)
        assert "pto.tmov " not in before_max
        assert "rows=128, cols=32" in before_max
        assert "float8_e5m2_t" in _assemble_a5(mlir, tmp_path)

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize("axis", [0, 1])
    def test_e5m2_quantization_compiles_a_native_cast(self, axis, tmp_path):
        quant_shape = (32, 64) if axis == 1 else (64, 32)

        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                src: pl.Tensor[[32, 64], pl.BF16],
                out_quant: pl.Tensor[quant_shape, pl.FP8E5M2],
                out_scale: pl.Tensor[[1, 64], pl.FP8E8M0],
            ):
                values = pl.load(src, [0, 0], [32, 64])
                quant, scale = pl.quant_mx(values, group_axis=axis, dtype=pl.FP8E5M2)
                pl.store(quant, [0, 0], out_quant)
                pl.store(pl.reshape(scale, [1, 64]), [0, 0], out_scale)

        mlir = _generate_mlir(Program)
        assert "pto.tquant.mx" not in mlir
        assert "pto.trowmax" in mlir
        # The payload is clamped in FP32. Keep group NaNs through the final narrowing.
        payload_cast = next(line for line in mlir.splitlines() if "pto.tcvt" in line and "f8E5M2" in line)
        assert "satmode = #pto<saturation_mode OFF>" in payload_cast, payload_cast

        assert "float8_e5m2_t" in _assemble_a5(mlir, tmp_path)

    @pytest.mark.parametrize("axis", [0, 1])
    def test_fp4_tensor_quant_materializes_carrier_output(self, axis):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self, src: pl.Tensor[[64, 64], pl.BF16], quant_out: pl.Out[pl.Tensor[[64, 32], pl.FP4E2M1X2]]
            ) -> pl.Tensor[[64, 32], pl.FP4E2M1X2]:
                quant, _scale = pl.quant_mx(src, group_axis=axis, dtype=pl.FP4E2M1X2)
                quant_out = pl.assemble(quant_out, quant, [0, 0])
                return quant_out

        mlir = _generate_mlir(Program)
        assert "quant_type MXFP4_E2M1" in mlir
        stores = [line for line in mlir.splitlines() if "pto.tstore" in line]
        assert len(stores) == 1
        assert "dtype=!pto.f4E2M1x2, rows=64, cols=32" in stores[0]

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize(
        ("case", "slot_num", "planner"),
        [
            pytest.param("direct", 4, passes.MemoryPlanner.PYPTO, id="direct-4"),
            pytest.param("direct", 4, passes.MemoryPlanner.PTOAS, id="direct-4-ptoas"),
            pytest.param("none", 4, passes.MemoryPlanner.PYPTO, id="none-4"),
            pytest.param("split", 4, passes.MemoryPlanner.PYPTO, id="split-4"),
            pytest.param("none", 2, passes.MemoryPlanner.PYPTO, id="none-2"),
        ],
    )
    def test_public_mx_gather_compiles(
        self, case, slot_num, planner, tmp_path, pass_verification_instruments
    ):
        """Both public MX scale orientations survive an explicit AIV/AIC crossing."""

        @pl.jit
        def direct(
            query: pl.Tensor[[64, 128], pl.BF16],
            rhs: pl.Tensor[[64, 128], pl.BF16],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ):
            with pl.spmd(1, optimizations=[pl.cross_core_slot(slot_num=slot_num)]):
                _block = pl.tile.get_block_idx()
                q_mx, q_scale = pl.quant_mx(pl.load(query, [0, 0], [64, 128]), group_axis=1)
                b_mx, b_scale = pl.quant_mx(pl.load(rhs, [0, 0], [64, 128]), group_axis=0)
                output = pl.store(pl.matmul_mx(q_mx, q_scale, b_mx, b_scale), [0, 0], output)
            return output

        @pl.jit
        def none_gather(
            query: pl.Tensor[[64, 128], pl.BF16],
            rhs: pl.Tensor[[64, 128], pl.BF16],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ):
            with pl.spmd(1, optimizations=[pl.cross_core_slot(slot_num=slot_num)]):
                _block = pl.tile.get_block_idx()
                for _lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                    q_mx_lane, q_scale_lane = pl.quant_mx(pl.load(query, [0, 0], [64, 128]), group_axis=1)
                    b_mx_lane, b_scale_lane = pl.quant_mx(pl.load(rhs, [0, 0], [64, 128]), group_axis=0)
                    q_mx = pl.aic_gather(q_mx_lane)
                    q_scale = pl.aic_gather(q_scale_lane)
                    b_mx = pl.aic_gather(b_mx_lane)
                    b_scale = pl.aic_gather(b_scale_lane)
                output = pl.store(pl.matmul_mx(q_mx, q_scale, b_mx, b_scale), [0, 0], output)
            return output

        @pl.jit
        def split_gather(
            query: pl.Tensor[[64, 128], pl.BF16],
            rhs: pl.Tensor[[128, 64], pl.FP8E4M3FN],
            rhs_scale: pl.Tensor[[4, 64], pl.FP8E8M0, pl.MX_B_NN],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ):
            with pl.spmd(1, optimizations=[pl.cross_core_slot(slot_num=slot_num)]):
                _block = pl.tile.get_block_idx()
                b_mx = pl.load(rhs, [0, 0], [128, 64], target_memory=pl.Mem.Mat)
                b_scale = pl.load(rhs_scale, [0, 0], [4, 64], target_memory=pl.Mem.Mat)
                for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                    q_mx_lane, q_scale_lane = pl.quant_mx(
                        pl.load(query, [lane * 32, 0], [32, 128]), group_axis=1
                    )
                    q_mx = pl.aic_gather(q_mx_lane)
                    q_scale = pl.aic_gather(q_scale_lane)
                output = pl.store(pl.matmul_mx(q_mx, q_scale, b_mx, b_scale), [0, 0], output)
            return output

        kernel = {
            "direct": direct,
            "none": none_gather,
            "split": split_gather,
        }[case]
        config = RunConfig(platform="a5", save_kernels_dir=str(tmp_path))
        with passes.PassContext(pass_verification_instruments, memory_planner=planner):
            if planner == passes.MemoryPlanner.PTOAS:
                with pytest.raises(ValueError, match="MemoryPlanner.PTOAS does not support MX Cube"):
                    kernel.compile(config=config)
                return
            if slot_num == 2:
                with pytest.raises(ValueError, match="slot_num=2 is insufficient for 4"):
                    kernel.compile(config=config)
                return
            compiled = kernel.compile(config=config)
        mlir = "\n".join(path.read_text() for path in Path(compiled.output_dir).rglob("*.pto"))
        assert "pto.tmatmul.mx" in mlir
        assert "pto.tget_scale_addr" not in mlir
        assert "pto.alloc_tile addr =" in mlir
        scale_pops = [line for line in mlir.splitlines() if "pto.tpop" in line and "f8E8M0" in line]
        assert len(scale_pops) == (1 if case == "split" else 2)
        assert all("fractal=32" in line for line in scale_pops)
        assert any("blayout=row_major, slayout=row_major" in line for line in scale_pops)
        if case != "split":
            assert any("blayout=col_major, slayout=col_major" in line for line in scale_pops)

    @pytest.mark.parametrize(
        ("group_axis", "src_shape", "out_shape", "dtype", "algorithm"),
        [
            (1, (16, 64), (16, 64), pl.FP8E4M3FN, "ocp"),
            (0, (32, 64), (64, 32), pl.FP8E4M3FN, "ocp"),
            (1, (16, 64), (16, 32), pl.FP4E2M1X2, "ocp"),
            (0, (64, 64), (64, 32), pl.FP4E2M1X2, "ocp"),
            (0, (64, 64), (64, 32), pl.FP4E2M1X2, "nv"),
        ],
    )
    def test_packed_quant_codegen(self, group_axis, src_shape, out_shape, dtype, algorithm):
        src_rows, src_cols = src_shape
        out_rows, out_cols = out_shape

        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                src: pl.Tensor[[src_rows, src_cols], pl.BF16],
                out: pl.Tensor[[out_rows, out_cols], dtype],
            ):
                quant, _scale = pl.quant_mx(
                    pl.load(src, [0, 0], [src_rows, src_cols]),
                    group_axis=group_axis,
                    dtype=dtype,
                    quant_scale_alg=algorithm,
                )
                pl.store(quant, [0, 0], out)

        mlir = _generate_mlir(Program)
        tquant = next(line for line in mlir.splitlines() if "pto.tquant.mx" in line)
        x2zz = next(line for line in mlir.splitlines() if "pto.tmov" in line and "x2zz_tmp_static" in line)
        assert tquant.split("outs(", 1)[1].split(" : ", 1)[0].count(",") == 3
        quant_type = "MXFP4_E2M1" if dtype == pl.FP4E2M1X2 else "MXFP8"
        assert f"quant_type {quant_type}" in tquant
        assert ("quant_scale_alg nv" in tquant) == (algorithm == "nv")
        if dtype == pl.FP4E2M1X2:
            # PTOAS rejects treshape on its custom FP4 type; the static-valid
            # descriptor must point at the same explicitly allocated carriers.
            static_dst = next(
                line for line in mlir.splitlines() if "tquant_dst_static" in line and " = " in line
            )
            assert "pto.alloc_tile addr = " in static_dst
            assert f"rows={out_rows}, cols={out_cols}" in static_dst
        assert f"grpAxis = #pto<mx_group_axis axis{group_axis}>" in tquant
        assert f"grpAxis = #pto<mx_group_axis axis{group_axis}>" in x2zz
        assert ("tq_src_kn" in mlir) == (group_axis == 0)
        assert "tquant_dst_static" in mlir

        zz_alloc = next(
            line for line in mlir.splitlines() if "tq_exp_zz" in line and "pto.alloc_tile" in line
        )
        if group_axis == 1:
            # Axis1 ZZ keeps [M, G] (with align16 row padding on the physical rows).
            assert f"cols={src_cols // 32}" in zz_alloc
            assert "tq_scale_nn" not in mlir
        else:
            # Axis0 DN [M̂,N] -> ZZ [N,M̂]; public MX_B is the zero-copy transpose_view.
            # Packed-B lowers after [N,K]->[K,N], so M̂=K/32=src_cols/32 and N=src_rows.
            zz_rows = src_rows
            zz_cols = src_cols // 32
            assert f"rows={zz_rows}" in zz_alloc and f"cols={zz_cols}" in zz_alloc
            assert "blayout=row_major, slayout=row_major" in zz_alloc
            assert "tq_scale_nn" in mlir
            assert "transpose_view" in mlir or "treshape" in mlir
            # Must not emit a Vec layout-conversion tmov on the scale path.
            scale_tmovs = [
                line
                for line in mlir.splitlines()
                if "pto.tmov" in line and "x2zz" not in line and ("tq_scale" in line or "scale_nn" in line)
            ]
            assert scale_tmovs == []

        ranges = [_allocation_range(mlir, name) for name in ("tq_max", "tq_scaling", "tq_dst", "tq_exp")]
        for index, lhs in enumerate(ranges):
            assert all(lhs[1] <= rhs[0] or rhs[1] <= lhs[0] for rhs in ranges[index + 1 :])

    @pytest.mark.parametrize("source", [pl.FP32, pl.FP16, pl.BF16])
    @pytest.mark.parametrize(
        ("group_axis", "algorithm"),
        [(1, "ocp"), (0, "ocp"), (0, "nv"), (1, "nv")],
    )
    def test_mxfp8_source_and_algorithm_matrix(self, source, group_axis, algorithm):
        src_rows, src_cols = (16, 64) if group_axis == 1 else (32, 64)
        out_rows, out_cols = (16, 64) if group_axis == 1 else (64, 32)

        def build():
            @pl.program
            class Program:
                @pl.function(type=pl.FunctionType.InCore)
                def main(
                    self,
                    src: pl.Tensor[[src_rows, src_cols], source],
                    out: pl.Tensor[[out_rows, out_cols], pl.FP8E4M3FN],
                ):
                    quant, _scale = pl.quant_mx(
                        pl.load(src, [0, 0], [src_rows, src_cols]),
                        group_axis=group_axis,
                        quant_scale_alg=algorithm,
                    )
                    pl.store(quant, [0, 0], out)

            return Program

        mlir = _generate_mlir(build())
        tquant = next(line for line in mlir.splitlines() if "pto.tquant.mx" in line)
        assert "quant_type MXFP8" in tquant
        assert f"grpAxis = #pto<mx_group_axis axis{group_axis}>" in tquant
        assert ("quant_scale_alg nv" in tquant) == (algorithm == "nv")
        # Check actual reservations as well as the emitted workspace descriptors.
        # Axis0 sees [64, 32] after transpose, so its last vector starts at 32.
        if source == pl.FP32:
            expected = (64, 64) if group_axis == 1 else (96, 96)
        elif algorithm == "nv":
            expected = (64, 128) if group_axis == 1 else (96, 160)
        else:
            expected = (128, 32) if group_axis == 1 else (160, 160)
        for name, capacity in zip(("tq_max", "tq_scaling"), expected, strict=True):
            start, end = _allocation_range(mlir, name)
            assert end - start == capacity * (4 if source == pl.FP32 else 2)
        dtype_str = {pl.FP32: "f32", pl.FP16: "f16", pl.BF16: "bf16"}[source]
        assert tquant.count(f"dtype={dtype_str},") == 3  # source and both workspaces
        descriptors = re.findall(r"rows=(\d+), cols=(\d+), v_row=(\d+), v_col=(\d+)", tquant)
        assert len(descriptors) == 5
        for descriptor, capacity in zip(descriptors[-2:], expected, strict=True):
            rows, cols, valid_rows, valid_cols = map(int, descriptor)
            assert rows * cols == capacity
            assert (valid_rows, valid_cols) == ((1, 32) if group_axis == 1 else (2, 32))

    def test_tensor_source_larger_than_ub_is_rejected(self):
        """A whole-tensor quantization is not tiled — it has to fail loudly.

        Tensor-layer ``pl.quant_mx`` converts its source into a single Vec tile,
        so a GM tensor larger than UB has no lowering. There is no automatic
        tiling, and the useful property is that the memory planner says so with
        the actual and permitted byte counts rather than emitting a kernel that
        overruns the buffer. The source alone requires 262,144 bytes of Vec
        against A5's 245,760. Callers tile the source themselves (load a block
        per SPMD block, as the device tests do).
        """

        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                src: pl.Tensor[[256, 512], pl.BF16],
                quant_out: pl.Out[pl.Tensor[[256, 512], pl.FP8E4M3FN]],
            ) -> pl.Tensor[[256, 512], pl.FP8E4M3FN]:
                quant, _scale = pl.quant_mx(src, group_axis=1)
                quant_out = pl.assemble(quant_out, quant, [0, 0])
                return quant_out

        with pytest.raises(ValueError, match=r"Vec buffer usage \(\d+ bytes\) exceeds platform limit"):
            _optimize(Program)

    def test_raw_is_value_returning_after_optimization(self):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(self, src: pl.Tensor[[16, 64], pl.FP16]):
                _quant, _scale = pl.quant_mx(pl.load(src, [0, 0], [16, 64]), group_axis=1)

        class Collector(ir.IRVisitor):
            def __init__(self):
                super().__init__()
                self.eval_count = 0
                self.assign_count = 0
                self.x2zz_assign = 0

            def visit_eval_stmt(self, op):
                self.eval_count += isinstance(op.expr, ir.Call) and op.expr.op.name in (
                    _TQUANT_MX_RAW,
                    _TMOV_X2ZZ,
                )
                super().visit_eval_stmt(op)

            def visit_assign_stmt(self, op):
                if isinstance(op.value, ir.Call):
                    if op.value.op.name == _TQUANT_MX_RAW:
                        self.assign_count += 1
                    elif op.value.op.name == _TMOV_X2ZZ:
                        self.x2zz_assign += 1
                super().visit_assign_stmt(op)

        collector = Collector()
        collector.visit_program(_optimize(Program))
        assert (collector.eval_count, collector.assign_count, collector.x2zz_assign) == (0, 1, 1)

    def test_tuple_alias_chain_reaches_codegen(self):
        """Ordinary aliases of the composite tuple must preserve projection lowering."""

        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                src: pl.Tensor[[16, 64], pl.FP16],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP8E4M3FN]],
            ) -> pl.Tensor[[16, 64], pl.FP8E4M3FN]:
                pair = pl.quant_mx(pl.load(src, [0, 0], [16, 64]), group_axis=1)
                alias = pair
                second_alias = alias
                quant = second_alias[0]
                return pl.store(quant, [0, 0], out)

        mlir = _generate_mlir(Program)
        assert "pto.tquant.mx" in mlir

    def test_not_registered_on_ascend910(self):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(self, src: pl.Tensor[[16, 64], pl.FP16]):
                _quant, _scale = pl.quant_mx(pl.load(src, [0, 0], [16, 64]), group_axis=1)

        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(Program)
        target = next(
            function for function in optimized.functions.values() if ir.is_incore_type(function.func_type)
        )
        with pytest.raises(ValueError, match=r"tile\.tquant_mx_raw"):
            codegen.PTOCodegen().generate(ir.Program([target], target.name, optimized.span))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
