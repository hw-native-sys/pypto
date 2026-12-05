# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Public tile quantization and the A5 TQUANT ABI."""

from pathlib import Path

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import backend, codegen, ir
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.runtime import RunConfig


@pytest.mark.parametrize(
    ("offset_shape", "offset_dtype", "message"),
    [
        ((16, 2), pl.FP32, r"unboxed column-major \[rows, 1\]"),
        ((8, 1), pl.FP32, "same valid row count"),
        ((16, 1), pl.FP16, "rank-2 FP32 offset"),
    ],
)
def test_quant_rejects_invalid_offset(offset_shape, offset_dtype, message):
    span = ir.Span.unknown()
    src = ir.Var("src", ir.TileType([16, 64], pl.FP32), span)
    scale = ir.Var("scale", ir.TileType([16, 1], pl.FP32), span)
    offset = ir.Var("offset", ir.TileType(list(offset_shape), offset_dtype), span)

    with pytest.raises(ValueError, match=message):
        ir.op.tile.quant(src, scale, offset)


def _const_value(dim: ir.Expr) -> int:
    assert isinstance(dim, ir.ConstInt)
    return dim.value


@pytest.mark.parametrize("asymmetric", [False, True])
def test_quant_rejects_row_major_coefficients(asymmetric):
    span = ir.Span.unknown()
    src = ir.Var("src", ir.TileType([16, 64], pl.FP32), span)
    row_major = ir.TileView(valid_shape=[16, 1], blayout=ir.TileLayout.row_major)
    bad = ir.Var("bad", ir.TileType([16, 1], pl.FP32, tile_view=row_major), span)
    scale = ir.Var("scale", ir.TileType([16, 1], pl.FP32), span)
    with pytest.raises(ValueError, match="column-major"):
        if asymmetric:
            ir.op.tile.quant(src, scale, bad)
        else:
            ir.op.tile.quant(src, bad)


def test_quant_preserves_valid_shape():
    span = ir.Span.unknown()
    src = ir.Var("src", ir.TileType([16, 64], pl.FP32, tile_view=ir.TileView(valid_shape=[10, 47])), span)
    scale = ir.Var(
        "scale",
        ir.TileType(
            [16, 1], pl.FP32, tile_view=ir.TileView(valid_shape=[10, 1], blayout=ir.TileLayout.col_major)
        ),
        span,
    )
    result_type = ir.op.tile.quant(src, scale).type

    assert isinstance(result_type, ir.TileType)
    assert result_type.dtype == pl.INT8
    assert [_const_value(dim) for dim in result_type.shape] == [16, 64]
    assert result_type.tile_view is not None
    assert [_const_value(dim) for dim in result_type.tile_view.valid_shape] == [10, 47]


@pytest.mark.parametrize(
    ("physical_cols", "valid_cols", "safe"),
    [
        (32, 32, False),
        (64, 47, True),
        (96, 64, True),
        (96, 65, False),
        (96, None, False),
        (128, None, True),
    ],
)
def test_quant_requires_source_pitch_for_full_vector_reads(physical_cols, valid_cols, safe):
    span = ir.Span.unknown()
    rows = ir.ConstInt(16, pl.INDEX, span)
    cols = (
        ir.Var("valid_cols", ir.ScalarType(pl.INDEX), span)
        if valid_cols is None
        else ir.ConstInt(valid_cols, pl.INDEX, span)
    )
    source_view = ir.TileView(valid_shape=[rows, cols])
    src = ir.Var("src", ir.TileType([16, physical_cols], pl.FP32, tile_view=source_view), span)
    scale = ir.Var("scale", ir.TileType([16, 1], pl.FP32), span)

    if not safe:
        with pytest.raises(ValueError, match="cover the valid columns rounded up to 64"):
            ir.op.tile.quant(src, scale)
        return

    result_type = ir.op.tile.quant(src, scale).type
    assert isinstance(result_type, ir.TileType)
    assert _const_value(result_type.shape[1]) == physical_cols


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    ("asymmetric", "dst_dtype", "mode", "scale_rows", "scale_cols", "origin"),
    [
        (False, pl.INT8, "INT8_SYM", 16, 1, 0),
        (True, pl.UINT8, "INT8_ASYM", 16, 1, 0),
        (True, pl.UINT8, "INT8_ASYM", 32, 1, 0),  # Aligned subview and independently allocated offset.
        (False, pl.INT8, "INT8_SYM", 32, 1, 1),  # Unaligned column slice has no legal Vec TEXTRACT.
        (True, pl.UINT8, "INT8_ASYM", 1, 16, 0),  # Reshape changes the native valid-shape descriptor.
        (True, pl.UINT8, "INT8_ASYM", 4, 32, 1),  # Transpose a nonidentity slice of the parent.
    ],
)
def test_quant_assembles_a5(asymmetric, dst_dtype, mode, scale_rows, scale_cols, origin, tmp_path):
    @pl.jit.incore
    def quant_kernel(
        src: pl.Tensor[[16, 64], pl.FP32],
        scale: pl.Tensor[[scale_rows, scale_cols], pl.FP32],
        offset: pl.Tensor[[16, 1], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 64], dst_dtype]],
    ) -> pl.Tensor[[16, 64], dst_dtype]:
        values = pl.tile.load(src, [0, 0], [16, 64])
        parent = pl.tile.load(scale, [0, 0], [scale_rows, scale_cols])
        if scale_rows == 32:
            scales = pl.tile.slice(parent, [16, 1], [origin, 0])
        elif scale_rows == 1:
            scales = pl.tile.reshape(parent, [16, 1])
        elif scale_cols == 32:
            scales = pl.tile.transpose_view(pl.tile.slice(parent, [1, 16], [origin, 2]))
        else:
            scales = parent
        if asymmetric:
            offsets = pl.tile.load(offset, [0, 0], [16, 1])
            quantized = pl.tile.quant(values, scales, offsets)
        else:
            quantized = pl.tile.quant(values, scales)
        return pl.tile.store(quantized, [0, 0], out)

    @pl.jit
    def quant_program(
        src: pl.Tensor[[16, 64], pl.FP32],
        scale: pl.Tensor[[scale_rows, scale_cols], pl.FP32],
        offset: pl.Tensor[[16, 1], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 64], dst_dtype]],
    ) -> pl.Tensor[[16, 64], dst_dtype]:
        return quant_kernel(src, scale, offset, out)

    compiled = quant_program.compile(config=RunConfig(platform="a5", save_kernels_dir=str(tmp_path)))
    mlir = "\n".join(path.read_text() for path in Path(compiled.output_dir).rglob("*.pto"))
    assert "pto.tquant ins(" in mlir
    assert f"quant_type = #pto<quant_type {mode}>" in mlir
    if scale_rows != 16:
        assert "pto.tgetval" in mlir
        assert "pto.tsetval" in mlir
        assert "pto.textract" not in mlir


def test_tensor_row_quant_lowers_to_existing_instructions():
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            src: pl.Tensor[[16, 64], pl.FP32, pl.TensorView(layout=pl.TensorLayout.ND, valid_shape=[16, 47])],
            ints: pl.Tensor[[16, 64], pl.INT16],
            scale: pl.Tensor[[16, 1], pl.FP32],
            offset: pl.Tensor[[16, 1], pl.FP32],
            sym_out: pl.Out[pl.Tensor[[16, 64], pl.INT8]],
            asym_out: pl.Out[pl.Tensor[[16, 64], pl.UINT8]],
            deq_out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
        ):
            sym = pl.quant(src, scale)
            asym = pl.tensor.quant(src, scale, offset)
            deq = pl.dequant(ints, scale, offset)
            pl.assemble(sym_out, sym, [0, 0])
            pl.assemble(asym_out, asym, [0, 0])
            pl.assemble(deq_out, deq, [0, 0])

    reparsed = pl.parse_program(str(Program))
    ir.assert_structural_equal(reparsed, Program)
    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend950)
    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(Program)
    mlir = codegen.PTOCodegen().generate(optimized)
    assert "quant_type = #pto<quant_type INT8_SYM>" in mlir
    assert "quant_type = #pto<quant_type INT8_ASYM>" in mlir
    assert "pto.tdequant ins(" in mlir
    assert mlir.count("pto.tstore ") == 3
    # GM loads and stores must use the valid 47 columns of the 64-column tile.
    assert "!pto.partition_tensor_view<16x47xf32>" in mlir
    assert "!pto.partition_tensor_view<16x47xi8>" in mlir
    assert "!pto.partition_tensor_view<16x47xui8>" in mlir


def test_tensor_row_quant_lowers_distributed_window_operands():
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            src: pld.DistributedTensor[[5, 64], pl.FP32],
            scale: pld.DistributedTensor[[5, 1], pl.FP32],
            offset: pld.DistributedTensor[[5, 1], pl.FP32],
            out: pl.Out[pl.Tensor[[5, 64], pl.FP32]],
        ) -> pl.Tensor[[5, 64], pl.FP32]:
            codes = pl.quant(src, scale)
            out = pl.assemble(out, pl.dequant(codes, scale, offset), [0, 0])
            return out

    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend950)
    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(Program)
    mlir = codegen.PTOCodegen().generate(optimized)
    assert "pto.tquant ins(" in mlir
    assert "pto.tdequant ins(" in mlir
    assert "!pto.partition_tensor_view<5x1xf32>" in mlir


def test_tensor_row_quant_preserves_valid_region_and_checks_parameters():
    span = ir.Span.unknown()
    src_view = ir.TensorView(layout=ir.TensorLayout.ND, valid_shape=[8, 47])
    src = ir.Var("src", ir.TensorType([16, 64], pl.FP32, tensor_view=src_view), span)
    scale_view = ir.TensorView(layout=ir.TensorLayout.ND, valid_shape=[8, 1])
    scale = ir.Var("scale", ir.TensorType([16, 1], pl.FP32, tensor_view=scale_view), span)
    result = ir.op.tensor.quant(src, scale)
    assert isinstance(result.type, ir.TensorType)
    assert result.type.dtype == pl.INT8
    ir.assert_structural_equal(result.type, ir.TensorType([16, 64], pl.INT8, tensor_view=src_view))

    with pytest.raises(ValueError, match="offset.*matching valid rows"):
        ir.op.tensor.quant(src, scale, ir.Var("offset", ir.TensorType([16, 1], pl.FP32), span))
    with pytest.raises(ValueError, match="signed INT8 or INT16"):
        ir.op.tensor.dequant(src, scale, scale)
    with pytest.raises(ValueError, match="rank-2 FP32 scale"):
        ir.op.tensor.dequant(result, result, scale)


@pytest.mark.parametrize("dequant", [False, True])
def test_tensor_row_coefficients_require_static_capacity(dequant):
    span = ir.Span.unknown()
    rows = ir.Var("rows", ir.ScalarType(pl.INDEX), span)

    def tensor(name, dtype, capacity, cols):
        view = ir.TensorView(layout=ir.TensorLayout.ND, valid_shape=[rows, cols])
        return ir.Var(name, ir.TensorType([capacity, cols], dtype, tensor_view=view), span)

    src = tensor("src", pl.INT8 if dequant else pl.FP32, 16, 64)
    scale = tensor("scale", pl.FP32, 16, 1)
    dynamic = tensor("dynamic", pl.FP32, rows, 1)
    op = ir.op.tensor.dequant if dequant else ir.op.tensor.quant
    op(src, scale, scale)  # The valid row count may be dynamic within a fixed capacity.
    with pytest.raises(ValueError, match="scale to have a positive static physical row count"):
        op(src, dynamic, scale)
    with pytest.raises(ValueError, match="offset to have a positive static physical row count"):
        op(src, scale, dynamic)


def test_gm_column_without_quant_preserves_ordinary_consumers():
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            src: pl.Tensor[[16, 64], pl.FP32],
            table: pl.Tensor[[16, 8], pl.FP32],
            out_0: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            out_1: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
        ) -> tuple[pl.Tensor[[16, 64], pl.FP32], pl.Tensor[[16, 1], pl.FP32]]:
            col = pl.slice(table, [16, 1], [0, 1])
            out_0 = pl.assemble(out_0, pl.add(src, col), [0, 0])
            out_1 = pl.assemble(out_1, pl.mul(col, 2.0), [0, 0])
            return out_0, out_1

    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend950)
    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(Program)
    mlir = codegen.PTOCodegen().generate(optimized)
    load = next(line for line in mlir.splitlines() if "pto.tload " in line and "16x1xf32" in line)
    assert "cols=1," in load and "blayout=col_major" in load
    assert "pto.trowexpandadd " in mlir and "pto.tmuls " in mlir
    assert "pto.tgetval" not in mlir


def test_pointwise_scale_load_preserves_gm_extent_and_pads_tile_capacity():
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            src: pl.Tensor[[5, 64], pl.FP32],
            table: pl.Tensor[[5, 8], pl.FP32],
            factor: pl.Tensor[[5, 1], pl.FP32],
            out: pl.Out[pl.Tensor[[5, 64], pl.INT8]],
        ) -> pl.Tensor[[5, 64], pl.INT8]:
            column = pl.slice(table, [5, 1], [0, 1])
            out = pl.assemble(out, pl.quant(src, pl.mul(column, factor)), [0, 0])
            return out

    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend950)
    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(Program)
    mlir = codegen.PTOCodegen().generate(optimized)
    factors = []

    class FactorLoads(ir.IRVisitor):
        def visit_assign_stmt(self, op: ir.AssignStmt) -> None:
            if (
                isinstance(op.value, ir.Call)
                and op.value.op.name == ir.get_op("tile.load").name
                and op.var.name_hint.startswith("factor")
            ):
                factors.append(op.var.type)
            super().visit_assign_stmt(op)

    FactorLoads().visit_program(optimized)
    assert len(factors) == 1
    factor_type = factors[0]
    assert isinstance(factor_type, ir.TileType)
    assert [_const_value(dim) for dim in factor_type.shape] == [5, 1]
    assert factor_type.memref is not None and factor_type.memref.size_ >= 32
    assert factor_type.tile_view is not None
    assert [_const_value(dim) for dim in factor_type.tile_view.stride] == [1, 8]
    load = next(line for line in mlir.splitlines() if "pto.tload " in line and "factor" in line)
    assert "partition_tensor_view<5x1xf32>" in load
    assert "rows=8, cols=1," in load and "blayout=col_major" in load
    assert "pto.tmul " in mlir and "pto.tquant " in mlir


def test_tensor_quant_preserves_returned_coefficient_view():
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            src: pl.Tensor[[5, 64], pl.FP32],
            codes_out: pl.Out[pl.Tensor[[5, 64], pl.INT8]],
            scale_out: pl.Out[pl.Tensor[[5, 1], pl.FP32]],
        ) -> tuple[pl.Tensor[[5, 64], pl.INT8], pl.Tensor[[5, 1], pl.FP32]]:
            scale = pl.full([5, 1], dtype=pl.FP32, value=3.0)
            codes = pl.quant(src, scale)
            codes_out = pl.assemble(codes_out, codes, [0, 0])
            scale_out = pl.assemble(scale_out, scale, [0, 0])
            return codes_out, scale_out

    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend950)
    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(Program)
    mlir = codegen.PTOCodegen().generate(optimized)
    assert "pto.tquant " in mlir
    assert mlir.count("pto.tstore ") == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
