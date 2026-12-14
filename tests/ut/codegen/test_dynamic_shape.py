# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for codegen with dynamic shape tensor parameters."""

# DSL function bodies are parsed as AST, not executed — suppress pyright errors
# from type-checking annotations that reference module-level DynVar names.
# pyright: reportUndefinedVariable=false

from pathlib import Path

import pypto.language as pl
import pytest
from pypto import backend, codegen, ir, passes
from pypto.backend import BackendType, pto_backend
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.language.diagnostics import ParserSyntaxError

M = pl.dynamic("M")
N = pl.dynamic("N")
VALID_ONLY = pl.dynamic("VALID_ONLY")


@pl.program
class AddKernelDynamic:
    """Add kernel with dynamic shape tensor parameters."""

    @pl.function(type=pl.FunctionType.InCore)
    def add_kernel(
        self,
        a: pl.Tensor[[M, N], pl.FP32],
        b: pl.Tensor[[M, N], pl.FP32],
        output: pl.Out[pl.Tensor[[M, N], pl.FP32]],
    ) -> pl.Tensor[[M, N], pl.FP32]:
        """Adds two tensors element-wise with dynamic shapes: result = a + b"""
        a_tile = pl.load(a, [0, 0], [128, 128], target_memory=pl.MemorySpace.Vec)
        b_tile = pl.load(b, [0, 0], [128, 128])
        result = pl.add(a_tile, b_tile)
        out = pl.store(result, [0, 0], output)
        return out


@pl.program
class AddKernelValidShape:
    """Add kernel with static tensors but dynamic valid_shape passed as scalars."""

    @pl.function(type=pl.FunctionType.InCore)
    def add_kernel(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        b: pl.Tensor[[128, 128], pl.FP32],
        output: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
        M: pl.Scalar[pl.INDEX],
        N: pl.Scalar[pl.INDEX],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        """Loads 128x128 tiles but marks only [M, N] as valid: result = a + b"""
        a_tile = pl.load(a, [0, 0], [128, 128], valid_shape=[M, N])
        b_tile = pl.load(b, [0, 0], [128, 128], valid_shape=[M, N])
        result = pl.add(a_tile, b_tile)
        out = pl.store(result, [0, 0], output)
        return out


@pl.program
class AddKernelValidShapeExpr:
    """Add kernel with valid_shape computed from a runtime expression (regression for #707)."""

    @pl.function(type=pl.FunctionType.InCore)
    def add_kernel(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        b: pl.Tensor[[128, 128], pl.FP32],
        output: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
        M: pl.Scalar[pl.INDEX],
        N: pl.Scalar[pl.INDEX],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        """valid_shape elements come from pl.min(...) — i.e. ir::Call, not ir::Var."""
        valid_m = pl.min(M, N)
        a_tile = pl.load(a, [0, 0], [128, 128], valid_shape=[valid_m, N])
        b_tile = pl.load(b, [0, 0], [128, 128], valid_shape=[valid_m, N])
        result = pl.add(a_tile, b_tile)
        out = pl.store(result, [0, 0], output)
        return out


@pl.program
class AddKernelLoopDynamic:
    """Add kernel with dynamic shape tensor parameters."""

    @pl.function(type=pl.FunctionType.InCore)
    def add_kernel(
        self,
        a: pl.Tensor[[M, 128], pl.FP32],
        b: pl.Tensor[[M, 128], pl.FP32],
        output: pl.Out[pl.Tensor[[M, 128], pl.FP32]],
    ) -> pl.Tensor[[M, 128], pl.FP32]:
        """Adds two tensors element-wise with dynamic shapes: result = a + b"""
        M = pl.tensor.dim(a, 0)
        for i, (out,) in pl.range(0, M, 2, init_values=(output,)):
            offset_1 = i * 2
            a_tile = pl.load(a, [offset_1, 0], [2, 128], target_memory=pl.MemorySpace.Vec)
            b_tile = pl.load(b, [offset_1, 0], [2, 128], target_memory=pl.MemorySpace.Vec)
            result = pl.add(a_tile, b_tile)
            updated: pl.Tensor[[M, 128], pl.FP32] = pl.store(result, [offset_1, 0], out)
            loop_out = pl.yield_(updated)
        return loop_out


@pl.program
class AddKernelCompositeDim:
    """Add kernel whose parameter shape carries a composite dim ``M * 2``."""

    @pl.function(type=pl.FunctionType.InCore)
    def add_kernel(
        self,
        a: pl.Tensor[[M * 2, N], pl.FP32],
        b: pl.Tensor[[M * 2, N], pl.FP32],
        output: pl.Out[pl.Tensor[[M * 2, N], pl.FP32]],
    ) -> pl.Tensor[[M * 2, N], pl.FP32]:
        """The ``2`` factor appears only inside the parameter shape expression."""
        a_tile = pl.load(a, [0, 0], [128, 128], target_memory=pl.MemorySpace.Vec)
        b_tile = pl.load(b, [0, 0], [128, 128])
        result = pl.add(a_tile, b_tile)
        out = pl.store(result, [0, 0], output)
        return out


def test_add_kernel_composite_dim_constant_declared():
    """A composite parameter dim ``M * 2`` declares its constant factor in MLIR.

    Regression: constants emitted while rendering ``make_tensor_view`` were
    appended to the constants section after it had already been flushed, so a
    factor unique to a shape expression (the ``2`` in ``M * 2``) was used by
    ``arith.muli`` without ever being declared — producing invalid MLIR that
    references an undefined ``%c2_index``.
    """
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    func = AddKernelCompositeDim.get_function("add_kernel")
    assert func is not None
    program = ir.Program([func], "test_add_kernel_composite", ir.Span.unknown())
    pm = PassManager.get_strategy(OptimizationStrategy.Default)
    optimized = pm.run_passes(program)

    gen = codegen.PTOCodegen()
    mlir_code = gen.generate(optimized)

    # The composite dim lowers to arith.muli M * 2 in the tensor view shape.
    assert "arith.muli %arg3, %c2_index : index" in mlir_code
    assert "shape = [%0, %arg4]" in mlir_code
    # The constant factor must be declared, not just referenced.
    assert "%c2_index = arith.constant 2 : index" in mlir_code
    # The declaration must precede every use (constants section is first).
    assert mlir_code.index("%c2_index = arith.constant") < mlir_code.index("arith.muli %arg3, %c2_index")


@pytest.mark.parametrize("rows", ["R", "4"], ids=["dynamic", "static"])
@pytest.mark.parametrize("spmd", [True, False], ids=["spmd", "direct"])
def test_column_slice_incore_input_keeps_parent_stride(tmp_path, rows, spmd):
    scope = (
        'pl.spmd(2, name_hint="read_row") as done'
        if spmd
        else 'pl.at(level=pl.Level.CORE_GROUP, name_hint="read_row")'
    )
    row = "pl.tile.get_block_idx()" if spmd else "1"
    program = pl.parse_program(f"""
R = pl.dynamic("R")

@pl.program
class Program:
    @pl.function
    def main(self, table: pl.Tensor[[{rows}, 64], pl.FP32],
             out: pl.Out[pl.Tensor[[2, 32], pl.FP32]]) -> pl.Tensor[[2, 32], pl.FP32]:
        rows = pl.tensor.dim(table, 0)
        half = pl.slice(table, [rows, 32], [0, 32])
        with {scope}:
            row = {row}
            tile = pl.load(half, [row, 0], [1, 32])
            out = pl.store(tile, [row, 0], out)
        return out
""")
    ir.compile(
        program,
        output_dir=str(tmp_path),
        backend_type=BackendType.Ascend950,
        skip_ptoas=True,
        dump_passes=False,
    )
    kernel = (tmp_path / "kernels/aiv/read_row.pto").read_text()
    input_view = next(
        line for line in kernel.splitlines() if "%half__ssa_v0_view = pto.make_tensor_view" in line
    )
    assert "strides = [%c64_index, %c1_index]" in input_view


def test_packed_windows_bind_each_calls_width_in_codegen(tmp_path, monkeypatch):
    program = pl.parse_program("""
W = pl.dynamic("W")

@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def read_row(self, x: pl.Tensor[[8, W], pl.FP32], out: pl.Out[pl.Tensor[[1, 32], pl.FP32]]):
        row = pl.load(x, [1, 0], [1, 32])
        out = pl.store(row, [0, 0], out)
        return

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, a: pl.Tensor[[16, 64], pl.FP32], b: pl.Tensor[[16, 96], pl.FP32],
             out_a: pl.Out[pl.Tensor[[1, 32], pl.FP32]], out_b: pl.Out[pl.Tensor[[1, 32], pl.FP32]]):
        first = pl.slice(a, [8, 64], [1, 0])
        second = pl.slice(b, [8, 96], [1, 0])
        self.read_row(first, out_a)
        self.read_row(second, out_b)
        return
""")

    # Exercise the orchestration, wrapper ABI and PTO emitters without requiring
    # the external assembler. Only its translated kernel body is unused here.
    def stub_ptoas(pto_path, output_path, ptoas_flags):
        Path(output_path).write_text("")

    monkeypatch.setattr(pto_backend, "_run_ptoas", stub_ptoas)
    ir.compile(program, output_dir=str(tmp_path), backend_type=BackendType.Ascend950, dump_passes=False)

    orchestration = (tmp_path / "orchestration/main.cpp").read_text()
    for task, window, parent, width in [(0, "first", "a", 64), (1, "second", "b", 96)]:
        shape = next(line for line in orchestration.splitlines() if f"{window}_shapes[2] =" in line)
        assert f"std::min<uint32_t>({width}, ext_{parent}.shapes[1]" in shape
        assert f"Tensor {window} = ext_{parent}.view({window}_shapes, {window}_offsets)" in orchestration
        assert f"params_t{task}.add_input({window})" in orchestration

    wrapper = (tmp_path / "kernels/aiv/read_row.cpp").read_text()
    assert "W = static_cast<int64_t>(x__ssa_v0_tensor->shapes[1])" in wrapper
    assert "read_row(x__ssa_v0, out__ssa_v0, W)" in wrapper
    kernel = (tmp_path / "ptoas/read_row.pto").read_text()
    assert "make_tensor_view %arg0, shape = [%c8_index, %arg2], strides = [%arg2, %c1_index]" in kernel


@pytest.mark.parametrize(
    ("kernel_type", "second_pitch", "error"),
    [
        ("InCore", "Q", None),
        ("InCore", "128", None),
        ("InCore", "96", "consistent static stride"),
        ("AIV", "P", "static physical strides"),
    ],
    ids=["symbolic", "matching", "conflict", "aiv"],
)
def test_dynamic_slice_to_static_formal_stride(tmp_path, capfd, kernel_type, second_pitch, error):
    program = pl.parse_program(f"""
P = pl.dynamic("P")
Q = pl.dynamic("Q")
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.{kernel_type})
    def read_row(self, x: pl.Tensor[[8, 128], pl.FP32], out: pl.Out[pl.Tensor[[1, 32], pl.FP32]]):
        row = pl.load(x, [1, 0], [1, 32])
        out = pl.store(row, [0, 0], out)
        return

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, a: pl.Tensor[[16, P], pl.FP32], b: pl.Tensor[[16, {second_pitch}], pl.FP32],
             cols: pl.Scalar[pl.INDEX], c: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
             d: pl.Out[pl.Tensor[[1, 32], pl.FP32]]):
        first = pl.slice(a, [8, cols], [1, 0])
        second = pl.slice(b, [8, cols], [1, 0])
        self.read_row(first, c)
        self.read_row(second, d)
        return
""")
    if error:
        with pytest.raises(ValueError, match=error):
            passes.optimize_orch_tensors()(program)
        assert "assumes stride" not in capfd.readouterr().err
        return

    ir.compile(program, output_dir=str(tmp_path), backend_type=BackendType.Ascend910, skip_ptoas=True)
    warnings = capfd.readouterr().err
    assert "read_row.x" in warnings
    assert "assumes stride 128 at axis 0" in warnings
    assert "physical stride P must match at runtime" in warnings
    assert ("physical stride Q must match at runtime" in warnings) == (second_pitch == "Q")
    kernel = next(tmp_path.rglob("read_row.pto")).read_text()
    view = next(line for line in kernel.splitlines() if "make_tensor_view %arg0," in line)
    assert "strides = [%c128_index, %c1_index]" in view


def test_packed_dynamic_single_row_keeps_symbolic_stride(tmp_path, capfd):
    program = pl.parse_program("""
N = pl.dynamic("N")
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def copy_row(self, x: pl.Tensor[[1, N], pl.FP32], out: pl.Out[pl.Tensor[[1, 32], pl.FP32]]):
        row = pl.load(x, [0, 0], [1, 32])
        out = pl.store(row, [0, 0], out)
        return

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[2, 1, N], pl.FP32], out: pl.Out[pl.Tensor[[1, 32], pl.FP32]]):
        plane = x[1]
        self.copy_row(plane, out)
        return
""")
    ir.compile(program, output_dir=str(tmp_path), backend_type=BackendType.Ascend910, skip_ptoas=True)
    assert "assumes stride" not in capfd.readouterr().err
    kernel = next(tmp_path.rglob("copy_row.pto")).read_text()
    view = next(line for line in kernel.splitlines() if "make_tensor_view %arg0," in line)
    assert "shape = [%c1_index, %arg2], strides = [%arg2, %c1_index]" in view


@pytest.mark.parametrize(
    ("width", "offset", "clamp", "row_stride"),
    [(64, 0, False, "%arg2"), (63, 1, False, "%c64_index"), (64, 1, True, "%c64_index")],
    ids=["whole_rows", "column_slice", "clamped_column_slice"],
)
@pytest.mark.parametrize("nested", [False, True], ids=["direct", "whole_row_subslice"])
def test_incore_singleton_batch_preserves_row_stride(tmp_path, width, offset, clamp, row_stride, nested):
    valid_width = min(width, 64 - offset)
    subslice = "part = pl.slice(window, [1, 8, pl.tensor.dim(window, 2)], [0, 0, 0])" if nested else ""
    operand = "part" if nested else "window"
    program = pl.parse_program(f"""
W = pl.dynamic("W")

@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def read_row(self, x: pl.Tensor[[1, 8, W], pl.FP32, pl.TensorView(valid_shape=[1, 8, {valid_width}])],
                 out: pl.Out[pl.Tensor[[1, 1, 32], pl.FP32]]) -> pl.Tensor[[1, 1, 32], pl.FP32]:
        tile = pl.load(x, [0, 1, 0], [1, 1, 32])
        return pl.store(tile, [0, 0, 0], out)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, data: pl.Tensor[[2, 8, 64], pl.FP32],
             out: pl.Out[pl.Tensor[[1, 1, 32], pl.FP32]]) -> pl.Tensor[[1, 1, 32], pl.FP32]:
        window = pl.slice(data, [1, 8, {width}], [0, 0, {offset}], clamp={clamp})
        {subslice}
        result = self.read_row({operand}, out)
        return result
""")
    ir.compile(program, output_dir=str(tmp_path), backend_type=BackendType.Ascend950, skip_ptoas=True)
    kernel = next(tmp_path.rglob("read_row.pto")).read_text()
    view = next(line for line in kernel.splitlines() if "make_tensor_view %arg0," in line)
    assert "shape = [%c1_index, %c8_index, %arg2]" in view
    assert f", {row_stride}, %c1_index]" in view


@pytest.mark.parametrize("clamped_first", [False, True])
@pytest.mark.parametrize("helper_width", ["64", "J"], ids=["static_width", "dynamic_width"])
def test_graph_forwarded_clamp_preserves_row_stride(tmp_path, clamped_first, helper_width):
    first, second = ("tail", "whole") if clamped_first else ("whole", "tail")
    tail_width = 64 if helper_width == "64" else 32
    program = pl.parse_program(f"""
W = pl.dynamic("W")
J = pl.dynamic("J")

@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def read_row(self, x: pl.Tensor[[1, 8, W], pl.FP32],
                 out: pl.Out[pl.Tensor[[1, 1, 32], pl.FP32]]) -> pl.Tensor[[1, 1, 32], pl.FP32]:
        tile = pl.load(x, [0, 1, 0], [1, 1, 32])
        return pl.store(tile, [0, 0, 0], out)

    @pl.function(type=pl.FunctionType.Graph)
    def helper(self, x: pl.Tensor[[1, 8, {helper_width}], pl.FP32],
               out: pl.Out[pl.Tensor[[1, 1, 32], pl.FP32]]) -> pl.Tensor[[1, 1, 32], pl.FP32]:
        result = self.read_row(x, out)
        return result

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, data: pl.Tensor[[2, 8, 64], pl.FP32], a: pl.Out[pl.Tensor[[1, 1, 32], pl.FP32]],
             b: pl.Out[pl.Tensor[[1, 1, 32], pl.FP32]]):
        whole = pl.slice(data, [1, 8, 64], [0, 0, 0])
        tail = pl.slice(data, [1, 8, {tail_width}], [0, 0, 1], clamp=True)
        a = self.helper({first}, a)
        b = self.helper({second}, b)
        return
""")
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        ir.compile(program, output_dir=str(tmp_path), backend_type=BackendType.Ascend950, skip_ptoas=True)
    kernel = next(tmp_path.rglob("read_row.pto")).read_text()
    view = next(line for line in kernel.splitlines() if "make_tensor_view %arg0," in line)
    assert "strides = [%c512_index, %c64_index, %c1_index]" in view


@pytest.mark.parametrize(
    ("parent_width", "window_width"), [(64, 64), (96, 64), (96, 96)], ids=["packed", "pitched", "wrong_width"]
)
def test_incore_dynamic_middle_extent_keeps_fixed_row_stride(tmp_path, parent_width, window_width):
    source = f"""
R = pl.dynamic("R")

@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def read_plane(self, x: pl.Tensor[[2, R, 64], pl.FP32], out: pl.Out[pl.Tensor[[1, 1, 32], pl.FP32]]):
        tile = pl.load(x, [1, 1, 0], [1, 1, 32])
        out = pl.store(tile, [0, 0, 0], out)
        return

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, a: pl.Tensor[[4, 8, 64], pl.FP32], b: pl.Tensor[[4, 16, {parent_width}], pl.FP32],
             c: pl.Out[pl.Tensor[[1, 1, 32], pl.FP32]], d: pl.Out[pl.Tensor[[1, 1, 32], pl.FP32]]):
        first = pl.slice(a, [2, 8, 64], [1, 0, 0])
        second = pl.slice(b, [2, 16, {window_width}], [1, 0, 0])
        self.read_plane(first, c)
        self.read_plane(second, d)
        return
"""
    if window_width != 64:
        with pytest.raises(ParserSyntaxError, match="expects extent 64 at axis 2, got 96"):
            pl.parse_program(source)
        return
    program = pl.parse_program(source)
    if parent_width != 64:
        # Both windows have width 64, but the cropped rows are 96 elements apart.
        with pytest.raises(ValueError, match="consistent static stride"):
            passes.optimize_orch_tensors()(program)
        return

    ir.compile(
        program,
        output_dir=str(tmp_path),
        backend_type=BackendType.Ascend950,
        skip_ptoas=True,
        dump_passes=False,
    )
    kernel = (tmp_path / "kernels/aiv/read_plane.pto").read_text()
    # Only the batch pitch changes (512 vs 1024). Both calls use the
    # current descriptor's R to compute R * 64 and retain a row pitch of 64.
    assert "%x__ssa_v0_s0 = arith.muli %c64_index, %arg2 : index" in kernel
    view = next(line for line in kernel.splitlines() if "make_tensor_view %arg0," in line)
    assert "shape = [%c2_index, %arg2, %c64_index]" in view
    assert "strides = [%x__ssa_v0_s0, %c64_index, %c1_index]" in view


@pytest.mark.parametrize("rows", [1, 2], ids=["single_row", "two_rows"])
def test_incore_cropped_rows_from_different_parent_pitches(tmp_path, rows):
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def copy_rows(self, x: pl.Tensor[[{rows}, 32], pl.FP32], dst: pl.Out[pl.Tensor[[{rows}, 32], pl.FP32]]):
        tile = pl.load(x, [0, 0], [{rows}, 32])
        dst = pl.store(tile, [0, 0], dst)
        return

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, a: pl.Tensor[[4, 64], pl.FP32], b: pl.Tensor[[4, 96], pl.FP32],
             c: pl.Out[pl.Tensor[[{rows}, 32], pl.FP32]], d: pl.Out[pl.Tensor[[{rows}, 32], pl.FP32]]):
        first = pl.slice(a, [{rows}, 32], [2, 8])
        second = pl.slice(b, [{rows}, 32], [2, 8])
        self.copy_rows(first, c)
        self.copy_rows(second, d)
        return
""")
    if rows == 2:
        with pytest.raises(ValueError, match="consistent static stride"):
            passes.optimize_orch_tensors()(program)
        return
    # A one-row view only indexes its columns. The parent pitch never contributes.
    ir.compile(program, output_dir=str(tmp_path), backend_type=BackendType.Ascend950, skip_ptoas=True)
    kernel = (tmp_path / "kernels/aiv/copy_rows.pto").read_text()
    view = next(line for line in kernel.splitlines() if "make_tensor_view %arg0," in line)
    assert "strides = [%c32_index, %c1_index]" in view


@pytest.mark.parametrize(
    ("rows_a", "rows_b", "pitch"),
    [(1, 1, 32), (2, 1, 64), (1, 2, 96), (2, 2, None)],
)
def test_dynamic_rows_require_agreement_only_on_multirow_calls(tmp_path, rows_a, rows_b, pitch):
    program = pl.parse_program(f"""
R = pl.dynamic("R")
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def last_row(self, x: pl.Tensor[[R, 32], pl.FP32], dst: pl.Out[pl.Tensor[[1, 32], pl.FP32]]):
        row = pl.load(x, [R - 1, 0], [1, 32])
        dst = pl.store(row, [0, 0], dst)
        return

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, a: pl.Tensor[[4, 64], pl.FP32], b: pl.Tensor[[4, 96], pl.FP32],
             c: pl.Out[pl.Tensor[[1, 32], pl.FP32]], d: pl.Out[pl.Tensor[[1, 32], pl.FP32]]):
        first = pl.slice(a, [{rows_a}, 32], [1, 0])
        second = pl.slice(b, [{rows_b}, 32], [1, 0])
        self.last_row(first, c)
        self.last_row(second, d)
        return
""")
    if pitch is None:
        with pytest.raises(ValueError, match="consistent static stride"):
            ir.compile(program, output_dir=str(tmp_path), backend_type=BackendType.Ascend950, skip_ptoas=True)
        return
    ir.compile(program, output_dir=str(tmp_path), backend_type=BackendType.Ascend950, skip_ptoas=True)
    kernel = next(tmp_path.rglob("last_row.pto")).read_text()
    view = next(line for line in kernel.splitlines() if "make_tensor_view %arg0," in line)
    assert f"strides = [%c{pitch}_index, %c1_index]" in view


@pytest.mark.parametrize("crop", [False, True], ids=["packed", "late_pitched_caller"])
def test_graph_full_width_window_uses_each_calls_packed_shape(tmp_path, crop):
    second = "pl.slice(b, [10, 64], [0, 8])" if crop else "b"
    program = pl.parse_program(f"""
W = pl.dynamic("W")

@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def copy_row(self, x: pl.Tensor[[8, W], pl.FP32], dst: pl.Out[pl.Tensor[[1, 32], pl.FP32]]):
        tile = pl.load(x, [1, 0], [1, 32])
        dst = pl.store(tile, [0, 0], dst)
        return

    @pl.function(type=pl.FunctionType.Graph)
    def helper(self, x: pl.Tensor[[10, W], pl.FP32], dst: pl.Out[pl.Tensor[[1, 32], pl.FP32]]):
        window = pl.slice(x, [8, W], [1, 0])
        self.copy_row(window, dst)
        return

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, a: pl.Tensor[[10, 64], pl.FP32], b: pl.Tensor[[10, 96], pl.FP32],
             c: pl.Out[pl.Tensor[[1, 32], pl.FP32]], d: pl.Out[pl.Tensor[[1, 32], pl.FP32]]):
        self.helper(a, c)
        self.helper({second}, d)
        return
""")
    if crop:
        # The graph sees logical width 64, but the second caller's rows are 96 apart.
        with pytest.raises(ValueError, match="consistent static stride"):
            passes.optimize_orch_tensors()(program)
        return
    ir.compile(program, output_dir=str(tmp_path), backend_type=BackendType.Ascend950, skip_ptoas=True)
    kernel = next(tmp_path.rglob("copy_row.pto")).read_text()
    view = next(line for line in kernel.splitlines() if "make_tensor_view %arg0," in line)
    assert "shape = [%c8_index, %arg2], strides = [%arg2, %c1_index]" in view


@pytest.mark.parametrize("tail_rows", [1, 2])
def test_dynamic_packed_width_with_a_cropped_graph_tail(tmp_path, tail_rows):
    program = pl.parse_program(f"""
R = pl.dynamic("R")
W = pl.dynamic("W")
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def last_row(self, x: pl.Tensor[[R, W], pl.FP32], out: pl.Out[pl.Tensor[[1, 32], pl.FP32]]):
        row = pl.load(x, [R - 1, 0], [1, 32])
        out = pl.store(row, [0, 0], out)
        return

    @pl.function(type=pl.FunctionType.Graph)
    def tail(self, x: pl.Tensor[[4, 96], pl.FP32], out: pl.Out[pl.Tensor[[1, 32], pl.FP32]]):
        part = pl.slice(x, [{tail_rows}, 32], [1, 0])
        self.last_row(part, out)
        return

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, a: pl.Tensor[[4, 64], pl.FP32], b: pl.Tensor[[4, 96], pl.FP32],
             c: pl.Out[pl.Tensor[[1, 32], pl.FP32]], d: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
             e: pl.Out[pl.Tensor[[1, 32], pl.FP32]]):
        first = pl.slice(a, [2, 64], [1, 0])
        second = pl.slice(b, [2, 96], [1, 0])
        self.last_row(first, c)
        self.last_row(second, d)
        self.tail(b, e)
        return
""")
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        if tail_rows == 2:
            with pytest.raises(ValueError, match="consistent static stride"):
                ir.compile(
                    program, output_dir=str(tmp_path), backend_type=BackendType.Ascend950, skip_ptoas=True
                )
            return
        ir.compile(program, output_dir=str(tmp_path), backend_type=BackendType.Ascend950, skip_ptoas=True)
    kernel = next(tmp_path.rglob("last_row.pto")).read_text()
    view = next(line for line in kernel.splitlines() if "make_tensor_view %arg0," in line)
    assert "shape = [%arg2, %arg3], strides = [%arg3, %c1_index]" in view


@pytest.mark.parametrize("padding", [32, 16], ids=["matching", "wrong_pitch"])
def test_incore_cropped_windows_keep_declared_symbolic_pitch(tmp_path, padding):
    program = pl.parse_program(f"""
W = pl.dynamic("W")

@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def copy_row(self, x: pl.Tensor[[8, W], pl.FP32, pl.TensorView(stride=[W + {padding}, 1])],
                 dst: pl.Out[pl.Tensor[[1, 32], pl.FP32]]):
        tile = pl.load(x, [1, 0], [1, 32])
        dst = pl.store(tile, [0, 0], dst)
        return

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, a: pl.Tensor[[10, 64], pl.FP32], b: pl.Tensor[[10, 96], pl.FP32],
             c: pl.Out[pl.Tensor[[1, 32], pl.FP32]], d: pl.Out[pl.Tensor[[1, 32], pl.FP32]]):
        first = pl.slice(a, [8, 32], [1, 0])
        second = pl.slice(b, [8, 64], [1, 0])
        self.copy_row(first, c)
        self.copy_row(second, d)
        return
""")
    if padding != 32:
        with pytest.raises(ValueError, match="explicit physical strides at axis 0"):
            passes.optimize_orch_tensors()(program)
        return
    ir.compile(program, output_dir=str(tmp_path), backend_type=BackendType.Ascend950, skip_ptoas=True)
    kernel = (tmp_path / "kernels/aiv/copy_row.pto").read_text()
    # Both calls use the same expression for row pitch, with W bound to 32 and 64.
    add = next(line for line in kernel.splitlines() if "arith.addi %arg2, %c32_index" in line)
    pitch = add.split(" = ")[0].strip()
    view = next(line for line in kernel.splitlines() if "make_tensor_view %arg0," in line)
    assert f"strides = [{pitch}, %c1_index]" in view


@pytest.mark.parametrize("projection", ["index", "trim", "trim_dynamic", "transpose_drop", "transpose_keep"])
@pytest.mark.parametrize("pitch", [64, 96], ids=["packed", "cropped"])
def test_graph_slice_projects_stride_agreement(tmp_path, projection, pitch):
    plane = {
        "index": "plane = x[1]",
        "trim": "plane = pl.slice(x, [1, 8, 64], [1, 0, 0], drop_dims=[0])",
        "trim_dynamic": "plane = pl.slice(x, [1, R, 64], [1, 0, 0], drop_dims=[0])",
        "transpose_drop": """swapped = pl.tensor.transpose(x, 0, 1)
        plane = pl.slice(swapped, [R, 1, 64], [0, 1, 0], drop_dims=[1])""",
        "transpose_keep": """swapped = pl.tensor.transpose(x, 0, 1)
        plane = pl.slice(swapped, [1, 2, 64], [0, 0, 0], drop_dims=[0])""",
    }[projection]
    rows = {"trim": "8", "transpose_keep": "2"}.get(projection, "R")
    program = pl.parse_program(f"""
R = pl.dynamic("R")
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def read_row(self, x: pl.Tensor[[{rows}, 64], pl.FP32], dst: pl.Out[pl.Tensor[[1, 32], pl.FP32]]):
        tile = pl.load(x, [{rows} - 1, 0], [1, 32])
        dst = pl.store(tile, [0, 0], dst)
        return

    @pl.function(type=pl.FunctionType.Graph)
    def helper(self, x: pl.Tensor[[2, R, 64], pl.FP32], dst: pl.Out[pl.Tensor[[1, 32], pl.FP32]]):
        {plane}
        self.read_row(plane, dst)
        return

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, a: pl.Tensor[[2, 8, 64], pl.FP32], b: pl.Tensor[[2, 16, {pitch}], pl.FP32],
             c: pl.Out[pl.Tensor[[1, 32], pl.FP32]], d: pl.Out[pl.Tensor[[1, 32], pl.FP32]]):
        self.helper(a, c)
        second = pl.slice(b, [2, 16, 64], [0, 0, 0])
        self.helper(second, d)
        return
""")
    # The batch pitch always changes. The transpose can move it onto the
    # surviving row axis; cropping also changes the actual row pitch.
    if pitch != 64 or projection == "transpose_keep":
        with pytest.raises(ValueError, match="consistent static stride"):
            passes.optimize_orch_tensors()(program)
        return

    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        ir.compile(
            program,
            output_dir=str(tmp_path),
            backend_type=BackendType.Ascend950,
            skip_ptoas=True,
            dump_passes=False,
        )
    kernel = next(tmp_path.rglob("read_row.pto")).read_text()
    view = next(line for line in kernel.splitlines() if "make_tensor_view %arg0," in line)
    assert "strides = [%c64_index, %c1_index]" in view


def test_add_kernel_dynamic_shape_pto_codegen():
    """Test PTO codegen generates correct signature and tensor views for dynamic shapes."""
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    func = AddKernelDynamic.get_function("add_kernel")
    assert func is not None
    program = ir.Program([func], "test_add_kernel", ir.Span.unknown())
    pm = PassManager.get_strategy(OptimizationStrategy.Default)
    optimized = pm.run_passes(program)

    gen = codegen.PTOCodegen()
    mlir_code = gen.generate(optimized)

    # Dynamic index params appended to function signature
    assert "%arg3: index" in mlir_code
    assert "%arg4: index" in mlir_code
    # Dynamic dim variables used in make_tensor_view shape and strides
    assert "shape = [%arg3, %arg4]" in mlir_code
    assert "strides = [%arg4, %c1_index]" in mlir_code
    # Dynamic type annotation uses wildcard
    assert "!pto.tensor_view<?x?xf32>" in mlir_code
    # Dynamic dims must not appear as zero constants in make_tensor_view shape
    assert "shape = [%c0_index" not in mlir_code


@pytest.mark.parametrize("enabled", [True, False])
def test_add_kernel_valid_shape_pto_codegen(enabled):
    """Test PTO codegen handles load with valid_shape: tile allocated from shapes, M/N as index scalars."""
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    func = AddKernelValidShape.get_function("add_kernel")
    assert func is not None
    program = ir.Program([func], "test_add_kernel_valid_shape", ir.Span.unknown())
    with passes.PassContext([], enable_buffer_ir=enabled):
        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        optimized = pm.run_passes(program)

    gen = codegen.PTOCodegen()
    mlir_code = gen.generate(optimized)

    # Scalar params M and N appear in the function signature as index type
    assert "%arg3: index" in mlir_code
    assert "%arg4: index" in mlir_code
    # Static tensor views use constant dims from the 128x128 tensor type
    assert "shape = [%c128_index, %c128_index]" in mlir_code
    assert "strides = [%c128_index, %c1_index]" in mlir_code
    assert "!pto.tensor_view<?x?xf32>" in mlir_code
    # partition_view follows valid_shape (dynamic %arg3, %arg4) so the DMA
    # only fetches the valid region from GM. The partition_view type therefore
    # uses dynamic dims and its sizes use the valid_shape SSA values directly.
    assert "partition_tensor_view<?x?xf32>" in mlir_code
    assert "sizes = [%arg3, %arg4]" in mlir_code
    # tload is generated for each load
    assert "pto.tload" in mlir_code
    # alloc_tile has dynamic type (v_row=?, v_col=?) with dynamic operands
    assert "v_row=?" in mlir_code
    assert "v_col=?" in mlir_code
    if enabled:
        updates = [line for line in mlir_code.splitlines() if "pto.set_validshape" in line]
        assert updates and all("%arg3, %arg4" in line for line in updates)
    else:
        # The legacy allocation initializes directly from the runtime operands.
        assert "valid_row = %arg3" in mlir_code
        assert "valid_col = %arg4" in mlir_code
    # Default Buffer updates metadata at definitions and skips empty data ops.
    # Off retains the legacy allocation-only initialization.
    assert ("pto.set_validshape" in mlir_code) == enabled
    assert "scf.if" in mlir_code  # Both emitters guard runtime-empty GM windows.


def test_add_kernel_valid_shape_expr_pto_codegen():
    """Regression for #707: alloc_tile must emit valid_row/valid_col operands when the
    valid_shape element is an arbitrary expression (e.g. pl.min(...)), not just an ir::Var.
    """
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    func = AddKernelValidShapeExpr.get_function("add_kernel")
    assert func is not None
    program = ir.Program([func], "test_add_kernel_valid_shape_expr", ir.Span.unknown())
    pm = PassManager.get_strategy(OptimizationStrategy.Default)
    optimized = pm.run_passes(program)

    gen = codegen.PTOCodegen()
    mlir_code = gen.generate(optimized)

    # The runtime min(M, N) must lower to an MLIR arith.minsi op.
    assert "arith.minsi" in mlir_code, "pl.min should lower to arith.minsi; codegen did not visit the expr"
    # alloc_tile type must be dynamic in the row dim (computed from min result).
    assert "v_row=?" in mlir_code
    # alloc_tile must carry a valid_row operand referencing the min SSA value
    # (without the fix this was empty, causing PTOAS verification to fail).
    assert "valid_row = %" in mlir_code, (
        "alloc_tile must emit valid_row operand even when the source is ir::Call"
    )
    # The N dimension still uses the scalar arg directly.
    assert "valid_col = %" in mlir_code


def test_add_kernel_loop_dynamic_pto_codegen():
    """Test that tensor.dim result variable is correctly mapped to the MLIR shape arg."""
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    func = AddKernelLoopDynamic.get_function("add_kernel")
    assert func is not None
    program = ir.Program([func], "test_add_kernel_loop", ir.Span.unknown())
    pm = PassManager.get_strategy(OptimizationStrategy.Default)
    optimized = pm.run_passes(program)

    gen = codegen.PTOCodegen()
    mlir_code = gen.generate(optimized)

    # M is the dynamic dim passed as trailing index arg (%arg3)
    assert "%arg3: index" in mlir_code
    # scf.for loop bound should use %arg3 (M resolved via tensor.dim)
    assert "to %arg3" in mlir_code
    # offset_1 = i * 2 must appear as a real SSA value in partition_view offsets (not blank)
    assert "offsets = [, " not in mlir_code


@pl.program
class AddKernelTypeOnlyValidShape:
    """valid_shape names a dyn symbol that exists only in the annotation.

    VALID_ONLY is not a physical dimension and not a scalar parameter, so nothing
    in the kernel binds it as written. MaterializeValidShapeSymbols appends it as
    a trailing Scalar[INDEX] parameter so the extent arrives at run time.
    """

    @pl.function(type=pl.FunctionType.InCore)
    def add_kernel(
        self,
        a: pl.Tensor[
            [M, N],
            pl.FP32,
            pl.TensorView(valid_shape=[M, VALID_ONLY], layout=pl.TensorLayout.ND),
        ],
        output: pl.Out[pl.Tensor[[M, N], pl.FP32]],
    ) -> pl.Tensor[[M, N], pl.FP32]:
        """Loads the full tile; the load intersects with the source valid region."""
        a_tile = pl.load(a, [0, 0], [128, 128], target_memory=pl.MemorySpace.Vec)
        result = pl.exp(a_tile)
        return pl.store(result, [0, 0], output)


def test_type_only_valid_shape_symbol_becomes_a_kernel_argument():
    """A valid_shape-only symbol must reach codegen as a real runtime argument.

    Regression: codegen used to log 'not found in MLIR mapping' and continue,
    emitting an operand-less `arith.minsi , %c128_index : index` that surfaced
    much later as an opaque ptoas 'expected SSA operand' parse error.
    """
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    func = AddKernelTypeOnlyValidShape.get_function("add_kernel")
    assert func is not None
    program = ir.Program([func], "test_type_only_valid_shape", ir.Span.unknown())
    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)

    gen = codegen.PTOCodegen()
    mlir_code = gen.generate(optimized)

    # VALID_ONLY is a scalar param, so it precedes the M/N dyn-dim args:
    # [tensors..., scalars...] then the trailing dyn dims.
    assert "%arg2: index, %arg3: index, %arg4: index" in mlir_code
    # The load's valid extent is min(VALID_ONLY, 128) and both operands are real.
    assert "arith.minsi %arg2, %c128_index" in mlir_code
    # No operand may be blank -- that is the malformed form this guards against.
    assert "arith.minsi ," not in mlir_code
    assert "valid_col = %0" in mlir_code


def test_valid_shape_symbol_only_in_compound_slot_is_rejected():
    """A symbol reachable only through a compound slot cannot be read back.

    The call site binds a symbol by reading the actual argument's valid_shape at
    the same position, so the declared slot has to name the symbol on its own.
    """
    scaled = pl.dynamic("VALID_SCALED")

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            a: pl.Tensor[
                [M, N],
                pl.FP32,
                pl.TensorView(valid_shape=[M, scaled * 2], layout=pl.TensorLayout.ND),
            ],
            output: pl.Out[pl.Tensor[[M, N], pl.FP32]],
        ) -> pl.Tensor[[M, N], pl.FP32]:
            a_tile = pl.load(a, [0, 0], [128, 128], target_memory=pl.MemorySpace.Vec)
            return pl.store(a_tile, [0, 0], output)

    func = P.get_function("kernel")
    assert func is not None
    program = ir.Program([func], "test_compound_valid_shape", ir.Span.unknown())
    with pytest.raises(ValueError, match="VALID_SCALED") as exc_info:
        PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
    assert "compound valid_shape expression" in str(exc_info.value)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
