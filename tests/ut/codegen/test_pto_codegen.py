# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for PTOCodegen - MLIR generation from PyPTO IR.

The new PTOCodegen generates PTO-ISA MLIR dialect instead of PTO assembly.
Tests verify:
- Correct MLIR module structure
- Proper function signatures with tensor pointers
- make_tensor_view generation for tensor parameters
- alloc_tile generation for tile buffers
- Operator lowering (tile.load/store/mul/adds -> pto.tload/tstore/tmul/tadds)
- SSA form with correct variable naming
"""

import math
import re
import shutil
import struct
import subprocess

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import DataType, InternalError, arith, backend, codegen, ir, passes
from pypto.backend import BackendType, pto_backend
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend.pto_backend import (
    _emit_group_output,
    _format_error_report,
    _generate_arg_unpacking,
    _generate_kernel_wrapper,
    _get_error_summary,
    _preprocess_ptoas_output,
    _uses_bf16_to_fp16_tile_cast,
    _uses_dynamic_subblock_id,
    _uses_reg_saturation,
    generate,
)
from pypto.ir import OptimizationStrategy, PassManager
from pypto.ir.builder import IRBuilder
from pypto.ir.op import tensor as tensor_ops
from pypto.ir.op import tile
from pypto.language.diagnostics import InvalidOperationError

PTOCodegen = codegen.PTOCodegen

# Dynamic shape variables for wrapper dispatch tests
_TH = pl.dynamic("TH")
_TW = pl.dynamic("TW")


@pytest.fixture(autouse=True)
def _setup_backend():
    """Configure PTO backend before each test."""
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    yield
    backend.reset_for_testing()


@pl.program
class _DynKernel:
    """Dynamic shape kernel used in wrapper dispatch tests."""

    @pl.function(type=pl.FunctionType.InCore)
    def dyn_func(
        self,
        a: pl.Tensor[[_TH, _TW], pl.FP32],
        b: pl.Tensor[[_TH, _TW], pl.FP32],
        output: pl.Out[pl.Tensor[[_TH, _TW], pl.FP32]],
    ) -> pl.Tensor[[_TH, _TW], pl.FP32]:
        a_tile = pl.load(a, [0, 0], [128, 128])
        b_tile = pl.load(b, [0, 0], [128, 128])
        result = pl.add(a_tile, b_tile)
        return pl.store(result, [0, 0], output)


def _get_dyn_incore_func():
    """Return the transformed InCore function from _DynKernel."""
    transformed = _run_default_passes(_DynKernel)
    for func in transformed.functions.values():
        if ir.is_incore_type(func.func_type):
            return func
    raise RuntimeError("No InCore function found in _DynKernel")


def _get_dyn_expr_incore_func():
    """Return transformed InCore function with shape dim expression (BATCH * 128)."""
    span = ir.Span.unknown()
    idx = DataType.INDEX
    batch_var = ir.Var("BATCH", ir.ScalarType(idx), span)
    dim_expr = ir.Mul(batch_var, ir.ConstInt(128, idx, span), idx, span)
    tensor_ty = ir.TensorType([dim_expr, ir.ConstInt(128, idx, span)], DataType.BF16)

    ib = IRBuilder()
    with ib.function("dyn_expr_func", type=ir.FunctionType.InCore) as f:
        q = f.param("q", tensor_ty)
        out = f.param("out", tensor_ty)
        # No pass pipeline runs here, so InferTileMemorySpace never places this tile —
        # pin the space explicitly the way the pass would.
        q_tile = ib.let("q_tile", tile.load(q, [0, 0], [16, 128], target_memory=ir.MemorySpace.Vec))
        ret = ib.let("ret", tile.store(q_tile, [0, 0], out))
        f.return_type(tensor_ty)
        ib.return_stmt(ret)

    return f.get_result()


def _get_mlir_code(result):
    """Normalize generate() result to MLIR string (support both str and dict)."""
    return result if isinstance(result, str) else "".join(result.values())


def _run_default_passes(program_cls):
    """Run the default pass pipeline for a program class."""
    pm = PassManager.get_strategy(OptimizationStrategy.Default)
    return pm.run_passes(program_cls)


def _generate_mlir(program: ir.Program) -> str:
    """Generate MLIR for an already-built program."""
    return _get_mlir_code(PTOCodegen().generate(program))


def _generate_default_mlir(program_cls) -> str:
    """Run default passes then generate MLIR for a program class."""
    return _generate_mlir(_run_default_passes(program_cls))


def _get_mlir_lines(mlir_code: str) -> list[str]:
    """Return stripped MLIR lines for line-oriented assertions."""
    return [line.strip() for line in mlir_code.splitlines()]


def _get_alloc_tile_lines(mlir_code: str) -> list[str]:
    """Return normalized alloc_tile lines from generated MLIR."""
    return [line.strip() for line in mlir_code.splitlines() if "pto.alloc_tile" in line]


def _find_lines(lines: list[str], token: str, *, startswith: bool = False) -> list[str]:
    """Return MLIR lines matching a token."""
    if startswith:
        return [line for line in lines if line.startswith(token)]
    return [line for line in lines if token in line]


def _single_line(lines: list[str], token: str, *, startswith: bool = False) -> str:
    """Return the single MLIR line matching a token."""
    matched = _find_lines(lines, token, startswith=startswith)
    assert len(matched) == 1, f"Expected one line containing {token!r}, got: {matched}"
    return matched[0]


def test_gm_scalar_write_between_converted_ops_keeps_store_and_reload():
    """The GM side effect survives the full pipeline, between its two loads."""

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

    mlir = _generate_default_mlir(Before)
    lines = _get_mlir_lines(mlir)
    scalar_store = _single_line(lines, "pto.store ")
    assert ", %arg0[" in scalar_store, "the scalar store must target the original x pointer"
    assert "pto.tsetval" not in mlir, "a GM write must not be redirected into a UB tile"
    loads = [line for line in lines if "pto.tload " in line]
    assert len(loads) == 2, "the second computation must reload x after its GM write"
    assert lines.index(loads[0]) < lines.index(scalar_store) < lines.index(loads[1])
    assert mlir.count("pto.tstore ") == 2, "only the two output tensors need bulk stores"


SAMPLE_PTOAS_OUTPUT = """\
#include "pto/pto-inst.hpp"
using namespace pto;

\ttemplate <typename To, typename From>
\tstatic inline To ptoas_bitcast(From from) {
\t  static_assert(sizeof(To) == sizeof(From), "ptoas_bitcast: size mismatch");
\t  To to;
\t  __builtin_memcpy(&to, &from, sizeof(To));
\t  return to;
\t}
\t
__global__ AICORE void test_func(__gm__ float* v1, float v2, __gm__ float* v3) {
  TLOAD(v1);
  TADDS(v2);
  TSTORE(v3);
  return;
}
"""

SAMPLE_GROUPED_SPLIT_PTOAS_OUTPUT = """\
#include "pto/pto-inst.hpp"
using namespace pto;

AICORE void split_cube(__gm__ float* v1) {
  return;
}

AICORE void split_vec(__gm__ float* v1, int32_t v4) {
  auto v2 = TPipe<0, Direction::DIR_C2V, 512, 8, 2, false>(v1, 0, 0);
  Tile<TileType::Vec, float, 8, 16, BLayout::RowMajor> v3;
  TPOP<TPipe<0, Direction::DIR_C2V, 512, 8, 2, false>,
       Tile<TileType::Vec, float, 8, 16, BLayout::RowMajor>,
       TileSplitAxis::TILE_UP_DOWN>(v2, v3);
  return;
}
"""


def _split_ptoas_output_for(
    func_name: str,
    *,
    runtime_lane_param: bool = False,
    direction: str = "DIR_C2V",
    include_push: bool = False,
) -> str:
    """Return one split PTOAS function, optionally with a V2C push."""

    params = "__gm__ float* v1"
    if runtime_lane_param:
        params += ", int32_t v2"
    pipe = "v3" if runtime_lane_param else "v2"
    popped = "v4" if runtime_lane_param else "v3"
    produced = "v5" if runtime_lane_param else "v4"
    push = ""
    if include_push:
        push = f"""\
  TPUSH<TPipe<0, Direction::{direction}, 1024, 4, 2, false>,
        Tile<TileType::Vec, bfloat16_t, 8, 16, BLayout::RowMajor>,
        TileSplitAxis::TILE_UP_DOWN>({pipe}, {produced});
"""
    return f"""\
#include "pto/pto-inst.hpp"
using namespace pto;

AICORE void {func_name}({params}) {{
  auto {pipe} = TPipe<0, Direction::{direction}, 1024, 4, 2, false>(v1, 0, 0);
  Tile<TileType::Vec, float, 8, 16, BLayout::RowMajor> {popped};
  Tile<TileType::Vec, bfloat16_t, 8, 16, BLayout::RowMajor> {produced};
  TPOP<TPipe<0, Direction::{direction}, 1024, 4, 2, false>,
       Tile<TileType::Vec, float, 8, 16, BLayout::RowMajor>,
       TileSplitAxis::TILE_UP_DOWN>({pipe}, {popped});
{push}
  return;
}}
"""


def _make_func(name, params_spec):
    """Build a Function from parameter specs.

    Args:
        name: Function name.
        params_spec: list of (param_name, "tensor"|"scalar") tuples.

    Returns:
        ir.Function with InCore type.
    """
    ib = IRBuilder()
    with ib.function(name, type=ir.FunctionType.InCore) as f:
        param_vars = []
        for pname, kind in params_spec:
            if kind == "tensor":
                param_vars.append(f.param(pname, ir.TensorType([16, 16], DataType.FP32)))
            elif kind == "scalar":
                param_vars.append(f.param(pname, ir.ScalarType(DataType.FP32)))

        # Minimal body: load first tensor param → store
        tensor_params = [v for v, (_, k) in zip(param_vars, params_spec) if k == "tensor"]
        if len(tensor_params) >= 2:
            t = ib.let("t", tile.load(tensor_params[0], [0, 0], [16, 16]))
            result = ib.let("result", tile.store(t, [0, 0], tensor_params[-1]))
            f.return_type(ir.TensorType([16, 16], DataType.FP32))
            ib.return_stmt(result)
        elif len(tensor_params) == 1:
            t = ib.let("t", tile.load(tensor_params[0], [0, 0], [16, 16]))
            result = ib.let("result", tile.store(t, [0, 0], tensor_params[0]))
            f.return_type(ir.TensorType([16, 16], DataType.FP32))
            ib.return_stmt(result)
        else:
            f.return_type(ir.ScalarType(DataType.FP32))
            ib.return_stmt(param_vars[0])

    return f.get_result()


def test_pto_codegen_basic_mlir_structure():
    """Test that PTOCodegen generates valid MLIR module structure."""

    @pl.program
    class BasicProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def test_func(self, a: pl.Tensor[[32, 32], pl.FP32], b: pl.Tensor[[32, 32], pl.FP32]):
            tile_a = pl.load(a, offsets=[0, 0], shapes=[32, 32])
            tile_b = pl.add(tile_a, 1.0)
            pl.store(tile_b, offsets=[0, 0], output_tensor=b)

    mlir_code = _generate_default_mlir(BasicProgram)

    # Verify MLIR module structure
    assert "module attributes {pto.target_arch =" in mlir_code
    assert "func.func @test_func" in mlir_code
    assert "return" in mlir_code
    assert "}" in mlir_code


def test_pto_codegen_tensor_parameters():
    """Test that tensor parameters generate correct make_tensor_view."""

    @pl.program
    class TensorParamProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def tensor_param_func(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            input_b: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Tensor[[64, 64], pl.FP32],
        ):
            tile_a = pl.load(input_a, offsets=[0, 0], shapes=[32, 32])
            tile_b = pl.load(input_b, offsets=[0, 0], shapes=[32, 32])
            tile_c = pl.mul(tile_a, tile_b)
            pl.store(tile_c, offsets=[0, 0], output_tensor=output)

    mlir_code = _generate_default_mlir(TensorParamProgram)

    # Verify function signature with pointer types
    assert "%arg0: !pto.ptr<f32>" in mlir_code
    assert "%arg1: !pto.ptr<f32>" in mlir_code
    assert "%arg2: !pto.ptr<f32>" in mlir_code

    # Verify make_tensor_view generation
    assert "pto.make_tensor_view" in mlir_code
    assert "shape = [%c64_index, %c64_index]" in mlir_code or "shape = [%c32_index, %c32_index]" in mlir_code
    assert "strides = " in mlir_code
    assert "} : !pto.tensor_view" in mlir_code
    assert "!pto.tensor_view<?x?xf32>" in mlir_code


def test_pto_codegen_collects_dynamic_var_from_shape_expr():
    """Regression: dynamic var under shape expression must be appended as index arg."""
    func = _get_dyn_expr_incore_func()
    program = ir.Program([func], "dyn_expr_prog_checked", ir.Span.unknown())
    mlir_code = _generate_mlir(program)

    assert "func.func @dyn_expr_func(" in mlir_code
    # q/out are tensor args (arg0/arg1); dynamic BATCH should be appended as arg2.
    assert "%arg2: index" in mlir_code
    # Shape's trailing static dim remains 128.
    assert ", %c128_index]" in mlir_code


def test_pto_codegen_alloc_tile():
    """Test that tile buffers generate alloc_tile operations."""

    @pl.program
    class AllocTileProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def alloc_test(self, a: pl.Tensor[[32, 32], pl.FP32], b: pl.Tensor[[32, 32], pl.FP32]):
            tile_a = pl.load(a, offsets=[0, 0], shapes=[32, 32])
            tile_b = pl.load(a, offsets=[0, 0], shapes=[32, 32])
            tile_c = pl.mul(tile_a, tile_b)
            pl.store(tile_c, offsets=[0, 0], output_tensor=b)

    alloc_lines = _get_alloc_tile_lines(_generate_default_mlir(AllocTileProgram))
    assert len(alloc_lines) > 0, "Expected at least one alloc_tile"
    for alloc_line in alloc_lines:
        assert "loc=vec" in alloc_line, f"Expected vector alloc_tile, got: {alloc_line}"
        assert "dtype=f32" in alloc_line, f"Expected f32 alloc_tile, got: {alloc_line}"
        assert "rows=32, cols=32" in alloc_line, f"Expected 32x32 alloc_tile, got: {alloc_line}"


def test_pto_codegen_mat_tile_uses_col_major_blayout():
    """Mat tiles must lower with blayout=col_major even after tile_view canonicalization.

    The ``Mat`` memory space's implicit view is ``blayout=col_major, slayout=row_major``.
    When the constructor canonicalizes a Mat tile's tile_view to ``None``, codegen must
    still surface ``col_major`` via the effective view; otherwise ``pto.tmatmul`` rejects
    the operand on Ascend backends ("expects dst to use the col_major blayout").
    """

    @pl.program
    class MatTileProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def f(self, qi: pl.Tensor[[16, 128], pl.BF16]):
            _q_tile: pl.Tile[[16, 128], pl.BF16] = pl.load(
                qi, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat
            )

    alloc_lines = _get_alloc_tile_lines(_generate_default_mlir(MatTileProgram))
    mat_allocs = [line for line in alloc_lines if "loc=mat" in line]
    assert len(mat_allocs) >= 1, f"Expected at least one mat alloc_tile, got: {alloc_lines}"
    for line in mat_allocs:
        assert "blayout=col_major" in line, f"Expected col_major blayout for Mat tile, got: {line}"
        assert "slayout=row_major" in line, f"Expected row_major slayout for Mat tile, got: {line}"


def test_pto_codegen_matmul_accepts_matching_partial_valid_k():
    """Both operands use K=255 inside physical tiles with K=256."""

    @pl.program
    class PartialKMatmulProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            lhs: pl.Tensor[[16, 256], pl.FP16],
            rhs: pl.Tensor[[256, 16], pl.FP16],
            output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            lhs_mat: pl.Tile[
                [16, 256],
                pl.FP16,
                pl.MemorySpace.Mat,
                pl.TileView(valid_shape=[16, 255]),
            ] = pl.load(
                lhs,
                [0, 0],
                [16, 256],
                valid_shape=[16, 255],
                target_memory=pl.MemorySpace.Mat,
            )
            rhs_mat = pl.load(rhs, [0, 0], [256, 16], valid_shape=[255, 16], target_memory=pl.MemorySpace.Mat)
            lhs_left = pl.move(lhs_mat, target_memory=pl.MemorySpace.Left)
            rhs_right = pl.move(rhs_mat, target_memory=pl.MemorySpace.Right)
            result: pl.Tile[
                [16, 16],
                pl.FP32,
                pl.MemorySpace.Acc,
                pl.TileView(valid_shape=[16, 16]),
            ] = pl.matmul(lhs_left, rhs_right)
            return pl.store(result, [0, 0], output)

    mlir_code = _generate_default_mlir(PartialKMatmulProgram)
    assert "pto.tmatmul" in mlir_code


def test_pto_codegen_matmul_acc_accepts_acc_valid_shape_containment():
    """Codegen accepts a valid N=24 product accumulated into valid N=32."""

    @pl.program
    class AsymmetricMatmulAccProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            lhs: pl.Tensor[[16, 16], pl.FP16],
            seed_rhs: pl.Tensor[[16, 32], pl.FP16],
            partial_rhs: pl.Tensor[[16, 32], pl.FP16],
            output: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
        ) -> pl.Tensor[[16, 32], pl.FP32]:
            lhs_mat: pl.Tile[[16, 16], pl.FP16, pl.MemorySpace.Mat] = pl.load(
                lhs, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat
            )
            seed_rhs_mat: pl.Tile[[16, 32], pl.FP16, pl.MemorySpace.Mat] = pl.load(
                seed_rhs, [0, 0], [16, 32], target_memory=pl.MemorySpace.Mat
            )
            partial_rhs_mat: pl.Tile[
                [16, 32],
                pl.FP16,
                pl.MemorySpace.Mat,
                pl.TileView(valid_shape=[16, 24]),
            ] = pl.load(
                partial_rhs,
                [0, 0],
                [16, 32],
                valid_shape=[16, 24],
                target_memory=pl.MemorySpace.Mat,
            )
            lhs_left = pl.move(lhs_mat, target_memory=pl.MemorySpace.Left)
            seed_right = pl.move(seed_rhs_mat, target_memory=pl.MemorySpace.Right)
            partial_right = pl.move(partial_rhs_mat, target_memory=pl.MemorySpace.Right)
            acc = pl.matmul(lhs_left, seed_right)
            result = pl.matmul_acc(acc, lhs_left, partial_right)
            return pl.store(result, [0, 0], output)

    mlir_code = _generate_default_mlir(AsymmetricMatmulAccProgram)
    assert "pto.tmatmul.acc" in mlir_code


@pytest.mark.parametrize("phase", [pl.AccPhase.Unspecified, pl.AccPhase.Partial, pl.AccPhase.Final])
@pytest.mark.parametrize("tf32_mode", [None, "round_even", "round_away"])
def test_pto_codegen_matmul_unit_flag_phase(phase, tf32_mode):
    """Exercise the default pipeline, including the matching final FIX drain."""
    if tf32_mode is not None:
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)
    store_phase = pl.STPhase.Final if phase == pl.AccPhase.Final else pl.STPhase.Unspecified

    @pl.program
    class MatmulPhaseProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            a: pl.Tensor[[16, 16], pl.FP32],
            b: pl.Tensor[[16, 16], pl.FP32],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            lhs = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            rhs = pl.load(b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            result = pl.tile.matmul(lhs, rhs, tf32_mode=tf32_mode, acc_phase=phase)
            return pl.store(result, [0, 0], out, st_phase=store_phase)

    mlir_code = _generate_default_mlir(MatmulPhaseProgram)
    matmul_lines = [line for line in mlir_code.splitlines() if "pto.tmatmul " in line]
    assert len(matmul_lines) == 1, mlir_code
    if phase == pl.AccPhase.Unspecified:
        assert "accPhase" not in matmul_lines[0]
    else:
        assert f"#pto<acc_phase {phase.name.lower()}>" in matmul_lines[0]
    if tf32_mode is not None:
        assert f"tf32_mode = #pto<tf32_mode {tf32_mode}>" in matmul_lines[0]
        assert matmul_lines[0].count("{") == 1
    assert ("#pto<st_phase final>" in mlir_code) == (phase == pl.AccPhase.Final)


def test_pto_codegen_gemv_family_uses_exact_ops_and_single_row_mat_layout():
    """GEMV base/acc/bias must retain their canonical PTO ops and row-vector layout."""

    @pl.program
    class GemvCodegenProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def base(
            self,
            a: pl.Tensor[[1, 128], pl.FP32],
            b: pl.Tensor[[128, 64], pl.FP32],
            out: pl.Out[pl.Tensor[[1, 64], pl.FP32]],
        ) -> pl.Tensor[[1, 64], pl.FP32]:
            lhs = pl.load(a, [0, 0], [1, 128], target_memory=pl.MemorySpace.Mat)
            rhs = pl.load(b, [0, 0], [128, 64], target_memory=pl.MemorySpace.Mat)
            partial = pl.tile.gemv(lhs, rhs, acc_phase=pl.AccPhase.Partial)
            out = pl.store(partial, [0, 0], out)
            final = pl.tile.gemv(lhs, rhs, acc_phase=pl.AccPhase.Final)
            out = pl.store(final, [0, 0], out, st_phase=pl.STPhase.Final)
            return out

        @pl.function(type=pl.FunctionType.InCore)
        def bias(
            self,
            a: pl.Tensor[[1, 128], pl.FP32],
            b: pl.Tensor[[128, 64], pl.FP32],
            bias: pl.Tensor[[1, 64], pl.FP32],
            out: pl.Out[pl.Tensor[[1, 64], pl.FP32]],
        ) -> pl.Tensor[[1, 64], pl.FP32]:
            lhs = pl.load(a, [0, 0], [1, 128], target_memory=pl.MemorySpace.Mat)
            rhs = pl.load(b, [0, 0], [128, 64], target_memory=pl.MemorySpace.Mat)
            bias_tile = pl.load(bias, [0, 0], [1, 64], target_memory=pl.MemorySpace.Mat)
            partial = pl.tile.gemv_bias(lhs, rhs, bias_tile, acc_phase=pl.AccPhase.Partial)
            out = pl.store(partial, [0, 0], out)
            final = pl.tile.gemv_bias(lhs, rhs, bias_tile, acc_phase=pl.AccPhase.Final)
            out = pl.store(final, [0, 0], out, st_phase=pl.STPhase.Final)
            return out

        @pl.function(type=pl.FunctionType.InCore)
        def acc(
            self,
            a: pl.Tensor[[1, 256], pl.FP32],
            b: pl.Tensor[[256, 64], pl.FP32],
            out: pl.Out[pl.Tensor[[1, 64], pl.FP32]],
        ) -> pl.Tensor[[1, 64], pl.FP32]:
            lhs0 = pl.load(a, [0, 0], [1, 128], target_memory=pl.MemorySpace.Mat)
            rhs0 = pl.load(b, [0, 0], [128, 64], target_memory=pl.MemorySpace.Mat)
            result = pl.tile.gemv(lhs0, rhs0)
            lhs1 = pl.load(a, [0, 128], [1, 128], target_memory=pl.MemorySpace.Mat)
            rhs1 = pl.load(b, [128, 0], [128, 64], target_memory=pl.MemorySpace.Mat)
            result = pl.tile.gemv_acc(result, lhs1, rhs1, acc_phase=pl.AccPhase.Partial)
            result = pl.tile.gemv_acc(result, lhs1, rhs1, acc_phase=pl.AccPhase.Final)
            out = pl.store(result, [0, 0], out, st_phase=pl.STPhase.Final)
            return out

    mlir_code = _generate_default_mlir(GemvCodegenProgram)

    assert "pto.tgemv ins(" in mlir_code
    assert "pto.tgemv.acc ins(" in mlir_code
    assert "pto.tgemv.bias ins(" in mlir_code
    for pto_op in ("pto.tgemv", "pto.tgemv.acc", "pto.tgemv.bias"):
        op_lines = [line for line in mlir_code.splitlines() if f"{pto_op} ins(" in line]
        for phase in ("partial", "final"):
            attr = f"{{accPhase = #pto<acc_phase {phase}>}}"
            assert any(attr in line for line in op_lines)

    tstore_lines = [line for line in mlir_code.splitlines() if "pto.tstore" in line]
    assert sum("{stPhase = #pto<st_phase final>}" in line for line in tstore_lines) == 3

    row_mat_allocs = [
        line for line in _get_alloc_tile_lines(mlir_code) if "loc=mat" in line and "rows=1," in line
    ]
    assert row_mat_allocs
    assert all("blayout=row_major" in line and "slayout=none_box" in line for line in row_mat_allocs)

    gemv_acc_allocs = [
        line for line in _get_alloc_tile_lines(mlir_code) if "loc=acc" in line and "rows=16, cols=64" in line
    ]
    assert gemv_acc_allocs

    acc_line = next(line for line in mlir_code.splitlines() if "pto.tgemv.acc ins(" in line)
    acc_in = re.search(r"ins\((%[\w\d_]+)", acc_line)
    acc_out = re.search(r"outs\((%[\w\d_]+)", acc_line)
    assert acc_in is not None and acc_out is not None
    assert acc_in.group(1) == acc_out.group(1), acc_line


def test_pto_codegen_fillpad_shared_memref_uses_single_alloc_tile():
    """Test that shared MemRef tiles emit one alloc_tile and preserve merged TileView info."""
    span = ir.Span.unknown()
    zero = ir.ConstInt(0, DataType.INDEX, span)
    size = ir.ConstInt(128, DataType.INDEX, span)
    # MemRef byte_offset must be INT64 (PTOAS addr operand requires i64) — see
    # MemRef(VarPtr, int64_t, ...) ctor and AllocateMemoryAddrPass.
    byte_offset_zero = ir.ConstInt(0, DataType.INT64, span)

    input_tensor = ir.Var("a", ir.TensorType([128, 128], DataType.FP32), span)
    output_tensor = ir.Var("output", ir.TensorType([128, 128], DataType.FP32), span)
    m_var = ir.Var("m", ir.ScalarType(DataType.INDEX), span)
    n_var = ir.Var("n", ir.ScalarType(DataType.INDEX), span)
    shared_memref = ir.MemRef(ir.MemorySpace.Vec, byte_offset_zero, 128 * 128 * 4, 0)

    load_view = ir.TileView(valid_shape=[m_var, n_var])
    load_tile_type = ir.TileType([128, 128], DataType.FP32, shared_memref, load_view, ir.MemorySpace.Vec)
    load_tile = ir.Var("tile_a", load_tile_type, span)

    padded_view = ir.TileView(valid_shape=[size, size], pad=ir.PadValue.max)
    padded_tile_type = ir.TileType([128, 128], DataType.FP32, shared_memref, padded_view, ir.MemorySpace.Vec)
    padded_tile = ir.Var("padded", padded_tile_type, span)

    result_var = ir.Var("result", ir.TensorType([128, 128], DataType.FP32), span)
    offsets = ir.MakeTuple([zero, zero], span)
    shapes = ir.MakeTuple([size, size], span)
    valid_shape = ir.MakeTuple([m_var, n_var], span)

    load_call = ir.Call(
        ir.Op("tile.load"), [input_tensor, offsets, shapes, valid_shape], {}, load_tile_type, span
    )
    fillpad_call = ir.Call(
        ir.Op("tile.fillpad"),
        [load_tile],
        {"pad_value": ir.PadValue.max},
        padded_tile_type,
        span,
    )
    assert fillpad_call.kwargs["pad_value"] == ir.PadValue.max
    store_call = ir.Call(ir.Op("tile.store"), [padded_tile, offsets, output_tensor], result_var.type, span)

    body = ir.SeqStmts(
        [
            ir.SeqStmts(
                [
                    ir.AssignStmt(load_tile, load_call, span),
                    ir.AssignStmt(padded_tile, fillpad_call, span),
                    ir.AssignStmt(result_var, store_call, span),
                ],
                span,
            ),
            ir.ReturnStmt([result_var], span),
        ],
        span,
    )
    func = ir.Function(
        "fillpad_test",
        [
            (input_tensor, ir.ParamDirection.In),
            (output_tensor, ir.ParamDirection.Out),
            (m_var, ir.ParamDirection.In),
            (n_var, ir.ParamDirection.In),
        ],
        [ir.TensorType([128, 128], DataType.FP32)],
        body,
        span,
        ir.FunctionType.InCore,
    )
    program = ir.Program([func], "fillpad_test_program", span)

    mlir_code = _generate_mlir(program)
    alloc_lines = _get_alloc_tile_lines(mlir_code)

    assert len(alloc_lines) == 2, f"Expected two alloc_tiles for per-var alloc model, got: {alloc_lines}"
    # Both share the same addr (same MemRef). The PTOAS dialect requires `i64`
    # for the alloc_tile addr operand, so AllocateMemoryAddrPass declares the
    # final byte_offset_ ConstInt as INT64 and codegen emits it 1:1.
    assert "addr = %c0_i64" in alloc_lines[0]
    assert "addr = %c0_i64" in alloc_lines[1]
    # All alloc_tile types use dynamic v_row=?, v_col=?; the actual extents
    # are conveyed via the valid_row / valid_col operands.
    assert "v_row=?" in alloc_lines[0], f"Expected dynamic v_row=? in alloc: {alloc_lines[0]}"
    assert "v_col=?" in alloc_lines[0], f"Expected dynamic v_col=? in alloc: {alloc_lines[0]}"
    # Padded tile carries dynamic v_row=?/v_col=? type, retains pad=2,
    # and sources its valid_row/valid_col operands from the physical dims.
    assert "pad=2>" in alloc_lines[1], f"Expected fillpad pad metadata to be preserved: {alloc_lines[1]}"
    assert "v_row=?" in alloc_lines[1], f"Expected dynamic v_row=? in padded tile: {alloc_lines[1]}"
    assert "v_col=?" in alloc_lines[1], f"Expected dynamic v_col=? in padded tile: {alloc_lines[1]}"
    assert "valid_row = %c128_index" in alloc_lines[1], (
        f"Expected valid_row = %c128_index operand in padded tile: {alloc_lines[1]}"
    )
    assert "valid_col = %c128_index" in alloc_lines[1], (
        f"Expected valid_col = %c128_index operand in padded tile: {alloc_lines[1]}"
    )


def test_pto_codegen_fillpad_inplace():
    """Test that tile.fillpad_inplace emits pto.tfillpad and shares MemRef with input."""
    span = ir.Span.unknown()
    zero = ir.ConstInt(0, DataType.INDEX, span)
    size = ir.ConstInt(128, DataType.INDEX, span)
    # MemRef byte_offset must be INT64 (PTOAS addr operand requires i64) — see
    # MemRef(VarPtr, int64_t, ...) ctor and AllocateMemoryAddrPass.
    byte_offset_zero = ir.ConstInt(0, DataType.INT64, span)

    input_tensor = ir.Var("a", ir.TensorType([128, 128], DataType.FP32), span)
    output_tensor = ir.Var("output", ir.TensorType([128, 128], DataType.FP32), span)
    m_var = ir.Var("m", ir.ScalarType(DataType.INDEX), span)
    n_var = ir.Var("n", ir.ScalarType(DataType.INDEX), span)
    shared_memref = ir.MemRef(ir.MemorySpace.Vec, byte_offset_zero, 128 * 128 * 4, 0)

    load_view = ir.TileView(valid_shape=[m_var, n_var])
    load_tile_type = ir.TileType([128, 128], DataType.FP32, shared_memref, load_view, ir.MemorySpace.Vec)
    load_tile = ir.Var("tile_a", load_tile_type, span)

    padded_view = ir.TileView(valid_shape=[size, size], pad=ir.PadValue.zero)
    padded_tile_type = ir.TileType([128, 128], DataType.FP32, shared_memref, padded_view, ir.MemorySpace.Vec)
    padded_tile = ir.Var("padded", padded_tile_type, span)

    result_var = ir.Var("result", ir.TensorType([128, 128], DataType.FP32), span)
    offsets = ir.MakeTuple([zero, zero], span)
    shapes = ir.MakeTuple([size, size], span)

    # Intentionally use the 3-arg form to exercise the backend fallback when
    # valid_shape is omitted (equivalent to `pl.load(..., valid_shape=None)`).
    load_call = ir.Call(ir.Op("tile.load"), [input_tensor, offsets, shapes], {}, load_tile_type, span)
    fillpad_inplace_call = ir.Call(
        ir.Op("tile.fillpad_inplace"),
        [load_tile],
        {"pad_value": ir.PadValue.zero},
        padded_tile_type,
        span,
    )
    store_call = ir.Call(ir.Op("tile.store"), [padded_tile, offsets, output_tensor], result_var.type, span)

    body = ir.SeqStmts(
        [
            ir.SeqStmts(
                [
                    ir.AssignStmt(load_tile, load_call, span),
                    ir.AssignStmt(padded_tile, fillpad_inplace_call, span),
                    ir.AssignStmt(result_var, store_call, span),
                ],
                span,
            ),
            ir.ReturnStmt([result_var], span),
        ],
        span,
    )
    func = ir.Function(
        "fillpad_inplace_test",
        [
            (input_tensor, ir.ParamDirection.In),
            (output_tensor, ir.ParamDirection.Out),
            (m_var, ir.ParamDirection.In),
            (n_var, ir.ParamDirection.In),
        ],
        [ir.TensorType([128, 128], DataType.FP32)],
        body,
        span,
        ir.FunctionType.InCore,
    )
    program = ir.Program([func], "fillpad_inplace_test_program", span)

    mlir_code = _generate_mlir(program)
    alloc_lines = _get_alloc_tile_lines(mlir_code)

    # Both allocs share the same addr (same MemRef). Address dtype tracks
    # MemRef::byte_offset_ — declared INT64 by AllocateMemoryAddrPass so the
    # codegen emits `i64` as required by the PTOAS dialect's addr operand.
    assert len(alloc_lines) == 2, f"Expected two alloc_tiles for per-var alloc model, got: {alloc_lines}"
    assert "addr = %c0_i64" in alloc_lines[0]
    assert "addr = %c0_i64" in alloc_lines[1]
    # Dynamic valid_shape tile: type has v_row=?, v_col=? (both dynamic per PTOAS requirement)
    assert "v_row=?" in alloc_lines[0], f"Expected dynamic v_row=? in alloc: {alloc_lines[0]}"
    assert "v_col=?" in alloc_lines[0], f"Expected dynamic v_col=? in alloc: {alloc_lines[0]}"
    # fillpad_inplace emits pto.tfillpad; inplace semantics come from shared UB addr above.
    assert "pto.tfillpad " in mlir_code, "Expected pto.tfillpad in MLIR output"


@pytest.mark.parametrize("enabled", [True, False])
def test_pto_codegen_dynamic_valid_shape_scalar_defined_in_body(enabled):
    """Dynamic valid_shape scalars defined in-body should still reach alloc_tile."""

    @pl.program
    class DynamicValidShapeScalarProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def body_valid_shape(
            self,
            input: pl.Tensor[[1, 120], pl.FP32],
            ctx_len: pl.Scalar[pl.INDEX],
            output: pl.Out[pl.Tensor[[1, 120], pl.FP32]],
        ) -> pl.Tensor[[1, 120], pl.FP32]:
            valid_len: pl.Scalar[pl.INDEX] = ctx_len + 0
            tile: pl.Tile[[1, 120], pl.FP32] = pl.tile.load(
                input,
                [0, 0],
                [1, 120],
                [1, valid_len],
                target_memory=pl.MemorySpace.Vec,
            )
            result: pl.Tensor[[1, 120], pl.FP32] = pl.tile.store(tile, [0, 0], output)
            return result

    with passes.PassContext([], enable_buffer_ir=enabled):
        mlir_code = _generate_default_mlir(DynamicValidShapeScalarProgram)
    alloc_lines = _get_alloc_tile_lines(mlir_code)

    assert len(alloc_lines) == 1, f"Expected one alloc_tile, got: {alloc_lines}"
    alloc_line = alloc_lines[0]
    # Unified always-dynamic alloc_tile: type carries v_row=?/v_col=? with
    # explicit valid_row/valid_col operands. valid_row comes from a constant
    # (1) and valid_col from the user-defined dynamic scalar.
    assert "v_row=?" in alloc_line, f"Expected dynamic v_row=? in tile_buf type, got: {alloc_line}"
    assert "v_col=?" in alloc_line, f"Expected dynamic v_col=? in tile_buf type, got: {alloc_line}"
    assert "valid_row = %c1_index" in alloc_line, (
        f"Expected valid_row = %c1_index operand in alloc: {alloc_line}"
    )
    assert "valid_col" in alloc_line, f"Expected valid_col operand in alloc: {alloc_line}"
    assert "%c-1" not in mlir_code
    # Buffer defines metadata at the logical load and guards the empty path;
    # the legacy Tile path initializes metadata entirely through alloc_tile.
    assert ("pto.set_validshape" in mlir_code) == enabled
    assert "scf.if" in mlir_code  # Both emitters guard runtime-empty GM windows.


@pytest.mark.parametrize("enabled", [True, False])
def test_pto_codegen_dynamic_valid_shape_row_defined_in_body(enabled):
    """Dynamic valid_shape rows defined in-body should still reach alloc_tile."""

    @pl.program
    class DynamicValidShapeRowProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def body_valid_row(
            self,
            input: pl.Tensor[[120, 16], pl.FP32],
            ctx_rows: pl.Scalar[pl.INDEX],
            output: pl.Out[pl.Tensor[[120, 16], pl.FP32]],
        ) -> pl.Tensor[[120, 16], pl.FP32]:
            valid_rows: pl.Scalar[pl.INDEX] = ctx_rows + 0
            tile: pl.Tile[[120, 16], pl.FP32] = pl.tile.load(
                input,
                [0, 0],
                [120, 16],
                [valid_rows, 16],
                target_memory=pl.MemorySpace.Vec,
            )
            result: pl.Tensor[[120, 16], pl.FP32] = pl.tile.store(tile, [0, 0], output)
            return result

    with passes.PassContext([], enable_buffer_ir=enabled):
        mlir_code = _generate_default_mlir(DynamicValidShapeRowProgram)
    alloc_lines = _get_alloc_tile_lines(mlir_code)

    assert len(alloc_lines) == 1, f"Expected one alloc_tile, got: {alloc_lines}"
    alloc_line = alloc_lines[0]
    # Unified always-dynamic alloc_tile: type carries v_row=?/v_col=? with
    # explicit valid_row/valid_col operands. valid_row comes from the user-
    # defined dynamic scalar; valid_col is a constant (16).
    assert "v_row=?" in alloc_line, f"Expected dynamic v_row=? in tile_buf type, got: {alloc_line}"
    assert "v_col=?" in alloc_line, f"Expected dynamic v_col=? in tile_buf type, got: {alloc_line}"
    assert "valid_row" in alloc_line, f"Expected valid_row operand in alloc: {alloc_line}"
    assert "valid_col = %c16_index" in alloc_line, (
        f"Expected valid_col = %c16_index operand in alloc: {alloc_line}"
    )
    assert ("pto.set_validshape" in mlir_code) == enabled
    assert "scf.if" in mlir_code  # Both emitters guard runtime-empty GM windows.


def test_pto_codegen_tile_load_lowering():
    """Test that tile.load generates partition_view + tload."""

    @pl.program
    class LoadProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def load_test(self, input: pl.Tensor[[64, 64], pl.FP32], output: pl.Tensor[[64, 64], pl.FP32]):
            tile = pl.load(input, offsets=[0, 0], shapes=[32, 32])
            pl.store(tile, offsets=[0, 0], output_tensor=output)

    mlir_code = _generate_default_mlir(LoadProgram)

    # Verify partition_view generation
    assert "pto.partition_view" in mlir_code
    assert "offsets = [%c0_index, %c0_index]" in mlir_code
    assert "sizes = [%c32_index, %c32_index]" in mlir_code
    assert "!pto.partition_tensor_view<32x32xf32>" in mlir_code

    # Verify tload generation
    assert "pto.tload" in mlir_code
    assert "ins(" in mlir_code
    assert "outs(" in mlir_code
    assert "!pto.tile_buf<" in mlir_code


def test_pto_codegen_tile_store_lowering():
    """Test that tile.store generates partition_view + tstore."""

    @pl.program
    class StoreProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def store_test(self, input: pl.Tensor[[32, 32], pl.FP32], output: pl.Tensor[[32, 32], pl.FP32]):
            tile = pl.load(input, offsets=[0, 0], shapes=[32, 32])
            pl.store(tile, offsets=[0, 0], output_tensor=output)

    mlir_code = _generate_default_mlir(StoreProgram)

    # Verify tstore generation
    assert "pto.tstore" in mlir_code
    assert "ins(" in mlir_code
    assert "outs(" in mlir_code


def test_a5_bare_store_preserves_rank3_partition(tmp_path):
    """#3922: the AIV store needs three sizes even though the transfer tile is 2D."""
    backend.reset_for_testing()

    @pl.jit.incore(level=pl.Level.AIV)
    def write_rank3(x: pl.Tensor, y: pl.Out[pl.Tensor]):
        data = pl.load(x, [0, 0], [2, 16], target_memory=pl.Mem.Vec)
        line = pl.reshape(data, [2, 1, 16])
        pl.store(line, [0, 1, 0], y)
        return y

    @pl.jit
    def outer(x: pl.Tensor[[2, 16], pl.FP32], y: pl.Out[pl.Tensor[[2, 2, 16], pl.FP32]]):
        with pl.spmd(1):
            y = write_rank3(x, y)
        return y

    ir.compile(
        outer.specialize(),
        output_dir=str(tmp_path),
        backend_type=BackendType.Ascend950,
        dump_passes=False,
        skip_ptoas=find_ptoas_binary() is None,
    )
    (kernel,) = tmp_path.rglob("*.pto")
    pto = kernel.read_text()
    assert "offsets = [%c0_index, %c1_index, %c0_index], sizes = [%c2_index, %c1_index, %c16_index]" in pto
    assert "!pto.partition_tensor_view<2x1x16xf32>" in pto


def test_pto_codegen_rejects_missing_store_partition():
    """Bypass the pass pipeline to exercise the emitter's own rank check."""
    ib = IRBuilder()
    with ib.function("write", type=ir.FunctionType.InCore) as f:
        x = f.param("x", ir.TensorType([2, 16], DataType.FP32))
        out = f.param("out", ir.TensorType([2, 2, 16], DataType.FP32))
        data = ib.let("data", tile.load(x, [0, 0], [2, 16], target_memory=ir.MemorySpace.Vec))
        ib.eval_stmt(tile.store(data, [0, 0, 0], out))
    program = ir.Program([f.get_result()], "missing_partition", ir.Span.unknown())
    with pytest.raises(InternalError, match=r"tile\.store.*partition shape from FlattenTileNdTo2D"):
        _generate_mlir(program)


def test_pto_codegen_plain_tensor_alias_resolves_store_view():
    """Regression: a plain ``lhs_tensor = rhs_var`` alias feeding a tile.store
    must resolve its tensor view at codegen (plain-Var RHS leg).

    A folded loop-result alias ``t__rv = t__base`` whose RHS already has a
    registered view (here a function param) must propagate that view to the LHS
    so a later ``tile.store`` into the alias resolves. The AssignStmt visitor now
    propagates view / SSA name / base ptr across plain tensor aliases, mirroring
    the ForStmt loop-result path. Before the fix this tripped
    ``Tensor view not found for parameter: out_alias`` /
    ``Check failed: !view.empty()``. The IterArg-RHS leg (the actual
    constant-trip-``pl.pipeline`` fold shape ``t__rv = t__iter``) is guarded by
    :func:`test_pto_codegen_iter_arg_alias_resolves_store_view`.

    Codegen runs directly (no default passes) so the alias is preserved —
    Simplify would copy-propagate it away in the full pipeline, but the device
    codegen gap it exposes is what this test guards.
    """
    ty = ir.TensorType([16, 64], DataType.FP32)

    ib = IRBuilder()
    with ib.function("alias_store_func", type=ir.FunctionType.InCore) as f:
        a = f.param("a", ty)
        out = f.param("out", ty)
        t = ib.let("t", tile.load(a, [0, 0], [16, 64], target_memory=ir.MemorySpace.Vec))
        # Plain tensor Var alias (no Call on the RHS) — the post-fold shape.
        out_alias = ib.let("out_alias", out)
        ret = ib.let("ret", tile.store(t, [0, 0], out_alias))
        f.return_type(ty)
        ib.return_stmt(ret)
    func = f.get_result()

    program = ir.Program([func], "alias_store_prog", ir.Span.unknown())
    mlir_code = _generate_mlir(program)

    lines = _get_mlir_lines(mlir_code)
    # The store lowers to a tstore — proving the alias resolved to `out`'s view.
    _single_line(lines, "pto.tstore", startswith=True)
    # load + store each emit a partition_view off a resolved tensor view.
    partition_lines = _find_lines(lines, "pto.partition_view")
    assert len(partition_lines) >= 2, f"Expected load + store partition_view, got: {partition_lines}"


def test_pto_codegen_iter_arg_alias_resolves_store_view():
    """Regression: a plain alias whose RHS is a loop IterArg — the exact shape a
    constant-trip stage-2 ``pl.pipeline``'s empty-main-loop fold produces
    (``t__rv_vN_main = t__iter_vM``) — feeding a tile.store must resolve its view.

    Distinct from :func:`test_pto_codegen_plain_tensor_alias_resolves_store_view`
    (plain-Var RHS): here the alias RHS is a tensor ``IterArg`` carried by an
    enclosing loop. The enclosing ForStmt registers the iter-arg's view; the
    AssignStmt visitor must propagate it across the plain alias so the in-body
    ``tile.store(..., out_alias)`` resolves. Before the fix this tripped
    ``Tensor view not found for parameter: out_alias`` (the IterArg-RHS path that
    the param-Var test never reaches).

    Codegen runs directly (no default passes) so the alias survives.
    """
    ty = ir.TensorType([128, 64], DataType.FP32)

    ib = IRBuilder()
    with ib.function("iter_alias_store_func", type=ir.FunctionType.InCore) as f:
        a = f.param("a", ty)
        out = f.param("out", ty)
        f.return_type(ty)

        k = ib.var("k", ir.ScalarType(DataType.INDEX))
        with ib.for_loop(k, 0, 2, 1) as loop:
            out_iter = loop.iter_arg("out_iter", out)  # tensor IterArg, init = param `out`
            out_final = loop.return_var("out_final")
            t = ib.let("t", tile.load(a, [0, 0], [64, 64], target_memory=ir.MemorySpace.Vec))
            # Plain alias whose RHS is the IterArg — the post-fold `__rv = __iter`.
            out_alias = ib.let("out_alias", out_iter)
            ib.let("ret", tile.store(t, [0, 0], out_alias))
            ib.set_yield([out_alias], ir.Span.unknown())
        ib.return_stmt(out_final)
    func = f.get_result()

    program = ir.Program([func], "iter_alias_store_prog", ir.Span.unknown())
    mlir_code = _generate_mlir(program)

    lines = _get_mlir_lines(mlir_code)
    # The store lowers to a tstore — proving the IterArg alias resolved its view.
    _single_line(lines, "pto.tstore", startswith=True)
    partition_lines = _find_lines(lines, "pto.partition_view")
    assert len(partition_lines) >= 2, f"Expected load + store partition_view, got: {partition_lines}"


def test_pto_codegen_lowered_mixed_store_keeps_ptr():
    """Low-level mixed stores keep distinct tensor-view and pointer SSA values.

    Regression for #1493: slice-assign lowers to `pto.make_tensor_view`/`tstore`
    (a `!pto.tensor_view`) while pl.write lowers to `pto.store` (a `!pto.ptr`).
    Both must not bind to the same SSA name, or ptoas rejects one value typed two
    ways. The base pointer must flow through to pto.store, not the view SSA.

    ConvertTensorToTileOps rejects this source-level combination for memory
    coherence (#2005), so this codegen-only invariant is tested on already
    lowered IR and intentionally bypasses the default pipeline.
    """
    tensor_type = ir.TensorType([32, 1], DataType.FP32)
    ib = IRBuilder()
    with ib.function("mixed_store", type=ir.FunctionType.InCore) as f:
        out = f.param("out", tensor_type)
        f.return_type(tensor_type)
        src = ib.let("src", tile.load(out, [0, 0], [32, 1], target_memory=ir.MemorySpace.Vec))
        stored = ib.let("stored", tile.store(src, [0, 0], out))
        val = ib.let("val", tensor_ops.read(out, [0, 0]))
        result = ib.let("result", tensor_ops.write(stored, [0, 0], val))
        ib.return_stmt(result)

    mlir = _generate_mlir(ir.Program([f.get_result()], "mixed_store", ir.Span.unknown()))

    # The bulk path partitions a tensor_view for tstore; the scalar path uses the ptr.
    lines = _get_mlir_lines(mlir)
    tstore = _single_line(lines, "pto.tstore")
    assert "!pto.partition_tensor_view" in tstore
    tstore_view_match = re.search(r"outs\((%\w+) : !pto\.partition_tensor_view", tstore)
    assert tstore_view_match, f"Expected tstore partition view operand, got: {tstore}"
    partition_view = _single_line(lines, f"{tstore_view_match.group(1)} = pto.partition_view")
    assert "!pto.tensor_view" in partition_view
    assert "!pto.partition_tensor_view" in partition_view
    store_scalar = _single_line(lines, "pto.store ")
    assert "_view[" not in store_scalar, f"pto.store must use ptr, not view: {store_scalar}"
    assert "!pto.ptr<f32>" in store_scalar


def _scalar_access_bundle(program):
    return PTOCodegen().generate_bundle(_run_default_passes(program))


@pytest.mark.parametrize("op", ["read", "write"])
@pytest.mark.parametrize(
    ("dtype", "policy", "message"),
    [
        (pl.FP32, pl.CachePolicy.DCACHE_BYPASS, "requires integer GM elements"),
        (pl.INT32, pl.CachePolicy.BYPASS, "supports CachePolicy.DEFAULT or CachePolicy.DCACHE_BYPASS"),
        (pl.INT32, pl.CachePolicy.BYPASS, "supports CachePolicy.DEFAULT or CachePolicy.DCACHE_BYPASS"),
        (
            pl.INT32,
            pl.CachePolicy.NOT_ALLOC_KEEP,
            "supports CachePolicy.DEFAULT or CachePolicy.DCACHE_BYPASS",
        ),
    ],
)
def test_scalar_cache_policy_rejects_unsupported_access(op, dtype, policy, message):
    span = ir.Span.unknown()
    tensor = ir.Var("data", ir.TensorType([1], dtype), span)
    value = ir.Var("value", ir.ScalarType(dtype), span)
    with pytest.raises(ValueError, match=message):
        if op == "read":
            ir.op.tensor.read(tensor, [0], cache=int(policy))
        else:
            ir.op.tensor.write(tensor, [0], value, cache=int(policy))


def test_scalar_cache_policy_selects_each_access_in_one_kernel():
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)

    @pl.function(type=pl.FunctionType.AIV)
    def copy(flags: pl.InOut[pl.Tensor[[4], pl.INT32]]):
        cached = pl.read(flags, 0)
        pl.tensor.write(flags, 1, cached, cache=pl.CachePolicy.DEFAULT)
        fresh = pl.tensor.read(flags, 2, cache=pl.CachePolicy.DCACHE_BYPASS)
        pl.write(flags, 3, fresh, cache=pl.CachePolicy.DCACHE_BYPASS)

    program = ir.Program([copy], "Copy", ir.Span.unknown())
    text = program.as_python()
    assert "cache=pl.CachePolicy.DCACHE_BYPASS" in text
    mlir = _scalar_access_bundle(pl.parse_program(text)).caller_source
    for instruction in ("pto.load ", "pto.store ", "func.call @__pypto_ld_dev", "func.call @__pypto_st_dev"):
        assert mlir.count(instruction) == 1


@pytest.mark.parametrize("core", [pl.FunctionType.AIV, pl.FunctionType.AIC])
def test_scalar_device_access_preserves_loop_reads(core):
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)

    @pl.function(type=core)
    def copy_flags(flags: pl.Tensor[[8], pl.INT32], out: pl.Out[pl.Tensor[[8], pl.INT32]]):
        while pl.tensor.read(flags, 0, cache=pl.CachePolicy.DCACHE_BYPASS) == 0 and pl.get_block_idx() == 0:
            pl.tensor.write(out, 1, 42, cache=pl.CachePolicy.DCACHE_BYPASS)

    mlir = _scalar_access_bundle(ir.Program([copy_flags], "CopyFlags", ir.Span.unknown())).caller_source
    loop = mlir.index("scf.while")
    load = mlir.index("func.call @__pypto_ld_dev")
    condition = mlir.index("scf.condition", load)
    store = mlir.index("func.call @__pypto_st_dev")
    refresh = mlir.index("func.call @__pypto_ld_dev", load + 1)
    assert load < loop < condition < store < refresh < mlir.index("scf.yield", refresh)


def test_scalar_device_poll_inline_view_uses_next_offset():
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)

    @pl.function(type=pl.FunctionType.AIV)
    def poll_view(flags: pl.Tensor[[8], pl.INT32]):
        i = 0
        while (
            pl.tensor.read(pl.tensor.view(flags, [8 - i], offsets=[i]), 0, cache=pl.CachePolicy.DCACHE_BYPASS)
            == 0
        ):
            i = (i + 1) % 8

    mlir = _scalar_access_bundle(ir.Program([poll_view], "PollView", ir.Span.unknown())).caller_source
    first, refresh = [m.start() for m in re.finditer("func.call @__pypto_ld_dev", mlir)]
    loop = mlir.index("scf.while")
    assert first < loop < mlir.index("scf.condition", loop) < refresh < mlir.index("scf.yield", refresh)


def test_payload_tile_load_follows_scalar_poll_and_fence():
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)

    @pl.function(type=pl.FunctionType.AIV)
    def consume(
        flag: pl.Tensor[[1], pl.INT32],
        payload: pl.Tensor[[1, 32], pl.FP32],
        out: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
    ):
        ready = pl.tensor.read(flag, 0, cache=pl.CachePolicy.DCACHE_BYPASS)
        while ready == 0:
            ready = pl.tensor.read(flag, 0, cache=pl.CachePolicy.DCACHE_BYPASS)
        pl.system.fence()
        out[0:1, 0:32] = pl.add(payload, payload)

    mlir = _scalar_access_bundle(ir.Program([consume], "Consume", ir.Span.unknown())).caller_source
    assert (
        mlir.rindex("func.call @__pypto_ld_dev")
        < mlir.index("pto.fence.barrier_all")
        < mlir.index("pto.tload")
    )


def test_scalar_device_poll_break_exits_before_next_load():
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)

    @pl.function(type=pl.FunctionType.AIV)
    def poll_bounded(flags: pl.Tensor[[8], pl.INT32]):
        i = 0
        while pl.tensor.read(flags, i, cache=pl.CachePolicy.DCACHE_BYPASS) == 0:
            i = i + 1
            if i == 8:
                break

    mlir = _scalar_access_bundle(ir.Program([poll_bounded], "PollBounded", ir.Span.unknown())).caller_source
    loop = mlir.index("scf.while")
    enter = mlir.index("scf.condition", loop)
    load = mlir.index("func.call @__pypto_ld_dev")
    assert enter < load < mlir.index("scf.yield", load)
    assert mlir.count("func.call @__pypto_ld_dev") == 1


def _verify_scalar_ptoas(mlir: str, name: str, tmp_path) -> None:
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")
    cpp = pto_backend._compile_pto_module(mlir, name, str(tmp_path))
    assert name in cpp


@pytest.mark.ptoas_compile
def test_rank_zero_tensor_inputs_ptoas(tmp_path):
    """Issue #3413: only the rank-one output needs a view in the division kernel."""

    @pl.program
    class FusedDiv:
        @pl.function(type=pl.FunctionType.InCore)
        def mlir_fused_div_15(
            self,
            x: pl.Tensor[[], pl.FP32],
            divisor: pl.Tensor[[], pl.INT64],
            out: pl.Out[pl.Tensor[[1], pl.FP32]],
        ) -> pl.Tensor[[1], pl.FP32]:
            n = pl.read(divisor, [])
            scale = pl.cast(pl.cast(n, pl.INT32), pl.FP32)
            value = pl.read(x, [])
            pl.write(out, [0], value / scale)
            return out

    mlir = _generate_default_mlir(FusedDiv)
    lines = _get_mlir_lines(mlir)
    assert "pto.make_tensor_view %arg2," in _single_line(lines, "pto.make_tensor_view")
    assert "pto.load %arg0[%c0_index] : !pto.ptr<f32>" in mlir
    assert "pto.load %arg1[%c0_index] : !pto.ptr<i64>" in mlir
    assert "arith.divf" in mlir
    assert ", %arg2[%c0_index]" in _single_line(lines, "pto.store ")
    _verify_scalar_ptoas(mlir, "mlir_fused_div_15", tmp_path)


@pytest.mark.ptoas_compile
def test_rank_zero_tensor_output_ptoas(tmp_path):
    """A scalar tensor write needs only the pointer and zero offset, with no unit stride."""

    @pl.program
    class WriteScalar:
        @pl.function(type=pl.FunctionType.InCore)
        def write_scalar(
            self, out: pl.Out[pl.Tensor[[], pl.FP32]], value: pl.Scalar[pl.FP32]
        ) -> pl.Tensor[[], pl.FP32]:
            pl.write(out, [], value)
            return out

    mlir = _generate_default_mlir(WriteScalar)
    assert "pto.make_tensor_view" not in mlir
    assert "arith.constant 1 : index" not in mlir
    assert "pto.store %arg1, %arg0[%c0_index] : !pto.ptr<f32>" in mlir
    _verify_scalar_ptoas(mlir, "write_scalar", tmp_path)


@pytest.mark.ptoas_compile
def test_rank_zero_tensor_alias_and_control_flow_ptoas(tmp_path):
    """Keep the plain alias and tensor yields intact by going directly to codegen."""
    span = ir.Span.unknown()
    ty = ir.TensorType([], DataType.FP32)
    ib = IRBuilder()
    with ib.function("update_scalar", type=ir.FunctionType.InCore) as f:
        state = f.param("state", ty)
        out = f.param("out", ty)
        flag = f.param("flag", ir.ScalarType(DataType.BOOL))
        f.return_type(ty)
        alias = ib.let("alias", state)
        i = ib.var("i", ir.ScalarType(DataType.INDEX))
        with ib.for_loop(i, 0, 2, 1) as loop:
            current = loop.iter_arg("current", alias)
            result = loop.return_var("result")
            with ib.if_stmt(flag) as branch:
                branch.return_var("merged", ty)
                one = ir.ConstFloat(1.0, DataType.FP32, span)
                updated = ib.let("updated", tensor_ops.write(current, [], one))
                ib.set_yield([updated], span)
                branch.else_()
                ib.set_yield([current], span)
            ib.set_yield([branch.output()], span)
        value = ib.let("value", tensor_ops.read(result, []))
        stored = ib.let("stored", tensor_ops.write(out, [], value))
        ib.return_stmt(stored)

    mlir = _generate_mlir(ir.Program([f.get_result()], "UpdateScalar", span))
    assert "pto.make_tensor_view" not in mlir
    assert "scf.for" in mlir and "scf.if" in mlir
    assert "pto.load %arg0[%c0_index]" in mlir
    stores = _find_lines(_get_mlir_lines(mlir), "pto.store ")
    assert len(stores) == 2
    assert ", %arg0[%c0_index]" in stores[0]
    assert ", %arg1[%c0_index]" in stores[1]
    _verify_scalar_ptoas(mlir, "update_scalar", tmp_path)


@pytest.mark.ptoas_compile
def test_rank_zero_tensor_while_ptoas(tmp_path):
    """Only the counter needs an SSA loop carry. The tensor keeps its original pointer."""

    @pl.program
    class WhileScalar:
        @pl.function(type=pl.FunctionType.InCore)
        def increment_scalar(
            self, state: pl.InOut[pl.Tensor[[], pl.INT32]], n: pl.Scalar[pl.INT32]
        ) -> pl.Tensor[[], pl.INT32]:
            while n > pl.const(0, pl.INT32):
                value = pl.read(state, [])
                state = pl.write(state, [], value + pl.const(1, pl.INT32))
                n = n - pl.const(1, pl.INT32)
            return state

    mlir = _generate_default_mlir(WhileScalar)
    assert "pto.make_tensor_view" not in mlir
    assert "(i32) -> (i32)" in _single_line(_get_mlir_lines(mlir), "scf.while")
    assert "pto.load %arg0[%c0_index]" in mlir
    assert ", %arg0[%c0_index]" in _single_line(_get_mlir_lines(mlir), "pto.store ")
    _verify_scalar_ptoas(mlir, "increment_scalar", tmp_path)


def test_rank_zero_tensor_rejects_tile_load_and_store():
    """Rank-zero GM tensors have no entry view and must fail clearly before codegen."""
    with pytest.raises(InvalidOperationError, match=r"tile\.load requires a source tensor with rank >= 1"):
        pl.parse("""import pypto.language as pl

@pl.program
class LoadRankZero:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        x: pl.Tensor[[], pl.FP32],
        out: pl.Out[pl.Tensor[[1], pl.FP32]],
    ) -> pl.Tensor[[1], pl.FP32]:
        t = pl.load(x, [0], [1])
        return pl.store(t, [0], out)
""")

    with pytest.raises(InvalidOperationError, match=r"tile\.store requires an output tensor with rank >= 1"):
        pl.parse("""import pypto.language as pl

@pl.program
class StoreRankZero:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        x: pl.Tensor[[1], pl.FP32],
        out: pl.Out[pl.Tensor[[], pl.FP32]],
    ) -> pl.Tensor[[], pl.FP32]:
        t = pl.load(x, [0], [1])
        return pl.store(t, [0], out)
""")


@pytest.mark.parametrize("dtype", [DataType.FP32, DataType.INT32, DataType.UINT32, DataType.INT64])
def test_scalar_pointer_load_store_ptoas(tmp_path, dtype):
    """Tensor scalar accesses emit the explicit PTOAS pointer offset type."""
    tensor_type = ir.TensorType([4, 8], dtype)
    ib = IRBuilder()
    with ib.function("scalar_copy", type=ir.FunctionType.InCore) as f:
        source = f.param("source", tensor_type)
        dest = f.param("dest", tensor_type)
        f.return_type(tensor_type)
        value = ib.let("value", tensor_ops.read(source, [1, 2]))
        result = ib.let("result", tensor_ops.write(dest, [2, 3], value))
        ib.return_stmt(result)

    mlir = _generate_mlir(ir.Program([f.get_result()], "ScalarCopy", ir.Span.unknown()))
    lines = _get_mlir_lines(mlir)
    load = _single_line(lines, " = pto.load ")
    store = _single_line(lines, "pto.store ", startswith=True)
    assert "%arg0[" in load
    assert ", %arg1[" in store
    assert load.split(" = ", 1)[0] in store
    assert ", index -> " in load
    assert ", index, " in store
    assert "pto.load_scalar" not in mlir
    assert "pto.store_scalar" not in mlir

    _verify_scalar_ptoas(mlir, "scalar_copy", tmp_path)


def _scalar_floor_mod_mlir(
    dtype: DataType, divisors: tuple[int | None, ...] = (None,), *, include_owner: bool = False
) -> str:
    """Keep modulo operands dynamic so constant folding cannot hide lowering bugs."""
    span = ir.Span.unknown()
    output_type = ir.TensorType([len(divisors) + int(include_owner)], DataType.INT64)
    ib = IRBuilder()
    with ib.function("scalar_floor_mod", type=ir.FunctionType.InCore) as f:
        output = f.param("output", output_type)
        dividend = f.param("dividend", ir.ScalarType(dtype))
        divisor = f.param("divisor", ir.ScalarType(dtype))
        f.return_type(output_type)
        expressions = []
        for constant in divisors:
            # The INT64 literal deliberately tests narrowing through
            # EmitArithOperand when the arithmetic result type is INT32.
            constant_type = DataType.INT64 if dtype == DataType.INT32 else dtype
            rhs = divisor if constant is None else ir.ConstInt(constant, constant_type, span)
            expressions.append(ir.FloorMod(dividend, rhs, dtype, span))
        if include_owner:
            stride = ir.ConstInt(24, dtype, span)
            remainder = ir.FloorMod(dividend, stride, dtype, span)
            normalized = ir.FloorMod(ir.Add(remainder, stride, dtype, span), stride, dtype, span)
            simplified = arith.Analyzer().simplify(normalized)
            # The simplifier removes the user's ((x % 24) + 24) % 24 workaround
            # because FloorMod already promises a nonnegative owner offset.
            ir.assert_structural_equal(simplified, remainder)
            expressions.append(ir.Add(ir.ConstInt(48, dtype, span), simplified, dtype, span))
        for offset, expression in enumerate(expressions):
            value = ib.let(f"mod_{offset}", expression)
            ib.let(
                f"store_{offset}", tensor_ops.write(output, [offset], ir.Cast(value, DataType.INT64, span))
            )
        ib.return_stmt(output)
    return _generate_mlir(ir.Program([f.get_result()], "ScalarFloorMod", span))


@pytest.mark.parametrize(
    "dtype", [DataType.INT8, DataType.INT16, DataType.INT32, DataType.INT64, DataType.INDEX]
)
def test_signed_floor_mod_emits_sign_correction(dtype):
    """A dynamic signed divisor requires correcting nonzero, opposite-sign remainders."""
    span = ir.Span.unknown()
    folded = arith.fold_const(
        ir.FloorMod(ir.ConstInt(-97, dtype, span), ir.ConstInt(24, dtype, span), dtype, span)
    )
    assert isinstance(folded, ir.ConstInt)
    assert folded.value == 23
    mlir = _scalar_floor_mod_mlir(dtype, include_owner=True)
    assert "arith.remsi" in mlir
    assert "arith.cmpi ne" in mlir
    assert "arith.xori" in mlir
    assert "arith.andi" in mlir
    assert "arith.addi" in mlir
    assert "arith.select" in mlir


def test_loop_tile_metadata_uses_prepared_floor_divmod():
    """A runtime extent embedded only in TileType is materialized inside its defining loop."""
    span = ir.Span.unknown()
    dtype = DataType.INDEX
    size = ir.ConstInt(32, dtype, span)
    start = ir.ConstInt(8, dtype, span)
    ib = IRBuilder()
    with ib.function("tile_metadata_divmod", type=ir.FunctionType.InCore) as f:
        stop = f.param("stop", ir.ScalarType(dtype))
        index = ib.var("i", ir.ScalarType(dtype))
        with ib.for_loop(index, start, stop, 1):
            offset = ir.Sub(index, start, dtype, span)
            quotient = ir.FloorDiv(offset, size, dtype, span)
            valid_cols = ir.FloorMod(quotient, size, dtype, span)
            space = ir.MemorySpace.Vec
            memref = ir.MemRef(space, ir.ConstInt(0, DataType.INT64, span), 32 * 32 * 4, 0)
            view = ir.TileView(valid_shape=[size, valid_cols])
            tile_type = ir.TileType([32, 32], DataType.FP32, memref, view, space)
            ib.let("tile", tile.create([32, 32], DataType.FP32, space), type=tile_type)

    mlir = _generate_mlir(ir.Program([f.get_result()], "TileMetadataDivMod", span))
    lines = _get_mlir_lines(mlir)
    division = _single_line(lines, " = arith.divsi ")
    remainder = _single_line(lines, " = arith.remsi ")
    allocation = _single_line(lines, " = pto.alloc_tile ")
    assert lines.index(division) < lines.index(remainder) < lines.index(allocation)
    assert f"valid_col = {remainder.split()[0]}" in allocation
    assert mlir.index("scf.for") < mlir.index(division)
    assert "arith.floordivsi" not in mlir
    assert "arith.select" not in mlir


def test_loop_start_literal_is_validated_at_its_own_width():
    """A start literal is judged at the dtype it is emitted at, not the variable's.

    `EmitArithOperand` narrows the start into its own type before the loop
    header is formed, so an INT32 literal 4294967295 opens the loop at -1 while
    its stored value is positive. Checking the fit against the *induction
    variable's* dtype is not enough — a 64-bit INDEX variable admits that
    literal — so the recorded lower bound would claim a sign the hardware never
    has, and `FloorMod(i, 3)` would return -1 instead of 2.
    """
    span = ir.Span.unknown()
    output_type = ir.TensorType([1], DataType.INT64)
    ib = IRBuilder()
    with ib.function("narrow_start_literal", type=ir.FunctionType.InCore) as f:
        output = f.param("output", output_type)
        f.return_type(output_type)
        i_var = ib.var("i", ir.ScalarType(DataType.INDEX))
        # An INT32 start literal under an INDEX induction variable.
        with ib.for_loop(i_var, ir.ConstInt(4294967295, DataType.INT32, span), 1, 1):
            value = ib.let(
                "m", ir.FloorMod(i_var, ir.ConstInt(3, DataType.INDEX, span), DataType.INDEX, span)
            )
            ib.let("store", tensor_ops.write(output, [0], ir.Cast(value, DataType.INT64, span)))
        ib.return_stmt(output)
    mlir = _generate_mlir(ir.Program([f.get_result()], "NarrowStartLiteral", span))
    assert "arith.select" in mlir, f"a start literal that changes sign needs the correction:\n{mlir}"


def test_narrowed_loop_variable_does_not_skip_the_sign_correction():
    """A loop variable's lower bound only proves a sign at the width it is emitted at.

    `EmitArithOperand` coerces an operand into the operation's dtype, so over an
    INDEX loop starting at 2147483648 the `i` reaching an INT32 `FloorMod` is
    -2147483648. The recorded lower bound is positive and says nothing about
    that, so a bare `remsi` would return -2 where floor-modulo gives 1. The
    shortcut therefore requires the variable to reach the operation unnarrowed.
    """
    span = ir.Span.unknown()
    output_type = ir.TensorType([1], DataType.INT64)
    ib = IRBuilder()
    with ib.function("narrowed_loop_var", type=ir.FunctionType.InCore) as f:
        output = f.param("output", output_type)
        f.return_type(output_type)
        i_var = ib.var("i", ir.ScalarType(DataType.INDEX))
        with ib.for_loop(i_var, 2147483648, 2147483649, 1):
            narrowed = ir.FloorMod(i_var, ir.ConstInt(3, DataType.INT32, span), DataType.INT32, span)
            value = ib.let("m", narrowed)
            ib.let("store", tensor_ops.write(output, [0], ir.Cast(value, DataType.INT64, span)))
        ib.return_stmt(output)
    mlir = _generate_mlir(ir.Program([f.get_result()], "NarrowedLoopVar", span))
    assert "arith.select" in mlir, f"a narrowed loop variable still needs the correction:\n{mlir}"


def test_nested_narrowed_operation_does_not_skip_the_sign_correction():
    """A sign proof must be carried out at the width each nested operation runs at.

    The dividend of an INDEX `FloorMod` is here an INT32 `FloorDiv`. Proving the
    whole subtree at the enclosing INDEX width accepts the induction variable and
    never sees the narrowing: emission coerces `i` to INT32 as -2147483648, takes
    the quotient -1073741824, and widens that *negative* value back to INDEX, so a
    bare `remsi` returns -1 where floor-modulo gives 2. Each nested operation must
    therefore execute at the dtype the proof is being made at.
    """
    span = ir.Span.unknown()
    output_type = ir.TensorType([1], DataType.INT64)
    ib = IRBuilder()
    with ib.function("nested_narrowed_op", type=ir.FunctionType.InCore) as f:
        output = f.param("output", output_type)
        f.return_type(output_type)
        i_var = ib.var("i", ir.ScalarType(DataType.INDEX))
        with ib.for_loop(i_var, 2147483648, 2147483649, 1):
            quotient = ir.FloorDiv(i_var, ir.ConstInt(2, DataType.INT32, span), DataType.INT32, span)
            nested = ir.FloorMod(quotient, ir.ConstInt(3, DataType.INDEX, span), DataType.INDEX, span)
            value = ib.let("m", nested)
            ib.let("store", tensor_ops.write(output, [0], ir.Cast(value, DataType.INT64, span)))
        ib.return_stmt(output)
    mlir = _generate_mlir(ir.Program([f.get_result()], "NestedNarrowedOp", span))
    assert "arith.select" in mlir, f"a nested narrowed operation still needs the correction:\n{mlir}"


def test_overflowing_product_does_not_skip_the_sign_correction():
    """A non-negative dividend is not enough: the arithmetic must also not wrap.

    Over an INDEX loop `0, 1, 2`, `i * 4611686018427387904` is non-negative term
    by term, but wraps to INT64_MIN at `i == 2`, where a bare `remsi` yields -2
    instead of the floor-modulo result 1. The shortcut that skips the correction
    therefore does not recognise sums or products at all.
    """
    span = ir.Span.unknown()
    output_type = ir.TensorType([1], DataType.INT64)
    ib = IRBuilder()
    with ib.function("overflowing_product", type=ir.FunctionType.InCore) as f:
        output = f.param("output", output_type)
        f.return_type(output_type)
        # A real loop variable, so the dividend has a known non-negative start.
        i_var = ib.var("i", ir.ScalarType(DataType.INDEX))
        with ib.for_loop(i_var, 0, 3, 1):
            scaled = ir.Mul(
                i_var, ir.ConstInt(4611686018427387904, DataType.INDEX, span), DataType.INDEX, span
            )
            value = ib.let(
                "m", ir.FloorMod(scaled, ir.ConstInt(3, DataType.INDEX, span), DataType.INDEX, span)
            )
            ib.let("store", tensor_ops.write(output, [0], ir.Cast(value, DataType.INT64, span)))
        ib.return_stmt(output)
    mlir = _generate_mlir(ir.Program([f.get_result()], "OverflowingProduct", span))
    assert "arith.select" in mlir, f"the correction must survive an overflowing dividend:\n{mlir}"


def test_float_floor_mod_keeps_float_remainder():
    """The signed integer correction must not change floating-point remainder."""
    mlir = _scalar_floor_mod_mlir(DataType.FP32)
    assert "arith.remf" in mlir
    assert "arith.remsi" not in mlir
    assert "arith.select" not in mlir


def _run_scalar_ptoas_on_cpu(
    tmp_path, mlir: str, function_name: str, output_count: int, cases: list[tuple[int, int]]
) -> list[list[int]]:
    """Run untouched PTOAS arithmetic with device setup and synchronization stubbed on CPU.

    UBSan traps without its runtime library, including undefined arithmetic in
    a speculatively evaluated correction branch.
    """
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")
    compiler = shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("No C++ compiler is available")

    cpp = pto_backend._compile_pto_module(mlir, function_name, str(tmp_path))
    cpp = _preprocess_ptoas_output(cpp)
    source = f"""
#include <cstdint>
#include <iostream>
#define __aicore__
#define __gm__
// Execute the vector kernel body emitted by the default compilation pipeline.
#define __DAV_VEC__
constexpr int PIPE_ALL = 0, PIPE_MTE3 = 1, PIPE_S = 2, EVENT_ID0 = 0;
enum class cache_line_t {{ SINGLE_CACHE_LINE, ENTIRE_DATA_CACHE }};
enum class mem_dsb_t {{ ALL }};
void pipe_barrier(int) {{}}
void set_flag(int, int, int) {{}}
void wait_flag(int, int, int) {{}}
void dcci(void*, cache_line_t) {{}}
void dsb(mem_dsb_t) {{}}
void set_mask_norm() {{}}
void set_vector_mask(uint64_t, uint64_t) {{}}
{cpp}
int main() {{
    int64_t dividend, divisor;
    while (std::cin >> dividend >> divisor) {{
        int64_t output[{output_count}] = {{}};
        {function_name}(output, dividend, divisor);
        for (int64_t value : output) std::cout << value << ' ';
        std::cout << '\\n';
    }}
}}
"""
    executable = tmp_path / function_name
    compiled = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O1",
            "-fsanitize=undefined",
            "-fsanitize-undefined-trap-on-error",
            "-fno-sanitize-recover=undefined",
            "-x",
            "c++",
            "-",
            "-o",
            str(executable),
        ],
        input=source,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert compiled.returncode == 0, compiled.stderr

    executed = subprocess.run(
        [str(executable)],
        input="".join(f"{lhs} {rhs}\n" for lhs, rhs in cases),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert executed.returncode == 0, executed.stderr
    return [list(map(int, line.split())) for line in executed.stdout.splitlines()]


@pytest.mark.parametrize(
    "dtype",
    [
        DataType.INT8,
        DataType.INT16,
        DataType.INT32,
        DataType.INT64,
        DataType.UINT8,
        DataType.UINT16,
        DataType.UINT32,
        DataType.UINT64,
        DataType.INDEX,
        DataType.FP32,
        DataType.BOOL,
    ],
    ids=str,
)
def test_scalar_bool_cast_ptoas_matches_python_without_device(tmp_path, dtype):
    """Literal and runtime BOOL casts must agree on 0/1, including after PTOAS folding."""
    span = ir.Span.unknown()
    output_type = ir.TensorType([5], DataType.INT64)
    ib = IRBuilder()
    with ib.function("scalar_bool_cast", type=ir.FunctionType.InCore) as f:
        output = f.param("output", output_type)
        signed = f.param("signed", ir.ScalarType(DataType.INT8))
        flag = f.param("flag", ir.ScalarType(DataType.BOOL))
        f.return_type(output_type)
        condition = ir.gt(signed, ir.ConstInt(0, DataType.INT8, span))
        for offset, operand in enumerate(
            (ir.ConstBool(False, span), ir.ConstBool(True, span), flag, condition)
        ):
            value = ib.let(f"cast_{offset}", ir.Cast(operand, dtype, span))
            if dtype.is_unsigned_int():
                # Preserve 0/1 while bridging the unsigned result to a same-width
                # signed carrier; general unsigned widening is a separate recipe.
                signed_dtype = {
                    DataType.UINT8: DataType.INT8,
                    DataType.UINT16: DataType.INT16,
                    DataType.UINT32: DataType.INT32,
                    DataType.UINT64: DataType.INT64,
                }[dtype]
                value = ib.let(f"signed_{offset}", ir.Cast(value, signed_dtype, span))
            ib.let(
                f"store_{offset}", tensor_ops.write(output, [offset], ir.Cast(value, DataType.INT64, span))
            )
        # BOOL needs zero extension, but ordinary negative integers still need
        # sign extension. Keep that control in the same generated function.
        ib.let("signed_control", tensor_ops.write(output, [4], ir.Cast(signed, DataType.INT64, span)))
        ib.return_stmt(output)

    mlir = _generate_mlir(ir.Program([f.get_result()], "ScalarBoolCast", span))
    assert not re.search(r"arith\.(extsi|sitofp|index_cast) [^\n]*: i1 to", mlir), mlir
    cases = [(-1, 0), (0, 1), (1, 0), (1, 1)]
    actual = _run_scalar_ptoas_on_cpu(tmp_path, mlir, "scalar_bool_cast", 5, cases)
    assert actual == [[0, 1, flag, int(signed > 0), signed] for signed, flag in cases]


def test_scalar_bool_cast_dsl_matches_python_without_device(tmp_path):
    """The public pl.cast surface retains the same semantics through the default pipeline."""

    @pl.program
    class BoolCasts:
        @pl.function(type=pl.FunctionType.InCore)
        def scalar_bool_cast_dsl(
            self,
            output: pl.Out[pl.Tensor[[5], pl.INT64]],
            signed: pl.Scalar[pl.INT8],
            flag: pl.Scalar[pl.BOOL],
        ) -> pl.Tensor[[5], pl.INT64]:
            output = pl.write(output, [0], pl.cast(pl.const(False, pl.BOOL), pl.INT64))
            output = pl.write(output, [1], pl.cast(pl.const(True, pl.BOOL), pl.INT64))
            output = pl.write(output, [2], pl.cast(flag, pl.INT64))
            output = pl.write(output, [3], pl.cast(signed > pl.const(0, pl.INT8), pl.INT64))
            output = pl.write(output, [4], pl.cast(signed, pl.INT64))
            return output

    mlir = _generate_default_mlir(BoolCasts)
    cases = [(-1, 0), (0, 1), (1, 0), (1, 1)]
    actual = _run_scalar_ptoas_on_cpu(tmp_path, mlir, "scalar_bool_cast_dsl", 5, cases)
    assert actual == [[0, 1, flag, int(signed > 0), signed] for signed, flag in cases]


def _signed_floor_divmod_cases(
    dtype: DataType,
) -> tuple[tuple[int | None, ...], tuple[int | None, ...], list[tuple[int, int]]]:
    """Share sign, narrowing, exact-division, and boundary cases for quotient and remainder."""
    bits = {DataType.INT8: 8, DataType.INT16: 16, DataType.INT32: 32}.get(dtype, 64)
    minimum = -(1 << (bits - 1))
    maximum = (1 << (bits - 1)) - 1
    divisors = (None, 24, -24, maximum, minimum)
    effective_divisors = divisors
    if dtype == DataType.INT32:
        # Positive INT64 2**32-3 becomes negative i32 -3; the inverse literal
        # becomes +3. Constant-sign shortcuts must use the emitted i32 sign.
        divisors += ((1 << 32) - 3, -((1 << 32) - 3))
        effective_divisors += (-3, 3)
    elif dtype in (DataType.INT8, DataType.INT16):
        # Signless i8/i16 constants accept the positive bit pattern for -3.
        # Its raw Python value must not select the positive-divisor shortcut.
        divisors += ((1 << bits) - 3,)
        effective_divisors += (-3,)
    cases = [
        (-97, 24),
        (97, -24),
        (-97, -24),
        (97, 24),
        (-96, 24),
        (96, -24),
        (-96, -24),
        (96, 24),
        (0, 24),
        (0, -24),
        (minimum, 24),
        (maximum, -24),
        (maximum - 1, maximum),
        (minimum + 1, minimum),
        (minimum, minimum),
        (maximum, minimum),
        (-1, minimum),
        (1, maximum),
        (minimum, 1),
        (maximum, -1),
        (minimum, maximum),
        (maximum, maximum),
    ]
    # MIN / -1 and division by zero are undefined in remsi and excluded.
    return divisors, effective_divisors, cases


@pytest.mark.parametrize(
    "dtype",
    [DataType.INT8, DataType.INT16, DataType.INT32, DataType.INT64, DataType.INDEX],
    ids=["i8", "i16", "i32", "i64", "index"],
)
def test_signed_floor_mod_ptoas_matches_python_without_device(tmp_path, dtype):
    """Execute official PTOAS scalar C++ on CPU, including signed boundary cases.

    Hardware synchronization has no effect on scalar arithmetic and is stubbed;
    every modulo, comparison, select, cast, and store comes from PTOAS unchanged.
    UBSan traps on undefined arithmetic without requiring its runtime library,
    including eager signed overflow in an unselected correction branch.
    """
    divisors, effective_divisors, cases = _signed_floor_divmod_cases(dtype)
    mlir = _scalar_floor_mod_mlir(dtype, divisors, include_owner=True)
    actual = _run_scalar_ptoas_on_cpu(tmp_path, mlir, "scalar_floor_mod", len(divisors) + 1, cases)
    expected = [
        [lhs % (rhs if divisor is None else divisor) for divisor in effective_divisors] + [48 + lhs % 24]
        for lhs, rhs in cases
    ]
    assert len(actual) == len(expected), actual
    for case, values, reference in zip(cases, actual, expected):
        assert values == reference, f"FloorMod results for {dtype}, input pair {case}"


def _scalar_floor_divmod_mlir(dtype: DataType, divisors: tuple[int | None, ...] = (None,)) -> str:
    """Keep quotient/remainder let-bound while separately simplifying their inline reconstruction."""
    span = ir.Span.unknown()
    output_type = ir.TensorType([4 * len(divisors)], DataType.INT64)
    ib = IRBuilder()
    with ib.function("scalar_floor_divmod", type=ir.FunctionType.InCore) as f:
        output = f.param("output", output_type)
        dividend = f.param("dividend", ir.ScalarType(dtype))
        divisor = f.param("divisor", ir.ScalarType(dtype))
        f.return_type(output_type)
        for index, constant in enumerate(divisors):
            constant_type = DataType.INT64 if dtype == DataType.INT32 else dtype
            rhs = divisor if constant is None else ir.ConstInt(constant, constant_type, span)
            quotient_expr = ir.FloorDiv(dividend, rhs, dtype, span)
            remainder_expr = ir.FloorMod(dividend, rhs, dtype, span)
            quotient = ib.let(f"quotient_{index}", quotient_expr)
            remainder = ib.let(f"remainder_{index}", remainder_expr)
            # A let prevents the simplifier from seeing q/r's defining expressions.
            # Widen small operands before q * rhs, which can lie just outside
            # their signed range. INT64/INDEX use same-width wrapping arithmetic.
            if dtype in (DataType.INT8, DataType.INT16, DataType.INT32):
                wide_rhs = ir.Cast(ir.Cast(rhs, dtype, span), DataType.INT64, span)
                product = ir.Mul(ir.Cast(quotient, DataType.INT64, span), wide_rhs, DataType.INT64, span)
                recombined = ir.Add(product, ir.Cast(remainder, DataType.INT64, span), DataType.INT64, span)
            else:
                recombined = ir.Add(ir.Mul(quotient, rhs, dtype, span), remainder, dtype, span)
            inline = ir.Add(ir.Mul(quotient_expr, rhs, dtype, span), remainder_expr, dtype, span)
            simplified = arith.Analyzer().simplify(inline)
            ir.assert_structural_equal(simplified, dividend)
            for offset, expression in enumerate((quotient, remainder, recombined, simplified)):
                value = ib.let(f"value_{index}_{offset}", ir.Cast(expression, DataType.INT64, span))
                ib.let(f"store_{index}_{offset}", tensor_ops.write(output, [4 * index + offset], value))
        ib.return_stmt(output)
    return _generate_mlir(ir.Program([f.get_result()], "ScalarFloorDivMod", span))


@pytest.mark.parametrize(
    "dtype", [DataType.INT8, DataType.INT16, DataType.INT32, DataType.INT64, DataType.INDEX]
)
def test_signed_floor_div_uses_floor_semantics(dtype):
    """FloorDiv must agree with FloorMod before and after reconstruction simplification."""
    span = ir.Span.unknown()
    folded = arith.fold_const(
        ir.FloorDiv(ir.ConstInt(-97, dtype, span), ir.ConstInt(24, dtype, span), dtype, span)
    )
    assert isinstance(folded, ir.ConstInt)
    assert folded.value == -5
    mlir = _scalar_floor_divmod_mlir(dtype)
    assert "arith.floordivsi" in mlir
    assert "arith.remsi" in mlir


@pytest.mark.parametrize("dtype, opcode", [(DataType.FP32, "arith.divf"), (DataType.UINT32, "arith.divui")])
def test_floor_div_preserves_float_and_unsigned_paths(dtype, opcode):
    """Float division and unsigned floor division retain their respective semantics."""
    span = ir.Span.unknown()
    ib = IRBuilder()
    with ib.function("scalar_division", type=ir.FunctionType.InCore) as f:
        lhs = f.param("lhs", ir.ScalarType(dtype))
        rhs = f.param("rhs", ir.ScalarType(dtype))
        ib.let("quotient", ir.FloorDiv(lhs, rhs, dtype, span))
        ib.return_stmt()
    mlir = _generate_mlir(ir.Program([f.get_result()], "ScalarDivision", span))
    assert opcode in mlir
    assert "arith.floordivsi" not in mlir
    if dtype == DataType.UINT32:
        assert re.search(r"arith.divui .* : i32", mlir)
        assert "ui32 to i32" in mlir
        assert "arith.divsi" not in mlir


@pytest.mark.parametrize(
    "dtype",
    [DataType.INT8, DataType.INT16, DataType.INT32, DataType.INT64, DataType.INDEX],
    ids=["i8", "i16", "i32", "i64", "index"],
)
def test_signed_floor_divmod_ptoas_matches_python_without_device(tmp_path, dtype):
    """Execute q, r, let-bound q*y+r, and the simplified inline form through PTOAS."""
    divisors, effective_divisors, cases = _signed_floor_divmod_cases(dtype)
    mlir = _scalar_floor_divmod_mlir(dtype, divisors)
    actual = _run_scalar_ptoas_on_cpu(tmp_path, mlir, "scalar_floor_divmod", 4 * len(divisors), cases)
    assert len(actual) == len(cases), actual
    for (lhs, rhs), values in zip(cases, actual):
        expected = []
        for constant in effective_divisors:
            divisor = rhs if constant is None else constant
            expected.extend((lhs // divisor, lhs % divisor, lhs, lhs))
        assert values == expected, f"FloorDiv/FloorMod results for {dtype}, input pair {(lhs, rhs)}"


def test_pto_codegen_tile_mul():
    """Test that tile.mul generates pto.tmul."""

    @pl.program
    class MulProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def mul_test(
            self,
            a: pl.Tensor[[32, 32], pl.FP32],
            b: pl.Tensor[[32, 32], pl.FP32],
            c: pl.Tensor[[32, 32], pl.FP32],
        ):
            tile_a = pl.load(a, offsets=[0, 0], shapes=[32, 32])
            tile_b = pl.load(b, offsets=[0, 0], shapes=[32, 32])
            tile_c = pl.mul(tile_a, tile_b)
            pl.store(tile_c, offsets=[0, 0], output_tensor=c)

    mlir_code = _generate_default_mlir(MulProgram)

    # Verify tmul generation
    assert "pto.tmul" in mlir_code
    assert "ins(" in mlir_code
    assert "outs(" in mlir_code


def test_pto_codegen_tile_adds():
    """Test that tile.adds generates pto.tadds with scalar constant."""

    @pl.program
    class AddsProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def adds_test(self, a: pl.Tensor[[32, 32], pl.FP32], b: pl.Tensor[[32, 32], pl.FP32]):
            tile_a = pl.load(a, offsets=[0, 0], shapes=[32, 32])
            tile_b = pl.add(tile_a, 3.14)
            pl.store(tile_b, offsets=[0, 0], output_tensor=b)

    mlir_code = _generate_default_mlir(AddsProgram)

    # Verify tadds generation
    assert "pto.tadds" in mlir_code

    # Verify scalar constant generation
    assert "arith.constant" in mlir_code
    assert ": f32" in mlir_code


@pytest.mark.parametrize(
    "dtype, mlir_type, encodings",
    [
        (DataType.FP32, "f32", ("0x7FC00000", "0x7F800000", "0xFF800000")),
        (DataType.FP16, "f16", ("0x7E00", "0x7C00", "0xFC00")),
        (DataType.BF16, "bf16", ("0x7FC0", "0x7F80", "0xFF80")),
    ],
)
@pytest.mark.parametrize("index, value", [(0, math.nan), (1, math.inf), (2, -math.inf)])
@pytest.mark.ptoas_compile
def test_nonfinite_constants_ptoas(tmp_path, dtype, mlir_type, encodings, index, value):
    """Non-finite constants retain their target type and are accepted by PTOAS."""
    span = ir.Span.unknown()
    tensor_type = ir.TensorType([4, 8], dtype)
    ib = IRBuilder()
    with ib.function("constant_store", type=ir.FunctionType.InCore) as f:
        dest = f.param("dest", tensor_type)
        f.return_type(tensor_type)
        constant = ir.ConstFloat(value, dtype, span)
        first = ib.let("first", tensor_ops.write(dest, [0, 0], constant))
        result = ib.let("result", tensor_ops.write(first, [0, 1], constant))
        ib.return_stmt(result)
    mlir = _generate_mlir(ir.Program([f.get_result()], "Constants", span))
    assert mlir.count(f"arith.constant {encodings[index]} : {mlir_type}") == 1
    assert "arith.constant nan" not in mlir
    assert "arith.constant inf" not in mlir
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")
    cpp = pto_backend._compile_pto_module(mlir, "constant_store", str(tmp_path))
    assert "constant_store" in cpp


@pytest.mark.parametrize(
    "source_bits, expected",
    [(0xFFF8000000000000, "0xFFC00000"), (0x7FF0000000000001, "0x7F800001")],
)
def test_nonfinite_nan_sign_and_payload(source_bits, expected):
    """Narrowing retains NaN sign and never turns a truncated payload into infinity."""
    value = struct.unpack(">d", source_bits.to_bytes(8, "big"))[0]
    span = ir.Span.unknown()
    tensor_type = ir.TensorType([4, 8], DataType.FP32)
    ib = IRBuilder()
    with ib.function("nan_store", type=ir.FunctionType.InCore) as f:
        dest = f.param("dest", tensor_type)
        f.return_type(tensor_type)
        result = ib.let("result", tensor_ops.write(dest, [0, 0], ir.ConstFloat(value, DataType.FP32, span)))
        ib.return_stmt(result)
    mlir = _generate_mlir(ir.Program([f.get_result()], "NaN", span))
    assert f"arith.constant {expected} : f32" in mlir


@pytest.mark.ptoas_compile
def test_float_constant_finite_values_and_signed_zero_ptoas(tmp_path):
    """Special-value formatting must retain finite values and distinct signed zeros."""
    span = ir.Span.unknown()
    dtype = DataType.FP32
    tensor_type = ir.TensorType([4, 8], dtype)
    ib = IRBuilder()
    with ib.function("finite_store", type=ir.FunctionType.InCore) as f:
        dest = f.param("dest", tensor_type)
        f.return_type(tensor_type)
        for index, value in enumerate([0.0, -0.0, 1.25, 5.8774717541114375e-39]):
            dest = ib.let(
                f"write_{index}", tensor_ops.write(dest, [0, index], ir.ConstFloat(value, dtype, span))
            )
        ib.return_stmt(dest)
    mlir = _generate_mlir(ir.Program([f.get_result()], "Finite", span))
    literals = re.findall(r"arith.constant (\S+) : f32", mlir)
    assert len(literals) == 4
    values = [float(literal) for literal in literals]
    assert values == [0.0, -0.0, 1.25, 5.8774717541114375e-39]
    assert math.copysign(1.0, values[0]) == 1.0
    assert math.copysign(1.0, values[1]) == -1.0
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")
    cpp = pto_backend._compile_pto_module(mlir, "finite_store", str(tmp_path))
    assert "finite_store" in cpp


@pytest.mark.parametrize("expression", ["math.nan", "math.inf", "-math.inf"])
@pytest.mark.ptoas_compile
def test_nonfinite_select_ptoas(tmp_path, expression):
    """Issue 3401: a typed non-finite select operand compiles through PTOAS."""
    program = pl.parse(f"""
import math
@pl.program
class SelectConstant:
    @pl.function(type=pl.FunctionType.InCore)
    def select_constant(self, a: pl.Tensor[[32, 32], pl.FP32], b: pl.Tensor[[32, 32], pl.FP32]):
        value = pl.load(a, [0, 0], [32, 32])
        mask = pl.tile.cmps(value, 0.0, cmp_type=0)
        result = pl.tile.select(mask, pl.const({expression}, pl.FP32), value)
        pl.store(result, [0, 0], b)
""")
    assert isinstance(program, ir.Program)
    mlir = _generate_default_mlir(program)
    assert "pto.tsel" in mlir
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")
    cpp = pto_backend._compile_pto_module(mlir, "select_constant", str(tmp_path))
    assert "select_constant" in cpp


def test_pto_codegen_tile_int_literal_scalar_is_not_index():
    """A bare int literal on an INT32 tile must emit an i32 operand, never index.

    Regression: the DSL parses ``5`` to ``ConstInt(5, INDEX)``; ``index`` is not
    a legal ``pto.t*s`` operand type. IR-construction unit tests stop before
    codegen, so this checks the emitted operand type at the codegen boundary.
    """

    @pl.program
    class IntAddsProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def adds_test(self, a: pl.Tensor[[32, 32], pl.INT32], b: pl.Tensor[[32, 32], pl.INT32]):
            tile_a = pl.load(a, offsets=[0, 0], shapes=[32, 32])
            tile_b = pl.add(tile_a, 5)
            pl.store(tile_b, offsets=[0, 0], output_tensor=b)

    lines = _get_mlir_lines(_generate_default_mlir(IntAddsProgram))
    tadds = _single_line(lines, "pto.tadds")
    assert "index" not in tadds, f"scalar operand is still index: {tadds}"
    assert ", i32)" in tadds, f"scalar operand is not i32: {tadds}"


@pytest.mark.parametrize(
    ("op_name", "pto_op_name"),
    [
        ("tile.shls", "pto.tshls"),
        ("tile.shrs", "pto.tshrs"),
    ],
)
def test_pto_codegen_tile_shift_scalar_index_operand_is_cast_to_i32(op_name, pto_op_name):
    """Tile-scalar shift codegen must never pass an index operand to PTOAS.

    Shift amounts have an i32 PTOAS contract independent of the tile dtype, so
    deserialized or directly constructed INDEX operands are widened here. The
    bitwise scalar family instead requires a same-width signless scalar and is
    covered separately.
    """
    span = ir.Span.unknown()
    tensor_type = ir.TensorType([32, 32], DataType.INT32)
    ib = IRBuilder()
    with ib.function(f"{op_name.removeprefix('tile.')}_index_operand", type=ir.FunctionType.InCore) as f:
        input_tensor = f.param("input", tensor_type)
        output_tensor = f.param("output", tensor_type, direction=ir.ParamDirection.Out)
        input_tile = ib.let("input_tile", tile.load(input_tensor, [0, 0], [32, 32]))
        scalar = ir.ConstInt(5, DataType.INDEX, span)
        args = [input_tile, scalar]
        result_tile = ib.let("result_tile", ir.create_op_call(op_name, args, {}, span))
        result = ib.let("result", tile.store(result_tile, [0, 0], output_tensor))
        f.return_type(tensor_type)
        ib.return_stmt(result)

    program = ir.Program([f.get_result()], f"{op_name.removeprefix('tile.')}_index_operand", span)
    # The round-trip instrument reparses the literal through the Python wrapper,
    # which normalizes it before the backend can observe the direct-IR input.
    with ir.PassContext([], ir.VerificationLevel.NONE):
        lines = _get_mlir_lines(_generate_default_mlir(program))
    bitwise_line = _single_line(lines, pto_op_name)
    assert "index" not in bitwise_line, f"scalar operand is still index: {bitwise_line}"
    assert ", i32" in bitwise_line, f"scalar operand is not i32: {bitwise_line}"
    assert any("arith.index_cast" in line and "index to i32" in line for line in lines)


def test_pto_codegen_tile_bitwise_unsigned_scalar_is_normalized_without_bridge():
    """UINT32 literal sugar directly creates the same-width signless i32 operand."""

    @pl.program
    class UIntAndsProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def ands_test(self, src: pl.Tensor[[32, 32], pl.UINT32], out: pl.Tensor[[32, 32], pl.UINT32]):
            src_tile = pl.load(src, offsets=[0, 0], shapes=[32, 32])
            result_tile = pl.ands(src_tile, 5)
            pl.store(result_tile, offsets=[0, 0], output_tensor=out)

    lines = _get_mlir_lines(_generate_default_mlir(UIntAndsProgram))
    tands = _single_line(lines, "pto.tands")
    assert ", ui32) outs" not in tands, f"scalar operand is still unsigned: {tands}"
    assert ", i32) outs" in tands, f"scalar operand is not i32: {tands}"
    assert not any("builtin.unrealized_conversion_cast" in line and "ui32 to i32" in line for line in lines)


def test_pto_codegen_tensor_bitwise_unsigned_ssa_scalar_keeps_i16():
    """Tensor-to-tile lowering forwards an explicit signless companion scalar unchanged."""

    @pl.program
    class UIntOrsSSAProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def ors_test(
            self,
            src: pl.Tensor[[32, 32], pl.UINT16],
            scalar_src: pl.Tensor[[1], pl.INT16],
            out: pl.Out[pl.Tensor[[32, 32], pl.UINT16]],
        ) -> pl.Tensor[[32, 32], pl.UINT16]:
            scalar: pl.Scalar[pl.INT16] = pl.read(scalar_src, [0])
            out = pl.assemble(out, pl.tensor.ors(src, scalar), [0, 0])
            return out

    lines = _get_mlir_lines(_generate_default_mlir(UIntOrsSSAProgram))
    tors = _single_line(lines, "pto.tors")
    assert ", i16) outs" in tors, f"scalar operand is not same-width i16: {tors}"
    assert not any("i16 to i32" in line for line in lines)


def test_pto_codegen_tensor_int_literal_scalar_is_not_index():
    """A tensor-level int literal must lower to an i32-operand tadds, never index.

    The tensor path is stricter: an index scalar promotes the *result* tensor to
    index. This guards the lowered ``tile.adds`` after ConvertTensorToTileOps.
    """

    @pl.program
    class TensorIntAddsProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def adds_test(
            self, a: pl.Tensor[[32, 32], pl.INT32], out: pl.Out[pl.Tensor[[32, 32], pl.INT32]]
        ) -> pl.Tensor[[32, 32], pl.INT32]:
            out = pl.assemble(out, pl.tensor.adds(a, 5), [0, 0])
            return out

    lines = _get_mlir_lines(_generate_default_mlir(TensorIntAddsProgram))
    tadds = _find_lines(lines, "pto.tadds")
    assert tadds, "no pto.tadds emitted"
    assert all("index" not in ln for ln in tadds), f"a scalar operand is still index: {tadds}"
    assert any(", i32)" in ln for ln in tadds), f"no i32 scalar operand: {tadds}"


def test_pto_codegen_constants():
    """Test that constants are generated correctly."""

    @pl.program
    class ConstantProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def const_test(self, a: pl.Tensor[[32, 32], pl.FP32], b: pl.Tensor[[32, 32], pl.FP32]):
            tile_a = pl.load(a, offsets=[0, 0], shapes=[32, 32])
            pl.store(tile_a, offsets=[0, 0], output_tensor=b)

    mlir_code = _generate_default_mlir(ConstantProgram)

    # Verify index constants
    assert "arith.constant" in mlir_code
    assert ": index" in mlir_code
    assert "%c0_index" in mlir_code or "%c32_index" in mlir_code


def test_pto_codegen_ssa_naming():
    """Test that SSA value names are correct."""

    @pl.program
    class SSAProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def ssa_test(
            self,
            a: pl.Tensor[[32, 32], pl.FP32],
            b: pl.Tensor[[32, 32], pl.FP32],
            c: pl.Tensor[[32, 32], pl.FP32],
        ):
            tile_a = pl.load(a, offsets=[0, 0], shapes=[32, 32])
            tile_b = pl.load(b, offsets=[0, 0], shapes=[32, 32])
            tile_c = pl.mul(tile_a, tile_b)
            pl.store(tile_c, offsets=[0, 0], output_tensor=c)

    mlir_code = _generate_default_mlir(SSAProgram)

    # Verify SSA value naming pattern
    assert "%arg0" in mlir_code  # Function parameters
    # SSA variables use IR-derived names (e.g., %a_0_view) or numeric fallbacks
    assert "%" in mlir_code  # SSA values present
    assert "%c" in mlir_code  # Constants


def test_pto_codegen_code_generation_order():
    """Test that code is generated in correct order: constants, views, allocs, body."""

    @pl.program
    class OrderProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def order_test(self, a: pl.Tensor[[32, 32], pl.FP32], b: pl.Tensor[[32, 32], pl.FP32]):
            tile = pl.load(a, offsets=[0, 0], shapes=[32, 32])
            pl.store(tile, offsets=[0, 0], output_tensor=b)

    lines = _get_mlir_lines(_generate_default_mlir(OrderProgram))

    # Find indices of key operations
    const_idx = next((i for i, line in enumerate(lines) if "arith.constant" in line), -1)
    view_idx = next((i for i, line in enumerate(lines) if "make_tensor_view" in line), -1)
    alloc_idx = next((i for i, line in enumerate(lines) if "alloc_tile" in line), -1)
    load_idx = next((i for i, line in enumerate(lines) if "tload" in line), -1)

    # Verify order: constants < make_tensor_view < alloc_tile < operations
    assert const_idx < view_idx, "Constants should come before make_tensor_view"
    assert view_idx < alloc_idx, "make_tensor_view should come before alloc_tile"
    assert alloc_idx < load_idx, "alloc_tile should come before tload"


def test_pto_codegen_multiple_functions():
    """Test PTOCodegen with multiple functions."""

    @pl.program
    class MultiFunc:
        @pl.function(type=pl.FunctionType.InCore)
        def func1(self, a: pl.Tensor[[32, 32], pl.FP32], b: pl.Tensor[[32, 32], pl.FP32]):
            tile = pl.load(a, offsets=[0, 0], shapes=[32, 32])
            pl.store(tile, offsets=[0, 0], output_tensor=b)

        @pl.function(type=pl.FunctionType.InCore)
        def func2(self, x: pl.Tensor[[32, 32], pl.FP32], y: pl.Tensor[[32, 32], pl.FP32]):
            tile = pl.load(x, offsets=[0, 0], shapes=[32, 32])
            pl.store(tile, offsets=[0, 0], output_tensor=y)

    mlir_code = _generate_default_mlir(MultiFunc)

    # Verify both functions are present
    assert "func.func @func1" in mlir_code
    assert "func.func @func2" in mlir_code


def test_pto_codegen_reusability():
    """Test that the same PTOCodegen instance can be used multiple times."""

    @pl.program
    class ReusableProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def test_func(self, a: pl.Tensor[[32, 32], pl.FP32], b: pl.Tensor[[32, 32], pl.FP32]):
            tile = pl.load(a, offsets=[0, 0], shapes=[32, 32])
            pl.store(tile, offsets=[0, 0], output_tensor=b)

    transformed_program = _run_default_passes(ReusableProgram)

    # Use the same codegen instance multiple times
    codegen = PTOCodegen()

    code1 = _get_mlir_code(codegen.generate(transformed_program))
    code2 = _get_mlir_code(codegen.generate(transformed_program))

    # Verify both calls produce valid code
    assert isinstance(code1, str)
    assert isinstance(code2, str)
    assert "func.func @test_func" in code1
    assert "func.func @test_func" in code2
    assert code1 == code2  # Should produce identical output


# --- Kernel wrapper generation tests ---


class TestPreprocessPtoasOutput:
    """Tests for _preprocess_ptoas_output."""

    def test_strips_include(self):
        result = _preprocess_ptoas_output(SAMPLE_PTOAS_OUTPUT)
        assert '#include "pto/pto-inst.hpp"' not in result

    def test_strips_using_namespace(self):
        result = _preprocess_ptoas_output(SAMPLE_PTOAS_OUTPUT)
        assert "using namespace pto;" not in result

    def test_replaces_global_aicore(self):
        result = _preprocess_ptoas_output(SAMPLE_PTOAS_OUTPUT)
        assert "__global__ AICORE void" not in result
        assert "static __aicore__ void test_func" in result

    def test_replaces_extern_c_global_aicore(self):
        result = _preprocess_ptoas_output(
            'extern "C" __global__ AICORE void copy_hidden(__gm__ bfloat16_t* v1) {\n  return;\n}\n'
        )
        assert 'extern "C" static __aicore__' not in result
        assert 'extern "C"' not in result
        assert "static __aicore__ void copy_hidden" in result

    def test_preserves_function_body(self):
        result = _preprocess_ptoas_output(SAMPLE_PTOAS_OUTPUT)
        assert "TLOAD(v1);" in result
        assert "TADDS(v2);" in result
        assert "TSTORE(v3);" in result

    def test_drops_runtime_managed_ffts_base_write(self):
        result = _preprocess_ptoas_output(
            "AICORE void kernel(__gm__ int64_t* workspace) {\n"
            "  uint64_t ffts_addr = (uint64_t) workspace;\n"
            "  set_ffts_base_addr(ffts_addr);\n"
            "  wait_flag_dev(3);\n"
            "}\n"
        )
        assert "set_ffts_base_addr" not in result
        assert "(uint64_t) workspace" in result
        assert "wait_flag_dev(3)" in result

    def test_preserves_helpers(self):
        result = _preprocess_ptoas_output(SAMPLE_PTOAS_OUTPUT)
        assert "ptoas_bitcast" in result

    def test_leaves_ptoas_tensor_type_names_untouched(self):
        source = "Tensor value; GlobalTensor<float> global; TensorView view; ChipTensor arg;\n"

        assert _preprocess_ptoas_output(source) == source

    def test_mgather_preprocess_fast_path_preserves_unrelated_content(self):
        source = "AICORE void kernel() {\n  TSTORE(v3);\n}\n"

        assert _preprocess_ptoas_output(source) == "static __aicore__ void kernel() {\n  TSTORE(v3);\n}\n"

    def test_preserves_grouped_mx_tquant_name_for_pinned_pto_isa(self):
        source = (
            "AICORE void kernel() {\n"
            "  TQUANT<1, pto::MxQuantAlg::OcpMxFp8E4M3>(dst, src, exp, max, scaling);\n"
            "  TQUANT<0, MxQuantAlg::OcpMxFp4E2M1>(dst4, src4, exp4, max4, scaling4);\n"
            "}\n"
        )

        result = _preprocess_ptoas_output(source)

        assert "TQUANT<1, pto::MxQuantAlg::OcpMxFp8E4M3>" in result
        assert "TQUANT<0, MxQuantAlg::OcpMxFp4E2M1>" in result
        assert "TQuant<" not in result

    def test_preserves_legacy_non_mx_tquant_name(self):
        source = "AICORE void kernel() {\n  TQUANT<QuantMode::F322F16>(dst, src, scale);\n}\n"

        assert "TQUANT<QuantMode::F322F16>" in _preprocess_ptoas_output(source)

    def test_restores_mgather_wrapper_operands(self):
        result = _preprocess_ptoas_output(
            "AICORE void kernel() {\n"
            "  Tile<TileType::Vec, float, 8, 16> dst_tile;\n"
            "  __ubuf__ float* dst_ptr = dst_tile.data();\n"
            "  GlobalTensor<float, Shape, Stride> table;\n"
            "  __gm__ float* table_ptr = (__gm__ float*) table;\n"
            "  Tile<TileType::Vec, int32_t, 1, 8> idx_tile;\n"
            "  __ubuf__ int32_t* idx_ptr = idx_tile.data();\n"
            "  MGATHER<pto::Coalesce::Row>(dst_ptr, table_ptr, idx_ptr);\n"
            "}\n"
        )

        assert "MGATHER<pto::Coalesce::Row>(dst_tile, table, idx_tile);" in result
        assert "dst_ptr" not in result
        assert "table_ptr" not in result
        assert "idx_ptr" not in result

    def test_leaves_mgather_with_non_unique_pointer_alias_unchanged(self):
        source = (
            "AICORE void kernel() {\n"
            "  __ubuf__ float* dst_ptr = dst_tile.data();\n"
            "  __gm__ float* table_ptr = (__gm__ float*) table;\n"
            "  __ubuf__ int32_t* idx_ptr = idx_tile.data();\n"
            "  consume(dst_ptr);\n"
            "  MGATHER(dst_ptr, table_ptr, idx_ptr);\n"
            "}\n"
        )

        result = _preprocess_ptoas_output(source)

        assert "consume(dst_ptr);" in result
        assert "MGATHER(dst_ptr, table_ptr, idx_ptr);" in result
        assert "__gm__ float* table_ptr = (__gm__ float*) table;" in result

    def test_restores_four_operand_mat_elem_mgather(self):
        result = _preprocess_ptoas_output(
            "AICORE void kernel() {\n"
            "  __cbuf__ float* dst_ptr = dst_tile.data();\n"
            "  __gm__ float* table_ptr = (__gm__ float*) table;\n"
            "  __gm__ int32_t* idx_ptr = (__gm__ int32_t*) indices;\n"
            "  __gm__ float* scratch_ptr = (__gm__ float*) scratch;\n"
            "  MGATHER<pto::Coalesce::Elem>(dst_ptr, table_ptr, idx_ptr, scratch_ptr);\n"
            "}\n"
        )

        assert "MGATHER<pto::Coalesce::Elem>(dst_tile, table, indices, scratch);" in result
        assert "_ptr" not in result

    def test_restores_mat_elem_with_direct_scratch_wrapper(self):
        result = _preprocess_ptoas_output(
            "AICORE void kernel() {\n"
            "  __cbuf__ float* dst_ptr = dst_tile.data();\n"
            "  __gm__ float* table_ptr = (__gm__ float*) table;\n"
            "  __gm__ int32_t* idx_ptr = (__gm__ int32_t*) indices;\n"
            "  GlobalTensor<float, Shape, Stride> scratch;\n"
            "  MGATHER<pto::Coalesce::Elem>(dst_ptr, table_ptr, idx_ptr, scratch);\n"
            "}\n"
        )

        assert "MGATHER<pto::Coalesce::Elem>(dst_tile, table, indices, scratch);" in result
        assert "dst_ptr" not in result
        assert "table_ptr" not in result
        assert "idx_ptr" not in result
        assert "GlobalTensor<float, Shape, Stride> scratch;" in result

    def test_restores_reused_local_names_in_multiple_functions(self):
        def make_function(function_name):
            return (
                f"AICORE void {function_name}() {{\n"
                f"  __ubuf__ float* v1 = {function_name}_dst.data();\n"
                f"  __gm__ float* v2 = (__gm__ float*) {function_name}_table;\n"
                f"  __ubuf__ int32_t* v3 = {function_name}_idx.data();\n"
                "  MGATHER(v1, v2, v3);\n"
                "}\n"
            )

        source = make_function("first") + make_function("second")

        result = _preprocess_ptoas_output(source)

        assert "MGATHER(first_dst, first_table, first_idx);" in result
        assert "MGATHER(second_dst, second_table, second_idx);" in result
        assert "__gm__ float* v2" not in result


class TestGenerateArgUnpacking:
    """Tests for _generate_arg_unpacking."""

    def test_tensor_only(self):
        func = _make_func("test_fn", [("a", "tensor"), ("b", "tensor"), ("out", "tensor")])
        code, names = _generate_arg_unpacking(func)
        assert "reinterpret_cast<__gm__ Tensor*>(args[0])" in code
        assert "reinterpret_cast<__gm__ Tensor*>(args[1])" in code
        assert "reinterpret_cast<__gm__ Tensor*>(args[2])" in code
        assert names == ["a", "b", "out"]

    def test_mixed_tensor_scalar(self):
        func = _make_func("test_fn", [("input", "tensor"), ("scale", "scalar"), ("output", "tensor")])
        code, names = _generate_arg_unpacking(func)
        # Tensors-first: input=args[0], output=args[1], scale=args[2]
        assert "reinterpret_cast<__gm__ Tensor*>(args[0])" in code
        assert "reinterpret_cast<__gm__ Tensor*>(args[1])" in code
        assert "scale_conv.u64 = args[2];" in code
        assert "float scale = scale_conv.val;" in code
        assert names == ["input", "output", "scale"]

    def test_scalar_only(self):
        func = _make_func("test_fn", [("x", "scalar"), ("y", "scalar")])
        code, names = _generate_arg_unpacking(func)
        assert "x_conv.u64 = args[0];" in code
        assert "y_conv.u64 = args[1];" in code
        assert names == ["x", "y"]

    def test_dynamic_tensor_extracts_shapes_dims(self):
        func = _get_dyn_incore_func()
        code, names = _generate_arg_unpacking(func)
        # TH is dim 0 of first tensor a__ssa_v0 — read from a__ssa_v0_tensor->shapes[0]
        assert "a__ssa_v0_tensor->shapes[0]" in code
        assert "int64_t TH" in code
        # TW is dim 1 of first tensor a__ssa_v0 — read from a__ssa_v0_tensor->shapes[1]
        assert "a__ssa_v0_tensor->shapes[1]" in code
        assert "int64_t TW" in code
        # dynamic dims appended after tensor params
        assert names == ["a__ssa_v0", "b__ssa_v0", "output__ssa_v0", "TH", "TW"]

    @pytest.mark.parametrize("dtype", [DataType.FP4E2M1X2, DataType.FP4E1M2X2])
    def test_dynamic_fp4_last_dim_preserves_runtime_carriers(self, dtype):
        span = ir.Span.unknown()
        carrier_k = ir.Var("CARRIER_K", ir.ScalarType(DataType.INDEX), span)
        rows = ir.ConstInt(16, DataType.INDEX, span)
        ib = IRBuilder()
        with ib.function("fp4_dynamic", type=ir.FunctionType.InCore) as f:
            f.param("x", ir.TensorType([rows, carrier_k], dtype))

        code, names = _generate_arg_unpacking(f.get_result())
        assert "int64_t CARRIER_K = static_cast<int64_t>(x_tensor->shapes[1]);" in code
        assert names == ["x", "CARRIER_K"]

    def test_dynamic_tensor_deduplicates_vars(self):
        # TH and TW each appear in a__ssa_v0, b__ssa_v0, and output__ssa_v0 but should be extracted only once
        func = _get_dyn_incore_func()
        code, names = _generate_arg_unpacking(func)
        assert code.count("int64_t TH") == 1
        assert code.count("int64_t TW") == 1

    def test_dynamic_tensor_expr_dim_extracts_base_var(self):
        # Regression: for shape dim (BATCH * 128), wrapper should recover BATCH
        # from runtime shape[0] as shapes[0] / 128.
        func = _get_dyn_expr_incore_func()
        code, names = _generate_arg_unpacking(func)
        assert "int64_t BATCH = (static_cast<int64_t>(q_tensor->shapes[0]) / 128);" in code
        assert names == ["q", "out", "BATCH"]

    def test_dynamic_tensor_const_left_mul_extracts_var(self):
        """Regression: shape dim (ConstInt * Var) must invert like (Var * ConstInt)."""
        span = ir.Span.unknown()
        idx = DataType.INDEX
        batch_var = ir.Var("BATCH", ir.ScalarType(idx), span)
        dim = ir.Mul(ir.ConstInt(128, idx, span), batch_var, idx, span)
        ty = ir.TensorType([dim, ir.ConstInt(64, idx, span)], DataType.BF16)

        ib = IRBuilder()
        with ib.function("dyn_const_left", type=ir.FunctionType.InCore) as f:
            t = f.param("t", ty)
            out = f.param("out", ty)
            tile_t = ib.let("tile_t", tile.load(t, [0, 0], [16, 64]))
            ret = ib.let("ret", tile.store(tile_t, [0, 0], out))
            f.return_type(ty)
            ib.return_stmt(ret)
        func = f.get_result()

        code, names = _generate_arg_unpacking(func)
        assert "int64_t BATCH = (static_cast<int64_t>(t_tensor->shapes[0]) / 128);" in code
        assert names == ["t", "out", "BATCH"]

    def test_dynamic_tensor_multi_var_shape_expr_collects_both(self):
        """Regression: shape [BATCH, HEAD, static] must collect both dynamic Vars."""
        span = ir.Span.unknown()
        idx = DataType.INDEX
        batch_var = ir.Var("BATCH", ir.ScalarType(idx), span)
        head_var = ir.Var("HEAD", ir.ScalarType(idx), span)
        ty = ir.TensorType([batch_var, head_var, ir.ConstInt(64, idx, span)], DataType.BF16)

        ib = IRBuilder()
        with ib.function("dyn_multi_var", type=ir.FunctionType.InCore) as f:
            t = f.param("t", ty)
            out = f.param("out", ty)
            tile_t = ib.let("tile_t", tile.load(t, [0, 0], [16, 64]))
            ret = ib.let("ret", tile.store(tile_t, [0, 0], out))
            f.return_type(ty)
            ib.return_stmt(ret)
        func = f.get_result()

        code, names = _generate_arg_unpacking(func)
        assert "int64_t BATCH = static_cast<int64_t>(t_tensor->shapes[0]);" in code
        assert "int64_t HEAD = static_cast<int64_t>(t_tensor->shapes[1]);" in code
        assert names == ["t", "out", "BATCH", "HEAD"]

    def test_dynamic_tensor_mixed_invertibility_prefers_invertible_source(self):
        """Regression: when the same Var appears in two tensor shapes -- the first
        non-invertible (Var + const) and the second invertible (Var * const) --
        wrapper codegen must extract from the invertible one. Previously the
        emission was done on first sighting and the later upgrade was dead code,
        producing wrong runtime values."""
        span = ir.Span.unknown()
        idx = DataType.INDEX
        batch_var = ir.Var("BATCH", ir.ScalarType(idx), span)
        bad_dim = ir.Mul(batch_var, batch_var, idx, span)
        good_dim = ir.Mul(batch_var, ir.ConstInt(128, idx, span), idx, span)
        bad_ty = ir.TensorType([bad_dim, ir.ConstInt(64, idx, span)], DataType.BF16)
        good_ty = ir.TensorType([good_dim, ir.ConstInt(64, idx, span)], DataType.BF16)

        ib = IRBuilder()
        with ib.function("dyn_mixed_func", type=ir.FunctionType.InCore) as f:
            # `a` exposes BATCH only via BATCH * BATCH (non-invertible).
            f.param("a", bad_ty)
            # `b` exposes BATCH via BATCH * 128 (invertible -- shape / 128).
            b = f.param("b", good_ty)
            out = f.param("out", good_ty)
            b_tile = ib.let("b_tile", tile.load(b, [0, 0], [16, 64]))
            ret = ib.let("ret", tile.store(b_tile, [0, 0], out))
            f.return_type(good_ty)
            ib.return_stmt(ret)
        func = f.get_result()

        code, names = _generate_arg_unpacking(func)
        # Must extract from `b`'s shape (invertible), not `a`'s shape (would be
        # BATCH + 1, mis-assigned as BATCH if the buggy fallback were taken).
        assert "int64_t BATCH = (static_cast<int64_t>(b_tensor->shapes[0]) / 128);" in code
        assert "static_cast<int64_t>(a_tensor->shapes[0])" not in code
        assert names == ["a", "b", "out", "BATCH"]

    def test_dynamic_tensor_affine_ops_extract(self):
        """Injective affine dims can be inverted; floor division needs an explicit scalar."""
        span = ir.Span.unknown()
        idx = DataType.INDEX
        v_add = ir.Var("V_ADD", ir.ScalarType(idx), span)
        v_sub = ir.Var("V_SUB", ir.ScalarType(idx), span)
        v_mul = ir.Var("V_MUL", ir.ScalarType(idx), span)
        v_div = ir.Var("V_DIV", ir.ScalarType(idx), span)
        static = ir.ConstInt(64, idx, span)
        ty_add = ir.TensorType([ir.Add(v_add, ir.ConstInt(2, idx, span), idx, span), static], DataType.BF16)
        ty_sub = ir.TensorType([ir.Sub(v_sub, ir.ConstInt(3, idx, span), idx, span), static], DataType.BF16)
        ty_mul = ir.TensorType([ir.Mul(v_mul, ir.ConstInt(4, idx, span), idx, span), static], DataType.BF16)
        ty_div = ir.TensorType(
            [ir.FloorDiv(v_div, ir.ConstInt(5, idx, span), idx, span), static], DataType.BF16
        )

        ib = IRBuilder()
        with ib.function("dyn_affine_func", type=ir.FunctionType.InCore) as f:
            a = f.param("a", ty_add)
            f.param("b", ty_sub)
            f.param("c", ty_mul)
            f.param("d", ty_div)
            out = f.param("out", ty_add)
            t = ib.let("t", tile.load(a, [0, 0], [16, 64]))
            ret = ib.let("ret", tile.store(t, [0, 0], out))
            f.return_type(ty_add)
            ib.return_stmt(ret)
        func = f.get_result()

        # V_DIV=10 and V_DIV=11 both produce a descriptor extent of 2.
        # Recovering V_DIV as extent*5 silently changed the kernel's semantics.
        with pytest.raises(ValueError, match="V_DIV.*non-invertible"):
            _generate_arg_unpacking(func)
        func = ir.Function(
            func.name, [v_div, *func.params], func.return_types, func.body, span, func.func_type
        )
        code, names = _generate_arg_unpacking(func)
        assert "int64_t V_ADD = (static_cast<int64_t>(a_tensor->shapes[0]) - 2);" in code
        assert "int64_t V_SUB = (static_cast<int64_t>(b_tensor->shapes[0]) + 3);" in code
        assert "int64_t V_MUL = (static_cast<int64_t>(c_tensor->shapes[0]) / 4);" in code
        assert "V_DIV_conv.u64 = args[5]" in code
        assert names == ["a", "b", "c", "d", "out", "V_DIV", "V_ADD", "V_SUB", "V_MUL"]

    def test_dynamic_tensor_no_invertible_source_raises(self):
        """Regression: if a Var only appears in non-invertible shape expressions
        (e.g. ``BATCH * BATCH``), wrapper codegen must raise a clear error instead of
        silently emitting ``BATCH = shapes[i]`` (wrong value and downstream OOB)."""
        span = ir.Span.unknown()
        idx = DataType.INDEX
        batch_var = ir.Var("BATCH", ir.ScalarType(idx), span)
        bad_dim = ir.Mul(batch_var, batch_var, idx, span)
        bad_ty = ir.TensorType([bad_dim, ir.ConstInt(64, idx, span)], DataType.BF16)

        ib = IRBuilder()
        with ib.function("dyn_bad_func", type=ir.FunctionType.InCore) as f:
            a = f.param("a", bad_ty)
            a_tile = ib.let("a_tile", tile.load(a, [0, 0], [16, 64]))
            ret = ib.let("ret", a_tile)
            f.return_type(bad_ty)
            ib.return_stmt(ret)
        func = f.get_result()

        with pytest.raises(ValueError, match="non-invertible"):
            _generate_arg_unpacking(func)

    def test_dynamic_tensor_const_left_add_sub_extracts_var(self):
        """Reversal of operand order for Add/Sub: ``c + var`` and ``c - var`` must
        invert symmetrically to ``var + c`` and ``var - c``.

        - ``shape = c + var``   ->   ``var = shape - c``
        - ``shape = c - var``   ->   ``var = c - shape``
        """
        span = ir.Span.unknown()
        idx = DataType.INDEX
        v_add = ir.Var("V_CADD", ir.ScalarType(idx), span)
        v_sub = ir.Var("V_CSUB", ir.ScalarType(idx), span)
        static = ir.ConstInt(64, idx, span)
        ty_add = ir.TensorType([ir.Add(ir.ConstInt(7, idx, span), v_add, idx, span), static], DataType.BF16)
        ty_sub = ir.TensorType([ir.Sub(ir.ConstInt(9, idx, span), v_sub, idx, span), static], DataType.BF16)

        ib = IRBuilder()
        with ib.function("dyn_const_left_addsub", type=ir.FunctionType.InCore) as f:
            a = f.param("a", ty_add)
            f.param("b", ty_sub)
            out = f.param("out", ty_add)
            t = ib.let("t", tile.load(a, [0, 0], [16, 64]))
            ret = ib.let("ret", tile.store(t, [0, 0], out))
            f.return_type(ty_add)
            ib.return_stmt(ret)
        func = f.get_result()

        code, names = _generate_arg_unpacking(func)
        assert "int64_t V_CADD = (static_cast<int64_t>(a_tensor->shapes[0]) - 7);" in code
        assert "int64_t V_CSUB = (9 - static_cast<int64_t>(b_tensor->shapes[0]));" in code
        assert names == ["a", "b", "out", "V_CADD", "V_CSUB"]

    def test_dynamic_tensor_unary_expr_var_is_collected_and_non_invertible(self):
        """Regression: ``Neg(var)`` and other UnaryExpr shape dims walk into the
        collector (the Var ends up in the dyn-dim list) but the inverter has no
        rule for them, so wrapper codegen must raise ``non-invertible`` rather
        than silently fabricating a wrong recovery formula."""
        span = ir.Span.unknown()
        idx = DataType.INDEX
        var = ir.Var("V_NEG", ir.ScalarType(idx), span)
        dim = ir.Neg(var, idx, span)
        ty = ir.TensorType([dim, ir.ConstInt(64, idx, span)], DataType.BF16)

        # The param type alone drives the collector, so the body just hands it
        # back: ``Neg(V_NEG)`` is provably non-positive, and any load out of it
        # would be a read past the end of the tensor.
        ib = IRBuilder()
        with ib.function("dyn_unary_func", type=ir.FunctionType.InCore) as f:
            a = f.param("a", ty)
            f.return_type(ty)
            ib.return_stmt(a)
        func = f.get_result()

        with pytest.raises(ValueError, match="non-invertible"):
            _generate_arg_unpacking(func)


class TestGenerateKernelWrapper:
    """Tests for _generate_kernel_wrapper."""

    _A5_VEC_GUARD = (
        "#if defined(__DAV_VEC__) && defined(PTO_NPU_ARCH_A5) && "
        "!defined(__CPU_SIM) && !defined(__COSTMODEL)\n"
    )

    def test_contains_kernel_entry(self):
        func = _make_func("my_kernel", [("a", "tensor"), ("s", "scalar"), ("out", "tensor")])
        wrapper = _generate_kernel_wrapper(func, SAMPLE_PTOAS_OUTPUT)
        assert "void kernel_entry(__gm__ int64_t* args)" in wrapper

    def test_contains_includes(self):
        func = _make_func("my_kernel", [("a", "tensor"), ("s", "scalar"), ("out", "tensor")])
        wrapper = _generate_kernel_wrapper(func, SAMPLE_PTOAS_OUTPUT)
        assert "#include <cstdint>" in wrapper
        assert "#include <pto/pto-inst.hpp>" in wrapper
        assert '#include "tensor.h"' in wrapper

    def test_clears_atomic_mode_before_argument_unpacking(self):
        func = _make_func("my_kernel", [("a", "tensor"), ("s", "scalar"), ("out", "tensor")])
        wrapper = _generate_kernel_wrapper(func, SAMPLE_PTOAS_OUTPUT)
        entry = wrapper[wrapper.index("void kernel_entry(__gm__ int64_t* args)") :]

        assert "AscendC::" not in wrapper
        assert "kernel_operator_common_intf.h" not in wrapper
        assert entry.count("set_atomic_none();") == 1
        assert (
            "#if !defined(__CPU_SIM) && !defined(__COSTMODEL)\n"
            "    // Reset AI Core atomic mode inherited from a prior kernel.\n"
            "    set_atomic_none();\n"
            "#endif"
        ) in entry
        assert entry.index("set_atomic_none();") < entry.index("// Unpack tensor: a")

    def test_contains_forward_call(self):
        func = _make_func("my_kernel", [("a", "tensor"), ("s", "scalar"), ("out", "tensor")])
        wrapper = _generate_kernel_wrapper(func, SAMPLE_PTOAS_OUTPUT)
        # Tensors-first: a=arg0, out=arg1, s=arg2
        assert "my_kernel(a, out, s);" in wrapper

    def test_clears_inherited_hf32_mode_on_device_cube_before_forwarding(self):
        func = _make_func("my_kernel", [("a", "tensor"), ("s", "scalar"), ("out", "tensor")])
        wrapper = _generate_kernel_wrapper(func, SAMPLE_PTOAS_OUTPUT)
        entry = wrapper[wrapper.index("void kernel_entry(__gm__ int64_t* args)") :]
        reset = "set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));"

        assert entry.count(reset) == 1
        assert (
            "#if defined(__DAV_CUBE__) && !defined(__CPU_SIM) && !defined(__COSTMODEL)\n"
            "    // Start cube tasks in FP32 mode, independent of a prior task's HF32 setting.\n"
            f"    {reset}\n"
            "#endif"
        ) in entry
        assert entry.index(reset) < entry.index("// Unpack tensor: a")
        assert entry.index(reset) < entry.index("my_kernel(a, out, s);")
        assert "sbitset1(get_ctrl(), pto::MAD_MODE_BIT)" not in entry

    def test_clears_inherited_saturation_override_on_a5_device_vec_before_forwarding(self):
        func = _make_func("my_kernel", [("a", "tensor"), ("s", "scalar"), ("out", "tensor")])
        wrapper = _generate_kernel_wrapper(func, SAMPLE_PTOAS_OUTPUT, uses_reg_saturation=True)
        entry = wrapper[wrapper.index("void kernel_entry(__gm__ int64_t* args)") :]
        reset = "set_ctrl(sbitset0(get_ctrl(), 60));"

        assert entry.count(reset) == 1
        before, after = entry.split("my_kernel(a, out, s);")
        assert reset in before.split(self._A5_VEC_GUARD)[1].partition("#endif")[0]
        assert before.index("set_atomic_none();") < before.index(reset) < before.index("// Unpack tensor: a")
        restore = "set_ctrl(sbitset1(get_ctrl(), 60));"
        assert entry.count(restore) == 1
        assert (
            f"pipe_barrier(PIPE_ALL);\n    {restore}"
            in after.split(self._A5_VEC_GUARD)[1].partition("#endif")[0]
        )

    def test_restores_global_saturation_mode_on_a5_device_vec_without_reg_convert(self):
        func = _make_func("my_kernel", [("a", "tensor"), ("s", "scalar"), ("out", "tensor")])
        wrapper = _generate_kernel_wrapper(func, SAMPLE_PTOAS_OUTPUT)
        entry = wrapper[wrapper.index("void kernel_entry(__gm__ int64_t* args)") :]
        restore = "set_ctrl(sbitset1(get_ctrl(), 60));"
        assert entry.count(restore) == 1
        assert restore in entry.split(self._A5_VEC_GUARD, 1)[1].partition("#endif")[0]
        assert entry.index(restore) < entry.index("// Unpack tensor: a")
        assert entry.index(restore) < entry.index("my_kernel(a, out, s);")
        assert "sbitset0(get_ctrl(), 60)" not in entry
        assert "set_ctrl(" not in entry.split("my_kernel(a, out, s);")[1]

    def test_mixed_reg_convert_and_bf16_to_fp16_scopes_ctrl60_to_vf_adapter(self):
        func = _make_func("my_kernel", [("a", "tensor"), ("s", "scalar"), ("out", "tensor")])
        symbol = "__pypto_vf_my_kernel_0_tile_adapter"
        source = f"static AICORE void {symbol}() {{ run_vf(); }}\n" + SAMPLE_PTOAS_OUTPUT
        wrapper = _generate_kernel_wrapper(
            func, source, uses_reg_saturation=True, reg_saturation_vf_adapters=(symbol,)
        )
        adapter = wrapper.split(f"void {symbol}() {{")[1].split("run_vf();")[0]
        guard = adapter.split(self._A5_VEC_GUARD)[1].partition("#endif")[0]
        ctor, dtor = guard.split("__aicore__ ~__PyptoRegSatCtrlGuard()")
        clear = "set_ctrl(sbitset0(get_ctrl(), 60));"
        restore = "set_ctrl(sbitset1(get_ctrl(), 60));"
        assert (
            ctor.index("struct __PyptoRegSatCtrlGuard")
            < ctor.index("pipe_barrier(PIPE_ALL);")
            < ctor.index(clear)
        )
        assert (
            dtor.index("pipe_barrier(PIPE_ALL);")
            < dtor.index(restore)
            < dtor.index("__pypto_reg_sat_ctrl_guard;")
        )
        entry = wrapper.split("void kernel_entry(__gm__ int64_t* args)")[1]
        assert restore in entry.split(self._A5_VEC_GUARD)[1].partition("#endif")[0]
        assert entry.index(restore) < entry.index("my_kernel(a, out, s);")
        assert entry.count(restore) == 1 and clear not in entry

    def test_uses_reg_saturation_in_outlined_vf_helper(self):
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)

        @pl.program
        class Kernels:
            @pl.function(type=pl.FunctionType.AIV)
            def convert(
                self, src: pl.Tile[[64], pl.FP32, pl.Mem.Vec], dst: pl.Tile[[64], pl.INT32, pl.Mem.Vec]
            ):
                with pl.reg_scope():
                    x = pl.reg.load(src, lanes=64)
                    y = pl.reg.convert(x, dtype=pl.INT32, rounding="Z", saturate=False)
                    converted = pl.reg.store(dst, value=y)
                return converted

            @pl.function(type=pl.FunctionType.AIV)
            def copy(self, src: pl.Tile[[64], pl.FP32, pl.Mem.Vec]):
                return src

        program = passes.outline_reg_scopes()(Kernels)
        entry = program.get_function("convert")
        other = program.get_function("copy")
        (helper,) = (f for f in program.functions.values() if f.func_type == ir.FunctionType.VF)
        assert entry is not None and other is not None
        assert _uses_reg_saturation(helper)
        assert not _uses_reg_saturation(entry)
        assert _uses_reg_saturation(entry, program)
        assert not _uses_reg_saturation(other, program)

    def test_widening_reg_convert_does_not_use_reg_saturation(self):
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)

        @pl.function(type=pl.FunctionType.AIV)
        def widen(src: pl.Tile[[64], pl.FP16, pl.Mem.Vec], dst: pl.Tile[[64], pl.FP32, pl.Mem.Vec]):
            with pl.reg_scope():
                x = pl.reg.load(src, lanes=64)
                y = pl.reg.convert(x, dtype=pl.FP32)
                converted = pl.reg.store(dst, value=y)
            return converted

        assert not _uses_reg_saturation(widen)

    @pytest.mark.parametrize("src_dtype", [pl.BF16, pl.FP32])
    def test_uses_bf16_to_fp16_tile_cast(self, src_dtype):
        @pl.function(type=pl.FunctionType.AIV)
        def cast(src: pl.Tile[[1, 64], src_dtype, pl.Mem.Vec]):
            return pl.cast(src, pl.FP16, saturation_mode="on")

        assert _uses_bf16_to_fp16_tile_cast(cast) == (src_dtype == pl.BF16)

        ib = IRBuilder()
        with ib.function("buffer_cast", type=ir.FunctionType.AIV) as f:
            src = f.param("src", ir.BufferType([1, 64], src_dtype, ir.MemorySpace.Vec))
            dst = f.param("dst", ir.BufferType([1, 64], pl.FP16, ir.MemorySpace.Vec))
            span = ir.Span.unknown()
            ib.emit(
                ir.EvalStmt(
                    ir.Call(ir.get_op("buffer.cast"), [src, dst], {}, None, ir.VoidType(), span), span
                )
            )
        assert _uses_bf16_to_fp16_tile_cast(f.get_result()) == (src_dtype == pl.BF16)

    def test_defer_wait_wrapper_forwards_raw_args_through_checked_adapter(self):
        @pl.program
        class DeferredWrapperProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def deferred_kernel(
                self,
                signal: pld.DistributedTensor[[4, 8], pl.INT32],
                expected: pl.Scalar[pl.INT32],
            ):
                # Backend-only fixture: outlining a validated ``pl.at`` waiter
                # scope stamps this internal marker in production pipelines.
                pl.func_attr({"deferred_completion_waiter": True})
                pld.system.defer_wait(
                    signal,
                    offsets=[1, 2],
                    expected=expected,
                    cmp=pld.WaitCmp.Ge,
                )

        func = DeferredWrapperProgram.get_function("deferred_kernel")
        assert func is not None
        wrapper = _generate_kernel_wrapper(func, SAMPLE_PTOAS_OUTPUT)

        assert '#include "async_kernel_api.h"' in wrapper
        assert '#if !__has_include("async_kernel_api.h")' in wrapper
        assert "requires a Simpler runtime that provides async_kernel_api.h" in wrapper
        assert "static __aicore__ void pypto_register_counter_completion(" in wrapper
        assert "AsyncCtx ctx = get_async_ctx(raw_args);" in wrapper
        assert "if (!async_ctx_is_deferred(ctx))" in wrapper
        assert "const bool slab_is_valid =" in wrapper
        assert "ctx.completion_count != nullptr" in wrapper
        assert "ctx.completion_error_code != nullptr" in wrapper
        assert "ctx.completion_entries != nullptr" in wrapper
        assert "ctx.completion_capacity > 0" in wrapper
        assert "ctx.completion_capacity <= static_cast<uint32_t>(MAX_COMPLETIONS_PER_TASK)" in wrapper
        assert (
            wrapper.index("if (!async_ctx_is_deferred(ctx))")
            < wrapper.index("const bool slab_is_valid =")
            < wrapper.index("expected < 0 || expected > kMaxExpected")
        )
        assert wrapper.count("*ctx.completion_count = 0;") == 2
        assert "*ctx.completion_error_code = SIMPLER_ERROR_ASYNC_COMPLETION_INVALID;" in wrapper
        assert "defer_flush_range(ctx.completion_count, sizeof(*ctx.completion_count))" in wrapper
        assert "defer_flush_range(ctx.completion_error_code, sizeof(*ctx.completion_error_code))" in wrapper
        assert "__builtin_trap();" in wrapper and "trap();" in wrapper
        assert "expected < 0 || expected > kMaxExpected" in wrapper
        assert wrapper.index("expected < 0 || expected > kMaxExpected") < wrapper.index(
            "static_cast<uint32_t>(expected)"
        )
        assert "SIMPLER_ERROR_ASYNC_COMPLETION_INVALID" in wrapper
        # Registration + writeback delegates to the runtime's public helper
        # rather than restating its token fields. Its only failure is slab
        # overflow, which it records itself as ASYNC_WAIT_OVERFLOW, so the
        # adapter must not also publish REGISTRATION_FAILED.
        assert "save_expected_notification_counter(" in wrapper
        assert "SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED" not in wrapper
        # The only automatic detector for runtime capacity drift.
        assert "static_assert(MAX_COMPLETIONS_PER_TASK == 64," in wrapper
        assert "pto2::detail::defer_flush(ctx);" in wrapper
        assert ") + signal_tensor->start_offset;" in wrapper
        assert "deferred_kernel(signal, expected, args);" in wrapper

    def test_urma_transfer_wrapper_injects_adapter_and_forwards_raw_args(self):
        @pl.program
        class UrmaWrapperProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                dst: pld.DistributedTensor[[16, 64], pl.FP16],
                src: pld.DistributedTensor[[16, 64], pl.FP16],
                peer: pl.Scalar[pl.INT32],
            ):
                _out = pld.tensor.put_async(dst, peer=peer, src=src, engine=pld.CommEngine.URMA)

        func = UrmaWrapperProgram.get_function("kernel")
        assert func is not None
        wrapper = _generate_kernel_wrapper(func, SAMPLE_PTOAS_OUTPUT)

        assert '#include "backend/urma/urma_completion_kernel.h"' in wrapper
        assert '#include "platform_comm/comm_context.h"' in wrapper
        assert "static __aicore__ void pypto_urma_put_async_f16(" in wrapper
        assert "pypto_urma_transfer_impl<half, true>" in wrapper
        assert "comm_workspace<CommWorkspaceKind::URMA>" in wrapper
        assert "UrmaTput(" in wrapper
        assert "pipe_barrier(PIPE_ALL)" in wrapper
        # Dynamic subregions are bounded against each endpoint tensor's extent,
        # not only against the whole communication window.
        assert "int64_t dst_extent, int64_t src_extent" in wrapper
        assert "bytes > local_extent - local_off" in wrapper
        assert "bytes > remote_extent - remote_view_off" in wrapper
        # The kernel wrapper forwards the raw dispatch args required by the ABI.
        assert ", args);" in wrapper
        assert "pypto_register_counter_completion" not in wrapper

    @pytest.mark.parametrize(
        "dtype,suffix,cpp_type",
        [
            (pl.FP32, "f32", "float"),
            (pl.FP16, "f16", "half"),
            (pl.BF16, "bf16", "bfloat16_t"),
            (pl.INT8, "i8", "int8_t"),
            (pl.UINT8, "ui8", "uint8_t"),
            (pl.INT16, "i16", "int16_t"),
            (pl.UINT16, "ui16", "uint16_t"),
            (pl.INT32, "i32", "int32_t"),
            (pl.UINT32, "ui32", "uint32_t"),
            (pl.INT64, "i64", "int64_t"),
            (pl.UINT64, "ui64", "uint64_t"),
            (pl.FP8E4M3FN, "f8E4M3FN", "float8_e4m3_t"),
            (pl.FP8E5M2, "f8E5M2", "float8_e5m2_t"),
        ],
    )
    def test_urma_transfer_adapter_element_types(self, dtype, suffix, cpp_type):
        """Shared dtype conversions preserve every supported helper ABI."""

        @pl.program
        class TransferProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                dst: pld.DistributedTensor[[16, 64], dtype],
                src: pld.DistributedTensor[[16, 64], dtype],
                peer: pl.Scalar[pl.INT32],
            ):
                pld.tensor.put_async(dst, peer=peer, src=src, engine=pld.CommEngine.URMA)

        func = TransferProgram.get_function("kernel")
        assert func is not None
        wrapper = _generate_kernel_wrapper(func, SAMPLE_PTOAS_OUTPUT)

        assert f"static __aicore__ void pypto_urma_put_async_{suffix}(" in wrapper
        assert f"pypto_urma_transfer_impl<{cpp_type}, true>" in wrapper

    def test_ptoas_code_made_static(self):
        func = _make_func("my_kernel", [("a", "tensor"), ("s", "scalar"), ("out", "tensor")])
        wrapper = _generate_kernel_wrapper(func, SAMPLE_PTOAS_OUTPUT)
        assert "__global__ AICORE" not in wrapper
        assert "static __aicore__ void test_func" in wrapper

    def test_no_duplicate_includes(self):
        func = _make_func("my_kernel", [("a", "tensor"), ("s", "scalar"), ("out", "tensor")])
        wrapper = _generate_kernel_wrapper(func, SAMPLE_PTOAS_OUTPUT)
        count = wrapper.count("#include <pto/pto-inst.hpp>")
        assert count == 1, f"Expected 1 pto-inst include, found {count}"

    def test_dynamic_shape_forward_call_includes_dims(self):
        func = _get_dyn_incore_func()
        wrapper = _generate_kernel_wrapper(func, SAMPLE_PTOAS_OUTPUT)
        # Forward call must include dynamic dims TH and TW after tensor args.
        assert "dyn_func(a__ssa_v0, b__ssa_v0, output__ssa_v0, TH, TW);" in wrapper

    def test_dynamic_shape_shapes_extraction_in_wrapper(self):
        func = _get_dyn_incore_func()
        wrapper = _generate_kernel_wrapper(func, SAMPLE_PTOAS_OUTPUT)
        assert "a__ssa_v0_tensor->shapes[0]" in wrapper
        assert "a__ssa_v0_tensor->shapes[1]" in wrapper

    def test_split_aiv_wrapper_uses_runtime_subblock_bridge_on_a2a3(self):
        @pl.program
        class SplitWrapperProgram:
            @pl.function(type=pl.FunctionType.AIV, attrs={"split": pl.SplitMode.UP_DOWN})
            def split_vec(
                self,
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                pipe_buf = pl.reserve_buffer(name="c2v_slot_buffer", size=4096, base=0x1000)
                pl.aiv_initialize_pipe(dir_mask=1, slot_size=512, c2v_consumer_buf=pipe_buf)
                z_vec: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                    split=1
                )
                scaled: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.muls(z_vec, 2.0)
                pl.tfree_to_aic(z_vec)
                updated: pl.Tensor[[16, 16], pl.FP32] = pl.store(scaled, [0, 0], out)
                return updated

        transformed = _run_default_passes(SplitWrapperProgram)
        func = transformed.get_function("split_vec")
        assert func is not None
        assert _uses_dynamic_subblock_id(func) is True
        assert transformed.get_function("split_vec__aiv1") is None

        wrapper = _generate_kernel_wrapper(
            func,
            _split_ptoas_output_for(func.name, runtime_lane_param=True),
        )
        assert "PYPTO_FIXED_SUBBLOCK_ID" not in wrapper
        assert '#include "intrinsic.h"' in wrapper
        assert "[[block_local]]" not in wrapper
        assert "#define get_subblockid()" not in wrapper
        assert "int32_t __pypto_runtime_subblock_idx" not in wrapper
        assert "TileSplitAxis::TILE_UP_DOWN>(v3, v4 PYPTO_SPLIT_RUNTIME_LANE_ARG(v2));" in wrapper
        assert "#define PYPTO_SPLIT_RUNTIME_LANE_ARG(subblock_id) , subblock_id" in wrapper
        assert "#undef PYPTO_SPLIT_RUNTIME_LANE_ARG" in wrapper
        assert "int32_t __pypto_spmd_subblock_idx = get_sub_block_id(args);" in wrapper
        assert "split_vec(out__ssa_v0, __gm_pipe_buffer, __pypto_spmd_subblock_idx);" in wrapper

    def test_no_split_dual_dispatch_wrapper_uses_runtime_subblock_bridge_on_a2a3(self):
        @pl.program
        class NoSplitDualDispatchProgram:
            @pl.function(type=pl.FunctionType.AIV, attrs={"dual_aiv_dispatch": True})
            def nosplit_vec(
                self,
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                pl.tile.get_subblock_idx()
                zero_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.full([16, 16], dtype=pl.FP32, value=0.0)
                updated: pl.Tensor[[16, 16], pl.FP32] = pl.store(zero_tile, [0, 0], out)
                return updated

        func = NoSplitDualDispatchProgram.get_function("nosplit_vec")
        assert func is not None
        assert func.attrs.get("dual_aiv_dispatch") is True

        wrapper = _generate_kernel_wrapper(func, SAMPLE_PTOAS_OUTPUT)
        assert "PYPTO_FIXED_SUBBLOCK_ID" not in wrapper
        assert "[[block_local]]" not in wrapper
        assert "#define get_subblockid()" not in wrapper
        assert "int32_t __pypto_spmd_subblock_idx = get_sub_block_id(args);" in wrapper
        assert "__pypto_spmd_subblock_idx);" in wrapper

    def test_split_fifo_calls_reuse_existing_dynamic_subblock_parameter(self):
        """A function using the lane op forwards its existing PTOAS parameter to FIFO calls."""

        @pl.program
        class ExplicitLaneSplitProgram:
            @pl.function(type=pl.FunctionType.AIV)
            def split_vec(self):
                pl.func_attr({"split": pl.SplitMode.UP_DOWN})
                pl.tile.get_subblock_idx()
                pipe_buf = pl.reserve_buffer(name="c2v_slot_buffer", size=4096, base=0x1000)
                pl.aiv_initialize_pipe(dir_mask=1, slot_size=512, c2v_consumer_buf=pipe_buf)
                popped: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                    split=1
                )
                pl.tfree_to_aic(popped)

        func = ExplicitLaneSplitProgram.get_function("split_vec")
        assert func is not None

        wrapper = _generate_kernel_wrapper(
            func,
            _split_ptoas_output_for(func.name, runtime_lane_param=True),
        )

        assert "int32_t __pypto_runtime_subblock_idx" not in wrapper
        assert "TileSplitAxis::TILE_UP_DOWN>(v3, v4 PYPTO_SPLIT_RUNTIME_LANE_ARG(v2));" in wrapper
        assert "int32_t __pypto_spmd_subblock_idx = get_sub_block_id(args);" in wrapper
        assert "split_vec(__pypto_spmd_subblock_idx);" in wrapper

    @pytest.mark.parametrize(
        "explicit_push,explicit_pop", [(True, True), (True, False), (False, True), (False, False)]
    )
    @pytest.mark.parametrize("runtime_lane_param", [False, True])
    @pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
    def test_split_fifo_bridge_preserves_authored_lanes(
        self, explicit_push, explicit_pop, runtime_lane_param, backend_type, tmp_path
    ):
        """Mixed calls bridge only omitted lanes; authored third operands survive."""
        backend.reset_for_testing()
        backend.set_backend_type(backend_type)
        lane_op = "pl.tile.get_subblock_idx()" if runtime_lane_param else ""
        push_kw = ", aiv_subblockid=1" if explicit_push else ""
        pop_kw = ", aiv_subblockid=1" if explicit_pop else ""
        program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def split_vec(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        pl.func_attr({{"split": pl.SplitMode.UP_DOWN}})
        {lane_op}
        buf = pl.reserve_buffer(name="pipe", size=4096, base=0x1000)
        pl.aiv_initialize_pipe(buf, buf, dir_mask=3, slot_size=1024)
        popped: pl.Tile[[8, 16], pl.FP32, pl.Mem.Vec] = pl.tpop_from_aic(split=1{pop_kw})
        pl.tpush_to_aic(popped, split=1{push_kw})
        pl.tfree_to_aic(popped)
""")
        func = program.get_function("split_vec")
        assert func is not None
        source = _split_ptoas_output_for(
            func.name, runtime_lane_param=runtime_lane_param, direction="DIR_BOTH", include_push=True
        )
        pipe, popped, produced = ("v3", "v4", "v5") if runtime_lane_param else ("v2", "v3", "v4")
        lane = "static_cast<int64_t>(1)"
        for tile_name, explicit in ((popped, explicit_pop), (produced, explicit_push)):
            if explicit:
                source = source.replace(f">({pipe}, {tile_name});", f">({pipe}, {tile_name}, {lane});")
        wrapper = _generate_kernel_wrapper(func, source)
        diagnostic = "Explicit aiv_subblockid requires NPU execution; CPU simulation is unsupported."
        if explicit_push or explicit_pop:
            assert wrapper.startswith(f'#if defined(__CPU_SIM)\n#error "{diagnostic}"\n#endif\n')
        else:
            assert diagnostic not in wrapper

        # Compile the emitted pre-header diagnostic only; no simulator or kernel runs.
        compiler = shutil.which("g++") or shutil.which("c++")
        assert compiler is not None, "A C++ compiler is required to verify the CPU-mode diagnostic"
        guard_source = tmp_path / "lane_guard.cpp"
        guard_source.write_text(wrapper.partition("#include")[0])
        for cpu_sim in (False, True):
            command = [compiler, "-E", "-x", "c++", str(guard_source)]
            if cpu_sim:
                command.append("-D__CPU_SIM")
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            rejected = cpu_sim and (explicit_push or explicit_pop)
            assert (result.returncode != 0) == rejected, result.stderr
            if rejected:
                assert diagnostic in result.stderr

        for tile_name, explicit in ((popped, explicit_pop), (produced, explicit_push)):
            if explicit:
                assert f">({pipe}, {tile_name}, {lane});" in wrapper
                assert f"{tile_name} PYPTO_SPLIT_RUNTIME_LANE_ARG" not in wrapper
            elif backend_type == BackendType.Ascend910:
                assert f">({pipe}, {tile_name} PYPTO_SPLIT_RUNTIME_LANE_ARG(" in wrapper
        if explicit_push and explicit_pop:
            assert "PYPTO_SPLIT_RUNTIME_LANE_ARG" not in wrapper
            assert "__pypto_runtime_subblock_idx" not in wrapper

    def test_legacy_fixed_lane_wrapper_keeps_compile_time_subblock_id(self):
        """Legacy lane-specialized AIV wrappers retain their fixed lane override."""

        @pl.program
        class FixedLaneSplitProgram:
            @pl.function(type=pl.FunctionType.AIV)
            def split_vec__aiv1(self):
                pl.func_attr({"split": pl.SplitMode.UP_DOWN})
                pipe_buf = pl.reserve_buffer(name="c2v_slot_buffer", size=4096, base=0x1000)
                pl.aiv_initialize_pipe(dir_mask=1, slot_size=512, c2v_consumer_buf=pipe_buf)
                popped: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                    split=1
                )
                pl.tfree_to_aic(popped)

        func = FixedLaneSplitProgram.get_function("split_vec__aiv1")
        assert func is not None

        wrapper = _generate_kernel_wrapper(func, _split_ptoas_output_for(func.name))

        assert "#define PYPTO_FIXED_SUBBLOCK_ID 1" in wrapper
        assert "#define get_subblockid() PYPTO_FIXED_SUBBLOCK_ID" in wrapper
        assert "TileSplitAxis::TILE_UP_DOWN>(v2, v3);" in wrapper
        assert "__pypto_runtime_subblock_idx" not in wrapper

    def test_one_automatic_pipe_supports_different_sequential_split_tile_sizes(self):
        """Per-call lane forwarding must not assume one byte offset per automatic FIFO."""

        @pl.program
        class SequentialTransfersProgram:
            @pl.function(type=pl.FunctionType.AIV)
            def split_vec(self):
                pl.func_attr({"split": pl.SplitMode.UP_DOWN})
                pipe_buf = pl.reserve_buffer(name="c2v_slot_buffer", size=65536, base=0x1000)
                pl.aiv_initialize_pipe(
                    pipe_buf,
                    pipe_buf,
                    dir_mask=3,
                    slot_size=16384,
                    slot_num=4,
                )
                first: pl.Tile[[16, 64], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                    split=1
                )
                reply: pl.Tile[[16, 64], pl.FP32] = pl.tile.muls(first, 2.0)
                pl.tpush_to_aic(reply, split=1)
                pl.tfree_to_aic(first)
                second: pl.Tile[[16, 128], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                    split=1
                )
                pl.tfree_to_aic(second)

        func = SequentialTransfersProgram.get_function("split_vec")
        assert func is not None
        fixture = """\
#include "pto/pto-inst.hpp"
using namespace pto;

AICORE void split_vec() {
  auto pipe = TPipe<0, Direction::DIR_BOTH, 16384, 4, 4, false>(0, 0, 0);
  Tile<TileType::Vec, float, 16, 64, BLayout::RowMajor> first;
  Tile<TileType::Vec, float, 16, 64, BLayout::RowMajor> reply;
  Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor> second;
  TPOP<TPipe<0, Direction::DIR_BOTH, 16384, 4, 4, false>,
       Tile<TileType::Vec, float, 16, 64, BLayout::RowMajor>,
       TileSplitAxis::TILE_UP_DOWN>(pipe, first);
  TPUSH<TPipe<0, Direction::DIR_BOTH, 16384, 4, 4, false>,
        Tile<TileType::Vec, float, 16, 64, BLayout::RowMajor>,
        TileSplitAxis::TILE_UP_DOWN>(pipe, reply);
  TFREE<TPipe<0, Direction::DIR_BOTH, 16384, 4, 4, false>,
        TileSplitAxis::TILE_UP_DOWN>(pipe);
  TPOP<TPipe<0, Direction::DIR_BOTH, 16384, 4, 4, false>,
       Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor>,
       TileSplitAxis::TILE_UP_DOWN>(pipe, second);
  return;
}
"""

        wrapper = _generate_kernel_wrapper(func, fixture)

        assert wrapper.count("PYPTO_SPLIT_RUNTIME_LANE_ARG(__pypto_runtime_subblock_idx)") == 3
        assert "TileSplitAxis::TILE_UP_DOWN>(pipe);" in wrapper
        assert ".setEntryOffset(" not in wrapper

    def test_split_fifo_bridge_fails_closed_when_ptoas_omits_an_endpoint_kind(self):
        """Missing split PTOAS endpoint directions are rejected during wrapper generation."""

        @pl.program
        class BidirectionalProgram:
            @pl.function(type=pl.FunctionType.AIV)
            def split_vec(self):
                pl.func_attr({"split": pl.SplitMode.UP_DOWN})
                pipe_buf = pl.reserve_buffer(name="pipe", size=4096, base=0x1000)
                pl.aiv_initialize_pipe(pipe_buf, pipe_buf, dir_mask=3, slot_size=1024)
                popped: pl.Tile[[8, 16], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                    split=1
                )
                produced: pl.Tile[[8, 16], pl.BF16] = pl.tile.cast(popped, target_type=pl.BF16)
                pl.tpush_to_aic(produced, split=1)
                pl.tfree_to_aic(popped)

        func = BidirectionalProgram.get_function("split_vec")
        assert func is not None
        pop_only = _split_ptoas_output_for(func.name, direction="DIR_BOTH")

        with pytest.raises(RuntimeError, match=r"IR push/pop=1/1, PTOAS push/pop=0/1"):
            _generate_kernel_wrapper(func, pop_only)

    def test_split_aiv_wrapper_uses_runtime_subblock_bridge_in_group_output_on_a2a3(
        self, tmp_path, monkeypatch
    ):
        @pl.program
        class MixedGroupWrapperProgram:
            @pl.function(type=pl.FunctionType.AIC, attrs={"split": pl.SplitMode.UP_DOWN})
            def split_cube(self, x: pl.Tensor[[16, 128], pl.BF16], y: pl.Tensor[[128, 128], pl.BF16]):
                c2v_peer = pl.import_peer_buffer(name="c2v_slot_buffer", peer_func="split_vec")
                pl.aic_initialize_pipe(dir_mask=1, slot_size=512, c2v_consumer_buf=c2v_peer)
                x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile = pl.matmul(x_left, y_right)
                pl.tpush_to_aiv(z_tile, split=1)

            @pl.function(type=pl.FunctionType.AIV, attrs={"split": pl.SplitMode.UP_DOWN})
            def split_vec(
                self,
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                pipe_buf = pl.reserve_buffer(name="c2v_slot_buffer", size=4096, base=0x1000)
                pl.aiv_initialize_pipe(dir_mask=1, slot_size=512, c2v_consumer_buf=pipe_buf)
                z_vec: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec, pl.TileView()] = pl.tpop_from_aic(
                    split=1
                )
                scaled: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.muls(z_vec, 2.0)
                pl.tfree_to_aic(z_vec)
                updated: pl.Tensor[[16, 16], pl.FP32] = pl.store(scaled, [0, 0], out)
                return updated

        transformed = _run_default_passes(MixedGroupWrapperProgram)
        split_cube = transformed.get_function("split_cube")
        split_vec = transformed.get_function("split_vec")
        assert split_cube is not None
        assert split_vec is not None
        assert _uses_dynamic_subblock_id(split_vec) is True

        monkeypatch.setattr(
            "pypto.backend.pto_backend._compile_pto_module",
            lambda _pto_code, _module_name, _output_dir, _memory_planner=None, **_kwargs: (
                SAMPLE_GROUPED_SPLIT_PTOAS_OUTPUT
            ),
        )

        result_files = {}
        _emit_group_output(
            result_files,
            "mixed_group",
            [split_cube, split_vec],
            "unused grouped pto",
            str(tmp_path),
            skip_ptoas=False,
        )

        split_cube_wrapper = next(
            content for path, content in result_files.items() if path.endswith("split_cube.cpp")
        )
        split_vec_wrapper = next(
            content for path, content in result_files.items() if path.endswith("split_vec.cpp")
        )
        assert "static __aicore__ void split_cube" in split_cube_wrapper
        assert "static __aicore__ void split_vec" in split_vec_wrapper
        assert "__pypto_runtime_subblock_idx" not in split_cube_wrapper
        assert "TileSplitAxis::TILE_UP_DOWN>(v2, v3);" in split_cube_wrapper
        assert "TileSplitAxis::TILE_UP_DOWN>(v2, v3 PYPTO_SPLIT_RUNTIME_LANE_ARG(v4));" in split_vec_wrapper

    def test_spmd_wrapper_drops_macro_bridge_and_appends_block_args(self):
        @pl.program
        class SpmdWrapperProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def spmd_kernel(
                self,
                a: pl.Tensor[[512, 128], pl.FP32],
                out: pl.Out[pl.Tensor[[512, 128], pl.FP32]],
            ) -> pl.Tensor[[512, 128], pl.FP32]:
                block_idx = pl.tile.get_block_idx()
                _block_num = pl.tile.get_block_num()
                offset = block_idx * 128
                tile_a = pl.load(a, [offset, 0], [128, 128])
                out = pl.store(tile_a, [offset, 0], out)
                return out

        transformed = _run_default_passes(SpmdWrapperProgram)
        func = transformed.get_function("spmd_kernel")
        assert func is not None

        wrapper = _generate_kernel_wrapper(func, SAMPLE_PTOAS_OUTPUT)
        # Macro shadow / dual storage class / push_pop dance are all gone.
        assert "[[block_local]] static int32_t __pypto_spmd_block_idx" not in wrapper
        assert "static thread_local int32_t __pypto_spmd_block_idx" not in wrapper
        assert "#define get_block_idx()" not in wrapper
        assert "#define get_block_num()" not in wrapper
        assert 'push_macro("get_block_idx")' not in wrapper
        assert 'pop_macro("get_block_idx")' not in wrapper
        assert 'push_macro("get_block_num")' not in wrapper
        assert 'pop_macro("get_block_num")' not in wrapper
        # Plain locals, computed once from intrinsic.h overloads.
        assert "int32_t __pypto_spmd_block_idx = get_block_idx(args);" in wrapper
        assert "int32_t __pypto_spmd_block_num = get_block_num(args);" in wrapper
        # Inner function call APPENDS the two block args after user args.
        # SSA conversion may rename params (e.g. `a` → `a__ssa_v0`), so match
        # the call-site suffix rather than the full arg list.
        assert "__pypto_spmd_block_idx, __pypto_spmd_block_num);" in wrapper
        # And the call entry uses the inner function name.
        assert "spmd_kernel(" in wrapper

    def test_non_spmd_func_in_spmd_group_keeps_locals_but_not_call_suffix(self):
        # Sibling-only SPMD usage: func itself does not call get_block_idx /
        # get_block_num, so PTOCodegen does not append SPMD params to its
        # signature — and the wrapper must NOT append them to the inner call
        # either. But __gm_pipe_buffer sharding in _generate_arg_unpacking
        # still consumes the two locals, so they remain in the wrapper.
        func = _make_func("plain_kernel", [("a", "tensor"), ("out", "tensor")])
        wrapper = _generate_kernel_wrapper(func, SAMPLE_PTOAS_OUTPUT, group_uses_spmd=True)
        assert "int32_t __pypto_spmd_block_idx = get_block_idx(args);" in wrapper
        assert "int32_t __pypto_spmd_block_num = get_block_num(args);" in wrapper
        # Call site does not append block args.
        assert "__pypto_spmd_block_idx" not in wrapper.split("plain_kernel(", 1)[1].split(");")[0]

    def test_subblock_wrapper_reads_runtime_lane_and_appends_subblock_arg(self):
        # tile.get_subblock_idx now flows through the synthetic-param channel:
        # the wrapper reads the runtime lane id via get_sub_block_id(args) and
        # appends it as a trailing call arg — independent of (and in addition
        # to) the get_subblockid() macro bridge used for ptoas-internal pipe
        # slot offsets.
        @pl.program
        class SubblockWrapperProgram:
            @pl.function(type=pl.FunctionType.AIV, attrs={"dual_aiv_dispatch": True})
            def subblock_vec(
                self,
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                pl.tile.get_subblock_idx()
                zero_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.full([16, 16], dtype=pl.FP32, value=0.0)
                updated: pl.Tensor[[16, 16], pl.FP32] = pl.store(zero_tile, [0, 0], out)
                return updated

        func = SubblockWrapperProgram.get_function("subblock_vec")
        assert func is not None

        wrapper = _generate_kernel_wrapper(func, SAMPLE_PTOAS_OUTPUT)
        # Plain local sourced from the runtime lane accessor (no __CPU_SIM fork,
        # no [[block_local]] storage for the op's own value).
        assert "int32_t __pypto_spmd_subblock_idx = get_sub_block_id(args);" in wrapper
        # Appended as the trailing call arg.
        assert "__pypto_spmd_subblock_idx);" in wrapper
        assert "subblock_vec(" in wrapper


def test_pto_codegen_spmd_block_params_appended_with_named_ssas():
    """tile.get_block_idx/num lower to arith.index_cast of two named i32 params
    appended at the end of the func.func signature."""

    @pl.program
    class SpmdCodegenProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def spmd_func(
            self,
            a: pl.Tensor[[512, 128], pl.FP32],
            out: pl.Out[pl.Tensor[[512, 128], pl.FP32]],
        ) -> pl.Tensor[[512, 128], pl.FP32]:
            block_idx = pl.tile.get_block_idx()
            _block_num = pl.tile.get_block_num()
            offset = block_idx * 128
            tile_a = pl.load(a, [offset, 0], [128, 128])
            out = pl.store(tile_a, [offset, 0], out)
            return out

    mlir = _generate_default_mlir(SpmdCodegenProgram)
    # User-defined tensor params stay at the front under the existing
    # tensors-first convention (indices unchanged).
    assert "%arg0: !pto.ptr<f32>" in mlir
    assert "%arg1: !pto.ptr<f32>" in mlir
    # SPMD block identity params are appended at the end with named SSAs.
    assert "%__pypto_spmd_block_idx: i32" in mlir
    assert "%__pypto_spmd_block_num: i32" in mlir
    # tile.get_block_idx / num lower to arith.index_cast of those named params.
    assert "arith.index_cast %__pypto_spmd_block_idx : i32 to index" in mlir
    assert "arith.index_cast %__pypto_spmd_block_num : i32 to index" in mlir
    # The legacy pto.get_block_idx / pto.get_block_num pseudo-ops are gone.
    assert "pto.get_block_idx" not in mlir
    assert "pto.get_block_num" not in mlir
    # SPMD params come AFTER the user-defined params in textual signature order.
    signature_line = next(line for line in mlir.splitlines() if "func.func @spmd_func(" in line)
    arg0_pos = signature_line.find("%arg0")
    spmd_idx_pos = signature_line.find("%__pypto_spmd_block_idx")
    assert arg0_pos != -1 and spmd_idx_pos != -1
    assert spmd_idx_pos > arg0_pos, f"SPMD param must come after user params: {signature_line}"


def test_pto_codegen_spmd_subblock_param_appended_with_named_ssa():
    """tile.get_subblock_idx lowers to arith.index_cast of a named i32 param
    appended at the end of the func.func signature (sourced at runtime from
    intrinsic.h::get_sub_block_id(args)), NOT the ccec pto.get_subblock_idx."""

    @pl.program
    class SubblockCodegenProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def subblock_func(
            self,
            a: pl.Tensor[[32, 16], pl.FP32],
            out: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
        ) -> pl.Tensor[[32, 16], pl.FP32]:
            lane = pl.tile.get_subblock_idx()
            offset = lane * 16
            tile_a = pl.load(a, [offset, 0], [16, 16])
            out = pl.store(tile_a, [offset, 0], out)
            return out

    mlir = _generate_default_mlir(SubblockCodegenProgram)
    # The synthetic subblock param is appended with a named SSA.
    assert "%__pypto_spmd_subblock_idx: i32" in mlir
    # The op lowers to arith.index_cast of that param.
    assert "arith.index_cast %__pypto_spmd_subblock_idx : i32 to index" in mlir
    # The ccec pto.get_subblock_idx pseudo-op is gone.
    assert "pto.get_subblock_idx" not in mlir
    # The param comes AFTER the user-defined params in textual signature order.
    signature_line = next(line for line in mlir.splitlines() if "func.func @subblock_func(" in line)
    arg0_pos = signature_line.find("%arg0")
    subblock_pos = signature_line.find("%__pypto_spmd_subblock_idx")
    assert arg0_pos != -1 and subblock_pos != -1
    assert subblock_pos > arg0_pos, f"subblock param must come after user params: {signature_line}"


def test_uses_dynamic_subblock_id_detects_op_nested_in_expression():
    """Detection must fire when tile.get_subblock_idx is nested inside a larger
    expression, not only as a direct assignment. The wrapper's call-arg
    forwarding is driven by this helper and must stay in lockstep with the C++
    MemRefCollectorVisitor that appends the signature param; a flat
    direct-assignment-only check would desync the two and corrupt the call."""

    @pl.program
    class NestedSubblockProgram:
        @pl.function(type=pl.FunctionType.AIV, attrs={"dual_aiv_dispatch": True})
        def vec(
            self,
            a: pl.Tensor[[32, 16], pl.FP32],
            out: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
        ) -> pl.Tensor[[32, 16], pl.FP32]:
            off: pl.Scalar[pl.INDEX] = pl.tile.get_subblock_idx() * 16
            t: pl.Tile[[16, 16], pl.FP32] = pl.load(a, [off, 0], [16, 16])
            updated: pl.Tensor[[32, 16], pl.FP32] = pl.store(t, [0, 0], out)
            return updated

    func = NestedSubblockProgram.get_function("vec")
    assert func is not None
    # ``off = get_subblock_idx() * 16`` keeps the call nested in a BinaryExpr;
    # the recursive visitor must still detect it.
    assert _uses_dynamic_subblock_id(func) is True


_SPMD_BLOCK_ROWS = 128
_ROWS = pl.dynamic("ROWS")


@pl.program
class _SpmdDynRowsProgram:
    """pl.dynamic row dim with pl.spmd orchestration calling InCore (get_block_idx slice)."""

    @pl.function(type=pl.FunctionType.InCore)
    def spmd_kernel(
        self,
        x: pl.Tensor[[_ROWS, _SPMD_BLOCK_ROWS], pl.FP32],
        out: pl.Out[pl.Tensor[[_ROWS, _SPMD_BLOCK_ROWS], pl.FP32]],
    ) -> pl.Tensor[[_ROWS, _SPMD_BLOCK_ROWS], pl.FP32]:
        bi = pl.tile.get_block_idx()
        off = bi * _SPMD_BLOCK_ROWS
        return pl.store(
            pl.load(x, [off, 0], [_SPMD_BLOCK_ROWS, _SPMD_BLOCK_ROWS]),
            [off, 0],
            out,
        )

    @pl.function(type=pl.FunctionType.Orchestration)
    def orch(
        self,
        x: pl.Tensor[[_ROWS, _SPMD_BLOCK_ROWS], pl.FP32],
        out: pl.Out[pl.Tensor[[_ROWS, _SPMD_BLOCK_ROWS], pl.FP32]],
    ) -> pl.Tensor[[_ROWS, _SPMD_BLOCK_ROWS], pl.FP32]:
        with pl.spmd(4):
            out = self.spmd_kernel(x, out)
        return out


def test_pto_codegen_spmd_pl_dynamic_rows_unpack():
    """pl.spmd + pl.dynamic rows: pass-pipeline kernel must unpack ROWS from shapes[0]."""
    spmd_func = _run_default_passes(_SpmdDynRowsProgram).get_function("spmd_kernel")
    assert spmd_func is not None

    code, names = _generate_arg_unpacking(spmd_func)
    # After default passes, tensor params are SSA-renamed (e.g. x -> x__ssa_v0).
    assert "int64_t ROWS = static_cast<int64_t>(x__ssa_v0_tensor->shapes[0]);" in code, (
        f"expected ROWS from x__ssa_v0 shapes[0], got:\n{code}"
    )
    assert names == ["x__ssa_v0", "out__ssa_v0", "ROWS"]


class TestGenerateSkipPtoas:
    """Tests for generate() with skip_ptoas=True."""

    def test_returns_pto_files(self, tmp_path):
        """When skip_ptoas=True, result keys for InCore functions end with .pto, not .cpp."""

        @pl.program
        class SkipPtoasProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def skip_test(
                self, a: pl.Tensor[[32, 32], pl.FP32], b: pl.Out[pl.Tensor[[32, 32], pl.FP32]]
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                tile = pl.load(a, offsets=[0, 0], shapes=[32, 32])
                out = pl.store(tile, offsets=[0, 0], output_tensor=b)
                return out

        transformed_program = _run_default_passes(SkipPtoasProgram)

        result = generate(transformed_program, str(tmp_path), skip_ptoas=True)

        kernel_keys = [k for k in result if k.startswith("kernels/")]
        assert len(kernel_keys) > 0, "Expected at least one kernel file"
        for key in kernel_keys:
            assert key.endswith(".pto"), f"Expected .pto extension, got: {key}"
            assert not key.endswith(".cpp"), f"Unexpected .cpp extension: {key}"


def test_compile_writes_orchestration_on_partial_codegen_failure(tmp_path, monkeypatch):
    """compile() should preserve generated files when some InCore functions fail.

    The failure is injected at the per-kernel emit seam rather than provoked by a
    real kernel body: every DSL-reachable tile op lowers, so no source-level
    kernel reliably fails codegen. Injecting here still exercises the real
    per-function error collection, the error report, and the PartialCodegenError
    path that writes the kernels which did succeed.
    """

    @pl.program
    class PartialFailureProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def good_kernel(
            self,
            a: pl.Tensor[[16, 16], pl.FP32],
            output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            tile = pl.load(a, offsets=[0, 0], shapes=[16, 16])
            out = pl.store(tile, offsets=[0, 0], output_tensor=output)
            return out

        @pl.function(type=pl.FunctionType.InCore)
        def bad_kernel(
            self,
            a: pl.Tensor[[16, 16], pl.FP32],
            output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            tile = pl.load(a, offsets=[0, 0], shapes=[16, 16])
            out = pl.store(tile, offsets=[0, 0], output_tensor=output)
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def orch(
            self, a: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            out = self.good_kernel(a, out)
            return out

    real_emit = pto_backend._emit_single_function_output

    def emit_or_fail(result_files, func, *args, **kwargs):
        if func.name == "bad_kernel":
            raise RuntimeError("bad_kernel: injected codegen failure")
        return real_emit(result_files, func, *args, **kwargs)

    monkeypatch.setattr(pto_backend, "_emit_single_function_output", emit_or_fail)

    output_dir = tmp_path / "partial_codegen"
    with pytest.raises(RuntimeError, match="bad_kernel"):
        ir.compile(
            PartialFailureProgram,
            output_dir=str(output_dir),
            strategy=OptimizationStrategy.Default,
            dump_passes=False,
            backend_type=BackendType.Ascend910,
            skip_ptoas=True,
        )

    assert (output_dir / "orchestration" / "orch.cpp").exists()
    assert (output_dir / "kernels" / "aiv" / "good_kernel.pto").exists()


class TestFormatErrorReport:
    """Tests for codegen error summary formatting."""

    def test_summary_lists_function_name_first(self, tmp_path):
        report = _format_error_report(
            [
                ("vector_func", RuntimeError("vector_func invalid tile shape\n\nC++ Traceback:\n...")),
                ("cube_func", ValueError("cube_func unsupported memory space")),
            ],
            str(tmp_path),
        )

        assert "2 function(s) failed to compile:" in report
        assert "  Function" in report
        assert "| Error" in report
        assert "  vector_func" in report
        assert "  cube_func" in report
        assert "| vector_func" not in report
        assert "| cube_func" not in report
        assert "invalid tile shape | vector_func" not in report
        assert "unsupported memory space | cube_func" not in report
        assert "| invalid tile shape" in report
        assert "| unsupported memory space" in report

    def test_summary_does_not_group_same_error(self, tmp_path):
        report = _format_error_report(
            [
                ("func_a", RuntimeError("func_a same failure")),
                ("func_b", RuntimeError("func_b same failure")),
            ],
            str(tmp_path),
        )

        assert report.count("| same failure") == 2
        assert "  func_a" in report
        assert "  func_b" in report

    def test_summary_prefers_real_ptoas_error_line(self, tmp_path):
        summary = _get_error_summary(
            RuntimeError(
                """ptoas compilation failed: module attributes {pto.target_arch = "a5"} {
  func.func @main() {
    return
  }
}
"""
                + 'loc("build_output/qwen3_decode_layer_incore_2.pto":23:50): error: '
                + "'pto.reserve_buffer' op expects 'base' to be resolved "
                + "before address materialization\n"
                + "Error: Pass execution failed."
            ),
            "qwen3_decode_layer_incore_2",
        )

        assert "module attributes" not in summary
        assert "qwen3_decode_layer_incore_2.pto" in summary
        assert "'pto.reserve_buffer' op expects 'base'" in summary

        report = _format_error_report(
            [("qwen3_decode_layer_incore_2", RuntimeError(summary))],
            str(tmp_path),
        )
        assert "module attributes" not in report


def test_pto_codegen_for_loop_tensor_iter_arg():
    """Test that tensor-typed iter_args are excluded from PTO scf.for iter_args/yield.

    In PTO, tensor views are reference types. Only scalar types need iter_args/yield
    for loop-carried value semantics. Tensor iter_args are mapped directly to their
    init values (the output tensor view), and the generated scf.for should not contain
    iter_args or scf.yield for tensor types.
    """

    @pl.program
    class ForTensorIterArgProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def loop_store(
            self,
            a: pl.Tensor[[128, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[128, 64], pl.FP32]],
        ) -> pl.Tensor[[128, 64], pl.FP32]:
            for i, (out_iter,) in pl.range(2, init_values=(output,)):
                offset_i: pl.Scalar[pl.INDEX] = i * 64
                tile: pl.Tile[[64, 64], pl.FP32] = pl.load(a, [offset_i, 0], [64, 64])
                updated: pl.Tensor[[128, 64], pl.FP32] = pl.store(tile, [offset_i, 0], out_iter)
                result = pl.yield_(updated)
            return result

    lines = _get_mlir_lines(_generate_default_mlir(ForTensorIterArgProgram))

    # The output tensor parameter (%arg1) must have a make_tensor_view
    output_view_line = _single_line(lines, "pto.make_tensor_view %arg1")
    output_view_name = output_view_line.split("=")[0].strip()

    # scf.for should NOT have iter_args (tensor is non-scalar, excluded)
    for_line = _single_line(lines, "scf.for")
    assert "iter_args(" not in for_line, f"scf.for should not have iter_args for tensor types: {for_line}"

    # No scf.yield should be present (tensor yields are excluded)
    yield_lines = _find_lines(lines, "scf.yield")
    assert len(yield_lines) == 0, f"No scf.yield expected for tensor-only iter_args: {yield_lines}"

    # pto.partition_view must use the output tensor view directly (mapped from iter_arg)
    partition_lines = _find_lines(lines, "pto.partition_view")
    assert len(partition_lines) >= 2, "Expected at least 2 partition_view ops (load + store)"
    store_partitions = [line for line in partition_lines if f"pto.partition_view {output_view_name}," in line]
    assert len(store_partitions) >= 1, (
        f"Expected partition_view on output tensor view {output_view_name} for store path"
    )

    # pto.tstore must still be present
    _single_line(lines, "pto.tstore", startswith=True)


def test_pto_codegen_for_loop_tile_iter_arg_no_ddr_alloc():
    """Test that tile-typed iter_args are excluded from PTO scf.for iter_args/yield.

    In PTO, tile buffers are mutable references written in-place via outs().
    Only scalar types need iter_args/yield for loop-carried value semantics.
    Tile-typed iter_args should be mapped directly to their init values, and
    the generated scf.for should not contain iter_args or scf.yield for tiles.
    """

    @pl.program
    class TileIterArgProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def accumulate(
            self,
            data: pl.Tensor[[16, 512], pl.FP32],
            out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
        ) -> pl.Tensor[[16, 1], pl.FP32]:
            acc_tile: pl.Tile[[16, 1], pl.FP32] = pl.tile.create(
                [16, 1], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
            )
            init_tile: pl.Tile[[16, 1], pl.FP32] = pl.tile.muls(acc_tile, 0.0)
            for i, (acc_iter,) in pl.range(2, init_values=(init_tile,)):
                offset: pl.Scalar[pl.INDEX] = i * 256
                chunk: pl.Tile[[16, 256], pl.FP32] = pl.load(data, [0, offset], [16, 256])
                tmp: pl.Tile[[16, 256], pl.FP32] = pl.tile.create(
                    [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                partial: pl.Tile[[16, 1], pl.FP32] = pl.tile.row_sum(chunk, tmp)
                updated: pl.Tile[[16, 1], pl.FP32] = pl.tile.add(acc_iter, partial)
                result = pl.yield_(updated)
            final: pl.Tensor[[16, 1], pl.FP32] = pl.store(result, [0, 0], out)
            return final

    mlir_code = _generate_default_mlir(TileIterArgProgram)
    lines = _get_mlir_lines(mlir_code)

    # All alloc_tile must be loc=vec (no spurious loc=gm allocation)
    alloc_lines = _get_alloc_tile_lines(mlir_code)
    assert len(alloc_lines) > 0, "Expected at least one pto.alloc_tile"
    for alloc_line in alloc_lines:
        assert "loc=vec" in alloc_line, f"Expected loc=vec in alloc_tile, got: {alloc_line}"
        assert "loc=gm" not in alloc_line, f"Unexpected loc=gm in alloc_tile: {alloc_line}"

    # scf.for should NOT have iter_args (all iter_args are tile type)
    for_line = _single_line(lines, "scf.for")
    assert "iter_args(" not in for_line, f"scf.for should not have iter_args for tile types: {for_line}"

    # No scf.yield should be present (tile yields are excluded)
    yield_lines = _find_lines(lines, "scf.yield")
    assert len(yield_lines) == 0, f"No scf.yield expected for tile-only iter_args: {yield_lines}"

    # pto.tadd (the accumulation op) must have loc=vec for all tile_buf operands
    tadd_line = _single_line(lines, "pto.tadd")
    assert "loc=gm" not in tadd_line, f"pto.tadd should not have loc=gm operands: {tadd_line}"
    assert tadd_line.count("loc=vec") >= 2, (
        f"pto.tadd should have at least 2 loc=vec annotations: {tadd_line}"
    )


def test_pto_codegen_repairs_row_sum_add_layout_mismatch():
    """`row_sum -> add` should lower through row-major reshape repair."""

    @pl.program
    class LayoutRepairProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def repro(
            self,
            data: pl.Tensor[[16, 256], pl.FP32],
            out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
        ) -> pl.Tensor[[16, 1], pl.FP32]:
            acc_tile: pl.Tile[[16, 1], pl.FP32] = pl.tile.create(
                [16, 1], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
            )
            init_tile: pl.Tile[[16, 1], pl.FP32] = pl.tile.muls(acc_tile, 0.0)
            chunk: pl.Tile[[16, 256], pl.FP32] = pl.load(data, [0, 0], [16, 256])
            tmp: pl.Tile[[16, 256], pl.FP32] = pl.tile.create(
                [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
            )
            partial: pl.Tile[[16, 1], pl.FP32] = pl.tile.row_sum(chunk, tmp)
            updated: pl.Tile[[16, 1], pl.FP32] = pl.tile.add(init_tile, partial)
            final: pl.Tensor[[16, 1], pl.FP32] = pl.store(updated, [0, 0], out)
            return final

    mlir_code = _generate_default_mlir(LayoutRepairProgram)
    lines = _get_mlir_lines(mlir_code)

    # With per-var alloc model, tile.reshape becomes a no-op: each variable
    # gets its own alloc_tile with the correct shape/layout and shared addr.
    # The reshape operations are expressed at the declaration level, not as
    # runtime pto.treshape instructions.
    alloc_lines = _get_alloc_tile_lines(mlir_code)
    row_vec_allocs = [line for line in alloc_lines if "rows=1, cols=16" in line]
    col_vec_allocs = [line for line in alloc_lines if "rows=16, cols=1" in line]
    assert len(row_vec_allocs) >= 1, (
        f"Expected at least one row-vector alloc_tile (rows=1, cols=16), got: {alloc_lines}"
    )
    assert len(col_vec_allocs) >= 1, (
        f"Expected at least one col-vector alloc_tile (rows=16, cols=1), got: {alloc_lines}"
    )

    tadd_line = _single_line(lines, "pto.tadd")
    assert tadd_line.count("blayout=row_major") >= 3, (
        f"Expected row-major operands/results after repair, got: {tadd_line}"
    )
    assert "rows=1, cols=16" in tadd_line, f"Expected repaired row-vector add, got: {tadd_line}"


def test_pto_codegen_keeps_loop_carried_tile_distinct_from_reshape_result():
    """Loop-carried tile and reshape result must not collapse to one SSA mapping."""

    @pl.program
    class LoopReshapeRepairProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def repro(
            self,
            data: pl.Tensor[[16, 512], pl.FP32],
            out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
        ) -> pl.Tensor[[16, 1], pl.FP32]:
            acc_tile: pl.Tile[[16, 1], pl.FP32] = pl.tile.create(
                [16, 1], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
            )
            acc_row_major_seed: pl.Tile[[1, 16], pl.FP32] = pl.tile.reshape(acc_tile, [1, 16])
            zero_row_major: pl.Tile[[1, 16], pl.FP32] = pl.tile.muls(acc_row_major_seed, 0.0)
            init_tile: pl.Tile[[16, 1], pl.FP32] = pl.tile.reshape(zero_row_major, [16, 1])
            for i, (acc_iter,) in pl.range(2, init_values=(init_tile,)):
                offset: pl.Scalar[pl.INDEX] = i * 256
                chunk: pl.Tile[[16, 256], pl.FP32] = pl.load(data, [0, offset], [16, 256])
                tmp: pl.Tile[[16, 256], pl.FP32] = pl.tile.create(
                    [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                partial: pl.Tile[[16, 1], pl.FP32] = pl.tile.row_sum(chunk, tmp)
                acc_row_major: pl.Tile[[1, 16], pl.FP32] = pl.tile.reshape(acc_iter, [1, 16])
                partial_row_major: pl.Tile[[1, 16], pl.FP32] = pl.tile.reshape(partial, [1, 16])
                updated_row_major: pl.Tile[[1, 16], pl.FP32] = pl.tile.add(acc_row_major, partial_row_major)
                updated: pl.Tile[[16, 1], pl.FP32] = pl.tile.reshape(updated_row_major, [16, 1])
                result = pl.yield_(updated)
            final: pl.Tensor[[16, 1], pl.FP32] = pl.store(result, [0, 0], out)
            return final

    mlir_code = _generate_default_mlir(LoopReshapeRepairProgram)
    lines = _get_mlir_lines(mlir_code)

    # With per-var alloc model, tile.reshape becomes a no-op: each variable
    # (including reshape results) gets its own alloc_tile at the shared addr.
    # Verify the structural properties instead of pto.treshape presence.
    alloc_lines = _get_alloc_tile_lines(mlir_code)

    # Both row-vector (1x16) and col-vector (16x1) allocs should exist
    row_vec_allocs = [line for line in alloc_lines if "rows=1, cols=16" in line]
    col_vec_allocs = [line for line in alloc_lines if "rows=16, cols=1" in line]
    assert len(row_vec_allocs) >= 1, (
        f"Expected at least one row-vector alloc (rows=1, cols=16), got: {alloc_lines}"
    )
    assert len(col_vec_allocs) >= 1, (
        f"Expected at least one col-vector alloc (rows=16, cols=1), got: {alloc_lines}"
    )

    tadd_line = _single_line(lines, "pto.tadd ", startswith=True)

    # The tadd should operate on row-major operands (from per-var alloc declarations)
    assert "blayout=row_major" in tadd_line, (
        f"Expected row-major operands in tadd after reshape-via-alloc, got: {tadd_line}"
    )
    assert "rows=1, cols=16" in tadd_line, f"Expected row-vector operands in tadd, got: {tadd_line}"


def test_pto_codegen_reshaped_row_slice_under_if_keeps_its_row_offset():
    """A reshape of a row slice under an ``if`` is addressed at the slice's row, not the parent's base.

    Simplify substitutes constants only at function-body top level, so inside each
    ``if`` the page offset stays a scalar Var (``r0 = 32``) and the view MemRef offset
    stays symbolic (``r0 * 4``). ``tile.reshape`` emits no op: the ``pto.tmul`` reads the
    reshape's own ``alloc_tile``, so that tile's ``addr`` is the only thing placing page 1
    at row 32. Dropping the symbolic offset aliased it onto the parent base, so page 1
    silently read page 0's rows.
    """

    @pl.program
    class PagedColumnSlice:
        @pl.function(type=pl.FunctionType.InCore)
        def paged(
            self,
            x: pl.Tensor[[64, 64], pl.FP32],
            n: pl.Tensor[[1], pl.INT32],
            scale: pl.Tensor[[2, 32], pl.FP32],
            output: pl.Out[pl.Tensor[[2, 32], pl.FP32]],
        ) -> pl.Tensor[[2, 32], pl.FP32]:
            limit = pl.cast(pl.read(n, [0]), pl.INDEX)
            col = pl.row_sum(x)
            for page in pl.unroll(2):
                if page < limit:
                    r0 = page * 32
                    part = pl.reshape(col[r0 : r0 + 32, :], [1, 32])
                    output[page : page + 1, 0:32] = pl.mul(part, scale[page : page + 1, 0:32])
            return output

    mlir_code = _generate_default_mlir(PagedColumnSlice)
    alloc_addr = {}
    for line in _get_alloc_tile_lines(mlir_code):
        match = re.match(r"(%\w+) = pto\.alloc_tile addr = (%\w+)", line)
        assert match, f"Expected an addressed alloc_tile, got: {line}"
        alloc_addr[match.group(1)] = match.group(2)

    col_allocs = [line for line in _get_alloc_tile_lines(mlir_code) if "rows=64, cols=1," in line]
    assert len(col_allocs) == 1, f"Expected one row_sum column alloc_tile, got: {col_allocs}"
    col_addr = alloc_addr[col_allocs[0].split(" = ", 1)[0]]
    tmul_lines = _find_lines(_get_mlir_lines(mlir_code), "pto.tmul ", startswith=True)
    assert len(tmul_lines) == 2, f"Expected one pto.tmul per page, got: {tmul_lines}"
    page_addrs = []
    for line in tmul_lines:
        reshaped = re.match(r"pto\.tmul ins\((%\w+),", line)
        assert reshaped, f"Expected pto.tmul to read the reshaped slice first, got: {line}"
        page_addrs.append(alloc_addr[reshaped.group(1)])

    assert page_addrs[1] != col_addr, (
        f"Page 1's reshaped slice is addressed at the parent base {col_addr}; it must be offset by 32 rows"
    )
    assert page_addrs[0] != page_addrs[1], f"Both pages read the same address {page_addrs[0]}"


def test_pto_codegen_reshaped_row_slice_in_spmd_body_gets_constant_row_address():
    """A reshaped row slice at a constant row inside ``pl.spmd`` compiles at that row's address.

    Simplify does not substitute ``r0 = page * 32`` inside the ``pl.spmd`` body, so the
    view offset is ``r0 * 4`` when addresses are assigned. After outlining, the final
    Simplify substitutes ``r0`` into the statements and deletes its binding. A symbolic
    address left naming ``r0`` fails codegen ("cannot materialize symbol"), and one
    collapsed to the base makes page 1 read page 0's rows; the address must be folded
    to ``base + 32 * 4``.
    """

    @pl.program
    class SpmdColumnSlice:
        @pl.function(type=pl.FunctionType.Orchestration, level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def paged(
            self,
            x: pl.Tensor[[128, 64], pl.FP32],
            scale: pl.Tensor[[4, 32], pl.FP32],
            output: pl.Out[pl.Tensor[[4, 32], pl.FP32]],
        ) -> pl.Tensor[[4, 32], pl.FP32]:
            for blk in pl.spmd(2, name_hint="paged_spmd"):
                col = pl.row_sum(pl.slice(x, [64, 64], [blk * 64, 0]))
                for page in pl.unroll(2):
                    r0 = page * 32
                    dst = blk * 2 + page
                    part = pl.reshape(col[r0 : r0 + 32, :], [1, 32])
                    output[dst : dst + 1, 0:32] = pl.mul(part, scale[dst : dst + 1, 0:32])
            return output

    lowered = _run_default_passes(SpmdColumnSlice)
    kernels = [func for func in lowered.functions.values() if ir.is_incore_type(func.func_type)]
    assert len(kernels) == 1, f"Expected one outlined kernel, got: {[func.name for func in kernels]}"
    kernel = kernels[0]

    reshape_addrs: list[int] = []
    root_addr: list[int] = []

    class _Collector(ir.IRVisitor):
        def visit_assign_stmt(self, stmt):  # type: ignore[override]
            memref = stmt.var.type.memref if isinstance(stmt.var.type, ir.TileType) else None
            if memref is not None and isinstance(stmt.value, ir.Call):
                address = memref.byte_offset_
                if stmt.value.op.name == ir.get_op("tile.reshape").name:
                    assert isinstance(address, ir.ConstInt), f"Symbolic reshape address: {address}"
                    reshape_addrs.append(address.value)
                elif stmt.value.op.name == ir.get_op("tile.row_sum").name:
                    assert isinstance(address, ir.ConstInt)
                    root_addr.append(address.value)
            super().visit_assign_stmt(stmt)

    _Collector().visit_stmt(kernel.body)
    assert len(root_addr) == 1, f"Expected one row_sum column, got {root_addr}"
    assert reshape_addrs == [root_addr[0], root_addr[0] + 32 * 4]

    mlir_code = _generate_mlir(ir.Program([kernel], kernel.name, lowered.span))
    assert "pto.tmul" in mlir_code


def test_pto_codegen_if_stmt_only_returns_scalars_for_tile_phi():
    """IfStmt should materialize tile phi values via branch-local copies, not scf.if results."""

    @pl.program
    class IfTilePhiProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def repro(
            self,
            flag: pl.Scalar[pl.INDEX],
            out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
        ) -> pl.Tensor[[16, 1], pl.FP32]:
            seed: pl.Tile[[16, 1], pl.FP32] = pl.tile.create(
                [16, 1], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
            )
            partial: pl.Tile[[16, 1], pl.FP32] = pl.tile.muls(seed, 0.0)
            updated: pl.Tile[[16, 1], pl.FP32] = pl.tile.muls(seed, 2.0)
            if flag == 0:
                result = partial
            else:
                result = updated
            final: pl.Tensor[[16, 1], pl.FP32] = pl.store(result, [0, 0], out)
            return final

    mlir_code = _generate_default_mlir(IfTilePhiProgram)
    lines = _get_mlir_lines(mlir_code)

    if_line = _single_line(lines, "scf.if")
    assert "tile_buf" not in if_line, f"IfStmt should not return tile_buf values: {if_line}"
    assert "-> (" not in if_line, f"IfStmt should not expose non-scalar results: {if_line}"

    tmov_lines = _find_lines(lines, "pto.tmov")
    assert any("rows=16, cols=1" in line for line in tmov_lines), (
        f"Expected branch-local tile materialization for the tile phi, got: {tmov_lines}"
    )

    phi_tmov_line = next(
        (line for line in tmov_lines if "rows=16, cols=1" in line),
        None,
    )
    assert phi_tmov_line is not None, f"Expected a tile-phi tmov, got: {tmov_lines}"

    match = re.search(r"outs\((%[\w\d_]+) :", phi_tmov_line)
    assert match is not None, f"Expected tmov outs target in line: {phi_tmov_line}"
    phi_target = match.group(1)
    phi_alloc_line = _single_line(lines, f"{phi_target} = pto.alloc_tile", startswith=True)
    assert "addr =" in phi_alloc_line, f"Expected IfStmt tile phi alloc to carry addr: {phi_alloc_line}"


def test_pto_codegen_if_stmt_tile_phi_preserves_dynamic_valid_shape():
    """IfStmt tile phi alloc should preserve dynamic valid_shape operands."""

    @pl.program
    class IfDynamicTilePhiProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def repro(
            self,
            flag: pl.Scalar[pl.INDEX],
            input: pl.Tensor[[1, 120], pl.FP32],
            ctx_len: pl.Scalar[pl.INDEX],
            out: pl.Out[pl.Tensor[[1, 120], pl.FP32]],
        ) -> pl.Tensor[[1, 120], pl.FP32]:
            valid_len: pl.Scalar[pl.INDEX] = ctx_len + 0
            seed: pl.Tile[[1, 120], pl.FP32] = pl.tile.load(
                input,
                [0, 0],
                [1, 120],
                [1, valid_len],
                target_memory=pl.MemorySpace.Vec,
            )
            updated: pl.Tile[[1, 120], pl.FP32] = pl.tile.muls(seed, 1.0)
            if flag == 0:
                result = seed
            else:
                result = updated
            final: pl.Tensor[[1, 120], pl.FP32] = pl.tile.store(result, [0, 0], out)
            return final

    mlir_code = _generate_default_mlir(IfDynamicTilePhiProgram)
    lines = _get_mlir_lines(mlir_code)
    phi_tmov_line = next(line for line in _find_lines(lines, "pto.tmov") if "rows=1, cols=120" in line)
    match = re.search(r"outs\((%[\w\d_]+) :", phi_tmov_line)
    assert match is not None, f"Expected tmov outs target in line: {phi_tmov_line}"
    phi_target = match.group(1)
    phi_alloc_line = _single_line(lines, f"{phi_target} = pto.alloc_tile", startswith=True)
    assert "valid_col = %" in phi_alloc_line, (
        f"Expected IfStmt tile phi alloc to carry dynamic valid_col, got: {phi_alloc_line}"
    )
    assert "v_col=?" in phi_alloc_line, f"Expected dynamic v_col in tile phi alloc, got: {phi_alloc_line}"


def test_pto_codegen_if_stmt_scalar_result_preserves_integer_dtype():
    """IfStmt scalar results should use their real scalar dtype in scf.if results."""

    @pl.program
    class IfScalarIntProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def repro(
            self,
            flag: pl.Scalar[pl.INDEX],
            value: pl.Scalar[pl.INT32],
            delta_one: pl.Scalar[pl.INT32],
            delta_two: pl.Scalar[pl.INT32],
            out: pl.Out[pl.Tensor[[1], pl.INT32]],
        ) -> pl.Tensor[[1], pl.INT32]:
            if flag == 0:
                result = value + delta_one
            else:
                result = value + delta_two
            combined: pl.Scalar[pl.INT32] = result + value
            final: pl.Tensor[[1], pl.INT32] = pl.tensor.write(out, [0], combined)
            return final

    lines = _get_mlir_lines(_generate_default_mlir(IfScalarIntProgram))
    if_line = _single_line(lines, "scf.if")
    assert "-> (i32)" in if_line, f"Expected INT32 if-result type, got: {if_line}"
    assert "-> (index)" not in if_line, f"Did not expect index-typed if-result: {if_line}"


def test_pto_codegen_interleaved_loop_carries():
    """A tensor between two i32 carries keeps its storage without taking an SCF result slot."""

    @pl.program
    class NestedLoops:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            data: pld.DistributedTensor[[16, 16], pl.INT32],
            left: pl.Scalar[pl.INT32],
            right: pl.Scalar[pl.INT32],
            data_ctx: pld.CommCtx,
        ):
            for _i, (x, window, y) in pl.range(2, init_values=(left, data, right)):
                for a, carried, b in pl.while_(init_values=(x, window, y)):
                    pl.cond(a < b)
                    first, alias, second = pl.yield_(b, carried, a)
                result, view, _other = pl.yield_(first, alias, second)
            pld.system.wait(view, offsets=[0, 0], expected=result, cmp=pld.WaitCmp.Eq)

    # Emit directly so a pass cannot fold away the loop or its middle carry.
    lines = _get_mlir_lines(PTOCodegen().generate(NestedLoops, emit_source_loc=False))
    outer = _single_line(lines, "scf.for")
    inner = _single_line(lines, "scf.while")
    assert "-> (i32, i32)" in outer and "-> (i32, i32)" in inner
    # Same-typed values can swap undetected by the type checker. Only the inner
    # backedge reverses the pair, using the after-region arguments.
    a, b = re.findall(r"%\w+", _single_line(lines, "^bb0("))
    yields = _find_lines(lines, "scf.yield")
    assert yields == [f"scf.yield {b}, {a} : i32, i32", f"scf.yield {inner.split(' = ')[0]} : i32, i32"]
    data_view = _single_line(lines, "pto.make_tensor_view %arg0").split(" = ")[0]
    _single_line(lines, f"pto.partition_view {data_view},")
    assert f", {outer.split(',')[0]} :" in _single_line(lines, "pto.comm.twait")


def test_pto_codegen_mixed_scalar_and_tile_iter_args():
    """Test that mixed iter_args (tile + scalar) emit only scalar iter_args in PTO.

    In PTO, only scalar types need iter_args/yield for loop-carried value
    semantics. When a for loop has both tile and scalar iter_args, the generated
    scf.for should contain iter_args/yield only for the scalar entries, while
    tile iter_args are mapped directly to their init values.
    """

    @pl.program
    class MixedIterArgProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def mixed(
            self,
            data: pl.Tensor[[16, 512], pl.FP32],
            out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
        ) -> pl.Tensor[[16, 1], pl.FP32]:
            acc_tile: pl.Tile[[16, 1], pl.FP32] = pl.tile.create(
                [16, 1], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
            )
            init_tile: pl.Tile[[16, 1], pl.FP32] = pl.tile.muls(acc_tile, 0.0)
            init_offset: pl.Scalar[pl.INDEX] = 0
            for i, (acc_iter, offset) in pl.range(2, init_values=(init_tile, init_offset)):
                chunk: pl.Tile[[16, 256], pl.FP32] = pl.load(data, [0, offset], [16, 256])
                tmp: pl.Tile[[16, 256], pl.FP32] = pl.tile.create(
                    [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                partial: pl.Tile[[16, 1], pl.FP32] = pl.tile.row_sum(chunk, tmp)
                updated: pl.Tile[[16, 1], pl.FP32] = pl.tile.add(acc_iter, partial)
                new_offset: pl.Scalar[pl.INDEX] = offset + 256
                result_tile, result_offset = pl.yield_(updated, new_offset)
            final: pl.Tensor[[16, 1], pl.FP32] = pl.store(result_tile, [0, 0], out)
            return final

    lines = _get_mlir_lines(_generate_default_mlir(MixedIterArgProgram))

    # scf.for should have iter_args for the scalar type only
    for_line = _single_line(lines, "scf.for")
    assert "iter_args(" in for_line, f"Expected scalar iter_args: {for_line}"

    # iter_args type should be index (scalar), not tile_buf
    assert "tile_buf" not in for_line, f"tile_buf should not appear in iter_args: {for_line}"
    assert "index" in for_line, f"Expected index type in iter_args: {for_line}"

    # scf.yield should have index type only, not tile_buf
    yield_line = _single_line(lines, "scf.yield")
    assert "tile_buf" not in yield_line, f"tile_buf should not appear in scf.yield: {yield_line}"
    assert "index" in yield_line, f"Expected index type in scf.yield: {yield_line}"


def test_pto_codegen_slice_fillpad_partial_dynamic_valid_shape():
    """Slice with partially dynamic valid_shape feeding fillpad: tile.slice
    lowers to a single pto.subview carrying the valid clause, then fillpad
    reads the dynamic-valid subview directly. No materializing data-movement
    op is emitted between the two.
    """

    @pl.program
    class SliceFillpadProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            scores_in: pl.Tensor[[16, 64], pl.FP32],
            valid_len: pl.Scalar[pl.INDEX],
            out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
        ) -> pl.Tensor[[16, 64], pl.FP32]:
            scores: pl.Tile[[16, 64], pl.FP32] = pl.load(scores_in, [0, 0], [16, 64])
            sliced: pl.Tile[[16, 64], pl.FP32] = pl.tile.slice(
                scores, [16, 64], [0, 0], valid_shape=[16, valid_len]
            )
            padded: pl.Tile[[16, 64], pl.FP32] = pl.fillpad(sliced, pad_value=pl.PadValue.min)
            return pl.store(padded, [0, 0], out)

    mlir_code = _generate_default_mlir(SliceFillpadProgram)

    # tile.slice lowers to a pto.subview view; no scratch slice_buf alloc and
    # no textract data-movement op should appear.
    assert "= pto.alloc_tile" not in "\n".join(
        line for line in mlir_code.splitlines() if "slice_buf" in line
    ), f"Unexpected slice_buf alloc_tile — pto.subview is a view, no extra buffer needed.\n{mlir_code}"
    assert "pto.textract" not in mlir_code, f"tile.slice no longer emits pto.textract, got:\n{mlir_code}"

    # Single pto.subview carrying the dynamic valid_shape in its `valid [...]`
    # clause — no follow-up pto.tmov or pto.set_validshape (issue #1622 fix).
    subview_lines = [line.strip() for line in mlir_code.splitlines() if "pto.subview" in line]
    assert len(subview_lines) == 1, f"Expected one pto.subview for slice, got: {subview_lines}"
    assert "valid [" in subview_lines[0], (
        f"Dynamic valid_shape must feed pto.subview's `valid [...]` clause: {subview_lines[0]}"
    )
    tmov_lines = [line.strip() for line in mlir_code.splitlines() if "pto.tmov" in line]
    assert len(tmov_lines) == 0, f"tile.slice must not emit pto.tmov (pure view), got: {tmov_lines}"
    set_validshape_lines = [line.strip() for line in mlir_code.splitlines() if "pto.set_validshape" in line]
    assert len(set_validshape_lines) == 0, (
        f"tile.slice must not emit pto.set_validshape (valid encoded in subview), got: {set_validshape_lines}"
    )

    # All tile_buf types use the always-dynamic `v_row=?, v_col=?` form.
    fillpad_lines = [line.strip() for line in mlir_code.splitlines() if "pto.tfillpad" in line]
    assert len(fillpad_lines) == 1, f"Expected one tfillpad, got: {fillpad_lines}"
    assert "v_row=?" in fillpad_lines[0], f"fillpad input should have v_row=?: {fillpad_lines[0]}"
    assert "v_col=?" in fillpad_lines[0], f"fillpad input should have v_col=?: {fillpad_lines[0]}"


def test_pto_codegen_slice_full_window_dynamic_valid_shape_uses_subview_valid():
    """Full-window slice with runtime valid rows lowers to a single pto.subview
    whose `valid [...]` clause carries the dynamic valid_shape.

    tile.slice is a pure view: the explicit valid_shape is encoded into
    pto.subview's `valid [%vr, %vc]` operands instead of a materializing
    pto.tmov + pto.set_validshape pair. The earlier materializing path wrote
    into the slice result's MemRef, which is inherited from the source
    (set_output_memory_inherit_input). For dynamic offsets that fall back to
    src_base, the tmov destination overlapped the source allocation and
    corrupted source rows — see #1622. The pure-view lowering eliminates that
    aliasing class entirely.
    """

    @pl.program
    class FullWindowSliceProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            scores_in: pl.Tensor[[16, 256], pl.BF16],
            valid_rows: pl.Scalar[pl.INDEX],
            out: pl.Out[pl.Tensor[[16, 256], pl.BF16]],
        ) -> pl.Tensor[[16, 256], pl.BF16]:
            scores: pl.Tile[[16, 256], pl.BF16] = pl.load(scores_in, [0, 0], [16, 256])
            trimmed: pl.Tile[[16, 256], pl.BF16] = pl.tile.slice(
                scores, [16, 256], [0, 0], valid_shape=[valid_rows, 256]
            )
            return pl.store(trimmed, [0, 0], out)

    mlir_code = _generate_default_mlir(FullWindowSliceProgram)
    subview_lines = [line.strip() for line in mlir_code.splitlines() if "pto.subview" in line]
    assert len(subview_lines) == 1, f"Expected one pto.subview for slice, got: {subview_lines}"
    assert "valid [" in subview_lines[0], (
        f"Dynamic valid_shape must feed pto.subview's `valid [...]` clause: {subview_lines[0]}"
    )
    assert "valid_rows" in subview_lines[0] or "%arg2" in subview_lines[0], (
        f"Runtime valid_rows scalar must appear in the subview's valid clause: {subview_lines[0]}"
    )

    tmov_lines = [line.strip() for line in mlir_code.splitlines() if "pto.tmov" in line]
    assert len(tmov_lines) == 0, f"tile.slice must not emit pto.tmov (pure view), got: {tmov_lines}"
    set_validshape_lines = [line.strip() for line in mlir_code.splitlines() if "pto.set_validshape" in line]
    assert len(set_validshape_lines) == 0, (
        f"tile.slice must not emit pto.set_validshape (valid encoded in subview), got: {set_validshape_lines}"
    )


def test_pto_codegen_slice_static_subwindow_binds_subview_result():
    """Static subwindow slice without explicit valid_shape should remain a
    true pto.subview SSA result and avoid a materializing pto.tmov."""

    @pl.program
    class StaticSubviewProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            scores_in: pl.Tensor[[5, 128], pl.FP32],
            out: pl.Out[pl.Tensor[[5, 64], pl.FP32]],
        ) -> pl.Tensor[[5, 64], pl.FP32]:
            scores: pl.Tile[[5, 128], pl.FP32] = pl.load(scores_in, [0, 0], [5, 128])
            sliced: pl.Tile[[5, 64], pl.FP32] = pl.tile.slice(scores, [5, 64], [0, 0])
            return pl.store(sliced, [0, 0], out)

    mlir_code = _generate_default_mlir(StaticSubviewProgram)
    subview_lines = [line.strip() for line in mlir_code.splitlines() if "pto.subview" in line]
    assert len(subview_lines) == 1, f"Expected one pto.subview, got: {subview_lines}"
    assert "rows=5, cols=64" in subview_lines[0], f"Subview result type should be 5x64: {subview_lines[0]}"
    tmov_lines = [line.strip() for line in mlir_code.splitlines() if "pto.tmov" in line]
    assert len(tmov_lines) == 0, f"Static subwindow view should not materialize a pto.tmov, got: {tmov_lines}"


class TestColumnVectorCodegen:
    """[M, 1] column-vector tensors auto-emit DN layout in make_tensor_view."""

    @pytest.mark.parametrize(
        "rows, cols, offset, valid_cols",
        [(1, 1, 0, 1), (16, 1, 7, 1), (1, 2, 0, 1), (1, 2, 0, 2), (1, 8, 0, 8)],
    )
    def test_padded_row_load_transfer_layout(self, rows, cols, offset, valid_cols):
        """A5 TLOAD must match GM layout while fillpad still sees the original row (#3829)."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)

        @pl.program
        class PaddedRow:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[rows, cols], pl.INT32],
                out: pl.Out[pl.Tensor[[1, 64], pl.INT32]],
            ) -> pl.Tensor[[1, 64], pl.INT32]:
                row = pl.load(src, [offset, 0], [1, 64], [1, valid_cols], target_memory=pl.Mem.Vec)
                padded = pl.tile.fillpad(row, 0)
                return pl.store(pl.set_validshape(padded, 1, 64), [0, 0], out)

        lines = _get_mlir_lines(_generate_default_mlir(PaddedRow))
        source = _single_line(lines, "pto.make_tensor_view %arg0")
        load = _single_line(lines, "pto.tload ins(")
        fill = _single_line(lines, "pto.tfillpad ins(")
        assert f"!pto.partition_tensor_view<1x{valid_cols}xi32>" in load
        row = fill.split("ins(")[1].split(" :")[0]
        assert "rows=1, cols=64" in fill.split(") outs(")[0]
        assert "blayout=row_major" in fill.split(") outs(")[0]
        if cols == 1:
            # Even an interior element of a real column keeps the original DN descriptor.
            assert "#pto.layout<dn>" in source
            alias = _single_line(lines, f" = pto.treshape {row} :").split(" = ")[0]
            assert f"outs({alias} :" in load
            assert "rows=64, cols=1, v_row=1, v_col=1, blayout=col_major" in load
        else:
            # An ND source needs no alias, even for a single valid element.
            assert "#pto.layout<nd>" in source
            assert f"outs({row} :" in load
            assert "blayout=row_major" in load

    @pytest.mark.parametrize("mode, signal_cols", [("mesh", 1), ("ring", 2)])
    @pytest.mark.parametrize("dtype", [pl.FP16, pl.FP32])
    def test_singleton_allreduce_uses_explicit_nd_view(self, mode, signal_cols, dtype):
        """AllReduce creates an ND target view of the same pointer as a DN parameter."""

        @pl.program
        class SingletonAllReduce:
            @pl.function(type=pl.FunctionType.InCore)
            def reduce_step(
                self,
                data: pl.InOut[pld.DistributedTensor[[1, 1], dtype]],
                signal: pl.InOut[pld.DistributedTensor[[2, signal_cols], pl.INT32]],
            ):
                data = pld.tensor.allreduce(data, signal, mode=mode)

        lines = _get_mlir_lines(_generate_default_mlir(SingletonAllReduce))
        views = _find_lines(lines, "pto.make_tensor_view %arg0")
        assert any("#pto.layout<dn>" in view for view in views)
        target = _single_line(views, "#pto.layout<nd>").split(" = ")[0]
        partitions = _find_lines(lines, f"pto.partition_view {target},")
        loads = [
            load
            for partition in partitions
            if "partition_tensor_view<1x1x" in partition
            for load in _find_lines(lines, f"pto.tload ins({partition.split(' = ')[0]} :")
        ]
        assert loads
        assert all("blayout=row_major" in load for load in loads)

    def test_column_vector_auto_dn_layout(self):
        """[M, 1] tensor without DN annotation emits shape=[M,1] strides=[1,M] layout=dn."""

        @pl.program
        class ColVecProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                col_vec: pl.Tensor[[16, 1], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                v = pl.load(col_vec, [0, 0], [16, 1])
                return pl.store(v, [0, 0], out)

        mlir_code = _generate_default_mlir(ColVecProgram)
        lines = _get_mlir_lines(mlir_code)
        col_vec_view = _single_line(lines, "pto.make_tensor_view %arg0")
        assert "shape = [%c16_index, %c1_index]" in col_vec_view
        assert "strides = [%c1_index, %c16_index]" in col_vec_view
        assert "layout = #pto.layout<dn>" in col_vec_view
        load = _single_line(lines, "pto.tload ins(")
        assert "!pto.partition_tensor_view<16x1xf32>" in load
        assert "rows=16, cols=1," in load and "blayout=col_major" in load
        assert "pto.treshape" not in mlir_code

    def test_column_vector_with_explicit_dn(self):
        """[M, 1] tensor with explicit DN also emits shape=[M,1] strides=[1,M] layout=dn."""

        @pl.program
        class ColVecDNProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                # Explicit DN view with the canonical-packed strides for shape
                # [16, 1] (stride[-2]=1, stride[-1]=shape[-2]=16). Using the
                # explicit TensorView form (RFC #1300 supplementary 1 escape
                # hatch) — the pl.Tensor[..., pl.DN] shorthand is not
                # accepted. This test specifically verifies the
                # column-vector DN codegen path, so the DN view is the test
                # subject — not a load-time alias.
                col_vec: pl.Tensor[
                    [16, 1], pl.FP32, pl.TensorView(stride=[1, 16], layout=pl.TensorLayout.DN)
                ],
                out: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                v = pl.load(col_vec, [0, 0], [16, 1])
                return pl.store(v, [0, 0], out)

        mlir_code = _generate_default_mlir(ColVecDNProgram)
        lines = _get_mlir_lines(mlir_code)
        col_vec_view = _single_line(lines, "pto.make_tensor_view %arg0")
        assert "shape = [%c16_index, %c1_index]" in col_vec_view
        assert "strides = [%c1_index, %c16_index]" in col_vec_view
        assert "layout = #pto.layout<dn>" in col_vec_view

    def test_regular_2d_nd_unchanged(self):
        """Non-column-vector ND [R,C] tensor keeps ND layout."""

        @pl.program
        class RegularProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[16, 128], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                t = pl.load(a, [0, 0], [16, 128])
                return pl.store(t, [0, 0], out)

        mlir_code = _generate_default_mlir(RegularProgram)
        lines = _get_mlir_lines(mlir_code)
        a_view = _single_line(lines, "pto.make_tensor_view %arg0")
        assert "shape = [%c16_index, %c128_index]" in a_view
        assert "strides = [%c128_index, %c1_index]" in a_view
        assert "layout = #pto.layout<nd>" in a_view

    def test_row_vector_stays_nd(self):
        """[1, N] row-vector tensor stays ND (only [M, 1] gets forced DN)."""

        @pl.program
        class RowVecProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                row_vec: pl.Tensor[[1, 128], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                v = pl.load(row_vec, [0, 0], [1, 128])
                return pl.store(v, [0, 0], out)

        mlir_code = _generate_default_mlir(RowVecProgram)
        lines = _get_mlir_lines(mlir_code)
        row_view = _single_line(lines, "pto.make_tensor_view %arg0")
        assert "shape = [%c1_index, %c128_index]" in row_view
        assert "strides = [%c128_index, %c1_index]" in row_view
        assert "layout = #pto.layout<nd>" in row_view


def test_pto_codegen_3d_dn_tensor_view_uses_canonical_stride():
    """3D DN tensor emits the canonical RFC #1300 (shape, stride, layout) triple.

    For ``[B, K, N] DN`` (RFC §2.3 canonical-form interpretation), packed strides are::

        stride[n-2] = 1
        stride[n-1] = shape[n-2]       (= K)
        stride[n-3] = shape[n-2] * shape[n-1]   (= K * N — the per-batch volume)

    After ``MaterializeTensorStrides`` activates in the default pipeline (RFC #1300 P6),
    the codegen reads ``(shape, stride, layout)`` directly from the materialized
    TensorView rather than going through the legacy ``dn_swap`` post-emit path.
    """

    @pl.program
    class DN3DProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            # Explicit DN view with canonical-packed strides per RFC §2.3:
            # shape [B=2, K=48, N=64] → stride[1]=1, stride[2]=K=48,
            # stride[0]=K*N=3072. Uses the explicit TensorView form (RFC
            # #1300 supplementary 1 escape hatch); the test subject is the
            # 3-D DN codegen path, so the DN view is part of the fixture.
            b: pl.Tensor[
                [2, 48, 64],
                pl.FP32,
                pl.TensorView(stride=[3072, 1, 48], layout=pl.TensorLayout.DN),
            ],
            out: pl.Out[pl.Tensor[[2, 48, 64], pl.FP32]],
        ) -> pl.Tensor[[2, 48, 64], pl.FP32]:
            tile_b = pl.load(b, [0, 0, 0], [2, 48, 64])
            return pl.store(tile_b, [0, 0, 0], out)

    mlir_code = _generate_default_mlir(DN3DProgram)
    lines = _get_mlir_lines(mlir_code)
    b_view = _single_line(lines, "pto.make_tensor_view %arg0")

    # Canonical form preserves the user-written logical shape — no swap.
    assert "shape = [%c2_index, %c48_index, %c64_index]" in b_view, (
        f"3D DN canonical shape must match the logical IR shape [2, 48, 64]: {b_view}"
    )
    # Canonical DN strides: stride[n-2]=1, stride[n-1]=shape[n-2]=48.
    assert "strides = [" in b_view and ", %c1_index, %c48_index]" in b_view, (
        f"3D DN canonical stride must end with [1, 48] for shape [2, 48, 64]: {b_view}"
    )
    # The batch stride (= 3072 = 48 * 64) is materialized as a single constant
    # ``%c3072_index`` by ``MaterializeTensorStrides``, so it should NOT show up
    # as an ``arith.muli`` at codegen.
    assert "%c3072_index" in b_view, f"Batch stride must be the constant 3072 (= 48 * 64): {b_view}"
    assert "layout = #pto.layout<dn>" in b_view


def test_pto_codegen_constant_indent_consistency():
    """All arith.constant lines must have consistent 2-space indent.

    Regression test for #812: constants first encountered inside a nested scope
    (for loop) used the loop's deeper indent level instead of the function-body
    indent level.
    """

    @pl.program
    class NestedConstantProgram:
        @pl.function(type=pl.FunctionType.InCore)
        def nested_const(
            self,
            a: pl.Tensor[[128, 128], pl.FP32],
            output: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
        ) -> pl.Tensor[[128, 128], pl.FP32]:
            for i, (out_iter,) in pl.range(2, init_values=(output,)):
                offset_i: pl.Scalar[pl.INDEX] = i * 64
                tile: pl.Tile[[64, 128], pl.FP32] = pl.load(a, [offset_i, 0], [64, 128])
                updated: pl.Tensor[[128, 128], pl.FP32] = pl.store(tile, [offset_i, 0], out_iter)
                result = pl.yield_(updated)
            return result

    mlir_code = _generate_default_mlir(NestedConstantProgram)

    # Collect all arith.constant lines with original indentation
    const_lines = [line for line in mlir_code.splitlines() if "arith.constant" in line]
    assert len(const_lines) >= 2, f"Expected at least 2 arith.constant lines, got {len(const_lines)}"

    # All should have exactly 2-space indent (function-body level)
    for line in const_lines:
        leading_spaces = len(line) - len(line.lstrip())
        assert leading_spaces == 2, f"arith.constant has {leading_spaces}-space indent (expected 2): {line!r}"


def test_pto_codegen_view_output_uses_physical_stride():
    """Output tensor with explicit tensor_view_.stride uses physical stride in make_tensor_view.

    When a tensor param has tensor_view_.stride set (e.g. from assemble-view pattern
    where the view shape is [32,32] but the physical tensor is [128,128]),
    the codegen must emit stride based on tensor_view_.stride, not shape.
    """
    span = ir.Span.unknown()

    # Create a tensor type with view shape [32,32] but physical stride [128, 1]
    stride = [
        ir.ConstInt(128, DataType.INDEX, span),
        ir.ConstInt(1, DataType.INDEX, span),
    ]
    tv = ir.TensorView(stride=stride, layout=ir.TensorLayout.ND)
    view_tensor_type = ir.TensorType([32, 32], DataType.FP32, memref=None, tensor_view=tv)

    # Build a minimal InCore function: load from a, store to out (view tensor)
    a_type = ir.TensorType([128, 128], DataType.FP32)
    a_param = ir.Var("a", a_type, span)
    out_param = ir.Var("out", view_tensor_type, span)

    load_call = ir.op.tile.load(a_param, [0, 0], [32, 32], target_memory=ir.MemorySpace.Vec)
    tile_var = ir.Var("t", load_call.type, span)
    store_call = ir.op.tile.store(tile_var, [0, 0], out_param)
    result_var = ir.Var("result", store_call.type, span)

    body = ir.SeqStmts(
        [
            ir.AssignStmt(tile_var, load_call, span),
            ir.AssignStmt(result_var, store_call, span),
            ir.ReturnStmt([result_var], span),
        ],
        span,
    )

    func = ir.Function(
        "kernel",
        [a_param, out_param],
        [view_tensor_type],
        body,
        span,
        ir.FunctionType.InCore,
    )
    program = ir.Program([func], "ViewStrideTest", span)
    mlir_code = _generate_mlir(program)
    lines = _get_mlir_lines(mlir_code)

    # The out param (arg1) should use explicit stride [128, 1], not shape-based [32, 1]
    out_view_lines = _find_lines(lines, "pto.make_tensor_view %arg1")
    assert len(out_view_lines) == 1, f"Expected one make_tensor_view for out param, got: {out_view_lines}"
    out_view = out_view_lines[0]
    assert "strides = [%c128_index, %c1_index]" in out_view, (
        f"Out param stride should be [128, 1] (physical stride), not [32, 1] (view shape). Got: {out_view}"
    )

    # The a param (arg0) should still use shape-based stride [128, 1]
    a_view_lines = _find_lines(lines, "pto.make_tensor_view %arg0")
    assert len(a_view_lines) == 1
    assert "strides = [%c128_index, %c1_index]" in a_view_lines[0]


def test_pto_codegen_make_tensor_view_accepts_dynamic_shape_expressions():
    """make_tensor_view should lower non-Var dynamic shape/stride expressions via index casts."""
    span = ir.Span.unknown()
    th = ir.Var("TH", ir.ScalarType(DataType.INT64), span)
    tw = ir.Var("TW", ir.ScalarType(DataType.INT64), span)
    one = ir.ConstInt(1, DataType.INT64, span)
    th_plus_one = ir.add(th, one, span)
    tw_plus_one = ir.add(tw, one, span)

    tv = ir.TensorView(stride=[tw_plus_one, one], layout=ir.TensorLayout.ND)
    dyn_tensor_type = ir.TensorType([th_plus_one, tw], DataType.FP32, memref=None, tensor_view=tv)

    inp = ir.Var("inp", dyn_tensor_type, span)
    out = ir.Var("out", dyn_tensor_type, span)
    tile_type = ir.op.tile.load(inp, [0, 0], [8, 8], target_memory=ir.MemorySpace.Vec).type
    tile_var = ir.Var("t", tile_type, span)
    result_var = ir.Var("result", dyn_tensor_type, span)
    body = ir.SeqStmts(
        [
            ir.AssignStmt(
                tile_var,
                ir.op.tile.load(inp, [0, 0], [8, 8], target_memory=ir.MemorySpace.Vec),
                span,
            ),
            ir.AssignStmt(result_var, ir.op.tile.store(tile_var, [0, 0], out), span),
            ir.ReturnStmt([result_var], span),
        ],
        span,
    )

    func = ir.Function(
        "kernel",
        [inp, out, th, tw],
        [dyn_tensor_type],
        body,
        span,
        ir.FunctionType.InCore,
    )
    program = ir.Program([func], "DynamicViewExprTest", span)
    mlir_code = _generate_mlir(program)
    lines = _get_mlir_lines(mlir_code)

    assert "Expected ConstInt expression" not in mlir_code
    view_line = _single_line(lines, "pto.make_tensor_view %arg0")
    assert "shape = [" in view_line and "strides = [" in view_line
    index_cast_lines = _find_lines(lines, "arith.index_cast")
    assert index_cast_lines, (
        f"Expected dynamic shape/stride expressions to be cast to index. Got:\n{mlir_code}"
    )


@pytest.mark.parametrize("extent_kind", ["constant", "symbol", "expression"])
@pytest.mark.parametrize("axis", [0, -2])
def test_pto_codegen_tensor_dim_in_parameter_shape(extent_kind, axis):
    """Retained tensor.dim calls produce operands, even before the source view."""
    span = ir.Span.unknown()
    n = ir.Var("n", ir.ScalarType(DataType.INT64), span)
    one = ir.ConstInt(1, DataType.INT64, span)
    extent = {
        "constant": ir.ConstInt(8, DataType.INDEX, span),
        "symbol": n,
        "expression": ir.add(n, one, span),
    }[extent_kind]
    source = ir.Var(
        "source", ir.TensorType([extent, ir.ConstInt(32, DataType.INDEX, span)], DataType.FP32), span
    )
    dim = tensor_ops.dim(source, axis)
    view_type = ir.TensorType(
        [ir.mul(dim, ir.ConstInt(2, DataType.INDEX, span), span), ir.ConstInt(16, DataType.INDEX, span)],
        DataType.FP32,
    )
    view = ir.Var("view", view_type, span)
    load = tile.load(view, [0, 0], [16, 16], target_memory=ir.MemorySpace.Vec)
    loaded = ir.Var("loaded", load.type, span)
    result = ir.Var("result", view_type, span)
    body = ir.SeqStmts(
        [
            ir.AssignStmt(loaded, load, span),
            ir.AssignStmt(result, tile.store(loaded, [0, 0], view), span),
            ir.ReturnStmt([result], span),
        ],
        span,
    )
    # The source tensor follows the dependent view; no source tensor_view is
    # needed to read its declared extent. Dynamic extents use scalar ABI slots.
    func = ir.Function("dim_view", [view, source], [view_type], body, span, ir.FunctionType.InCore)
    program = ir.Program([func], "DimView", span)
    assert "pl.tensor.dim(" in ir.python_print(program)
    mlir = _generate_mlir(program)
    assert re.search(r"arith.muli %\w+, %\w+ : index", mlir), mlir
    assert "arith.muli ," not in mlir
    assert "pto.make_tensor_view %arg0" in mlir
    shape_vars = codegen.collect_vars_from_shape_expr(dim)
    assert [var.unique_id for var in shape_vars] == ([] if extent_kind == "constant" else [n.unique_id])
    signature = _single_line(_get_mlir_lines(mlir), "func.func @dim_view")
    assert signature.count("%arg") == (2 if extent_kind == "constant" else 3)
    _, wrapper_args = _generate_arg_unpacking(func)
    assert len(wrapper_args) == (2 if extent_kind == "constant" else 3)


@pytest.mark.parametrize("dtype", [DataType.UINT8, DataType.UINT32, DataType.UINT64])
def test_tensor_dim_unsigned_constant_extent_ptoas(tmp_path, dtype):
    """Unsigned constant extents must become INDEX without an invalid cast."""
    span = ir.Span.unknown()
    # The Expr overload requires every dimension to be an Expr, including the
    # fixed trailing dimension; mixing a Python int selects neither overload.
    tensor_type = ir.TensorType(
        [ir.ConstInt(8, dtype, span), ir.ConstInt(16, DataType.INDEX, span)], DataType.FP32
    )
    ib = IRBuilder()
    with ib.function("unsigned_dim", type=ir.FunctionType.InCore) as f:
        source = f.param("source", tensor_type)
        ib.let("extent", tensor_ops.dim(source, 0))
        ib.return_stmt()
    mlir = _generate_mlir(ir.Program([f.get_result()], "UnsignedDim", span))
    assert "arith.constant 8 : index" in mlir
    assert not re.search(r"arith.index_cast[^\n]*: ui\d+ to index", mlir)
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")
    cpp = pto_backend._compile_pto_module(mlir, "unsigned_dim", str(tmp_path))
    assert "unsigned_dim" in cpp


@pytest.mark.parametrize("dynamic", [False, True])
def test_tensor_dim_view_loop_compiles(tmp_path, dynamic):
    """The outlined loop takes the reshaped tensor at its static or symbolic extent."""

    rows = pl.dynamic("rows") if dynamic else 8

    @pl.program
    class Repro:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, x: pl.InOut[pl.Tensor[[rows, 32], pl.FP32]]):
            flat = pl.reshape(x, [pl.tensor.dim(x, 0) * 2, 16])
            for blk in pl.spmd(1, name_hint="dim_view"):
                for i in pl.range(2):
                    flat[0:16, 0:16] = pl.exp(pl.slice(flat, [16, 16], [0, 0]))
            return x

    lowered = _run_default_passes(Repro)
    printed = ir.python_print(lowered)
    assert "__FREE_VAR" not in printed
    kernels = [func for func in lowered.functions.values() if ir.is_incore_type(func.func_type)]
    (flat,) = [param for func in kernels for param in func.params if param.name_hint.startswith("flat")]
    assert isinstance(flat.type, ir.TensorType)
    rows_extent, cols = flat.type.shape
    assert isinstance(cols, ir.ConstInt) and cols.value == 16
    if dynamic:
        assert isinstance(rows_extent, ir.Mul)
        assert isinstance(rows_extent.left, ir.Var) and rows_extent.left.name_hint == "rows"
        assert isinstance(rows_extent.right, ir.ConstInt) and rows_extent.right.value == 2
    else:
        assert isinstance(rows_extent, ir.ConstInt) and rows_extent.value == 16
    mlir = _generate_mlir(ir.Program(kernels, "DimViewKernels", ir.Span.unknown()))
    assert "arith.muli ," not in mlir
    # Compile the generated kernel with PTOAS when the toolchain is installed.
    ir.compile(
        Repro,
        output_dir=str(tmp_path),
        platform="a2a3",
        dump_passes=False,
        skip_ptoas=find_ptoas_binary() is None,
    )


def test_pto_codegen_tensor_view_aliases_input_base_ptr():
    """tensor.view creates a view rooted at the input buffer and usable by downstream loads."""
    span = ir.Span.unknown()
    src_type = ir.TensorType([8, 16], DataType.FP32)
    src = ir.Var("src", src_type, span)
    out = ir.Var("out", src_type, span)

    view_call = ir.op.tensor.view(src, layout=ir.TensorLayout.DN)
    view_var = ir.Var("src_dn", view_call.type, span)
    tile_call = ir.op.tile.load(view_var, [0, 0], [16, 8], target_memory=ir.MemorySpace.Vec)
    tile_var = ir.Var("tile", tile_call.type, span)
    # The DN view transposes [8, 16] to [16, 8], so the tile is in DN coordinates.
    # tile.store does no layout conversion (RFC #1300 P7), so the destination is
    # addressed through the matching view rather than in its untransposed shape.
    out_view_call = ir.op.tensor.view(out, layout=ir.TensorLayout.DN)
    out_view_var = ir.Var("out_dn", out_view_call.type, span)
    store_call = ir.op.tile.store(tile_var, [0, 0], out_view_var)
    result_var = ir.Var("result", store_call.type, span)

    body = ir.SeqStmts(
        [
            ir.AssignStmt(view_var, view_call, span),
            ir.AssignStmt(tile_var, tile_call, span),
            ir.AssignStmt(out_view_var, out_view_call, span),
            ir.AssignStmt(result_var, store_call, span),
            ir.ReturnStmt([result_var], span),
        ],
        span,
    )
    func = ir.Function("kernel", [src, out], [result_var.type], body, span, ir.FunctionType.InCore)
    program = ir.Program([func], "TensorViewAliasTest", span)

    mlir_code = _generate_mlir(program)
    lines = _get_mlir_lines(mlir_code)
    assert "blayout=col_major" in _single_line(lines, "pto.tload ")
    assert "blayout=col_major" in _single_line(lines, "pto.tstore ")
    assert "pto.ttrans " not in mlir_code
    view_line = _single_line(lines, "pto.make_tensor_view %arg0, shape = [%c16_index, %c8_index]")
    assert "strides = [%c1_index, %c16_index]" in view_line
    assert "{layout = #pto.layout<dn>}" in view_line
    assert "} : !pto.tensor_view" in view_line

    view_ssa = view_line.split(" = ", 1)[0].strip()
    assert any(f"pto.partition_view {view_ssa}" in line for line in lines), (
        f"Expected tile.load to use the tensor.view result {view_ssa}. Got:\n{mlir_code}"
    )


def test_pto_codegen_rank3_tensor_view_mat_load_uses_input_base_ptr():
    """A rank-3 tensor.view remains rooted at the input's raw GM pointer.

    The source *window* keeps its ND rank while the destination *tile* is 2D --
    exactly the shape ``FlattenTileNdTo2D`` leaves behind for a rank>2 load whose
    window it does not collapse. Building the load with its deduced rank-3 tile
    type instead would model IR no pipeline can produce: PTO's ``tile_buf`` is
    2D, and ``ExtractTileTypeInfo`` types one from ``shape_[0]`` / ``shape_[1]``
    alone, so a rank-3 tile would be emitted as a ``[2, 16]`` buffer.
    """
    span = ir.Span.unknown()
    src_type = ir.TensorType([2, 16, 32], DataType.FP32)
    src = ir.Var("src", src_type, span)

    view_call = ir.op.tensor.view(src, [2, 16, 32])
    view_var = ir.Var("src_view", view_call.type, span)
    deduced_load = ir.op.tile.load(
        view_var,
        [0, 0, 0],
        [2, 16, 32],
        target_memory=pl.MemorySpace.Mat,
    )
    nd_tile_type = deduced_load.type
    assert isinstance(nd_tile_type, ir.TileType)
    flat_tile_type = ir.TileType(
        [2 * 16, 32],
        nd_tile_type.dtype,
        None,
        nd_tile_type.tile_view,
        nd_tile_type.memory_space,
    )
    load_call = ir.Call(deduced_load.op, deduced_load.args, deduced_load.kwargs, flat_tile_type, span)
    tile_var = ir.Var("tile", flat_tile_type, span)

    body = ir.SeqStmts(
        [
            ir.AssignStmt(view_var, view_call, span),
            ir.AssignStmt(tile_var, load_call, span),
            ir.ReturnStmt([], span),
        ],
        span,
    )
    func = ir.Function("kernel", [src], [], body, span, ir.FunctionType.InCore)
    program = ir.Program([func], "TensorViewRank3MatLoadTest", span)

    lines = _get_mlir_lines(_generate_mlir(program))
    view_line = _single_line(lines, "strides = [%c512_index, %c32_index, %c1_index]")
    assert "pto.make_tensor_view %arg0" in view_line
    assert "shape = [%c2_index, %c16_index, %c32_index]" in view_line
    assert "strides = [%c512_index, %c32_index, %c1_index]" in view_line


def test_pto_codegen_tensor_view_default_pipeline_variants():
    """Default pipeline preserves tensor.view metadata through PTO codegen."""

    @pl.program
    class TensorViewDefaultPipeline:
        @pl.function(type=pl.FunctionType.InCore)
        def shape_only(
            self,
            src: pl.Tensor[[2, 16], pl.FP32],
            out: pl.Out[pl.Tensor[[4, 8], pl.FP32]],
        ) -> pl.Tensor[[4, 8], pl.FP32]:
            viewed: pl.Tensor[[4, 8], pl.FP32, pl.TensorView(stride=[8, 1], layout=pl.TensorLayout.ND)] = (
                pl.tensor.view(src, [4, 8])
            )
            tile = pl.load(viewed, [0, 0], [4, 8])
            return pl.store(tile, [0, 0], out)

        @pl.function(type=pl.FunctionType.InCore)
        def layout_only(
            self,
            src: pl.Tensor[[8, 4], pl.FP32],
            out: pl.Out[pl.Tensor[[4, 8], pl.FP32]],
        ) -> pl.Tensor[[4, 8], pl.FP32]:
            viewed: pl.Tensor[[4, 8], pl.FP32, pl.TensorView(stride=[1, 4], layout=pl.TensorLayout.DN)] = (
                pl.tensor.view(src, layout=pl.TensorLayout.DN)
            )
            tile = pl.load(viewed, [0, 0], [8, 8], valid_shape=[4, 8])
            return pl.store(tile, [0, 0], out)

        @pl.function(type=pl.FunctionType.InCore)
        def shape_and_layout(
            self,
            src: pl.Tensor[[2, 16], pl.FP32],
            out: pl.Out[pl.Tensor[[4, 8], pl.FP32]],
        ) -> pl.Tensor[[4, 8], pl.FP32]:
            viewed: pl.Tensor[[4, 8], pl.FP32, pl.TensorView(stride=[1, 4], layout=pl.TensorLayout.DN)] = (
                pl.tensor.view(src, [4, 8], layout=pl.TensorLayout.DN)
            )
            tile = pl.load(viewed, [0, 0], [8, 8], valid_shape=[4, 8])
            return pl.store(tile, [0, 0], out)

    def function_body(mlir: str, name: str) -> str:
        start = mlir.index(f"func.func @{name}(")
        end = mlir.find("\n  func.func @", start + 1)
        return mlir[start:] if end == -1 else mlir[start:end]

    def target_view_line(body: str, layout: str) -> str:
        matched = [
            line
            for line in _get_mlir_lines(body)
            if "pto.make_tensor_view %arg0" in line
            and "shape = [%c4_index, %c8_index]" in line
            and f"{{layout = #pto.layout<{layout}>}}" in line
        ]
        assert len(matched) == 1, f"Expected one target tensor view, got: {matched}"
        return matched[0]

    mlir_code = _generate_default_mlir(TensorViewDefaultPipeline)

    shape_body = function_body(mlir_code, "shape_only")
    shape_view = target_view_line(shape_body, "nd")
    assert "shape = [%c4_index, %c8_index]" in shape_view
    assert "strides = [%c8_index, %c1_index]" in shape_view
    assert "{layout = #pto.layout<nd>}" in shape_view

    for func_name in ("layout_only", "shape_and_layout"):
        body = function_body(mlir_code, func_name)
        view_line = target_view_line(body, "dn")
        assert "shape = [%c4_index, %c8_index]" in view_line
        assert "strides = [%c1_index, %c4_index]" in view_line
        assert "{layout = #pto.layout<dn>}" in view_line
        view_ssa = view_line.split(" = ", 1)[0].strip()
        assert any(f"pto.partition_view {view_ssa}" in line for line in _get_mlir_lines(body))


@pytest.mark.parametrize(("dynamic", "distributed"), [(False, False), (True, False), (False, True)])
def test_nested_sampled_tensor_views_share_storage_and_compose_offsets(tmp_path, dynamic, distributed):
    # Direct descriptor emission keeps even an unused view visible. Codegen
    # and MemRef analysis must agree on origins for both static and runtime
    # geometry without any load or store being present.
    span = ir.Span.unknown()
    ib = IRBuilder()
    with ib.function("kernel", type=ir.FunctionType.InCore) as f:
        # A distributed parameter with row padding exposes any lost root stride.
        row_pitch = 32 if distributed else 16
        root_tensor = (
            ir.DistributedTensorType(
                [12, 16], DataType.FP32, tensor_view=ir.TensorView([32, 1], ir.TensorLayout.ND)
            )
            if distributed
            else ir.TensorType([12, 16], DataType.FP32)
        )
        root = f.param("source", root_tensor)
        origin = f.param("row", ir.ScalarType(DataType.INDEX)) if dynamic else 1
        pitch = f.param("step", ir.ScalarType(DataType.INDEX)) if dynamic else 3
        if distributed:
            f.param("source_ctx", ir.CommCtxType.get())
        outer = ib.let("outer", tensor_ops.view(root, [3, 8], offsets=[origin, 0], steps=[pitch, 2]))
        row = ib.var("i", ir.ScalarType(DataType.INDEX))
        with ib.for_loop(row, 0, 2, 1) as loop:
            carry = loop.iter_arg("carry", outer)
            carried = loop.return_var("carried")
            alias = ib.let("alias", carry)
            ib.set_yield([alias], span)
        ib.let("inner", tensor_ops.view(carried, [1, 3], offsets=[1, 2]))
        ib.return_stmt()
    program = ir.Program([f.get_result()], "SampledWindows", span)
    initialized = passes.init_mem_ref()(program)
    func = next(iter(initialized.functions.values()))
    root_type = func.params[0].type
    assert isinstance(root_type, ir.TensorType) and root_type.memref is not None
    assert root_type.memref.size_ == (11 * row_pitch + 16) * 4
    root_base = root_type.memref.base_
    windows = []

    class WindowRanges(ir.IRVisitor):
        def visit_assign_stmt(self, op):
            if isinstance(op.value, ir.Call) and op.value.op.name == ir.get_op("tensor.view").name:
                assert isinstance(op.var.type, ir.TensorType) and op.var.type.memref is not None
                assert isinstance(op.var.type, ir.DistributedTensorType) == distributed
                memref = op.var.type.memref
                assert memref.base_.same_as(root_base)
                windows.append(memref)
            super().visit_assign_stmt(op)

    WindowRanges().visit_stmt(func.body)
    assert len(windows) == 2
    if dynamic:
        assert all(not isinstance(window.byte_offset_, ir.ConstInt) for window in windows)
    else:
        # Relative offsets compose through the loop-carried alias.
        assert [(w.byte_offset_.value, w.size_) for w in windows] == [
            (row_pitch * 4, (6 * row_pitch + 15) * 4),
            ((4 * row_pitch + 4) * 4, 5 * 4),
        ]

    mlir = _generate_mlir(initialized)
    lines = _get_mlir_lines(mlir)
    first_delta = "%" if dynamic else f"%c{row_pitch}_index"
    last_delta = "%" if dynamic else f"%c{3 * row_pitch + 4}_index"
    outer_ptr = _single_line(lines, f"pto.addptr %arg0, {first_delta}").split(" = ")[0]
    inner_ptr = _single_line(lines, f"pto.addptr {outer_ptr}, {last_delta}").split(" = ")[0]
    inner_descriptor = _single_line(lines, f"pto.make_tensor_view {inner_ptr},")
    assert re.search(r"strides = \[%(?:\w+), %c2_index\]", inner_descriptor)
    assert "pto.tload" not in mlir and "pto.alloc_tile" not in mlir
    if dynamic:
        assert "arith.muli" in mlir
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


@pytest.mark.parametrize("mixed", [False, True])
def test_sampled_tensor_view_rejects_loop_carried_origin_change(mixed):
    ib = IRBuilder()
    span = ir.Span("window.py", 7, 5)
    with ib.function("kernel", type=ir.FunctionType.InCore) as f:
        source = f.param("source", ir.TensorType([8, 4], DataType.FP32))
        seed = ib.let("seed", tensor_ops.view(source, [1, 4], offsets=[0, 0]))
        row = ib.var("row", ir.ScalarType(DataType.INDEX))
        with ib.for_loop(row, 0, 8, 1, span=span) as loop:
            # A preceding scalar must not hide the illegal tensor rebind when
            # codegen selects just the SSA positions for scf.yield.
            if mixed:
                loop.iter_arg("index", ir.ConstInt(0, DataType.INDEX, span))
                loop.return_var("last_index")
            loop.iter_arg("carry", seed)
            loop.return_var("last")
            next_window = ib.let("next", tensor_ops.view(source, [1, 4], offsets=[row, 0]))
            ib.set_yield([row, next_window] if mixed else [next_window], span)
        ib.return_stmt()
    program = ir.Program([f.get_result()], "WindowCarry", span)
    with pytest.raises(ValueError, match="loop-carried tensor must keep its GM origin") as exc:
        _generate_mlir(program)
    assert "window.py:7:5" in str(exc.value)


def test_pto_codegen_tensor_view_with_tile_scalar_shape_default_pipeline():
    """A runtime GM view keeps its definition through the default pipeline (#3046)."""

    @pl.program
    class RuntimeTensorView:
        @pl.function(type=pl.FunctionType.InCore)
        def core(
            self,
            x: pl.Tensor[[4, 512], pl.BF16],
            indices: pl.Tensor[[1, 16], pl.INT32],
            out: pl.Out[pl.Tensor[[2, 512], pl.BF16]],
        ) -> pl.Tensor[[2, 512], pl.BF16]:
            ids = pl.tile.load(indices, [0, 0], [1, 16])
            pitch = pl.cast(pl.tile.read(ids, [0, 0]), pl.INDEX)
            if pitch == 1024:
                alias = pl.tensor.view(x, shape=[2, pitch])
                value = pl.tile.load(alias, [0, 0], [2, 512])
                out = pl.tile.store(value, [0, 0], out)
            return out

    lines = _get_mlir_lines(_generate_default_mlir(RuntimeTensorView))
    view_line = _single_line(lines, "pto.make_tensor_view %arg0, shape = [%c2_index,")
    shape_stride = re.search(r"shape = \[%c2_index, (%\w+)\], strides = \[(%\w+), %c1_index\]", view_line)
    assert shape_stride, f"Expected a dynamic 2D GM view, got: {view_line}"
    pitch_ssa, row_stride = shape_stride.groups()
    assert pitch_ssa == row_stride
    assert any(line.startswith(f"{pitch_ssa} = arith.index_cast") for line in lines)
    view_ssa = view_line.split(" = ", 1)[0].strip()
    assert any(f"pto.partition_view {view_ssa}," in line for line in lines)


def test_pto_codegen_tensor_write_dynamic_view_default_pipeline():
    """A GM write propagates dynamic view metadata through the default pipeline."""

    @pl.program
    class RuntimeTensorView:
        @pl.function(type=pl.FunctionType.InCore)
        def core(
            self,
            x: pl.Tensor[[4, 512], pl.FP32],
            indices: pl.Tensor[[1, 16], pl.INT32],
            out: pl.Out[pl.Tensor[[2, 512], pl.FP32]],
        ) -> pl.Tensor[[2, 512], pl.FP32]:
            ids = pl.tile.load(indices, [0, 0], [1, 16])
            pitch = pl.cast(pl.tile.read(ids, [0, 0]), pl.INDEX)
            if pitch == 1024:
                alias = pl.tensor.view(x, shape=[2, pitch])
                updated: pl.Tensor[[2, pitch], pl.FP32] = pl.tensor.write(
                    alias, [0, 0], pl.const(1.0, pl.FP32)
                )
                value = pl.tile.load(updated, [0, 0], [2, 512])
                out = pl.tile.store(value, [0, 0], out)
            return out

    lines = _get_mlir_lines(_generate_default_mlir(RuntimeTensorView))
    view_line = _single_line(lines, "pto.make_tensor_view %arg1, shape = [%c2_index,")
    shape_stride = re.search(r"shape = \[%c2_index, (%\w+)\], strides = \[(%\w+), %c1_index\]", view_line)
    assert shape_stride, f"Expected a dynamic 2D GM view, got: {view_line}"
    pitch_ssa, row_stride = shape_stride.groups()
    assert pitch_ssa == row_stride
    assert any(line.startswith(f"{pitch_ssa} = arith.index_cast") for line in lines)
    assert any("pto.store " in line for line in lines)
    assert any("%updated__tile_pview = pto.partition_view " in line for line in lines)
    assert any("pto.tload ins(%updated__tile_pview " in line for line in lines)
    assert not any("__FREE_VAR" in line for line in lines)


def test_pto_codegen_tensor_view_shape_and_layout():
    """In-core tensor.view emits the deduced shape and layout strides."""
    span = ir.Span.unknown()
    src = ir.Var("src", ir.TensorType([2, 16], DataType.FP32), span)
    out = ir.Var("out", ir.TensorType([4, 8], DataType.FP32), span)

    view_call = ir.op.tensor.view(src, [4, 8], layout=ir.TensorLayout.DN)
    view_var = ir.Var("src_view", view_call.type, span)
    tile_call = ir.op.tile.load(
        view_var, [0, 0], [8, 8], valid_shape=[4, 8], target_memory=ir.MemorySpace.Vec
    )
    tile_var = ir.Var("tile", tile_call.type, span)
    store_call = ir.op.tile.store(tile_var, [0, 0], out)
    result_var = ir.Var("result", store_call.type, span)

    body = ir.SeqStmts(
        [
            ir.AssignStmt(view_var, view_call, span),
            ir.AssignStmt(tile_var, tile_call, span),
            ir.AssignStmt(result_var, store_call, span),
            ir.ReturnStmt([result_var], span),
        ],
        span,
    )
    func = ir.Function("kernel", [src, out], [result_var.type], body, span, ir.FunctionType.InCore)
    program = ir.Program([func], "TensorViewShapeLayoutTest", span)

    with pytest.raises(ValueError, match="Vec tile.store requires matching ND/DN layouts"):
        _generate_mlir(program)

    mlir_code = _generate_mlir(passes.resolve_backend_op_layouts()(program))
    lines = _get_mlir_lines(mlir_code)
    assert "blayout=col_major" in _single_line(lines, "pto.tload ")
    assert "blayout=row_major" in _single_line(lines, "pto.tstore ")
    assert mlir_code.count("pto.ttrans ") == 1
    view_line = _single_line(lines, "pto.make_tensor_view %arg0, shape = [%c4_index, %c8_index]")
    assert "strides = [%c1_index, %c4_index]" in view_line
    assert "{layout = #pto.layout<dn>}" in view_line

    view_ssa = view_line.split(" = ", 1)[0].strip()
    assert any(f"pto.partition_view {view_ssa}" in line for line in lines)


@pytest.mark.parametrize("dtype", ["INT64", "UINT64"])
def test_implicit_dn_column_store_needs_no_transpose(dtype):
    """PTO already represents the default [N, 1] destination as DN, including 64-bit types."""
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(x: pl.Tensor[[16, 1], pl.{dtype}], out: pl.Out[pl.Tensor[[16, 1], pl.{dtype}]]):
        t = pl.load(x, [0, 0], [16, 1])
        pl.store(t, [0, 0], out)
""")
    mlir = _generate_default_mlir(program)
    assert "blayout=col_major" in _single_line(_get_mlir_lines(mlir), "pto.tstore ")
    assert "pto.ttrans " not in mlir and "pto.tmov " not in mlir


@pytest.mark.parametrize("target", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("loop_kind", ["for", "while"])
@pytest.mark.parametrize("init_dn", [True, False])
def test_mixed_vec_loop_carry(tmp_path, target, loop_kind, init_dn):
    """The initializer fixes the order on both the zero-trip and back edges."""
    backend.reset_for_testing()
    backend.set_backend_type(target)
    seed, other = ("a", "b") if init_dn else ("b", "a")
    if loop_kind == "for":
        header = f"for i, (acc,) in pl.range(n, init_values=({seed},)):"
        tail = "result = pl.yield_(updated)"
    else:
        header = f"for acc, idx in pl.while_(init_values=({seed}, n)):\n            pl.cond(idx > 0)"
        tail = "result, remaining = pl.yield_(updated, idx - 1)"
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        x: pl.Tensor[[16, 32], pl.FP32, pl.TensorView(stride=[1, 16], layout=pl.TensorLayout.DN)],
        y: pl.Tensor[[16, 32], pl.FP32],
        n: pl.Scalar[pl.INDEX],
        out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
    ):
        a = pl.load(x, [0, 0], [16, 32])
        b = pl.load(y, [0, 0], [16, 32])
        {header}
            updated = pl.tile.add({other}, acc)
            {tail}
        pl.store(result, [0, 0], out)
""")
    placed = passes.infer_tile_memory_space()(program)
    kernel = next(iter(placed.functions.values()))
    assert isinstance(kernel.body, ir.SeqStmts)
    loop = next(stmt for stmt in kernel.body.stmts if isinstance(stmt, (ir.ForStmt, ir.WhileStmt)))
    carry = loop.iter_args[0]
    for value in (carry, loop.body.yield_values[0], loop.return_vars[0]):
        ir.assert_structural_equal(value.type, carry.initValue.type)
    mlir = _generate_default_mlir(program)
    assert "pto.ttrans " in mlir.split("pto.tadd ", 1)[1]
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


@pytest.mark.parametrize("target", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize(
    ("expr", "offset", "valid"),
    [
        ("pl.tile.add(s, s)", [0, 0], [16, 32]),
        ("pl.tile.exp(s)", [8, 16], [13, 21]),
        ("s", [8, 16], [16, 32]),
        ("pl.tile.slice(s, [16, 32], [0, 0])", [8, 16], [16, 32]),
    ],
)
def test_dn_slice_layout_repair(tmp_path, target, expr, offset, valid):
    """A subview has the parent pitch even at an aligned, zero-offset origin."""
    backend.reset_for_testing()
    backend.set_backend_type(target)
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        x: pl.Tensor[[32, 64], pl.FP32, pl.TensorView(stride=[1, 32], layout=pl.TensorLayout.DN)],
        out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
    ):
        t = pl.load(x, [0, 0], [32, 64])
        s = pl.tile.slice(t, [16, 32], {offset}, valid_shape={valid})
        value = {expr}
        pl.store(value, [0, 0], out)
""")
    mlir = _generate_default_mlir(program)
    extract = _single_line(_get_mlir_lines(mlir), "pto.textract ")
    assert f"%c{offset[1]}_index, %c{offset[0]}_index" in extract
    assert "rows=64, cols=32" in extract and "rows=32, cols=16" in extract
    assert mlir.count("pto.ttrans ") == 1
    assert f"partition_tensor_view<{valid[0]}x{valid[1]}xf32>" in _single_line(
        _get_mlir_lines(mlir), "pto.tstore "
    )
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


@pytest.mark.parametrize("target", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("copy", [False, True])
@pytest.mark.parametrize(
    ("offset", "source", "valid"),
    [
        ([8, 16], "vec", None),
        ([8, 1], "vec", None),
        ([1, 8], "vec", None),
        ([8, 1], "inferred", None),
        ([1, 8], "inferred", [13, 21]),
        ([8, 1], "alias", None),
        ([8, 1], "transpose_view", None),
    ],
)
def test_transposed_dn_slice_preserves_parent_pitch(tmp_path, target, copy, offset, source, valid):
    # The DN address is (col * 32 + row) * 4. Swapping [8, 1] and [1, 8]
    # reverses the alignment verdict if the pass assumes ND before placement.
    backend.reset_for_testing()
    backend.set_backend_type(target)
    expr = "pl.tile.transpose(s, 0, 1)" if copy else "pl.tile.transpose_view(s)"
    valid_arg = f", valid_shape={valid}" if valid else ""
    input_type = "pl.Tensor[[32, 64], pl.FP32, pl.TensorView(stride=[1, 32], layout=pl.TensorLayout.DN)]"
    placement = ", target_memory=pl.Mem.Vec" if source == "vec" else ""
    parent = f"t = pl.load(x, [0, 0], [32, 64]{placement})"
    if source == "alias":
        parent = "loaded = pl.load(x, [0, 0], [32, 64])\n        t = loaded"
    elif source == "transpose_view":
        input_type = "pl.Tensor[[64, 32], pl.FP32]"
        parent = "loaded = pl.load(x, [0, 0], [64, 32])\n        t = pl.tile.transpose_view(loaded)"
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        x: {input_type},
        out: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
    ):
        {parent}
        s = pl.tile.slice(t, [16, 32], {offset}{valid_arg})
        value = {expr}
        pl.store(value, [0, 0], out)
""")
    mlir = _generate_default_mlir(program)
    assert "pto.tmov " not in mlir and "pto.ttrans " not in mlir
    needs_extract = copy or offset[0] % 8 != 0
    assert mlir.count("pto.textract ") == int(needs_extract)
    origin = f"%c{offset[1]}_index, %c{offset[0]}_index"
    if needs_extract:
        extract = _single_line(_get_mlir_lines(mlir), "pto.textract ")
        assert origin in extract
        assert "rows=64, cols=32" in extract and "rows=32, cols=16" in extract
    else:
        assert f"[{origin}] sizes [32, 16]" in mlir
    rows, cols = valid or [16, 32]
    assert f"partition_tensor_view<{cols}x{rows}xf32>" in _single_line(_get_mlir_lines(mlir), "pto.tstore ")
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


@pytest.mark.parametrize("target", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("path", ["slice_first", "transpose_first", "nested"])
def test_dn_slice_write_precedes_unaligned_read(tmp_path, target, path):
    """A view reads the parent at use time, even through an alias and a narrowed valid shape."""
    backend.reset_for_testing()
    backend.set_backend_type(target)
    if path == "transpose_first":
        window = """
        rows = pl.tile.transpose_view(t)
        parent = rows
        full = pl.tile.slice(parent, [64, 32], [0, 0])
        view = pl.tile.slice(full, [32, 16], [8, 1], valid_shape=[21, 13])"""
    elif path == "nested":
        window = """
        outer = pl.tile.slice(t, [24, 48], [1, 4])
        part = pl.tile.slice(outer, [16, 32], [0, 4], valid_shape=[13, 21])
        view = pl.tile.transpose_view(part)"""
    else:
        window = """
        part = pl.tile.slice(t, [16, 32], [1, 8], valid_shape=[13, 21])
        view = pl.tile.transpose_view(part)"""
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        x: pl.Tensor[[32, 64], pl.FP32, pl.TensorView(stride=[1, 32], layout=pl.TensorLayout.DN)],
        out: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
    ):
        t = pl.load(x, [0, 0], [32, 64], target_memory=pl.Mem.Vec)
{window}
        alias = view
        pl.tile.write(view, [1, 1], pl.tile.read(t, [0, 0]))
        pl.store(alias, [0, 0], out)
""")
    mlir = _generate_default_mlir(program)
    lines = _get_mlir_lines(mlir)
    # The scalar write lands at (8 + 1) * 32 + (1 + 1) in the root.
    assert "%c290_index" in _single_line(lines, "pto.tsetval ")
    assert "%c8_index, %c1_index" in _single_line(lines, "pto.textract ")
    assert mlir.index("pto.tsetval ") < mlir.index("pto.textract ")
    assert "partition_tensor_view<21x13xf32>" in _single_line(lines, "pto.tstore ")
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


@pytest.mark.parametrize("target", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("consumer", ["row", "exp", "transpose_view"])
def test_dn_row_slice_reads_parent_pitch(tmp_path, target, consumer):
    """Read a strided row after a scalar write, including a narrowed valid extent."""
    backend.reset_for_testing()
    backend.set_backend_type(target)
    expr = {"row": "row", "exp": "pl.exp(row)", "transpose_view": "pl.tile.transpose_view(row)"}[consumer]
    shape = [32, 1] if consumer == "transpose_view" else [1, 32]
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        x: pl.Tensor[[32, 64], pl.FP32, pl.TensorView(stride=[1, 32], layout=pl.TensorLayout.DN)],
        out: pl.Out[pl.Tensor[{shape}, pl.FP32]],
    ):
        t = pl.load(x, [0, 0], [32, 64], target_memory=pl.Mem.Vec)
        row = pl.tile.slice(t, [1, 32], [0, 0], valid_shape=[1, 21])
        pl.tile.write(row, [0, 3], pl.tile.read(row, [0, 1]))
        value = {expr}
        pl.store(value, [0, 0], out)
""")
    mlir = _generate_default_mlir(program)
    # The scalar accesses address columns 1 and 3 in the 32-row DN parent.
    read = _single_line(_get_mlir_lines(mlir), ", %c32_index : !pto.tile_buf")
    assert "pto.tgetval " in read and "rows=32, cols=64" in read
    assert mlir.index("pto.tsetval ins(%c96_index") < mlir.index("scf.for ")
    assert "to %c21_index" in mlir and re.search(r"arith.muli %\w+, %c32_index", mlir)
    assert "pto.tmov " not in mlir and "pto.ttrans " not in mlir
    valid = "21x1" if consumer == "transpose_view" else "1x21"
    assert f"partition_tensor_view<{valid}xf32>" in _single_line(_get_mlir_lines(mlir), "pto.tstore ")
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


@pytest.mark.parametrize("target", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("transpose_first", [False, True])
def test_strided_column_of_narrow_parent(tmp_path, target, transpose_first):
    """A column of an ND parent has the same pitch as a row of its DN transpose."""
    backend.reset_for_testing()
    backend.set_backend_type(target)
    shape, valid = ([32, 64], [31, 63]) if transpose_first else ([64, 32], [63, 31])
    view = ", pl.TensorView(stride=[1, 32], layout=pl.TensorLayout.DN)" if transpose_first else ""
    parent = "pl.tile.transpose_view(t)" if transpose_first else "t"
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(x: pl.Tensor[{shape}, pl.FP32{view}], out: pl.Out[pl.Tensor[[32, 1], pl.FP32]]):
        t = pl.load(x, [0, 0], {shape}, valid_shape={valid})
        rows = {parent}
        col = pl.tile.slice(rows, [32, 1], [0, 0], valid_shape=[21, 1])
        pl.store(pl.exp(col), [0, 0], out)
""")
    mlir = _generate_default_mlir(program)
    assert "to %c21_index" in mlir and re.search(r"arith.muli %\w+, %c32_index", mlir)
    assert mlir.index("pto.tgetval ") < mlir.index("pto.tsetval ") < mlir.index("pto.texp ")
    assert "pto.tmov " not in mlir and "pto.ttrans " not in mlir
    assert "partition_tensor_view<21x1xf32>" in _single_line(_get_mlir_lines(mlir), "pto.tstore ")
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


@pytest.mark.parametrize("target", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("offset", [[1, 8], [8, 1]])
def test_dn_column_slice_checks_parent_alignment(tmp_path, target, offset):
    """The inferred DN parent makes [1, 8] unaligned and [8, 1] aligned."""
    backend.reset_for_testing()
    backend.set_backend_type(target)
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        x: pl.Tensor[[32, 64], pl.FP32, pl.TensorView(stride=[1, 32], layout=pl.TensorLayout.DN)],
        out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
    ):
        t = pl.load(x, [0, 0], [32, 64])
        col = pl.tile.slice(t, [16, 1], {offset})
        pl.store(pl.exp(col), [0, 0], out)
""")
    mlir = _generate_default_mlir(program)
    assert "pto.tmov " not in mlir and "pto.ttrans " not in mlir
    if offset == [1, 8]:
        extract = _single_line(_get_mlir_lines(mlir), "pto.textract ")
        assert "%c8_index, %c1_index" in extract and "rows=1, cols=16" in extract
    else:
        assert "pto.textract " not in mlir
        assert "[%c8_index, %c1_index] sizes [16, 1]" in mlir
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


@pytest.mark.parametrize("target", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("store_dn", [False, True])
def test_mixed_kernel_narrow_dn_slice_stays_on_aiv(tmp_path, target, store_dn):
    """A narrowed extract keeps Vec affinity through both physical and view transposes."""
    backend.reset_for_testing()
    backend.set_backend_type(target)
    view = ", pl.TensorView(stride=[1, 16], layout=pl.TensorLayout.DN)" if store_dn else ""
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        a: pl.Tensor[[16, 32], pl.FP16],
        b: pl.Tensor[[32, 32], pl.FP16],
        x: pl.Tensor[[32, 64], pl.FP32, pl.TensorView(stride=[1, 32], layout=pl.TensorLayout.DN)],
        cube_out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
        out: pl.Out[pl.Tensor[[16, 32], pl.FP32{view}]],
    ):
        t = pl.load(x, [0, 0], [32, 64])
        s = pl.tile.slice(t, [16, 32], [1, 8], valid_shape=[13, 21])
        lhs = pl.load(a, [0, 0], [16, 32])
        rhs = pl.load(b, [0, 0], [32, 32])
        pl.store(pl.tile.matmul(lhs, rhs), [0, 0], cube_out)
        pl.store(s, [0, 0], out)
""")
    lowered = _run_default_passes(program)
    modules = {
        func.name: _generate_mlir(ir.Program([func], func.name, lowered.span))
        for func in lowered.functions.values()
        if ir.is_incore_type(func.func_type)
    }
    aic, aiv = modules["kernel_aic"], modules["kernel_aiv"]
    assert "pto.tmatmul " in aic and "pto.tmatmul " not in aiv
    assert "pto.textract " in aiv and "pto.textract " not in aic
    assert "pto.ttrans " not in aic
    assert aiv.count("pto.ttrans ") == int(not store_dn)
    assert "partition_tensor_view<16x32xf32>" in _single_line(_get_mlir_lines(aic), "pto.tstore ")
    assert "partition_tensor_view<13x21xf32>" in _single_line(_get_mlir_lines(aiv), "pto.tstore ")
    if find_ptoas_binary() is not None:
        for name, mlir in modules.items():
            pto_backend._compile_pto_module(mlir, name, str(tmp_path))


@pytest.mark.parametrize("expr", ["pl.add(x, y)", "pl.reshape(x, [5, 64])"])
def test_discarded_padded_dn_tensor_operation(tmp_path, expr):
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        x: pl.Tensor[[10, 32], pl.FP32, pl.TensorView(stride=[1, 10], layout=pl.TensorLayout.DN)],
        y: pl.Tensor[[10, 32], pl.FP32],
    ):
        {expr}
""")
    mlir = _generate_default_mlir(program)
    assert "partition_tensor_view<10x32xf32>" in mlir
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


@pytest.mark.parametrize("target", [BackendType.Ascend910, BackendType.Ascend950])
def test_padded_dn_tensor_reshape(tmp_path, target):
    backend.reset_for_testing()
    backend.set_backend_type(target)

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            x: pl.Tensor[[10, 32], pl.FP32, pl.TensorView(stride=[1, 10], layout=pl.TensorLayout.DN)],
            out: pl.Out[pl.Tensor[[5, 64], pl.FP32]],
        ):
            result = pl.reshape(x, [5, 64])
            out[0:5, 0:64] = result

    mlir = _generate_default_mlir(Program)
    lines = _get_mlir_lines(mlir)
    assert "rows=16, cols=32" in _single_line(lines, "pto.tload ")
    assert mlir.index("pto.ttrans ") < mlir.index("pto.textract ")
    assert "rows=10, cols=32" in _single_line(lines, "pto.textract ")
    assert "partition_tensor_view<5x64xf32>" in _single_line(lines, "pto.tstore ")
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


@pytest.mark.parametrize("rows", [10, 16])
@pytest.mark.parametrize("other_dn,store_dn", [(True, False), (True, True), (False, False)])
def test_dn_load_branch_result_preserves_layout(rows, other_dn, store_dn):
    """Both arms acquire Vec placement during inference, after the join type was built."""
    dn = ", pl.TensorView(stride=[1, 16], layout=pl.TensorLayout.DN)"
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        x: pl.Tensor[[16, 32], pl.FP32{dn}],
        y: pl.Tensor[[16, 32], pl.FP32{dn if other_dn else ""}],
        flag: pl.Scalar[pl.INDEX],
        out: pl.Out[pl.Tensor[[16, 32], pl.FP32{dn if store_dn else ""}]],
    ):
        if flag < 1:
            a = pl.load(x, [0, 0], [16, 32], valid_shape=[{rows}, 32])
            t = pl.yield_(a)
        else:
            b = pl.load(y, [0, 0], [16, 32], valid_shape=[{rows}, 32])
            t = pl.yield_(b)
        pl.store(t, [0, 0], out)
""")
    mlir = _generate_default_mlir(program)
    store = _single_line(_get_mlir_lines(mlir), "pto.tstore ")
    assert f"partition_tensor_view<{rows}x32xf32>" in store
    assert ("blayout=col_major" if store_dn else "blayout=row_major") in store
    assert mlir.count("pto.ttrans ") == (0 if store_dn else 1)
    if not store_dn:
        # A mixed join converts the DN arm locally. A common DN result stays
        # column-major until the ND store needs it.
        assert (mlir.index("pto.ttrans ") > mlir.index("} else {")) == other_dn


@pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize(
    ("expr", "op", "rows", "cols"),
    [
        ("pl.add(x, y)", "trowexpandadd", 16, 32),
        ("pl.mul(x, y)", "trowexpandmul", 16, 32),
        ("pl.row_min(x)", "trowmin", 16, 1),
        ("pl.row_sum(x)", "trowsum", 16, 1),
        ("pl.col_max(x)", "tcolmax", 1, 32),
        ("pl.col_sum(x)", "tcolsum", 1, 32),
    ],
)
def test_dn_matrix_axis_operations(tmp_path, backend_type, expr, op, rows, cols):
    """Only the matrix changes layout. Coefficients and column results retain their DN axes."""
    backend.reset_for_testing()
    backend.set_backend_type(backend_type)
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        x: pl.Tensor[[16, 32], pl.FP32, pl.TensorView(stride=[1, 16], layout=pl.TensorLayout.DN)],
        y: pl.Tensor[[16, 1], pl.FP32],
        out: pl.Out[pl.Tensor[[{rows}, {cols}], pl.FP32]],
    ):
        a = {expr}
        out[0:{rows}, 0:{cols}] = a
""")
    mlir = _generate_default_mlir(program)
    assert mlir.count("pto.ttrans ") == 1
    operation = _single_line(_get_mlir_lines(mlir), f"pto.{op} ")
    assert "blayout=row_major" in operation.split(">", 1)[0]
    if op.startswith("trow"):
        assert "blayout=col_major" in operation
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


@pytest.mark.parametrize("target", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize(
    ("op", "dtype", "args", "a5_accepts_dn"),
    [
        ("gather", "INT32", "x, y, tmp", True),
        ("xor", "INT16", "x, y, tmp", True),
        ("xors", "INT16", "x, 3, tmp", True),
        ("sels", "FP32", "mask, x, tmp, 1.0", True),
        ("sel", "FP32", "mask, x, y, tmp", False),
        ("rem", "FP32", "x, y, tmp", False),
        ("rems", "FP32", "x, 3.0, tmp", False),
        ("prelu", "FP32", "x, y, tmp", False),
    ],
)
def test_dn_workspace_layout(tmp_path, target, op, dtype, args, a5_accepts_dn):
    """PTOAS can require an ND workspace even if the hardware ignores its contents."""
    backend.reset_for_testing()
    backend.set_backend_type(target)
    other = "y = pl.load(b, [0, 0], [16, 32], target_memory=pl.Mem.Vec)" if "y" in args else ""
    mask = "mask = pl.tile.cmps(x, 0.0)" if "mask" in args else ""
    shape = [96, 16] if op in ("rem", "rems") else [32, 16]
    scratch_dtype = dtype
    if op == "prelu":
        shape, scratch_dtype = [32, 32], "UINT8"
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        a: pl.Tensor[[16, 32], pl.{dtype}],
        b: pl.Tensor[[16, 32], pl.{dtype}],
        out: pl.Out[pl.Tensor[[16, 32], pl.{dtype}]],
    ):
        x = pl.load(a, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
        {other}
        scratch = pl.tile.create({shape}, pl.{scratch_dtype}, target_memory=pl.Mem.Vec)
        tmp = pl.tile.transpose_view(scratch)
        {mask}
        result = pl.tile.{op}({args})
        pl.store(result, [0, 0], out)
""")
    mlir = _generate_default_mlir(program)
    keep_dn = target == BackendType.Ascend950 and a5_accepts_dn
    line = _single_line(_get_mlir_lines(mlir), f"pto.t{op} ")
    assert ("blayout=col_major" in line) == keep_dn
    if keep_dn:
        assert "pto.ttrans " not in mlir
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


@pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("op", ["concat", "mgather"])
def test_custom_vec_operand_layout(tmp_path, backend_type, op):
    """A shared DN operand is materialized once. The GM operand stays in GM."""
    backend.reset_for_testing()
    backend.set_backend_type(backend_type)
    concat = op == "concat"
    expr = "pl.concat(v, v)" if concat else "pl.gather(x, index=v)"
    width = 32 if concat else 16
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        x: pl.Tensor[[1024], pl.INT32],
        idx: pl.Tensor[[16, 32], pl.INT32],
        out: pl.Out[pl.Tensor[[32, {width}], pl.INT32]],
    ):
        t = pl.load(idx, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
        v = pl.tile.transpose_view(t)
        a = {expr}
        {"pl.store(a, [0, 0], out)" if concat else "out[0:32, 0:16] = a"}
""")
    mlir = _generate_default_mlir(program)
    assert mlir.count("pto.ttrans ") == 1
    line = _single_line(_get_mlir_lines(mlir), "pto.tconcat " if concat else "pto.mgather ")
    assert "blayout=col_major" not in line
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


@pytest.mark.parametrize("rows", [8, 10])
@pytest.mark.parametrize("sliced", [False, True])
def test_flat_gather_dn_tensor_indices(tmp_path, rows, sliced):
    """A padded index load must not widen the gather or output window."""
    pitch = 16 if sliced else rows
    index = f"pl.slice(idx, [{rows}, 8], [2, 0])" if sliced else "idx"
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        x: pl.Tensor[[16, 32], pl.FP32],
        idx: pl.Tensor[[{pitch}, 8], pl.INT32, pl.TensorView(stride=[1, {pitch}], layout=pl.TensorLayout.DN)],
        out: pl.Out[pl.Tensor[[{rows}, 8], pl.FP32]],
    ):
        a = pl.gather(x, {index})
        out[0:{rows}, 0:8] = a
""")
    mlir = _generate_default_mlir(program)
    assert mlir.count("pto.ttrans ") == 1
    gather = _single_line(_get_mlir_lines(mlir), "pto.mgather ")
    assert f"rows={rows}, cols=8" in gather and "blayout=col_major" not in gather
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


@pytest.mark.parametrize("source", ["x", "pl.slice(x, [16, 32], [0, 0])", "pl.slice(x, [10, 32], [2, 0])"])
@pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
def test_flat_gather_computed_from_dn_matrix(source, backend_type):
    """A read-only gather can reuse the ND result across index and scratch setup."""
    backend.reset_for_testing()
    backend.set_backend_type(backend_type)
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        x: pl.Tensor[[16, 32], pl.FP32, pl.TensorView(stride=[1, 16], layout=pl.TensorLayout.DN)],
        idx: pl.Tensor[[8, 8], pl.INT32],
        out: pl.Out[pl.Tensor[[8, 8], pl.FP32]],
    ):
        a = pl.gather(pl.abs({source}), idx)
        out[0:8, 0:8] = a
""")
    mlir = _generate_default_mlir(program)
    gather = _single_line(_get_mlir_lines(mlir), "pto.tgather ")
    assert "rows=16, cols=32" in gather and "blayout=col_major" not in gather
    assert mlir.count("pto.ttrans ") == 1
    assert "pto.textract " not in mlir


@pytest.mark.parametrize(
    ("backend_type", "op", "dtype", "result"),
    [
        (BackendType.Ascend950, "quant", "FP32", "INT8"),
        (BackendType.Ascend910, "dequant", "INT16", "FP32"),
        (BackendType.Ascend950, "dequant", "INT16", "FP32"),
    ],
)
def test_dn_quantization_source(tmp_path, backend_type, op, dtype, result):
    """Only the source matrix changes layout. The coefficient columns retain their pitch."""
    backend.reset_for_testing()
    backend.set_backend_type(backend_type)
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        x: pl.Tensor[[16, 64], pl.{dtype}, pl.TensorView(stride=[1, 16], layout=pl.TensorLayout.DN)],
        scale: pl.Tensor[[16, 1], pl.FP32],
        offset: pl.Tensor[[16, 1], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 64], pl.{result}]],
    ):
        a = pl.{op}(x, scale{", offset" if op == "dequant" else ""})
        out[0:16, 0:64] = a
""")
    mlir = _generate_default_mlir(program)
    assert mlir.count("pto.ttrans ") == 1
    operation = _single_line(_get_mlir_lines(mlir), f"pto.t{op} ")
    assert "blayout=row_major" in operation.split(">", 1)[0]
    assert "cols=1," in operation and "blayout=col_major" in operation
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


@pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("sliced", [False, True])
def test_gather_last_dim_dn_matrices(tmp_path, backend_type, sliced):
    """Both DN loads need aligned storage. The gather must process only ten rows."""
    backend.reset_for_testing()
    backend.set_backend_type(backend_type)
    rows = 18 if sliced else 10
    source = "pl.slice(x, [10, 32], [2, 0])" if sliced else "x"
    index = "pl.slice(idx, [10, 8], [2, 0])" if sliced else "idx"
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        x: pl.Tensor[[{rows}, 32], pl.FP32, pl.TensorView(stride=[1, {rows}], layout=pl.TensorLayout.DN)],
        idx: pl.Tensor[[{rows}, 8], pl.INT32, pl.TensorView(stride=[1, {rows}], layout=pl.TensorLayout.DN)],
        out: pl.Out[pl.Tensor[[10, 8], pl.FP32]],
    ):
        a = pl.gather({source}, dim={1 if sliced else -1}, index={index})
        out[0:10, 0:8] = a
""")
    mlir = _generate_default_mlir(program)
    lines = _get_mlir_lines(mlir)
    assert mlir.count("pto.ttrans ") == 2
    assert all("rows=16," in line for line in _find_lines(lines, "pto.tload "))
    assert "blayout=col_major" not in _single_line(lines, "pto.tgather ")
    assert "partition_tensor_view<10x8xf32>" in _single_line(lines, "pto.tstore ")
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


@pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("rows,source", [(1, "x"), (10, "pl.abs(x)")])
def test_gather_last_dim_dn_prefix(tmp_path, backend_type, rows, source):
    """A strided row needs a DN load. A computed source can forward its adjacent ND result."""
    backend.reset_for_testing()
    backend.set_backend_type(backend_type)
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        x: pl.Tensor[[16, 32], pl.FP32, pl.TensorView(stride=[1, 16], layout=pl.TensorLayout.DN)],
        idx: pl.Tensor[[{rows}, 8], pl.INT32],
        out: pl.Out[pl.Tensor[[{rows}, 8], pl.FP32]],
    ):
        a = pl.gather({source}, dim=-1, index=idx)
        out[0:{rows}, 0:8] = a
""")
    mlir = _generate_default_mlir(program)
    assert mlir.count("pto.ttrans ") == 1
    assert "blayout=col_major" not in _single_line(_get_mlir_lines(mlir), "pto.tgather ")
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


@pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("rows", [1, 16])
def test_dn_tile_gather_operands(tmp_path, backend_type, rows):
    """The index has its own layout. A row result must not inherit the DN source layout."""
    backend.reset_for_testing()
    backend.set_backend_type(backend_type)
    index_view = ", pl.TensorView(stride=[1, 16], layout=pl.TensorLayout.DN)" if rows == 16 else ""
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        x: pl.Tensor[[16, 16], pl.FP32, pl.TensorView(stride=[1, 16], layout=pl.TensorLayout.DN)],
        idx: pl.Tensor[[{rows}, 16], pl.INT32{index_view}],
        out: pl.Out[pl.Tensor[[{rows}, 16], pl.FP32]],
    ):
        src = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
        indices = pl.load(idx, [0, 0], [{rows}, 16], target_memory=pl.Mem.Vec)
        tmp = pl.tile.create([{rows}, 16], pl.INT32)
        a = pl.tile.gather(src, indices, tmp)
        pl.store(a, [0, 0], out)
""")
    mlir = _generate_default_mlir(program)
    assert mlir.count("pto.ttrans ") == (2 if rows == 16 else 1)
    gather = _single_line(_get_mlir_lines(mlir), "pto.tgather ")
    assert "blayout=col_major" not in gather
    assert f"rows={rows}, cols=16" in gather.split("outs(")[1]
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


@pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("tensor", [True, False])
def test_explicit_dn_transpose(tmp_path, backend_type, tensor):
    """The row-major copy materializes A.T without allocating a TTRANS scratch tile."""
    backend.reset_for_testing()
    backend.set_backend_type(backend_type)
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        x: pl.Tensor[[16, 32], pl.FP32, pl.TensorView(stride=[1, 16], layout=pl.TensorLayout.DN)],
        out: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
    ):
        {"" if tensor else "src = pl.load(x, [0, 0], [16, 32], target_memory=pl.Mem.Vec)"}
        a = {"pl.transpose(x, 0, 1)" if tensor else "pl.tile.transpose(src, 0, 1)"}
        {"out[0:32, 0:16] = a" if tensor else "pl.store(a, [0, 0], out)"}
""")
    mlir = _generate_default_mlir(program)
    assert "pto.ttrans " not in mlir
    move = _single_line(_get_mlir_lines(mlir), "pto.tmov ")
    assert move.count("rows=32, cols=16") == 2
    assert "blayout=col_major" not in move
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


@pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("cols,pattern", [(2, "P0101"), (2, "P1010"), (4, "P1000")])
def test_dn_gather_mask_single_column(tmp_path, backend_type, cols, pattern):
    """One selected column is contiguous in DN, while the equivalent ND rows are too short."""
    backend.reset_for_testing()
    backend.set_backend_type(backend_type)
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        x: pl.Tensor[[16, {cols}], pl.FP32, pl.TensorView(stride=[1, 16], layout=pl.TensorLayout.DN)],
        out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
    ):
        t = pl.load(x, [0, 0], [16, {cols}], target_memory=pl.Mem.Vec)
        a = pl.tile.gather_mask(t, mask_pattern=pl.tile.MaskPattern.{pattern})
        pl.store(a, [0, 0], out)
""")
    mlir = _generate_default_mlir(program)
    lines = _get_mlir_lines(mlir)
    assert "pto.ttrans " not in mlir
    assert "rows=1, cols=16" in _single_line(lines, "pto.tmov ")
    store = _single_line(lines, "pto.tstore ")
    assert "rows=16, cols=1," in store and "blayout=col_major" in store
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


@pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize(
    "expr,cols,transposes",
    [
        ("pl.tensor.gather_mask(x, mask_pattern=pl.tile.MaskPattern.P0101)", 16, 1),
        (
            "pl.scatter(pl.tensor.gather_mask(x, mask_pattern=pl.tile.MaskPattern.P0101), "
            "mask_pattern=pl.tile.MaskPattern.P1010, dst=x)",
            32,
            2,
        ),
        ("pl.scatter(src, mask_pattern=pl.tile.MaskPattern.P0101, dst=x)", 32, 2),
        ("pl.scatter(x, dim=-1, index=idx, src=src)", 32, 3),
    ],
)
def test_padded_dn_indexed_ops(tmp_path, backend_type, expr, cols, transposes):
    """FP32 DN loads reserve 16 rows, but only ten rows participate in the operation."""
    backend.reset_for_testing()
    backend.set_backend_type(backend_type)
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        x: pl.Tensor[[10, 32], pl.FP32, pl.TensorView(stride=[1, 10], layout=pl.TensorLayout.DN)],
        src: pl.Tensor[[10, 16], pl.FP32, pl.TensorView(stride=[1, 10], layout=pl.TensorLayout.DN)],
        idx: pl.Tensor[[10, 16], pl.INT32, pl.TensorView(stride=[1, 10], layout=pl.TensorLayout.DN)],
        out: pl.Out[pl.Tensor[[10, {cols}], pl.FP32]],
    ):
        a = {expr}
        out[0:10, 0:{cols}] = a
""")
    mlir = _generate_default_mlir(program)
    assert mlir.count("pto.ttrans ") == transposes
    store = _single_line(_get_mlir_lines(mlir), "pto.tstore ")
    assert f"partition_tensor_view<10x{cols}xf32>" in store
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


@pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("rows", [2, 8])
def test_dn_scatter_update_index(tmp_path, backend_type, rows):
    """Flatten exactly rows * 8 indices after converting the physical 8x8 DN load."""
    backend.reset_for_testing()
    backend.set_backend_type(backend_type)
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        x: pl.Tensor[[128, 32], pl.FP32],
        idx: pl.Tensor[[{rows}, 8], pl.INT32, pl.TensorView(stride=[1, {rows}], layout=pl.TensorLayout.DN)],
        src: pl.Tensor[[{rows * 8}, 32], pl.FP32],
        out: pl.Out[pl.Tensor[[128, 32], pl.FP32]],
    ):
        a = pl.scatter_update(x, -2, idx, src)
        out[0:128, 0:32] = a
""")
    mlir = _generate_default_mlir(program)
    lines = _get_mlir_lines(mlir)
    assert "dtype=i32, rows=8, cols=8" in _single_line(lines, "pto.ttrans ")
    assert f"rows={rows * 8}, cols=32" in _single_line(lines, "pto.trowexpandadd ")
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


@pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("compare", [False, True])
def test_dn_gather_mask_and_compare(tmp_path, backend_type, compare):
    """Compare produces a pair of ND tiles. Preserve both tuple projections."""
    backend.reset_for_testing()
    backend.set_backend_type(backend_type)
    operation = (
        "a, c = pl.tile.gather_compare(t, pl.const(0.5, pl.FP32), tmp, cmp_mode='gt', out_cols=64, "
        "count_dtype=pl.INT32)"
        if compare
        else "a = pl.tile.gather_mask(t, mask_pattern=pl.tile.MaskPattern.P0101)"
    )
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        x: pl.Tensor[[16, 64], pl.FP32, pl.TensorView(stride=[1, 16], layout=pl.TensorLayout.DN)],
        out: pl.Out[pl.Tensor[[16, {64 if compare else 32}], pl.{"INT32" if compare else "FP32"}]],
        counts: pl.Out[pl.Tensor[[1, 16], pl.INT32]],
    ):
        t = pl.load(x, [0, 0], [16, 64], target_memory=pl.Mem.Vec)
        {"tmp = pl.tile.create([1, 8192], pl.UINT8)" if compare else ""}
        {operation}
        pl.store(a, [0, 0], out)
        {"pl.store(c, [0, 0], counts)" if compare else ""}
""")
    mlir = _generate_default_mlir(program)
    lines = _get_mlir_lines(mlir)
    assert mlir.count("pto.ttrans ") == 1
    assert "blayout=col_major" not in _single_line(lines, "pto.tgather ")
    assert len(_find_lines(lines, "pto.tstore ")) == (2 if compare else 1)
    # PTOAS on A5 requires unsigned compare outputs, even for an ND input.
    if find_ptoas_binary() is not None and (not compare or backend_type == BackendType.Ascend910):
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


@pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("mask", [False, True])
def test_dn_scatter_reuses_converted_destination(tmp_path, backend_type, mask):
    """The scatter must write into the same ND tile produced by the destination repair."""
    backend.reset_for_testing()
    backend.set_backend_type(backend_type)
    operation = (
        "pl.tile.scatter_mask(dst, src, mask_pattern=pl.tile.MaskPattern.P0101)"
        if mask
        else "pl.tile.scatter(dst, src, index)"
    )
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        x: pl.Tensor[[16, 32], pl.FP32, pl.TensorView(stride=[1, 16], layout=pl.TensorLayout.DN)],
        y: pl.Tensor[[16, 16], pl.FP32, pl.TensorView(stride=[1, 16], layout=pl.TensorLayout.DN)],
        idx: pl.Tensor[[16, 16], pl.INT32, pl.TensorView(stride=[1, 16], layout=pl.TensorLayout.DN)],
        out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
    ):
        dst = pl.load(x, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
        src = pl.load(y, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
        {"index = pl.load(idx, [0, 0], [16, 16], target_memory=pl.Mem.Vec)" if not mask else ""}
        a = {operation}
        pl.store(a, [0, 0], out)
""")
    mlir = _generate_default_mlir(program)
    lines = _get_mlir_lines(mlir)
    scatter = _single_line(lines, "pto.tscatter ")
    assert "blayout=col_major" not in scatter
    assert mlir.count("pto.ttrans ") == (2 if mask else 3)
    dst = scatter.split("outs(", 1)[1].split(" :", 1)[0]
    assert any(f"outs({dst} :" in line for line in _find_lines(lines, "pto.ttrans "))
    assert f"ins({dst} :" in _single_line(lines, "pto.tstore ")
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


def test_dn_tile_scalar_offsets_use_physical_rows():
    """Constant and dynamic coordinates use the padded pitch for both reads and writes."""

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            x: pl.Tensor[[10, 32], pl.FP32, pl.TensorView(stride=[1, 10], layout=pl.TensorLayout.DN)],
            row: pl.Scalar[pl.INDEX],
            col: pl.Scalar[pl.INDEX],
            out: pl.Out[
                pl.Tensor[[10, 32], pl.FP32, pl.TensorView(stride=[1, 10], layout=pl.TensorLayout.DN)]
            ],
        ):
            a = pl.tile.load(x, [0, 0], [16, 32], valid_shape=[10, 32])
            value = pl.tile.read(a, [1, 0])
            pl.tile.write(a, [0, 1], value)
            other = pl.tile.read(a, [row, col])
            pl.tile.write(a, [col, row], other)
            pl.store(a, [0, 0], out)

    mlir = _generate_default_mlir(Program)
    assert re.search(r"pto.tgetval ins\(%\w+, %c1_index :", mlir)
    assert "pto.tsetval ins(%c16_index," in mlir
    for first, second, op in [("arg3", "arg2", "tgetval"), ("arg2", "arg3", "tsetval")]:
        product = re.search(rf"(%\w+) = arith.muli %{first}, %c16_index : index", mlir)
        assert product, mlir
        offset = re.search(rf"(%\w+) = arith.addi {product[1]}, %{second} : index", mlir)
        assert offset, mlir
        assert any(offset[1] in line for line in mlir.splitlines() if f"pto.{op} " in line)
    assert "pto.ttrans " not in mlir


@pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("expr", ["pl.abs(x)", "pl.slice(x, [10, 32], [0, 0])", "pl.add(x, y)"])
def test_dn_tensor_load_pads_only_physical_rows(tmp_path, backend_type, expr):
    backend.reset_for_testing()
    backend.set_backend_type(backend_type)
    program = pl.parse_program(f"""
import pypto.language as pl

@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        x: pl.Tensor[[10, 32], pl.FP32, pl.TensorView(stride=[1, 10], layout=pl.TensorLayout.DN)],
        y: pl.Tensor[[10, 32], pl.FP32],
        out: pl.Out[pl.Tensor[[10, 32], pl.FP32]],
    ):
        result = {expr}
        out[0:10, 0:32] = result
""")
    mlir = _generate_default_mlir(program)
    lines = _get_mlir_lines(mlir)
    load = _single_line(_find_lines(lines, "blayout=col_major"), "pto.tload ")
    assert "rows=16, cols=32" in load
    for line in (load, _single_line(lines, "pto.tstore ")):
        assert "partition_tensor_view<10x32xf32>" in line
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


def test_dn_explicit_tile_load_requires_aligned_rows():
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            x: pl.Tensor[[10, 32], pl.FP32, pl.TensorView(stride=[1, 10], layout=pl.TensorLayout.DN)],
            out: pl.Out[pl.Tensor[[10, 32], pl.FP32]],
        ):
            a = pl.tile.load(x, [0, 0], [10, 32], target_memory=pl.Mem.Vec)
            pl.store(a, [0, 0], out)

    with pytest.raises(ValueError, match="DN Vec tile.load.*divisible by 8.*valid_shape"):
        _generate_default_mlir(Program)


@pytest.mark.parametrize(("dtype", "pto_type"), [("FP8E4M3FN", "f8E4M3FN"), ("FP8E5M2", "f8E5M2")])
@pytest.mark.parametrize("to_dn", [False, True])
def test_fp8_vec_layout_conversion_uses_byte_transpose(tmp_path, dtype, pto_type, to_dn):
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    shape = [32, 64] if to_dn else [64, 32]
    view = ", pl.TensorView(stride=[1, 32], layout=pl.TensorLayout.DN)" if to_dn else ""
    program = pl.parse_program(f"""
import pypto.language as pl

@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(x: pl.Tensor[[32, 64], pl.{dtype}], out: pl.Out[pl.Tensor[{shape}, pl.{dtype}{view}]]):
        a = pl.tile.load(x, [0, 0], [32, 64])
        pl.store({"a" if to_dn else "pl.tile.transpose_view(a)"}, [0, 0], out)
""")
    mlir = _generate_default_mlir(program)
    lines = _get_mlir_lines(mlir)
    assert _single_line(lines, "pto.ttrans ").count("dtype=i8,") == 3
    assert f"dtype={pto_type}," in _single_line(lines, "pto.tstore ")
    assert "pto.tcvt " not in mlir and "pto.tmov " not in mlir
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


@pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize(
    ("layout", "row_stride", "col_stride"),
    [(pl.TensorLayout.ND, 16, 1), (pl.TensorLayout.DN, 1, 32)],
)
def test_pto_codegen_flat_unary_chain(backend_type, layout, row_stride, col_stride):
    """Only the input and, for a DN destination, the output require a physical transpose."""
    backend.reset_for_testing()
    backend.set_backend_type(backend_type)

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            x: pl.Tensor[[16, 32], pl.FP32],
            out: pl.Out[
                pl.Tensor[[32, 16], pl.FP32, pl.TensorView(stride=[row_stride, col_stride], layout=layout)]
            ],
        ):
            t = pl.load(x, [0, 0], [16, 32])
            v = pl.tile.transpose_view(t)
            b = pl.exp(v)
            c = pl.sqrt(b)
            d = pl.abs(c)
            pl.store(d, [0, 0], out)

    mlir = _generate_default_mlir(Program)
    expected = ["ttrans", "texp", "tsqrt", "tabs"]
    if layout == pl.TensorLayout.DN:
        expected.append("ttrans")
    assert re.findall(r"pto\.(ttrans|tmov|texp|tsqrt|tabs) ", mlir) == expected


def test_gm_slot_buffer_regions_do_not_overlap_across_pipes():
    """A second frontend pipe starts past the first pipe's FULL footprint.

    PrepareGMSlotBufferLayout must advance by rings * slots * slot_size, the same rule
    ComputeGMPipeWorkspaceElements uses to size the workspace. Pipe 0 here is bidirectional
    (two rings) *and* carries an explicit slot_num, so a layout that counted one ring, or
    that ignored slot_num, hands pipe 1 an addptr pointing inside pipe 0's region.
    """
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)

    @pl.program
    class TwoPipeProgram:
        @pl.function(type=pl.FunctionType.AIC)
        def cube(
            self,
            q: pl.Tensor[[16, 16], pl.FP32],
            __gm_pipe_buffer: pl.Out[pl.Tensor[[6144], pl.FP32]],
        ):
            c2v_peer_0 = pl.import_peer_buffer(name="p0_c2v", peer_func="vector")
            v2c_buf_0 = pl.reserve_buffer(name="p0_v2c", size=8192, base=0x1000)
            pl.aic_initialize_pipe(c2v_peer_0, v2c_buf_0, dir_mask=3, slot_size=1024, slot_num=8, id=0)
            c2v_peer_1 = pl.import_peer_buffer(name="p1_c2v", peer_func="vector")
            pl.aic_initialize_pipe(c2v_peer_1, pl.const(0, pl.INT32), dir_mask=1, slot_size=1024, id=1)
            tile = pl.load(q, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat)
            pl.tpush_to_aiv(tile, split=0, id=0)
            pl.tpush_to_aiv(tile, split=0, id=1)

        @pl.function(type=pl.FunctionType.AIV)
        def vector(
            self,
            out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            __gm_pipe_buffer: pl.Out[pl.Tensor[[6144], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            c2v_buf_0 = pl.reserve_buffer(name="p0_c2v", size=8192, base=0x2000)
            v2c_peer_0 = pl.import_peer_buffer(name="p0_v2c", peer_func="cube")
            pl.aiv_initialize_pipe(c2v_buf_0, v2c_peer_0, dir_mask=3, slot_size=1024, slot_num=8, id=0)
            c2v_buf_1 = pl.reserve_buffer(name="p1_c2v", size=8192, base=0x6000)
            pl.aiv_initialize_pipe(c2v_buf_1, pl.const(0, pl.INT32), dir_mask=1, slot_size=1024, id=1)
            t0 = pl.tpop_from_aic(shape=[16, 16], dtype=pl.FP32, split=0, id=0)
            pl.tfree_to_aic(t0, split=0, id=0)
            t1 = pl.tpop_from_aic(shape=[16, 16], dtype=pl.FP32, split=0, id=1)
            pl.tfree_to_aic(t1, split=0, id=1)
            return pl.store(t1, [0, 0], out)

    mlir_code = _generate_mlir(TwoPipeProgram)
    addptrs = [line for line in _get_mlir_lines(mlir_code) if "pto.addptr" in line]

    # Pipe 0 sits at offset 0 (no addptr); pipe 1 starts after it, on both cores.
    assert len(addptrs) == 2, f"Expected one GM pipe region addptr per core. Generated code:\n{mlir_code}"
    # 2 rings * 8 slots * 1024 B = 16384 B = 4096 f32 elements. One ring would put pipe 1 at
    # 2048, and ignoring slot_num as well would put it at 1024 — both inside pipe 0's region.
    for line in addptrs:
        assert "%c4096_index" in line, f"Pipe 1 must start past pipe 0's full two-ring footprint, got: {line}"


def test_annotated_scalar_index_expression_stores_an_i32_value():
    """An INT32-annotated scalar over an INDEX expression emits type-consistent MLIR.

    Before #2779 was fixed the parser bound ``Var[INT32]`` to an INDEX-typed RHS,
    and this emitter — dispatching on the Var's IR dtype — concluded no cast was
    needed and fed the ``index`` SSA value straight into the ``i32`` operand of
    ``pto.store_scalar``. PTOAS then rejected the module with ``use of value '%2'
    expects different type than prior uses: 'i32' vs 'index'``, naming neither the
    variable nor the user's line. Assert the def/use types agree instead.
    """

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def k(self, out: pl.Out[pl.Tensor[[1, 1], pl.INT32]]) -> pl.Tensor[[1, 1], pl.INT32]:
            for i in pl.range(4):
                v: pl.Scalar[pl.INT32] = pl.cast(i, pl.INT32) + 1
                pl.write(out, [0, 0], v)
            return out

    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    lines = _get_mlir_lines(_generate_default_mlir(Prog))

    store = _single_line(lines, "pto.store ", startswith=True)
    operand = store.split()[1].rstrip(",")
    defs = {line.split(" = ", 1)[0].strip(): line for line in lines if " = " in line}
    assert operand in defs, f"stored value {operand} has no definition: {store}"
    definition = defs[operand].split(" loc(")[0]
    assert definition.endswith(": index to i32"), (
        f"value stored into an i32 pointer must be defined as i32, got: {definition}"
    )


@pytest.mark.parametrize("namespace", ["tile", "tensor"])
@pytest.mark.parametrize("op", ["get_block_idx", "get_block_num", "get_subblock_idx"])
def test_annotated_index_call_stores_an_i32_value(namespace, op):
    """Identity calls must convert their INDEX result before an INT32 store."""
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def k(self, out: pl.Out[pl.Tensor[[1, 1], pl.INT32]]) -> pl.Tensor[[1, 1], pl.INT32]:
        v: pl.Scalar[pl.INT32] = pl.{namespace}.{op}()
        pl.write(out, [0, 0], v)
        return out
""")
    lines = _get_mlir_lines(_generate_default_mlir(program))
    store = _single_line(lines, "pto.store ", startswith=True)
    operand = store.split()[1].rstrip(",")
    definitions = {line.split(" = ", 1)[0]: line for line in lines if " = " in line}
    assert definitions[operand].split(" loc(")[0].endswith(": index to i32")


@pytest.mark.parametrize("compound", [False, True])
def test_explicit_shape_scalar_is_forwarded_once(compound):
    """A scalar used in both shape and body is one ABI slot, even for lossy shapes."""
    span = ir.Span.unknown()
    b = ir.Var("b", ir.ScalarType(DataType.INDEX), span)
    extent = ir.floordiv(b, ir.ConstInt(5, DataType.INDEX, span), span) if compound else b
    ty = ir.TensorType([extent, ir.ConstInt(16, DataType.INDEX, span)], DataType.FP32)
    work = ir.Var("work", ty, span)
    read = tile.load(work, [0, 0], [1, 16], target_memory=ir.MemorySpace.Vec)
    value = ir.Var("value", read.type, span)
    result = ir.Var("result", ty, span)
    body = ir.SeqStmts(
        [
            ir.AssignStmt(value, read, span),
            ir.AssignStmt(result, tile.store(value, [0, b - b], work), span),
            ir.ReturnStmt([result], span),
        ],
        span,
    )
    func = ir.Function("shape_scalar", [b, work], [ty], body, span, ir.FunctionType.InCore)
    mlir = _generate_mlir(ir.Program([func], "ExplicitShapeScalar", span))
    signature = _single_line(_get_mlir_lines(mlir), "func.func @shape_scalar")
    assert signature.count("%arg") == 2, signature
    unpacking, names = _generate_arg_unpacking(func)
    assert names == ["work", "b"]
    assert "b_conv.u64 = args[1]" in unpacking
    assert "Extract dynamic dim" not in unpacking
    assert "arith.subi %arg1, %arg1" in mlir


@pytest.mark.parametrize("platform", ["a2a3", "a5"])
def test_compound_internal_tensor_scope_compiles(tmp_path, platform):
    """#3137: B/T must cross the boundary although only work's type uses them."""
    backend.reset_for_testing()
    B = pl.dynamic("COMPOUND_B")
    T = pl.dynamic("COMPOUND_T")

    @pl.program
    class Repro:
        @pl.function(type=pl.FunctionType.Opaque)
        def main(self, src: pl.Tensor[[B, T], pl.FP32], out: pl.Out[pl.Tensor[[1, 16], pl.FP32]]):
            b = pl.tensor.dim(src, 0)
            t = pl.tensor.dim(src, 1)
            work = pl.create_tensor([(b + 15) // 16 * 16 + t * 4, 16], dtype=pl.FP32)
            with pl.spmd(1):
                worker = pl.tile.get_block_idx()
                value = pl.tile.full([1, 16], dtype=pl.FP32, value=0.0)
                pl.store(value, [worker, 0], work)
                copied = pl.load(work, [worker, 0], [1, 16])
                pl.store(copied, [worker, 0], out)

    ir.compile(
        Repro,
        output_dir=str(tmp_path),
        platform=platform,
        dump_passes=True,
        skip_ptoas=find_ptoas_binary() is None,
    )
    kernels = list((tmp_path / "kernels").rglob("*.cpp"))
    if find_ptoas_binary() is not None:
        assert kernels
        wrapper = "\n".join(path.read_text() for path in kernels)
        assert "COMPOUND_B_conv.u64 = args[2]" in wrapper
        assert "COMPOUND_T_conv.u64 = args[3]" in wrapper
        assert "Extract dynamic dim: COMPOUND_" not in wrapper
    orch = (tmp_path / "orchestration" / "main.cpp").read_text()
    assert ".add_scalar(COMPOUND_B)" in orch
    assert ".add_scalar(COMPOUND_T)" in orch


@pytest.mark.parametrize("kind,limit", [("tensor", 32), ("scalar", 16)])
@pytest.mark.parametrize("overflow", [False, True])
def test_wrapper_diagnoses_runtime_payload_capacity(kind, limit, overflow):
    """Additional captured symbols must fail compilation instead of overrunning dispatch storage."""
    span = ir.Span.unknown()
    ty = ir.TensorType([1, 16], DataType.FP32) if kind == "tensor" else ir.ScalarType(DataType.INDEX)
    params = [ir.Var(f"arg{i}", ty, span) for i in range(limit + int(overflow))]
    func = ir.Function("capacity", params, [], ir.ReturnStmt([], span), span, ir.FunctionType.InCore)
    if overflow:
        with pytest.raises(ValueError, match=f"{kind} arguments.*at most {limit}"):
            _generate_arg_unpacking(func)
    else:
        _, names = _generate_arg_unpacking(func)
        assert len(names) == limit


@pytest.mark.parametrize("extent", ["B * 2", "2 * B", "B + 2", "2 + B", "B - 2", "32 - B"])
@pytest.mark.parametrize("scope", ["pl.spmd(1)", "pl.at(level=pl.Level.CORE_GROUP)"])
def test_outline_preserves_shape_only_affine_extraction(tmp_path, extent, scope):
    """Shape-only B has no orch scalar binding; the wrapper must recover it."""
    backend.reset_for_testing()
    program = pl.parse(f"""import pypto.language as pl
B = pl.dynamic("B")
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.Opaque)
    def main(
        self,
        x: pl.Tensor[[{extent}, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
    ) -> pl.Tensor[[1, 16], pl.FP32]:
        with {scope}:
            worker = pl.tile.get_block_idx()
            value = pl.load(x, [worker, 0], [1, 16])
            out = pl.store(value, [worker, 0], out)
        return out
""")
    assert isinstance(program, ir.Program)
    compiled = ir.compile(program, output_dir=str(tmp_path), skip_ptoas=True)
    assert compiled is not None
    orch = (tmp_path / "orchestration" / "main.cpp").read_text()
    assert ".add_scalar(B)" not in orch
    # Check the ABI extractor independently of assembler availability.
    lowered = _run_default_passes(program)
    kernels = [func for func in lowered.functions.values() if ir.is_incore_type(func.func_type)]
    assert len(kernels) == 1
    unpacking, names = _generate_arg_unpacking(kernels[0])
    assert "Extract dynamic dim: B" in unpacking
    assert names[-1] == "B"


@pytest.mark.parametrize("extent", ["B // 5", "B * B", "(B + 15) // 16 * 16 + T * 4"])
@pytest.mark.parametrize("scope", ["pl.spmd(1)", "pl.at(level=pl.Level.CORE_GROUP)"])
def test_outline_rejects_unbound_noninvertible_shape(tmp_path, extent, scope):
    """A type-only symbol must not become an undeclared orchestration scalar."""
    backend.reset_for_testing()
    program = pl.parse(f"""import pypto.language as pl
B = pl.dynamic("B")
T = pl.dynamic("T")
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.Opaque)
    def main(self, x: pl.Tensor[[{extent}, 16], pl.FP32]):
        with {scope}:
            worker = pl.tile.get_block_idx()
            value = pl.tile.full([1, 16], dtype=pl.FP32, value=0.0)
            x = pl.store(value, [worker, 0], x)
        return x
""")
    assert isinstance(program, ir.Program)
    with pytest.raises(ValueError, match="B.*no caller-side runtime binding"):
        ir.compile(program, output_dir=str(tmp_path), skip_ptoas=True)


@pytest.mark.parametrize("binding", ["B: pl.Scalar[pl.INDEX]", "source: pl.Tensor[[B, 16], pl.FP32]"])
@pytest.mark.parametrize("scope", ["pl.spmd(1)", "pl.at(level=pl.Level.CORE_GROUP)"])
def test_outline_captures_noninvertible_shape_with_runtime_binding(tmp_path, binding, scope):
    """A scalar parameter or unused bare-dimension parameter supplies the value."""
    backend.reset_for_testing()
    program = pl.parse(f"""import pypto.language as pl
B = pl.dynamic("B")
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.Opaque)
    def main(self, {binding}, x: pl.Tensor[[B // 5, 16], pl.FP32]):
        with {scope}:
            worker = pl.tile.get_block_idx()
            value = pl.tile.full([1, 16], dtype=pl.FP32, value=0.0)
            x = pl.store(value, [worker, 0], x)
        return x
""")
    assert isinstance(program, ir.Program)
    ir.compile(program, output_dir=str(tmp_path), skip_ptoas=True)
    orch = (tmp_path / "orchestration" / "main.cpp").read_text()
    assert ".add_scalar(B)" in orch
    assert "int64_t B =" in orch


def test_embedded_helper_forward_declaration_matches_definition():
    source = "AICORE void helper(int32_t);\nAICORE void helper(int32_t n) {}"
    result = _preprocess_ptoas_output(source)
    assert result.count("static __aicore__ void helper") == 2


def test_external_vpto_declaration_keeps_linkage():
    source = (
        'extern "C" AICORE void run_vf(__ubuf__ float*, int32_t);\n'
        'extern "C" __global__ AICORE void kernel(float* p) { run_vf(nullptr, 0); }'
    )
    result = _preprocess_ptoas_output(source)
    assert 'extern "C" __aicore__ void run_vf(__ubuf__ float*, int32_t);' in result
    assert "static __aicore__ void kernel(float* p) {" in result
    assert "static __aicore__ void run_vf" not in result


def test_tile_adapter_existing_static_qualifier_is_preserved_once():
    source = (
        'extern "C" AICORE void run_vf(__ubuf__ float*, int32_t);\n'
        "static AICORE void adapter(Tile tile, int32_t n) { run_vf(tile.data(), n); }"
    )
    result = _preprocess_ptoas_output(source)
    assert "static static" not in result
    assert "static __aicore__ void adapter(" in result
    assert 'extern "C" __aicore__ void run_vf(' in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
