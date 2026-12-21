# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""
910 PTO Backend: Block-level Operations Codegen Test.

This test validates code generation for all supported tile-level operations
(Tile-Tile and Tile-Scalar) in the 910 PTO backend. It creates kernels for
each operation type, compiles them through the PassManager and PTOCodegen,
and verifies the generated orchestration code.
"""

import re
import subprocess
import textwrap
import warnings

import pypto
import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from _pto_loc_common import strip_loc
from pypto import DataType, backend, codegen, ir, passes
from pypto.backend import BackendType, pto_backend
from pypto.backend._ptoas_locate import check_ptoas_version, find_ptoas_binary
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.language.diagnostics import InvalidOperationError

# ============================================================================
# Operation to PTO API Mapping
# ============================================================================

# Mapping from kernel operation name to expected PTO API call
BINARY_TILE_TILE_OPS = {
    "add": "pto.tadd",
    "sub": "pto.tsub",
    "mul": "pto.tmul",
    "div": "pto.tdiv",
    "maximum": "pto.tmax",
    "minimum": "pto.tmin",
}

UNARY_TILE_OPS = {
    "neg": "pto.tneg",
    "exp": "pto.texp",
    "sqrt": "pto.tsqrt",
    "rsqrt": "pto.trsqrt",
    "recip": "pto.trecip",
    "log": "pto.tlog",
    "abs": "pto.tabs",
    "relu": "pto.trelu",
}

TILE_SCALAR_OPS = {
    "adds": "pto.tadds",
    "subs": "pto.tsubs",
    "muls": "pto.tmuls",
    "divs": "pto.tdivs",
}

COMPARISON_OPS = {
    "cmp": "pto.tcmp",
}

MATMUL_OPS = {
    "matmul": "pto.tmatmul",
    "matmul_acc": "pto.tmatmul.acc",
}


# ============================================================================
# Helper Functions for Validation
# ============================================================================


def get_operation_category(kernel_name: str) -> str:
    """Determine operation category from kernel name.

    Args:
        kernel_name: Kernel function name (e.g., "kernel_add", "kernel_neg").

    Returns:
        Operation category: "binary_tile_tile", "unary_tile", "tile_scalar", "comparison", or "matmul".

    Raises:
        ValueError: If operation is not recognized.
    """
    # Remove "kernel_" prefix to get operation name
    if not kernel_name.startswith("kernel_"):
        raise ValueError(f"Invalid kernel name format: {kernel_name}")

    op_name = kernel_name[7:]  # Strip "kernel_" prefix

    if op_name in BINARY_TILE_TILE_OPS:
        return "binary_tile_tile"
    elif op_name in UNARY_TILE_OPS:
        return "unary_tile"
    elif op_name in TILE_SCALAR_OPS:
        return "tile_scalar"
    elif op_name in COMPARISON_OPS:
        return "comparison"
    elif op_name in MATMUL_OPS:
        return "matmul"
    else:
        raise ValueError(f"Unknown operation: {op_name}")


def get_expected_pto_api(kernel_name: str) -> str:
    """Get expected PTO API call for a kernel.

    Args:
        kernel_name: Kernel function name (e.g., "kernel_add", "kernel_neg").

    Returns:
        Expected PTO API name (e.g., "pto.tadd", "pto.tneg").

    Raises:
        ValueError: If operation is not recognized.
    """
    op_name = kernel_name[7:]  # Strip "kernel_" prefix

    # Check all operation mappings
    all_ops = {**BINARY_TILE_TILE_OPS, **UNARY_TILE_OPS, **TILE_SCALAR_OPS, **COMPARISON_OPS, **MATMUL_OPS}

    if op_name not in all_ops:
        raise ValueError(f"Unknown operation: {op_name}")

    return all_ops[op_name]


def validate_kernel_codegen(kernel_name: str, mlir_code: str) -> None:
    """Validate that kernel generates correct PTO API calls.

    Args:
        kernel_name: Kernel function name (e.g., "kernel_add").
        mlir_code: Generated MLIR code string.

    Raises:
        AssertionError: If validation fails.
    """
    category = get_operation_category(kernel_name)
    expected_api = get_expected_pto_api(kernel_name)

    # Validate expected PTO API is present
    assert expected_api in mlir_code, f"Kernel {kernel_name} should generate {expected_api} call"

    # Validate memory operations are present
    assert "pto.tload" in mlir_code, f"Kernel {kernel_name} should contain pto.tload operation"
    assert "pto.tstore" in mlir_code, f"Kernel {kernel_name} should contain pto.tstore operation"
    assert "pto.partition_view" in mlir_code, (
        f"Kernel {kernel_name} should contain pto.partition_view operation"
    )

    # Category-specific validations
    if category == "binary_tile_tile":
        # Binary ops should load two tiles
        tload_count = mlir_code.count("pto.tload")
        assert tload_count >= 2, (
            f"Binary tile-tile op {kernel_name} should have at least 2 tload operations, got {tload_count}"
        )

    elif category == "unary_tile":
        # Unary ops should load one tile
        tload_count = mlir_code.count("pto.tload")
        assert tload_count >= 1, (
            f"Unary tile op {kernel_name} should have at least 1 tload operation, got {tload_count}"
        )

    elif category == "tile_scalar":
        # Tile-scalar ops should load one tile (scalar is a parameter)
        tload_count = mlir_code.count("pto.tload")
        assert tload_count >= 1, (
            f"Tile-scalar op {kernel_name} should have at least 1 tload operation, got {tload_count}"
        )

    elif category == "comparison":
        # Comparison ops should load two tiles
        tload_count = mlir_code.count("pto.tload")
        assert tload_count >= 2, (
            f"Comparison op {kernel_name} should have at least 2 tload operations, got {tload_count}"
        )


@pl.program
class BlockOperationsTest:
    """Test program containing kernels for all supported tile-level operations."""

    # Tile-Tile Binary Operations

    @pl.function(type=pl.FunctionType.InCore)
    def kernel_add(
        self,
        lhs: pl.Tensor[[16, 16], pl.FP32],
        rhs: pl.Tensor[[16, 16], pl.FP32],
        output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        """Element-wise addition: output = lhs + rhs."""
        lhs_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(lhs, [0, 0], [16, 16])
        rhs_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(rhs, [0, 0], [16, 16])
        result_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.add(lhs_tile, rhs_tile)
        updated_output: pl.Tensor[[16, 16], pl.FP32] = pl.store(result_tile, [0, 0], output)
        return updated_output

    @pl.function(type=pl.FunctionType.InCore)
    def kernel_sub(
        self,
        lhs: pl.Tensor[[16, 16], pl.FP32],
        rhs: pl.Tensor[[16, 16], pl.FP32],
        output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        """Element-wise subtraction: output = lhs - rhs."""
        lhs_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(lhs, [0, 0], [16, 16])
        rhs_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(rhs, [0, 0], [16, 16])
        result_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.sub(lhs_tile, rhs_tile)
        updated_output: pl.Tensor[[16, 16], pl.FP32] = pl.store(result_tile, [0, 0], output)
        return updated_output

    @pl.function(type=pl.FunctionType.InCore)
    def kernel_mul(
        self,
        lhs: pl.Tensor[[16, 16], pl.FP32],
        rhs: pl.Tensor[[16, 16], pl.FP32],
        output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        """Element-wise multiplication: output = lhs * rhs."""
        lhs_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(lhs, [0, 0], [16, 16])
        rhs_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(rhs, [0, 0], [16, 16])
        result_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.mul(lhs_tile, rhs_tile)
        updated_output: pl.Tensor[[16, 16], pl.FP32] = pl.store(result_tile, [0, 0], output)
        return updated_output

    @pl.function(type=pl.FunctionType.InCore)
    def kernel_div(
        self,
        lhs: pl.Tensor[[16, 16], pl.FP32],
        rhs: pl.Tensor[[16, 16], pl.FP32],
        output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        """Element-wise division: output = lhs / rhs."""
        lhs_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(lhs, [0, 0], [16, 16])
        rhs_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(rhs, [0, 0], [16, 16])
        result_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.div(lhs_tile, rhs_tile)
        updated_output: pl.Tensor[[16, 16], pl.FP32] = pl.store(result_tile, [0, 0], output)
        return updated_output

    # Tile-Scalar Binary Operations

    @pl.function(type=pl.FunctionType.InCore)
    def kernel_adds(
        self,
        tensor: pl.Tensor[[16, 16], pl.FP32],
        scalar: pl.Scalar[pl.FP32],
        output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        """Element-wise scalar addition: output = tensor + scalar."""
        tensor_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(tensor, [0, 0], [16, 16])
        result_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.adds(tensor_tile, scalar)
        updated_output: pl.Tensor[[16, 16], pl.FP32] = pl.store(result_tile, [0, 0], output)
        return updated_output

    @pl.function(type=pl.FunctionType.InCore)
    def kernel_subs(
        self,
        tensor: pl.Tensor[[16, 16], pl.FP32],
        scalar: pl.Scalar[pl.FP32],
        output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        """Element-wise scalar subtraction: output = tensor - scalar."""
        tensor_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(tensor, [0, 0], [16, 16])
        result_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.subs(tensor_tile, scalar)
        updated_output: pl.Tensor[[16, 16], pl.FP32] = pl.store(result_tile, [0, 0], output)
        return updated_output

    @pl.function(type=pl.FunctionType.InCore)
    def kernel_muls(
        self,
        tensor: pl.Tensor[[16, 16], pl.FP32],
        scalar: pl.Scalar[pl.FP32],
        output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        """Element-wise scalar multiplication: output = tensor * scalar."""
        tensor_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(tensor, [0, 0], [16, 16])
        result_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.muls(tensor_tile, scalar)
        updated_output: pl.Tensor[[16, 16], pl.FP32] = pl.store(result_tile, [0, 0], output)
        return updated_output

    @pl.function(type=pl.FunctionType.InCore)
    def kernel_divs(
        self,
        tensor: pl.Tensor[[16, 16], pl.FP32],
        scalar: pl.Scalar[pl.FP32],
        output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        """Element-wise scalar division: output = tensor / scalar."""
        tensor_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(tensor, [0, 0], [16, 16])
        result_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.divs(tensor_tile, scalar)
        updated_output: pl.Tensor[[16, 16], pl.FP32] = pl.store(result_tile, [0, 0], output)
        return updated_output

    # Unary Operations

    @pl.function(type=pl.FunctionType.InCore)
    def kernel_neg(
        self,
        input_tensor: pl.Tensor[[16, 16], pl.FP32],
        output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        """Element-wise negation: output = -input."""
        input_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(input_tensor, [0, 0], [16, 16])
        result_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.neg(input_tile)
        updated_output: pl.Tensor[[16, 16], pl.FP32] = pl.store(result_tile, [0, 0], output)
        return updated_output

    @pl.function(type=pl.FunctionType.InCore)
    def kernel_exp(
        self,
        input_tensor: pl.Tensor[[16, 16], pl.FP32],
        output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        """Element-wise exponential: output = exp(input)."""
        input_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(input_tensor, [0, 0], [16, 16])
        result_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.exp(input_tile)
        updated_output: pl.Tensor[[16, 16], pl.FP32] = pl.store(result_tile, [0, 0], output)
        return updated_output

    @pl.function(type=pl.FunctionType.InCore)
    def kernel_sqrt(
        self,
        input_tensor: pl.Tensor[[16, 16], pl.FP32],
        output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        """Element-wise square root: output = sqrt(input)."""
        input_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(input_tensor, [0, 0], [16, 16])
        result_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.sqrt(input_tile)
        updated_output: pl.Tensor[[16, 16], pl.FP32] = pl.store(result_tile, [0, 0], output)
        return updated_output

    @pl.function(type=pl.FunctionType.InCore)
    def kernel_rsqrt(
        self,
        input_tensor: pl.Tensor[[16, 16], pl.FP32],
        output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        """Element-wise reciprocal square root: output = 1/sqrt(input)."""
        input_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(input_tensor, [0, 0], [16, 16])
        result_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.rsqrt(input_tile)
        updated_output: pl.Tensor[[16, 16], pl.FP32] = pl.store(result_tile, [0, 0], output)
        return updated_output

    @pl.function(type=pl.FunctionType.InCore)
    def kernel_recip(
        self,
        input_tensor: pl.Tensor[[16, 16], pl.FP32],
        output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        """Element-wise reciprocal: output = 1/input."""
        input_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(input_tensor, [0, 0], [16, 16])
        result_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.recip(input_tile)
        updated_output: pl.Tensor[[16, 16], pl.FP32] = pl.store(result_tile, [0, 0], output)
        return updated_output

    @pl.function(type=pl.FunctionType.InCore)
    def kernel_log(
        self,
        input_tensor: pl.Tensor[[16, 16], pl.FP32],
        output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        """Element-wise natural logarithm: output = log(input)."""
        input_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(input_tensor, [0, 0], [16, 16])
        result_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.log(input_tile)
        updated_output: pl.Tensor[[16, 16], pl.FP32] = pl.store(result_tile, [0, 0], output)
        return updated_output

    @pl.function(type=pl.FunctionType.InCore)
    def kernel_abs(
        self,
        input_tensor: pl.Tensor[[16, 16], pl.FP32],
        output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        """Element-wise absolute value: output = abs(input)."""
        input_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(input_tensor, [0, 0], [16, 16])
        result_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.abs(input_tile)
        updated_output: pl.Tensor[[16, 16], pl.FP32] = pl.store(result_tile, [0, 0], output)
        return updated_output

    @pl.function(type=pl.FunctionType.InCore)
    def kernel_relu(
        self,
        input_tensor: pl.Tensor[[16, 16], pl.FP32],
        output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        """Element-wise ReLU: output = max(0, input)."""
        input_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(input_tensor, [0, 0], [16, 16])
        result_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.relu(input_tile)
        updated_output: pl.Tensor[[16, 16], pl.FP32] = pl.store(result_tile, [0, 0], output)
        return updated_output

    # Comparison Operations

    @pl.function(type=pl.FunctionType.InCore)
    def kernel_maximum(
        self,
        lhs: pl.Tensor[[16, 16], pl.FP32],
        rhs: pl.Tensor[[16, 16], pl.FP32],
        output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        """Element-wise maximum: output = max(lhs, rhs)."""
        lhs_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(lhs, [0, 0], [16, 16])
        rhs_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(rhs, [0, 0], [16, 16])
        result_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.maximum(lhs_tile, rhs_tile)
        updated_output: pl.Tensor[[16, 16], pl.FP32] = pl.store(result_tile, [0, 0], output)
        return updated_output

    @pl.function(type=pl.FunctionType.InCore)
    def kernel_minimum(
        self,
        lhs: pl.Tensor[[16, 16], pl.FP32],
        rhs: pl.Tensor[[16, 16], pl.FP32],
        output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        """Element-wise minimum: output = min(lhs, rhs)."""
        lhs_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(lhs, [0, 0], [16, 16])
        rhs_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(rhs, [0, 0], [16, 16])
        result_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.minimum(lhs_tile, rhs_tile)
        updated_output: pl.Tensor[[16, 16], pl.FP32] = pl.store(result_tile, [0, 0], output)
        return updated_output

    @pl.function(type=pl.FunctionType.InCore)
    def kernel_cmp(
        self,
        lhs: pl.Tensor[[16, 16], pl.FP32],
        rhs: pl.Tensor[[16, 16], pl.FP32],
        output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        """Element-wise comparison: output = cmp(lhs, rhs)."""
        lhs_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(lhs, [0, 0], [16, 16])
        rhs_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(rhs, [0, 0], [16, 16])
        result_tile: pl.Tile[[16, 32], pl.UINT8] = pl.tile.cmp(lhs_tile, rhs_tile)
        one_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.full([16, 16], dtype=pl.FP32, value=1.0)
        zero_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.full([16, 16], dtype=pl.FP32, value=0.0)
        tmp_tile: pl.Tile[[1, 32], pl.UINT8] = pl.tile.create([1, 32], dtype=pl.UINT8)
        selected_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.sel(result_tile, one_tile, zero_tile, tmp_tile)
        updated_output: pl.Tensor[[16, 16], pl.FP32] = pl.store(selected_tile, [0, 0], output)
        return updated_output

    @pl.function(type=pl.FunctionType.InCore)
    def kernel_matmul(
        self,
        lhs: pl.Tensor[[16, 16], pl.FP32],
        rhs: pl.Tensor[[16, 16], pl.FP32],
        output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        """Matmul: output = matmul(lhs, rhs)."""
        lhs_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(
            lhs, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat
        )
        rhs_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(
            rhs, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat
        )
        result_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.matmul(lhs_tile, rhs_tile)
        updated_output: pl.Tensor[[16, 16], pl.FP32] = pl.store(result_tile, [0, 0], output)
        return updated_output

    @pl.function(type=pl.FunctionType.InCore)
    def kernel_matmul_acc(
        self,
        lhs: pl.Tensor[[16, 16], pl.FP32],
        rhs: pl.Tensor[[16, 16], pl.FP32],
        output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        """Matmul_acc: output = matmul_acc(matmul(lhs, rhs), lhs, rhs).

        The accumulator comes from ``tile.matmul``, which lands it in Acc (L0C) by
        construction. It cannot be loaded from GM: ``tile.matmul_acc``'s first
        operand is its own output buffer, and nothing but the matrix unit writes
        L0C -- there is no load or move into it from any other space.
        """
        lhs_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(
            lhs, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat
        )
        rhs_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(
            rhs, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat
        )
        acc_tile: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Acc] = pl.tile.matmul(lhs_tile, rhs_tile)
        result_tile: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Acc] = pl.tile.matmul_acc(
            acc_tile, lhs_tile, rhs_tile
        )
        updated_output: pl.Tensor[[16, 16], pl.FP32] = pl.store(result_tile, [0, 0], output)
        return updated_output


def build_tile_ops_test_program(dtype: DataType = DataType.FP32):
    """Build the tile operations test program.

    Args:
        dtype: Data type for tensors (currently only FP32 is supported).

    Returns:
        BlockOperationsTest program containing all tile-level operation kernels.

    Raises:
        ValueError: If dtype is not FP32.
    """
    if dtype != DataType.FP32:
        raise ValueError(f"Only FP32 is currently supported, got {dtype}")
    return BlockOperationsTest


class TestBlockOpsCodegen910:
    """Tests for 910 PTO backend tile-level operations code generation."""

    def test_tile_ops_codegen(self):
        """Test code generation for all tile-level operations."""
        # Set backend type for testing
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        dtype = DataType.FP32

        # Build IR program
        program = build_tile_ops_test_program(dtype)

        # Validate program structure
        assert program is not None, "Program should not be None"
        assert hasattr(program, "functions"), "Program should have functions attribute"
        assert len(program.functions) > 0, "Program should have at least one function"

        # Collect function names for validation
        function_names = [func.name for func in program.functions.values()]

        # Validate that all functions start with "kernel_" prefix
        for func_name in function_names:
            assert func_name.startswith("kernel_"), f"Function {func_name} should start with 'kernel_' prefix"

        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        optimized_program = pm.run_passes(program)

        # Generate PTO MLIR code for each function individually
        codegen_instance = codegen.PTOCodegen()

        for func in optimized_program.functions.values():
            func_name = func.name

            # Create a single-function program for code generation
            single_func_program = ir.Program([func], func_name, optimized_program.span)

            # Generate MLIR code for this function
            mlir_code = codegen_instance.generate(single_func_program)

            # Validate that MLIR code was generated
            assert mlir_code is not None, f"MLIR code should be generated for {func_name}"
            assert len(mlir_code) > 0, f"MLIR code for {func_name} should not be empty"

            # Validate kernel codegen using abstract validation
            validate_kernel_codegen(func_name, mlir_code)


class TestCarryFamilyCodegen:
    """Exact PTO emission for the four carry-family tile ops."""

    def test_carry_ops_emit_three_inputs_and_tail_types(self):
        @pl.program
        class CarryPrograms:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel_addc(
                self,
                src0: pl.Tensor[[16, 16], pl.FP32],
                src1: pl.Tensor[[16, 16], pl.FP32],
                carry: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                src0_tile = pl.load(src0, [0, 0], [16, 16], valid_shape=[11, 13])
                src1_tile = pl.load(src1, [0, 0], [16, 16], valid_shape=[11, 13])
                carry_tile = pl.load(carry, [0, 0], [16, 16], valid_shape=[11, 13])
                result = pl.tile.addc(src0_tile, src1_tile, carry_tile)
                return pl.store(result, [0, 0], out)

            @pl.function(type=pl.FunctionType.InCore)
            def kernel_subc(
                self,
                src0: pl.Tensor[[16, 16], pl.FP32],
                src1: pl.Tensor[[16, 16], pl.FP32],
                carry: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                src0_tile = pl.load(src0, [0, 0], [16, 16], valid_shape=[11, 13])
                src1_tile = pl.load(src1, [0, 0], [16, 16], valid_shape=[11, 13])
                carry_tile = pl.load(carry, [0, 0], [16, 16], valid_shape=[11, 13])
                result = pl.tile.subc(src0_tile, src1_tile, carry_tile)
                return pl.store(result, [0, 0], out)

            @pl.function(type=pl.FunctionType.InCore)
            def kernel_addsc(
                self,
                src0: pl.Tensor[[16, 16], pl.FP32],
                carry: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                src0_tile = pl.load(src0, [0, 0], [16, 16], valid_shape=[11, 13])
                carry_tile = pl.load(carry, [0, 0], [16, 16], valid_shape=[11, 13])
                result = pl.tile.addsc(src0_tile, 1.5, carry_tile)
                return pl.store(result, [0, 0], out)

            @pl.function(type=pl.FunctionType.InCore)
            def kernel_subsc(
                self,
                src0: pl.Tensor[[16, 16], pl.FP32],
                carry: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                src0_tile = pl.load(src0, [0, 0], [16, 16], valid_shape=[11, 13])
                carry_tile = pl.load(carry, [0, 0], [16, 16], valid_shape=[11, 13])
                result = pl.tile.subsc(src0_tile, 1.5, carry_tile)
                return pl.store(result, [0, 0], out)

        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(CarryPrograms)
        expected_ops = {
            "kernel_addc": "pto.taddc",
            "kernel_subc": "pto.tsubc",
            "kernel_addsc": "pto.taddsc",
            "kernel_subsc": "pto.tsubsc",
        }

        for func in optimized.functions.values():
            expected_op = expected_ops[func.name]
            single = ir.Program([func], func.name, optimized.span)
            mlir = codegen.PTOCodegen().generate(single)
            op_line = next((line for line in mlir.splitlines() if expected_op in line), "")
            assert op_line, f"{expected_op} not found in MLIR:\n{mlir}"
            ins = op_line.split("ins(", 1)[1].split(")", 1)[0].split(":", 1)[0]
            assert ins.count(",") == 2, f"{expected_op} must have three inputs: {op_line}"
            assert "outs(" in op_line
            expected_tail_types = 3 if func.name.endswith("sc") else 4
            assert op_line.count("v_row=?, v_col=?") == expected_tail_types, (
                f"{expected_op} inputs and output must share the dynamic tail type: {op_line}"
            )


class TestBitwiseScalarFamilyCodegen:
    """PTOAS bitwise scalars keep the tile width and use signless iN types."""

    @pytest.mark.parametrize(
        "tile_dtype,scalar_dtype,scalar_mlir_type",
        [
            (pl.INT8, pl.INT8, "i8"),
            (pl.UINT8, pl.INT8, "i8"),
            (pl.INT16, pl.INT16, "i16"),
            (pl.UINT16, pl.INT16, "i16"),
            (pl.INT32, pl.INT32, "i32"),
            (pl.UINT32, pl.INT32, "i32"),
        ],
    )
    def test_bitwise_scalar_ops_emit_same_width_signless_scalar(
        self, tile_dtype, scalar_dtype, scalar_mlir_type
    ):
        # 32 columns, not 16: at 8 bits per element a 16-column tile spans
        # 16 bytes, and an unboxed tile is addressed in whole 32-byte units.
        @pl.program
        class BitwiseScalarPrograms:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel_ands(
                self,
                src: pl.Tensor[[16, 32], tile_dtype],
                out: pl.Out[pl.Tensor[[16, 32], tile_dtype]],
            ) -> pl.Tensor[[16, 32], tile_dtype]:
                src_tile = pl.load(src, [0, 0], [16, 32])
                return pl.store(pl.tile.ands(src_tile, 0x55), [0, 0], out)

            @pl.function(type=pl.FunctionType.InCore)
            def kernel_ors(
                self,
                src: pl.Tensor[[16, 32], tile_dtype],
                scalar_src: pl.Tensor[[1], tile_dtype],
                out: pl.Out[pl.Tensor[[16, 32], tile_dtype]],
            ) -> pl.Tensor[[16, 32], tile_dtype]:
                scalar: pl.Scalar[scalar_dtype] = pl.cast(pl.read(scalar_src, [0]), scalar_dtype)
                src_tile = pl.load(src, [0, 0], [16, 32])
                return pl.store(pl.tile.ors(src_tile, scalar), [0, 0], out)

            @pl.function(type=pl.FunctionType.InCore)
            def kernel_xors(
                self,
                src: pl.Tensor[[16, 32], tile_dtype],
                scalar_src: pl.Tensor[[1], tile_dtype],
                out: pl.Out[pl.Tensor[[16, 32], tile_dtype]],
            ) -> pl.Tensor[[16, 32], tile_dtype]:
                scalar: pl.Scalar[scalar_dtype] = pl.cast(pl.read(scalar_src, [0]), scalar_dtype)
                src_tile = pl.load(src, [0, 0], [16, 32])
                tmp = pl.tile.create([16, 32], dtype=tile_dtype, target_memory=pl.MemorySpace.Vec)
                return pl.store(pl.tile.xors(src_tile, scalar, tmp), [0, 0], out)

        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(BitwiseScalarPrograms)
        expected_ops = {
            "kernel_ands": "pto.tands",
            "kernel_ors": "pto.tors",
            "kernel_xors": "pto.txors",
        }

        for func in optimized.functions.values():
            expected_op = expected_ops[func.name]
            single = ir.Program([func], func.name, optimized.span)
            mlir = codegen.PTOCodegen().generate(single)
            op_line = next((line for line in mlir.splitlines() if expected_op in line), "")
            assert op_line, f"{expected_op} not found in MLIR:\n{mlir}"
            ins_types = op_line.split("ins(", 1)[1].split(")", 1)[0].split(":", 1)[1]
            assert re.search(rf"(?:^|, ){scalar_mlir_type}(?:,|$)", ins_types.strip()), (
                f"{expected_op} must keep the same-width signless scalar type {scalar_mlir_type}: {op_line}"
            )
            if tile_dtype in (pl.UINT8, pl.UINT16, pl.UINT32) and func.name != "kernel_ands":
                assert "builtin.unrealized_conversion_cast" in mlir
                assert f": u{scalar_mlir_type} to {scalar_mlir_type}" in mlir
                assert not any(
                    "arith.trunci" in line and f"u{scalar_mlir_type}" in line for line in mlir.splitlines()
                )


class TestRsqrtHighPrecisionCodegen:
    """Tests for the high-precision path of tile.rsqrt (2-arg form)."""

    def _generate_mlir(self, program_cls, backend_type=BackendType.Ascend910) -> str:
        backend.reset_for_testing()
        backend.set_backend_type(backend_type)

        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        optimized = pm.run_passes(program_cls)
        codegen_instance = codegen.PTOCodegen()
        funcs = list(optimized.functions.values())
        assert funcs, "Program has no functions"
        single = ir.Program([funcs[0]], funcs[0].name, optimized.span)
        return codegen_instance.generate(single)

    @pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
    def test_tile_rsqrt_with_tmp_emits_two_operand_trsqrt(self, backend_type):
        """pl.tile.rsqrt(src, tmp=..., high_precision=True) emits two ins operands."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel_rsqrt_hp(
                self,
                input_tensor: pl.Tensor[[16, 16], pl.FP32],
                output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                input_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(input_tensor, [0, 0], [16, 16])
                tmp_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.create(
                    [16, 16], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                result_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.rsqrt(
                    input_tile, tmp=tmp_tile, high_precision=True
                )
                updated_output: pl.Tensor[[16, 16], pl.FP32] = pl.store(result_tile, [0, 0], output)
                return updated_output

        mlir = self._generate_mlir(Prog, backend_type)
        assert "pto.trsqrt" in mlir
        # Two ins operands separated by a comma must appear inside a single ins(...) clause.
        trsqrt_line = next((line for line in mlir.splitlines() if "pto.trsqrt" in line), "")
        assert trsqrt_line, f"pto.trsqrt not found in MLIR:\n{mlir}"
        assert strip_loc(trsqrt_line).endswith("{precisionType = #pto<rsqrt_precision high_precision>}")
        ins_start = trsqrt_line.find("ins(")
        assert ins_start != -1, f"ins(...) clause not found in: {trsqrt_line}"
        ins_end = trsqrt_line.find(")", ins_start)
        ins_body = trsqrt_line[ins_start + len("ins(") : ins_end]
        # 2-operand form: "<operand1>, <operand2> : ..." — check for a separator before the ":".
        operand_str = ins_body.split(":", 1)[0]
        assert operand_str.count(",") >= 1, (
            f"Expected 2 ins operands for high-precision pto.trsqrt, got: {trsqrt_line}"
        )

    @pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
    def test_tensor_rsqrt_high_precision_end_to_end(self, backend_type):
        """pl.rsqrt(x, high_precision=True) at the tensor level also emits the 2-operand form."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel_rsqrt_hp_tensor(
                self,
                x: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                y: pl.Tensor[[16, 16], pl.FP32] = pl.rsqrt(x, high_precision=True)
                out = pl.assemble(out, y, [0, 0])
                return out

        mlir = self._generate_mlir(Prog, backend_type)
        assert "pto.trsqrt" in mlir
        trsqrt_line = next((line for line in mlir.splitlines() if "pto.trsqrt" in line), "")
        assert strip_loc(trsqrt_line).endswith("{precisionType = #pto<rsqrt_precision high_precision>}")
        ins_start = trsqrt_line.find("ins(")
        ins_end = trsqrt_line.find(")", ins_start)
        ins_body = trsqrt_line[ins_start + len("ins(") : ins_end]
        operand_str = ins_body.split(":", 1)[0]
        assert operand_str.count(",") >= 1, (
            f"Expected 2 ins operands for tensor-level high_precision rsqrt, got: {trsqrt_line}"
        )

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
    @pytest.mark.parametrize("dtype", [pl.FP16, pl.FP32])
    @pytest.mark.parametrize("entry", ["tensor", "tile"])
    @pytest.mark.parametrize("high_precision", [False, True])
    def test_rsqrt_algorithm_in_generated_cpp(self, tmp_path, backend_type, dtype, entry, high_precision):
        """Scratch alone used to leave A5 on DEFAULT; check the actual ISA selector."""
        if entry == "tensor":

            @pl.program
            class Prog:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(self, x: pl.Tensor[[16, 32], dtype], out: pl.Out[pl.Tensor[[16, 32], dtype]]):
                    y = pl.rsqrt(x, high_precision=high_precision)
                    return pl.tensor.assemble(out, y, [0, 0])

        elif high_precision:

            @pl.program
            class Prog:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(self, x: pl.Tensor[[16, 32], dtype], out: pl.Out[pl.Tensor[[16, 32], dtype]]):
                    a = pl.load(x, [0, 0], [16, 32])
                    tmp = pl.tile.create([16, 32], dtype=dtype, target_memory=pl.MemorySpace.Vec)
                    return pl.store(pl.tile.rsqrt(a, tmp=tmp, high_precision=True), [0, 0], out)

        else:

            @pl.program
            class Prog:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(self, x: pl.Tensor[[16, 32], dtype], out: pl.Out[pl.Tensor[[16, 32], dtype]]):
                    a = pl.load(x, [0, 0], [16, 32])
                    return pl.store(pl.tile.rsqrt(a), [0, 0], out)

        mlir = self._generate_mlir(Prog, backend_type)
        line = next(line for line in mlir.splitlines() if "pto.trsqrt" in line)
        assert ("#pto<rsqrt_precision high_precision>" in line) == high_precision
        if find_ptoas_binary() is None:
            pytest.skip("PTOAS is not available")
        cpp = pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))
        if high_precision:
            assert "TRSQRT<pto::RsqrtAlgorithm::HIGH_PRECISION>" in cpp
        else:
            assert "TRSQRT(" in cpp
            assert "RsqrtAlgorithm::HIGH_PRECISION" not in cpp


class TestB01PrecisionAndRowExpandAddCodegen:
    """Exact PTOAS forms added for the first op batch."""

    def _generate_mlir(self, program_cls, backend_type=BackendType.Ascend910) -> str:
        backend.reset_for_testing()
        backend.set_backend_type(backend_type)

        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program_cls)
        funcs = list(optimized.functions.values())
        assert funcs, "Program has no functions"
        single = ir.Program([funcs[0]], funcs[0].name, optimized.span)
        return codegen.PTOCodegen().generate(single)

    @staticmethod
    def _op_line(mlir: str, op_name: str) -> str:
        line = next((line for line in mlir.splitlines() if op_name in line), "")
        assert line, f"{op_name} not found in MLIR:\n{mlir}"
        return line

    @staticmethod
    def _ins_operand_count(line: str) -> int:
        ins_start = line.find("ins(")
        ins_end = line.find(")", ins_start)
        assert ins_start != -1 and ins_end != -1, f"ins(...) clause not found in: {line}"
        operands = line[ins_start + len("ins(") : ins_end].split(":", 1)[0]
        return operands.count(",") + 1

    def test_tdiv_default_omits_and_high_precision_appends_exact_attr(self):
        @pl.program
        class DefaultProg:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 16], pl.FP32],
                rhs: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                lhs_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(lhs, [0, 0], [16, 16])
                rhs_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(rhs, [0, 0], [16, 16])
                result: pl.Tile[[16, 16], pl.FP32] = pl.tile.div(lhs_tile, rhs_tile)
                return pl.store(result, [0, 0], out)

        @pl.program
        class HighPrecisionProg:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 16], pl.FP32],
                rhs: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                lhs_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(lhs, [0, 0], [16, 16])
                rhs_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(rhs, [0, 0], [16, 16])
                result: pl.Tile[[16, 16], pl.FP32] = pl.tile.div(lhs_tile, rhs_tile, high_precision=True)
                return pl.store(result, [0, 0], out)

        default_line = self._op_line(self._generate_mlir(DefaultProg), "pto.tdiv")
        high_precision_line = self._op_line(self._generate_mlir(HighPrecisionProg), "pto.tdiv")
        assert "precisionType" not in default_line
        # PTOAS v0.70 maps high-precision division to diff_compensation.
        assert strip_loc(high_precision_line).endswith(
            "{precisionType = #pto<div_precision diff_compensation>}"
        )
        assert ") outs(" in high_precision_line
        assert high_precision_line.index("outs(") < high_precision_line.index("precisionType")

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize("enable_buffer_ir", [False, True])
    @pytest.mark.parametrize("dtype", [pl.FP16, pl.FP32])
    def test_high_precision_division_compiles_with_current_ptoas(self, tmp_path, dtype, enable_buffer_ir):
        """Keep both division emitters compatible with the pinned PTOAS release."""

        @pl.program
        class PreciseDivision:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 32], dtype],
                rhs: pl.Tensor[[16, 32], dtype],
                out: pl.Out[pl.Tensor[[16, 32], dtype]],
            ) -> pl.Tensor[[16, 32], dtype]:
                a = pl.load(lhs, [0, 0], [16, 32])
                b = pl.load(rhs, [0, 0], [16, 32])
                return pl.store(pl.tile.div(a, b, high_precision=True), [0, 0], out)

        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)
        with passes.PassContext([], enable_buffer_ir=enable_buffer_ir):
            optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(PreciseDivision)
        mlir = codegen.PTOCodegen().generate(optimized)
        if find_ptoas_binary() is None:
            pytest.skip("PTOAS is not available")
        cpp = pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))
        assert "TDIV<pto::DivAlgorithm::HIGH_PRECISION>" in cpp
        # PTOAS v0.70 renamed the MLIR selector for high-precision division.
        assert "#pto<div_precision diff_compensation>" in mlir

    def test_tlog_emits_exact_high_precision_attr(self):
        @pl.program
        class LogProg:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                result: pl.Tensor[[16, 16], pl.FP32] = pl.log(src, high_precision=True)
                out = pl.assemble(out, result, [0, 0])
                return out

        log_line = self._op_line(self._generate_mlir(LogProg), "pto.tlog")
        assert strip_loc(log_line).endswith("{precisionType = #pto<log_precision high_precision>}")

    def test_trecip_default_omits_and_high_precision_appends_exact_attr_on_a5(self):
        @pl.program
        class DefaultProg:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                result: pl.Tensor[[16, 16], pl.FP32] = pl.recip(src)
                out = pl.assemble(out, result, [0, 0])
                return out

        @pl.program
        class HighPrecisionProg:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                result: pl.Tensor[[16, 16], pl.FP32] = pl.recip(src, high_precision=True)
                out = pl.assemble(out, result, [0, 0])
                return out

        backend_type = BackendType.Ascend950
        default_line = self._op_line(self._generate_mlir(DefaultProg, backend_type), "pto.trecip")
        high_precision_line = self._op_line(
            self._generate_mlir(HighPrecisionProg, backend_type), "pto.trecip"
        )
        assert "precisionType" not in default_line
        assert strip_loc(high_precision_line).endswith(
            "{precisionType = #pto<recip_precision high_precision>}"
        )

    def test_trowexpandadd_emits_two_and_three_operand_forms(self):
        @pl.program
        class WithoutTmpProg:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 16], pl.FP32],
                row: pl.Tensor[[16, 1], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                src_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(src, [0, 0], [16, 16])
                row_tile: pl.Tile[[16, 1], pl.FP32] = pl.load(row, [0, 0], [16, 1])
                result: pl.Tile[[16, 16], pl.FP32] = pl.tile.row_expand_add(src_tile, row_tile)
                return pl.store(result, [0, 0], out)

        @pl.program
        class WithTmpProg:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 16], pl.FP32],
                row: pl.Tensor[[16, 1], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                src_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(src, [0, 0], [16, 16])
                row_tile: pl.Tile[[16, 1], pl.FP32] = pl.load(row, [0, 0], [16, 1])
                tmp: pl.Tile[[16, 16], pl.FP32] = pl.tile.create(
                    [16, 16], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                result: pl.Tile[[16, 16], pl.FP32] = pl.tile.row_expand_add(src_tile, row_tile, tmp)
                return pl.store(result, [0, 0], out)

        two_operand_line = self._op_line(self._generate_mlir(WithoutTmpProg), "pto.trowexpandadd")
        three_operand_line = self._op_line(self._generate_mlir(WithTmpProg), "pto.trowexpandadd")
        assert self._ins_operand_count(two_operand_line) == 2
        assert self._ins_operand_count(three_operand_line) == 3


@pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950], ids=["a2a3", "a5"])
class TestTileSelectCodegen:
    """Select instruction choice depends on the native data tile descriptors."""

    @staticmethod
    def _generate_mlir(program, backend_type, emit_tile_addr=True, *, enable_buffer_ir=True):
        backend.reset_for_testing()
        backend.set_backend_type(backend_type)
        planner = passes.MemoryPlanner.PYPTO if emit_tile_addr else passes.MemoryPlanner.PTOAS
        context = passes.PassContext.current()
        instruments = context.get_instruments() if context else []
        with passes.PassContext(instruments, memory_planner=planner, enable_buffer_ir=enable_buffer_ir):
            optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
            return codegen.PTOCodegen().generate(optimized, emit_tile_addr=emit_tile_addr)

    @staticmethod
    def _sliced_select_program():
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def sliced_select(
                self, src: pl.Tensor[[1, 256], pl.FP32], out: pl.Out[pl.Tensor[[1, 128], pl.FP32]]
            ) -> pl.Tensor[[1, 128], pl.FP32]:
                wide = pl.load(src, [0, 0], [1, 256])
                piece = pl.tile.slice(wide, [1, 128], [0, 0])
                fallback = pl.tile.full([1, 128], dtype=pl.FP32, value=-1.0)
                mask = pl.tile.cmps(fallback, 0.0, cmp_type=2)
                result = pl.tile.select(mask, piece, fallback)
                return pl.store(result, [0, 0], out)

        return Prog

    @pytest.mark.parametrize("emit_tile_addr", [True, False], ids=["level3", "level2"])
    def test_sliced_select_retains_parent_pitch(self, backend_type, emit_tile_addr):
        # Issue #3164: both branches have the same logical type, but PTOAS uses the
        # slice's 256-column backing when instantiating the C++ tile type.
        mlir = self._generate_mlir(self._sliced_select_program(), backend_type, emit_tile_addr)
        assert "pto.subview " in mlir
        assert "pto.tpartsel ins(" in mlir, mlir
        assert "pto.tsel ins(" not in mlir

    @pytest.mark.parametrize(
        "case", ["rhs_slice", "scalar_true", "both_slices", "offset_slice", "raw_sel", "reinterpret"]
    )
    def test_partial_select_sources(self, backend_type, case):
        rows = 2 if case in ("both_slices", "offset_slice") else 1
        offset = [1, 64] if case == "offset_slice" else [0, 0]
        source_rows = rows + offset[0]
        dtype = "INT32" if case == "reinterpret" else "FP32"
        fallback_cols = 512 if case == "both_slices" else 128
        setup = {
            "both_slices": f"rhs = pl.tile.slice(fallback, [{rows}, 128], [0, 0])",
            "raw_sel": (
                "tmp = pl.tile.create([1, 16], dtype=pl.UINT32)"
                if backend_type == BackendType.Ascend910
                else "tmp = pl.tile.create([1, 32], dtype=pl.UINT8)"
            ),
            "reinterpret": "bits = pl.reinterpret_view(piece, pl.INT32)",
        }.get(case, "")
        selection = {
            "rhs_slice": "pl.tile.select(mask, fallback, piece)",
            "scalar_true": "pl.tile.select(mask, -1.0, piece)",
            "both_slices": "pl.tile.select(mask, piece, rhs)",
            "offset_slice": "pl.tile.select(mask, piece, fallback)",
            "raw_sel": "pl.tile.sel(mask, piece, fallback, tmp)",
            "reinterpret": "pl.tile.select(mask, bits, fallback)",
        }[case]
        mask_source = "rhs" if case == "both_slices" else "fallback"
        zero = "0" if dtype == "INT32" else "0.0"
        program = pl.parse(f"""
@pl.program
class Prog:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        src: pl.Tensor[[{source_rows}, 256], pl.FP32],
        other: pl.Tensor[[{rows}, {fallback_cols}], pl.{dtype}],
        out: pl.Out[pl.Tensor[[{rows}, 128], pl.{dtype}]],
    ) -> pl.Tensor[[{rows}, 128], pl.{dtype}]:
        wide = pl.load(src, [0, 0], [{source_rows}, 256])
        piece = pl.tile.slice(wide, [{rows}, 128], {offset})
        fallback = pl.load(other, [0, 0], [{rows}, {fallback_cols}])
        {setup}
        mask = pl.tile.cmps({mask_source}, {zero}, cmp_type=0)
        result = {selection}
        return pl.store(result, [0, 0], out)
""")
        assert isinstance(program, ir.Program)
        mlir = self._generate_mlir(program, backend_type)
        assert mlir.count("pto.subview ") == (2 if case == "both_slices" else 1)
        assert "pto.tpartsel ins(" in mlir, mlir
        assert "pto.tsel ins(" not in mlir

    @pytest.mark.parametrize("selection", ["select", "sel", "padded_rhs"])
    def test_select_compares_dense_descriptors(self, backend_type, selection):
        setup = []
        if selection == "select":
            select = "pl.tile.select(mask, lhs, rhs)"
        else:
            cols, dtype = (16, "UINT32") if backend_type == BackendType.Ascend910 else (32, "UINT8")
            setup.append(f"tmp = pl.tile.create([1, {cols}], dtype=pl.{dtype})")
            if selection == "padded_rhs":
                setup.append("padded = pl.tile.fillpad(rhs, pad_value=pl.PadValue.zero)")
                select = "pl.tile.sel(mask, lhs, padded, tmp)"
            else:
                select = "pl.tile.sel(mask, lhs, rhs, tmp)"
        setup.append(f"result = {select}")
        body = textwrap.indent("\n".join(setup), " " * 8)
        program = pl.parse(f"""
@pl.program
class Prog:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        src: pl.Tensor[[1, 128], pl.FP32],
        other: pl.Tensor[[1, 128], pl.FP32],
        out: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
    ) -> pl.Tensor[[1, 128], pl.FP32]:
        lhs = pl.load(src, [0, 0], [1, 128])
        rhs = pl.load(other, [0, 0], [1, 128])
        mask = pl.tile.cmps(lhs, 0.0, cmp_type=0)
{body}
        return pl.store(result, [0, 0], out)
""")
        assert isinstance(program, ir.Program)
        # Exercise the Tile emitter directly, including on backends that can
        # convert dense select to buffer.sel in the default pipeline.
        mlir = self._generate_mlir(program, backend_type, enable_buffer_ir=False)
        assert "pto.subview " not in mlir
        if selection == "padded_rhs":
            assert "pto.tfillpad " in mlir
            assert "pto.tpartsel ins(" in mlir, mlir
            assert "pto.tsel ins(" not in mlir
        else:
            assert "pto.tsel ins(" in mlir, mlir
            assert "pto.tpartsel ins(" not in mlir

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
    def test_sliced_select_compiles_to_tpartsel(self, backend_type, planner, tmp_path):
        ptoas = find_ptoas_binary()
        if ptoas is None:
            pytest.skip("PTOAS is not available")
        try:
            check_ptoas_version(ptoas)
        except RuntimeError as exc:
            pytest.skip(str(exc))
        emit_tile_addr = planner == passes.MemoryPlanner.PYPTO
        mlir = self._generate_mlir(self._sliced_select_program(), backend_type, emit_tile_addr)
        cpp = pto_backend._compile_pto_module(mlir, "sliced_select", str(tmp_path), memory_planner=planner)
        assert "TPARTSEL(" in cpp


class TestB02SelectionAndPreluCodegen:
    """Exact PTOAS forms for TSELS and TPRELU."""

    def _generate_mlir(self, program_cls, backend_type=BackendType.Ascend910) -> str:
        backend.reset_for_testing()
        backend.set_backend_type(backend_type)

        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program_cls)
        funcs = list(optimized.functions.values())
        assert funcs, "Program has no functions"
        single = ir.Program([funcs[0]], funcs[0].name, optimized.span)
        return codegen.PTOCodegen().generate(single)

    @staticmethod
    def _op_line(mlir: str, op_name: str) -> str:
        line = next((line for line in mlir.splitlines() if op_name in line), "")
        assert line, f"{op_name} not found in MLIR:\n{mlir}"
        return line

    @staticmethod
    def _ins_outs_ssas(line: str) -> tuple[list[str], list[str]]:
        match = re.fullmatch(r"\s*pto\.\w+\s+ins\((.*?)\)\s+outs\((.*?)\)\s*", line)
        assert match, f"expected exact PTO ins(...)/outs(...) form, got: {line}"
        ins = re.findall(r"%[\w.$-]+", match.group(1).split(":", 1)[0])
        outs = re.findall(r"%[\w.$-]+", match.group(2).split(":", 1)[0])
        return ins, outs

    @staticmethod
    def _assert_named_ssas(ssas: list[str], expected_names: list[str]) -> None:
        assert len(ssas) == len(expected_names)
        for ssa, expected_name in zip(ssas, expected_names, strict=True):
            assert expected_name in ssa, f"expected {expected_name!r} SSA at this position, got {ssa!r}"

    @staticmethod
    def _alloc_addr_for_named_ssa(mlir: str, expected_name: str) -> str:
        lines = [
            line
            for line in mlir.splitlines()
            if "= pto.alloc_tile" in line and expected_name in line.split("=", 1)[0]
        ]
        assert len(lines) == 1, f"expected one alloc_tile for {expected_name!r}, got {lines}:\n{mlir}"
        match = re.search(r"addr = (%[\w.$-]+)", lines[0])
        assert match, f"expected a baked PyPTO address in: {lines[0]}"
        return match.group(1)

    def test_tsels_emits_mask_src_tmp_and_typed_scalar(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 16], pl.INT32],
                out: pl.Out[pl.Tensor[[16, 16], pl.INT32]],
            ) -> pl.Tensor[[16, 16], pl.INT32]:
                src_tile: pl.Tile[[16, 16], pl.INT32] = pl.load(src, [0, 0], [16, 16])
                # eq, not an ordering mode: A2/A3 has no int32 ordering compare
                # and codegen now rejects that pairing. This test is about how
                # pto.tsels spells its operands, so any valid mask will do.
                mask: pl.Tile[[16, 32], pl.UINT8] = pl.tile.cmps(src_tile, 0, cmp_type=0)
                tmp: pl.Tile[[1, 32], pl.UINT8] = pl.tile.create([1, 32], dtype=pl.UINT8)
                result: pl.Tile[[16, 16], pl.INT32] = pl.tile.sels(mask, src_tile, tmp, -3)
                return pl.store(result, [0, 0], out)

        for backend_type in (BackendType.Ascend910, BackendType.Ascend950):
            mlir = self._generate_mlir(Prog, backend_type)
            line = self._op_line(mlir, "pto.tsels")
            ins, outs = self._ins_outs_ssas(line)
            scalar = re.search(r"^\s*(%[\w.$-]+)\s*=\s*arith\.constant -3 : i32\s*$", mlir, re.MULTILINE)
            assert scalar
            self._assert_named_ssas(ins[:3], ["mask", "src_tile", "tmp"])
            assert ins[3:] == [scalar.group(1)]
            self._assert_named_ssas(outs, ["result"])
            assert "i32" in line

    def test_tsels_unsigned_src_emits_signed_bit_compatible_scalar(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 16], pl.UINT32],
                out: pl.Out[pl.Tensor[[16, 16], pl.UINT32]],
            ) -> pl.Tensor[[16, 16], pl.UINT32]:
                src_tile: pl.Tile[[16, 16], pl.UINT32] = pl.load(src, [0, 0], [16, 16])
                mask: pl.Tile[[16, 32], pl.UINT8] = pl.tile.cmps(src_tile, 0, cmp_type=4)
                tmp: pl.Tile[[1, 32], pl.UINT8] = pl.tile.create([1, 32], dtype=pl.UINT8)
                result: pl.Tile[[16, 16], pl.UINT32] = pl.tile.sels(mask, src_tile, tmp, 0x8000000B)
                return pl.store(result, [0, 0], out)

        mlir = self._generate_mlir(Prog)
        line = self._op_line(mlir, "pto.tsels")
        ins, outs = self._ins_outs_ssas(line)
        scalar = re.search(
            r"^\s*(%[\w.$-]+)\s*=\s*arith\.constant -2147483637 : i32\s*$",
            mlir,
            re.MULTILINE,
        )
        assert scalar
        self._assert_named_ssas(ins[:3], ["mask", "src_tile", "tmp"])
        assert ins[3:] == [scalar.group(1)]
        self._assert_named_ssas(outs, ["result"])
        assert "ui32" in line
        assert "i32" in line

    def test_tsels_rejects_int8_on_a2a3(self):
        # 32 INT8 columns, not 16: an unboxed tile is addressed in 32-byte
        # steps, so a [16, 16] INT8 tile has no allocation and the tsels
        # rejection under test would never be reached.
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 32], pl.INT8],
                out: pl.Out[pl.Tensor[[16, 32], pl.INT8]],
            ) -> pl.Tensor[[16, 32], pl.INT8]:
                src_tile: pl.Tile[[16, 32], pl.INT8] = pl.load(src, [0, 0], [16, 32])
                mask: pl.Tile[[16, 32], pl.UINT8] = pl.tile.cmps(src_tile, 0, cmp_type=4)
                tmp: pl.Tile[[1, 32], pl.UINT8] = pl.tile.create([1, 32], dtype=pl.UINT8)
                result: pl.Tile[[16, 32], pl.INT8] = pl.tile.sels(mask, src_tile, tmp, -3)
                return pl.store(result, [0, 0], out)

        with pytest.raises(ValueError, match="only supported on the 'a5' backend"):
            self._generate_mlir(Prog)

    def test_cmps_rejects_an_int32_ordering_compare_on_a2a3(self):
        """A2/A3 has exactly one int32 comparator, and it is an equality one.

        pto-isa's `GenCmpCall` short-circuits an int32 source onto `vcmpvs_eq`
        and drops the requested mode, so `lt` / `le` / `gt` / `ge` silently
        yield an equality mask (pto-isa issue #321). Reject the pairing in
        codegen rather than emit it. `eq` / `ne` stay correct -- `ne` is `eq`
        plus TCmps' `vnot` fix-up -- and A5 dispatches every mode generically.
        """

        def build(cmp_type: int):
            @pl.program
            class Prog:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    src: pl.Tensor[[16, 16], pl.INT32],
                    out: pl.Out[pl.Tensor[[16, 16], pl.INT32]],
                ) -> pl.Tensor[[16, 16], pl.INT32]:
                    src_tile: pl.Tile[[16, 16], pl.INT32] = pl.load(src, [0, 0], [16, 16])
                    mask: pl.Tile[[16, 32], pl.UINT8] = pl.tile.cmps(src_tile, 0, cmp_type=cmp_type)
                    tmp: pl.Tile[[1, 16], pl.INT32] = pl.tile.create([1, 16], dtype=pl.INT32)
                    result: pl.Tile[[16, 16], pl.INT32] = pl.tile.sels(mask, src_tile, tmp, -3)
                    return pl.store(result, [0, 0], out)

            return Prog

        for ordering in (2, 3, 4, 5):  # lt, le, gt, ge
            with pytest.raises(ValueError, match="ordering comparison"):
                self._generate_mlir(build(ordering), BackendType.Ascend910)

        for equality in (0, 1):  # eq, ne
            assert "pto.tcmps" in self._generate_mlir(build(equality), BackendType.Ascend910)
        assert "pto.tcmps" in self._generate_mlir(build(4), BackendType.Ascend950)

    def test_tsels_tmp_may_alias_src_only_on_a5(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                mask_in: pl.Tensor[[2, 16], pl.INT32],
                src: pl.Tensor[[2, 16], pl.INT32],
                out: pl.Out[pl.Tensor[[2, 16], pl.INT32]],
            ) -> pl.Tensor[[2, 16], pl.INT32]:
                mask: pl.Tile[[2, 16], pl.INT32] = pl.load(mask_in, [0, 0], [2, 16])
                src_tile: pl.Tile[[2, 16], pl.INT32] = pl.load(src, [0, 0], [2, 16])
                result: pl.Tile[[2, 16], pl.INT32] = pl.tile.sels(mask, src_tile, src_tile, -3)
                return pl.store(result, [0, 0], out)

        with pytest.raises(ValueError, match="tmp overlaps src"):
            self._generate_mlir(Prog, BackendType.Ascend910)

        a5_line = self._op_line(self._generate_mlir(Prog, BackendType.Ascend950), "pto.tsels")
        a5_ins, a5_outs = self._ins_outs_ssas(a5_line)
        assert a5_ins[1] == a5_ins[2]
        self._assert_named_ssas(a5_outs, ["result"])

    def test_tsels_tmp_may_alias_mask_only_on_a5(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                mask_in: pl.Tensor[[2, 16], pl.INT32],
                src: pl.Tensor[[2, 16], pl.INT32],
                out: pl.Out[pl.Tensor[[2, 16], pl.INT32]],
            ) -> pl.Tensor[[2, 16], pl.INT32]:
                mask: pl.Tile[[2, 16], pl.INT32] = pl.load(mask_in, [0, 0], [2, 16])
                src_tile: pl.Tile[[2, 16], pl.INT32] = pl.load(src, [0, 0], [2, 16])
                result: pl.Tile[[2, 16], pl.INT32] = pl.tile.sels(mask, src_tile, mask, -3)
                return pl.store(result, [0, 0], out)

        with pytest.raises(ValueError, match="tmp overlaps mask"):
            self._generate_mlir(Prog, BackendType.Ascend910)

        a5_line = self._op_line(self._generate_mlir(Prog, BackendType.Ascend950), "pto.tsels")
        a5_ins, a5_outs = self._ins_outs_ssas(a5_line)
        assert a5_ins[0] == a5_ins[2]
        self._assert_named_ssas(a5_outs, ["result"])

    def test_tsels_a2a3_rejects_overlapping_tmp_view(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                mask_in: pl.Tensor[[2, 16], pl.INT32],
                src: pl.Tensor[[2, 24], pl.INT32],
                out: pl.Out[pl.Tensor[[2, 16], pl.INT32]],
            ) -> pl.Tensor[[2, 16], pl.INT32]:
                mask: pl.Tile[[2, 16], pl.INT32] = pl.load(mask_in, [0, 0], [2, 16])
                base: pl.Tile[[2, 24], pl.INT32] = pl.load(src, [0, 0], [2, 24])
                src_view: pl.Tile[[2, 16], pl.INT32] = pl.tile.slice(base, [2, 16], [0, 0])
                tmp_view: pl.Tile[[2, 16], pl.INT32] = pl.tile.slice(base, [2, 16], [0, 8])
                result: pl.Tile[[2, 16], pl.INT32] = pl.tile.sels(mask, src_view, tmp_view, -3)
                return pl.store(result, [0, 0], out)

        with pytest.raises(ValueError, match="tmp overlaps src"):
            self._generate_mlir(Prog, BackendType.Ascend910)

        assert "pto.tsels" in self._generate_mlir(Prog, BackendType.Ascend950)

    def test_tsels_a2a3_keeps_caller_tmp(self):
        """A2/A3 preserves an explicit caller tmp instead of synthesizing sels_tmp."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                mask_in: pl.Tensor[[2, 16], pl.INT32],
                src_in: pl.Tensor[[2, 16], pl.INT32],
                tmp_in: pl.Tensor[[2, 16], pl.INT32],
                out: pl.Out[pl.Tensor[[2, 16], pl.INT32]],
            ) -> pl.Tensor[[2, 16], pl.INT32]:
                mask: pl.Tile[[2, 16], pl.INT32] = pl.load(mask_in, [0, 0], [2, 16])
                src: pl.Tile[[2, 16], pl.INT32] = pl.load(src_in, [0, 0], [2, 16])
                tmp: pl.Tile[[2, 16], pl.INT32] = pl.load(tmp_in, [0, 0], [2, 16])
                result: pl.Tile[[2, 16], pl.INT32] = pl.tile.sels(mask, src, tmp, -3)
                keep_src_live: pl.Tile[[2, 16], pl.INT32] = pl.tile.add(src, result)
                return pl.store(keep_src_live, [0, 0], out)

        mlir = self._generate_mlir(Prog, BackendType.Ascend910)
        line = self._op_line(mlir, "pto.tsels")
        ins, outs = self._ins_outs_ssas(line)
        self._assert_named_ssas(ins[:3], ["mask", "src", "tmp"])
        self._assert_named_ssas(outs, ["result"])

    def test_tprelu_emits_target_specific_exact_operands(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 16], pl.FP32],
                slope: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                src_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(src, [0, 0], [16, 16])
                slope_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(slope, [0, 0], [16, 16])
                tmp: pl.Tile[[17, 32], pl.UINT8] = pl.tile.create([17, 32], dtype=pl.UINT8)
                result: pl.Tile[[16, 16], pl.FP32] = pl.tile.prelu(src_tile, slope_tile, tmp)
                return pl.store(result, [0, 0], out)

        a3_line = self._op_line(self._generate_mlir(Prog, BackendType.Ascend910), "pto.tprelu")
        a3_ins, a3_outs = self._ins_outs_ssas(a3_line)
        self._assert_named_ssas(a3_ins, ["prelu_src_view", "prelu_slope_view", "prelu_tmp_view"])
        self._assert_named_ssas(a3_outs, ["prelu_dst_view"])
        assert "v_row=16" in a3_line and "v_row=?" not in a3_line.split("pto.tprelu", 1)[1]

        a5_line = self._op_line(self._generate_mlir(Prog, BackendType.Ascend950), "pto.tprelu")
        a5_ins, a5_outs = self._ins_outs_ssas(a5_line)
        self._assert_named_ssas(a5_ins, ["src_tile", "slope_tile", "tmp"])
        self._assert_named_ssas(a5_outs, ["result"])

    def test_tprelu_signed_scratch_is_a5_only(self):
        """A2/A3 requires UINT8 scratch; caller-provided signed tmp is rejected there."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 16], pl.FP32],
                slope: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                src_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(src, [0, 0], [16, 16])
                slope_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(slope, [0, 0], [16, 16])
                tmp: pl.Tile[[17, 32], pl.INT8] = pl.tile.create([17, 32], dtype=pl.INT8)
                result: pl.Tile[[16, 16], pl.FP32] = pl.tile.prelu(src_tile, slope_tile, tmp)
                return pl.store(result, [0, 0], out)

        with pytest.raises(ValueError, match="UINT8 tmp scratch"):
            self._generate_mlir(Prog, BackendType.Ascend910)

        a5_line = self._op_line(self._generate_mlir(Prog, BackendType.Ascend950), "pto.tprelu")
        a5_ins, a5_outs = self._ins_outs_ssas(a5_line)
        self._assert_named_ssas(a5_ins, ["src_tile", "slope_tile", "tmp"])
        self._assert_named_ssas(a5_outs, ["result"])

    def test_tprelu_a3_rejects_overlapping_views_but_a5_accepts_them(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 24], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                base: pl.Tile[[16, 24], pl.FP32] = pl.load(src, [0, 0], [16, 24])
                src_view: pl.Tile[[16, 16], pl.FP32] = pl.tile.slice(base, [16, 16], [0, 0])
                slope_view: pl.Tile[[16, 16], pl.FP32] = pl.tile.slice(base, [16, 16], [0, 8])
                tmp: pl.Tile[[17, 32], pl.UINT8] = pl.tile.create([17, 32], dtype=pl.UINT8)
                result: pl.Tile[[16, 16], pl.FP32] = pl.tile.prelu(src_view, slope_view, tmp)
                return pl.store(result, [0, 0], out)

        with pytest.raises(ValueError, match="src overlaps slope"):
            self._generate_mlir(Prog, BackendType.Ascend910)

        mlir = self._generate_mlir(Prog, BackendType.Ascend950)
        line = self._op_line(mlir, "pto.tprelu")
        ins, outs = self._ins_outs_ssas(line)
        subview_results = [
            subview_line.split("=", 1)[0].strip()
            for subview_line in mlir.splitlines()
            if "= pto.subview " in subview_line
        ]
        assert ins[:2] == subview_results[:2]
        self._assert_named_ssas(ins[2:], ["tmp"])
        self._assert_named_ssas(outs, ["result"])

    def test_tprelu_undersized_tmp_is_rejected_on_a2a3(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 16], pl.FP32],
                slope: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                src_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(src, [0, 0], [16, 16])
                slope_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(slope, [0, 0], [16, 16])
                # One row (still undersized, which is what this asserts) but 32
                # bytes wide, so the tmp can actually be allocated.
                tmp: pl.Tile[[1, 32], pl.UINT8] = pl.tile.create([1, 32], dtype=pl.UINT8)
                result: pl.Tile[[16, 16], pl.FP32] = pl.tile.prelu(src_tile, slope_tile, tmp)
                return pl.store(result, [0, 0], out)

        with pytest.raises(ValueError, match="physical rows"):
            self._generate_mlir(Prog, BackendType.Ascend910)

        line = self._op_line(self._generate_mlir(Prog, BackendType.Ascend950), "pto.tprelu")
        ins, outs = self._ins_outs_ssas(line)
        self._assert_named_ssas(ins, ["src_tile", "slope_tile", "tmp"])
        self._assert_named_ssas(outs, ["result"])

    def test_tprelu_a3_rejects_tmp_with_insufficient_valid_columns(self):
        """Exercise the packed-column bound independently of the row bound."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 16], pl.FP32],
                slope: pl.Tensor[[16, 16], pl.FP32],
                tmp_in: pl.Tensor[[17, 32], pl.UINT8],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                src_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(src, [0, 0], [16, 16])
                slope_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(slope, [0, 0], [16, 16])
                tmp: pl.Tile[[17, 32], pl.UINT8] = pl.load(tmp_in, [0, 0], [17, 32], valid_shape=[17, 1])
                result: pl.Tile[[16, 16], pl.FP32] = pl.tile.prelu(src_tile, slope_tile, tmp)
                return pl.store(result, [0, 0], out)

        with pytest.raises(ValueError, match="valid columns"):
            self._generate_mlir(Prog, BackendType.Ascend910)

        line = self._op_line(self._generate_mlir(Prog, BackendType.Ascend950), "pto.tprelu")
        ins, outs = self._ins_outs_ssas(line)
        self._assert_named_ssas(ins, ["src_tile", "slope_tile", "tmp"])
        self._assert_named_ssas(outs, ["result"])

    def test_tprelu_a2a3_rejects_unproven_dynamic_tmp_rows(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 16], pl.FP32],
                slope: pl.Tensor[[16, 16], pl.FP32],
                tmp_in: pl.Tensor[[17, 32], pl.UINT8],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
                rows: pl.Scalar[pl.INDEX],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                src_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(src, [0, 0], [16, 16], valid_shape=[rows, 16])
                slope_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(
                    slope, [0, 0], [16, 16], valid_shape=[rows, 16]
                )
                tmp: pl.Tile[[17, 32], pl.UINT8] = pl.load(tmp_in, [0, 0], [17, 32])
                result: pl.Tile[[16, 16], pl.FP32] = pl.tile.prelu(src_tile, slope_tile, tmp)
                return pl.store(result, [0, 0], out)

        with pytest.raises(ValueError, match="physical rows"):
            self._generate_mlir(Prog, BackendType.Ascend910)

    def test_tprelu_a2a3_rejects_unproven_dynamic_tmp_columns(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 16], pl.FP32],
                slope: pl.Tensor[[16, 16], pl.FP32],
                tmp_in: pl.Tensor[[17, 32], pl.UINT8],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
                cols: pl.Scalar[pl.INDEX],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                src_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(src, [0, 0], [16, 16], valid_shape=[16, cols])
                slope_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(
                    slope, [0, 0], [16, 16], valid_shape=[16, cols]
                )
                tmp: pl.Tile[[17, 32], pl.UINT8] = pl.load(tmp_in, [0, 0], [17, 32], valid_shape=[17, 2])
                result: pl.Tile[[16, 16], pl.FP32] = pl.tile.prelu(src_tile, slope_tile, tmp)
                return pl.store(result, [0, 0], out)

        with pytest.raises(ValueError, match="valid columns"):
            self._generate_mlir(Prog, BackendType.Ascend910)


class TestRemainderFamilyCodegen:
    """The four public tile APIs lower to their exact PTOAS instructions."""

    @staticmethod
    def _generate_mlir(program_cls, backend_type=BackendType.Ascend910) -> str:
        backend.reset_for_testing()
        backend.set_backend_type(backend_type)
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program_cls)
        funcs = list(optimized.functions.values())
        assert funcs, "Program has no functions"
        single = ir.Program([funcs[0]], funcs[0].name, optimized.span)
        return codegen.PTOCodegen().generate(single)

    @staticmethod
    def _op_line(mlir: str, op_name: str) -> str:
        line = next((line for line in mlir.splitlines() if f"{op_name} " in line), "")
        assert line, f"{op_name} not found in MLIR:\n{mlir}"
        return line

    @staticmethod
    def _ins_operand_count(line: str) -> int:
        ins_start = line.find("ins(")
        ins_end = line.find(")", ins_start)
        assert ins_start != -1 and ins_end != -1, f"ins(...) clause not found in: {line}"
        operands = line[ins_start + len("ins(") : ins_end].split(":", 1)[0]
        return operands.count(",") + 1

    def test_exact_remainder_op_names_and_arities(self):
        @pl.program
        class RemainderProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 16], pl.FP32],
                rhs: pl.Tensor[[16, 16], pl.FP32],
                out: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                lhs_tile = pl.load(lhs, [0, 0], [16, 16])
                rhs_tile = pl.load(rhs, [0, 0], [16, 16])
                tmp2: pl.Tile[[2, 272], pl.FP32] = pl.tile.create(
                    [2, 272], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                tmp1: pl.Tile[[2, 272], pl.FP32] = pl.tile.create(
                    [2, 272], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                out = pl.store(pl.tile.rem(lhs_tile, rhs_tile, tmp2), [0, 0], out)
                out = pl.store(pl.tile.rems(lhs_tile, -3.0, tmp1), [0, 0], out)
                out = pl.store(pl.tile.fmod(lhs_tile, rhs_tile), [0, 0], out)
                out = pl.store(pl.tile.fmods(lhs_tile, -3.0), [0, 0], out)
                return out

        mlir = self._generate_mlir(RemainderProgram)
        expected_arities = {
            "pto.trem": 3,
            "pto.trems": 3,
            "pto.tfmod": 2,
            "pto.tfmods": 2,
        }
        for op_name, arity in expected_arities.items():
            line = self._op_line(mlir, op_name)
            assert self._ins_operand_count(line) == arity
            assert ") outs(" in line

    @pytest.mark.parametrize(
        "op_name,pto_name,attr_kind",
        [
            pytest.param("rem", "pto.trem", "rem_precision", id="trem"),
            pytest.param("fmod", "pto.tfmod", "fmod_precision", id="tfmod"),
        ],
    )
    def test_tile_remainder_precision_attribute(self, op_name, pto_name, attr_kind):
        def make_rem_program(high_precision):
            @pl.program
            class RemProgram:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    lhs: pl.Tensor[[16, 16], pl.FP32],
                    rhs: pl.Tensor[[16, 16], pl.FP32],
                    out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
                ) -> pl.Tensor[[16, 16], pl.FP32]:
                    lhs_tile = pl.load(lhs, [0, 0], [16, 16])
                    rhs_tile = pl.load(rhs, [0, 0], [16, 16])
                    tmp: pl.Tile[[2, 912], pl.FP32] = pl.tile.create(
                        [2, 912], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                    )
                    result = pl.tile.rem(lhs_tile, rhs_tile, tmp, high_precision=high_precision)
                    return pl.store(result, [0, 0], out)

            return RemProgram

        def make_fmod_program(high_precision):
            @pl.program
            class FmodProgram:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    lhs: pl.Tensor[[16, 16], pl.FP32],
                    rhs: pl.Tensor[[16, 16], pl.FP32],
                    out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
                ) -> pl.Tensor[[16, 16], pl.FP32]:
                    lhs_tile = pl.load(lhs, [0, 0], [16, 16])
                    rhs_tile = pl.load(rhs, [0, 0], [16, 16])
                    result = pl.tile.fmod(lhs_tile, rhs_tile, high_precision=high_precision)
                    return pl.store(result, [0, 0], out)

            return FmodProgram

        make_program = make_rem_program if op_name == "rem" else make_fmod_program

        default_line = self._op_line(self._generate_mlir(make_program(False)), pto_name)
        high_precision_line = self._op_line(self._generate_mlir(make_program(True)), pto_name)
        assert "precisionType" not in default_line
        assert f"{{precisionType = #pto<{attr_kind} high_precision>}}" in high_precision_line
        assert high_precision_line.index("outs(") < high_precision_line.index("precisionType")

    @pytest.mark.parametrize(
        "op_name,dtype",
        [
            pytest.param("rem", pl.FP16, id="trem-fp16"),
            pytest.param("rem", pl.UINT32, id="trem-uint32"),
            pytest.param("rems", pl.INT16, id="trems-int16"),
            pytest.param("fmod", pl.INT32, id="tfmod-int32"),
            pytest.param("fmods", pl.FP16, id="tfmods-fp16"),
        ],
    )
    def test_a2a3_rejects_unsupported_remainder_dtypes(self, op_name, dtype):
        if op_name == "rem":

            @pl.program
            class UnsupportedRemProgram:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    lhs: pl.Tensor[[16, 16], dtype],
                    rhs: pl.Tensor[[16, 16], dtype],
                    out: pl.Out[pl.Tensor[[16, 16], dtype]],
                ) -> pl.Tensor[[16, 16], dtype]:
                    lhs_tile = pl.load(lhs, [0, 0], [16, 16])
                    rhs_tile = pl.load(rhs, [0, 0], [16, 16])
                    tmp: pl.Tile[[2, 272], dtype] = pl.tile.create(
                        [2, 272], dtype=dtype, target_memory=pl.MemorySpace.Vec
                    )
                    result = pl.tile.rem(lhs_tile, rhs_tile, tmp)
                    return pl.store(result, [0, 0], out)

            program_cls = UnsupportedRemProgram

        elif op_name == "rems":

            @pl.program
            class UnsupportedRemsProgram:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    lhs: pl.Tensor[[16, 16], dtype],
                    rhs: pl.Tensor[[16, 16], dtype],
                    out: pl.Out[pl.Tensor[[16, 16], dtype]],
                ) -> pl.Tensor[[16, 16], dtype]:
                    lhs_tile = pl.load(lhs, [0, 0], [16, 16])
                    tmp: pl.Tile[[2, 272], dtype] = pl.tile.create(
                        [2, 272], dtype=dtype, target_memory=pl.MemorySpace.Vec
                    )
                    result = pl.tile.rems(lhs_tile, 3, tmp)
                    return pl.store(result, [0, 0], out)

            program_cls = UnsupportedRemsProgram

        elif op_name == "fmod":

            @pl.program
            class UnsupportedFmodProgram:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    lhs: pl.Tensor[[16, 16], dtype],
                    rhs: pl.Tensor[[16, 16], dtype],
                    out: pl.Out[pl.Tensor[[16, 16], dtype]],
                ) -> pl.Tensor[[16, 16], dtype]:
                    lhs_tile = pl.load(lhs, [0, 0], [16, 16])
                    rhs_tile = pl.load(rhs, [0, 0], [16, 16])
                    result = pl.tile.fmod(lhs_tile, rhs_tile)
                    return pl.store(result, [0, 0], out)

            program_cls = UnsupportedFmodProgram

        else:

            @pl.program
            class UnsupportedFmodsProgram:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    lhs: pl.Tensor[[16, 16], dtype],
                    rhs: pl.Tensor[[16, 16], dtype],
                    out: pl.Out[pl.Tensor[[16, 16], dtype]],
                ) -> pl.Tensor[[16, 16], dtype]:
                    lhs_tile = pl.load(lhs, [0, 0], [16, 16])
                    result = pl.tile.fmods(lhs_tile, pl.const(3.0, dtype))
                    return pl.store(result, [0, 0], out)

            program_cls = UnsupportedFmodsProgram

        with pytest.raises(ValueError, match=r"not supported on A2/A3"):
            self._generate_mlir(program_cls)

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize("op_name", ["rem", "rems"])
    def test_a2a3_accepts_int32_floor_remainder(self, tmp_path, op_name):
        if op_name == "rem":

            @pl.program
            class Int32RemProgram:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    lhs: pl.Tensor[[16, 16], pl.INT32],
                    rhs: pl.Tensor[[16, 16], pl.INT32],
                    out: pl.Out[pl.Tensor[[16, 16], pl.INT32]],
                ) -> pl.Tensor[[16, 16], pl.INT32]:
                    lhs_tile = pl.load(lhs, [0, 0], [16, 16])
                    rhs_tile = pl.load(rhs, [0, 0], [16, 16])
                    tmp: pl.Tile[[2, 272], pl.INT32] = pl.tile.create(
                        [2, 272], dtype=pl.INT32, target_memory=pl.MemorySpace.Vec
                    )
                    result = pl.tile.rem(lhs_tile, rhs_tile, tmp)
                    return pl.store(result, [0, 0], out)

            program_cls = Int32RemProgram

        else:

            @pl.program
            class Int32RemsProgram:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    lhs: pl.Tensor[[16, 16], pl.INT32],
                    rhs: pl.Tensor[[16, 16], pl.INT32],
                    out: pl.Out[pl.Tensor[[16, 16], pl.INT32]],
                ) -> pl.Tensor[[16, 16], pl.INT32]:
                    lhs_tile = pl.load(lhs, [0, 0], [16, 16])
                    tmp: pl.Tile[[2, 272], pl.INT32] = pl.tile.create(
                        [2, 272], dtype=pl.INT32, target_memory=pl.MemorySpace.Vec
                    )
                    result = pl.tile.rems(lhs_tile, 3, tmp)
                    return pl.store(result, [0, 0], out)

            program_cls = Int32RemsProgram

        pto_name = "pto.trem" if op_name == "rem" else "pto.trems"
        mlir = self._generate_mlir(program_cls)
        assert pto_name in mlir
        # The ISA never writes TREM/TREMS sources, so no restore cast follows.
        assert "pto.tcvt" not in mlir
        if find_ptoas_binary() is None:
            pytest.skip("PTOAS is not available")
        cpp = pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))
        assert "TCVT(" not in cpp

    @pytest.mark.parametrize("scalar", [-(2**24) - 1, 2**24 + 1])
    def test_a2a3_rejects_out_of_domain_int32_rems_constant(self, scalar):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 16], pl.INT32],
                out: pl.Out[pl.Tensor[[16, 16], pl.INT32]],
            ) -> pl.Tensor[[16, 16], pl.INT32]:
                src_tile = pl.load(src, [0, 0], [16, 16])
                tmp: pl.Tile[[2, 272], pl.INT32] = pl.tile.create(
                    [2, 272], dtype=pl.INT32, target_memory=pl.MemorySpace.Vec
                )
                result = pl.tile.rems(src_tile, scalar, tmp)
                return pl.store(result, [0, 0], out)

        with pytest.raises(ValueError, match=r"INT32 scalar in \[-2\^24, 2\^24\]"):
            self._generate_mlir(Program)

    @pytest.mark.parametrize(
        "op_name,valid_shape",
        [
            pytest.param("rems", [0, 16], id="trems-zero-row"),
            pytest.param("fmods", [16, 0], id="tfmods-zero-col"),
        ],
    )
    def test_a2a3_scalar_remainder_rejects_zero_valid_extent(self, op_name, valid_shape):
        if op_name == "rems":

            @pl.program
            class ZeroRemsProgram:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    src: pl.Tensor[[16, 16], pl.FP32],
                    out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
                ) -> pl.Tensor[[16, 16], pl.FP32]:
                    src_tile = pl.load(src, [0, 0], [16, 16], valid_shape=valid_shape)
                    tmp: pl.Tile[[2, 272], pl.FP32] = pl.tile.create(
                        [2, 272], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                    )
                    result = pl.tile.rems(src_tile, 3.0, tmp)
                    return pl.store(result, [0, 0], out)

            program_cls = ZeroRemsProgram

        else:

            @pl.program
            class ZeroFmodsProgram:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    src: pl.Tensor[[16, 16], pl.FP32],
                    out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
                ) -> pl.Tensor[[16, 16], pl.FP32]:
                    src_tile = pl.load(src, [0, 0], [16, 16], valid_shape=valid_shape)
                    result = pl.tile.fmods(src_tile, 3.0)
                    return pl.store(result, [0, 0], out)

            program_cls = ZeroFmodsProgram

        with pytest.raises(ValueError, match="valid_shape extent to be provably positive"):
            self._generate_mlir(program_cls, BackendType.Ascend910)
        assert "pto." in self._generate_mlir(program_cls, BackendType.Ascend950)

    @pytest.mark.parametrize("op_name", ["rems", "fmods"])
    @pytest.mark.parametrize("axis", ["row", "column"])
    def test_a2a3_scalar_remainder_rejects_unproven_dynamic_valid_extent(self, op_name, axis):
        if op_name == "rems" and axis == "row":

            @pl.program
            class DynamicRowRemsProgram:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    src: pl.Tensor[[16, 16], pl.FP32],
                    out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
                    rows: pl.Scalar[pl.INDEX],
                ) -> pl.Tensor[[16, 16], pl.FP32]:
                    src_tile = pl.load(src, [0, 0], [16, 16], valid_shape=[rows, 16])
                    tmp: pl.Tile[[2, 272], pl.FP32] = pl.tile.create(
                        [2, 272], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                    )
                    result = pl.tile.rems(src_tile, 3.0, tmp)
                    return pl.store(result, [0, 0], out)

            program_cls = DynamicRowRemsProgram

        elif op_name == "rems":

            @pl.program
            class DynamicColumnRemsProgram:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    src: pl.Tensor[[16, 16], pl.FP32],
                    out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
                    columns: pl.Scalar[pl.INDEX],
                ) -> pl.Tensor[[16, 16], pl.FP32]:
                    src_tile = pl.load(src, [0, 0], [16, 16], valid_shape=[16, columns])
                    tmp: pl.Tile[[2, 272], pl.FP32] = pl.tile.create(
                        [2, 272], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                    )
                    result = pl.tile.rems(src_tile, 3.0, tmp)
                    return pl.store(result, [0, 0], out)

            program_cls = DynamicColumnRemsProgram

        elif axis == "row":

            @pl.program
            class DynamicRowFmodsProgram:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    src: pl.Tensor[[16, 16], pl.FP32],
                    out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
                    rows: pl.Scalar[pl.INDEX],
                ) -> pl.Tensor[[16, 16], pl.FP32]:
                    src_tile = pl.load(src, [0, 0], [16, 16], valid_shape=[rows, 16])
                    result = pl.tile.fmods(src_tile, 3.0)
                    return pl.store(result, [0, 0], out)

            program_cls = DynamicRowFmodsProgram

        else:

            @pl.program
            class DynamicColumnFmodsProgram:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    src: pl.Tensor[[16, 16], pl.FP32],
                    out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
                    columns: pl.Scalar[pl.INDEX],
                ) -> pl.Tensor[[16, 16], pl.FP32]:
                    src_tile = pl.load(src, [0, 0], [16, 16], valid_shape=[16, columns])
                    result = pl.tile.fmods(src_tile, 3.0)
                    return pl.store(result, [0, 0], out)

            program_cls = DynamicColumnFmodsProgram

        with pytest.raises(ValueError, match="valid_shape extent to be provably positive"):
            self._generate_mlir(program_cls, BackendType.Ascend910)

    @pytest.mark.parametrize("capacity_kind", ["physical-cols", "dynamic-rows", "independent-cols"])
    def test_a2a3_remainder_requires_proven_scratch_capacity(self, capacity_kind):
        if capacity_kind == "physical-cols":

            @pl.program
            class PhysicalColumnCapacityProgram:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    lhs: pl.Tensor[[1, 64], pl.FP32],
                    rhs: pl.Tensor[[1, 64], pl.FP32],
                    tmp_in: pl.Tensor[[2, 16], pl.FP32],
                    out: pl.Out[pl.Tensor[[1, 64], pl.FP32]],
                    cols: pl.Scalar[pl.INDEX],
                ) -> pl.Tensor[[1, 64], pl.FP32]:
                    lhs_tile = pl.load(lhs, [0, 0], [1, 64], valid_shape=[1, cols])
                    rhs_tile = pl.load(rhs, [0, 0], [1, 64], valid_shape=[1, cols])
                    tmp = pl.load(tmp_in, [0, 0], [2, 16])
                    result = pl.tile.rem(lhs_tile, rhs_tile, tmp)
                    return pl.store(result, [0, 0], out)

            program_cls = PhysicalColumnCapacityProgram
            match = "tmp physical columns"
        elif capacity_kind == "dynamic-rows":

            @pl.program
            class DynamicRowCapacityProgram:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    lhs: pl.Tensor[[8, 16], pl.FP32],
                    rhs: pl.Tensor[[8, 16], pl.FP32],
                    tmp_in: pl.Tensor[[2, 32], pl.FP32],
                    out: pl.Out[pl.Tensor[[8, 16], pl.FP32]],
                    tmp_rows: pl.Scalar[pl.INDEX],
                ) -> pl.Tensor[[8, 16], pl.FP32]:
                    lhs_tile = pl.load(lhs, [0, 0], [8, 16])
                    rhs_tile = pl.load(rhs, [0, 0], [8, 16])
                    tmp = pl.load(tmp_in, [0, 0], [2, 32], valid_shape=[tmp_rows, 32])
                    result = pl.tile.rem(lhs_tile, rhs_tile, tmp)
                    return pl.store(result, [0, 0], out)

            program_cls = DynamicRowCapacityProgram
            match = "tmp valid rows"
        else:

            @pl.program
            class IndependentColumnCapacityProgram:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    lhs: pl.Tensor[[8, 64], pl.FP32],
                    rhs: pl.Tensor[[8, 64], pl.FP32],
                    tmp_in: pl.Tensor[[2, 80], pl.FP32],
                    out: pl.Out[pl.Tensor[[8, 64], pl.FP32]],
                    src_cols: pl.Scalar[pl.INDEX],
                    tmp_cols: pl.Scalar[pl.INDEX],
                ) -> pl.Tensor[[8, 64], pl.FP32]:
                    lhs_tile = pl.load(lhs, [0, 0], [8, 64], valid_shape=[8, src_cols])
                    rhs_tile = pl.load(rhs, [0, 0], [8, 64], valid_shape=[8, src_cols])
                    tmp = pl.load(tmp_in, [0, 0], [2, 80], valid_shape=[2, tmp_cols])
                    result = pl.tile.rem(lhs_tile, rhs_tile, tmp)
                    return pl.store(result, [0, 0], out)

            program_cls = IndependentColumnCapacityProgram
            match = "tmp valid columns"

        with pytest.raises(ValueError, match=match):
            self._generate_mlir(program_cls, BackendType.Ascend910)
        assert "pto." in self._generate_mlir(program_cls, BackendType.Ascend950)

    @pytest.mark.parametrize("op_name", ["rem", "rems"])
    def test_a2a3_remainder_rejects_tmp_aliasing_source(self, op_name):
        if op_name == "rem":

            @pl.program
            class ExactAliasRemProgram:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    lhs: pl.Tensor[[2, 16], pl.FP32],
                    rhs: pl.Tensor[[2, 16], pl.FP32],
                    out: pl.Out[pl.Tensor[[2, 16], pl.FP32]],
                ) -> pl.Tensor[[2, 16], pl.FP32]:
                    lhs_tile = pl.load(lhs, [0, 0], [2, 16])
                    rhs_tile = pl.load(rhs, [0, 0], [2, 16])
                    result = pl.tile.rem(lhs_tile, rhs_tile, lhs_tile)
                    return pl.store(result, [0, 0], out)

            program_cls = ExactAliasRemProgram

        else:

            @pl.program
            class ExactAliasRemsProgram:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    src: pl.Tensor[[2, 16], pl.FP32],
                    out: pl.Out[pl.Tensor[[2, 16], pl.FP32]],
                ) -> pl.Tensor[[2, 16], pl.FP32]:
                    src_tile = pl.load(src, [0, 0], [2, 16])
                    result = pl.tile.rems(src_tile, 3.0, src_tile)
                    return pl.store(result, [0, 0], out)

            program_cls = ExactAliasRemsProgram

        with pytest.raises(ValueError, match="tmp not to overlap source operand 0"):
            self._generate_mlir(program_cls, BackendType.Ascend910)
        assert "pto." in self._generate_mlir(program_cls, BackendType.Ascend950)

    def test_a2a3_rem_rejects_overlapping_tmp_subview(self):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                base_in: pl.Tensor[[2, 24], pl.FP32],
                rhs: pl.Tensor[[2, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[2, 16], pl.FP32]],
            ) -> pl.Tensor[[2, 16], pl.FP32]:
                base = pl.load(base_in, [0, 0], [2, 24])
                rhs_tile = pl.load(rhs, [0, 0], [2, 16])
                src = pl.tile.slice(base, [2, 16], [0, 0])
                tmp = pl.tile.slice(base, [2, 16], [0, 8])
                result = pl.tile.rem(src, rhs_tile, tmp)
                return pl.store(result, [0, 0], out)

        with pytest.raises(ValueError, match="tmp not to overlap source operand 0"):
            self._generate_mlir(Program, BackendType.Ascend910)

    @pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
    @pytest.mark.parametrize("dtype", [pl.INT32, pl.FP32])
    @pytest.mark.parametrize("rhs_offset", [0, 8], ids=["same-view", "partial-overlap"])
    def test_remainder_source_alias_contract(self, backend_type, dtype, rhs_offset):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                source: pl.Tensor[[2, 24], dtype],
                out: pl.Out[pl.Tensor[[2, 16], dtype]],
                source_after: pl.Out[pl.Tensor[[2, 16], dtype]],
            ) -> tuple[pl.Tensor[[2, 16], dtype], pl.Tensor[[2, 16], dtype]]:
                base = pl.load(source, [0, 0], [2, 24])
                a = pl.tile.slice(base, [2, 16], [0, 0])
                b = pl.tile.slice(base, [2, 16], [0, rhs_offset])
                tmp = pl.tile.create([2, 64], dtype=dtype, target_memory=pl.MemorySpace.Vec)
                value = pl.tile.rem(a, b, tmp)
                out = pl.store(value, [0, 0], out)
                source_after = pl.store(a, [0, 0], source_after)
                return out, source_after

        # The ISA never writes TREM sources, so overlapping sources are legal.
        mlir = self._generate_mlir(Program, backend_type)
        assert "pto.trem " in mlir
        assert "pto.tcvt " not in mlir

    def test_a2a3_rem_rejects_tmp_aliasing_rhs(self):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[2, 16], pl.FP32],
                rhs: pl.Tensor[[2, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[2, 16], pl.FP32]],
            ) -> pl.Tensor[[2, 16], pl.FP32]:
                lhs_tile = pl.load(lhs, [0, 0], [2, 16])
                rhs_tile = pl.load(rhs, [0, 0], [2, 16])
                result = pl.tile.rem(lhs_tile, rhs_tile, rhs_tile)
                return pl.store(result, [0, 0], out)

        with pytest.raises(ValueError, match="tmp not to overlap source operand 1"):
            self._generate_mlir(Program, BackendType.Ascend910)

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize(
        "op_name,dtype,width,high_precision,required_cols",
        [
            ("rem", pl.FP32, 64, False, 80),
            ("rems", pl.FP32, 64, False, 80),
            # INT32 keeps three (TREM) or two (TREMS) data areas in tmp.
            ("rem", pl.INT32, 64, False, 208),
            ("rems", pl.INT32, 64, False, 144),
            ("rem", pl.FP32, 64, True, 912),
            ("rem", pl.FP32, 128, True, 1680),
            ("rem", pl.FP32, 256, True, 3344),
            ("rem", pl.FP32, 576, True, 6880),  # Nine vectors share an eight-vector compensation batch.
        ],
    )
    @pytest.mark.parametrize("shortfall", [0, 1])
    def test_a2a3_remainder_scratch_workspace(
        self, tmp_path, capfd, op_name, dtype, width, high_precision, required_cols, shortfall
    ):
        # A one-column shortfall must fail even when physical UB padding would
        # supply those bytes: PTO-ISA also checks tmp's valid column extent.
        scratch_cols = required_cols - shortfall
        is_rem = op_name == "rem"
        scratch_rows = 2 if is_rem else 1
        scalar = 3 if dtype == pl.INT32 else 3.0

        if is_rem:

            @pl.program
            class RemProgram:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    lhs: pl.Tensor[[4, width], dtype],
                    rhs: pl.Tensor[[4, width], dtype],
                    out: pl.Out[pl.Tensor[[4, width], dtype]],
                ) -> pl.Tensor[[4, width], dtype]:
                    a = pl.load(lhs, [0, 0], [4, width])
                    b = pl.load(rhs, [0, 0], [4, width])
                    tmp = pl.tile.create(
                        [scratch_rows, scratch_cols], dtype=dtype, target_memory=pl.MemorySpace.Vec
                    )
                    value = pl.tile.rem(a, b, tmp, high_precision=high_precision)
                    return pl.store(value, [0, 0], out)

            program_cls = RemProgram

        else:

            @pl.program
            class RemsProgram:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    lhs: pl.Tensor[[4, width], dtype],
                    out: pl.Out[pl.Tensor[[4, width], dtype]],
                ) -> pl.Tensor[[4, width], dtype]:
                    a = pl.load(lhs, [0, 0], [4, width])
                    tmp = pl.tile.create(
                        [scratch_rows, scratch_cols], dtype=dtype, target_memory=pl.MemorySpace.Vec
                    )
                    value = pl.tile.rems(a, scalar, tmp)
                    return pl.store(value, [0, 0], out)

            program_cls = RemsProgram

        if shortfall:
            with pytest.raises(ValueError, match=r"tmp (physical|valid) columns"):
                self._generate_mlir(program_cls)
        else:
            mlir = self._generate_mlir(program_cls)
            assert ("pto.trem " if op_name == "rem" else "pto.trems ") in mlir
            if high_precision:
                assert "#pto<rem_precision high_precision>" in mlir
                assert "[HighPrecisionIgnored]" not in capfd.readouterr().err
            if find_ptoas_binary() is None:
                pytest.skip("PTOAS is not available")
            cpp = pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))
            assert ("  TREM" if is_rem else "  TREMS") in cpp


class TestTileReadWriteOffsetCodegen:
    """Scalar element offsets for tiles and GM tensor descriptors."""

    def _generate_mlir(self, program_cls) -> str:
        """Run PassManager and PTOCodegen on the given program, return MLIR string."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        optimized = pm.run_passes(program_cls)
        codegen_instance = codegen.PTOCodegen()
        funcs = list(optimized.functions.values())
        assert funcs, "Program has no functions"
        single = ir.Program([funcs[0]], funcs[0].name, optimized.span)
        return codegen_instance.generate(single)

    @pytest.mark.parametrize(
        ("layout", "steps", "expected_offset"),
        [("ND", [2, 2], 18), ("ND", [1, 1], 9), ("DN", [2, 1], 10)],
    )
    def test_tensor_window_scalar_read_write_and_alias(self, tmp_path, layout, steps, expected_offset):
        program = pl.parse_program(f"""
@pl.program
class Window:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[8, 8], pl.FP32, pl.TensorView(layout=pl.TensorLayout.{layout})],
               condition: pl.Scalar[pl.INDEX]):
        v = pl.tensor.view(x, [2, 3], offsets=[1, 1], steps={steps})
        value = pl.tensor.read(v, [1, 1])
        if condition == 1:
            updated = pl.tensor.write(v, [1, 1], value)
        else:
            updated = v
        after = pl.tensor.read(updated, [1, 1])
        pl.tensor.write(updated, [0, 0], after)
""")
        mlir = self._generate_mlir(program)
        base = re.search(r"(%\w+) = pto.addptr %arg0, %c9_index", mlir)
        assert base is not None, mlir
        # Both branches return the same descriptor. Scalar consumers use its
        # adjusted GM pointer, and add only the coordinate displacement to it.
        address = f"{base[1]}[%c{expected_offset}_index]"
        assert mlir.count(f"pto.load {address}") == 2, mlir
        assert re.search(r"pto.store %\w+, " + re.escape(address), mlir), mlir
        assert f"{base[1]}[%c0_index]" in mlir
        if find_ptoas_binary() is not None:
            pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))

    def test_tensor_window_dim_step_preserves_loaded_value(self, tmp_path):
        @pl.program
        class Window:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, x: pl.Tensor[[8, 8], pl.FP32]):
                v = pl.tensor.view(x, [2, 2], steps=[pl.tensor.dim(x, 0) // 4, 1])
                value = pl.tensor.read(v, [1, 1])
                pl.tensor.write(x, [0, 0], value)

        mlir = self._generate_mlir(Window)
        load = re.search(r"(%\w+) = pto.load .* -> f32", mlir)
        assert load is not None, mlir
        assert f"pto.store {load[1]}, " in mlir, mlir
        if find_ptoas_binary() is not None:
            pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))

    def test_tensor_window_scalar_read_with_runtime_step_and_index(self):
        @pl.program
        class Window:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self, x: pl.Tensor[[8, 8], pl.FP32], step: pl.Scalar[pl.INDEX], col: pl.Scalar[pl.INDEX]
            ):
                v = pl.tensor.view(x, [2, 3], offsets=[1, 1], steps=[1, step])
                value = pl.tensor.read(v, [1, col])
                pl.tensor.write(x, [0, 0], value)

        mlir = self._generate_mlir(Window)
        product = re.search(r"(%\w+) = arith.muli %arg2, %arg1 : index", mlir)
        assert product is not None, mlir
        offset = re.search(rf"(%\w+) = arith.addi %c8_index, {product[1]} : index", mlir)
        assert offset is not None, mlir
        assert re.search(rf"pto.load %\w+\[{offset[1]}\]", mlir), mlir

    def test_tensor_window_rank_one_bare_scalar_index(self):
        @pl.program
        class Window:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, x: pl.Tensor[[8], pl.FP32]):
                v = pl.tensor.view(x, [3], offsets=[1], steps=[2])
                value = pl.tensor.read(v, 1)
                pl.tensor.write(x, 3, value)

        mlir = self._generate_mlir(Window)
        base = re.search(r"(%\w+) = pto.addptr %arg0, %c1_index", mlir)
        assert base is not None, mlir
        assert f"pto.load {base[1]}[%c2_index]" in mlir
        assert re.search(r"pto.store %\w+, %arg0\[%c3_index\]", mlir), mlir

    def test_tile_read_constant_1d(self):
        """1D-like slice of 2D tile [1, 16], tile.read(t, [0, 3]) -> flat offset 3 -> pto.tgetval."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 16], pl.FP32],
                dst: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                t: pl.Tile[[16, 16], pl.FP32] = pl.load(src, [0, 0], [16, 16])
                val: pl.Scalar[pl.FP32] = pl.tile.read(t, [0, 3])
                pl.tile.write(t, [0, 0], val)
                return pl.store(t, [0, 0], dst)

        mlir = self._generate_mlir(Prog)
        assert "pto.tgetval" in mlir
        assert "3" in mlir

    def test_tile_read_constant_2d(self):
        """2D tile [4, 8], tile.read(t, [1, 3]) -> flat offset 11 -> pto.tgetval."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[4, 8], pl.FP32],
                dst: pl.Out[pl.Tensor[[4, 8], pl.FP32]],
            ) -> pl.Tensor[[4, 8], pl.FP32]:
                t: pl.Tile[[4, 8], pl.FP32] = pl.load(src, [0, 0], [4, 8])
                val: pl.Scalar[pl.FP32] = pl.tile.read(t, [1, 3])
                pl.tile.write(t, [0, 0], val)
                return pl.store(t, [0, 0], dst)

        mlir = self._generate_mlir(Prog)
        assert "pto.tgetval" in mlir
        assert "11" in mlir

    def test_tile_write_constant_2d(self):
        """2D tile [4, 8], tile.write(t, [1, 3], val) -> flat offset 11 -> pto.tsetval."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[4, 8], pl.FP32],
                dst: pl.Out[pl.Tensor[[4, 8], pl.FP32]],
            ) -> pl.Tensor[[4, 8], pl.FP32]:
                t: pl.Tile[[4, 8], pl.FP32] = pl.load(src, [0, 0], [4, 8])
                val: pl.Scalar[pl.FP32] = pl.tile.read(t, [0, 0])
                pl.tile.write(t, [1, 3], val)
                return pl.store(t, [0, 0], dst)

        mlir = self._generate_mlir(Prog)
        assert "pto.tsetval" in mlir
        assert "11" in mlir

    def test_tile_read_variable_2d(self):
        """2D tile [4, 8], tile.read(t, [row, col]) with variable indices -> arith.muli/arith.addi SSA."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[4, 8], pl.FP32],
                config: pl.Tensor[[2], pl.INT64],
                dst: pl.Out[pl.Tensor[[4, 8], pl.FP32]],
            ) -> pl.Tensor[[4, 8], pl.FP32]:
                t: pl.Tile[[4, 8], pl.FP32] = pl.load(src, [0, 0], [4, 8])
                row: pl.Scalar[pl.INT64] = pl.read(config, [0])
                col: pl.Scalar[pl.INT64] = pl.read(config, [1])
                val: pl.Scalar[pl.FP32] = pl.tile.read(t, [row, col])
                pl.tile.write(t, [0, 0], val)
                return pl.store(t, [0, 0], dst)

        mlir = self._generate_mlir(Prog)
        assert "pto.tgetval" in mlir, f"Expected pto.tgetval for tile.read, got:\n{mlir}"
        assert "arith.muli" in mlir, f"Expected arith.muli for dynamic flat offset, got:\n{mlir}"
        assert "arith.addi" in mlir, f"Expected arith.addi for dynamic flat offset, got:\n{mlir}"
        assert "arith.index_cast" in mlir, f"Expected arith.index_cast for INT64 -> index, got:\n{mlir}"

    def test_tile_write_variable_2d(self):
        """2D tile.write with variable indices emits arith.muli/arith.addi SSA."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[4, 8], pl.FP32],
                config: pl.Tensor[[2], pl.INT64],
                dst: pl.Out[pl.Tensor[[4, 8], pl.FP32]],
            ) -> pl.Tensor[[4, 8], pl.FP32]:
                t: pl.Tile[[4, 8], pl.FP32] = pl.load(src, [0, 0], [4, 8])
                row: pl.Scalar[pl.INT64] = pl.read(config, [0])
                col: pl.Scalar[pl.INT64] = pl.read(config, [1])
                val: pl.Scalar[pl.FP32] = pl.tile.read(t, [0, 0])
                pl.tile.write(t, [row, col], val)
                return pl.store(t, [0, 0], dst)

        mlir = self._generate_mlir(Prog)
        assert "pto.tsetval" in mlir, f"Expected pto.tsetval for tile.write, got:\n{mlir}"
        assert "arith.muli" in mlir, f"Expected arith.muli for dynamic flat offset, got:\n{mlir}"
        assert "arith.addi" in mlir, f"Expected arith.addi for dynamic flat offset, got:\n{mlir}"

    def test_tile_read_variable_2d_dynamic_i64_shape_stride(self):
        """2D tile.read with an i64 runtime shape dim must cast the stride operand to index."""

        span = ir.Span.unknown()
        rows = ir.Var("rows", ir.ScalarType(pl.INT64), span)
        cols = ir.Var("cols", ir.ScalarType(pl.INT64), span)
        row = ir.Var("row", ir.ScalarType(pl.INT64), span)
        col = ir.Var("col", ir.ScalarType(pl.INT64), span)
        memref = ir.MemRef(ir.MemorySpace.Vec, ir.ConstInt(0, pl.INT64, span), 128 * 128 * 4, 0)
        tile_view = ir.TileView(valid_shape=[rows, cols])
        tile_type = ir.TileType([rows, cols], pl.FP32, memref, tile_view, ir.MemorySpace.Vec)
        tile = ir.Var("tile", tile_type, span)
        val = ir.Var("val", ir.ScalarType(pl.FP32), span)
        indices = ir.MakeTuple([row, col], span)
        read_call = ir.Call(ir.Op("tile.read"), [tile, indices], {}, ir.ScalarType(pl.FP32), span)
        body = ir.SeqStmts([ir.AssignStmt(val, read_call, span)], span)
        func = ir.Function(
            "dynamic_shape_tile_read",
            [
                (tile, ir.ParamDirection.In),
                (rows, ir.ParamDirection.In),
                (cols, ir.ParamDirection.In),
                (row, ir.ParamDirection.In),
                (col, ir.ParamDirection.In),
            ],
            [],
            body,
            span,
            ir.FunctionType.AIV,
        )

        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        mlir = codegen.PTOCodegen().generate(ir.Program([func], "dynamic_shape_tile_read_program", span))

        assert "pto.tgetval" in mlir, f"Expected pto.tgetval for tile.read, got:\n{mlir}"
        assert "arith.addi" in mlir, f"Expected arith.addi for dynamic flat offset, got:\n{mlir}"
        # The tile descriptor and flat offset can use separate casts of the same shape argument.
        ssa = r"%[\w.$-]+"
        cols_indices = re.findall(rf"({ssa}) = arith\.index_cast %arg2 : i64 to index\b", mlir)
        row_indices = re.findall(rf"({ssa}) = arith\.index_cast %arg3 : i64 to index\b", mlir)
        assert cols_indices, f"Expected i64 cols shape dim cast to index, got:\n{mlir}"
        mul = re.search(rf"%flat_offset_mul[\w.$-]* = arith\.muli ({ssa}), ({ssa}) : index\b", mlir)
        assert mul, f"Expected arith.muli for dynamic flat offset, got:\n{mlir}"
        assert mul[1] in row_indices and mul[2] in cols_indices, (
            f"Expected dynamic stride multiply to use the casted row and cols indices, got:\n{mlir}"
        )

    def test_tile_read_variable_2d_partial(self):
        """2D tile [1, 8], tile.read(t, [0, col]) with variable col -> arith.muli/arith.addi still emitted.

        Even though the row index is constant 0, the index tuple has 2 elements so
        EmitFlatOffsetSSAFromValues computes offset = 0 * 8 + col via arith.muli/arith.addi.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[1, 8], pl.FP32],
                config: pl.Tensor[[1], pl.INT64],
                dst: pl.Out[pl.Tensor[[1, 8], pl.FP32]],
            ) -> pl.Tensor[[1, 8], pl.FP32]:
                t: pl.Tile[[1, 8], pl.FP32] = pl.load(src, [0, 0], [1, 8])
                col: pl.Scalar[pl.INT64] = pl.read(config, [0])
                val: pl.Scalar[pl.FP32] = pl.tile.read(t, [0, col])
                pl.tile.write(t, [0, 0], val)
                return pl.store(t, [0, 0], dst)

        mlir = self._generate_mlir(Prog)
        assert "pto.tgetval" in mlir, f"Expected pto.tgetval for tile.read, got:\n{mlir}"
        # 2D index [0, col] has 2 elements, so EmitFlatOffsetSSAFromValues still
        # emits arith.muli/arith.addi (offset = 0 * stride + col).
        assert "arith.muli" in mlir, f"Expected arith.muli for 2D partial-constant index, got:\n{mlir}"
        assert "arith.addi" in mlir, f"Expected arith.addi for 2D partial-constant index, got:\n{mlir}"

    def test_store_dynamic_offset_clamped_to_non_negative(self):
        """pl.store with a dynamic offset emits arith.maxsi clamp against zero.

        A runtime INT32 scalar used as a store offset (e.g. a rank-derived ring
        index) could evaluate to a negative value.  The offset must be clamped
        to non-negative before it reaches pto.partition_view, which does not
        handle negative indices.  Regression for issue #2201.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[1, 8], pl.FP32],
                config: pl.Tensor[[1], pl.INT32],
                out: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
            ) -> pl.Tensor[[1, 32], pl.FP32]:
                offset: pl.Scalar[pl.INT32] = pl.read(config, [0])
                ones: pl.Tile[[1, 8], pl.FP32] = pl.load(src, [0, 0], [1, 8])
                return pl.store(ones, [0, offset], out)

        mlir = self._generate_mlir(Prog)
        assert "arith.maxsi" in mlir, f"Expected arith.maxsi clamp for dynamic store offset, got:\n{mlir}"


class TestBroadcastOpsCodegen:
    """Tests for broadcast (expand) operations PTO code generation."""

    def _generate_mlir(self, program_cls) -> str:
        """Run PassManager and PTOCodegen on the given program, return MLIR string."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        optimized = pm.run_passes(program_cls)
        codegen_instance = codegen.PTOCodegen()
        funcs = list(optimized.functions.values())
        assert funcs, "Program has no functions"
        single = ir.Program([funcs[0]], funcs[0].name, optimized.span)
        return codegen_instance.generate(single)

    def test_col_expand_mul_codegen(self):
        """tile.col_expand_mul(tile[M,N], col_vec[1,N]) should generate pto.tcolexpandmul."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 16], pl.FP32],
                col_vec_tensor: pl.Tensor[[1, 16], pl.FP32],
                dst: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                src_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(src, [0, 0], [16, 16])
                col_tile: pl.Tile[[1, 16], pl.FP32] = pl.load(col_vec_tensor, [0, 0], [1, 16])
                result: pl.Tile[[16, 16], pl.FP32] = pl.tile.col_expand_mul(src_tile, col_tile)
                return pl.store(result, [0, 0], dst)

        mlir = self._generate_mlir(Prog)
        assert "pto.tcolexpandmul" in mlir, f"col_expand_mul should generate pto.tcolexpandmul, got:\n{mlir}"

    def test_col_expand_add_codegen(self):
        """tile.col_expand_add(tile[M,N], col_vec[1,N]) should generate pto.tcolexpandadd."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 16], pl.FP32],
                col_vec_tensor: pl.Tensor[[1, 16], pl.FP32],
                dst: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                src_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(src, [0, 0], [16, 16])
                col_tile: pl.Tile[[1, 16], pl.FP32] = pl.load(col_vec_tensor, [0, 0], [1, 16])
                result: pl.Tile[[16, 16], pl.FP32] = pl.tile.col_expand_add(src_tile, col_tile)
                return pl.store(result, [0, 0], dst)

        mlir = self._generate_mlir(Prog)
        assert "pto.tcolexpandadd" in mlir, f"col_expand_add should generate pto.tcolexpandadd, got:\n{mlir}"

    def test_col_expand_div_codegen(self):
        """tile.col_expand_div(tile[M,N], col_vec[1,N]) should generate pto.tcolexpanddiv."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 16], pl.FP32],
                col_vec_tensor: pl.Tensor[[1, 16], pl.FP32],
                dst: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                src_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(src, [0, 0], [16, 16])
                col_tile: pl.Tile[[1, 16], pl.FP32] = pl.load(col_vec_tensor, [0, 0], [1, 16])
                result: pl.Tile[[16, 16], pl.FP32] = pl.tile.col_expand_div(src_tile, col_tile)
                return pl.store(result, [0, 0], dst)

        mlir = self._generate_mlir(Prog)
        assert "pto.tcolexpanddiv" in mlir, f"col_expand_div should generate pto.tcolexpanddiv, got:\n{mlir}"

    def test_col_expand_sub_codegen(self):
        """tile.col_expand_sub(tile[M,N], col_vec[1,N]) should generate pto.tcolexpandsub."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 16], pl.FP32],
                col_vec_tensor: pl.Tensor[[1, 16], pl.FP32],
                dst: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                src_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(src, [0, 0], [16, 16])
                col_tile: pl.Tile[[1, 16], pl.FP32] = pl.load(col_vec_tensor, [0, 0], [1, 16])
                result: pl.Tile[[16, 16], pl.FP32] = pl.tile.col_expand_sub(src_tile, col_tile)
                return pl.store(result, [0, 0], dst)

        mlir = self._generate_mlir(Prog)
        assert "pto.tcolexpandsub" in mlir, f"col_expand_sub should generate pto.tcolexpandsub, got:\n{mlir}"

    def test_col_expand_codegen(self):
        """tile.col_expand(target, col_vec) should emit pto.tcolexpand with only col_vec in ins()."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 16], pl.FP32],
                col_vec_tensor: pl.Tensor[[1, 16], pl.FP32],
                dst: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                src_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(src, [0, 0], [16, 16])
                col_tile: pl.Tile[[1, 16], pl.FP32] = pl.load(col_vec_tensor, [0, 0], [1, 16])
                result: pl.Tile[[16, 16], pl.FP32] = pl.tile.col_expand(src_tile, col_tile)
                return pl.store(result, [0, 0], dst)

        mlir = self._generate_mlir(Prog)
        assert "pto.tcolexpand" in mlir, f"col_expand should generate pto.tcolexpand, got:\n{mlir}"
        # ptoas expects unary ins; two SSA values look like "ins(%a, %b : ...)".
        for line in mlir.splitlines():
            if "pto.tcolexpand" in line and "ins(" in line:
                after_ins = line.split("ins(", 1)[1]
                value_list = after_ins.split(" : ", 1)[0]
                assert "," not in value_list, f"tcolexpand ins should be single SSA operand, got: {line!r}"
                break
        else:
            raise AssertionError("no pto.tcolexpand ins(...) line in MLIR")

    def test_row_expand_codegen(self):
        """tile.row_expand(target, row_vec) should emit pto.trowexpand with only row_vec in ins()."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 16], pl.FP32],
                row_vec_tensor: pl.Tensor[[16, 1], pl.FP32],
                dst: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                src_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(src, [0, 0], [16, 16])
                row_tile: pl.Tile[[16, 1], pl.FP32] = pl.load(row_vec_tensor, [0, 0], [16, 1])
                result: pl.Tile[[16, 16], pl.FP32] = pl.tile.row_expand(src_tile, row_tile)
                return pl.store(result, [0, 0], dst)

        mlir = self._generate_mlir(Prog)
        assert "pto.trowexpand" in mlir, f"row_expand should generate pto.trowexpand, got:\n{mlir}"
        # ptoas expects unary ins; two SSA values look like "ins(%a, %b : ...)".
        for line in mlir.splitlines():
            if "pto.trowexpand" in line and "ins(" in line:
                after_ins = line.split("ins(", 1)[1]
                value_list = after_ins.split(" : ", 1)[0]
                assert "," not in value_list, f"trowexpand ins should be single SSA operand, got: {line!r}"
                break
        else:
            raise AssertionError("no pto.trowexpand ins(...) line in MLIR")


class TestTileSliceCodegen:
    """Tests for tile.slice PTO code generation (pto.subview).

    tile.slice lowers to pto.subview — a pure view alias of the source tile —
    rather than the historical pto.textract data-movement op.  The result tile
    inherits the source's tile_buf configuration (loc/dtype/blayout/slayout/
    fractal/pad) and only the shape/valid_shape change.
    """

    def _generate_mlir(self, program_cls) -> str:
        """Run PassManager and PTOCodegen on the given program, return MLIR string."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        optimized = pm.run_passes(program_cls)
        codegen_instance = codegen.PTOCodegen()
        funcs = list(optimized.functions.values())
        assert funcs, "Program has no functions"
        single = ir.Program([funcs[0]], funcs[0].name, optimized.span)
        return codegen_instance.generate(single)

    def test_tile_slice_codegen(self):
        """tile.slice(tile[32,32], [16,16], [0,0]) should generate pto.subview."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[32, 32], pl.FP32],
                dst: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                src_tile: pl.Tile[[32, 32], pl.FP32] = pl.load(src, [0, 0], [32, 32])
                sliced: pl.Tile[[16, 16], pl.FP32] = pl.tile.slice(src_tile, [16, 16], [0, 0])
                return pl.store(sliced, [0, 0], dst)

        mlir = self._generate_mlir(Prog)
        assert "pto.subview" in mlir, f"tile.slice should generate pto.subview, got:\n{mlir}"
        assert "pto.textract" not in mlir, f"tile.slice no longer emits pto.textract, got:\n{mlir}"
        # Subview line must carry both source and result tile_buf types and a
        # static `sizes [R, C]` attribute matching the slice shape.
        subview_lines = [line for line in mlir.splitlines() if "pto.subview" in line]
        assert subview_lines, "no pto.subview line emitted"
        line = subview_lines[0]
        assert "sizes [16, 16]" in line, f"sizes attribute must be [16, 16], got:\n{line}"
        assert "rows=16, cols=16" in line, f"result tile_buf must carry rows=16, cols=16, got:\n{line}"

    def test_unaligned_vec_column_slice_into_muls_uses_aligned_extract(self):
        """Regression for #1789: an FP32 column subview at offset 1 starts four
        bytes past its source allocation and must not feed ``pto.tmuls``
        directly. The pass materializes it into a fresh aligned tile first."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 8], pl.FP32],
                dst: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
            ) -> pl.Tensor[[16, 1], pl.FP32]:
                local: pl.Tile[[16, 8], pl.FP32] = pl.load(src, [0, 0], [16, 8])
                head: pl.Tile[[16, 1], pl.FP32] = pl.tile.slice(local, [16, 1], [0, 1])
                scaled: pl.Tile[[16, 1], pl.FP32] = pl.tile.muls(head, 0.5)
                return pl.store(scaled, [0, 0], dst)

        mlir = self._generate_mlir(Prog)
        assert "pto.subview" not in mlir, (
            f"unaligned Vec slice must be canonicalized to tile.extract, got:\n{mlir}"
        )
        textract_lines = [line.strip() for line in mlir.splitlines() if "pto.textract" in line]
        tmuls_lines = [line.strip() for line in mlir.splitlines() if "pto.tmuls" in line]
        assert len(textract_lines) == 1 and len(tmuls_lines) == 1, (
            f"expected one aligned extract followed by one tmuls, got:\n{mlir}"
        )

        textract_out = textract_lines[0].split("outs(", 1)[1].split(":", 1)[0].strip()
        tmuls_in = tmuls_lines[0].split("ins(", 1)[1].split(":", 1)[0].split(",", 1)[0].strip()
        assert mlir.index("pto.textract") < mlir.index("pto.tmuls"), (
            f"the aligned extract must precede pto.tmuls, got:\n{mlir}"
        )

        # Layout resolution may insert a row-major conversion between textract
        # and tmuls. Both the materialized tile and the final tmuls operand must
        # therefore have independent, aligned allocations; direct SSA identity
        # is not required.
        for value in (textract_out, tmuls_in):
            alloc_line = next(
                (line for line in mlir.splitlines() if line.strip().startswith(f"{value} = pto.alloc_tile")),
                None,
            )
            assert alloc_line is not None, f"{value} must have its own allocation, got:\n{mlir}"
            address = alloc_line.split("addr = ", 1)[1].split()[0]
            constant = re.fullmatch(r"%c(-?\d+)_i64", address)
            assert constant is not None, f"expected a static allocation address, got: {alloc_line}"
            assert int(constant.group(1)) % 32 == 0, (
                f"Vec operand address must be 32-byte aligned: {alloc_line}"
            )

    @pytest.mark.parametrize(
        "op_name, pto_op",
        [
            ("col_expand_mul", "pto.tcolexpandmul"),
            ("col_expand_add", "pto.tcolexpandadd"),
            ("col_expand_div", "pto.tcolexpanddiv"),
            ("col_expand_sub", "pto.tcolexpandsub"),
        ],
    )
    def test_tile_slice_into_col_expand_materializes_via_extract(self, op_name, pto_op):
        """Regression for #1640: a dynamic-offset Vec ``tile.slice`` feeding
        ``tile.col_expand_mul`` / ``tile.col_expand_add`` must NOT be materialized
        into the slice's own (source-aliasing) result buffer.

        ``pto.tcolexpandmul`` / ``pto.tcolexpandadd`` cannot consume a
        ``pto.subview`` operand, so codegen used to lazily emit
        ``pto.textract ins(src, off) outs(slice_buf)``.  For a dynamic offset the
        slice buffer inherits the source allocation base, so the materialization
        overwrote the source tile's row 0.  ``CanonicalizeTileSlice`` now rewrites
        the operand to a fresh ``tile.extract`` (own non-inherited allocation), so
        the slice's ``pto.subview`` disappears and the materialization lands in a
        distinct buffer.
        """
        if op_name == "col_expand_mul":

            @pl.program
            class ProgMul:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    scores: pl.Tensor[[16, 256], pl.FP32],
                    gamma: pl.Tensor[[1, 256], pl.FP32],
                    row_off: pl.Scalar[pl.INDEX],
                    dst: pl.Out[pl.Tensor[[1, 256], pl.FP32]],
                ) -> pl.Tensor[[1, 256], pl.FP32]:
                    local: pl.Tile[[16, 256], pl.FP32] = pl.load(scores, [0, 0], [16, 256])
                    gamma_t: pl.Tile[[1, 256], pl.FP32] = pl.load(gamma, [0, 0], [1, 256])
                    # Dynamic-offset slice of a local tile — the #1640 hazard.
                    row: pl.Tile[[1, 256], pl.FP32] = pl.tile.slice(local, [1, 256], [row_off, 0])
                    scaled: pl.Tile[[1, 256], pl.FP32] = pl.tile.col_expand_mul(row, gamma_t)
                    return pl.store(scaled, [0, 0], dst)

            prog = ProgMul
        elif op_name == "col_expand_add":

            @pl.program
            class ProgAdd:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    scores: pl.Tensor[[16, 256], pl.FP32],
                    gamma: pl.Tensor[[1, 256], pl.FP32],
                    row_off: pl.Scalar[pl.INDEX],
                    dst: pl.Out[pl.Tensor[[1, 256], pl.FP32]],
                ) -> pl.Tensor[[1, 256], pl.FP32]:
                    local: pl.Tile[[16, 256], pl.FP32] = pl.load(scores, [0, 0], [16, 256])
                    gamma_t: pl.Tile[[1, 256], pl.FP32] = pl.load(gamma, [0, 0], [1, 256])
                    # Dynamic-offset slice of a local tile — the #1640 hazard.
                    row: pl.Tile[[1, 256], pl.FP32] = pl.tile.slice(local, [1, 256], [row_off, 0])
                    scaled: pl.Tile[[1, 256], pl.FP32] = pl.tile.col_expand_add(row, gamma_t)
                    return pl.store(scaled, [0, 0], dst)

            prog = ProgAdd
        elif op_name == "col_expand_div":

            @pl.program
            class ProgDiv:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    scores: pl.Tensor[[16, 256], pl.FP32],
                    gamma: pl.Tensor[[1, 256], pl.FP32],
                    row_off: pl.Scalar[pl.INDEX],
                    dst: pl.Out[pl.Tensor[[1, 256], pl.FP32]],
                ) -> pl.Tensor[[1, 256], pl.FP32]:
                    local: pl.Tile[[16, 256], pl.FP32] = pl.load(scores, [0, 0], [16, 256])
                    gamma_t: pl.Tile[[1, 256], pl.FP32] = pl.load(gamma, [0, 0], [1, 256])
                    # Dynamic-offset slice of a local tile — the #1640 hazard.
                    row: pl.Tile[[1, 256], pl.FP32] = pl.tile.slice(local, [1, 256], [row_off, 0])
                    scaled: pl.Tile[[1, 256], pl.FP32] = pl.tile.col_expand_div(row, gamma_t)
                    return pl.store(scaled, [0, 0], dst)

            prog = ProgDiv
        else:

            @pl.program
            class ProgSub:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    scores: pl.Tensor[[16, 256], pl.FP32],
                    gamma: pl.Tensor[[1, 256], pl.FP32],
                    row_off: pl.Scalar[pl.INDEX],
                    dst: pl.Out[pl.Tensor[[1, 256], pl.FP32]],
                ) -> pl.Tensor[[1, 256], pl.FP32]:
                    local: pl.Tile[[16, 256], pl.FP32] = pl.load(scores, [0, 0], [16, 256])
                    gamma_t: pl.Tile[[1, 256], pl.FP32] = pl.load(gamma, [0, 0], [1, 256])
                    # Dynamic-offset slice of a local tile — the #1640 hazard.
                    row: pl.Tile[[1, 256], pl.FP32] = pl.tile.slice(local, [1, 256], [row_off, 0])
                    scaled: pl.Tile[[1, 256], pl.FP32] = pl.tile.col_expand_sub(row, gamma_t)
                    return pl.store(scaled, [0, 0], dst)

            prog = ProgSub

        mlir = self._generate_mlir(prog)
        assert pto_op in mlir, f"{op_name} should still lower to {pto_op}, got:\n{mlir}"
        # The slice is canonicalized to tile.extract, so its subview is gone and
        # the materialization is a pto.textract into a fresh buffer. With the bug
        # present, the slice emits a pto.subview and the textract writes into the
        # (source-aliasing) slice buffer instead.
        assert "pto.subview" not in mlir, (
            f"slice feeding {op_name} must be canonicalized to tile.extract (no subview), got:\n{mlir}"
        )
        assert "pto.textract" in mlir, f"materialization should be a pto.textract, got:\n{mlir}"

        # The col-expand operand must be the pto.textract's fresh output buffer
        # (materialized into a distinct tile), not the source tile.
        textract_lines = [ln.strip() for ln in mlir.splitlines() if "pto.textract" in ln]
        colexpand_lines = [ln.strip() for ln in mlir.splitlines() if pto_op in ln]
        assert textract_lines and colexpand_lines, f"expected both ops, got:\n{mlir}"

        def _ssa_tokens(clause: str) -> list[str]:
            # Operands before the optional `: type` annotation, split on commas.
            head = clause.split(":", 1)[0]
            return [tok.strip() for tok in head.split(",") if tok.strip().startswith("%")]

        tex = textract_lines[0]
        tex_src = _ssa_tokens(tex.split("ins(", 1)[1])[0]
        tex_out = _ssa_tokens(tex.split("outs(", 1)[1])[0]
        assert tex_out != tex_src, f"pto.textract must not write into its own source, got:\n{tex}"

        cem_ins = _ssa_tokens(colexpand_lines[0].split("ins(", 1)[1])
        assert tex_out in cem_ins, (
            f"{pto_op} must consume the freshly-materialized extract buffer {tex_out}, got:\n"
            f"{colexpand_lines[0]}"
        )

    def test_column_slice_of_multirow_tile_into_col_expand_uses_disjoint_buffer(self):
        """Regression for #2010: ``t[:, a:b]`` on a multi-row tile feeding
        ``col_expand_mul`` must materialize into a buffer disjoint from its source.

        The slice's own buffer is dense (row pitch 64) yet aliases the source (row
        pitch 128), so the lazy ``pto.textract`` used to repack strided -> dense on
        top of its own live source and destroy it — only row 0 survived. The fix
        canonicalizes the slice into a ``tile.extract``, which gets a fresh
        allocation. Both the SSA identity *and* the allocated addresses are checked:
        the pre-fix codegen already emitted a distinct destination SSA, and it was
        the *address* the destination landed on that made it corrupt.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 128], pl.FP32],
                gamma: pl.Tensor[[1, 64], pl.FP32],
                dst: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                t: pl.Tile[[16, 128], pl.FP32] = pl.load(x, [0, 0], [16, 128])
                gamma_t: pl.Tile[[1, 64], pl.FP32] = pl.load(gamma, [0, 0], [1, 64])
                hi: pl.Tile[[16, 64], pl.FP32] = t[:, 64:128]
                scaled: pl.Tile[[16, 64], pl.FP32] = pl.tile.col_expand_mul(hi, gamma_t)
                return pl.store(scaled, [0, 0], dst)

        mlir = self._generate_mlir(Prog)
        assert "pto.subview" not in mlir, (
            f"a column slice feeding col_expand_mul must be canonicalized to tile.extract, got:\n{mlir}"
        )

        textract_lines = [ln.strip() for ln in mlir.splitlines() if "pto.textract" in ln]
        assert len(textract_lines) == 1, f"expected exactly one pto.textract, got:\n{mlir}"

        def _first_ssa(clause: str) -> str:
            return clause.split(":", 1)[0].split(",")[0].strip()

        src = _first_ssa(textract_lines[0].split("ins(", 1)[1])
        dst_ssa = _first_ssa(textract_lines[0].split("outs(", 1)[1])
        assert dst_ssa != src, f"pto.textract must not write into its own source, got:\n{textract_lines[0]}"

        # The destination must also be allocated at a different address: sharing the
        # source's base is exactly the #2010 corruption, whatever the SSA names say.
        addrs = {}
        for line in mlir.splitlines():
            if "pto.alloc_tile" not in line:
                continue
            name = line.strip().split("=", 1)[0].strip()
            addrs[name] = line.split("addr = ", 1)[1].split()[0]
        assert src in addrs and dst_ssa in addrs, f"both tiles must be allocated, got {sorted(addrs)}"
        assert addrs[src] != addrs[dst_ssa], (
            f"pto.textract destination {dst_ssa} is allocated at the source's address "
            f"{addrs[src]} — the repack would corrupt its own source (#2010)"
        )

    def test_dynamic_offset_slice_escaping_the_pass_into_col_expand_is_rejected(self):
        """A dynamic-offset slice that ``CanonicalizeTileSlice`` cannot rewrite must be
        rejected by codegen, not silently materialized onto its own source.

        The pass only canonicalizes plain 3-arg windows, so a rank-reducing ``t[row]``
        (a 5-arg slice carrying drop_dims) escapes it. Its window is a single row —
        contiguous — but the offset is dynamic, and a dynamic offset cannot be folded
        into the source-inherited buffer's address: the destination falls back to the
        source base, so the lazy ``pto.textract`` would extract row ``row`` on top of
        the source's row 0 while the source is still live (#1640). The contiguity
        guard alone lets this through, so the offset must be checked too.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 32], pl.FP32],
                gamma: pl.Tensor[[1, 32], pl.FP32],
                row: pl.Scalar[pl.INDEX],
                dst: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
            ) -> pl.Tensor[[1, 32], pl.FP32]:
                t: pl.Tile[[16, 32], pl.FP32] = pl.load(x, [0, 0], [16, 32])
                gamma_t: pl.Tile[[1, 32], pl.FP32] = pl.load(gamma, [0, 0], [1, 32])
                # Rank-reducing subscript -> tile.slice with drop_dims: not a plain
                # 3-arg window, so CanonicalizeTileSlice leaves it alone.
                row_tile: pl.Tile[[1, 32], pl.FP32] = t[row]
                scaled: pl.Tile[[1, 32], pl.FP32] = pl.tile.col_expand_mul(row_tile, gamma_t)
                # Keep the source live past the materialization.
                out: pl.Tile[[1, 32], pl.FP32] = pl.tile.add(scaled, t[0])
                return pl.store(out, [0, 0], dst)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(RuntimeError, match="dynamic-offset tile.slice"):
                self._generate_mlir(Prog)

    def test_tile_slice_codegen_rank_reducing(self):
        """A rank-reducing tile subscript `t[i]` (→ tile.slice with drop_dims) reaches
        PTO codegen and emits pto.subview — the result is clamped to 2D [1, N]."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[32, 32], pl.FP32],
                dst: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
                row: pl.Scalar[pl.INDEX],
            ) -> pl.Tensor[[1, 32], pl.FP32]:
                src_tile: pl.Tile[[32, 32], pl.FP32] = pl.load(src, [0, 0], [32, 32])
                row_tile: pl.Tile[[1, 32], pl.FP32] = src_tile[row]
                return pl.store(row_tile, [0, 0], dst)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mlir = self._generate_mlir(Prog)
        assert "pto.subview" in mlir, f"rank-reducing tile.slice should generate pto.subview, got:\n{mlir}"
        subview_lines = [line for line in mlir.splitlines() if "pto.subview" in line]
        assert subview_lines and "sizes [1, 32]" in subview_lines[0], (
            f"subview sizes attribute must be [1, 32], got:\n{subview_lines}"
        )

    @pytest.mark.parametrize("valid_dtype", [pl.INDEX, pl.INT64])
    def test_tile_slice_codegen_with_valid_shape(self, valid_dtype):
        """tile.slice(..., valid_shape=...) emits a single pto.subview with a `valid [...]` clause.

        tile.slice is a pure view; the explicit valid_shape is encoded directly
        into pto.subview's `valid [...]` operand list. No materializing pto.tmov
        or follow-up pto.set_validshape is emitted — that earlier lowering
        aliased the source allocation and corrupted source rows for dynamic
        offsets (issue #1622). See also the matching codegen test
        ``test_pto_codegen_slice_full_window_dynamic_valid_shape_uses_subview_valid``.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[32, 32], pl.FP32],
                valid_cols: pl.Scalar[valid_dtype],
                dst: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                src_tile: pl.Tile[[32, 32], pl.FP32] = pl.load(src, [0, 0], [32, 32])
                sliced: pl.Tile[[16, 16], pl.FP32] = pl.tile.slice(
                    src_tile, [16, 16], [0, 0], valid_shape=[16, valid_cols]
                )
                return pl.store(sliced, [0, 0], dst)

        mlir = self._generate_mlir(Prog)
        subview_lines = [line for line in mlir.splitlines() if "pto.subview" in line]
        assert len(subview_lines) == 1, (
            f"tile.slice with valid_shape should emit exactly one pto.subview, got:\n{mlir}"
        )
        valid = re.search(r"valid \[[^,]+, (%[\w.$-]+)\]", subview_lines[0])
        assert valid, subview_lines[0]
        if valid_dtype == pl.INT64:
            assert re.search(rf"{re.escape(valid[1])} = arith.index_cast %\S+ : i64 to index", mlir)
        tmov_lines = [line for line in mlir.splitlines() if "pto.tmov" in line]
        assert not tmov_lines, "tile.slice must not emit pto.tmov (pure view), got:\n" + "\n".join(tmov_lines)
        set_vs_lines = [line for line in mlir.splitlines() if "pto.set_validshape" in line]
        assert not set_vs_lines, (
            "tile.slice must not emit pto.set_validshape (valid encoded in subview), got:\n"
            + "\n".join(set_vs_lines)
        )

    def test_tile_slice_mixed_dynamic_static_valid_shape_per_dim_type(self):
        """tile.slice(valid_shape=[dynamic_row, static_col]) must keep the static
        col dim static in the result tile_buf type.

        Regression for the pypto-lib qwen3-14b `lm_head_store` PTOAS failure:
        when valid_shape mixes a dynamic dim (e.g. `pl.min(...)` row count) with
        a static dim, the result tile_buf type must reflect each dim's
        static/dynamic-ness independently. A previous lowering promoted *both*
        dims to dynamic when either was dynamic, emitting `v_col=?` while the
        subview's `valid [...]` operand for that dim was a ConstInt — which
        PTOAS rejects with "'pto.subview' op expects result valid_shape[1] to
        match inferred/explicit valid_col". The static valid operand must pair
        with a static `v_col=<N>` result dim.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 64], pl.FP32],
                valid_rows: pl.Scalar[pl.INDEX],
                dst: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                src_tile: pl.Tile[[16, 64], pl.FP32] = pl.load(src, [0, 0], [16, 64])
                sliced: pl.Tile[[16, 64], pl.FP32] = pl.tile.slice(
                    src_tile, [16, 64], [0, 0], valid_shape=[valid_rows, 64]
                )
                return pl.store(sliced, [0, 0], dst)

        mlir = self._generate_mlir(Prog)
        subview_lines = [line for line in mlir.splitlines() if "pto.subview" in line]
        assert len(subview_lines) == 1, f"expected one pto.subview, got:\n{mlir}"
        # The result tile_buf type is the right-hand side of the `->`.
        result_type = subview_lines[0].split("->", 1)[-1]
        assert "v_col=64" in result_type, (
            f"static valid col (64) must yield a static v_col=64 result dim (PTOAS "
            f"requires the valid operand and result type to agree per-dim), got:\n{subview_lines[0]}"
        )
        assert "v_col=?" not in result_type, (
            f"static valid col must NOT be promoted to dynamic v_col=? (this is the "
            f"lm_head_store PTOAS rejection), got:\n{subview_lines[0]}"
        )
        # The dynamic row dim stays dynamic.
        assert "v_row=?" in result_type, (
            f"dynamic valid row must yield a dynamic v_row=? result dim, got:\n{subview_lines[0]}"
        )

    def test_tile_slice_multiple_slices_have_correct_types(self):
        """Multiple tile.slice from one reshape must produce correct type annotations.

        Reproduces the Qwen3 decode pattern:
            load [1,512] → reshape [4,128] → slice [4,64]@[0,0] + slice [4,64]@[0,64]
        Both slices share the same MemRef and PTO buffer (sequential execution),
        but their pto.subview result tile_buf types must reflect the [4,64]
        slice shape, not the [1,512] root alloc shape.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[1, 512], pl.FP32],
                dst: pl.Out[pl.Tensor[[4, 128], pl.FP32]],
            ) -> pl.Tensor[[4, 128], pl.FP32]:
                tile_a: pl.Tile[[1, 512], pl.FP32] = pl.load(src, [0, 0], [1, 512])
                reshaped: pl.Tile[[4, 128], pl.FP32] = pl.tile.reshape(tile_a, [4, 128])
                lo: pl.Tile[[4, 64], pl.FP32] = pl.tile.slice(reshaped, [4, 64], [0, 0])
                hi: pl.Tile[[4, 64], pl.FP32] = pl.tile.slice(reshaped, [4, 64], [0, 64])
                combined: pl.Tile[[4, 128], pl.FP32] = pl.tile.concat(lo, hi)
                return pl.store(combined, [0, 0], dst)

        mlir = self._generate_mlir(Prog)

        subview_lines = [line.strip() for line in mlir.splitlines() if "pto.subview" in line]
        assert len(subview_lines) == 2, (
            f"Expected 2 pto.subview (lo+hi slices), got {len(subview_lines)}:\n" + "\n".join(subview_lines)
        )
        # Both subviews must declare the [4, 64] sub-shape on their result type.
        for line in subview_lines:
            result_type = line.split("->", 1)[-1]
            assert "rows=4" in result_type and "cols=64" in result_type, (
                f"subview result type should be rows=4,cols=64 (slice shape), got:\n{line}"
            )

    def test_tile_slice_static_valid_inferred_with_dynamic_offset(self):
        """tile.slice with dynamic offset should infer static v_row/v_col when source valid >= slice size.

        Regression test for: InferSubviewTileTypeComponents was missing the case where
        the source valid extent is a static constant >= the requested slice size but the
        offset is dynamic. Before the fix, v_row/v_col were left as dynamic ('?') even
        though any offset within bounds leaves exactly `size` valid elements.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[32, 32], pl.FP32],
                row_off: pl.Scalar[pl.INDEX],
                col_off: pl.Scalar[pl.INDEX],
                dst: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                src_tile: pl.Tile[[32, 32], pl.FP32] = pl.load(src, [0, 0], [32, 32])
                sliced: pl.Tile[[16, 16], pl.FP32] = pl.tile.slice(src_tile, [16, 16], [row_off, col_off])
                return pl.store(sliced, [0, 0], dst)

        mlir = self._generate_mlir(Prog)
        # A dynamic column cannot be proved aligned, so #1789 canonicalization
        # materializes this slice. Its inferred static valid shape must survive
        # on the fresh allocation.
        assert "pto.subview" not in mlir, f"dynamic unaligned slice must be materialized, got:\n{mlir}"
        textract_lines = [line.strip() for line in mlir.splitlines() if "pto.textract" in line]
        assert len(textract_lines) == 1, f"expected one pto.textract, got:\n{mlir}"
        textract_out = textract_lines[0].split("outs(", 1)[1].split(":", 1)[0].strip()
        alloc_line = next(
            line for line in mlir.splitlines() if line.strip().startswith(f"{textract_out} = pto.alloc_tile")
        )
        assert "valid_row = %c16_index" in alloc_line and "valid_col = %c16_index" in alloc_line, (
            f"Source valid [32,32] >= slice size [16,16] must preserve static valid [16,16], got:\n"
            f"{alloc_line}"
        )

    def test_tile_slice_preserves_non_sentinel_parent_valid_shape(self):
        """Counterpart to the [0, 0] sentinel regression: when the parent's
        IR carries a genuine narrow valid_shape (not the lane1 sentinel),
        InferSubviewTileTypeComponents must still honour it so the subview's
        static v_row/v_col reflects the narrower extent.

        Parent valid [12, 12], slice sizes [8, 8] at offset [6, 6]:
          remain = 12 - 6 = 6;  result v = min(8, 6) = 6.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                dst: pl.Out[pl.Tensor[[8, 8], pl.FP32]],
            ) -> pl.Tensor[[8, 8], pl.FP32]:
                narrow_parent: pl.Tile[
                    [16, 16], pl.FP32, pl.MemorySpace.Vec, pl.TileView(valid_shape=[12, 12])
                ] = pl.tile.create([16, 16], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                sliced: pl.Tile[[8, 8], pl.FP32] = pl.tile.slice(narrow_parent, [8, 8], [6, 6])
                return pl.store(sliced, [0, 0], dst)

        mlir = self._generate_mlir(Prog)
        # Offset [6,6] is not 32-byte aligned, so #1789 canonicalization
        # materializes the slice. The narrow valid extent must be preserved on
        # that fresh allocation.
        assert "pto.subview" not in mlir, f"unaligned slice must be materialized, got:\n{mlir}"
        textract_lines = [line.strip() for line in mlir.splitlines() if "pto.textract" in line]
        assert len(textract_lines) == 1, f"expected one pto.textract, got:\n{mlir}"
        textract_out = textract_lines[0].split("outs(", 1)[1].split(":", 1)[0].strip()
        alloc_line = next(
            line for line in mlir.splitlines() if line.strip().startswith(f"{textract_out} = pto.alloc_tile")
        )
        assert "valid_row = %c6_index" in alloc_line and "valid_col = %c6_index" in alloc_line, (
            "Parent narrow valid [12, 12] with offset [6, 6] and sizes [8, 8] must preserve "
            f"valid [6,6] (min(size, valid - offset)) on the materialized result; got:\n{alloc_line}"
        )

    @pytest.mark.parametrize("window_cols", [8, 32])
    def test_tile_slice_with_zero_valid_sentinel_parent_does_not_emit_zero_result_valid(self, window_cols):
        """Empty contiguous slices avoid static zero masks; strided ones diagnose.

        The lane1 [0, 0] sentinel must survive as initialized dynamic validity.
        A column-cropped multi-row subview retains its parent's physical pitch,
        so emitting a descriptor reshape for it is not supported by PTOAS.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                dst: pl.Out[pl.Tensor[[16, window_cols], pl.FP32]],
            ) -> pl.Tensor[[16, window_cols], pl.FP32]:
                sentinel_tile: pl.Tile[
                    [16, 32], pl.FP32, pl.MemorySpace.Vec, pl.TileView(valid_shape=[0, 0])
                ] = pl.tile.create([16, 32], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                sliced: pl.Tile[[16, window_cols], pl.FP32] = pl.tile.slice(
                    sentinel_tile, [16, window_cols], [0, 0]
                )
                return pl.store(sliced, [0, 0], dst)

        if window_cols < 32:
            with pytest.raises(ValueError, match="contiguous slice ancestry"):
                self._generate_mlir(Prog)
            return
        mlir = self._generate_mlir(Prog)
        assert "pto.set_validshape %slice_empty" in mlir, mlir
        subview_lines = [line for line in mlir.splitlines() if "pto.subview" in line]
        assert subview_lines, f"no pto.subview line emitted; got:\n{mlir}"
        result_type = subview_lines[0].split("->", 1)[-1]
        assert "v_row=0" not in result_type and "v_col=0" not in result_type, (
            "Sentinel [0, 0] parent valid_shape must NOT propagate to a static v_row=0/v_col=0 "
            f"on the subview result (ptoas would reject); got:\n{subview_lines[0]}"
        )

    def _generate_mlir_all_incore(self, program_cls) -> str:
        """Like ``_generate_mlir`` but concatenates PTOCodegen output for every
        InCore (AIC/AIV) leaf function, skipping the Group/orchestration wrapper that
        a mixed (cube+vector) kernel splits into (those are not PTOCodegen targets)."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program_cls)
        return "\n".join(
            codegen.PTOCodegen().generate(ir.Program([func], func.name, optimized.span))
            for func in optimized.functions.values()
            if ir.is_incore_type(func.func_type)
        )

    def test_tile_slice_mat_subview_emits_loc_mat(self):
        """A Mat tile.slice that survives the full pass pipeline (consumed by
        tile.move Mat→Vec, not extract/matmul) lowers to pto.subview with
        loc=mat on both source and result types."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[32, 64], pl.FP32],
                dst: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                src_mat = pl.tile.load(src, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
                sliced = pl.tile.slice(src_mat, [16, 64], [16, 0])
                vec_tile = pl.tile.move(sliced, target_memory=pl.Mem.Vec)
                return pl.store(vec_tile, [0, 0], dst)

        mlir = self._generate_mlir_all_incore(Prog)
        subview_lines = [line.strip() for line in mlir.splitlines() if "pto.subview" in line]
        assert subview_lines, f"Expected pto.subview for Mat tile.slice, got:\n{mlir}"
        sv = subview_lines[0]
        assert "loc=mat" in sv, f"pto.subview source must be loc=mat: {sv}"
        result_type = sv.split("->", 1)[-1] if "->" in sv else ""
        assert "loc=mat" in result_type, f"pto.subview result must be loc=mat: {sv}"
        assert "sizes [16, 64]" in sv, f"subview sizes must match slice shape: {sv}"


class TestTileAssembleCodegen:
    """Tests for destination preservation and target-specific tile insertion."""

    def _nz_vec_mat_program(
        self,
        offsets=((16, 0),),
        valid_shape=(16, 256),
        result_base="l1",
        dtype="BF16",
        source_cols=256,
        *,
        function_type="AIV",
        before_insert="",
        loop_update="",
    ):
        """Explicit storage isolates instruction selection from memory planning."""
        layout = "blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512"
        element_bytes = getattr(pl, dtype).get_byte()
        source_bytes = 16 * source_cols * element_bytes
        target_type = (
            f'pl.Tile[[128, 256], pl.{dtype}, pl.MemRef("l1", 0, {128 * 256 * element_bytes}), '
            f"pl.Mem.Mat, pl.TileView({layout})]"
        )
        result_type = target_type.replace('"l1"', f'"{result_base}"')
        source_type = (
            f'pl.Tile[[16, {source_cols}], pl.{dtype}, pl.MemRef("ub", 0, {source_bytes}), '
            f"pl.Mem.Vec, pl.TileView({layout}, valid_shape={list(valid_shape)})]"
        )
        # Distinct SSA results reuse the same Mat allocation across all writes.
        writes = []
        target = "target"
        for index, (row, col) in enumerate(offsets):
            result = f"result_{index}"
            writes.append(
                f"        {result}: {result_type} = pl.tile.assemble({target}, source, [{row}, {col}])"
            )
            target = result
        body = before_insert + "\n".join(writes) + "\n"
        if loop_update:
            body = "        for i in pl.range(2):\n" + textwrap.indent(body + loop_update, "    ")
        return pl.parse_program(
            "@pl.program\n"
            "class Repro:\n"
            f"    @pl.function(type=pl.FunctionType.{function_type})\n"
            "    def kernel(self, width: pl.Scalar[pl.INDEX]):\n"
            f"        target: {target_type} = pl.tile.create([128, 256], dtype=pl.{dtype}, "
            "target_memory=pl.Mem.Mat)\n"
            f"        source: {source_type} = pl.tile.create([16, {source_cols}], dtype=pl.{dtype}, "
            "target_memory=pl.Mem.Vec)\n" + body
        )

    @pytest.mark.parametrize(
        ("before", "loop_update"),
        [
            ("        narrowed = pl.tile.set_validshape(source, 16, 255)\n", ""),
            ("        narrowed = pl.tile.set_validshape(source, 16, width)\n", ""),
            ("        narrowed = pl.tile.set_validshape(source, width, 1)\n", ""),
            (
                "        if width > 0:\n"
                "            pl.tile.set_validshape(source, 16, 255)\n"
                "        else:\n"
                "            pl.tile.set_validshape(source, 16, 128)\n",
                "",
            ),
            ("", "        narrowed = pl.tile.set_validshape(source, 16, 255)\n"),
        ],
        ids=["original_alias", "dynamic_width", "dynamic_rows", "branch", "loop_backedge"],
    )
    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
    @pytest.mark.parametrize("dtype, block_cols", [("BF16", 16), ("FP32", 8)])
    def test_a5_nz_insert_rejects_unsafe_descriptor_updates(
        self, before, loop_update, planner, dtype, block_cols
    ):
        """An old IR alias must not conceal the source handle's live width."""
        backend.set_backend_type(BackendType.Ascend950)
        program = self._nz_vec_mat_program(before_insert=before, loop_update=loop_update, dtype=dtype)
        with passes.PassContext([], memory_planner=planner):
            optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
        with pytest.raises(ValueError, match=rf"every valid column update.*multiple of {block_cols}"):
            codegen.PTOCodegen().generate(optimized, emit_tile_addr=planner != passes.MemoryPlanner.PTOAS)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
    def test_a5_bf16_nz_insert_assignment_descriptor_identity(self, planner):
        """Equal storage alone is not proof of shared mutable descriptor validity."""
        backend.set_backend_type(BackendType.Ascend950)
        program = self._nz_vec_mat_program(
            before_insert="        alias = source\n"
            "        narrowed = pl.tile.set_validshape(alias, 16, 255)\n"
        )
        with passes.PassContext([], memory_planner=planner):
            optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
        if planner == passes.MemoryPlanner.PTOAS:
            # Address-free codegen shares one handle, so the old source sees 255.
            with pytest.raises(ValueError, match="every valid column update.*multiple of 16"):
                codegen.PTOCodegen().generate(optimized, emit_tile_addr=False)
        else:
            # Baked-address codegen creates two descriptors over the same bytes.
            mlir = codegen.PTOCodegen().generate(optimized)
            update = re.search(r"pto.set_validshape (%\w+),", mlir)
            insert = re.search(r"pto.tinsert ins\((%\w+),", mlir)
            assert update is not None and insert is not None, mlir
            assert update[1] != insert[1]
            for handle in (update[1], insert[1]):
                assert f"{handle} = pto.alloc_tile" in mlir

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize("dtype, updated_width", [("BF16", 128), ("BF16", 256), ("FP32", 8)])
    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
    def test_a5_nz_insert_accepts_aligned_descriptor_updates(self, tmp_path, dtype, updated_width, planner):
        """Aligned shared-handle updates remain valid through the default pipeline."""
        backend.set_backend_type(BackendType.Ascend950)
        program = self._nz_vec_mat_program(
            dtype=dtype,
            before_insert=f"        narrowed = pl.tile.set_validshape(source, 16, {updated_width})\n",
        )
        with passes.PassContext([], memory_planner=planner):
            optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
        mlir = codegen.PTOCodegen().generate(optimized, emit_tile_addr=planner != passes.MemoryPlanner.PTOAS)
        assert "pto.kernel_kind<vector>" in mlir
        assert "pto.set_validshape" in mlir and "pto.tinsert" in mlir
        if find_ptoas_binary() is None:
            pytest.skip("PTOAS is not available")
        cpp = pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path), memory_planner=planner)
        assert "TINSERT(" in cpp

    def test_a5_bf16_nz_insert_ignores_other_descriptor_updates(self):
        """An unrelated mutable descriptor cannot taint the insert's source."""
        backend.set_backend_type(BackendType.Ascend950)
        program = self._nz_vec_mat_program(
            before_insert="        other = pl.tile.create([16, 256], dtype=pl.BF16)\n"
            "        pl.tile.set_validshape(other, 16, 255)\n"
        )
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
        mlir = codegen.PTOCodegen().generate(optimized)
        assert "pto.set_validshape" in mlir and "pto.tinsert" in mlir

    @pytest.mark.parametrize("vector_work", [False, True])
    @pytest.mark.parametrize("dtype", ["BF16", "FP32"])
    def test_a5_nz_insert_rejects_automatic_mixed_expansion(self, vector_work, dtype):
        """Both shared inputs and a vector-produced source must avoid AIC placement."""
        backend.set_backend_type(BackendType.Ascend950)
        program = self._nz_vec_mat_program(
            function_type="InCore",
            dtype=dtype,
            before_insert="        source = pl.tile.add(source, source)\n" if vector_work else "",
        )
        with pytest.raises(ValueError, match=rf"A5 {dtype} NZ.*use an explicit FunctionType.AIV"):
            PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)

    def test_a5_bf16_nz_insert_rejects_explicit_aic(self):
        """The emitter also rejects callers that bypass mixed-core expansion."""
        backend.set_backend_type(BackendType.Ascend950)
        with pytest.raises(ValueError, match="requires an explicit FunctionType.AIV"):
            codegen.PTOCodegen().generate(self._nz_vec_mat_program(function_type="AIC"))

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize("dtype", ["FP32", "BF16"])
    @pytest.mark.parametrize(
        "valid_shape,col_offset", [((0, 128), 0), ((16, 0), 0), ((0, 0), 0), ((0, 1), 1)]
    )
    def test_a5_nz_vec_mat_assemble_skips_empty_window(self, tmp_path, dtype, valid_shape, col_offset):
        """An empty source preserves the Mat tile even at an unaligned offset."""
        backend.set_backend_type(BackendType.Ascend950)
        program = self._nz_vec_mat_program(((16, col_offset),), valid_shape, dtype=dtype, source_cols=128)
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
        mlir = codegen.PTOCodegen().generate(optimized)
        assert all(op not in mlir for op in ("pto.tinsert", "pto.tmov", "pto.subview")), mlir
        if find_ptoas_binary() is None:
            pytest.skip("PTOAS is not available")
        cpp = pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))
        assert "TINSERT(" not in cpp

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
    @pytest.mark.parametrize(
        "valid_shape,before_insert,loop_update",
        [
            ((16, 0), "        if width > 0:\n            pl.tile.set_validshape(source, 16, 128)\n", ""),
            ((0, 1), "", "        pl.tile.set_validshape(source, 16, 128)\n"),
            ((16, 128), "        if width > 0:\n            pl.tile.set_validshape(source, 0, 1)\n", ""),
            ((16, 128), "        if width > 0:\n            pl.tile.set_validshape(source, 0, width)\n", ""),
        ],
        ids=["reopen_branch", "reopen_backedge", "empty_unaligned", "empty_dynamic_width"],
    )
    def test_a5_nz_vec_mat_assemble_checks_live_empty_window(
        self, tmp_path, planner, valid_shape, before_insert, loop_update
    ):
        """Only the live, nonempty window needs a whole number of NZ panels."""
        backend.set_backend_type(BackendType.Ascend950)
        program = self._nz_vec_mat_program(
            valid_shape=valid_shape,
            dtype="FP32",
            before_insert=before_insert,
            loop_update=loop_update,
        )
        with passes.PassContext([], memory_planner=planner):
            optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
        mlir = codegen.PTOCodegen().generate(optimized, emit_tile_addr=planner != passes.MemoryPlanner.PTOAS)
        update = re.search(r"pto.set_validshape (%\w+),", mlir)
        assert update and f"pto.get_validshape {update[1]} :" in mlir
        assert re.search(rf"scf\.if %\w+ \{{\s*pto\.tinsert ins\({update[1]},", mlir), mlir
        if find_ptoas_binary() is None:
            pytest.skip("PTOAS is not available")
        cpp = pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path), memory_planner=planner)
        assert "GetValidRow()" in cpp and "GetValidCol()" in cpp and "TINSERT(" in cpp

    def test_a5_nz_empty_source_ignores_unrelated_descriptor_update(self):
        backend.set_backend_type(BackendType.Ascend950)
        program = self._nz_vec_mat_program(
            ((16, 1),),
            (16, 0),
            dtype="FP32",
            source_cols=128,
            before_insert="        other = pl.tile.create([16, 128], dtype=pl.FP32)\n"
            "        pl.tile.set_validshape(other, 16, 64)\n",
        )
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
        mlir = codegen.PTOCodegen().generate(optimized)
        assert "pto.set_validshape" in mlir and "pto.tinsert" not in mlir

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize(
        ("offsets", "valid_shape", "source_cols"),
        [
            (((16, 0),), (16, 256), 256),
            (tuple((row, 0) for row in range(0, 128, 16)), (16, 256), 256),
            (((16, 0),), (16, 128), 256),
            (((16, 16),), (16, 128), 128),
        ],
        ids=["single", "eight_chunks", "narrow_valid_columns", "column_offset"],
    )
    def test_a5_bf16_nz_vec_mat_assemble_ptoas(self, tmp_path, offsets, valid_shape, source_cols):
        """Issue #3458: insert directly into the parent Mat tile, retaining NZ pitch."""
        backend.set_backend_type(BackendType.Ascend950)
        program = self._nz_vec_mat_program(offsets, valid_shape, source_cols=source_cols)
        mlir = codegen.PTOCodegen().generate(program)
        inserts = [line for line in mlir.splitlines() if "pto.tinsert" in line]
        assert len(inserts) == len(offsets), mlir
        assert "pto.subview" not in mlir
        assert "pto.tmov" not in mlir
        # No private result allocations or preservation copies: all writes use
        # the original target and source, including the eight-insertion chain.
        assert mlir.count("pto.alloc_tile") == 2
        constants = dict(re.findall(r"(%\w+) = arith.constant (\d+) : index", mlir))
        source_valid = re.search(r"%source = pto.alloc_tile .*valid_col = (%\w+)", mlir)
        assert source_valid is not None, mlir
        assert int(constants[source_valid[1]]) == valid_shape[1]
        for line, (row, col) in zip(inserts, offsets):
            operands = re.search(r"ins\(%source, (%\w+), (%\w+) :", line)
            assert operands is not None, line
            assert int(constants[operands[1]]) == row
            assert int(constants[operands[2]]) == col
            assert "outs(%target : !pto.tile_buf<loc=mat, dtype=bf16, rows=128, cols=256" in line
        if find_ptoas_binary() is None:
            pytest.skip("PTOAS is not available")
        cpp = pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))
        assert cpp.count("TINSERT(") == len(offsets)
        assert "TMOV(" not in cpp

    def _generate_fp32_nz_insert(self, source_shape, target_shape, offset, *, padded=False):
        nz = "blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major"
        compact = ", compact=pl.CompactMode.row_plus_one" if padded else ""
        program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self):
        target: pl.Tile[{target_shape}, pl.FP32, pl.Mem.Mat, pl.TileView({nz})] = pl.tile.create(
            {target_shape}, pl.FP32, target_memory=pl.Mem.Mat)
        source: pl.Tile[{source_shape}, pl.FP32, pl.Mem.Vec, pl.TileView({nz}{compact})] = pl.tile.create(
            {source_shape}, pl.FP32, target_memory=pl.Mem.Vec)
        target = pl.tile.assemble(target, source, {offset})
""")
        backend.set_backend_type(BackendType.Ascend950)
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
        return codegen.PTOCodegen().generate(optimized)

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize("padded", [False, True], ids=["dense", "row_plus_one"])
    @pytest.mark.parametrize("cols, col_offset", [(512, 0), (8, 8)])
    def test_a5_fp32_nz_vec_mat_assemble_ptoas(self, tmp_path, padded, cols, col_offset):
        mlir = self._generate_fp32_nz_insert([16, cols], [32, 512], [16, col_offset], padded=padded)
        assert "pto.subview" not in mlir and "pto.tmov" not in mlir
        (insert,) = [line for line in mlir.splitlines() if "pto.tinsert" in line]
        assert re.search(rf"ins\(%source\w*, %c16_index, %c{col_offset}_index :", insert)
        source, target = insert.split("outs(")
        assert f"loc=vec, dtype=f32, rows=16, cols={cols}," in source
        assert ("compact=2" in source) == padded
        assert re.match(r"%target\w* : !pto\.tile_buf<loc=mat, dtype=f32, rows=32, cols=512,", target)
        assert "compact=2" not in target
        if find_ptoas_binary() is None:
            pytest.skip("PTOAS is not available")
        cpp = pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))
        assert cpp.count("TINSERT(") == 1
        assert ("CompactMode::RowPlusOne" in cpp) == padded

    @pytest.mark.parametrize("col_offset", [65528, 65536])
    def test_a5_fp32_nz_insert_offset_fits_uint16(self, col_offset):
        # A single-row Mat can fit in L1 even when its column offset would wrap in EmitC.
        if col_offset == 65528:
            assert "pto.tinsert" in self._generate_fp32_nz_insert([1, 8], [1, 65544], [0, col_offset])
        else:
            with pytest.raises(ValueError, match="TINSERT offset 1 to fit uint16"):
                self._generate_fp32_nz_insert([1, 8], [1, 65544], [0, col_offset])

    @pytest.mark.parametrize("panels", [4095, 4096])
    def test_a5_fp32_nz_insert_burst_count(self, panels):
        shape = [1, panels * 8]
        if panels == 4095:
            assert "pto.tinsert" in self._generate_fp32_nz_insert(shape, shape, [0, 0])
        else:
            with pytest.raises(ValueError, match="4095 NZ panels"):
                self._generate_fp32_nz_insert(shape, shape, [0, 0])

    def test_a5_bf16_nz_vec_mat_assemble_requires_target_reuse(self):
        """A fresh Mat result cannot preserve the target through a Mat->Mat copy."""
        backend.set_backend_type(BackendType.Ascend950)
        program = self._nz_vec_mat_program(result_base="separate_l1")
        with pytest.raises(ValueError, match="BF16 NZ Vec->Mat.*reuse the Mat target"):
            codegen.PTOCodegen().generate(program)

    @pytest.mark.parametrize("valid_columns", [127, 255])
    def test_a5_bf16_nz_vec_mat_assemble_rejects_unaligned_valid_columns(self, valid_columns):
        """NZ block copies must not overwrite columns beyond the valid window."""
        backend.set_backend_type(BackendType.Ascend950)
        program = self._nz_vec_mat_program(valid_shape=(16, valid_columns))
        with pytest.raises(ValueError, match="BF16 NZ Vec->Mat.*multiple of 16"):
            codegen.PTOCodegen().generate(program)

    @pytest.mark.parametrize("dtype, block_cols", [("BF16", 16), ("FP32", 8)])
    def test_a5_nz_vec_mat_assemble_rejects_unaligned_column_offset(self, dtype, block_cols):
        """A block-aligned width cannot compensate for a shifted NZ column block."""
        backend.set_backend_type(BackendType.Ascend950)
        program = self._nz_vec_mat_program(((16, 1),), (16, 128), source_cols=128, dtype=dtype)
        with pytest.raises(ValueError, match=rf"{dtype} NZ Vec->Mat.*multiple of {block_cols}"):
            codegen.PTOCodegen().generate(program)

    @pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
    @pytest.mark.parametrize("dtype", ["BF16", "FP32", "FP16"])
    def test_nz_vec_mat_assemble_tinsert_scope(self, backend_type, dtype):
        """The new selection must not broaden A2/A3 or other dtype contracts."""
        backend.set_backend_type(backend_type)
        mlir = codegen.PTOCodegen().generate(self._nz_vec_mat_program(dtype=dtype))
        selected = backend_type == BackendType.Ascend950 and dtype in ("BF16", "FP32")
        assert ("pto.tinsert" in mlir) == selected

    def _generate_mlir(self, program_cls) -> str:
        """Run PassManager and PTOCodegen on the given program, return MLIR string."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        optimized = pm.run_passes(program_cls)
        codegen_instance = codegen.PTOCodegen()
        funcs = list(optimized.functions.values())
        assert funcs, "Program has no functions"
        single = ir.Program([funcs[0]], funcs[0].name, optimized.span)
        return codegen_instance.generate(single)

    def test_tile_assemble_codegen(self):
        """ND Vec insertion keeps the destination pitch through pto.tinsert."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                target_in: pl.Tensor[[16, 128], pl.FP32],
                source_in: pl.Tensor[[16, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                target: pl.Tile[[16, 128], pl.FP32] = pl.load(target_in, [0, 0], [16, 128])
                source: pl.Tile[[16, 64], pl.FP32] = pl.load(source_in, [0, 0], [16, 64])
                result: pl.Tile[[16, 128], pl.FP32] = pl.tile.assemble(target, source, [0, 64])
                return pl.store(result, [0, 0], out)

        mlir = self._generate_mlir(Prog)
        insert_lines = [line for line in mlir.splitlines() if "pto.tinsert" in line]
        assert len(insert_lines) == 1, mlir
        source, destination = insert_lines[0].split("outs(")
        assert "rows=16, cols=64" in source
        assert "rows=16, cols=128" in destination
        assert "pto.subview" not in mlir

    @pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
    @pytest.mark.parametrize("dtype", [pl.FP32, pl.FP16, pl.BF16])
    @pytest.mark.parametrize(
        ("rows", "cols", "row_offset", "col_offset", "valid_rows", "valid_cols"),
        [
            (16, 512, 0, 128, 16, 128),
            (16, 512, 0, 0, 16, 128),
            (32, 512, 16, 128, 8, 96),
            (16, 128, 0, 0, 16, 128),
            (16, 512, 0, 1, 16, 128),
        ],
        ids=["columns", "zero_offset", "narrow_valid", "whole_tile", "unaligned_offset"],
    )
    def test_vec_assemble_ptoas(
        self, tmp_path, backend_type, dtype, rows, cols, row_offset, col_offset, valid_rows, valid_cols
    ):
        """Issue #2717: a destination window must retain its parent's row pitch."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 128], dtype],
                initial: pl.Tensor[[rows, cols], dtype],
                out: pl.Out[pl.Tensor[[rows, cols], dtype]],
            ) -> pl.Tensor[[rows, cols], dtype]:
                source = pl.load(x, [0, 0], [16, 128], valid_shape=[valid_rows, valid_cols])
                target = pl.load(initial, [0, 0], [rows, cols])
                result = pl.assemble(target, source, [row_offset, col_offset])
                return pl.store(result, [0, 0], out)

        backend.set_backend_type(backend_type)
        # Exercise the tile emitter even when a whole-tile copy is eligible for
        # Buffer IR; runtime tests separately cover the default pipeline.
        with passes.PassContext([], enable_buffer_ir=False):
            optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(Prog)
        if backend_type == BackendType.Ascend910 and col_offset == 1:
            # A5 supports unaligned insertion; A2/A3 would assert on device.
            with pytest.raises(ValueError, match="32-byte-aligned column offset"):
                codegen.PTOCodegen().generate(optimized)
            return
        mlir = codegen.PTOCodegen().generate(optimized)
        if find_ptoas_binary() is None:
            pytest.skip("PTOAS is not available")
        # Checking only the logical subview types missed the failure: PTOAS
        # restores the destination's physical dimensions before verifying TMOV.
        cpp = pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))
        assert "TINSERT(" in cpp

    @pytest.mark.parametrize("dtype", [pl.INT8, pl.UINT8, pl.INT16, pl.INT32])
    def test_integer_whole_tile_assemble_retains_tmov(self, tmp_path, dtype):
        """Integer TMOVs must not inherit the narrower TINSERT type contract."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 128], dtype],
                initial: pl.Tensor[[16, 128], dtype],
                out: pl.Out[pl.Tensor[[16, 128], dtype]],
            ) -> pl.Tensor[[16, 128], dtype]:
                source = pl.load(x, [0, 0], [16, 128])
                target = pl.load(initial, [0, 0], [16, 128])
                result = pl.assemble(target, source, [0, 0])
                return pl.store(result, [0, 0], out)

        mlir = self._generate_mlir(Prog)
        assert "pto.tinsert" not in mlir
        if find_ptoas_binary() is None:
            pytest.skip("PTOAS is not available")
        cpp = pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))
        assert "TMOV(" in cpp

    def _generate_mlir_all_incore(self, program_cls) -> str:
        """Like ``_generate_mlir`` but concatenates PTOCodegen output for every
        InCore (AIC/AIV) leaf function, skipping the Group/orchestration wrapper that
        a mixed (cube+vector) kernel splits into (those are not PTOCodegen targets)."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program_cls)
        return "\n".join(
            codegen.PTOCodegen().generate(ir.Program([func], func.name, optimized.span))
            for func in optimized.functions.values()
            if ir.is_incore_type(func.func_type)
        )

    def test_tile_assemble_acc_to_mat_full_window_codegen(self):
        """A whole-tile Acc->Mat ``tile.assemble`` (a matmul result drained into an
        L1/Mat scratch — the representative Mat-scratch pattern) lowers to a
        converting ``pto.subview`` + ``pto.tmov``. The subview is typed from the
        **Mat result** (the dst — ``loc=mat``, ``fractal=512``); the ``pto.tmov``
        moves the Acc source (``loc=acc``, ``fractal=1024``) into it.

        Because the insert covers the whole result tile, no out-of-window
        preservation copy is emitted, so the output carries no unsupported Mat->Mat
        tmov and is accepted by PTOAS's verifier (``TMovOp::isAccToMat`` only
        requires the Mat dst fractal to be 512). The IR enforces
        ``source.dtype == result.dtype`` (DeduceTileAssembleType), so this is a
        layout/space conversion, not a dtype cast. Regression for the codegen the
        Mat-scratch path depends on (PTOCodegen previously aborted here)."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[32, 32], pl.FP32],
                a: pl.Tensor[[32, 16], pl.FP16],
                b: pl.Tensor[[16, 32], pl.FP16],
                y: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                target = pl.load(x, [0, 0], [32, 32], target_memory=pl.MemorySpace.Mat)
                tile_a = pl.load(a, [0, 0], [32, 16], target_memory=pl.MemorySpace.Mat)
                tile_b = pl.load(b, [0, 0], [16, 32], target_memory=pl.MemorySpace.Mat)
                src = pl.matmul(
                    pl.move(tile_a, target_memory=pl.MemorySpace.Left),
                    pl.move(tile_b, target_memory=pl.MemorySpace.Right),
                )  # Acc (L0C) [32, 32]
                result = pl.tile.assemble(target, src, [0, 0])  # full-window Acc -> Mat
                return pl.store(pl.move(result, target_memory=pl.MemorySpace.Vec), [0, 0], y)

        mlir = self._generate_mlir_all_incore(Prog)
        subview = next((line for line in mlir.splitlines() if "pto.subview" in line and "->" in line), None)
        assert subview is not None, f"expected an Acc->Mat assemble pto.subview, got:\n{mlir}"
        view_ty = subview.split("->", 1)[1]
        assert "loc=mat" in view_ty and "fractal=512" in view_ty, (
            f"Acc->Mat assemble subview must be typed from the Mat result (loc=mat, fractal=512): {view_ty}"
        )
        # The data write is a converting pto.tmov from the Acc source into the Mat view.
        view_ssa = subview.split(" = ", 1)[0].strip()
        tmov = next(
            (line for line in mlir.splitlines() if "pto.tmov" in line and f"outs({view_ssa}" in line),
            None,
        )
        assert tmov is not None, f"expected pto.tmov into the assemble subview {view_ssa!r}, got:\n{mlir}"
        tmov_src = tmov.split("outs", 1)[0]
        assert "loc=acc" in tmov_src and "fractal=1024" in tmov_src, (
            f"the assemble tmov source must be the Acc matmul result (loc=acc, fractal=1024): {tmov}"
        )
        # A full-window insert overwrites the whole tile, so the dead out-of-window
        # preservation copy is skipped — and therefore no unsupported Mat->Mat tmov.
        mat_to_mat = [
            line
            for line in mlir.splitlines()
            if "pto.tmov" in line
            and "loc=mat" in line.split("ins(", 1)[-1].split(")", 1)[0]
            and "loc=mat" in line.split("outs(", 1)[-1]
        ]
        assert not mat_to_mat, "full-window Acc->Mat must not emit a Mat->Mat pre-copy, got:\n" + "\n".join(
            mat_to_mat
        )

    def test_tile_assemble_acc_to_mat_partial_in_place(self):
        """A *partial* Acc->Mat ``tile.assemble`` whose Mat target is reused in-place
        as the result (memory reuse merges them, so ``target == dst``) lowers to a
        clean Acc->Mat ``pto.subview`` + ``pto.tmov`` with **no out-of-window
        preservation copy** — the codegen aliases the result to the target buffer, so
        the window write is in place and there is no unsupported Mat->Mat move. (A
        genuinely un-mergeable target still hits the fail-loud guard; the Mat-scratch
        autotiler's in-place chain keeps target == result.)"""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[32, 32], pl.FP32],
                a: pl.Tensor[[32, 16], pl.FP16],
                b: pl.Tensor[[16, 16], pl.FP16],
                y: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                tile_x = pl.load(x, [0, 0], [32, 32], target_memory=pl.MemorySpace.Mat)
                tile_a = pl.load(a, [0, 0], [32, 16], target_memory=pl.MemorySpace.Mat)
                tile_b = pl.load(b, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat)
                src = pl.matmul(
                    pl.move(tile_a, target_memory=pl.MemorySpace.Left),
                    pl.move(tile_b, target_memory=pl.MemorySpace.Right),
                )  # Acc (L0C) [32, 16]
                result = pl.tile.assemble(tile_x, src, [0, 16])  # partial Acc -> Mat, merged in place
                return pl.store(pl.move(result, target_memory=pl.MemorySpace.Vec), [0, 0], y)

        mlir = self._generate_mlir_all_incore(Prog)
        subview = next((line for line in mlir.splitlines() if "pto.subview" in line and "->" in line), None)
        assert subview is not None, f"expected an Acc->Mat assemble pto.subview, got:\n{mlir}"
        assert "loc=mat" in subview.split("->", 1)[1], f"the assemble subview must be a Mat view: {subview}"
        # In-place: no out-of-window preservation copy, hence no unsupported Mat->Mat tmov.
        mat_to_mat = [
            line
            for line in mlir.splitlines()
            if "pto.tmov" in line
            and "loc=mat" in line.split("ins(", 1)[-1].split(")", 1)[0]
            and "loc=mat" in line.split("outs(", 1)[-1]
        ]
        assert not mat_to_mat, (
            "in-place partial Acc->Mat must not emit a Mat->Mat pre-copy, got:\n" + "\n".join(mat_to_mat)
        )

    def test_chained_matmul_mat_scratch_codegen(self):
        """End-to-end: an oversized chained matmul whose bf16 result is consumed on-chip
        tiles into an L1/Mat scratch via the Acc->Mat **FIXPIPE writeback** — each
        per-sub-tile assemble lowers to ``pto.tinsert`` (the offset Acc->Mat path on
        A2/A3, which downcasts f32->bf16), filling a bf16 Mat scratch. Under the
        drain-count cost model (#1912) the 256x256x256 producer picks (256,128,64) OS
        split-K (wider m halves the drain count) → a 1x2 grid → 2 tinserts. (Assembles
        green through ptoas v0.45.)"""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[256, 256], pl.BF16],
                b: pl.Tensor[[256, 256], pl.BF16],
                e: pl.Tensor[[256, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[256, 64], pl.FP32]],
            ) -> pl.Tensor[[256, 64], pl.FP32]:
                c = pl.matmul(
                    a, b, out_dtype=pl.FP32
                )  # [256, 256] > L0c, consumed on-chip (K-split, both OS -> packs)
                cb = pl.cast(c, pl.BF16, mode="rint")  # rint -> bf16 Mat scratch (FIXPIPE tie-even)
                d = pl.matmul(cb, e, out_dtype=pl.FP32)
                out = pl.assemble(out, d, [0, 0])
                return out

        mlir = self._generate_mlir_all_incore(Prog)
        tinserts = [line for line in mlir.splitlines() if "pto.tinsert" in line]
        assert len(tinserts) == 2, f"1x2 grid -> 2 Acc->Mat tinserts, got {len(tinserts)}:\n{mlir}"
        assert "loc=mat, dtype=bf16" in mlir, (
            f"the chained-matmul intermediate must be a bf16 Mat scratch:\n{mlir}"
        )

    def test_chained_matmul_full_k_mat_scratch_codegen(self):
        """End-to-end full-K Mat-scratch: a K-fits-L0 oversized chained matmul (bf16
        intermediate) tiles into a Mat scratch via the *pipelined* emitter; the
        loop-variable-offset Acc->Mat assembles lower to ``pto.tinsert`` filling a bf16
        Mat scratch. (Assembles green through ptoas v0.45.)"""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[256, 64], pl.BF16],
                b: pl.Tensor[[64, 256], pl.BF16],
                e: pl.Tensor[[256, 64], pl.BF16],
                out: pl.Out[pl.Tensor[[256, 64], pl.FP32]],
            ) -> pl.Tensor[[256, 64], pl.FP32]:
                c = pl.matmul(a, b, out_dtype=pl.FP32)  # K=64 fits L0 (k == K) -> full-K; on-chip
                cb = pl.cast(c, pl.BF16, mode="rint")  # rint -> bf16 Mat scratch (FIXPIPE tie-even)
                d = pl.matmul(cb, e, out_dtype=pl.FP32)
                out = pl.assemble(out, d, [0, 0])
                return out

        mlir = self._generate_mlir_all_incore(Prog)
        tinserts = [line for line in mlir.splitlines() if "pto.tinsert" in line]
        assert len(tinserts) == 2, (
            f"full-M, N-tiled (1x2 grid) -> 2 Acc->Mat tinserts, got {len(tinserts)}:\n{mlir}"
        )
        assert "loc=mat, dtype=bf16" in mlir, (
            f"the full-K chained-matmul intermediate must be a bf16 Mat scratch:\n{mlir}"
        )


class TestFixpipeEpilogueCodegen:
    """FIXPIPE pre-quant / pre-ReLU on the Acc->Mat and Acc->GM writebacks.

    The emitted spelling is not symmetric and neither half is guessable from the
    other: ``pto.tinsert`` takes the packed scale as a ``pre_quant <ssa> : i64``
    clause *inside* ``ins(...)`` after the type list, while ``pto.tstore`` takes
    it as a second ``ins(...)`` operand. Both forms below were round-tripped
    through ptoas v0.61 (``--emit-pto-ir``) and assemble to device C++ carrying
    ``ReluPreMode::NormalRelu``, so these assertions pin a verified contract
    rather than a plausible one.
    """

    # float(1.0 / 1024) == 0x3A800000. The same constant appears in CANN's
    # `SetFixpipePreQuantFlag(0x3a800000)` for this kernel family, which makes it
    # an independent check on `EncodeFixpipePreQuant`'s bit layout.
    SCALE_WORD = 0x3A800000

    def _generate_mlir_all_incore(self, program_cls, *, backend_type=BackendType.Ascend910) -> str:
        backend.reset_for_testing()
        backend.set_backend_type(backend_type)
        with ir.PassContext([], ir.VerificationLevel.BASIC):
            optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program_cls)
        return "\n".join(
            codegen.PTOCodegen().generate(ir.Program([func], func.name, optimized.span))
            for func in optimized.functions.values()
            if ir.is_incore_type(func.func_type)
        )

    @pytest.mark.parametrize(
        "layout,shape,arch",
        [
            ("NHWC", [1, 2, 16, 32], BackendType.Ascend950),
            ("NCHW", [1, 32, 2, 16], BackendType.Ascend950),
            ("NCDHW", [1, 32, 1, 2, 16], BackendType.Ascend950),
            ("NC1HWC0", [1, 2, 2, 16, 16], BackendType.Ascend910),
        ],
    )
    @pytest.mark.parametrize("per_column", [False, True])
    def test_conv_store_preserves_destination_layout(self, layout, shape, arch, per_column, tmp_path):
        scale = (
            "pl.tile.move(pl.tile.load(words, [0, 0], [1, 32], target_memory=pl.Mem.Mat), pl.Mem.Scaling)"
            if per_column
            else "0.5"
        )
        # Exercise both parameter and explicitly reshaped convolution views.
        reshaped = layout == "NCHW" and not per_column
        destination = "pl.tensor.view(out, shape=[1, 32, 1, 32])" if reshaped else "out"
        view = (
            "pl.TensorView(stride=[1536, 768, 48, 1], layout=pl.NHWC)" if layout == "NHWC" else f"pl.{layout}"
        )
        program = pl.parse_program(f"""
@pl.program
class ConvStore:
    @pl.function(type=pl.FunctionType.AIC)
    def writeback(self, words: pl.Tensor[[1, 32], pl.UINT64],
             out: pl.Out[pl.Tensor[{shape}, pl.FP16, {view}]]):
        acc = pl.tile.create([32, 32], pl.INT32, target_memory=pl.Mem.Acc)
        return pl.tile.store(acc, {[0] * len(shape)}, {destination}, pre_quant={scale})
""")
        mlir = self._generate_mlir_all_incore(program, backend_type=arch)
        assert f"#pto.conv_layout<{layout.lower()}>" in mlir
        if reshaped:
            assert (
                sum(
                    "pto.make_tensor_view" in line and "#pto.conv_layout<nchw>" in line
                    for line in mlir.splitlines()
                )
                == 2
            )
        if find_ptoas_binary() is not None:
            source = tmp_path / "store.pto"
            output = tmp_path / "store.cpp"
            source.write_text(mlir)
            pto_arch = "a5" if arch == BackendType.Ascend950 else "a3"
            pto_backend._run_ptoas(str(source), str(output), [f"--pto-arch={pto_arch}", "--pto-level=level3"])
            cpp = output.read_text()
            if layout == "NHWC":
                assert "1536, 768, 48, 1>" in cpp
            store = re.search(r"TSTORE(?:_FP|<[^\n]+>)\((\w+),", cpp)
            assert store and f"Layout::{layout}> {store[1]} =" in cpp

    @pytest.mark.parametrize(
        "arch,layout,gm,window,offsets,error",
        [
            (BackendType.Ascend910, "NHWC", [1, 2, 16, 32], [1, 2, 16, 32], [0, 0, 0, 0], "target"),
            (BackendType.Ascend950, "NCHW", [1, 32, 2, 32], [1, 16, 2, 16], [0, 0, 0, 0], "valid Acc"),
            (BackendType.Ascend950, "NHWC", [1, 2, 32, 32], [1, 2, 16, 32], [0, 0, 0, 0], "full GM width"),
            (BackendType.Ascend950, "NCHW", [1, 32, 2, 16], [1, 32, 2, 16], [0, 1, 0, 0], "exceeds"),
        ],
    )
    def test_invalid_conv_store(self, arch, layout, gm, window, offsets, error):
        source = f"""
@pl.program
class ConvStore:
    @pl.function(type=pl.FunctionType.AIC)
    def main(self, out: pl.Out[pl.Tensor[{gm}, pl.FP16, pl.{layout}]]):
        acc = pl.tile.create([32, 32], pl.INT32, target_memory=pl.Mem.Acc)
        return pl.tile.store(acc, {offsets}, out, shapes={window}, pre_quant=0.5)
"""
        with pytest.raises((ValueError, InvalidOperationError), match=error):
            self._generate_mlir_all_incore(pl.parse_program(source), backend_type=arch)

    @pytest.mark.parametrize("per_column", [False, True])
    def test_conv_store_preserves_window_and_runtime_scale(self, per_column):
        scale = (
            "pl.tile.move(pl.tile.load(words, [0, 0], [1, 32], target_memory=pl.Mem.Mat), pl.Mem.Scaling)"
            if per_column
            else "control"
        )
        program = pl.parse_program(f"""
@pl.program
class ConvStore:
    @pl.function(type=pl.FunctionType.AIC)
    def writeback(self, words: pl.Tensor[[1, 32], pl.UINT64], control: pl.Scalar[pl.UINT64],
                  out: pl.Out[pl.Tensor[[1, 64, 2, 32], pl.FP16, pl.NCHW]]):
        acc = pl.tile.create([32, 32], pl.INT32, target_memory=pl.Mem.Acc)
        return pl.tile.store(acc, [0, 16, 0, 8], out, shapes=[1, 32, 2, 16], pre_quant={scale})
""")
        mlir = self._generate_mlir_all_incore(program, backend_type=BackendType.Ascend950)
        store = next(line for line in mlir.splitlines() if "pto.tstore ins(" in line)
        assert "!pto.partition_tensor_view<1x32x2x16xf16" in store
        if per_column:
            assert re.search(r" fp %.*loc=scaling", store)
        else:
            assert re.search(r", %\w+ : i64\) outs", store)

    def test_a5_per_column_extract_to_hif8(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[32, 64], pl.FP16],
                y: pl.Tensor[[64, 32], pl.FP16],
                scale: pl.Tensor[[1, 32], pl.UINT64],
                weights: pl.Tensor[[32, 32], pl.HF8],
                output: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
            ):
                a = pl.tile.load(x, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
                b = pl.tile.load(y, [0, 0], [64, 32], target_memory=pl.Mem.Mat)
                acc = pl.tile.matmul(pl.tile.move(a, pl.Mem.Left), pl.tile.move(b, pl.Mem.Right))
                words = pl.tile.load(scale, [0, 0], [1, 32], target_memory=pl.Mem.Mat)
                fp = pl.tile.move(words, pl.Mem.Scaling)
                window = pl.tile.extract(
                    acc, 16, 0, [16, 32], target_memory=pl.Mem.Mat, dtype=pl.HF8, pre_quant=fp
                )
                w = pl.tile.load(weights, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
                result = pl.tile.matmul(pl.tile.move(window, pl.Mem.Left), pl.tile.move(w, pl.Mem.Right))
                return pl.tile.store(result, [0, 0], output)

        mlir = self._generate_mlir_all_incore(Prog, backend_type=BackendType.Ascend950)
        extract = next(line for line in mlir.splitlines() if "pto.textract ins(" in line and " fp " in line)
        assert "loc=acc, dtype=f32" in extract
        assert "loc=scaling, dtype=ui64" in extract
        assert "loc=mat, dtype=!pto.hif8" in extract

    @pytest.fixture
    def vector_fixpipe_program(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[32, 64], pl.INT8],
                rhs: pl.Tensor[[64, 32], pl.INT8],
                scale: pl.Tensor[[1, 32], pl.UINT64],
                identity: pl.Tensor[[32, 32], pl.FP16],
                gm: pl.Out[pl.Tensor[[32, 32], pl.FP16]],
                out_mat: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
                out_window: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
                out_insert: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ):
                fp_mat = pl.tile.load(scale, [0, 0], [1, 32], target_memory=pl.Mem.Mat)
                fp = pl.tile.move(fp_mat, pl.Mem.Scaling)
                a = pl.tile.load(lhs, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
                b = pl.tile.load(rhs, [0, 0], [64, 32], target_memory=pl.Mem.Mat)
                c = pl.tile.matmul(pl.tile.move(a, pl.Mem.Left), pl.tile.move(b, pl.Mem.Right))
                gm = pl.tile.store(c, [0, 0], gm, pre_quant=fp, pre_relu=True)
                c_mat = pl.tile.move(c, pl.Mem.Mat, dtype=pl.FP16, pre_quant=fp, pre_relu=True)
                eye = pl.tile.load(identity, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
                copied = pl.tile.matmul(pl.tile.move(c_mat, pl.Mem.Left), pl.tile.move(eye, pl.Mem.Right))
                out_mat = pl.tile.store(copied, [0, 0], out_mat)
                window = pl.tile.extract(
                    c,
                    16,
                    16,
                    [16, 16],
                    target_memory=pl.Mem.Mat,
                    dtype=pl.FP16,
                    pre_quant=fp,
                    pre_relu=True,
                )
                small_eye = pl.tile.extract(eye, 0, 0, [16, 16], target_memory=pl.Mem.Right)
                result = pl.tile.matmul(pl.tile.move(window, pl.Mem.Left), small_eye)
                out_window = pl.tile.store(result, [0, 0], out_window)
                mat = pl.tile.create([32, 32], pl.FP16, target_memory=pl.Mem.Mat)
                mat = pl.assemble(mat, c, [0, 0], pre_quant=fp, pre_relu=True)
                product = pl.tile.matmul(pl.tile.move(mat, pl.Mem.Left), pl.tile.move(eye, pl.Mem.Right))
                out_insert = pl.tile.store(product, [0, 0], out_insert)
                return gm, out_mat, out_window, out_insert

        return Prog

    def test_a2a3_vector_fixpipe(self, vector_fixpipe_program):
        mlir = self._generate_mlir_all_incore(vector_fixpipe_program, backend_type=BackendType.Ascend910)
        assert re.search(r"pto\.tmov ins\(.*loc=acc.*loc=scaling", mlir)
        assert re.search(r"pto\.tinsert ins\(.* fp %.*loc=scaling", mlir)
        assert re.search(r"pto\.textract ins\(.* fp %.*loc=scaling", mlir)

    @pytest.mark.parametrize("columns", [256, 272, 512])
    def test_a2a3_fbuf_capacity(self, columns):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self, words: pl.Tensor[[1, columns], pl.INT64], out: pl.Out[pl.Tensor[[16, 32], pl.FP16]]
            ):
                packed = pl.tile.load(words, [0, 0], [1, columns], target_memory=pl.Mem.Mat)
                acc = pl.tile.create([16, 32], pl.INT32, target_memory=pl.Mem.Acc)
                return pl.tile.store(acc, [0, 0], out, pre_quant=pl.tile.move(packed, pl.Mem.Scaling))

        if columns > 256:
            with pytest.raises(
                (pypto.Error, ValueError), match=r"Scaling buffer usage .* exceeds platform limit \(2048"
            ):
                self._generate_mlir_all_incore(Prog, backend_type=BackendType.Ascend910)
        else:
            assert "pto.tstore" in self._generate_mlir_all_incore(Prog, backend_type=BackendType.Ascend910)
        assert "pto.tstore" in self._generate_mlir_all_incore(Prog, backend_type=BackendType.Ascend950)

    def test_a5_vector_fixpipe_assembles(self, tmp_path, vector_fixpipe_program):
        mlir = self._generate_mlir_all_incore(vector_fixpipe_program, backend_type=BackendType.Ascend950)
        assert re.search(r"pto\.tstore ins\(.* fp %.*loc=scaling.*reluPreMode", mlir), mlir
        assert re.search(r"pto\.tmov ins\(.*loc=acc.*, %.*loc=scaling.*loc=mat.*reluPreMode", mlir), mlir
        src = tmp_path / "vector_fixpipe.pto"
        dst = tmp_path / "vector_fixpipe.cpp"
        src.write_text(mlir)
        ptoas = find_ptoas_binary()
        if not ptoas:
            pytest.skip("PTOAS is required for the vector FIXPIPE assembly check")
        subprocess.run([ptoas, "--pto-arch=a5", "--pto-level=level3", str(src), "-o", str(dst)], check=True)
        cpp = dst.read_text()
        assert "TSTORE_FP" in cpp
        assert "TEXTRACT_FP" in cpp
        assert "TINSERT_FP" in cpp
        assert "TMOV_FP" in cpp
        assert "TileType::Scaling" in cpp

    @pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
    def test_vector_fixpipe_distributed_store(self, backend_type):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[32, 64], pl.INT8],
                rhs: pl.Tensor[[64, 32], pl.INT8],
                scale: pl.Tensor[[1, 32], pl.UINT64],
                out: pl.InOut[pld.DistributedTensor[[32, 32], pl.FP16]],
            ):
                fp_mat = pl.tile.load(scale, [0, 0], [1, 32], target_memory=pl.Mem.Mat)
                fp = pl.tile.move(fp_mat, pl.Mem.Scaling)
                a = pl.tile.load(lhs, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
                b = pl.tile.load(rhs, [0, 0], [64, 32], target_memory=pl.Mem.Mat)
                c = pl.tile.matmul(pl.tile.move(a, pl.Mem.Left), pl.tile.move(b, pl.Mem.Right))
                return pl.tile.store(c, [0, 0], out, pre_quant=fp)

        mlir = self._generate_mlir_all_incore(Prog, backend_type=backend_type)
        assert re.search(r"pto\.tstore ins\(.* fp %.*loc=scaling", mlir), mlir

    @pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
    @pytest.mark.parametrize(
        ("control", "word"),
        [
            ("1.0 / 1024", SCALE_WORD),
            ("2", 0x40000000),
            ("-2", 0xC0000000),
            ("pl.const(0x3e800000, pl.INT64)", 0x3E800000),
            ("pl.const(0x4000003e800001, pl.UINT64)", 0x4000003E800001),
        ],
    )
    def test_acc_to_mat_assemble_emits_pre_quant_clause_and_relu_attr(self, backend_type, control, word):
        """An INT32 accumulator dequantized into an FP16 Mat scratch, then read by
        a second matmul — the whole chain stays on the cube.

        PTOAS 0.65 fixes the scaled ``TINSERT`` overload ambiguity, so this runs
        with verification enabled on both A2/A3 and A5. The assertions also pin
        the ``.pto`` spelling consumed by that corrected toolchain.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                k: pl.Tensor[[128, 64], pl.INT8],
                q: pl.Tensor[[128, 64], pl.INT8],
                w: pl.Tensor[[128, 32], pl.FP16],
                out: pl.Out[pl.Tensor[[128, 32], pl.FP32]],
            ) -> pl.Tensor[[128, 32], pl.FP32]:
                k_mat = pl.tile.load(k, [0, 0], [128, 64], target_memory=pl.Mem.Mat)
                q_mat = pl.tile.load(q, [0, 0], [128, 64], target_memory=pl.Mem.Mat)
                acc = pl.tile.matmul(
                    pl.tile.move(k_mat, target_memory=pl.Mem.Left),
                    pl.tile.move(pl.tile.transpose_view(q_mat), target_memory=pl.Mem.Right),
                )
                s_mat = pl.tile.create([128, 128], pl.FP16, target_memory=pl.Mem.Mat)
                s_mat = pl.tile.assemble(s_mat, acc, [0, 0], pre_quant=1.0 / 1024, pre_relu=True)
                w_mat = pl.tile.load(w, [0, 0], [128, 32], target_memory=pl.Mem.Mat)
                y = pl.tile.matmul(
                    pl.tile.move(s_mat, target_memory=pl.Mem.Left),
                    pl.tile.move(w_mat, target_memory=pl.Mem.Right),
                )
                return pl.tile.store(y, [0, 0], out)

        # Substitute the DSL spelling at the same real Acc writeback site so this
        # checks parsing and reprinting of both Python literals and typed words.
        source, count = re.subn(r"pre_quant=[^,)]+", f"pre_quant={control}", ir.python_print(Prog), count=1)
        assert count == 1
        program = pl.parse_program(source)
        printed = ir.python_print(program)
        if control.startswith("pl.const"):
            assert "pre_quant=pl.const(" in printed
        reparsed = pl.parse_program(printed)
        ir.assert_structural_equal(program, reparsed)
        mlir = self._generate_mlir_all_incore(reparsed, backend_type=backend_type)
        tinserts = [line for line in mlir.splitlines() if "pto.tinsert" in line]
        assert len(tinserts) == 1, f"one Acc->Mat writeback expected, got {len(tinserts)}:\n{mlir}"
        line = tinserts[0]
        assert f"arith.constant {word} : i64" in mlir, mlir
        assert "index, index pre_quant %" in line and " : i64)" in line, (
            f"pre_quant belongs inside ins(...) after the type list:\n{line}"
        )
        # The debug `loc(...)` suffix follows the op, so match the dict itself
        # rather than the end of the line.
        assert ") {reluPreMode = #pto<relu_pre_mode normal_relu>}" in line, (
            f"pre_relu must ride as an attribute dict after outs(...):\n{line}"
        )
        assert "loc=acc, dtype=i32" in line and "loc=mat, dtype=f16" in line, (
            f"this writeback is the i32 -> f16 dequant (DEQF16):\n{line}"
        )

    def test_folded_fp32_assemble_operand_roundtrips(self):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.AIC)
            def kernel(self, x: pl.Tensor[[32, 32], pl.INT8]):
                panel = pl.tile.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
                acc = pl.tile.matmul(pl.tile.move(panel, pl.Mem.Left), pl.tile.move(panel, pl.Mem.Right))
                target = pl.tile.create([32, 32], pl.INT8, target_memory=pl.Mem.Mat)
                scale: pl.Scalar[pl.FP32] = pl.const(0.5, pl.FP32)
                target = pl.tile.assemble(target, acc, [0, 0], pre_quant=scale)

        folded = passes.simplify()(Program)
        replayed = pl.parse_program(folded.as_python())
        ir.assert_structural_equal(folded, replayed)

    @pytest.mark.parametrize(
        ("dtype", "packing"),
        [("FP32", "arith.bitcast"), ("INT64", None), ("UINT64", "ui64 to i64")],
    )
    def test_assemble_runtime_scalar_control(self, dtype, packing):
        program = pl.parse_program(
            "@pl.program\n"
            "class Prog:\n"
            "    @pl.function(type=pl.FunctionType.AIC)\n"
            f"    def kernel(self, control: pl.Scalar[pl.{dtype}]):\n"
            "        acc = pl.tile.create([32, 32], pl.INT32, target_memory=pl.Mem.Acc)\n"
            "        mat = pl.tile.create([32, 32], pl.INT8, target_memory=pl.Mem.Mat)\n"
            "        mat = pl.tile.assemble(mat, acc, [0, 0], pre_quant=control)\n"
        )
        mlir = self._generate_mlir_all_incore(program, backend_type=BackendType.Ascend950)
        assert re.search(r"pto\.tinsert ins\(.*pre_quant %\w+ : i64", mlir)
        if packing:
            assert packing in mlir
        else:
            assert "pre_quant %arg0 : i64" in mlir
        assert ("arith.ori" in mlir) == (dtype == "FP32")

    @pytest.mark.parametrize(
        ("width", "offset", "accepted"),
        [
            (65568, "65536", False),
            (65568, "col", False),
            (65568, "65504", True),
            (65568, "pl.const(65504, pl.UINT64)", True),
            (65568, "(col % 2048) * 32", True),
            (65536, "col", True),
        ],
    )
    def test_scaled_assemble_offset_fits_native_tinsert(self, width, offset, accepted):
        # A single-row NZ Mat can fit in L1 even when its column coordinate
        # exceeds uint16. Prior EmitC truncated 65536 to zero on the device.
        program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel(self, a: pl.Tensor[[1, 32], pl.INT8], b: pl.Tensor[[32, 32], pl.INT8],
               col: pl.Scalar[pl.INDEX]):
        lhs = pl.tile.load(a, [0, 0], [1, 512], valid_shape=[1, 32], target_memory=pl.Mem.Mat)
        rhs = pl.tile.load(b, [0, 0], [512, 32], valid_shape=[32, 32], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(pl.tile.move(lhs, pl.Mem.Left), pl.tile.move(rhs, pl.Mem.Right))
        target: pl.Tile[[1, {width}], pl.INT8, pl.Mem.Mat,
                        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major)
                        ] = pl.tile.create([1, {width}], pl.INT8, target_memory=pl.Mem.Mat)
        target = pl.tile.assemble(target, acc, [0, {offset}], pre_quant=1.0)
""")
        if accepted:
            assert "pto.tinsert" in self._generate_mlir_all_incore(
                program, backend_type=BackendType.Ascend950
            )
        else:
            with pytest.raises(ValueError, match="TINSERT offset 1 to fit uint16"):
                self._generate_mlir_all_incore(program, backend_type=BackendType.Ascend950)

    def test_scaled_assemble_rejects_an_unaligned_nz_window(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.AIC)
            def kernel(self, x: pl.Tensor[[32, 32], pl.INT8]):
                panel = pl.tile.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
                acc = pl.tile.matmul(pl.tile.move(panel, pl.Mem.Left), pl.tile.move(panel, pl.Mem.Right))
                target = pl.tile.create([32, 64], pl.INT8, target_memory=pl.Mem.Mat)
                target = pl.tile.assemble(target, acc, [0, 1], pre_quant=1.0)

        with pytest.raises(ValueError, match="column offset aligned to 32 elements"):
            self._generate_mlir_all_incore(Prog, backend_type=BackendType.Ascend950)

    @pytest.mark.parametrize(
        ("destination", "scale", "valid_rows", "valid_cols", "expected"),
        [
            ("INT8", "0.5", 32, 16, "live Acc valid columns.*multiple of 32"),
            ("FP16", "fp", 32, 17, "live Acc valid columns.*multiple of 16"),
            ("FP16", "0.5", 16, 32, "live shape.*physical Acc rows"),
            ("FP16", "fp", 32, 16, None),
        ],
    )
    def test_scaled_assemble_checks_live_acc_valid_shape(
        self, destination, scale, valid_rows, valid_cols, expected
    ):
        # The discarded set_validshape result and the original Acc share the
        # descriptor observed by TINSERT, even though their IR types differ.
        program = pl.parse_program(
            "@pl.program\n"
            "class Prog:\n"
            "    @pl.function(type=pl.FunctionType.AIC)\n"
            "    def kernel(self, x: pl.Tensor[[32, 32], pl.INT8], scales: pl.Tensor[[1, 32], pl.UINT64]):\n"
            "        panel = pl.tile.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Mat)\n"
            "        left = pl.tile.move(panel, pl.Mem.Left)\n"
            "        acc = pl.tile.matmul(left, pl.tile.move(panel, pl.Mem.Right))\n"
            "        scale_mat = pl.tile.load(scales, [0, 0], [1, 32], target_memory=pl.Mem.Mat)\n"
            "        fp = pl.tile.move(scale_mat, pl.Mem.Scaling)\n"
            f"        pl.tile.set_validshape(acc, {valid_rows}, {valid_cols})\n"
            f"        mat = pl.tile.create([32, 64], pl.{destination}, target_memory=pl.Mem.Mat)\n"
            f"        mat = pl.tile.assemble(mat, acc, [0, 32], pre_quant={scale})\n"
        )
        if expected:
            with pytest.raises(ValueError, match=expected):
                self._generate_mlir_all_incore(program, backend_type=BackendType.Ascend950)
        else:
            mlir = self._generate_mlir_all_incore(program, backend_type=BackendType.Ascend950)
            assert "pto.set_validshape" in mlir and re.search(r"pto\.tinsert ins\(.* fp %.*loc=scaling", mlir)

    @pytest.mark.parametrize(
        "order",
        [
            "after_insert",
            "restored",
            "other_branch",
            "zero_iterations",
            "one_iteration",
            "loop_local",
            "loop_backedge",
            "loop_local_stale",
        ],
    )
    def test_scaled_assemble_uses_reaching_acc_shape(self, order):
        make_acc = "acc = pl.tile.matmul(left, right)\n"
        insert = (
            "mat = pl.tile.create([32, 32], pl.FP16, target_memory=pl.Mem.Mat)\n"
            "mat = pl.tile.assemble(mat, acc, [0, 0], pre_quant=0.5)\n"
            "result = pl.tile.matmul(pl.tile.move(mat, pl.Mem.Left), pl.tile.move(mat, pl.Mem.Right))\n"
            "out = pl.tile.store(result, [0, 0], out)\n"
        )
        narrow = "tail = pl.tile.set_validshape(acc, 16, 32)\nraw = pl.tile.store(tail, [0, 0], raw)\n"
        restore = "pl.tile.set_validshape(acc, 32, 32)\n"
        loop = "for _ in pl.range(2):\n"
        body = {
            "after_insert": make_acc + insert + narrow,
            "restored": make_acc + narrow + restore + insert,
            "other_branch": make_acc
            + "if condition:\n"
            + textwrap.indent(narrow, "    ")
            + "else:\n"
            + textwrap.indent(insert, "    "),
            "zero_iterations": make_acc
            + "for _ in pl.range(0):\n"
            + textwrap.indent(narrow + insert, "    ")
            + insert,
            "one_iteration": make_acc + "for _ in pl.range(1):\n" + textwrap.indent(insert + narrow, "    "),
            "loop_local": loop + textwrap.indent(make_acc + insert + narrow, "    "),
            "loop_backedge": make_acc + loop + textwrap.indent(insert + narrow, "    "),
            "loop_local_stale": loop + textwrap.indent(make_acc + narrow + insert, "    "),
        }[order]
        program = pl.parse_program(
            "@pl.program\n"
            "class Program:\n"
            "    @pl.function(type=pl.FunctionType.AIC)\n"
            "    def kernel(self, x: pl.Tensor[[32, 32], pl.INT8], condition: pl.Scalar[pl.BOOL],\n"
            "               out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],\n"
            "               raw: pl.Out[pl.Tensor[[32, 32], pl.INT32]]):\n"
            "        panel = pl.tile.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Mat)\n"
            "        left = pl.tile.move(panel, pl.Mem.Left)\n"
            "        right = pl.tile.move(panel, pl.Mem.Right)\n" + textwrap.indent(body, "        ")
        )
        if order in ("loop_backedge", "loop_local_stale"):
            with pytest.raises(ValueError, match="preserve the physical Acc rows"):
                self._generate_mlir_all_incore(program, backend_type=BackendType.Ascend950)
        else:
            mlir = self._generate_mlir_all_incore(program, backend_type=BackendType.Ascend950)
            assert "pto.tinsert" in mlir
            if order != "zero_iterations":
                assert "pto.set_validshape" in mlir

    def test_scaled_assemble_rejects_growing_past_the_verified_window(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.AIC)
            def kernel(self, x: pl.Tensor[[32, 32], pl.INT8]):
                panel = pl.tile.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
                acc = pl.tile.matmul(pl.tile.move(panel, pl.Mem.Left), pl.tile.move(panel, pl.Mem.Right))
                prefix = pl.tile.set_validshape(acc, 32, 16)
                pl.tile.set_validshape(acc, 32, 32)
                mat = pl.tile.create([32, 64], pl.FP16, target_memory=pl.Mem.Mat)
                mat = pl.tile.assemble(mat, prefix, [0, 16], pre_quant=0.5)

        with pytest.raises(ValueError, match="fit the verified insertion window"):
            self._generate_mlir_all_incore(Prog, backend_type=BackendType.Ascend950)

    def test_scaled_assemble_separate_destination_requires_full_live_acc(self):
        backend.set_backend_type(BackendType.Ascend950)

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.AIC)
            def kernel(self):
                acc: pl.Tile[[32, 32], pl.INT32, pl.MemRef("acc", 0, 4096), pl.Mem.Acc] = pl.tile.create(
                    [32, 32], pl.INT32, target_memory=pl.Mem.Acc
                )
                mat: pl.Tile[[32, 32], pl.FP16, pl.MemRef("first", 0, 2048), pl.Mem.Mat] = pl.tile.create(
                    [32, 32], pl.FP16, target_memory=pl.Mem.Mat
                )
                pl.tile.set_validshape(acc, 32, 16)
                _result: pl.Tile[[32, 32], pl.FP16, pl.MemRef("second", 0, 2048), pl.Mem.Mat] = (
                    pl.tile.assemble(mat, acc, [0, 0], pre_quant=0.5)
                )

        with pytest.raises(ValueError, match="requires a full-width Acc"):
            codegen.PTOCodegen().generate(Prog)

    @pytest.mark.parametrize("control_dtype", [pl.FP32, pl.INT64, pl.UINT64])
    def test_runtime_scalar_store_controls(self, control_dtype):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                k: pl.Tensor[[32, 64], pl.INT8],
                q: pl.Tensor[[64, 32], pl.INT8],
                control: pl.Scalar[control_dtype],
                out: pl.Out[pl.Tensor[[32, 32], pl.INT8]],
            ) -> pl.Tensor[[32, 32], pl.INT8]:
                a = pl.tile.load(k, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
                b = pl.tile.load(q, [0, 0], [64, 32], target_memory=pl.Mem.Mat)
                acc = pl.tile.matmul(pl.tile.move(a, pl.Mem.Left), pl.tile.move(b, pl.Mem.Right))
                return pl.tile.store(acc, [0, 0], out, pre_quant=control)

        mlir = self._generate_mlir_all_incore(Prog, backend_type=BackendType.Ascend950)
        assert re.search(r"pto\.tstore ins\(.*?, %[^ ]+ : i64\) outs", mlir), mlir
        if control_dtype == pl.FP32:
            assert "arith.bitcast" in mlir and "arith.extui" in mlir and "arith.ori" in mlir
            assert str(1 << 46) in mlir
        else:
            assert "arith.bitcast" not in mlir and "arith.ori" not in mlir

    @pytest.mark.parametrize("arch", [BackendType.Ascend910, BackendType.Ascend950])
    def test_chained_store_aliases_distinguish_numeric_and_packed_scale(self, arch):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[32, 32], pl.INT8],
                b: pl.Tensor[[32, 32], pl.INT8],
                out: pl.InOut[pl.Tensor[[32, 64], pl.FP16]],
            ) -> pl.Tensor[[32, 64], pl.FP16]:
                lhs = pl.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
                rhs = pl.load(b, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
                acc = pl.tile.matmul(lhs, rhs)
                first = pl.store(acc, [0, 0], out, pre_quant=pl.const(0x3F800000, pl.INT64))
                return pl.tile.store(acc, [0, 32], first, pre_quant=0x3F800000)

        mlir = self._generate_mlir_all_incore(Prog, backend_type=arch)
        words = dict(re.findall(r"(%[\w]+) = arith.constant (\d+) : i64", mlir))
        stores = re.findall(r"pto.tstore ins\(.*?, (%[\w]+) : i64\) outs\((%[\w]+)", mlir)
        # An explicitly typed word is 1.0f's bits, while a Python integer
        # denotes a numerical multiplier that is itself converted to FP32.
        assert [int(words[scale]) for scale, _ in stores] == [0x3F800000, 0x4E7E0000]
        partitions = dict(re.findall(r"(%[\w]+) = pto.partition_view (%[\w]+)", mlir))
        assert partitions[stores[0][1]] == partitions[stores[1][1]]

    def test_acc_to_gm_store_emits_pre_quant_operand_and_relu_attr(self):
        """The same epilogue on the direct-to-GM path, where the packed scale is a
        second ``ins(...)`` operand rather than a trailing clause."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                k: pl.Tensor[[128, 64], pl.INT8],
                q: pl.Tensor[[128, 64], pl.INT8],
                out: pl.Out[pl.Tensor[[128, 128], pl.FP16]],
            ) -> pl.Tensor[[128, 128], pl.FP16]:
                k_mat = pl.tile.load(k, [0, 0], [128, 64], target_memory=pl.Mem.Mat)
                q_mat = pl.tile.load(q, [0, 0], [128, 64], target_memory=pl.Mem.Mat)
                acc = pl.tile.matmul(
                    pl.tile.move(k_mat, target_memory=pl.Mem.Left),
                    pl.tile.move(pl.tile.transpose_view(q_mat), target_memory=pl.Mem.Right),
                )
                return pl.tile.store(acc, [0, 0], out, pre_quant=1.0 / 1024, pre_relu=True)

        mlir = self._generate_mlir_all_incore(Prog)
        stores = [line for line in mlir.splitlines() if "pto.tstore " in line]
        assert len(stores) == 1, f"one Acc->GM writeback expected, got {len(stores)}:\n{mlir}"
        line = stores[0]
        assert f"arith.constant {self.SCALE_WORD} : i64" in mlir, (
            f"pre_quant=1/1024 must encode as the FP32 bit pattern {self.SCALE_WORD:#x}:\n{mlir}"
        )
        ins_clause = line.split("ins(", 1)[1].split(") outs(", 1)[0]
        assert ins_clause.endswith(" : i64"), (
            f"pto.tstore takes the packed scale as a second ins(...) operand:\n{line}"
        )
        assert "reluPreMode = #pto<relu_pre_mode normal_relu>" in line, (
            f"pre_relu must ride in the attribute dict:\n{line}"
        )

    def test_pre_relu_alone_rides_the_unscaled_writeback(self):
        """``pre_relu`` without a scale is not a degenerate quantized store — it
        attaches to the ordinary ``f32 -> bf16`` narrowing, which needs no
        ``pre_quant`` operand at all. Emitting one would change the instruction
        (and on A2/A3 there is no scaled ``f32 -> bf16`` mode to change it to)."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[128, 64], pl.BF16],
                b: pl.Tensor[[64, 128], pl.BF16],
                w: pl.Tensor[[128, 32], pl.BF16],
                out: pl.Out[pl.Tensor[[128, 32], pl.FP32]],
            ) -> pl.Tensor[[128, 32], pl.FP32]:
                a_mat = pl.tile.load(a, [0, 0], [128, 64], target_memory=pl.Mem.Mat)
                b_mat = pl.tile.load(b, [0, 0], [64, 128], target_memory=pl.Mem.Mat)
                acc = pl.tile.matmul(
                    pl.tile.move(a_mat, target_memory=pl.Mem.Left),
                    pl.tile.move(b_mat, target_memory=pl.Mem.Right),
                )
                s_mat = pl.tile.create([128, 128], pl.BF16, target_memory=pl.Mem.Mat)
                s_mat = pl.tile.assemble(s_mat, acc, [0, 0], pre_relu=True)
                w_mat = pl.tile.load(w, [0, 0], [128, 32], target_memory=pl.Mem.Mat)
                y = pl.tile.matmul(
                    pl.tile.move(s_mat, target_memory=pl.Mem.Left),
                    pl.tile.move(w_mat, target_memory=pl.Mem.Right),
                )
                return pl.tile.store(y, [0, 0], out)

        mlir = self._generate_mlir_all_incore(Prog)
        tinserts = [line for line in mlir.splitlines() if "pto.tinsert" in line]
        assert len(tinserts) == 1, f"one Acc->Mat writeback expected, got {len(tinserts)}:\n{mlir}"
        assert "pre_quant" not in mlir, f"relu alone must emit no scale operand:\n{mlir}"
        assert "reluPreMode = #pto<relu_pre_mode normal_relu>" in tinserts[0], tinserts[0]

    def test_plain_assemble_and_store_keep_their_byte_identical_form(self):
        """No epilogue kwargs must mean no extra operand and no extra attribute —
        an ordinary kernel's ``.pto`` is unchanged by this feature."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[128, 64], pl.FP16],
                b: pl.Tensor[[64, 128], pl.FP16],
                out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
            ) -> pl.Tensor[[128, 128], pl.FP32]:
                a_mat = pl.tile.load(a, [0, 0], [128, 64], target_memory=pl.Mem.Mat)
                b_mat = pl.tile.load(b, [0, 0], [64, 128], target_memory=pl.Mem.Mat)
                acc = pl.tile.matmul(
                    pl.tile.move(a_mat, target_memory=pl.Mem.Left),
                    pl.tile.move(b_mat, target_memory=pl.Mem.Right),
                )
                return pl.tile.store(acc, [0, 0], out)

        mlir = self._generate_mlir_all_incore(Prog)
        assert "pre_quant" not in mlir, f"an epilogue-free kernel must emit no pre_quant:\n{mlir}"
        assert "relu_pre_mode" not in mlir, f"an epilogue-free kernel must emit no relu:\n{mlir}"

    @pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
    @pytest.mark.parametrize("use_move", [False, True])
    def test_acc_to_mat_emits_pre_quant_and_relu(self, backend_type, use_move):
        """An INT32 accumulator dequantized into an FP16 Mat scratch, then read by
        a second matmul — the whole chain stays on the cube.

        PTOAS 0.65 fixes the scaled ``TINSERT`` overload ambiguity, so this runs
        with verification enabled on both A2/A3 and A5. The assertions also pin
        the ``.pto`` spelling consumed by that corrected toolchain.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                k: pl.Tensor[[128, 64], pl.INT8],
                q: pl.Tensor[[128, 64], pl.INT8],
                w: pl.Tensor[[128, 32], pl.FP16],
                out: pl.Out[pl.Tensor[[128, 32], pl.FP32]],
            ) -> pl.Tensor[[128, 32], pl.FP32]:
                k_mat = pl.tile.load(k, [0, 0], [128, 64], target_memory=pl.Mem.Mat)
                q_mat = pl.tile.load(q, [0, 0], [128, 64], target_memory=pl.Mem.Mat)
                acc = pl.tile.matmul(
                    pl.tile.move(k_mat, target_memory=pl.Mem.Left),
                    pl.tile.move(pl.tile.transpose_view(q_mat), target_memory=pl.Mem.Right),
                )
                if use_move:
                    s_mat = pl.tile.move(acc, pl.Mem.Mat, dtype=pl.FP16, pre_quant=1.0 / 1024, pre_relu=True)
                else:
                    s_mat = pl.tile.create([128, 128], pl.FP16, target_memory=pl.Mem.Mat)
                    s_mat = pl.tile.assemble(s_mat, acc, [0, 0], pre_quant=1.0 / 1024, pre_relu=True)
                w_mat = pl.tile.load(w, [0, 0], [128, 32], target_memory=pl.Mem.Mat)
                y = pl.tile.matmul(
                    pl.tile.move(s_mat, target_memory=pl.Mem.Left),
                    pl.tile.move(w_mat, target_memory=pl.Mem.Right),
                )
                return pl.tile.store(y, [0, 0], out)

        mlir = self._generate_mlir_all_incore(Prog, backend_type=backend_type)
        assert f"arith.constant {self.SCALE_WORD} : i64" in mlir
        mnemonic = '"pto.tmov"' if use_move else "pto.tinsert"
        [line] = [line for line in mlir.splitlines() if mnemonic in line]
        if use_move:
            assert "operandSegmentSizes = array<i32: 1, 1, 0, 1>" in line
            assert ", i64) -> ()" in line
        else:
            assert "index, index pre_quant %" in line and " : i64)" in line
        assert "reluPreMode = #pto<relu_pre_mode normal_relu>" in line
        assert "loc=acc, dtype=i32" in line and "loc=mat, dtype=f16" in line, (
            f"this writeback is the i32 -> f16 dequant (DEQF16):\n{line}"
        )

    @pytest.mark.parametrize("scale", ["0.5", "fp"])
    @pytest.mark.parametrize(
        "order",
        [
            "stale",
            "restored",
            "after_move",
            "loop_backedge",
            "loop_local",
            "loop_local_stale",
            "separate_arms",
            "loop_restored",
            "loop_conditional_restore",
            "one_iteration",
            "branch_restored",
        ],
    )
    def test_scaled_move_uses_live_acc_shape(self, scale, order):
        move = (
            f"mat = pl.tile.move(acc, pl.Mem.Mat, dtype=pl.FP16, pre_quant={scale})\n"
            "left_mat = pl.tile.move(mat, pl.Mem.Left)\n"
            "result = pl.tile.matmul(left_mat, pl.tile.move(mat, pl.Mem.Right))\n"
            "out = pl.tile.store(result, [0, 0], out)\n"
        )
        narrow = "pl.tile.set_validshape(acc, 32, 16)\n"
        restore = "pl.tile.set_validshape(acc, 32, 32)\n"
        make_acc = "acc = pl.tile.matmul(left, pl.tile.move(panel, pl.Mem.Right))\n"
        body = {
            "stale": narrow + move,
            "restored": narrow + restore + move,
            "after_move": move + narrow,
            "separate_arms": "if condition:\n"
            + textwrap.indent(narrow, "    ")
            + "else:\n"
            + textwrap.indent(move, "    "),
            "loop_backedge": "for _ in pl.range(2):\n" + textwrap.indent(move + narrow, "    "),
            "loop_local": "for _ in pl.range(2):\n" + textwrap.indent(make_acc + move + narrow, "    "),
            "loop_local_stale": "for _ in pl.range(2):\n" + textwrap.indent(make_acc + narrow + move, "    "),
            "loop_restored": "for _ in pl.range(2):\n" + textwrap.indent(move + narrow + restore, "    "),
            "loop_conditional_restore": "for _ in pl.range(2):\n"
            + textwrap.indent(move + narrow + "if condition:\n" + textwrap.indent(restore, "    "), "    "),
            "one_iteration": "for _ in pl.range(1):\n" + textwrap.indent(move + narrow, "    "),
            "branch_restored": "if condition:\n" + textwrap.indent(narrow + restore, "    ") + move,
        }[order]
        if order not in ("loop_local", "loop_local_stale"):
            body = make_acc + body
        program = pl.parse_program(
            "@pl.program\n"
            "class Prog:\n"
            "    @pl.function(type=pl.FunctionType.AIC)\n"
            "    def kernel(self, x: pl.Tensor[[32, 32], pl.INT8], words: pl.Tensor[[1, 32], pl.UINT64],\n"
            "               out: pl.Out[pl.Tensor[[32, 32], pl.FP32]], condition: pl.Scalar[pl.BOOL]):\n"
            "        panel = pl.tile.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Mat)\n"
            "        left = pl.tile.move(panel, pl.Mem.Left)\n"
            "        params = pl.tile.load(words, [0, 0], [1, 32], target_memory=pl.Mem.Mat)\n"
            "        fp = pl.tile.move(params, pl.Mem.Scaling)\n" + textwrap.indent(body, "        ")
        )
        if order in ("stale", "loop_backedge", "loop_conditional_restore", "loop_local_stale"):
            with pytest.raises(ValueError, match="live Acc valid shape"):
                self._generate_mlir_all_incore(program, backend_type=BackendType.Ascend950)
        else:
            assert "pto.tmov" in self._generate_mlir_all_incore(program, backend_type=BackendType.Ascend950)


class TestSetValidShapeCodegen:
    """Tests for tile.set_validshape PTO code generation."""

    def _generate_mlir(self, program_cls) -> str:
        """Run PassManager and PTOCodegen on the given program, return MLIR string."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        optimized = pm.run_passes(program_cls)
        codegen_instance = codegen.PTOCodegen()
        funcs = list(optimized.functions.values())
        assert funcs, "Program has no functions"
        single = ir.Program([funcs[0]], funcs[0].name, optimized.span)
        return codegen_instance.generate(single)

    def test_set_validshape_codegen(self):
        """tile.set_validshape should generate pto.set_validshape."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[32, 32], pl.FP32],
                valid_rows: pl.Scalar[pl.INDEX],
                valid_cols: pl.Scalar[pl.INDEX],
                dst: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                src_tile: pl.Tile[[32, 32], pl.FP32] = pl.load(src, [0, 0], [32, 32])
                narrowed: pl.Tile[[32, 32], pl.FP32] = pl.tile.set_validshape(
                    src_tile, valid_rows, valid_cols
                )
                return pl.store(narrowed, [0, 0], dst)

        mlir = self._generate_mlir(Prog)
        assert "pto.set_validshape" in mlir, (
            f"tile.set_validshape should generate pto.set_validshape, got:\n{mlir}"
        )

    def test_set_validshape_on_gather_output_codegen(self):
        """Regression for issue #1174: tile.set_validshape on a tile.gather output
        must allocate the gather output with dynamic validShape (v_row=?, v_col=?)
        and physical-dim valid_row/valid_col operands, so the downstream
        pto.set_validshape sees a dynamic-validShape source (PTOAS requirement)."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[1, 2048], pl.FP32],
                valid_cols: pl.Scalar[pl.INDEX],
                dst: pl.Out[pl.Tensor[[1, 1024], pl.FP32]],
            ) -> pl.Tensor[[1, 1024], pl.FP32]:
                src_tile: pl.Tile[[1, 2048], pl.FP32] = pl.load(src, [0, 0], [1, 2048])
                gathered: pl.Tile[[1, 1024], pl.FP32] = pl.tile.gather_mask(
                    src_tile, mask_pattern=pl.tile.MaskPattern.P1010
                )
                narrowed: pl.Tile[[1, 1024], pl.FP32] = pl.tile.set_validshape(gathered, 1, valid_cols)
                return pl.store(narrowed, [0, 0], dst)

        mlir = self._generate_mlir(Prog)

        gathered_alloc_lines = [
            line for line in mlir.splitlines() if "pto.alloc_tile" in line and "%gathered" in line
        ]
        assert gathered_alloc_lines, f"Expected pto.alloc_tile for 'gathered' var, got:\n{mlir}"
        assert len(gathered_alloc_lines) == 1, (
            f"Expected exactly one alloc_tile for 'gathered', got {len(gathered_alloc_lines)}:\n"
            + "\n".join(gathered_alloc_lines)
        )

        gathered_line = gathered_alloc_lines[0]
        assert "v_row=?" in gathered_line and "v_col=?" in gathered_line, (
            f"alloc_tile for gather output must use dynamic validShape (v_row=?, v_col=?)\n"
            f"so pto.set_validshape sees a dynamic-validShape source (PTOAS requirement);\n"
            f"got line:\n{gathered_line}\n\nfull MLIR:\n{mlir}"
        )
        assert "valid_row =" in gathered_line and "valid_col =" in gathered_line, (
            f"alloc_tile for gather output must carry valid_row / valid_col operands\n"
            f"(initialized to physical dims so tgather writes the full region);\n"
            f"got line:\n{gathered_line}\n\nfull MLIR:\n{mlir}"
        )

        set_vs_lines = [line for line in mlir.splitlines() if "pto.set_validshape" in line]
        assert set_vs_lines, f"Expected pto.set_validshape in codegen output:\n{mlir}"
        for line in set_vs_lines:
            assert "v_row=?" in line and "v_col=?" in line, (
                f"pto.set_validshape source tile_buf type must be dynamic "
                f"(v_row=?, v_col=?); got line:\n{line}\n\nfull MLIR:\n{mlir}"
            )

    def test_set_validshape_updates_source_tile_and_aliases_result(self):
        """tile.set_validshape should mutate the source tile handle and alias the result to it."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[32, 32], pl.FP32],
                valid_rows: pl.Scalar[pl.INDEX],
                valid_cols: pl.Scalar[pl.INDEX],
                dst: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                src_tile: pl.Tile[[32, 32], pl.FP32] = pl.load(src, [0, 0], [32, 32])
                narrowed: pl.Tile[[32, 32], pl.FP32] = pl.tile.set_validshape(
                    src_tile, valid_rows, valid_cols
                )
                return pl.store(narrowed, [0, 0], dst)

        # This regression exercises the legacy Tile emitter's source-name
        # aliasing; default Buffer SSA/metadata is covered by selector tests.
        with passes.PassContext([], enable_buffer_ir=False):
            mlir = self._generate_mlir(Prog)
        set_validshape_line = next(
            strip_loc(line) for line in mlir.splitlines() if "pto.set_validshape" in line
        )
        narrowed_alloc_lines = [
            line.strip() for line in mlir.splitlines() if "%narrowed" in line and "pto.alloc_tile" in line
        ]
        store_line = next(
            line.strip() for line in mlir.splitlines() if "pto.tstore" in line and "%src_tile" in line
        )

        assert "%src_tile" in set_validshape_line, (
            f"Expected pto.set_validshape to target the source tile SSA, got:\n{set_validshape_line}"
        )
        assert "v_row=?" in set_validshape_line and "v_col=?" in set_validshape_line, (
            f"Expected dynamic source tile type on pto.set_validshape, got:\n{set_validshape_line}"
        )
        assert not narrowed_alloc_lines, (
            "Expected set_validshape result to alias the source tile without a second alloc_tile, got:\n"
            + "\n".join(narrowed_alloc_lines)
        )
        assert "%src_tile" in store_line, (
            f"Expected subsequent narrowed uses to resolve to the source tile SSA, got:\n{store_line}"
        )

    def test_set_validshape_on_a_slice_is_rejected(self):
        """A view operand has no valid_row / valid_col operands to update.

        `tile.slice` lowers to a `pto.subview`, which carries its valid extent in
        its own type. ptoas rejects a runtime `pto.set_validshape` against it
        ("expects source tile_buf to have dynamic validShape (?, ?)"), so PyPTO
        must reject it first with a message that names the alternative instead of
        letting the failure surface in the assembler.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[32, 8], pl.FP32],
                dst: pl.Out[pl.Tensor[[8, 8], pl.FP32]],
            ) -> pl.Tensor[[8, 8], pl.FP32]:
                packed: pl.Tile[[32, 8], pl.FP32] = pl.load(
                    src, [0, 0], [32, 8], target_memory=pl.MemorySpace.Vec
                )
                blk: pl.Tile[[8, 8], pl.FP32] = packed[8:16, 0:8]
                narrowed: pl.Tile[[8, 8], pl.FP32] = pl.tile.set_validshape(blk, 8, 4)
                padded: pl.Tile[[8, 8], pl.FP32] = pl.tile.fillpad(narrowed, pad_value=pl.PadValue.zero)
                return pl.store(padded, [0, 0], dst)

        with pytest.raises(ValueError, match="cannot narrow a tile view"):
            self._generate_mlir(Prog)

    def test_set_validshape_rejects_a_dynamic_valid_slice_by_view_provenance(self):
        """A view is recognised by provenance, not by its rendered valid dims.

        `tile.slice` given a runtime `valid_shape` emits a `pto.subview` typed
        `v_row=?, v_col=?` — the same rendering an alloc-backed handle uses. It is
        still a view with no operands to update, so it must be rejected too;
        reading the type tokens instead would emit a `pto.set_validshape` that
        ptoas refuses with "requires a locally bound tile source".
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[32, 8], pl.FP32],
                slice_rows: pl.Scalar[pl.INDEX],
                slice_cols: pl.Scalar[pl.INDEX],
                dst: pl.Out[pl.Tensor[[8, 8], pl.FP32]],
            ) -> pl.Tensor[[8, 8], pl.FP32]:
                packed: pl.Tile[[32, 8], pl.FP32] = pl.load(
                    src, [0, 0], [32, 8], target_memory=pl.MemorySpace.Vec
                )
                blk: pl.Tile[[8, 8], pl.FP32] = pl.tile.slice(
                    packed, [8, 8], [8, 0], valid_shape=[slice_rows, slice_cols]
                )
                narrowed: pl.Tile[[8, 8], pl.FP32] = pl.tile.set_validshape(blk, 8, 4)
                padded: pl.Tile[[8, 8], pl.FP32] = pl.tile.fillpad(narrowed, pad_value=pl.PadValue.zero)
                return pl.store(padded, [0, 0], dst)

        with pytest.raises(ValueError, match="cannot narrow a tile view"):
            self._generate_mlir(Prog)


_ACC_M = 64
_ACC_K = 128
_ACC_N = 256

# tile.assemble cases keep the accumulator small enough for the 128 KiB L0C arena.
_ASM_M = 32
_ASM_K = 128
_ASM_N = 64


@pl.program
class AssembleNarrowedAccIntoFullWindow:
    """A compact matmul result assembled into a *non*-narrowed Acc buffer.

    The two windows address L0C at different fractal strides, so the copy is not
    expressible as a `pto.subview`. Before #2470 both sides read as non-compact
    and the mismatch was a silent miscompile.
    """

    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        lhs: pl.Tensor[[_ASM_M, _ASM_K], pl.INT8],
        rhs: pl.Tensor[[_ASM_K, _ASM_N], pl.INT8],
        valid_rows: pl.Scalar[pl.INDEX],
        output: pl.Out[pl.Tensor[[_ASM_M, 2 * _ASM_N], pl.INT32]],
    ) -> pl.Tensor[[_ASM_M, 2 * _ASM_N], pl.INT32]:
        lhs_tile: pl.Tile[[_ASM_M, _ASM_K], pl.INT8] = pl.load(
            lhs,
            [0, 0],
            [_ASM_M, _ASM_K],
            valid_shape=[valid_rows, _ASM_K],
            target_memory=pl.MemorySpace.Mat,
        )
        rhs_tile: pl.Tile[[_ASM_K, _ASM_N], pl.INT8] = pl.load(
            rhs, [0, 0], [_ASM_K, _ASM_N], target_memory=pl.MemorySpace.Mat
        )
        part: pl.Tile[[_ASM_M, _ASM_N], pl.INT32] = pl.tile.matmul(lhs_tile, rhs_tile)
        big: pl.Tile[[_ASM_M, 2 * _ASM_N], pl.INT32] = pl.tile.create(
            [_ASM_M, 2 * _ASM_N], pl.INT32, target_memory=pl.MemorySpace.Acc
        )
        joined: pl.Tile[[_ASM_M, 2 * _ASM_N], pl.INT32] = pl.tile.assemble(big, part, [0, 0])
        return pl.store(joined, [0, 0], output)


@pl.program
class AssembleFullAccIntoFullWindow:
    """The remedy the diagnostic names: compute the full tile, no narrowing."""

    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        lhs: pl.Tensor[[_ASM_M, _ASM_K], pl.INT8],
        rhs: pl.Tensor[[_ASM_K, _ASM_N], pl.INT8],
        output: pl.Out[pl.Tensor[[_ASM_M, 2 * _ASM_N], pl.INT32]],
    ) -> pl.Tensor[[_ASM_M, 2 * _ASM_N], pl.INT32]:
        lhs_tile: pl.Tile[[_ASM_M, _ASM_K], pl.INT8] = pl.load(
            lhs, [0, 0], [_ASM_M, _ASM_K], target_memory=pl.MemorySpace.Mat
        )
        rhs_tile: pl.Tile[[_ASM_K, _ASM_N], pl.INT8] = pl.load(
            rhs, [0, 0], [_ASM_K, _ASM_N], target_memory=pl.MemorySpace.Mat
        )
        part: pl.Tile[[_ASM_M, _ASM_N], pl.INT32] = pl.tile.matmul(lhs_tile, rhs_tile)
        big: pl.Tile[[_ASM_M, 2 * _ASM_N], pl.INT32] = pl.tile.create(
            [_ASM_M, 2 * _ASM_N], pl.INT32, target_memory=pl.MemorySpace.Acc
        )
        joined: pl.Tile[[_ASM_M, 2 * _ASM_N], pl.INT32] = pl.tile.assemble(big, part, [0, 0])
        return pl.store(joined, [0, 0], output)


@pl.program
class MatmulAccRuntimeNarrowedRows:
    """Issue #2470: the matmul's lhs carries a runtime valid row count."""

    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        lhs: pl.Tensor[[_ACC_M, _ACC_K], pl.INT8],
        rhs: pl.Tensor[[_ACC_K, _ACC_N], pl.INT8],
        valid_rows: pl.Scalar[pl.INDEX],
        output: pl.Out[pl.Tensor[[_ACC_M, _ACC_N], pl.INT32]],
    ) -> pl.Tensor[[_ACC_M, _ACC_N], pl.INT32]:
        lhs_tile: pl.Tile[[_ACC_M, _ACC_K], pl.INT8] = pl.load(
            lhs,
            [0, 0],
            [_ACC_M, _ACC_K],
            valid_shape=[valid_rows, _ACC_K],
            target_memory=pl.MemorySpace.Mat,
        )
        rhs_tile: pl.Tile[[_ACC_K, _ACC_N], pl.INT8] = pl.load(
            rhs, [0, 0], [_ACC_K, _ACC_N], target_memory=pl.MemorySpace.Mat
        )
        acc_tile: pl.Tile[[_ACC_M, _ACC_N], pl.INT32] = pl.tile.matmul(lhs_tile, rhs_tile)
        return pl.store(acc_tile, [0, 0], output)


@pl.program
class MatmulAccFullRows:
    """The same reduction with no narrowing anywhere -- the control case."""

    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        lhs: pl.Tensor[[_ACC_M, _ACC_K], pl.INT8],
        rhs: pl.Tensor[[_ACC_K, _ACC_N], pl.INT8],
        output: pl.Out[pl.Tensor[[_ACC_M, _ACC_N], pl.INT32]],
    ) -> pl.Tensor[[_ACC_M, _ACC_N], pl.INT32]:
        lhs_tile: pl.Tile[[_ACC_M, _ACC_K], pl.INT8] = pl.load(
            lhs, [0, 0], [_ACC_M, _ACC_K], target_memory=pl.MemorySpace.Mat
        )
        rhs_tile: pl.Tile[[_ACC_K, _ACC_N], pl.INT8] = pl.load(
            rhs, [0, 0], [_ACC_K, _ACC_N], target_memory=pl.MemorySpace.Mat
        )
        acc_tile: pl.Tile[[_ACC_M, _ACC_N], pl.INT32] = pl.tile.matmul(lhs_tile, rhs_tile)
        return pl.store(acc_tile, [0, 0], output)


class TestMatmulAccCompactCodegen:
    """Issue #2470: a runtime-narrowed accumulator must reach PTOAS as compact."""

    def _generate_mlir(self, program_cls) -> str:
        """Run PassManager and PTOCodegen on the given program, return MLIR string."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program_cls)
        funcs = list(optimized.functions.values())
        assert funcs, "Program has no functions"
        single = ir.Program([funcs[0]], funcs[0].name, optimized.span)
        return codegen.PTOCodegen().generate(single)

    def test_runtime_narrowed_matmul_stores_from_a_compact_accumulator(self):
        """The store that reads L0C must use the stride ``mad`` wrote it at.

        ``mad`` takes M from the L0A operand's *valid* rows and lays the result
        out with an N-fractal stride of ceil(M/16)*16.  ``TSTORE`` recovers that
        stride only for a compact tile; otherwise it walks L0C at the physical
        ``Rows``, so every N-fractal above the first came back scrambled.
        """
        mlir = self._generate_mlir(MatmulAccRuntimeNarrowedRows)

        store_lines = [line for line in mlir.splitlines() if "pto.tstore" in line]
        assert store_lines, f"expected a pto.tstore for the accumulator, got:\n{mlir}"
        for line in store_lines:
            assert re.search(r"!pto\.tile_buf<loc=acc,[^>]*compact=1>", line), (
                "a runtime-narrowed accumulator must be stored as compact, or TSTORE reads "
                f"L0C at the physical Rows pitch instead of ceil(validRow/16)*16;\ngot:\n{line}"
            )

        # The accumulator's own allocation must agree with the store's view, or
        # one L0C buffer would be declared at two different strides.
        alloc_lines = [line for line in mlir.splitlines() if "pto.alloc_tile" in line and "loc=acc" in line]
        assert alloc_lines, f"expected an Acc pto.alloc_tile, got:\n{mlir}"
        for line in alloc_lines:
            assert re.search(r"!pto\.tile_buf<loc=acc,[^>]*compact=1>", line), line

    def test_full_width_matmul_accumulator_stays_noncompact(self):
        """Without narrowing, the emitted accumulator keeps its historical form."""
        mlir = self._generate_mlir(MatmulAccFullRows)

        assert not re.search(r"!pto\.tile_buf<loc=acc,[^>]*compact=1>", mlir), (
            f"a fully valid accumulator must not be stamped compact:\n{mlir}"
        )

    def test_assembling_a_narrowed_accumulator_into_a_full_window_is_rejected(self):
        """Two Acc windows at different L0C strides cannot share a ``pto.subview``.

        Before the accumulator carried compact this compiled and silently copied
        at the wrong pitch. Rejecting it is the fix; the message has to name the
        user's construct and a remedy rather than ``pto.subview``'s invariant.
        """
        with pytest.raises(ValueError, match="L0C fractal stride") as excinfo:
            self._generate_mlir(AssembleNarrowedAccIntoFullWindow)

        assert "Drop the narrowing from the matmul operand" in str(excinfo.value), str(excinfo.value)

    def test_assembling_a_full_accumulator_still_compiles(self):
        """The remedy the diagnostic names works, and the ordinary case is untouched."""
        mlir = self._generate_mlir(AssembleFullAccIntoFullWindow)

        assert "pto.subview" in mlir, mlir
        assert not re.search(r"!pto\.tile_buf<loc=acc,[^>]*compact=1>", mlir), mlir


class TestMrgSortCodegen:
    """Tests for mrgsort format1 code generation with constant and variable block_len."""

    def _generate_mlir(self, program_cls, backend_type=BackendType.Ascend910, *, emit_tile_addr=True) -> str:
        """Run PassManager and PTOCodegen on the given program, return MLIR string."""
        backend.reset_for_testing()
        backend.set_backend_type(backend_type)

        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        optimized = pm.run_passes(program_cls)
        codegen_instance = codegen.PTOCodegen()
        funcs = list(optimized.functions.values())
        assert funcs, "Program has no functions"
        single = ir.Program([funcs[0]], funcs[0].name, optimized.span)
        return codegen_instance.generate(single, emit_tile_addr=emit_tile_addr)

    @staticmethod
    def _sort_rounds(dtype, width):
        # Eight initialized blocks can live in a larger physical tile. Keep
        # the count dynamic so codegen cannot replace it with capacity / 32.
        step = 32 * width
        cols = 256 * width

        @pl.program
        class Rounds:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[1, 320], dtype],
                idx: pl.Tensor[[1, 320], pl.UINT32],
                blocks: pl.Scalar[pl.INT32],
                out: pl.Out[pl.Tensor[[1, cols], dtype]],
            ) -> pl.Tensor[[1, cols], dtype]:
                values = pl.load(src, [0, 0], [1, 320])
                ids = pl.load(idx, [0, 0], [1, 320])
                a = pl.tile.sort32(values, ids, repeat_times=blocks)
                b = pl.tile.mrgsort(
                    a,
                    a,
                    a,
                    a,
                    lengths=(32, 32, 32, 32),
                    offsets=(0, step, 2 * step, 3 * step),
                    repeat_times=2,
                    out_cols=cols,
                )
                c = pl.tile.mrgsort(
                    b,
                    b,
                    b,
                    b,
                    lengths=(128, 128, 0, 0),
                    offsets=(0, 4 * step, 0, 0),
                    out_cols=cols,
                )
                return pl.store(c, [0, 0], out)

        return Rounds

    def test_sort32_mrgsort_direct_rounds(self):
        program = self._sort_rounds(pl.FP32, 2)
        mlir = self._generate_mlir(program, BackendType.Ascend950)
        assert 'pto.backend = "vpto"' in mlir.splitlines()[0]
        assert "pto.kernel, pto.kernel_kind = #pto.kernel_kind<vector>" in mlir
        assert "pto.vecscope" not in mlir and "pto.tmov" not in mlir and "pto.textract" not in mlir
        assert "pto.tsort32" not in mlir and "pto.tmrgsort" not in mlir
        # Three nonzero word offsets in A and one in B. Disabled channels
        # must not create more addresses. There is no copy between rounds.
        assert mlir.count("pto.addptr") == 4
        # For FP32 the four nonzero offsets are measured in words, not bytes.
        constants = dict(re.findall(r"(%\w+) = arith.constant (\d+) : index", mlir))
        offsets = re.findall(r"pto.addptr %\w+, (%\w+)", mlir)
        assert [int(constants[name]) for name in offsets] == [64, 128, 192, 256]
        assert re.findall(r"pto\.(barrier <PIPE_ALL>|vbitsort|vmrgsort4)", mlir) == [
            "barrier <PIPE_ALL>",
            "vbitsort",
            "barrier <PIPE_ALL>",
            "vmrgsort4",
            "barrier <PIPE_ALL>",
            "vmrgsort4",
            "barrier <PIPE_ALL>",
        ]
        assert "arith.index_cast" in mlir and "!pto.ptr<ui32, ub>, index" in mlir
        with pytest.raises((ValueError, RuntimeError), match="tile.sort32"):
            self._generate_mlir(program, BackendType.Ascend910)

    def test_direct_sort32_uses_aligned_extract_for_misaligned_subview(self):
        @pl.program
        class Misaligned:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[1, 64], pl.FP32],
                idx: pl.Tensor[[1, 32], pl.UINT32],
                out: pl.Out[pl.Tensor[[1, 64], pl.FP32]],
            ) -> pl.Tensor[[1, 64], pl.FP32]:
                row = pl.load(src, [0, 0], [1, 64])
                values = pl.tile.slice(row, [1, 32], [0, 2])
                ids = pl.load(idx, [0, 0], [1, 32])
                pairs = pl.tile.sort32(values, ids, repeat_times=1)
                return pl.store(pairs, [0, 0], out)

        # The slice starts eight bytes into the row. Legalization puts the
        # values in a fresh aligned tile before the pointer is taken.
        mlir = self._generate_mlir(Misaligned, BackendType.Ascend950)
        extract = re.search(r"pto\.textract .* outs\((%\w+) :", mlir)
        assert extract
        ptr = re.search(rf"(%\w+) = pto\.tile_buf_addr {extract[1]} :", mlir)
        assert ptr and re.search(rf"pto\.vbitsort %\w+, {ptr[1]},", mlir)

    @staticmethod
    def _compile_sort_llvm(tmp_path, mlir, level3):
        compiler = find_ptoas_binary()
        if compiler is None:
            pytest.skip("PTOAS is not available")
        source, output = tmp_path / "sort.pto", tmp_path / "sort.ll"
        source.write_text(mlir)
        result = subprocess.run(
            [
                compiler,
                str(source),
                "--pto-arch=a5",
                "--enable-insert-sync",
                "--emit-vpto-llvm-ir",
                "--pto-level=level3" if level3 else "--pto-level=level2",
                "-o",
                str(output),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        return output.read_text()

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize("auto_sync", [True, False])
    def test_direct_sort32_reg_scope_execution_bundle(self, tmp_path, auto_sync):
        @pl.program
        class Mixed:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[1, 64], pl.FP32],
                idx: pl.Tensor[[1, 64], pl.UINT32],
                out: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
            ) -> pl.Tensor[[1, 128], pl.FP32]:
                values = pl.load(src, [0, 0], [1, 64], target_memory=pl.MemorySpace.Vec)
                ids = pl.load(idx, [0, 0], [1, 64])
                flat = pl.reshape(values, [64])
                with pl.reg_scope(auto_sync=auto_sync):
                    r = pl.reg.load(flat, offset=0, lanes=64)
                    z = pl.reg.store(flat, offset=0, value=pl.reg.add(r, r))
                row = pl.reshape(z, [1, 64])
                pairs = pl.tile.sort32(row, ids, repeat_times=2)
                return pl.store(pairs, [0, 0], out)

        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)
        lowered = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(Mixed)
        generator = codegen.PTOCodegen()
        if not auto_sync:
            with pytest.raises((ValueError, RuntimeError), match="auto_sync=False"):
                generator.generate_bundle(lowered, diagnostic_only=False)
            return
        bundle = generator.generate_bundle(lowered, emit_source_loc=False, diagnostic_only=False)
        assert not bundle.helpers
        mlir = bundle.caller_source
        assert 'pto.backend = "vpto"' in mlir
        assert re.search(r"pto\.vecscope.*?\}.*?pto\.vbitsort", mlir, re.DOTALL)
        llvm = self._compile_sort_llvm(tmp_path, mlir, level3=True)
        assert "call void @llvm.hivm.VBS32.V300.f32" in llvm

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize(("dtype", "width", "suffix"), [(pl.FP32, 2, "f32"), (pl.FP16, 4, "f16")])
    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
    def test_sort32_mrgsort_direct_llvm(self, tmp_path, dtype, width, suffix, planner):
        program = self._sort_rounds(dtype, width)
        level3 = planner == passes.MemoryPlanner.PYPTO
        with passes.PassContext([], memory_planner=planner):
            mlir = self._generate_mlir(program, BackendType.Ascend950, emit_tile_addr=level3)
        llvm = self._compile_sort_llvm(tmp_path, mlir, level3)
        assert f"call void @llvm.hivm.VBS32.V300.{suffix}" in llvm
        # A merge writes its destination directly without a vector copy from scratch.
        assert "@llvm.hivm.vld" not in llvm and "@llvm.hivm.vst" not in llvm
        assert re.search(r"shl i64 %\w+, 56", llvm)  # runtime repeat field
        merges = [
            line for line in llvm.splitlines() if f"call void @llvm.hivm.VMRGSORT.{suffix}.V300" in line
        ]
        assert len(merges) == 2
        # Four equal runs repeated twice, followed by two runs repeated once.
        assert f"i64 {0x0020002000200020}, i64 {0xF02}" in merges[0]
        assert f"i64 {0x00800080}, i64 {0x301}" in merges[1]
        # Taking a UB address too early can end a source's lifetime before
        # PTOAS places the destination. Check actual live ranges after both
        # planners have run. LLVM represents UB byte offset zero as null.
        writes = re.findall(
            r"call void @llvm\.hivm\.(?:VBS32|VMRGSORT)[^(]*\("
            r"ptr addrspace\(6\) (?:null|inttoptr \(i64 (\d+))",
            llvm,
        )
        first, second, last = (int(address or 0) for address in writes)
        live_bytes = 256 * 8
        assert abs(first - second) >= live_bytes and abs(second - last) >= live_bytes
        # Reusing the first destination for the final output is legal only
        # after the previous instruction has finished reading the first run.
        steps = re.split(r"call void @llvm\.hivm\.(?:VBS32|VMRGSORT)\.", llvm)
        assert all("call void @llvm.hivm.BARRIER(" in step for step in steps)

    def test_mrgsort_dynamic_controls(self):
        @pl.program
        class Dynamic:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[1, 512], pl.FP32],
                groups: pl.Scalar[pl.INDEX],
                length: pl.Scalar[pl.INT32],
                offset: pl.Scalar[pl.INT32],
                out: pl.Out[pl.Tensor[[1, 512], pl.FP32]],
            ) -> pl.Tensor[[1, 512], pl.FP32]:
                a = pl.load(src, [0, 0], [1, 512])
                b = pl.tile.mrgsort(
                    a,
                    a,
                    a,
                    a,
                    lengths=(32, 32, 32, 32),
                    offsets=(0, 64, 128, 192),
                    out_cols=512,
                    repeat_times=groups,
                )
                c = pl.tile.mrgsort(
                    a,
                    b,
                    a,
                    a,
                    lengths=(8, length, 16, 0),
                    offsets=(0, offset, 32, 0),
                    out_cols=512,
                    exhausted=True,
                )
                return pl.store(c, [0, 0], out)

        mlir = self._generate_mlir(Dynamic, BackendType.Ascend950)
        assert "arith.constant 3840 : i64" in mlir  # four channels, runtime repeat
        assert "arith.constant 5889 : i64" in mlir  # three channels, stop on exhaustion
        assert "arith.shli" in mlir and "arith.ori" in mlir and "arith.minsi" in mlir
        assert mlir.count("pto.addptr") == 5
        with pytest.raises((ValueError, RuntimeError), match="tile.mrgsort_format2"):
            self._generate_mlir(Dynamic, BackendType.Ascend910)

    def test_mrgsort_format1_const_block_len(self):
        """mrgsort with constant block_len=64 should generate pto.tmrgsort with i32 operand."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                idx: pl.Tensor[[1, 256], pl.UINT32],
                src: pl.InOut[pl.Tensor[[1, 256], pl.FP32]],
            ) -> pl.Tensor[[1, 256], pl.FP32]:
                src_tile: pl.Tile[[1, 256], pl.FP32] = pl.load(src, [0, 0], [1, 256])
                idx_tile: pl.Tile[[1, 256], pl.UINT32] = pl.load(idx, [0, 0], [1, 256])
                sorted_tile: pl.Tile[[1, 512], pl.FP32] = pl.tile.sort32(src_tile, idx_tile)
                merged: pl.Tile[[1, 512], pl.FP32] = pl.tile.mrgsort(sorted_tile, block_len=64)
                vals: pl.Tile[[1, 256], pl.FP32] = pl.tile.gather_mask(
                    merged, mask_pattern=pl.tile.MaskPattern.P0101
                )
                return pl.store(vals, [0, 0], src)

        mlir = self._generate_mlir(Prog)
        tsort32_line = next(line for line in mlir.splitlines() if "pto.tsort32" in line)
        assert "%sort32_src_view" in tsort32_line and "%sort32_idx_view" in tsort32_line, tsort32_line
        assert "%sort32_dst_view" in tsort32_line, tsort32_line
        assert "v_row=?" not in tsort32_line and "v_col=?" not in tsort32_line, tsort32_line
        assert "pto.tmrgsort" in mlir, f"Expected pto.tmrgsort in codegen output:\n{mlir}"
        # Constant block_len should appear as an i32 constant
        tmrgsort_lines = [line for line in mlir.splitlines() if "pto.tmrgsort" in line]
        assert tmrgsort_lines, "No pto.tmrgsort line found"
        assert "i32" in tmrgsort_lines[0], f"block_len type annotation should be i32: {tmrgsort_lines[0]}"
        tgather_line = next(line for line in mlir.splitlines() if "pto.tgather" in line)
        assert '"row"' in tgather_line and tgather_line.index('"row"') < tgather_line.index("outs("), (
            f"mask-form pto.tgather must emit the PTOAS row axis before outs(...), got:\n{tgather_line}"
        )

    def test_mrgsort_format1_variable_block_len(self):
        """mrgsort with variable block_len (function parameter) should generate pto.tmrgsort."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                idx: pl.Tensor[[1, 256], pl.UINT32],
                src: pl.InOut[pl.Tensor[[1, 256], pl.FP32]],
                block_len: pl.Scalar[pl.INT32],
            ) -> pl.Tensor[[1, 256], pl.FP32]:
                src_tile: pl.Tile[[1, 256], pl.FP32] = pl.load(src, [0, 0], [1, 256])
                idx_tile: pl.Tile[[1, 256], pl.UINT32] = pl.load(idx, [0, 0], [1, 256])
                sorted_tile: pl.Tile[[1, 512], pl.FP32] = pl.tile.sort32(src_tile, idx_tile)
                merged: pl.Tile[[1, 512], pl.FP32] = pl.tile.mrgsort(sorted_tile, block_len=block_len)
                vals: pl.Tile[[1, 256], pl.FP32] = pl.tile.gather_mask(
                    merged, mask_pattern=pl.tile.MaskPattern.P0101
                )
                return pl.store(vals, [0, 0], src)

        mlir = self._generate_mlir(Prog)
        assert "pto.tmrgsort" in mlir, f"Expected pto.tmrgsort in codegen output:\n{mlir}"
        tmrgsort_lines = [line for line in mlir.splitlines() if "pto.tmrgsort" in line]
        assert tmrgsort_lines, "No pto.tmrgsort line found"
        assert "i32" in tmrgsort_lines[0], f"block_len type annotation should be i32: {tmrgsort_lines[0]}"

    @pytest.mark.parametrize(
        ("src_dtype", "output_cols"),
        [(pl.FP32, 128), (pl.FP16, 256)],
    )
    @pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
    def test_sort32_dynamic_valid_width_emits_level3_scratch(self, src_dtype, output_cols, backend_type):
        """A runtime valid width keeps logical output bounds and uses static TSORT capacity."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[1, 64], src_dtype],
                idx: pl.Tensor[[1, 64], pl.UINT32],
                out: pl.Out[pl.Tensor[[1, output_cols], src_dtype]],
                valid_cols: pl.Scalar[pl.INDEX],
            ) -> pl.Tensor[[1, output_cols], src_dtype]:
                src_tile = pl.load(src, [0, 0], [1, 64], valid_shape=[1, valid_cols])
                idx_tile = pl.load(idx, [0, 0], [1, 64], valid_shape=[1, valid_cols])
                sorted_tile = pl.tile.sort32(src_tile, idx_tile)
                return pl.store(sorted_tile, [0, 0], out)

        mlir = self._generate_mlir(Prog, backend_type)
        line = next(line for line in mlir.splitlines() if "pto.tsort32" in line)
        ins = line.split("ins(", 1)[1].split(":", 1)[0]
        assert ins.count(",") == 2, line
        assert "%sort32_tmp_view" in line and "%sort32_dst_view" in line, line
        outs = line.split("outs(", 1)[1]
        assert f"cols={output_cols}" in outs and f"v_col={output_cols}" in outs, line
        assert "v_col=?" not in outs, line
        tstore_line = next(line for line in mlir.splitlines() if "pto.tstore" in line)
        assert "%sorted_tile" in tstore_line and "%sort32_dst_view" not in tstore_line, tstore_line
        assert "arith.muli" in mlir, mlir

    @pytest.mark.parametrize(
        ("backend_type", "emit_tile_addr"),
        [(BackendType.Ascend950, True), (BackendType.Ascend910, False)],
    )
    def test_static_aligned_sort32_uses_static_views_without_tmp(self, backend_type, emit_tile_addr):
        """A5 level3 and the existing A2/A3 path expose static aligned widths."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[1, 64], pl.FP32],
                idx: pl.Tensor[[1, 64], pl.UINT32],
                out: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
            ) -> pl.Tensor[[1, 128], pl.FP32]:
                src_tile = pl.load(src, [0, 0], [1, 64])
                idx_tile = pl.load(idx, [0, 0], [1, 64])
                sorted_tile = pl.tile.sort32(src_tile, idx_tile)
                return pl.store(sorted_tile, [0, 0], out)

        mlir = self._generate_mlir(Prog, backend_type, emit_tile_addr=emit_tile_addr)
        line = next(line for line in mlir.splitlines() if "pto.tsort32" in line)
        assert "%sort32_src_view" in line and "%sort32_idx_view" in line, line
        assert "%sort32_dst_view" in line, line
        assert "sort32_tmp" not in line, line
        assert "v_row=?" not in line and "v_col=?" not in line, line


class TestConstDtypeCodegen:
    """Regression tests for const dtype emission (Issue #934).

    Previously, codegen hardcoded 'f32' for all float consts and 'index' for
    all int consts. These tests verify the actual dtype is emitted.
    """

    def _generate_mlir(self, program_cls) -> str:
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        optimized = pm.run_passes(program_cls)
        codegen_instance = codegen.PTOCodegen()
        funcs = list(optimized.functions.values())
        assert funcs
        single = ir.Program([funcs[0]], funcs[0].name, optimized.span)
        return codegen_instance.generate(single)

    def test_full_bf16_const_emits_bf16(self):
        """tile.full with a bf16 fill value must emit bf16, not f32 (Issue #934)."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a: pl.Out[pl.Tensor[[16, 16], pl.BF16]],
            ) -> pl.Tensor[[16, 16], pl.BF16]:
                t = pl.tile.full([16, 16], dtype=pl.BF16, value=1.0)
                return pl.store(t, [0, 0], a)

        mlir = self._generate_mlir(Prog)
        assert "bf16" in mlir, f"Expected bf16 in MLIR output:\n{mlir}"
        assert "1.00000000000000000e+00 : bf16" in mlir, f"Expected bf16 float constant in MLIR:\n{mlir}"
        # Ensure no f32 constant was emitted for the fill value
        assert "1.00000000000000000e+00 : f32" not in mlir, f"f32 constant leaked into MLIR:\n{mlir}"

    def test_full_f16_const_emits_f16(self):
        """tile.full with an f16 fill value must emit f16, not f32 (Issue #934)."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
            ) -> pl.Tensor[[16, 16], pl.FP16]:
                t = pl.tile.full([16, 16], dtype=pl.FP16, value=0.0)
                return pl.store(t, [0, 0], a)

        mlir = self._generate_mlir(Prog)
        assert "f16" in mlir, f"Expected f16 in MLIR output:\n{mlir}"
        assert "0.00000000000000000e+00 : f16" in mlir, f"Expected f16 float constant in MLIR:\n{mlir}"
        assert "0.00000000000000000e+00 : f32" not in mlir, f"f32 constant leaked into MLIR:\n{mlir}"


class TestLevel3StaticViewCodegen:
    """Codegen static-view bridges for operations with explicit scratch operands."""

    def _generate_mlir(self, program_cls, backend_type=BackendType.Ascend910, *, emit_tile_addr=True) -> str:
        backend.reset_for_testing()
        backend.set_backend_type(backend_type)
        planner = passes.MemoryPlanner.PYPTO if emit_tile_addr else passes.MemoryPlanner.PTOAS
        with passes.PassContext([], memory_planner=planner):
            pm = PassManager.get_strategy(OptimizationStrategy.Default)
            optimized = pm.run_passes(program_cls)
        codegen_instance = codegen.PTOCodegen()
        funcs = list(optimized.functions.values())
        assert funcs
        single = ir.Program([funcs[0]], funcs[0].name, optimized.span)
        return codegen_instance.generate(single, emit_tile_addr=emit_tile_addr)

    def test_tci_emits_static_view_for_explicit_tmp(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                out: pl.Out[pl.Tensor[[1, 32], pl.INT32]],
            ) -> pl.Tensor[[1, 32], pl.INT32]:
                tmp: pl.Tile[[1, 192], pl.FP32, pl.Mem.Vec] = pl.tile.create(
                    [1, 192], dtype=pl.FP32, target_memory=pl.Mem.Vec
                )
                seq: pl.Tile[[1, 32], pl.INT32, pl.Mem.Vec] = pl.tile.ci(0, [1, 32], dtype=pl.INT32, tmp=tmp)
                return pl.store(seq, [0, 0], out)

        mlir = self._generate_mlir(Prog)
        tci_line = next(line for line in mlir.splitlines() if "pto.tci" in line)
        assert "%ci_tmp_view" in tci_line and "%ci_dst_view" in tci_line, tci_line
        assert "v_row=?" not in tci_line and "v_col=?" not in tci_line, tci_line

    @pytest.mark.parametrize("saturation_mode", ["on", "off"])
    def test_tcvt_saturation_selects_form_and_emits_satmode(self, saturation_mode):
        """satmode reaches PTOAS, and ON drops the non-saturating helper's scratch.

        A2/A3 FP16->INT8 is exactly the pair whose OFF lowering needs a scratch
        tile: requesting ON selects the native conversion, so the emitted tcvt
        takes one operand and no `tcvt_tmp_view` bridge is generated.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[8, 256], pl.FP16],
                out: pl.Out[pl.Tensor[[8, 256], pl.INT8]],
            ) -> pl.Tensor[[8, 256], pl.INT8]:
                tile_in = pl.load(src, [0, 0], [8, 256])
                result = pl.cast(tile_in, pl.INT8, mode="trunc", saturation_mode=saturation_mode)
                return pl.store(result, [0, 0], out)

        mlir = self._generate_mlir(Prog)
        tcvt_line = next(line for line in mlir.splitlines() if "pto.tcvt" in line)
        assert f"satmode = #pto<saturation_mode {saturation_mode.upper()}>" in tcvt_line, tcvt_line
        assert "rmode = #pto<round_mode TRUNC>" in tcvt_line, tcvt_line
        assert ("tcvt_tmp_view" in tcvt_line) == (saturation_mode == "off"), tcvt_line

    def test_tcvt_without_an_explicit_mode_still_states_the_default(self):
        """An omitted kwarg is the default, and the instruction says so rather than implying it.

        The IR leaves the default implicit; codegen reads it through, so a reader
        of the emitted MLIR never has to know what the assembler would have picked.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[8, 256], pl.FP16],
                out: pl.Out[pl.Tensor[[8, 256], pl.INT8]],
            ) -> pl.Tensor[[8, 256], pl.INT8]:
                tile_in = pl.load(src, [0, 0], [8, 256])
                result = pl.cast(tile_in, pl.INT8, mode="trunc")
                return pl.store(result, [0, 0], out)

        mlir = self._generate_mlir(Prog)
        tcvt_line = next(line for line in mlir.splitlines() if "pto.tcvt" in line)
        assert "satmode = #pto<saturation_mode ON>" in tcvt_line, tcvt_line
        assert "tcvt_tmp_view" not in tcvt_line, tcvt_line

    def test_tcvt_to_a_float_destination_emits_satmode_off(self):
        """A float destination keeps the target's IEEE overflow, stamped explicitly.

        docs/en/user/precision/00-workflow.md asserts INT32 -> FP16 is bit-identical
        to torch, which means 65520 must overflow to inf rather than clamp to 65504.
        Emitting satmode ON here broke exactly that block on the a2a3 simulator.

        OFF is *written out* rather than left to the assembler: PTOAS v0.63 flipped
        its own default for an omitted `satmode` from OFF to ON, which would have
        silently turned this cast into a clamping one. The assembled C++ for an
        explicit OFF under v0.63 is byte-identical to the omitted form under v0.61.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[8, 256], pl.INT32],
                out: pl.Out[pl.Tensor[[8, 256], pl.FP16]],
            ) -> pl.Tensor[[8, 256], pl.FP16]:
                tile_in = pl.load(src, [0, 0], [8, 256])
                result = pl.cast(tile_in, pl.FP16)
                return pl.store(result, [0, 0], out)

        mlir = self._generate_mlir(Prog)
        tcvt_line = next(line for line in mlir.splitlines() if "pto.tcvt" in line)
        assert "satmode = #pto<saturation_mode OFF>" in tcvt_line, tcvt_line

    def test_tcvt_float_destination_explicit_off_matches_the_default(self):
        """Asking for the float destination's own behaviour emits the same attribute.

        The resolution to OFF happens at the emission boundary, not in the IR
        default, so an explicit ``"off"`` here is still a recorded deviation --
        ``CastFoldableToFixpipeMat`` needs to keep seeing it. What it must not do is
        emit a *different* ``satmode`` from the defaulted form above.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[8, 256], pl.INT32],
                out: pl.Out[pl.Tensor[[8, 256], pl.FP16]],
            ) -> pl.Tensor[[8, 256], pl.FP16]:
                tile_in = pl.load(src, [0, 0], [8, 256])
                result = pl.cast(tile_in, pl.FP16, saturation_mode="off")
                return pl.store(result, [0, 0], out)

        mlir = self._generate_mlir(Prog)
        tcvt_line = next(line for line in mlir.splitlines() if "pto.tcvt" in line)
        assert "satmode = #pto<saturation_mode OFF>" in tcvt_line, tcvt_line

    def test_tcvt_saturation_preserves_explicit_scratch(self):
        """Only compiler-generated scratch is dropped; the explicit-tmp form still emits both."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[8, 256], pl.FP16],
                out: pl.Out[pl.Tensor[[8, 256], pl.INT8]],
            ) -> pl.Tensor[[8, 256], pl.INT8]:
                tile_in = pl.load(src, [0, 0], [8, 256])
                tmp: pl.Tile[[1, 256], pl.INT8, pl.Mem.Vec] = pl.tile.create(
                    [1, 256], dtype=pl.INT8, target_memory=pl.Mem.Vec
                )
                result: pl.Tile[[8, 256], pl.INT8, pl.Mem.Vec] = pl.tile.cast(
                    tile_in, pl.INT8, mode="trunc", tmp=tmp, saturation_mode="on"
                )
                return pl.store(result, [0, 0], out)

        mlir = self._generate_mlir(Prog)
        tcvt_line = next(line for line in mlir.splitlines() if "pto.tcvt" in line)
        assert "satmode = #pto<saturation_mode ON>" in tcvt_line, tcvt_line
        assert "tcvt_tmp_view" in tcvt_line, tcvt_line

    def test_tcvt_emits_static_view_for_explicit_tmp(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.INT16]],
            ) -> pl.Tensor[[16, 16], pl.INT16]:
                tile_in: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.load(
                    src, [0, 0], [16, 16], target_memory=pl.Mem.Vec
                )
                result: pl.Tile[[16, 16], pl.INT16, pl.Mem.Vec] = pl.tile.cast(
                    tile_in, target_type=pl.INT16, mode="round", saturation_mode="off"
                )
                return pl.store(result, [0, 0], out)

        mlir = self._generate_mlir(Prog)
        tcvt_line = next(line for line in mlir.splitlines() if "pto.tcvt" in line)
        assert "%tcvt_tmp_view" in tcvt_line and "%tcvt_dst_view" in tcvt_line, tcvt_line
        assert "v_row=?" not in tcvt_line and "v_col=?" not in tcvt_line, tcvt_line

    @pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
    @pytest.mark.parametrize("emit_tile_addr", [True, False], ids=["level3", "level2"])
    def test_tcolsum_binary_emits_static_view_for_tmp(self, backend_type, emit_tile_addr):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                input: pl.Tensor[[16, 16], pl.FP32],
                output: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
            ) -> pl.Tensor[[1, 16], pl.FP32]:
                tile_in: pl.Tile[[16, 16], pl.FP32] = pl.load(input, [0, 0], [16, 16])
                tmp_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.create(
                    [16, 16], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                result: pl.Tile[[1, 16], pl.FP32] = pl.tile.col_sum(tile_in, tmp_tile)
                return pl.store(result, [0, 0], output)

        mlir = self._generate_mlir(Prog, backend_type, emit_tile_addr=emit_tile_addr)
        # Issue #3584: A5 passed dynamic alloc_tile types to the binary verifier before PlanMemory.
        tcolsum_line = next(line for line in mlir.splitlines() if "pto.tcolsum" in line)
        assert "%colsum_src_view" in tcolsum_line, tcolsum_line
        assert "%colsum_tmp_view" in tcolsum_line and "%colsum_dst_view" in tcolsum_line, tcolsum_line
        assert "isBinary = true" in tcolsum_line, tcolsum_line
        assert "v_row=?" not in tcolsum_line and "v_col=?" not in tcolsum_line, tcolsum_line


class TestColReductionCodegen:
    """Tests for column-wise reduction operations codegen (Issue #881)."""

    def _generate_mlir(self, program_cls, backend_type=BackendType.Ascend910) -> str:
        backend.reset_for_testing()
        backend.set_backend_type(backend_type)
        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        optimized = pm.run_passes(program_cls)
        codegen_instance = codegen.PTOCodegen()
        funcs = list(optimized.functions.values())
        assert funcs
        single = ir.Program([funcs[0]], funcs[0].name, optimized.span)
        return codegen_instance.generate(single)

    @pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
    def test_col_sum_codegen(self, backend_type):
        """tile.col_sum without tmp_tile emits pto.tcolsum with no isBinary attribute."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                input: pl.Tensor[[16, 16], pl.FP32],
                output: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
                cols: pl.Scalar[pl.INDEX],
            ) -> pl.Tensor[[1, 16], pl.FP32]:
                tile_in = pl.load(input, [0, 0], [16, 16], valid_shape=[16, cols])
                result: pl.Tile[[1, 16], pl.FP32] = pl.tile.col_sum(tile_in)
                return pl.store(result, [0, 0], output)

        mlir = self._generate_mlir(Prog, backend_type)
        # The sequential form has no binary scratch operand and accepts runtime validity.
        tcolsum_line = next(line for line in mlir.splitlines() if "pto.tcolsum" in line)
        assert "isBinary" not in tcolsum_line, tcolsum_line
        assert "v_col=?" in tcolsum_line, tcolsum_line

    @pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
    @pytest.mark.parametrize("is_binary", [False, True])
    def test_tensor_col_sum_strategy_codegen(self, backend_type, is_binary):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                input: pl.Tensor[[63, 32], pl.FP32],
                output: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
            ) -> pl.Tensor[[1, 32], pl.FP32]:
                result = pl.col_sum(input, is_binary=is_binary)
                output[0:1, 0:32] = result
                return output

        mlir = self._generate_mlir(Prog, backend_type)
        tcolsum_line = next(line for line in mlir.splitlines() if "pto.tcolsum" in line)
        if is_binary:
            # Tensor lowering synthesizes scratch, which also needs the static views from #3584.
            assert "isBinary = true" in tcolsum_line, tcolsum_line
            assert "%colsum_src_view" in tcolsum_line, tcolsum_line
            assert "%colsum_tmp_view" in tcolsum_line and "%colsum_dst_view" in tcolsum_line, tcolsum_line
            assert "v_row=?" not in tcolsum_line and "v_col=?" not in tcolsum_line, tcolsum_line
        else:
            assert "isBinary" not in tcolsum_line, tcolsum_line

    @pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
    def test_col_sum_codegen_binary(self, backend_type):
        """tile.col_sum with tmp_tile emits isBinary = true."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                input: pl.Tensor[[16, 16], pl.FP32],
                output: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
            ) -> pl.Tensor[[1, 16], pl.FP32]:
                tile_in: pl.Tile[[16, 16], pl.FP32] = pl.load(input, [0, 0], [16, 16])
                tmp_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.create(
                    [16, 16], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                result: pl.Tile[[1, 16], pl.FP32] = pl.tile.col_sum(tile_in, tmp_tile)
                return pl.store(result, [0, 0], output)

        mlir = self._generate_mlir(Prog, backend_type)
        assert "pto.tcolsum" in mlir, f"Expected pto.tcolsum in codegen output:\n{mlir}"
        assert "isBinary = true" in mlir, f"Expected isBinary = true in codegen output:\n{mlir}"

    def test_a5_binary_col_sum_rejects_dynamic_valid_shape(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                input: pl.Tensor[[16, 16], pl.FP32],
                output: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
                cols: pl.Scalar[pl.INDEX],
            ) -> pl.Tensor[[1, 16], pl.FP32]:
                tile_in = pl.load(input, [0, 0], [16, 16], valid_shape=[16, cols])
                tmp_tile = pl.tile.create([16, 16], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                result = pl.tile.col_sum(tile_in, tmp_tile)
                return pl.store(result, [0, 0], output)

        # Issue #3584: runtime validity cannot satisfy the binary verifier on A5 either.
        with pytest.raises(ValueError, match="requires compile-time static valid_shape") as exc_info:
            self._generate_mlir(Prog, BackendType.Ascend950)
        assert "A2/A3" not in str(exc_info.value)

    def test_col_max_codegen(self):
        """tile.col_max emits pto.tcolmax."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                input: pl.Tensor[[16, 16], pl.FP32],
                output: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
            ) -> pl.Tensor[[1, 16], pl.FP32]:
                tile_in: pl.Tile[[16, 16], pl.FP32] = pl.load(input, [0, 0], [16, 16])
                result: pl.Tile[[1, 16], pl.FP32] = pl.tile.col_max(tile_in)
                return pl.store(result, [0, 0], output)

        mlir = self._generate_mlir(Prog)
        assert "pto.tcolmax" in mlir, f"Expected pto.tcolmax in codegen output:\n{mlir}"

    def test_col_min_codegen(self):
        """tile.col_min emits pto.tcolmin."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                input: pl.Tensor[[16, 16], pl.FP32],
                output: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
            ) -> pl.Tensor[[1, 16], pl.FP32]:
                tile_in: pl.Tile[[16, 16], pl.FP32] = pl.load(input, [0, 0], [16, 16])
                result: pl.Tile[[1, 16], pl.FP32] = pl.tile.col_min(tile_in)
                return pl.store(result, [0, 0], output)

        mlir = self._generate_mlir(Prog)
        assert "pto.tcolmin" in mlir, f"Expected pto.tcolmin in codegen output:\n{mlir}"


class TestTileExtractCodegen:
    """Tests for tile.extract PTO code generation (pto.textract)."""

    def _generate_mlir(self, program_cls) -> str:
        """Run PassManager and PTOCodegen on the given program, return MLIR string."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        optimized = pm.run_passes(program_cls)
        codegen_instance = codegen.PTOCodegen()
        funcs = list(optimized.functions.values())
        assert funcs, "Program has no functions"
        # ExpandMixedKernel may wrap the kernel in a Group function plus AIC/AIV
        # variants. PTOCodegen rejects Group; pick the first InCore-variant func.
        target = next((f for f in funcs if ir.is_incore_type(f.func_type)), funcs[0])
        single = ir.Program([target], target.name, optimized.span)
        return codegen_instance.generate(single)

    def test_scalar_quantized_acc_window(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[32, 64], pl.INT8],
                y: pl.Tensor[[64, 64], pl.INT8],
                weight: pl.Tensor[[32, 16], pl.FP16],
                dst: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                x_mat = pl.load(x, [0, 0], [32, 64], target_memory=pl.MemorySpace.Mat)
                y_mat = pl.load(y, [0, 0], [64, 64], target_memory=pl.MemorySpace.Mat)
                acc = pl.matmul(
                    pl.move(x_mat, target_memory=pl.MemorySpace.Left),
                    pl.move(y_mat, target_memory=pl.MemorySpace.Right),
                )
                factor: pl.Scalar[pl.FP32] = pl.const(0.5, pl.FP32)
                window = pl.tile.extract(
                    acc,
                    16,
                    32,
                    [16, 32],
                    target_memory=pl.MemorySpace.Mat,
                    dtype=pl.FP16,
                    pre_quant=factor,
                    pre_relu=True,
                )
                w = pl.load(weight, [0, 0], [32, 16], target_memory=pl.MemorySpace.Mat)
                out = pl.matmul(
                    pl.move(window, target_memory=pl.MemorySpace.Left),
                    pl.move(w, target_memory=pl.MemorySpace.Right),
                )
                return pl.store(out, [0, 0], dst)

        folded = passes.simplify()(Prog)
        printed = ir.python_print(folded)
        assert "pl._dump.call(" in printed
        ir.assert_structural_equal(folded, pl.parse_program(printed))
        source = self._generate_mlir(folded)
        scale = re.search(r"(%[\w]+) = arith.constant 1056964608 : i64", source)
        assert scale is not None
        extract = next(
            line for line in source.splitlines() if "pto.textract ins(" in line and "loc=acc" in line
        )
        assert f", {scale[1]} : " in extract
        assert ", index, index, i64) outs(" in extract
        assert "loc=mat, dtype=f16" in extract
        assert "reluPreMode = #pto<relu_pre_mode normal_relu>" in extract

    def test_tile_extract_acc_to_mat_emits_pto_textract(self):
        """tile.extract from an Acc-source tile to Mat lowers to pto.textract."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[32, 128], pl.BF16],
                y: pl.Tensor[[128, 32], pl.BF16],
                dst: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                x_mat = pl.load(x, [0, 0], [32, 128], target_memory=pl.MemorySpace.Mat)
                y_mat = pl.load(y, [0, 0], [128, 32], target_memory=pl.MemorySpace.Mat)
                x_left = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                y_right = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                acc: pl.Tile[[32, 32], pl.FP32] = pl.matmul(x_left, y_right)
                sub: pl.Tile[[16, 16], pl.FP32] = pl.tile.extract(
                    acc, 0, 0, shape=[16, 16], target_memory=pl.MemorySpace.Mat
                )
                vec = pl.move(sub, target_memory=pl.MemorySpace.Vec)
                return pl.store(vec, [0, 0], dst)

        mlir = self._generate_mlir(Prog)
        assert "pto.textract" in mlir, f"Expected pto.textract in:\n{mlir}"

        textract_lines = [line.strip() for line in mlir.splitlines() if "pto.textract" in line]
        assert textract_lines, "no pto.textract line emitted"
        line = textract_lines[0]
        assert "ins(" in line and "outs(" in line, f"DPS form expected, got: {line}"
        ins_clause = line.split("ins(", 1)[1].split(")", 1)[0]
        operand_count = ins_clause.split(":", 1)[0].count(",") + 1
        assert operand_count == 3, (
            f"pto.textract should have 3 ins operands (src, row, col), got {operand_count}: {line}"
        )


class TestTileMoveAccAddressInvariant:
    """Regressions for #1310/#1352: lowering must not leave Acc→Acc moves.

    When AutoTileMatmulL0 rewrites matmul_acc into an inner K-loop, the fresh
    IterArg Vars carry different MemRef bases than the outer loop's accumulator.
    The semantic-alias and MemoryReuse pipeline must keep the accumulator chain
    on one buffer without leaving a redundant tile.move. Baked-address codegen
    rejects any same-address move instead of masking an upstream mismatch.
    """

    def _generate_mlir(self, program_cls) -> str:
        """Generate MLIR for all InCore functions, joined by blank lines.

        Programs that lower to split AIC/AIV kernels (e.g. ``split=UP_DOWN``)
        produce multiple InCore functions; the bad acc→acc ``pto.tmov`` may
        appear on the AIC side only.  Codegen each InCore function and
        concatenate their MLIR so regression assertions cover every variant.
        """
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        optimized = pm.run_passes(program_cls)
        codegen_instance = codegen.PTOCodegen()
        funcs = list(optimized.functions.values())
        assert funcs, "Program has no functions"
        incore = [f for f in funcs if ir.is_incore_type(f.func_type)]
        targets = incore if incore else [funcs[0]]
        return "\n\n".join(
            codegen_instance.generate(ir.Program([f], f.name, optimized.span)) for f in targets
        )

    @staticmethod
    def _has_acc_to_acc_tmov(mlir: str) -> bool:
        """Check if MLIR contains pto.tmov where both ins and outs are loc=acc."""
        for line in mlir.splitlines():
            stripped = line.strip()
            if "pto.tmov" not in stripped:
                continue
            ins_part = stripped.split("ins(", 1)
            outs_part = stripped.split("outs(", 1)
            if len(ins_part) < 2 or len(outs_part) < 2:
                continue
            ins_clause = ins_part[1].split(")", 1)[0]
            outs_clause = outs_part[1].split(")", 1)[0]
            if "loc=acc" in ins_clause and "loc=acc" in outs_clause:
                return True
        return False

    def test_matmul_acc_in_outer_loop_no_acc_to_acc_tmov(self):
        """matmul_acc inside an outer accumulation loop must not produce pto.tmov acc→acc.

        K=512 exceeds L0 capacity (256 for BF16), so AutoTileMatmulL0 rewrites
        each matmul into an inner K-loop with fresh IterArg Vars. MemoryReuse's
        semantic-alias handling must align the inner yield with the outer
        iter-arg so no redundant same-address tile.move reaches codegen.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 1024], pl.BF16],
                w: pl.Tensor[[1024, 64], pl.BF16],
                dst: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ) -> pl.Tensor[[16, 64], pl.FP32]:
                # First block: K=512, triggers AutoTileMatmulL0 (K > 256)
                x0 = pl.load(x, [0, 0], [16, 512], target_memory=pl.MemorySpace.Mat)
                w0 = pl.load(w, [0, 0], [512, 64], target_memory=pl.MemorySpace.Mat)
                x0_left = pl.move(x0, target_memory=pl.MemorySpace.Left)
                w0_right = pl.move(w0, target_memory=pl.MemorySpace.Right)
                acc: pl.Tile[[16, 64], pl.FP32] = pl.matmul(x0_left, w0_right)
                # Second block: matmul_acc accumulating into the same Acc tile
                x1 = pl.load(x, [0, 512], [16, 512], target_memory=pl.MemorySpace.Mat)
                w1 = pl.load(w, [512, 0], [512, 64], target_memory=pl.MemorySpace.Mat)
                x1_left = pl.move(x1, target_memory=pl.MemorySpace.Left)
                w1_right = pl.move(w1, target_memory=pl.MemorySpace.Right)
                acc2: pl.Tile[[16, 64], pl.FP32] = pl.matmul_acc(acc, x1_left, w1_right)
                vec = pl.move(acc2, target_memory=pl.MemorySpace.Vec)
                return pl.store(vec, [0, 0], dst)

        mlir = self._generate_mlir(Prog)
        assert not self._has_acc_to_acc_tmov(mlir), (
            f"Generated MLIR contains invalid pto.tmov acc→acc (regression #1310):\n{mlir}"
        )

    def test_pipeline_matmul_acc_no_acc_to_acc_tmov(self):
        """Dual-accumulator pl.pipeline(stage=2) matmul_acc must not produce
        pto.tmov acc→acc (#1352).

        Reproduces the Qwen3-32B gate_up_silu shape that triggered the bug: two
        independent accumulators (gate, up) built with prolog-then-pipeline
        matmul_acc under a CORE_GROUP scope with explicit UP_DOWN regions.

        Why this shape triggers it:
        - Mat-resident inputs + K_CHUNK=128/N=256 make AutoTileMatmulL0 insert an
          inner K-loop (K_L0=64) with a fresh ``_l0_c`` accumulator IterArg.
        - pl.pipeline(stage=2) replicates the loop body, nesting that IterArg.
        - Explicit UP_DOWN shard boundaries create the AIC/AIV split, so MemoryReuse runs on the AIC
          function where gate is consumed before up, so up *reuses* gate's freed
          Acc buffer.

        The bug (before the Path 2 fix): MemoryReuse's greedy pass retyped up's
        producer/init AssignStmt vars onto gate's buffer but left up's
        loop-carried iter_arg/return_var on its own buffer, splitting the chain.
        YieldFixupMutator (bottom-up) then bridged the two Acc buffers with
        ``tile.move`` ops that lowered to acc→acc ``pto.tmov`` — which ptoas
        rejects on Ascend 910.

        The fix (AlignLoopCarriesToInitMutator) re-aligns loop-carried MemRefs to
        their reused init top-down, so the whole up chain lands on the single
        reused Acc buffer and no acc→acc move is ever inserted.  This test
        asserts the generated MLIR (across all split InCore functions) carries no
        acc→acc ``pto.tmov``; it fails without the fix.
        """
        BATCH, K_CHUNK, N, NUM_CHUNKS = 16, 128, 256, 4

        @pl.program
        class PipelineGateUpProg:
            @pl.function(type=pl.FunctionType.Orchestration)
            def orchestrator(
                self,
                x: pl.Tensor[[BATCH, K_CHUNK * NUM_CHUNKS], pl.BF16],
                wg: pl.Tensor[[K_CHUNK * NUM_CHUNKS, N], pl.BF16],
                wu: pl.Tensor[[K_CHUNK * NUM_CHUNKS, N], pl.BF16],
                out: pl.Out[pl.Tensor[[BATCH, N], pl.BF16]],
            ) -> pl.Tensor[[BATCH, N], pl.BF16]:
                out_tile = pl.create_tensor([BATCH, N], dtype=pl.BF16)
                with pl.at(
                    level=pl.Level.CORE_GROUP,
                    name_hint="gate_up_pipeline_acc",
                ):
                    x0 = pl.slice(x, [BATCH, K_CHUNK], [0, 0])
                    x1 = pl.slice(x, [BATCH, K_CHUNK], [0, K_CHUNK])
                    wg0 = pl.slice(wg, [K_CHUNK, N], [0, 0])
                    wg1 = pl.slice(wg, [K_CHUNK, N], [K_CHUNK, 0])
                    wu0 = pl.slice(wu, [K_CHUNK, N], [0, 0])
                    wu1 = pl.slice(wu, [K_CHUNK, N], [K_CHUNK, 0])
                    gate_acc = pl.matmul(x0, wg0, out_dtype=pl.FP32)
                    gate_acc = pl.matmul_acc(gate_acc, x1, wg1)
                    for kb in pl.pipeline(2, NUM_CHUNKS, stage=2):
                        k0 = kb * K_CHUNK
                        gate_acc = pl.matmul_acc(
                            gate_acc,
                            pl.slice(x, [BATCH, K_CHUNK], [0, k0]),
                            pl.slice(wg, [K_CHUNK, N], [k0, 0]),
                        )
                    # Consume gate (to Vec) before the up pipeline so up reuses
                    # gate's freed Acc buffer — the condition that exposed #1352.
                    for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                        gate_half = pl.aiv_shard(gate_acc)
                        gate_fp32 = pl.add(gate_half, 0.0)
                    up_acc = pl.matmul(x0, wu0, out_dtype=pl.FP32)
                    up_acc = pl.matmul_acc(up_acc, x1, wu1)
                    for kb in pl.pipeline(2, NUM_CHUNKS, stage=2):
                        k0 = kb * K_CHUNK
                        up_acc = pl.matmul_acc(
                            up_acc,
                            pl.slice(x, [BATCH, K_CHUNK], [0, k0]),
                            pl.slice(wu, [K_CHUNK, N], [k0, 0]),
                        )
                    for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                        up_half = pl.aiv_shard(up_acc)
                        combined = pl.mul(gate_fp32, up_half)
                        out_tile = pl.assemble(out_tile, pl.cast(combined, pl.BF16), [lane * (BATCH // 2), 0])
                out = pl.assemble(out, out_tile, [0, 0])
                return out

        # Guard: assert explicit UP_DOWN regions produced split InCore kernels.
        # The acc→acc regression only exists on the AIC side after the AIC/AIV
        # split, so without this guard a split-lowering regression would make
        # the test pass vacuously and stop covering #1352.
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(PipelineGateUpProg)
        incore = [f for f in optimized.functions.values() if ir.is_incore_type(f.func_type)]
        assert len(incore) >= 2, (
            f"Expected explicit UP_DOWN regions to produce split InCore variants for #1352, "
            f"got {len(incore)} InCore function(s)"
        )

        mlir = self._generate_mlir(PipelineGateUpProg)
        assert not self._has_acc_to_acc_tmov(mlir), (
            f"Generated MLIR contains invalid pto.tmov acc→acc (regression #1352):\n{mlir}"
        )


class TestCastAddressValidation:
    """Explicit MemRefs must not bypass cast source/destination separation."""

    @pytest.mark.parametrize(
        ("source_dtype", "result_dtype"),
        [(DataType.FP32, DataType.BF16), (DataType.BF16, DataType.FP32), (DataType.FP32, DataType.INT32)],
    )
    @pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
    @pytest.mark.parametrize("dst_offset", [0, 32, 33792])
    @pytest.mark.parametrize("shared_base", [False, True])
    @pytest.mark.parametrize("symbolic", [False, True])
    def test_cast_physical_ranges(
        self, backend_type, dst_offset, shared_base, symbolic, source_dtype, result_dtype
    ):
        span = ir.Span.unknown()
        shape = [16, 528]
        source_size = 16 * 528 * source_dtype.get_byte()
        result_size = 16 * 528 * result_dtype.get_byte()
        source_base = ir.Var("source_base", ir.PtrType(), span)
        result_base = source_base if shared_base else ir.Var("result_base", ir.PtrType(), span)
        address = ir.Var("address", ir.ScalarType(DataType.INT64), span)
        source_offset = address if symbolic else ir.ConstInt(0, DataType.INT64, span)
        result_offset = ir.ConstInt(dst_offset, DataType.INT64, span)
        if symbolic:
            result_offset = ir.Add(address, result_offset, DataType.INT64, span)
        source_type = ir.TileType(
            shape,
            source_dtype,
            ir.MemRef(source_base, source_offset, source_size, span),
            None,
            ir.MemorySpace.Vec,
        )
        result_type = ir.TileType(
            shape,
            result_dtype,
            ir.MemRef(result_base, result_offset, result_size, span),
            None,
            ir.MemorySpace.Vec,
        )
        x = ir.Var("x", ir.TensorType(shape, source_dtype), span)
        y = ir.Var("y", ir.TensorType(shape, result_dtype), span)
        source = ir.Var("source", source_type, span)
        result = ir.Var("result", result_type, span)
        output = ir.Var("output", y.type, span)
        offsets = ir.MakeTuple([ir.ConstInt(0, DataType.INDEX, span)] * 2, span)
        sizes = ir.MakeTuple([ir.ConstInt(n, DataType.INDEX, span) for n in shape], span)
        load = ir.Call(ir.get_op("tile.load"), [x, offsets, sizes], {}, source_type, span)
        cast = ir.Call(
            ir.get_op("tile.cast"), [source], {"target_type": result_dtype, "mode": 1}, result_type, span
        )
        store = ir.Call(ir.get_op("tile.store"), [result, offsets, y], y.type, span)
        body = ir.SeqStmts(
            [
                ir.AssignStmt(source, load, span),
                ir.AssignStmt(result, cast, span),
                ir.AssignStmt(output, store, span),
                ir.ReturnStmt([output], span),
            ],
            span,
        )
        function = ir.Function(
            "cast_ranges",
            [(x, ir.ParamDirection.In), (y, ir.ParamDirection.Out), (address, ir.ParamDirection.In)],
            [y.type],
            body,
            span,
            ir.FunctionType.InCore,
        )
        program = ir.Program([function], "cast_ranges", span)
        backend.set_backend_type(backend_type)
        requires_disjoint = result_dtype.get_bit() > source_dtype.get_bit() or (
            backend_type == BackendType.Ascend910 and result_dtype.get_bit() < source_dtype.get_bit()
        )
        if requires_disjoint and dst_offset < source_size:
            with pytest.raises(ValueError, match="tile.cast.*requires non-overlapping"):
                codegen.PTOCodegen().generate(program)
        else:
            assert "pto.tcvt" in codegen.PTOCodegen().generate(program)

    @pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
    @pytest.mark.parametrize("source_dtype,result_dtype", [(pl.FP32, pl.BF16), (pl.BF16, pl.FP32)])
    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_cast_from_pipe_owned_tile_and_view(self, backend_type, source_dtype, result_dtype, planner):
        """TPOP storage has no MemRef; casts must still allocate and emit normally."""
        backend.set_backend_type(backend_type)

        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.AIV)
            def consumer(self):
                pipe = pl.reserve_buffer(name="c2v_slot_buffer", size=4096, base=0x1000)
                pl.aiv_initialize_pipe(dir_mask=1, slot_size=512, c2v_consumer_buf=pipe)
                received: pl.Tile[[16, 16], source_dtype, pl.Mem.Vec] = pl.tpop_from_aic(split=0)
                _direct: pl.Tile[[16, 16], result_dtype, pl.Mem.Vec] = pl.cast(received, result_dtype)
                viewed: pl.Tile[[8, 32], source_dtype, pl.Mem.Vec] = pl.tile.reshape(received, [8, 32])
                _converted: pl.Tile[[8, 32], result_dtype, pl.Mem.Vec] = pl.cast(viewed, result_dtype)
                pl.tfree_to_aic(received)

        with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
            after = passes.init_mem_ref()(Program)
            after = passes.materialize_semantic_aliases()(after)
            if planner == passes.MemoryPlanner.PYPTO:
                after = passes.memory_reuse()(after)
            after = passes.allocate_memory_addr()(after)
            # Cross-core frees inherit their split from TPOP before codegen.
            after = passes.stamp_tfree_split()(after)

        memrefs = {}

        class CollectMemRefs(ir.IRVisitor):
            def visit_assign_stmt(self, op):
                if isinstance(op.var.type, ir.TileType):
                    memrefs[op.var.name_hint] = op.var.type.memref
                super().visit_assign_stmt(op)

        CollectMemRefs().visit_stmt(next(iter(after.functions.values())).body)
        assert memrefs["received"] is None
        assert memrefs["viewed"] is None
        for name in ("_direct", "_converted"):
            assert memrefs[name] is not None
            offset = memrefs[name].byte_offset_
            assert isinstance(offset, ir.ConstInt)
            assert offset.value + memrefs[name].size_ <= 0x1000 or offset.value >= 0x2000

        mlir = codegen.PTOCodegen().generate(after)
        assert "pto.tpop_from_aic" in mlir
        assert mlir.count("pto.tcvt") == 2
        assert "pto.treshape" in mlir


class TestTileMoveAddressValidation:
    """Baked-address tile.move rejects in-place source/destination addresses."""

    @staticmethod
    def _vec_tile_move_program(
        *,
        dst_view: ir.TileView | None,
        name: str,
        dst_byte_offset: int = 0,
        dst_space: ir.MemorySpace = ir.MemorySpace.Vec,
        shared_base: bool = False,
    ) -> ir.Program:
        span = ir.Span.unknown()
        size = 64
        nbytes = size * size * 2  # BF16
        src_base = ir.Var(f"{name}_src_base", ir.PtrType(), span)
        dst_base = src_base if shared_base else ir.Var(f"{name}_dst_base", ir.PtrType(), span)
        src_memref = ir.MemRef(src_base, ir.ConstInt(0, DataType.INT64, span), nbytes, span)
        dst_memref = ir.MemRef(
            dst_base,
            ir.ConstInt(dst_byte_offset, DataType.INT64, span),
            nbytes,
            span,
        )

        inp = ir.Var("inp", ir.TensorType([size, size], DataType.BF16), span)

        src_ty = ir.TileType([size, size], DataType.BF16, src_memref, None, ir.MemorySpace.Vec)
        dst_ty = ir.TileType([size, size], DataType.BF16, dst_memref, dst_view, dst_space)
        src = ir.Var("src_nd", src_ty, span)
        dst = ir.Var("dst_layout", dst_ty, span)

        zero = ir.ConstInt(0, DataType.INDEX, span)
        dim = ir.ConstInt(size, DataType.INDEX, span)
        offsets = ir.MakeTuple([zero, zero], span)
        shapes = ir.MakeTuple([dim, dim], span)

        load = ir.Call(ir.Op("tile.load"), [inp, offsets, shapes], {}, src_ty, span)
        move = ir.Call(
            ir.Op("tile.move"),
            [src],
            {"target_memory": dst_space},
            dst_ty,
            span,
        )
        body = ir.SeqStmts(
            [ir.AssignStmt(src, load, span), ir.AssignStmt(dst, move, span), ir.ReturnStmt([], span)],
            span,
        )
        func = ir.Function(
            name,
            [(inp, ir.ParamDirection.In)],
            [],
            body,
            span,
            ir.FunctionType.InCore,
        )
        return ir.Program([func], f"{name}_program", span)

    @staticmethod
    def _generate_mlir(program: ir.Program, target=BackendType.Ascend910) -> str:
        backend.reset_for_testing()
        backend.set_backend_type(target)
        return codegen.PTOCodegen().generate(program)

    @pytest.mark.parametrize(
        ("dst_view", "name"),
        [
            pytest.param(None, "move_same_layout_same_addr", id="same-layout"),
            pytest.param(
                ir.TileView(
                    blayout=ir.TileLayout.col_major,
                    slayout=ir.TileLayout.row_major,
                    fractal=1024,
                ),
                "move_nd_to_nz_same_addr",
                id="different-layout",
            ),
            pytest.param(
                ir.TileView(compact=ir.CompactMode.normal),
                "move_noncompact_to_compact_same_addr",
                id="different-compact",
            ),
            pytest.param(
                ir.TileView(pad=ir.PadValue.max),
                "move_unpadded_to_padded_same_addr",
                id="different-pad",
            ),
        ],
    )
    def test_same_address_rejected(self, dst_view: ir.TileView | None, name: str):
        """TMOV cannot use equal source and destination addresses."""
        program = self._vec_tile_move_program(dst_view=dst_view, name=name)
        with pytest.raises(ValueError, match="tile.move requires distinct source and destination addresses"):
            self._generate_mlir(program)

    def test_same_base_distinct_addresses_emit_tmov(self):
        """Different offsets in one allocation remain a functional move."""
        program = self._vec_tile_move_program(
            dst_view=None,
            name="move_same_base_distinct_addresses",
            dst_byte_offset=64 * 64 * 2,
            shared_base=True,
        )
        mlir = self._generate_mlir(program)
        tmovs = [line for line in mlir.splitlines() if "pto.tmov" in line]
        assert len(tmovs) == 1
        assert "loc=vec" in tmovs[0]

    def test_equal_numeric_addresses_in_different_spaces_emit_tmov(self):
        """Equal offsets in independent memory spaces are not an in-place move."""
        program = self._vec_tile_move_program(
            dst_view=None,
            name="move_vec_to_mat_at_zero",
            dst_space=ir.MemorySpace.Mat,
        )
        mlir = self._generate_mlir(program, BackendType.Ascend950)
        tmovs = [line for line in mlir.splitlines() if "pto.tmov" in line]
        assert len(tmovs) == 1
        assert "loc=vec" in tmovs[0]
        assert "loc=mat" in tmovs[0]

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_declared_same_address_rejected_after_planning(self, planner, ascend_backend):
        """A pinned allocation cannot bypass the baked-address invariant."""

        @pl.program
        class SameAddressMove:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                inp: pl.Tensor[[32, 128], pl.FP32],
                out: pl.Out[pl.Tensor[[32, 128], pl.FP32]],
            ) -> pl.Tensor[[32, 128], pl.FP32]:
                src: pl.Tile[[32, 128], pl.FP32, pl.MemRef("shared"), pl.Mem.Vec] = pl.tile.load(
                    inp, [0, 0], [32, 128]
                )
                dst: pl.Tile[[32, 128], pl.FP32, pl.MemRef("shared"), pl.Mem.Vec] = pl.tile.move(
                    src, target_memory=pl.Mem.Vec
                )
                return pl.tile.store(dst, [0, 0], out)

        with passes.PassContext([], memory_planner=planner):
            optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(SameAddressMove)
        function = next(func for func in optimized.functions.values() if ir.is_incore_type(func.func_type))
        program = ir.Program([function], function.name, optimized.span)

        with pytest.raises(ValueError, match="tile.move requires distinct source and destination addresses"):
            self._generate_mlir(program)


class TestTileStoreAttrsCodegen:
    """Tests for optional tile.store phase and atomic PTO attributes."""

    def _generate_mlir(self, program_cls, backend_type=BackendType.Ascend910) -> str:
        """Run PassManager and PTOCodegen on the given program, return MLIR string."""
        backend.reset_for_testing()
        backend.set_backend_type(backend_type)

        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        optimized = pm.run_passes(program_cls)
        codegen_instance = codegen.PTOCodegen()
        funcs = list(optimized.functions.values())
        assert funcs, "Program has no functions"
        target = next((f for f in funcs if ir.is_incore_type(f.func_type)), funcs[0])
        single = ir.Program([target], target.name, optimized.span)
        return codegen_instance.generate(single)

    def _generate_fp32_store(
        self,
        *,
        atomic=pl.AtomicType.None_,
        st_phase=pl.STPhase.Unspecified,
    ) -> str:
        """Generate one fp32 store with the requested optional attributes.

        A final store is paired with a final GEMV producer: unlike an
        unspecified store, a standalone final store is an invalid unit-flag
        protocol and AccStorePhaseValid rejects it.
        """

        if st_phase == pl.STPhase.Final:

            @pl.program
            class FinalProg:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    lhs_gm: pl.Tensor[[1, 128], pl.FP32],
                    rhs_gm: pl.Tensor[[128, 64], pl.FP32],
                    out: pl.Tensor[[1, 64], pl.FP32],
                ):
                    lhs = pl.load(lhs_gm, [0, 0], [1, 128], target_memory=pl.MemorySpace.Mat)
                    rhs = pl.load(rhs_gm, [0, 0], [128, 64], target_memory=pl.MemorySpace.Mat)
                    result = pl.tile.gemv(lhs, rhs, acc_phase=pl.AccPhase.Final)
                    pl.store(result, [0, 0], out, atomic=atomic, st_phase=pl.STPhase.Final)

            return self._generate_mlir(FinalProg)

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Tensor[[16, 16], pl.FP32]):
                t = pl.load(x, [0, 0], [16, 16])
                pl.store(t, [0, 0], out, atomic=atomic, st_phase=st_phase)

        return self._generate_mlir(Prog)

    # -- Vector (AIV) atomic-add store: one hardware atomic-add dtype per test. --
    # Every hardware atomic-add dtype (set_atomic_{f32,f16,bf16,s32,s16,s8}) is a
    # plain loaded Vec tile stored to a GM tensor of the same dtype -> a `loc=vec`
    # atomic store on the AIV UB->GM (MTE3) pipe. These vector-path dtypes are not
    # constrained by the Acc->GM whitelist (that only bounds the cube path).
    def _assert_vec_atomic_store(self, dtype, mlir_dt, cols=16, backend_type=BackendType.Ascend910):
        # `cols` widens the tile so the row byte size (cols * sizeof(dtype)) meets
        # ptoas' 32-byte row alignment — int8 needs 32 cols (16 would be 16 bytes).
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, x: pl.Tensor[[16, cols], dtype], out: pl.Tensor[[16, cols], dtype]):
                t = pl.load(x, [0, 0], [16, cols])
                pl.store(t, [0, 0], out, atomic=pl.AtomicType.Add)

        mlir = self._generate_mlir(Prog, backend_type)
        tstore_lines = [line.strip() for line in mlir.splitlines() if "pto.tstore" in line]
        assert tstore_lines, f"no pto.tstore line emitted:\n{mlir}"
        assert all("{atomicType = #pto<atomic_type atomic_add>}" in line for line in tstore_lines), (
            f"expected atomic_add on every {mlir_dt} pto.tstore, got:\n{tstore_lines}"
        )
        assert all("loc=vec" in line and f"dtype={mlir_dt}" in line for line in tstore_lines), (
            f"expected a {mlir_dt} vector (loc=vec) store, got:\n{tstore_lines}"
        )

    def test_atomic_add_store_fp32_emits_atomic_type(self):
        """fp32 vector (AIV) atomic-add store (set_atomic_f32)."""
        self._assert_vec_atomic_store(pl.FP32, "f32")

    def test_atomic_add_store_fp16_emits_atomic_type(self):
        """fp16 vector (AIV) atomic-add store (set_atomic_f16)."""
        self._assert_vec_atomic_store(pl.FP16, "f16")

    @pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
    def test_atomic_add_store_bf16_emits_atomic_type(self, backend_type):
        self._assert_vec_atomic_store(pl.BF16, "bf16", backend_type=backend_type)

    def test_atomic_add_store_int32_emits_atomic_type(self):
        """int32 vector (AIV) atomic-add store (set_atomic_s32)."""
        self._assert_vec_atomic_store(pl.INT32, "i32")

    def test_atomic_add_store_int16_emits_atomic_type(self):
        """int16 vector (AIV) atomic-add store (set_atomic_s16)."""
        self._assert_vec_atomic_store(pl.INT16, "i16")

    def test_atomic_add_store_int8_emits_atomic_type(self):
        """int8 vector (AIV) atomic-add store (set_atomic_s8); 32 cols for row alignment."""
        self._assert_vec_atomic_store(pl.INT8, "i8", cols=32)

    def test_plain_store_omits_optional_attrs(self):
        """A plain pl.store keeps byte-identical attribute-free codegen."""
        mlir = self._generate_fp32_store()
        tstore_lines = [line.strip() for line in mlir.splitlines() if "pto.tstore" in line]
        assert tstore_lines, f"no pto.tstore line emitted:\n{mlir}"
        assert all("stPhase" not in line and "atomicType" not in line for line in tstore_lines), (
            f"plain store must not emit optional attributes, got:\n{tstore_lines}"
        )

    def test_quantized_stores_emit_partial_then_final_phase(self):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs_gm: pl.Tensor[[16, 32], pl.INT8],
                rhs_gm: pl.Tensor[[32, 32], pl.INT8],
                out: pl.Tensor[[32, 32], pl.FP16],
            ):
                lhs = pl.load(lhs_gm, [0, 0], [16, 32], target_memory=pl.Mem.Mat)
                rhs = pl.load(rhs_gm, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
                result = pl.tile.matmul(lhs, rhs, acc_phase=pl.AccPhase.Final)
                pl.store(result, [0, 0], out, pre_quant=0.5, st_phase=pl.STPhase.Partial)
                pl.store(result, [16, 0], out, pre_quant=1.0, st_phase=pl.STPhase.Final)

        stores = [line for line in self._generate_mlir(Program).splitlines() if "pto.tstore " in line]
        assert len(stores) == 2
        assert "stPhase = #pto<st_phase partial>" in stores[0]
        assert "stPhase = #pto<st_phase final>" in stores[1]

    @pytest.mark.parametrize("target", [BackendType.Ascend910, BackendType.Ascend950])
    def test_per_column_stores_preserve_partial_and_final(self, target):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                lhs: pl.Tensor[[16, 32], pl.INT8],
                rhs: pl.Tensor[[32, 32], pl.INT8],
                words: pl.Tensor[[1, 32], pl.UINT64],
                out: pl.Out[pl.Tensor[[32, 32], pl.FP16]],
            ):
                left = pl.load(lhs, [0, 0], [16, 32], target_memory=pl.Mem.Mat)
                right = pl.load(rhs, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
                packed = pl.load(words, [0, 0], [1, 32], target_memory=pl.Mem.Mat)
                scale = pl.tile.move(packed, pl.Mem.Scaling)
                acc = pl.tile.matmul(left, right, acc_phase=pl.AccPhase.Final)
                pl.store(acc, [0, 0], out, pre_quant=scale, st_phase=pl.STPhase.Partial)
                pl.store(acc, [16, 0], out, pre_quant=scale, st_phase=pl.STPhase.Final)

        mlir = self._generate_mlir(Program, backend_type=target)
        stores = [line for line in mlir.splitlines() if "pto.tstore " in line]
        assert len(stores) == 2
        for store, phase in zip(stores, ("partial", "final"), strict=True):
            assert " fp %" in store and f"stPhase = #pto<st_phase {phase}>" in store

    def test_final_store_phase_emits_st_phase(self):
        """The supported final store phase maps to the exact PTO attribute."""
        mlir = self._generate_fp32_store(st_phase=pl.STPhase.Final)
        tstore_lines = [line.strip() for line in mlir.splitlines() if "pto.tstore" in line]
        expected = "{stPhase = #pto<st_phase final>}"
        assert tstore_lines, f"no pto.tstore line emitted:\n{mlir}"
        assert all(expected in line for line in tstore_lines), (
            f"expected final stPhase on every pto.tstore, got:\n{tstore_lines}"
        )

    @pytest.mark.parametrize("cols", [0, 64, "cols"])
    @pytest.mark.parametrize("final", [False, True])
    @pytest.mark.parametrize("buffer_ir", [False, True])
    def test_empty_store_preserves_final_phase(self, tmp_path, cols, final, buffer_ir):
        """A final store must remain paired instead of being silently elided or guarded."""
        phase = "Final" if final else "Unspecified"
        program = pl.parse(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self, a: pl.Tensor[[1, 128], pl.FP32], b: pl.Tensor[[128, 64], pl.FP32],
        out: pl.Out[pl.Tensor[[1, 64], pl.FP32]], cols: pl.Scalar[pl.INDEX]
    ):
        lhs = pl.load(a, [0, 0], [1, 128], target_memory=pl.MemorySpace.Mat)
        rhs = pl.load(b, [0, 0], [128, 64], valid_shape=[128, {cols}],
                      target_memory=pl.MemorySpace.Mat)
        result = pl.tile.gemv(lhs, rhs, acc_phase=pl.AccPhase.{phase})
        pl.store(result, [0, 0], out, st_phase=pl.STPhase.{phase})
""")
        with passes.PassContext([], enable_buffer_ir=buffer_ir):
            if cols == 0:
                with pytest.raises(ValueError, match="instruction valid M, K and N between 1 and 4095"):
                    self._generate_mlir(program)
                return
            mlir = self._generate_mlir(program)
        producer = next(line for line in mlir.splitlines() if "pto.tgemv " in line)
        (store,) = [line for line in mlir.splitlines() if "pto.tstore" in line]
        producer_indent = len(producer) - len(producer.lstrip())
        store_indent = len(store) - len(store.lstrip())
        if final:
            assert "accPhase = #pto<acc_phase final>" in producer, mlir
            assert "stPhase = #pto<st_phase final>" in store, mlir
            assert store_indent == producer_indent, mlir
        elif cols == "cols":
            assert store_indent > producer_indent, mlir
        if find_ptoas_binary() is not None:
            pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))

    def test_store_phase_and_atomic_share_one_attr_dict(self):
        """PTOAS receives stPhase and atomicType in the same attribute dictionary."""
        mlir = self._generate_fp32_store(atomic=pl.AtomicType.Add, st_phase=pl.STPhase.Final)
        tstore_lines = [line.strip() for line in mlir.splitlines() if "pto.tstore" in line]
        expected = "{stPhase = #pto<st_phase final>, atomicType = #pto<atomic_type atomic_add>}"
        assert tstore_lines, f"no pto.tstore line emitted:\n{mlir}"
        assert all(expected in line for line in tstore_lines), (
            f"expected one combined store attribute dictionary, got:\n{tstore_lines}"
        )


class TestTensorAssembleAtomicCodegen:
    """Tests for tensor.assemble atomic-add — lowers to tile.store with atomicType."""

    def _generate_mlir(self, program_cls, backend_type=BackendType.Ascend910) -> str:
        """Run PassManager and PTOCodegen on the given program, return MLIR string."""
        backend.reset_for_testing()
        backend.set_backend_type(backend_type)

        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        optimized = pm.run_passes(program_cls)
        codegen_instance = codegen.PTOCodegen()
        funcs = list(optimized.functions.values())
        assert funcs, "Program has no functions"
        target = next((f for f in funcs if ir.is_incore_type(f.func_type)), funcs[0])
        single = ir.Program([target], target.name, optimized.span)
        return codegen_instance.generate(single)

    @pytest.mark.parametrize(
        "dtype,atomic,backend_type",
        [
            (pl.FP32, pl.AtomicType.Add, BackendType.Ascend910),
            (pl.FP32, pl.AtomicType.None_, BackendType.Ascend910),
            (pl.BF16, pl.AtomicType.Add, BackendType.Ascend910),
            (pl.BF16, pl.AtomicType.Add, BackendType.Ascend950),
        ],
    )
    def test_assemble_store_atomic_type(self, dtype, atomic, backend_type):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, x: pl.Tensor[[16, 16], dtype], out: pl.Tensor[[16, 16], dtype]):
                y = pl.add(x, x)
                out = pl.assemble(out, y, [0, 0], atomic=atomic)
                return out

        mlir = self._generate_mlir(Prog, backend_type)
        tstore_lines = [line.strip() for line in mlir.splitlines() if "pto.tstore" in line]
        assert tstore_lines
        if atomic == pl.AtomicType.Add:
            assert all("{atomicType = #pto<atomic_type atomic_add>}" in line for line in tstore_lines)
        else:
            assert all("atomicType" not in line for line in tstore_lines)

    def test_atomic_add_tile_target_rejected(self):
        """atomic=Add into an on-chip tile is rejected — no global-memory destination."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, src_in: pl.Tensor[[16, 64], pl.FP32], out: pl.Tensor[[16, 128], pl.FP32]):
                target = pl.create_tensor([16, 128], dtype=pl.FP32)
                source = pl.add(src_in, src_in)
                target = pl.assemble(target, source, [0, 64], atomic=pl.AtomicType.Add)
                out = pl.assemble(out, target, [0, 0])
                return out

        with pytest.raises(ValueError, match="global-memory destination"):
            self._generate_mlir(Prog)


class TestScatterCodegen:
    """Tests for tile.scatter / tile.scatter_mask PTO code generation (DPS).

    Both forms map to pto.tscatter and are destination-passing-style: the
    destination tile is the first operand and the result aliases it via
    set_output_reuses_input(0). Codegen must therefore emit the dst (the result
    target) inside outs(...) and the remaining operands inside ins(...).
    """

    def _generate_mlir(self, program_cls) -> str:
        """Run PassManager and PTOCodegen on the given program, return MLIR string."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        optimized = pm.run_passes(program_cls)
        codegen_instance = codegen.PTOCodegen()
        funcs = list(optimized.functions.values())
        assert funcs, "Program has no functions"
        single = ir.Program([funcs[0]], funcs[0].name, optimized.span)
        return codegen_instance.generate(single)

    def test_tile_scatter_index_form_codegen(self):
        """tile.scatter emits pto.tscatter ins(src, idx) outs(dst) with dst aliased.

        ``indexes`` is the per-element *flattened* destination index tile, so it
        has the same [rows, cols] shape as ``src`` (pto.tscatter writes
        dst.flat[idx[i, j]] = src[i, j]).
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                dst_in: pl.Tensor[[16, 32], pl.FP32],
                src: pl.Tensor[[4, 32], pl.FP32],
                idx: pl.Tensor[[4, 32], pl.INT32],
                out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
            ) -> pl.Tensor[[16, 32], pl.FP32]:
                dst_tile: pl.Tile[[16, 32], pl.FP32] = pl.load(dst_in, [0, 0], [16, 32])
                src_tile: pl.Tile[[4, 32], pl.FP32] = pl.load(src, [0, 0], [4, 32])
                idx_tile: pl.Tile[[4, 32], pl.INT32] = pl.load(idx, [0, 0], [4, 32])
                scattered: pl.Tile[[16, 32], pl.FP32] = pl.tile.scatter(dst_tile, src_tile, idx_tile)
                return pl.store(scattered, [0, 0], out)

        mlir = self._generate_mlir(Prog)
        tscatter_lines = [line for line in mlir.splitlines() if "pto.tscatter" in line]
        assert len(tscatter_lines) == 1, f"Expected exactly one pto.tscatter, got:\n{mlir}"
        line = tscatter_lines[0]
        assert "ins(" in line and "outs(" in line, (
            f"pto.tscatter must use the ins(...) outs(...) DPS form, got:\n{line}"
        )

    def test_tile_scatter_mask_form_codegen(self):
        """tile.scatter_mask emits row-axis pto.tscatter with a maskPattern attribute (DPS)."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                dst_in: pl.Tensor[[4, 16], pl.FP32],
                src: pl.Tensor[[4, 8], pl.FP32],
                out: pl.Out[pl.Tensor[[4, 16], pl.FP32]],
            ) -> pl.Tensor[[4, 16], pl.FP32]:
                dst_tile: pl.Tile[[4, 16], pl.FP32] = pl.load(dst_in, [0, 0], [4, 16])
                src_tile: pl.Tile[[4, 8], pl.FP32] = pl.load(src, [0, 0], [4, 8])
                scattered: pl.Tile[[4, 16], pl.FP32] = pl.tile.scatter_mask(
                    dst_tile, src_tile, mask_pattern=pl.tile.MaskPattern.P0101
                )
                return pl.store(scattered, [0, 0], out)

        mlir = self._generate_mlir(Prog)
        tscatter_lines = [line for line in mlir.splitlines() if "pto.tscatter" in line]
        assert len(tscatter_lines) == 1, f"Expected exactly one pto.tscatter, got:\n{mlir}"
        line = tscatter_lines[0]
        assert "maskPattern" in line and "P0101" in line, (
            f"mask form must emit a #pto.mask_pattern<P0101> attribute, got:\n{line}"
        )
        assert "ins(" in line and "outs(" in line, (
            f"pto.tscatter mask form must use the ins(...) outs(...) DPS form, got:\n{line}"
        )
        # maskPattern must ride inside ins() after src (like pto.tgather), not as
        # a trailing attr after outs() — PTOAS rejects a bare ins(%src ...) with
        # "expected ',' after src operand".
        assert line.index("maskPattern") < line.index("outs("), (
            f"maskPattern must appear inside ins(...) before outs(...), got:\n{line}"
        )
        assert '"row"' in line and line.index('"row"') < line.index("outs("), (
            f"mask-form pto.tscatter must emit the PTOAS row axis before outs(...), got:\n{line}"
        )


class TestCrossCoreSyncCodegen:
    """Tests for explicit pto.sync.set/wait emission."""

    def _generate_mlir(self, program_cls) -> str:
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        optimized = pm.run_passes(program_cls)
        codegen_instance = codegen.PTOCodegen()
        funcs = list(optimized.functions.values())
        assert funcs, "Program has no functions"
        single = ir.Program([funcs[0]], funcs[0].name, optimized.span)
        return codegen_instance.generate(single)

    def test_static_event_id_and_ffts_mode(self):
        """Static DSL operands map to PTO attributes and literals."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.AIV)
            def kernel(self, x: pl.Tensor[[16], pl.FP32]):
                pl.system.sync_set(event_id=3, pipe=pl.PipeType.MTE3, ffts_mode=1)
                pl.system.sync_wait(event_id=3, pipe=pl.PipeType.MTE2)

        mlir = self._generate_mlir(Prog)
        assert "pto.sync.set <PIPE_MTE3>, 3 {ffts_mode = 1 : i32}" in mlir
        assert "pto.sync.wait <PIPE_MTE2>, 3" in mlir

    def test_a3_ffts_workspace_setup(self):
        """An FFTS tensor stays a raw pointer and lowers to the required PTO setup op."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.AIV)
            def kernel(
                self,
                ffts_workspace: pl.Tensor[[256], pl.INT64],
                x: pl.Tensor[[16], pl.FP32],
            ):
                pl.system.set_ffts(ffts_workspace)
                pl.system.sync_wait(event_id=3, pipe=pl.PipeType.MTE2)

        mlir = self._generate_mlir(Prog)
        assert "%arg0: !pto.ptr<i64>" in mlir
        assert "pto.set_ffts %arg0 : !pto.ptr<i64>" in mlir
        assert "ffts_workspace_view" not in mlir

    def test_dynamic_event_id(self):
        """An index scalar lowers to the PTO dynamic event-id operand."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.AIV)
            def kernel(self, x: pl.Tensor[[16], pl.FP32], event_id: pl.Scalar[pl.INDEX]):
                pl.system.sync_set(event_id, pipe=pl.PipeType.MTE3)
                pl.system.sync_wait(event_id, pipe=pl.PipeType.MTE2)

        mlir = self._generate_mlir(Prog)
        assert "pto.sync.set <PIPE_MTE3>, %" in mlir
        assert "pto.sync.wait <PIPE_MTE2>, %" in mlir


def test_pipeline_flags_codegen_static_and_dynamic():
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(self, x: pl.Tensor[[16], pl.FP32], event_id: pl.Scalar[pl.INDEX]):
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 3)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 3)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, event_id)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, event_id)

    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(Prog)
    func = next(iter(optimized.functions.values()))
    mlir = codegen.PTOCodegen().generate(ir.Program([func], func.name, optimized.span))
    assert 'pto.set_flag["PIPE_MTE2", "PIPE_V", "EVENT_ID3"]' in mlir
    assert 'pto.wait_flag["PIPE_MTE2", "PIPE_V", "EVENT_ID3"]' in mlir
    assert "pto.set_flag_dyn [#pto.pipe<PIPE_V>, #pto.pipe<PIPE_MTE3>, %" in mlir
    assert "pto.wait_flag_dyn [#pto.pipe<PIPE_V>, #pto.pipe<PIPE_MTE3>, %" in mlir


def test_pipeline_flags_folded_dynamic_event_round_trip():
    """Folding an INDEX event must preserve the dynamic form through IR dumps."""
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(self, x: pl.Tensor[[16], pl.FP32]):
            event_id: pl.Scalar[pl.INDEX] = pl.const(3, pl.INDEX)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, event_id, core_type=pl.KernelType.AIV)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, event_id, core_type=pl.KernelType.AIV)

    # Simplify substitutes a ConstInt operand; it does not turn it into the
    # static event_id attribute. RoundtripInstrument must preserve that choice.
    folded = passes.simplify()(Prog)
    replayed = pl.parse_program(folded.as_python())
    ir.assert_structural_equal(folded, replayed)
    replayed_func = next(iter(replayed.functions.values()))
    assert isinstance(replayed_func.body, ir.SeqStmts)
    calls = [stmt.expr for stmt in replayed_func.body.stmts if isinstance(stmt, ir.EvalStmt)]
    assert len(calls) == 2
    for call in calls:
        assert isinstance(call, ir.Call)
        assert len(call.args) == 1
        assert isinstance(call.args[0], ir.ConstInt)
        assert call.args[0].value == 3
        assert "event_id" not in call.kwargs

    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(replayed)
    func = next(iter(optimized.functions.values()))
    mlir = codegen.PTOCodegen().generate(ir.Program([func], func.name, optimized.span))
    assert "pto.set_flag_dyn [#pto.pipe<PIPE_MTE2>, #pto.pipe<PIPE_V>, %" in mlir
    assert "pto.wait_flag_dyn [#pto.pipe<PIPE_MTE2>, #pto.pipe<PIPE_V>, %" in mlir
    assert 'pto.set_flag["' not in mlir
    assert 'pto.wait_flag["' not in mlir


class TestSyncAllCodegen:
    """Tests that pl.system.syncall lowers to pto.syncall (hard/FFTS form)."""

    def _generate_mlir(self, program_cls) -> str:
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        optimized = pm.run_passes(program_cls)
        codegen_instance = codegen.PTOCodegen()
        funcs = list(optimized.functions.values())
        assert funcs, "Program has no functions"
        single = ir.Program([funcs[0]], funcs[0].name, optimized.span)
        return codegen_instance.generate(single)

    def test_syncall_emits_hard_barrier_with_core_type(self):
        """pl.system.syncall(core_type=...) emits pto.syncall() mode=<hard>."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel_syncall(
                self,
                x: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                tile: pl.Tile[[16, 16], pl.FP32] = pl.load(x, [0, 0], [16, 16])
                pl.system.syncall(core_type=pl.KernelType.AIV)
                updated: pl.Tensor[[16, 16], pl.FP32] = pl.store(tile, [0, 0], out)
                return updated

        mlir = self._generate_mlir(Prog)
        assert "pto.syncall()" in mlir, f"pto.syncall not found in MLIR:\n{mlir}"
        line = next((ln for ln in mlir.splitlines() if "pto.syncall" in ln), "")
        assert "mode = #pto.sync_all_mode<hard>" in line, f"hard mode missing:\n{line}"
        assert "core_type = #pto.sync_core_type<aiv_only>" in line, f"core_type missing:\n{line}"

    def test_syncall_soft_emits_gm_polling_barrier(self):
        """soft syncall emits pto.syncall(%gm_pview, %used : ...) mode=<soft>."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel_syncall_soft(
                self,
                x: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Tensor[[16, 16], pl.FP32],
                ws: pl.Tensor[[16], pl.INT32],
            ):
                tile: pl.Tile[[16, 16], pl.FP32] = pl.load(x, [0, 0], [16, 16])
                pl.system.syncall(
                    mode=pl.SyncAllMode.SOFT,
                    core_type=pl.KernelType.AIV,
                    gm_workspace=ws,
                    used_cores=4,
                )
                pl.store(tile, [0, 0], out)

        mlir = self._generate_mlir(Prog)
        line = next((ln for ln in mlir.splitlines() if "pto.syncall(" in ln), "")
        assert line, f"soft pto.syncall not found in MLIR:\n{mlir}"
        assert "mode = #pto.sync_all_mode<soft>" in line, f"soft mode missing:\n{line}"
        assert "core_type = #pto.sync_core_type<aiv_only>" in line, f"core_type missing:\n{line}"
        # PTOAS v0.60 takes the raw GM pointer + optional used_cores.
        assert "!pto.ptr<i32>" in line, f"gm pointer missing:\n{line}"
        assert "tile_buf" not in line, f"legacy scratch operand still emitted:\n{line}"
        assert line.split(" : ", 1)[0].count(",") == 1, f"unexpected soft operand count:\n{line}"
        assert not any("partition_view" in ln and "syncgm" in ln for ln in mlir.splitlines()), mlir

    def test_syncall_soft_omits_launch_derived_participant_count(self):
        """used_cores=0 emits the canonical single-operand soft form."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel_syncall_soft(self, ws: pl.Tensor[[4, 4], pl.INT32]):
                pl.system.syncall(
                    mode=pl.SyncAllMode.SOFT,
                    core_type=pl.KernelType.MIX,
                    gm_workspace=ws,
                    used_cores=0,
                )

        mlir = self._generate_mlir(Prog)
        line = next((ln for ln in mlir.splitlines() if "pto.syncall(" in ln), "")
        assert line, f"soft pto.syncall not found in MLIR:\n{mlir}"
        assert "!pto.ptr<i32>" in line, f"gm pointer missing:\n{line}"
        assert line.split(" : ", 1)[0].count(",") == 0, f"unexpected used_cores operand:\n{line}"
        assert "mode = #pto.sync_all_mode<soft>" in line, f"soft mode missing:\n{line}"

    def test_syncall_soft_accepts_dynamic_participant_count(self):
        """An INT32 scalar lowers as the optional soft used_cores operand."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel_syncall_soft(
                self,
                ws: pl.Tensor[[16], pl.INT32],
                participants: pl.Scalar[pl.INT32],
            ):
                pl.system.syncall(
                    mode=pl.SyncAllMode.SOFT,
                    core_type=pl.KernelType.AIV,
                    gm_workspace=ws,
                    used_cores=participants,
                )

        mlir = self._generate_mlir(Prog)
        line = next((ln for ln in mlir.splitlines() if "pto.syncall(" in ln), "")
        assert line, f"soft pto.syncall not found in MLIR:\n{mlir}"
        assert "!pto.ptr<i32>, i32" in line, f"dynamic used_cores missing:\n{line}"
        assert line.split(" : ", 1)[0].count(",") == 1, f"unexpected soft operand count:\n{line}"

    def test_syncall_soft_rejects_workspace_smaller_than_cache_line(self):
        """A static GM workspace must contain at least 16 INT32 elements."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel_syncall_soft(self, ws: pl.Tensor[[15], pl.INT32]):
                pl.system.syncall(
                    mode=pl.SyncAllMode.SOFT,
                    core_type=pl.KernelType.AIV,
                    gm_workspace=ws,
                    used_cores=0,
                )

        with pytest.raises(ValueError, match="at least 16 INT32 elements"):
            self._generate_mlir(Prog)


class TestFenceCodegen:
    """Tests that pl.system.fence lowers to pto.fence.barrier_all."""

    def _generate_mlir(self, program_cls) -> str:
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        optimized = pm.run_passes(program_cls)
        codegen_instance = codegen.PTOCodegen()
        funcs = list(optimized.functions.values())
        assert funcs, "Program has no functions"
        single = ir.Program([funcs[0]], funcs[0].name, optimized.span)
        return codegen_instance.generate(single)

    def test_fence_emits_barrier_all_gm(self):
        """pl.system.fence() emits pto.fence.barrier_all #pto.fence_scope<gm>."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel_fence(
                self,
                x: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                tile: pl.Tile[[16, 16], pl.FP32] = pl.load(x, [0, 0], [16, 16])
                pl.system.fence()
                updated: pl.Tensor[[16, 16], pl.FP32] = pl.store(tile, [0, 0], out)
                return updated

        mlir = self._generate_mlir(Prog)
        assert "pto.fence.barrier_all #pto.fence_scope<gm>" in mlir, (
            f"pto.fence.barrier_all not found in MLIR:\n{mlir}"
        )


class TestPipeBarrierCodegen:
    """The parameterized API emits native PTO barriers without event slots."""

    def _generate_mlir(self, program_cls) -> str:
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        optimized = pm.run_passes(program_cls)
        codegen_instance = codegen.PTOCodegen()
        funcs = list(optimized.functions.values())
        assert funcs, "Program has no functions"
        single = ir.Program([funcs[0]], funcs[0].name, optimized.span)
        return codegen_instance.generate(single)

    def test_bar_all_emits_pipe_all_barrier(self):
        """The ALL form emits pto.barrier <PIPE_ALL>."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel_bar_all(
                self,
                x: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                tile: pl.Tile[[16, 16], pl.FP32] = pl.load(x, [0, 0], [16, 16])
                pl.system.barrier(pipe=pl.PipeType.ALL)
                updated: pl.Tensor[[16, 16], pl.FP32] = pl.store(tile, [0, 0], out)
                return updated

        mlir = self._generate_mlir(Prog)
        assert "pto.barrier <PIPE_ALL>" in mlir, f"pto.barrier <PIPE_ALL> not found in MLIR:\n{mlir}"

    def test_bar_v_emits_pipe_v_barrier(self):
        """The V form emits pto.barrier <PIPE_V>."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel_bar_v(
                self,
                x: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                tile: pl.Tile[[16, 16], pl.FP32] = pl.load(x, [0, 0], [16, 16])
                pl.system.barrier(pipe=pl.PipeType.V)
                updated: pl.Tensor[[16, 16], pl.FP32] = pl.store(tile, [0, 0], out)
                return updated

        mlir = self._generate_mlir(Prog)
        assert "pto.barrier <PIPE_V>" in mlir, f"pto.barrier <PIPE_V> not found in MLIR:\n{mlir}"

    def test_bar_m_emits_pipe_m_barrier(self):
        """The M form emits pto.barrier <PIPE_M>."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel_bar_m(
                self,
                x: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                tile: pl.Tile[[16, 16], pl.FP32] = pl.load(x, [0, 0], [16, 16])
                pl.system.barrier(pipe=pl.PipeType.M)
                updated: pl.Tensor[[16, 16], pl.FP32] = pl.store(tile, [0, 0], out)
                return updated

        mlir = self._generate_mlir(Prog)
        assert "pto.barrier <PIPE_M>" in mlir, f"pto.barrier <PIPE_M> not found in MLIR:\n{mlir}"

    @pytest.mark.parametrize("pipe", ["MTE1", "MTE2", "MTE3", "M", "V", "S", "FIX", "ALL"])
    def test_barriers_do_not_emit_flags(self, pipe):
        source = """
import pypto.language as pl

@pl.program
class Prog:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        tile: pl.Tile[[16, 16], pl.FP32] = pl.load(x, [0, 0], [16, 16])
        BARRIER_CALL
        return pl.store(tile, [0, 0], out)
"""
        unified = pl.parse_program(
            source.replace("BARRIER_CALL", f"pl.system.barrier(pipe=pl.PipeType.{pipe})")
        )

        unified_mlir = self._generate_mlir(unified)

        assert f"pto.barrier <PIPE_{pipe}>" in unified_mlir
        assert "pto.set_flag" not in unified_mlir
        assert "pto.wait_flag" not in unified_mlir


def _cmo_cacheinvalid_line(mlir: str) -> str:
    """Return the single `pto.cmo.cacheinvalid` line (the whole module contains a
    partition_tensor_view from the surrounding tile.store, so cmo-form assertions
    must inspect this line, not the module)."""
    lines = [line.strip() for line in mlir.splitlines() if "pto.cmo.cacheinvalid" in line]
    assert len(lines) == 1, f"expected exactly one pto.cmo.cacheinvalid line, got {lines}"
    return lines[0]


class TestCacheInvalidCodegen:
    """Tests that pl.system.cacheinvalid lowers to a partition-view or whole-GM cmo."""

    def _generate_mlir(self, program_cls) -> str:
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)

        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        optimized = pm.run_passes(program_cls)
        codegen_instance = codegen.PTOCodegen()
        funcs = list(optimized.functions.values())
        assert funcs, "Program has no functions"
        single = ir.Program([funcs[0]], funcs[0].name, optimized.span)
        return codegen_instance.generate(single)

    @pytest.mark.parametrize(
        "shapes, offsets, expected_dims",
        [
            # A single element is not special-cased: it is a 1x1 region.
            ([1, 1], [0, 8], "1x1"),
            ([16, 16], [0, 0], "16x16"),
        ],
        ids=["single_element", "full_region"],
    )
    def test_cacheinvalid_region_emits_partition_view(self, shapes, offsets, expected_dims):
        """Every region size lowers through the same partition_tensor_view cmo.

        A raw `!pto.ptr` operand is rejected by ptoas — at parse without a type
        annotation, and by the lowering pass with one — so the all-ones case must
        take the partition-view path too, not a scalar `pto.addptr` shortcut.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel_cacheinvalid_region(
                self,
                x: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                tile: pl.Tile[[16, 16], pl.FP32] = pl.load(x, [0, 0], [16, 16])
                updated: pl.Tensor[[16, 16], pl.FP32] = pl.store(tile, [0, 0], out)
                pl.system.cacheinvalid(updated, shapes, offsets)
                return updated

        mlir = self._generate_mlir(Prog)
        assert "pto.partition_view" in mlir, f"pto.partition_view not found in MLIR:\n{mlir}"
        cmo_line = _cmo_cacheinvalid_line(mlir)
        assert "single_cache_line" in cmo_line
        assert f"!pto.partition_tensor_view<{expected_dims}xf32>" in cmo_line, (
            f"expected a {expected_dims} partition view operand, got: {cmo_line}"
        )

    def test_cacheinvalid_dynamic_offset(self):
        """A runtime offset expression (loop-var arithmetic) reaches the partition view."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel_cacheinvalid_dyn(
                self,
                x: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                tile: pl.Tile[[16, 16], pl.FP32] = pl.load(x, [0, 0], [16, 16])
                updated: pl.Tensor[[16, 16], pl.FP32] = pl.store(tile, [0, 0], out)
                for i in pl.range(4):
                    # offset row is computed at runtime from the loop index
                    pl.system.cacheinvalid(updated, [1, 1], [i, 0])
                return updated

        mlir = self._generate_mlir(Prog)
        # The dynamic row index feeds the partition view's offsets operand.
        assert "pto.partition_view" in mlir, f"pto.partition_view not found in MLIR:\n{mlir}"
        cmo_line = _cmo_cacheinvalid_line(mlir)
        assert "single_cache_line" in cmo_line
        assert "!pto.partition_tensor_view<1x1xf32>" in cmo_line, f"unexpected cmo operand: {cmo_line}"

    def test_cacheinvalid_whole_gm_no_args_emits_all(self):
        """The no-argument form invalidates the whole GM address space."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel_cacheinvalid_all(
                self,
                x: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                tile: pl.Tile[[16, 16], pl.FP32] = pl.load(x, [0, 0], [16, 16])
                updated: pl.Tensor[[16, 16], pl.FP32] = pl.store(tile, [0, 0], out)
                pl.system.cacheinvalid()
                return updated

        mlir = self._generate_mlir(Prog)
        cmo_line = _cmo_cacheinvalid_line(mlir)
        # Whole-GM form: `all #pto.address_space<gm>`, no ptr / partition view.
        assert "all #pto.address_space<gm>" in cmo_line, f"whole-GM form not emitted: {cmo_line}"
        assert "single_cache_line" not in cmo_line
        assert "partition_tensor_view" not in cmo_line


class TestB03TriAndGatherCodegen:
    """Exact PTOAS spellings and attributes for the B03 operators."""

    @staticmethod
    def _generate_mlir(program_cls, backend_type=BackendType.Ascend910) -> str:
        backend.reset_for_testing()
        backend.set_backend_type(backend_type)
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program_cls)
        funcs = list(optimized.functions.values())
        assert funcs
        target = next((func for func in funcs if ir.is_incore_type(func.func_type)), funcs[0])
        single = ir.Program([target], target.name, optimized.span)
        return codegen.PTOCodegen().generate(single)

    @staticmethod
    def _ssa_pattern(logical: str) -> re.Pattern[str]:
        name = logical.removeprefix("%")
        suffix = ""
        for candidate in ("_pview", "_view"):
            if name.endswith(candidate):
                name = name[: -len(candidate)]
                suffix = candidate
                break
        return re.compile(rf"%{re.escape(name)}(?:__ssa_v\d+)?{re.escape(suffix)}")

    @classmethod
    def _resolve_ssa(cls, mlir: str, logical: str) -> str:
        matches = cls._ssa_pattern(logical).findall(mlir)
        assert matches, f"SSA corresponding to {logical} not found"
        return matches[0]

    @classmethod
    def _alloc_tile_type(cls, mlir: str, ssa: str) -> str:
        actual_ssa = cls._resolve_ssa(mlir, ssa)
        line = next(
            strip_loc(line)
            for line in mlir.splitlines()
            if line.strip().startswith(f"{actual_ssa} = pto.alloc_tile")
        )
        return line.rsplit(" : ", 1)[1]

    @classmethod
    def _assert_partition_view(
        cls,
        mlir: str,
        *,
        result: str,
        source: str,
        result_type: str,
    ) -> None:
        actual_result = cls._resolve_ssa(mlir, result)
        actual_source = cls._resolve_ssa(mlir, source)
        line = next(
            line.strip()
            for line in mlir.splitlines()
            if line.strip().startswith(f"{actual_result} = pto.partition_view")
        )
        assert line.startswith(f"{actual_result} = pto.partition_view {actual_source}, offsets = [")
        assert strip_loc(line).endswith(f" -> {result_type}")

    @classmethod
    def _assert_mgather(
        cls,
        mlir: str,
        *,
        operands: list[str],
        operand_types: list[str],
        result: str,
        result_type: str,
        attributes: str,
    ) -> None:
        line = next(strip_loc(line) for line in mlir.splitlines() if "pto.mgather" in line)
        actual_operands = [cls._resolve_ssa(mlir, operand) for operand in operands]
        actual_result = cls._resolve_ssa(mlir, result)
        expected = (
            f"pto.mgather ins({', '.join(actual_operands)} : {', '.join(operand_types)}) "
            f"outs({actual_result} : {result_type}) {{{attributes}}}"
        )
        assert line == expected

    def test_ttri_emits_upper_selector_and_partial_destination(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
            ) -> pl.Tensor[[16, 32], pl.FP32]:
                mask: pl.Tile[[16, 32], pl.FP32] = pl.tile.tri(
                    1, [16, 32], valid_shape=[9, 21], dtype=pl.FP32, upper=True
                )
                return pl.store(mask, [0, 0], out)

        mlir = self._generate_mlir(Prog)
        mask_ssa = self._resolve_ssa(mlir, "%mask")
        mask_type = self._alloc_tile_type(mlir, "%mask")
        line = next(strip_loc(line) for line in mlir.splitlines() if '"pto.ttri"' in line)
        assert "%c1_i32 = arith.constant 1 : i32" in mlir
        assert line == (
            f'"pto.ttri"(%c1_i32, {mask_ssa}) {{upperOrLower = 1 : i32}} : (i32, {mask_type}) -> ()'
        )
        alloc = next(
            line.strip()
            for line in mlir.splitlines()
            if line.strip().startswith(f"{mask_ssa} = pto.alloc_tile")
        )
        assert " valid_row = %c9_index valid_col = %c21_index : " in alloc

    @pytest.mark.parametrize("dtype", [pl.INT8, pl.UINT8, pl.BF16])
    def test_ttri_rejects_a5_only_dtypes_on_a2a3(self, dtype):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, out: pl.Tensor[[16, 32], dtype]):
                mask: pl.Tile[[16, 32], dtype] = pl.tile.tri(0, [16, 32], valid_shape=[9, 21], dtype=dtype)
                pl.store(mask, [0, 0], out)

        with pytest.raises(ValueError, match="not supported on the 'a2a3' backend"):
            self._generate_mlir(Prog)

    @pytest.mark.parametrize("dtype", [pl.INT8, pl.UINT8, pl.BF16])
    def test_ttri_accepts_extended_dtypes_on_a5(self, dtype):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, out: pl.Tensor[[16, 32], dtype]):
                mask: pl.Tile[[16, 32], dtype] = pl.tile.tri(0, [16, 32], valid_shape=[9, 21], dtype=dtype)
                pl.store(mask, [0, 0], out)

        assert '"pto.ttri"' in self._generate_mlir(Prog, BackendType.Ascend950)

    def test_tgatherb_emits_exact_two_input_name(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 128], pl.FP16],
                offset: pl.Tensor[[8, 8], pl.UINT32],
                out: pl.Out[pl.Tensor[[8, 128], pl.FP16]],
            ) -> pl.Tensor[[8, 128], pl.FP16]:
                src_tile: pl.Tile[[16, 128], pl.FP16] = pl.load(src, [0, 0], [16, 128])
                offset_tile: pl.Tile[[8, 8], pl.UINT32] = pl.load(offset, [0, 0], [8, 8], valid_shape=[5, 5])
                gathered: pl.Tile[[8, 128], pl.FP16] = pl.tile.gatherb(src_tile, offset_tile)
                return pl.store(gathered, [0, 0], out)

        mlir = self._generate_mlir(Prog)
        src_type = self._alloc_tile_type(mlir, "%src_tile")
        offset_type = self._alloc_tile_type(mlir, "%offset_tile")
        gathered_type = self._alloc_tile_type(mlir, "%gathered")
        src_ssa = self._resolve_ssa(mlir, "%src_tile")
        offset_ssa = self._resolve_ssa(mlir, "%offset_tile")
        gathered_ssa = self._resolve_ssa(mlir, "%gathered")
        line = next(strip_loc(line) for line in mlir.splitlines() if "pto.tgatherb" in line)
        assert line == (
            f"pto.tgatherb ins({src_ssa}, {offset_ssa} : {src_type}, {offset_type}) "
            f"outs({gathered_ssa} : {gathered_type})"
        )

    @pytest.mark.parametrize(
        ("dtype", "output_cols", "column", "aligned"),
        [
            (pl.UINT8, 256, 31, False),
            (pl.UINT8, 256, 32, True),
            (pl.FP16, 128, 15, False),
            (pl.FP16, 128, 16, True),
            (pl.FP32, 64, 7, False),
            (pl.FP32, 64, 8, True),
        ],
    )
    def test_tgatherb_materializes_unaligned_source_subview(self, dtype, output_cols, column, aligned):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 256], dtype],
                offset: pl.Tensor[[8, 8], pl.UINT32],
                out: pl.Tensor[[8, output_cols], dtype],
            ):
                src_tile: pl.Tile[[16, 256], dtype] = pl.load(src, [0, 0], [16, 256])
                src_view: pl.Tile[[16, 128], dtype] = pl.tile.slice(src_tile, [16, 128], [0, column])
                offset_tile: pl.Tile[[8, 8], pl.UINT32] = pl.load(offset, [0, 0], [8, 8])
                gathered: pl.Tile[[8, output_cols], dtype] = pl.tile.gatherb(src_view, offset_tile)
                pl.store(gathered, [0, 0], out)

        mlir = self._generate_mlir(Prog)
        assert "pto.tgatherb" in mlir
        if aligned:
            assert "pto.subview" in mlir
            assert "pto.textract" not in mlir
        else:
            assert "pto.subview" not in mlir
            assert "pto.textract" in mlir

    def test_tgatherb_materializes_dynamic_column_subview_alignment(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 256], pl.FP16],
                offset: pl.Tensor[[8, 8], pl.UINT32],
                out: pl.Tensor[[8, 128], pl.FP16],
                column: pl.Scalar[pl.INDEX],
            ):
                src_tile: pl.Tile[[16, 256], pl.FP16] = pl.load(src, [0, 0], [16, 256])
                src_view: pl.Tile[[16, 128], pl.FP16] = pl.tile.slice(src_tile, [16, 128], [0, column])
                offset_tile: pl.Tile[[8, 8], pl.UINT32] = pl.load(offset, [0, 0], [8, 8])
                gathered: pl.Tile[[8, 128], pl.FP16] = pl.tile.gatherb(src_view, offset_tile)
                pl.store(gathered, [0, 0], out)

        mlir = self._generate_mlir(Prog)
        assert "pto.tgatherb" in mlir
        assert "pto.subview" not in mlir
        assert "pto.textract" in mlir

    @pytest.mark.parametrize(
        ("dtype", "output_cols"),
        [
            (pl.UINT8, 256),
            (pl.FP16, 128),
            (pl.FP32, 64),
        ],
    )
    def test_tgatherb_accepts_dynamic_row_subview_with_aligned_stride(self, dtype, output_cols):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[32, 256], dtype],
                offset: pl.Tensor[[8, 8], pl.UINT32],
                out: pl.Tensor[[8, output_cols], dtype],
                row: pl.Scalar[pl.INDEX],
            ):
                src_tile: pl.Tile[[32, 256], dtype] = pl.load(src, [0, 0], [32, 256])
                src_view: pl.Tile[[16, 128], dtype] = pl.tile.slice(src_tile, [16, 128], [row, 0])
                offset_tile: pl.Tile[[8, 8], pl.UINT32] = pl.load(offset, [0, 0], [8, 8])
                gathered: pl.Tile[[8, output_cols], dtype] = pl.tile.gatherb(src_view, offset_tile)
                pl.store(gathered, [0, 0], out)

        mlir = self._generate_mlir(Prog)
        subview_line = next(line for line in mlir.splitlines() if "pto.subview" in line)
        gather_line = next(line for line in mlir.splitlines() if "pto.tgatherb" in line)
        subview_ssa = subview_line.split("=", maxsplit=1)[0].strip()
        assert subview_ssa in gather_line

    @pytest.mark.parametrize(
        ("dtype", "output_cols"),
        [
            (pl.UINT8, 256),
            (pl.FP16, 128),
            (pl.FP32, 64),
        ],
    )
    def test_tgatherb_materializes_dynamic_row_subview_with_unaligned_stride(self, dtype, output_cols):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[32, 255], dtype],
                offset: pl.Tensor[[8, 8], pl.UINT32],
                out: pl.Tensor[[8, output_cols], dtype],
                row: pl.Scalar[pl.INDEX],
            ):
                src_tile: pl.Tile[[32, 255], dtype] = pl.load(src, [0, 0], [32, 255])
                src_view: pl.Tile[[16, 128], dtype] = pl.tile.slice(src_tile, [16, 128], [row, 0])
                offset_tile: pl.Tile[[8, 8], pl.UINT32] = pl.load(offset, [0, 0], [8, 8])
                gathered: pl.Tile[[8, output_cols], dtype] = pl.tile.gatherb(src_view, offset_tile)
                pl.store(gathered, [0, 0], out)

        mlir = self._generate_mlir(Prog)
        assert "pto.tgatherb" in mlir
        assert "pto.subview" not in mlir
        assert "pto.textract" in mlir

    def test_tgatherb_materializes_nested_dynamic_column_subview_alignment(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 256], pl.FP16],
                offset: pl.Tensor[[8, 8], pl.UINT32],
                out: pl.Tensor[[8, 128], pl.FP16],
                column: pl.Scalar[pl.INDEX],
            ):
                src_tile: pl.Tile[[16, 256], pl.FP16] = pl.load(src, [0, 0], [16, 256])
                outer: pl.Tile[[16, 128], pl.FP16] = pl.tile.slice(src_tile, [16, 128], [0, column])
                inner: pl.Tile[[16, 128], pl.FP16] = pl.tile.slice(outer, [16, 128], [0, 0])
                offset_tile: pl.Tile[[8, 8], pl.UINT32] = pl.load(offset, [0, 0], [8, 8])
                gathered: pl.Tile[[8, 128], pl.FP16] = pl.tile.gatherb(inner, offset_tile)
                pl.store(gathered, [0, 0], out)

        mlir = self._generate_mlir(Prog)
        assert "pto.tgatherb" in mlir
        assert "pto.subview" not in mlir
        assert "pto.textract" in mlir

    def test_tgatherb_accepts_nested_static_offsets_with_aligned_total(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                src: pl.Tensor[[16, 256], pl.FP16],
                offset: pl.Tensor[[8, 8], pl.UINT32],
                out: pl.Tensor[[8, 128], pl.FP16],
            ):
                src_tile: pl.Tile[[16, 256], pl.FP16] = pl.load(src, [0, 0], [16, 256])
                outer: pl.Tile[[16, 240], pl.FP16] = pl.tile.slice(src_tile, [16, 240], [0, 1])
                inner: pl.Tile[[16, 128], pl.FP16] = pl.tile.slice(outer, [16, 128], [0, 15])
                offset_tile: pl.Tile[[8, 8], pl.UINT32] = pl.load(offset, [0, 0], [8, 8])
                gathered: pl.Tile[[8, 128], pl.FP16] = pl.tile.gatherb(inner, offset_tile)
                pl.store(gathered, [0, 0], out)

        assert "pto.tgatherb" in self._generate_mlir(Prog)

    def test_mgather_row_emits_correct_name_and_explicit_coalesce(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                mem: pl.Tensor[[64, 32], pl.FP32],
                idx: pl.Tensor[[1, 16], pl.INT32],
                out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
            ) -> pl.Tensor[[16, 32], pl.FP32]:
                idx_tile: pl.Tile[[1, 16], pl.INT32] = pl.load(idx, [0, 0], [1, 16])
                gathered: pl.Tile[[16, 32], pl.FP32] = pl.tile.mgather(mem, idx_tile, coalesce="row")
                return pl.store(gathered, [0, 0], out)

        mlir = self._generate_mlir(Prog)
        assert "pto.tmgather" not in mlir
        mem_type = "!pto.partition_tensor_view<64x32xf32>"
        self._assert_partition_view(mlir, result="%mem_pview", source="%mem_view", result_type=mem_type)
        self._assert_mgather(
            mlir,
            operands=["%mem_pview", "%idx_tile"],
            operand_types=[mem_type, self._alloc_tile_type(mlir, "%idx_tile")],
            result="%gathered",
            result_type=self._alloc_tile_type(mlir, "%gathered"),
            attributes="coalesce = #pto<coalesce row>",
        )

    def test_mgather_elem_emits_explicit_coalesce(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                mem: pl.Tensor[[256], pl.FP32],
                idx: pl.Tensor[[8, 32], pl.INT32],
                out: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
            ) -> pl.Tensor[[8, 32], pl.FP32]:
                idx_tile: pl.Tile[[8, 32], pl.INT32] = pl.load(idx, [0, 0], [8, 32])
                gathered: pl.Tile[[8, 32], pl.FP32] = pl.tile.mgather(mem, idx_tile, coalesce="elem")
                return pl.store(gathered, [0, 0], out)

        mlir = self._generate_mlir(Prog)
        mem_type = "!pto.partition_tensor_view<256xf32>"
        self._assert_partition_view(mlir, result="%mem_pview", source="%mem_view", result_type=mem_type)
        self._assert_mgather(
            mlir,
            operands=["%mem_pview", "%idx_tile"],
            operand_types=[mem_type, self._alloc_tile_type(mlir, "%idx_tile")],
            result="%gathered",
            result_type=self._alloc_tile_type(mlir, "%gathered"),
            attributes="coalesce = #pto<coalesce elem>",
        )

    def test_mgather_a2a3_rejects_column_vector_row_indices(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                mem: pl.Tensor[[64, 32], pl.FP16],
                idx: pl.Tensor[[16, 1], pl.INT32],
                out: pl.Tensor[[16, 32], pl.FP16],
            ):
                idx_tile: pl.Tile[[16, 1], pl.INT32] = pl.load(idx, [0, 0], [16, 1])
                gathered: pl.Tile[[16, 32], pl.FP16] = pl.tile.mgather(mem, idx_tile, coalesce="row")
                pl.store(gathered, [0, 0], out)

        with pytest.raises(ValueError, match=r"requires idx shape \[1, R\]"):
            self._generate_mlir(Prog)
        assert "pto.mgather" in self._generate_mlir(Prog, BackendType.Ascend950)

    def test_mgather_a2a3_requires_aligned_vec_rows(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                mem: pl.Tensor[[64, 17], pl.FP16],
                idx: pl.Tensor[[1, 16], pl.INT32],
                out: pl.Tensor[[16, 17], pl.FP16],
            ):
                idx_tile: pl.Tile[[1, 16], pl.INT32] = pl.load(idx, [0, 0], [1, 16])
                gathered: pl.Tile[[16, 17], pl.FP16] = pl.tile.mgather(mem, idx_tile, coalesce="row")
                pl.store(gathered, [0, 0], out)

        with pytest.raises(ValueError, match="32-byte aligned"):
            self._generate_mlir(Prog)
        assert "pto.mgather" in self._generate_mlir(Prog, BackendType.Ascend950)

    def test_mgather_a2a3_requires_nd_source_for_vec_output(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                mem: pl.Tensor[[32, 64], pl.FP16],
                idx: pl.Tensor[[1, 16], pl.INT32],
                out: pl.Tensor[[16, 32], pl.FP16],
            ):
                mem_dn: pl.Tensor[
                    [64, 32],
                    pl.FP16,
                    pl.TensorView(stride=[1, 64], layout=pl.TensorLayout.DN),
                ] = pl.tensor.view(mem, layout=pl.TensorLayout.DN)
                idx_tile: pl.Tile[[1, 16], pl.INT32] = pl.load(idx, [0, 0], [1, 16])
                gathered: pl.Tile[[16, 32], pl.FP16] = pl.tile.mgather(mem_dn, idx_tile, coalesce="row")
                pl.store(gathered, [0, 0], out)

        with pytest.raises(ValueError, match="requires an ND source tensor"):
            self._generate_mlir(Prog)

    def test_mgather_emits_nondefault_out_of_bounds_mode(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                mem: pl.Tensor[[64, 32], pl.FP32],
                idx: pl.Tensor[[1, 16], pl.INT32],
                out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
            ) -> pl.Tensor[[16, 32], pl.FP32]:
                idx_tile: pl.Tile[[1, 16], pl.INT32] = pl.load(idx, [0, 0], [1, 16])
                gathered: pl.Tile[[16, 32], pl.FP32] = pl.tile.mgather(
                    mem, idx_tile, coalesce="row", gather_oob="zero"
                )
                return pl.store(gathered, [0, 0], out)

        mlir = self._generate_mlir(Prog)
        mem_type = "!pto.partition_tensor_view<64x32xf32>"
        self._assert_partition_view(mlir, result="%mem_pview", source="%mem_view", result_type=mem_type)
        self._assert_mgather(
            mlir,
            operands=["%mem_pview", "%idx_tile"],
            operand_types=[mem_type, self._alloc_tile_type(mlir, "%idx_tile")],
            result="%gathered",
            result_type=self._alloc_tile_type(mlir, "%gathered"),
            attributes=("coalesce = #pto<coalesce row>, gatherOob = #pto<gather_oob zero>"),
        )

    def test_mgather_mat_row_emits_gm_index_partition(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                mem: pl.Tensor[[64, 32], pl.FP16],
                idx: pl.Tensor[[1, 16], pl.INT32],
                eye: pl.Tensor[[16, 16], pl.FP16],
                out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
            ) -> pl.Tensor[[16, 32], pl.FP32]:
                gathered: pl.Tile[[16, 32], pl.FP16] = pl.tile.mgather(
                    mem,
                    idx,
                    coalesce="row",
                    gather_oob="zero",
                    target_memory=pl.MemorySpace.Mat,
                    valid_shape=[9, 21],
                )
                eye_tile: pl.Tile[[16, 16], pl.FP16] = pl.load(
                    eye,
                    [0, 0],
                    [16, 16],
                    valid_shape=[16, 9],
                    target_memory=pl.MemorySpace.Mat,
                )
                product: pl.Tile[[16, 32], pl.FP32] = pl.matmul(eye_tile, gathered)
                return pl.store(product, [0, 0], out)

        mlir = self._generate_mlir(Prog)
        mem_type = "!pto.partition_tensor_view<64x32xf16>"
        idx_type = "!pto.partition_tensor_view<1x16xi32>"
        self._assert_partition_view(mlir, result="%mem_pview", source="%mem_view", result_type=mem_type)
        self._assert_partition_view(mlir, result="%idx_pview", source="%idx_view", result_type=idx_type)
        self._assert_mgather(
            mlir,
            operands=["%mem_pview", "%idx_pview"],
            operand_types=[mem_type, idx_type],
            result="%gathered",
            result_type=self._alloc_tile_type(mlir, "%gathered"),
            attributes=("coalesce = #pto<coalesce row>, gatherOob = #pto<gather_oob zero>"),
        )
        gathered_alloc = next(
            line for line in mlir.splitlines() if "pto.alloc_tile" in line and "%gathered" in line
        )
        assert "loc=mat" in self._alloc_tile_type(mlir, "%gathered")
        assert "valid_row = %c9_index" in gathered_alloc
        assert "valid_col = %c21_index" in gathered_alloc

    @pytest.mark.parametrize(
        ("dtype", "dtype_text"),
        [
            (pl.FP8E4M3FN, "f8E4M3FN"),
            (pl.FP8E5M2, "f8E5M2"),
            (pl.HF8, "!pto.hif8"),
        ],
    )
    def test_mgather_a5_low_precision_reaches_mat_codegen(self, dtype, dtype_text):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                mem: pl.Tensor[[64, 32], dtype],
                idx: pl.Tensor[[1, 32], pl.INT32],
                # K = 32, not 16: an 8-bit Mat tile's column box holds
                # 32 bytes / 1 byte = 32 elements, so a 16-column operand is a
                # partial box with no address. This operand is scaffolding for
                # the mgather under test, so it takes the legal K.
                eye: pl.Tensor[[32, 32], dtype],
                out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                gathered: pl.Tile[[32, 32], dtype] = pl.tile.mgather(
                    mem,
                    idx,
                    target_memory=pl.MemorySpace.Mat,
                )
                eye_tile: pl.Tile[[32, 32], dtype] = pl.load(
                    eye, [0, 0], [32, 32], target_memory=pl.MemorySpace.Mat
                )
                product: pl.Tile[[32, 32], pl.FP32] = pl.matmul(eye_tile, gathered)
                return pl.store(product, [0, 0], out)

        mlir = self._generate_mlir(Prog, BackendType.Ascend950)
        mem_type = f"!pto.partition_tensor_view<64x32x{dtype_text}>"
        idx_type = "!pto.partition_tensor_view<1x32xi32>"
        self._assert_partition_view(mlir, result="%mem_pview", source="%mem_view", result_type=mem_type)
        self._assert_partition_view(mlir, result="%idx_pview", source="%idx_view", result_type=idx_type)
        gathered_type = self._alloc_tile_type(mlir, "%gathered")
        assert "loc=mat" in gathered_type
        self._assert_mgather(
            mlir,
            operands=["%mem_pview", "%idx_pview"],
            operand_types=[mem_type, idx_type],
            result="%gathered",
            result_type=gathered_type,
            attributes="coalesce = #pto<coalesce row>",
        )

    @pytest.mark.parametrize(
        ("dtype", "dtype_text"),
        [
            (pl.FP8E4M3FN, "f8E4M3FN"),
            (pl.FP8E5M2, "f8E5M2"),
            (pl.HF8, "!pto.hif8"),
        ],
    )
    def test_mgather_a5_low_precision_reaches_mat_elem_codegen(self, dtype, dtype_text):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                mem: pl.Tensor[[512], dtype],
                idx: pl.Tensor[[16, 32], pl.INT32],
                scratch: pl.Tensor[[512], dtype],
                out: pl.Out[pl.Tensor[[16, 32], dtype]],
            ) -> pl.Tensor[[16, 32], dtype]:
                gathered: pl.Tile[[16, 32], dtype] = pl.tile.mgather(
                    mem,
                    idx,
                    coalesce="elem",
                    target_memory=pl.MemorySpace.Mat,
                    scratch=scratch,
                )
                gathered_vec: pl.Tile[[16, 32], dtype] = pl.move(gathered, target_memory=pl.MemorySpace.Vec)
                return pl.store(gathered_vec, [0, 0], out)

        mlir = self._generate_mlir(Prog, BackendType.Ascend950)
        mem_type = f"!pto.partition_tensor_view<512x{dtype_text}>"
        idx_type = "!pto.partition_tensor_view<16x32xi32>"
        scratch_type = mem_type
        self._assert_partition_view(mlir, result="%mem_pview", source="%mem_view", result_type=mem_type)
        self._assert_partition_view(mlir, result="%idx_pview", source="%idx_view", result_type=idx_type)
        self._assert_partition_view(
            mlir,
            result="%scratch_pview",
            source="%scratch_view",
            result_type=scratch_type,
        )
        gathered_type = self._alloc_tile_type(mlir, "%gathered")
        assert "loc=mat" in gathered_type
        self._assert_mgather(
            mlir,
            operands=["%mem_pview", "%idx_pview", "%scratch_pview"],
            operand_types=[mem_type, idx_type, scratch_type],
            result="%gathered",
            result_type=gathered_type,
            attributes="coalesce = #pto<coalesce elem>",
        )

    @pytest.mark.parametrize("dtype", [pl.FP8E4M3FN, pl.FP8E5M2, pl.HF8])
    def test_mgather_rejects_a5_only_dtypes_on_a2a3(self, dtype):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                mem: pl.Tensor[[64, 32], dtype],
                idx: pl.Tensor[[1, 16], pl.INT32],
                eye: pl.Tensor[[16, 16], dtype],
                out: pl.Tensor[[16, 32], pl.FP32],
            ):
                gathered: pl.Tile[[16, 32], dtype] = pl.tile.mgather(
                    mem, idx, target_memory=pl.MemorySpace.Mat
                )
                eye_tile: pl.Tile[[16, 16], dtype] = pl.load(
                    eye, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat
                )
                product: pl.Tile[[16, 32], pl.FP32] = pl.matmul(eye_tile, gathered)
                pl.store(product, [0, 0], out)

        with pytest.raises(ValueError, match="not supported on the 'a2a3' backend"):
            self._generate_mlir(Prog)

    def test_mgather_mat_elem_emits_gm_scratch_partition(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                mem: pl.Tensor[[256], pl.FP16],
                idx: pl.Tensor[[16, 16], pl.INT32],
                scratch: pl.Tensor[[256], pl.FP16],
                eye: pl.Tensor[[16, 16], pl.FP16],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                gathered: pl.Tile[[16, 16], pl.FP16] = pl.tile.mgather(
                    mem,
                    idx,
                    coalesce="elem",
                    gather_oob="wrap",
                    target_memory=pl.MemorySpace.Mat,
                    scratch=scratch,
                )
                eye_tile: pl.Tile[[16, 16], pl.FP16] = pl.load(
                    eye, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat
                )
                product: pl.Tile[[16, 16], pl.FP32] = pl.matmul(eye_tile, gathered)
                return pl.store(product, [0, 0], out)

        mlir = self._generate_mlir(Prog)
        mem_type = "!pto.partition_tensor_view<256xf16>"
        idx_type = "!pto.partition_tensor_view<16x16xi32>"
        scratch_type = "!pto.partition_tensor_view<256xf16>"
        self._assert_partition_view(mlir, result="%mem_pview", source="%mem_view", result_type=mem_type)
        self._assert_partition_view(mlir, result="%idx_pview", source="%idx_view", result_type=idx_type)
        self._assert_partition_view(
            mlir,
            result="%scratch_pview",
            source="%scratch_view",
            result_type=scratch_type,
        )
        gathered_type = self._alloc_tile_type(mlir, "%gathered")
        assert "loc=mat" in gathered_type
        self._assert_mgather(
            mlir,
            operands=["%mem_pview", "%idx_pview", "%scratch_pview"],
            operand_types=[mem_type, idx_type, scratch_type],
            result="%gathered",
            result_type=gathered_type,
            attributes=("coalesce = #pto<coalesce elem>, gatherOob = #pto<gather_oob wrap>"),
        )

    def test_mgather_mat_elem_rejects_overlapping_scratch_view(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                mem: pl.Tensor[[16, 16], pl.FP16],
                idx: pl.Tensor[[16, 16], pl.INT32],
                eye: pl.Tensor[[16, 16], pl.FP16],
                out: pl.Tensor[[16, 16], pl.FP32],
            ):
                scratch: pl.Tensor[[256], pl.FP16] = pl.tensor.view(mem, [256])
                gathered: pl.Tile[[16, 16], pl.FP16] = pl.tile.mgather(
                    mem,
                    idx,
                    coalesce="elem",
                    target_memory=pl.MemorySpace.Mat,
                    scratch=scratch,
                )
                eye_tile: pl.Tile[[16, 16], pl.FP16] = pl.load(
                    eye, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat
                )
                product: pl.Tile[[16, 16], pl.FP32] = pl.matmul(eye_tile, gathered)
                pl.store(product, [0, 0], out)

        with pytest.raises(ValueError, match="scratch must not overlap mem"):
            self._generate_mlir(Prog)

    def test_mgather_mat_elem_rejects_scratch_view_overlapping_idx(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                mem: pl.Tensor[[256], pl.INT32],
                idx: pl.Tensor[[16, 16], pl.INT32],
                out: pl.Tensor[[16, 16], pl.INT32],
            ):
                scratch: pl.Tensor[[256], pl.INT32] = pl.tensor.view(idx, [256])
                gathered: pl.Tile[[16, 16], pl.INT32] = pl.tile.mgather(
                    mem,
                    idx,
                    coalesce="elem",
                    target_memory=pl.MemorySpace.Mat,
                    scratch=scratch,
                )
                gathered_vec: pl.Tile[[16, 16], pl.INT32] = pl.move(
                    gathered, target_memory=pl.MemorySpace.Vec
                )
                pl.store(gathered_vec, [0, 0], out)

        with pytest.raises(ValueError, match="scratch must not overlap idx"):
            self._generate_mlir(Prog)


class TestA5MixedFp8MatmulCodegen:
    """`pto.tmatmul` family with the A5 mixed FP8 operand pairs.

    PTOAS v0.74 accepts any (E4M3FN | E5M2) operand pair and HiF8 x HiF8
    with an f32 destination on A5 (`verifyMatmulTypeTriple`). The
    operand dtypes therefore have to reach the emitted instruction unchanged, and
    the target-dependent half of the contract is enforced at codegen.

    Physical K is 64: an 8-bit Left/Right box packs 32 bytes along K, so K must be
    a multiple of 32.
    """

    # (lhs, rhs) -> emitted PTOAS dtype spellings
    _A5_PAIRS = [
        (pl.FP8E4M3FN, pl.FP8E4M3FN, "f8E4M3FN", "f8E4M3FN"),
        (pl.FP8E4M3FN, pl.FP8E5M2, "f8E4M3FN", "f8E5M2"),
        (pl.FP8E5M2, pl.FP8E4M3FN, "f8E5M2", "f8E4M3FN"),
        (pl.FP8E5M2, pl.FP8E5M2, "f8E5M2", "f8E5M2"),
        (pl.HF8, pl.HF8, "!pto.hif8", "!pto.hif8"),
    ]

    def _generate_mlir(self, program_cls, backend_type=BackendType.Ascend950) -> str:
        backend.reset_for_testing()
        backend.set_backend_type(backend_type)
        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        optimized = pm.run_passes(program_cls)
        codegen_instance = codegen.PTOCodegen()
        funcs = list(optimized.functions.values())
        assert funcs, "Program has no functions"
        single = ir.Program([funcs[0]], funcs[0].name, optimized.span)
        return codegen_instance.generate(single)

    @staticmethod
    def _matmul_program(lhs_dtype, rhs_dtype, form):
        """One kernel per matmul form, sharing the mixed FP8 operand pair.

        The form is selected here, outside the kernel bodies: a `str` closure
        variable is not a type the DSL parser can capture.
        """
        if form == "base":

            @pl.program
            class Base:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    a: pl.Tensor[[32, 64], lhs_dtype],
                    b: pl.Tensor[[64, 32], rhs_dtype],
                    out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
                ) -> pl.Tensor[[32, 32], pl.FP32]:
                    lhs: pl.Tile[[32, 64], lhs_dtype] = pl.load(
                        a, [0, 0], [32, 64], target_memory=pl.MemorySpace.Mat
                    )
                    rhs: pl.Tile[[64, 32], rhs_dtype] = pl.load(
                        b, [0, 0], [64, 32], target_memory=pl.MemorySpace.Mat
                    )
                    product: pl.Tile[[32, 32], pl.FP32] = pl.tile.matmul(lhs, rhs)
                    return pl.store(product, [0, 0], out)

            return Base

        if form == "acc":

            @pl.program
            class Acc:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    a: pl.Tensor[[32, 64], lhs_dtype],
                    b: pl.Tensor[[64, 32], rhs_dtype],
                    out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
                ) -> pl.Tensor[[32, 32], pl.FP32]:
                    lhs: pl.Tile[[32, 64], lhs_dtype] = pl.load(
                        a, [0, 0], [32, 64], target_memory=pl.MemorySpace.Mat
                    )
                    rhs: pl.Tile[[64, 32], rhs_dtype] = pl.load(
                        b, [0, 0], [64, 32], target_memory=pl.MemorySpace.Mat
                    )
                    seed: pl.Tile[[32, 32], pl.FP32] = pl.tile.matmul(lhs, rhs)
                    product: pl.Tile[[32, 32], pl.FP32] = pl.tile.matmul_acc(seed, lhs, rhs)
                    return pl.store(product, [0, 0], out)

            return Acc

        @pl.program
        class Bias:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[32, 64], lhs_dtype],
                b: pl.Tensor[[64, 32], rhs_dtype],
                bias: pl.Tensor[[1, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> pl.Tensor[[32, 32], pl.FP32]:
                lhs: pl.Tile[[32, 64], lhs_dtype] = pl.load(
                    a, [0, 0], [32, 64], target_memory=pl.MemorySpace.Mat
                )
                rhs: pl.Tile[[64, 32], rhs_dtype] = pl.load(
                    b, [0, 0], [64, 32], target_memory=pl.MemorySpace.Mat
                )
                bias_tile: pl.Tile[[1, 32], pl.FP32] = pl.load(
                    bias, [0, 0], [1, 32], target_memory=pl.MemorySpace.Mat
                )
                product: pl.Tile[[32, 32], pl.FP32] = pl.tile.matmul_bias(lhs, rhs, bias_tile)
                return pl.store(product, [0, 0], out)

        return Bias

    @pytest.mark.parametrize("lhs_dtype,rhs_dtype,lhs_text,rhs_text", _A5_PAIRS)
    @pytest.mark.parametrize(
        "form,pto_op", [("base", "pto.tmatmul "), ("acc", "pto.tmatmul.acc"), ("bias", "pto.tmatmul.bias")]
    )
    def test_mixed_fp8_operand_dtypes_reach_the_instruction(
        self, lhs_dtype, rhs_dtype, lhs_text, rhs_text, form, pto_op
    ):
        mlir = self._generate_mlir(self._matmul_program(lhs_dtype, rhs_dtype, form))
        line = next(line for line in mlir.splitlines() if pto_op in line)
        # Each operand keeps its own dtype: the lhs box is col_major/row_major in
        # left, the rhs row_major/col_major in right, and dst is the f32 Acc tile.
        assert f"loc=left, dtype={lhs_text}" in line
        assert f"loc=right, dtype={rhs_text}" in line
        assert "loc=acc, dtype=f32" in line

    @pytest.mark.parametrize("lhs_dtype,rhs_dtype,lhs_text,rhs_text", _A5_PAIRS)
    @pytest.mark.parametrize(
        "form,isa_macro",
        [("base", "TMATMUL("), ("acc", "TMATMUL_ACC("), ("bias", "TMATMUL_BIAS(")],
    )
    def test_mixed_fp8_matmul_compiles_with_native_ptoas(
        self, tmp_path, lhs_dtype, rhs_dtype, lhs_text, rhs_text, form, isa_macro
    ):
        """The real assembler, not just our own expectation of it, accepts the pair."""
        mlir = self._generate_mlir(self._matmul_program(lhs_dtype, rhs_dtype, form))
        if find_ptoas_binary() is None:
            pytest.skip("PTOAS is not available")
        cpp = pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))
        assert isa_macro in cpp

    @pytest.mark.parametrize("form", ["base", "acc", "bias"])
    def test_mixed_fp8_matmul_is_rejected_on_a2a3(self, form):
        """A2/A3 has no FP8 Cube operand, so the pair must fail before PTOAS."""
        with pytest.raises(ValueError, match="not supported on the 'a2a3' backend"):
            self._generate_mlir(self._matmul_program(pl.FP8E4M3FN, pl.FP8E5M2, form), BackendType.Ascend910)


class TestA5GemvCodegen:
    """`pto.tgemv` family on A5: the FP8 / HF8 operand pairs and the Acc bridge.

    GEMV is the `M == 1` Cube matmul and shares its operand-pair contract: all
    three `pto.tgemv*` ops verify element types through PTOAS v0.72's
    `verifyMatmulTypeTriple` (reached via `verifyMatmulOrGemv` for
    `pto.tgemv`/`.acc` and `verifyMatBiasCommon` for `.bias`), and their a5
    TileLib templates carry the matmul `MATMUL_*_DTYPES` signature lists. So the
    operand dtypes must reach the emitted instruction unchanged, and the
    target-dependent half of the contract is enforced at codegen.

    The wide dtypes ride along on purpose. Until the static-valid Acc bridge
    (`EmitStaticValidGemvAccView`) landed, PTOAS v0.72 rejected *every* ordinary
    `pto.tgemv*` for a5 at *every* dtype -- `verifyGemvTileOperandsA5` chains into
    `verifyMatTileOperandsA2A3`, whose "static matmul tile shapes lhs[M,K],
    rhs[K,N], and dst[M,N]" rule reads `getMatmulLogicalShapeVec`, which falls
    back to the physical extent when the type's valid is dynamic, and a GEMV dst
    is a 16-row Acc box. So FP16 / FP32 / INT8 are the regression guard for the
    bridge itself, not just context for the new pairs.

    Physical K is 128: an 8-bit Left/Right box packs 32 bytes along K, so K must
    be a multiple of 32.
    """

    # (lhs, rhs) -> emitted PTOAS dtype spellings. HF8 pairs only with itself.
    _FP8_PAIRS = [
        (pl.FP8E4M3FN, pl.FP8E4M3FN, "f8E4M3FN", "f8E4M3FN"),
        (pl.FP8E4M3FN, pl.FP8E5M2, "f8E4M3FN", "f8E5M2"),
        (pl.FP8E5M2, pl.FP8E4M3FN, "f8E5M2", "f8E4M3FN"),
        (pl.FP8E5M2, pl.FP8E5M2, "f8E5M2", "f8E5M2"),
        # HF8 lowers to the PTOAS dialect type `!pto.hif8`, not a bare MLIR f8.
        (pl.HF8, pl.HF8, "!pto.hif8", "!pto.hif8"),
    ]

    # The pairs A5 always had. INT8 accumulates in INT32, so it carries its own
    # output dtype; the rest accumulate in FP32.
    _WIDE_PAIRS = [
        (pl.FP16, pl.FP32, "f16"),
        (pl.BF16, pl.FP32, "bf16"),
        (pl.FP32, pl.FP32, "f32"),
        (pl.INT8, pl.INT32, "i8"),
    ]

    def _generate_mlir(self, program_cls, backend_type=BackendType.Ascend950) -> str:
        backend.reset_for_testing()
        backend.set_backend_type(backend_type)
        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        optimized = pm.run_passes(program_cls)
        codegen_instance = codegen.PTOCodegen()
        funcs = list(optimized.functions.values())
        assert funcs, "Program has no functions"
        single = ir.Program([funcs[0]], funcs[0].name, optimized.span)
        return codegen_instance.generate(single)

    @staticmethod
    def _gemv_program(lhs_dtype, rhs_dtype, form, out_dtype=None):
        """One kernel per GEMV form, sharing the operand pair.

        The form is selected here, outside the kernel bodies: a `str` closure
        variable is not a type the DSL parser can capture.
        """
        # The single-row Mat-to-Left transfer copies a complete 512-byte block.
        k = 512 // lhs_dtype.get_byte()
        odt = out_dtype or pl.FP32
        if form == "base":

            @pl.program
            class Base:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    a: pl.Tensor[[1, k], lhs_dtype],
                    b: pl.Tensor[[k, 64], rhs_dtype],
                    out: pl.Out[pl.Tensor[[1, 64], odt]],
                ) -> pl.Tensor[[1, 64], odt]:
                    lhs = pl.load(a, [0, 0], [1, k], target_memory=pl.MemorySpace.Mat)
                    rhs = pl.load(b, [0, 0], [k, 64], target_memory=pl.MemorySpace.Mat)
                    product = pl.tile.gemv(lhs, rhs)
                    return pl.store(product, [0, 0], out)

            return Base

        if form == "acc":

            @pl.program
            class Acc:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(
                    self,
                    a: pl.Tensor[[1, k], lhs_dtype],
                    b: pl.Tensor[[k, 64], rhs_dtype],
                    out: pl.Out[pl.Tensor[[1, 64], odt]],
                ) -> pl.Tensor[[1, 64], odt]:
                    lhs = pl.load(a, [0, 0], [1, k], target_memory=pl.MemorySpace.Mat)
                    rhs = pl.load(b, [0, 0], [k, 64], target_memory=pl.MemorySpace.Mat)
                    seed = pl.tile.gemv(lhs, rhs)
                    product = pl.tile.gemv_acc(seed, lhs, rhs)
                    return pl.store(product, [0, 0], out)

            return Acc

        @pl.program
        class Bias:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[1, k], lhs_dtype],
                b: pl.Tensor[[k, 64], rhs_dtype],
                bias: pl.Tensor[[1, 64], odt],
                out: pl.Out[pl.Tensor[[1, 64], odt]],
            ) -> pl.Tensor[[1, 64], odt]:
                lhs = pl.load(a, [0, 0], [1, k], target_memory=pl.MemorySpace.Mat)
                rhs = pl.load(b, [0, 0], [k, 64], target_memory=pl.MemorySpace.Mat)
                bias_tile = pl.load(bias, [0, 0], [1, 64], target_memory=pl.MemorySpace.Mat)
                product = pl.tile.gemv_bias(lhs, rhs, bias_tile)
                return pl.store(product, [0, 0], out)

        return Bias

    _FORMS = [
        ("base", "pto.tgemv ", "TGEMV("),
        ("acc", "pto.tgemv.acc", "TGEMV_ACC("),
        ("bias", "pto.tgemv.bias", "TGEMV_BIAS("),
    ]

    @pytest.mark.parametrize(("lhs_dtype", "rhs_dtype", "lhs_text", "rhs_text"), _FP8_PAIRS)
    @pytest.mark.parametrize(("form", "pto_op", "isa_macro"), _FORMS)
    def test_fp8_operand_dtypes_reach_the_instruction(
        self, lhs_dtype, rhs_dtype, lhs_text, rhs_text, form, pto_op, isa_macro
    ):
        mlir = self._generate_mlir(self._gemv_program(lhs_dtype, rhs_dtype, form))
        line = next(line for line in mlir.splitlines() if pto_op in line)
        # Each operand keeps its own dtype: the lhs row vector in left, the rhs
        # matrix in right, and dst is the f32 Acc tile GEMV always produces.
        assert f"loc=left, dtype={lhs_text}" in line
        assert f"loc=right, dtype={rhs_text}" in line
        assert "loc=acc, dtype=f32" in line

    @pytest.mark.parametrize(("lhs_dtype", "rhs_dtype", "lhs_text", "rhs_text"), _FP8_PAIRS)
    @pytest.mark.parametrize(("form", "pto_op", "isa_macro"), _FORMS)
    def test_fp8_gemv_compiles_with_native_ptoas(
        self, tmp_path, lhs_dtype, rhs_dtype, lhs_text, rhs_text, form, pto_op, isa_macro
    ):
        """The real assembler, not just our own expectation of it, accepts the pair."""
        mlir = self._generate_mlir(self._gemv_program(lhs_dtype, rhs_dtype, form))
        if find_ptoas_binary() is None:
            pytest.skip("PTOAS is not available")
        cpp = pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))
        assert isa_macro in cpp

    @pytest.mark.parametrize(("dtype", "out_dtype", "dtype_text"), _WIDE_PAIRS)
    @pytest.mark.parametrize(("form", "pto_op", "isa_macro"), _FORMS)
    def test_wide_gemv_compiles_with_native_ptoas(
        self, tmp_path, dtype, out_dtype, dtype_text, form, pto_op, isa_macro
    ):
        """The dtypes A5 always had, which the Acc bridge unblocked along with the new ones.

        Before `EmitStaticValidGemvAccView`, every one of these was rejected by
        PTOAS v0.72 for a5 with "expects static matmul tile shapes lhs[M,K],
        rhs[K,N], and dst[M,N]" -- the same message the FP8 pairs got, because the
        trigger is the 16-row dst Acc box and not the operand dtype.
        """
        mlir = self._generate_mlir(self._gemv_program(dtype, dtype, form, out_dtype))
        line = next(line for line in mlir.splitlines() if pto_op in line)
        assert f"loc=left, dtype={dtype_text}" in line
        assert f"loc=right, dtype={dtype_text}" in line
        if find_ptoas_binary() is None:
            pytest.skip("PTOAS is not available")
        cpp = pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))
        assert isa_macro in cpp

    @staticmethod
    def _captured(pattern: str, text: str) -> str:
        """First capture group of `pattern` in `text`, or fail naming both.

        `re.search` returns `Match | None`, so an unchecked `.group(1)` is both a
        pyright error and a bad failure message: when the emitted shape changes,
        the test should say which pattern stopped matching, not raise
        AttributeError on None.
        """
        match = re.search(pattern, text)
        assert match, f"no match for {pattern!r} in:\n{text}"
        return match.group(1)

    @pytest.mark.parametrize(("form", "pto_op", "isa_macro"), _FORMS)
    def test_a5_gemv_retypes_the_accumulator_through_a_treshape(self, form, pto_op, isa_macro):
        """The bridge itself: a static-valid Acc view, used only by the instruction.

        The accumulator's own `pto.alloc_tile` keeps the generic dynamic-valid
        type (`v_row=?`, live extent in the `valid_row` operand), and the
        downstream `pto.tstore` keeps reading that original SSA. Only the GEMV's
        `outs()` -- and, for `.acc`, its `ins()` accumulator, which must stay the
        same SSA as `outs()` -- sees the re-typed `pto.treshape` view.
        """
        mlir = self._generate_mlir(self._gemv_program(pl.FP8E4M3FN, pl.FP8E5M2, form))
        gemv = next(line for line in mlir.splitlines() if pto_op in line)
        # The view named in outs() is the one this instruction uses. `.acc` emits
        # two gemv instructions, each with its own view, so pick by the SSA the
        # instruction under test actually references rather than by temp name
        # (`NewNamedTemp` falls back to `%<n>` once a hint is taken).
        view_ssa = self._captured(r"outs\((%[\w.$]+)", gemv)
        view = next(
            line for line in mlir.splitlines() if line.lstrip().startswith(f"{view_ssa} = pto.treshape")
        )
        src_ty, dst_ty = view.split(" -> ")
        assert "loc=acc" in src_ty and "v_row=?" in src_ty, "the view's SOURCE is the dynamic-valid Acc tile"
        assert "v_row=1" in dst_ty, "the view's RESULT states the single valid row"
        # The physical box is unchanged -- this re-types, it does not re-shape.
        assert "rows=16, cols=64" in src_ty and "rows=16, cols=64" in dst_ty

        acc_ssa = self._captured(r"pto\.treshape (%[\w.$]+)", view)
        if form == "acc":
            # ins() acc_in and outs() dst must stay the same SSA value.
            assert gemv.split("ins(")[1].startswith(view_ssa)
        store = next(line for line in mlir.splitlines() if "pto.tstore" in line)
        assert acc_ssa in store, "the store must keep reading the original accumulator SSA"
        assert view_ssa not in store.split("outs(")[0], "the store must not read through the view"

    @pytest.mark.parametrize(("form", "pto_op", "isa_macro"), _FORMS)
    def test_a2a3_gemv_keeps_the_dynamic_valid_accumulator(self, form, pto_op, isa_macro):
        """A2/A3 must be untouched: it reaches `verifyGemvValidShapes`, which compares
        valid rows only, so a dynamic-valid Acc type was never a problem there and the
        bridge must not fire."""
        mlir = self._generate_mlir(self._gemv_program(pl.FP16, pl.FP16, form), BackendType.Ascend910)
        assert not [ln for ln in mlir.splitlines() if "pto.treshape" in ln and "loc=acc" in ln]
        gemv = next(line for line in mlir.splitlines() if pto_op in line)
        assert "loc=acc, dtype=f32, rows=16, cols=64, v_row=?" in gemv.split("outs(")[1]

    def test_a5_gemv_static_n_tail(self, tmp_path):
        """The Right and Acc descriptors agree on the 40 active columns."""

        @pl.program
        class NarrowN:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[1, 512], pl.FP8E4M3FN],
                b: pl.Tensor[[512, 64], pl.FP8E5M2],
                out: pl.Out[pl.Tensor[[1, 40], pl.FP32]],
            ) -> pl.Tensor[[1, 40], pl.FP32]:
                lhs = pl.load(a, [0, 0], [1, 512], target_memory=pl.MemorySpace.Mat)
                rhs = pl.load(
                    b,
                    [0, 0],
                    [512, 64],
                    valid_shape=[512, 40],
                    target_memory=pl.MemorySpace.Mat,
                    clamp=True,
                )
                return pl.store(pl.tile.gemv(lhs, rhs), [0, 0], out)

        mlir = self._generate_mlir(NarrowN)
        gemv = next(line for line in mlir.splitlines() if "pto.tgemv " in line)
        assert "v_row=512, v_col=40" in gemv.split("outs(")[0]
        assert "v_row=1, v_col=40" in gemv.split("outs(")[1]
        if find_ptoas_binary() is not None:
            assert "TGEMV(" in pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))

    @pytest.mark.parametrize("active_k", [64, 128])
    def test_a5_gemv_preserves_updated_operand_validity(self, tmp_path, active_k):
        # Both old aliases still have typed K=128. The same live descriptors
        # were subsequently narrowed, so the instruction must see the update.
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, out: pl.Out[pl.Tensor[[1, 64], pl.FP32]]):
                left = pl.tile.create([1, 256], pl.FP16, target_memory=pl.Mem.Left)
                right = pl.tile.create([256, 64], pl.FP16, target_memory=pl.Mem.Right)
                a = pl.tile.set_validshape(left, 1, 128)
                b = pl.tile.set_validshape(right, 128, 64)
                pl.tile.set_validshape(a, 1, active_k)
                pl.tile.set_validshape(b, active_k, 64)
                pl.store(pl.tile.gemv(a, b), [0, 0], out)

        mlir = self._generate_mlir(Program)
        gemv = next(line for line in mlir.splitlines() if "pto.tgemv " in line)
        assert f"v_row=1, v_col={active_k}" in gemv.split("outs(")[0]
        assert f"v_row={active_k}, v_col=64" in gemv.split("outs(")[0]
        if find_ptoas_binary() is not None:
            assert "TGEMV(" in pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))

    def test_a5_gemv_uses_live_validity_at_control_flow_join(self):
        # Different updates reach the same handle through the two branches.
        # A static re-view would replace one of those runtime extents with the
        # original K=128. Keep its live descriptor even if PTOAS cannot yet
        # verify every genuinely dynamic GEMV configuration.
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, take_tail: pl.Scalar[pl.BOOL], out: pl.Out[pl.Tensor[[1, 64], pl.FP32]]):
                left = pl.tile.create([1, 256], pl.FP16, target_memory=pl.Mem.Left)
                right = pl.tile.create([256, 64], pl.FP16, target_memory=pl.Mem.Right)
                a = pl.tile.set_validshape(left, 1, 128)
                b = pl.tile.set_validshape(right, 128, 64)
                if take_tail:
                    pl.tile.set_validshape(a, 1, 64)
                    pl.tile.set_validshape(b, 64, 64)
                pl.store(pl.tile.gemv(a, b), [0, 0], out)

        mlir = self._generate_mlir(Program)
        gemv = next(line for line in mlir.splitlines() if "pto.tgemv " in line)
        inputs = gemv.split("outs(")[0]
        assert "gemv_operand_view" not in inputs
        assert inputs.count("v_row=?, v_col=?") >= 2
        assert "pto.get_validshape" in mlir
        assert "MAD operands require matching valid K" in mlir

    @pytest.mark.parametrize("active_k", [64, 128])
    def test_cube_instruction_reads_current_descriptor_k(self, tmp_path, active_k):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, k: pl.Scalar[pl.INDEX], out: pl.Out[pl.Tensor[[16, 32], pl.FP32]]):
                left = pl.tile.create([16, 128], pl.FP16, target_memory=pl.Mem.Left)
                right = pl.tile.create([128, 32], pl.FP16, target_memory=pl.Mem.Right)
                a = pl.tile.set_validshape(left, 16, 64)
                b = pl.tile.set_validshape(right, k, 32)
                pl.tile.set_validshape(a, 16, active_k)
                pl.store(pl.tile.matmul(a, b), [0, 0], out)

        mlir = self._generate_mlir(Program)
        assert "MAD operands require matching valid K" in mlir
        # The K-equality guard uses the precise reaching update, even when
        # the argument remains the earlier alias.
        assert re.search(rf"arith.cmpi eq, .*%c{active_k}_index", mlir)
        if find_ptoas_binary() is not None:
            cpp = pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))
            assert "TMATMUL(" in cpp
            assert "__builtin_trap();" in cpp and "trap();" in cpp.split("#else", 1)[1]
            assert "DEBUG_CHECK(" not in cpp

    @pytest.mark.parametrize("form", ["base", "acc", "bias"])
    def test_fp8_gemv_is_rejected_on_a2a3(self, form):
        """A2/A3 has no FP8 Cube operand, so the pair must fail before PTOAS."""
        with pytest.raises(ValueError, match="not supported on the 'a2a3' backend"):
            self._generate_mlir(self._gemv_program(pl.FP8E4M3FN, pl.FP8E5M2, form), BackendType.Ascend910)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
