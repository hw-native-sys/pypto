# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
Runtime tests for dynamic shape kernels using the PyPTO frontend with PTO backend.

Dynamic shape scenarios:
- Dynamic M×N tensor shape dims: trailing index args in codegen, resolved at runtime
  from the concrete input tensors passed by the orchestration function.
- Static R×C tensors with M, N scalar valid_shape: shape baked in via closure
  variables captured by @pl.function; M and N read via pl.tensor.dim.
- Dynamic M dim with scf.for loop (step=2, tile rows=2): col count from shape param.
- A runtime row count with a partial final tile or an empty loop, on Tile and Buffer paths.

All tests use OptimizationStrategy.Default and run across all PLATFORMS.
"""

# DSL function bodies are parsed as AST, not executed — suppress pyright errors
# from type-checking annotations that reference module-level DynVar names.
# pyright: reportUndefinedVariable=false

from typing import Any

import pypto.language as pl
import pytest
import torch
from harness import st
from harness.core.harness import PLATFORMS, DataType, PTOTestCase, TensorSpec
from pypto.runtime.runner import RunConfig

M = pl.dynamic("M")
N = pl.dynamic("N")

_SHAPES = [(128, 128)]


class DynShapeAddTestCase(PTOTestCase):
    """Test add kernel with fully dynamic M×N tensor shapes.

    Shape (rows, cols) is provided at construction time. The orchestration
    binds M=rows, N=cols by passing concrete tensors of that size.
    Expected result: c = a + b over the full rows×cols tile.
    """

    __test__ = False

    def __init__(
        self,
        shape: tuple[int, int],
        *,
        platform: str | None = None,
        config: RunConfig | None = None,
    ):
        super().__init__(config, platform=platform)
        self._rows, self._cols = shape

    def get_name(self) -> str:
        return f"dyn_shape_add_{self._rows}x{self._cols}"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [self._rows, self._cols], DataType.FP32, init_value=2.0),
            TensorSpec("b", [self._rows, self._cols], DataType.FP32, init_value=3.0),
            TensorSpec("c", [self._rows, self._cols], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        rows = self._rows
        cols = self._cols

        @pl.program
        class DynShapeAddProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def add_kernel(
                self,
                a: pl.Tensor[[M, N], pl.FP32],
                b: pl.Tensor[[M, N], pl.FP32],
                c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                """Add two dynamic-shape tensors element-wise."""
                a_tile = pl.load(a, [0, 0], [rows, cols], target_memory=pl.MemorySpace.Vec)
                b_tile = pl.load(b, [0, 0], [rows, cols])
                result = pl.add(a_tile, b_tile)
                out = pl.store(result, [0, 0], c)
                return out

            @pl.function(type=pl.FunctionType.Orchestration)
            def orchestrator(
                self,
                a: pl.Tensor[[rows, cols], pl.FP32],
                b: pl.Tensor[[rows, cols], pl.FP32],
                c: pl.Out[pl.Tensor[[rows, cols], pl.FP32]],
            ) -> pl.Tensor[[rows, cols], pl.FP32]:
                c_out = self.add_kernel(a, b, c)
                return c_out

        return DynShapeAddProgram

    def compute_expected(self, tensors, params=None):
        tensors["c"][:] = tensors["a"] + tensors["b"]


class ValidShapeAddTestCase(PTOTestCase):
    """Test add kernel with static tensors where valid_shape is read from an input tensor.

    Shape (rows, cols) is the full tile size; valid_shape (valid_rows, valid_cols)
    is the live data region passed at runtime via a [2] INT64 tensor. The kernel
    loads with valid_shape=[m, n] so elements outside the valid region are zero.
    Expected result: c[:valid_rows, :valid_cols] = a + b, c elsewhere = 0.
    """

    __test__ = False

    def __init__(
        self,
        shape: tuple[int, int],
        valid_shape: tuple[int, int],
        *,
        platform: str | None = None,
        config: RunConfig | None = None,
    ):
        super().__init__(config, platform=platform)
        self._rows, self._cols = shape
        self._valid_rows, self._valid_cols = valid_shape

    def get_name(self) -> str:
        return f"valid_shape_add_{self._rows}x{self._cols}_valid_{self._valid_rows}x{self._valid_cols}"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [self._rows, self._cols], DataType.FP32, init_value=2.0),
            TensorSpec("b", [self._rows, self._cols], DataType.FP32, init_value=3.0),
            TensorSpec(
                "valid_shape",
                [2],
                DataType.INT64,
                init_value=torch.tensor([self._valid_rows, self._valid_cols], dtype=torch.int64),
            ),
            TensorSpec("c", [self._rows, self._cols], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        rows = self._rows
        cols = self._cols

        @pl.program
        class ValidShapeAddProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def add_kernel(
                self,
                a: pl.Tensor[[rows, cols], pl.FP32],
                b: pl.Tensor[[rows, cols], pl.FP32],
                c: pl.Out[pl.Tensor[[rows, cols], pl.FP32]],
                m: pl.Scalar[pl.INDEX],
                n: pl.Scalar[pl.INDEX],
            ) -> pl.Tensor[[rows, cols], pl.FP32]:
                """Add two tiles with dynamic valid_shape [m, n]."""
                a_tile = pl.load(a, [0, 0], [rows, cols], valid_shape=[m, n])
                b_tile = pl.load(b, [0, 0], [rows, cols], valid_shape=[m, n])
                result = pl.add(a_tile, b_tile)
                out = pl.store(result, [0, 0], c)
                return out

            @pl.function(type=pl.FunctionType.Orchestration)
            def orchestrator(
                self,
                a: pl.Tensor[[rows, cols], pl.FP32],
                b: pl.Tensor[[rows, cols], pl.FP32],
                vs: pl.Tensor[[2], pl.INDEX],
                c: pl.Out[pl.Tensor[[rows, cols], pl.FP32]],
            ) -> pl.Tensor[[rows, cols], pl.FP32]:
                m: pl.Scalar[pl.INDEX] = pl.tensor.read(vs, [0])
                n: pl.Scalar[pl.INDEX] = pl.tensor.read(vs, [1])
                c = self.add_kernel(a, b, c, m, n)
                return c

        return ValidShapeAddProgram

    def compute_expected(self, tensors, params=None):
        vr = tensors["valid_shape"][0]
        vc = tensors["valid_shape"][1]
        # Only c[:vr, :vc] is written (valid_shape-bounded store); outside that
        # region is undefined-by-design -> mark NaN so validate_golden skips it.
        tensors["c"][:] = float("nan")
        tensors["c"][:vr, :vc] = tensors["a"][:vr, :vc] + tensors["b"][:vr, :vc]


class LoopDynShapeAddTestCase(PTOTestCase):
    """Test add kernel with dynamic M dim and scf.for loop (step=2, tile rows=2).

    Shape (rows, cols) is provided at construction time. rows must be divisible by
    2 — the loop processes pairs of rows per iteration. The InCore function reads M
    from the first tensor dimension via pl.tensor.dim.
    Expected result: c = a + b over the full rows×cols tile.
    """

    __test__ = False

    def __init__(
        self,
        shape: tuple[int, int],
        *,
        platform: str | None = None,
        config: RunConfig | None = None,
    ):
        super().__init__(config, platform=platform)
        self._rows, self._cols = shape

    def get_name(self) -> str:
        return f"loop_dyn_shape_add_{self._rows}x{self._cols}"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [self._rows, self._cols], DataType.FP32, init_value=2.0),
            TensorSpec("b", [self._rows, self._cols], DataType.FP32, init_value=3.0),
            TensorSpec("c", [self._rows, self._cols], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        rows = self._rows
        cols = self._cols

        @pl.program
        class LoopDynShapeAddProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def add_kernel(
                self,
                a: pl.Tensor[[M, cols], pl.FP32],
                b: pl.Tensor[[M, cols], pl.FP32],
                c: pl.Out[pl.Tensor[[M, cols], pl.FP32]],
            ) -> pl.Tensor[[M, cols], pl.FP32]:
                """Iterate over M rows in pairs and add tiles element-wise."""
                M_dim = pl.tensor.dim(a, 0)
                for i in pl.range(0, M_dim, 2):
                    offset = i
                    a_tile = pl.load(a, [offset, 0], [2, cols], target_memory=pl.MemorySpace.Vec)
                    b_tile = pl.load(b, [offset, 0], [2, cols], target_memory=pl.MemorySpace.Vec)
                    result = pl.add(a_tile, b_tile)
                    out = pl.store(result, [offset, 0], c)
                return out

            @pl.function(type=pl.FunctionType.Orchestration)
            def orchestrator(
                self,
                a: pl.Tensor[[rows, cols], pl.FP32],
                b: pl.Tensor[[rows, cols], pl.FP32],
                c: pl.Out[pl.Tensor[[rows, cols], pl.FP32]],
            ) -> pl.Tensor[[rows, cols], pl.FP32]:
                c_out = self.add_kernel(a, b, c)
                return c_out

        return LoopDynShapeAddProgram

    def compute_expected(self, tensors, params=None):
        tensors["c"][:] = tensors["a"] + tensors["b"]


# =============================================================================
# pytest test suite
# =============================================================================


class TestDynamicShapeOperations:
    """Test suite for dynamic shape kernel operations."""

    @pytest.mark.parametrize("platform", PLATFORMS)
    @pytest.mark.parametrize("shape", _SHAPES)
    def test_dyn_shape_add(self, test_runner, shape, platform):
        """Test add with fully dynamic M x N tensor shapes."""
        result = test_runner.run(DynShapeAddTestCase(shape, platform=platform))
        assert result.passed, f"Test failed for shape {shape}: {result.error}"

    @pytest.mark.parametrize("platform", PLATFORMS)
    @pytest.mark.parametrize("shape,valid_shape", [((128, 128), (64, 64))])
    def test_valid_shape_add(self, test_runner, shape, valid_shape, platform):
        """Test add with static tensors and valid_shape read from an input tensor."""
        result = test_runner.run(ValidShapeAddTestCase(shape, valid_shape, platform=platform))
        assert result.passed, f"Test failed for shape {shape}, valid_shape {valid_shape}: {result.error}"

    @pytest.mark.parametrize("platform", PLATFORMS)
    @pytest.mark.parametrize("shape", _SHAPES)
    def test_loop_dyn_shape_add(self, test_runner, shape, platform):
        """Test add with dynamic M dim iterated in pairs via scf.for."""
        result = test_runner.run(LoopDynShapeAddTestCase(shape, platform=platform))
        assert result.passed, f"Test failed for shape {shape}: {result.error}"


@pl.jit
def _copy_valid_rows(
    src: pl.Tensor[[48, 64], pl.FP32],
    n: pl.Scalar[pl.INDEX],
    out: pl.InOut[pl.Tensor[[48, 64], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        for row in pl.range(0, n, 16):
            rows = pl.min(16, n - row)
            value = pl.load(src, [row, 0], [16, 64], valid_shape=[rows, 64])
            out = pl.store(pl.add(value, 1.0), [row, 0], out)
    return out


def _valid_rows_case(n: int, buffer: bool) -> st.Case:
    def golden(tensors):
        expected = tensors["out"].clone()
        expected[:n] = tensors["src"][:n] + 1.0
        return expected

    return st.case(
        _copy_valid_rows,
        inputs={
            "src": st.arange(48 * 64, dtype=pl.FP32, shape=(48, 64)),
            "n": n,
            "out": st.full((48, 64), -777.0, pl.FP32),
        },
        name=f"valid_rows_{n}_buffer_{int(buffer)}",
        golden=golden,
        rtol=0,
        atol=0,
    )


@st.cases(
    *[
        pytest.param(_valid_rows_case(n, buffer), marks=pytest.mark.compile(enable_buffer_ir=buffer))
        for n in (0, 35)
        for buffer in (False, True)
    ]
)
def test_dynamic_tail_preserves_unwritten_rows(case_run: st.CaseRun) -> None:
    """A positive transfer can still be partial, and an empty loop must not write."""
    case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
