# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
Tests for matrix multiplication operation using PyPTO frontend.

This test validates the matmul operation implementation through the
pto-testing-framework, ensuring correct code generation and execution.
Each test case accepts an optional ``platform`` parameter so a single
class can run on multiple platforms via ``@pytest.mark.parametrize``.
"""

from typing import Any

import pypto.language as pl
import pytest
import torch
from examples.intermediate.matmul_acc import matmul_acc_64
from harness.core.harness import ALL_PLATFORM_IDS, PLATFORMS, DataType, PTOTestCase, TensorSpec
from pypto import backend as _backend
from pypto import ir, passes
from pypto.backend import BackendType, pto_backend
from pypto.pypto_core import passes as _core_passes
from pypto.pypto_core.passes import MemoryPlanner
from pypto.runtime.runner import RunConfig

# Tolerance for the plain FP32 matmul goldens below. The cube accumulates the K
# reduction in a different order than torch's single-pass BLAS matmul, so results
# drift by a few FP32 ULP *of the partial sums* — measured on 910 over 489 runs
# of the cases below at K=64..128: median 1.1e-5, peak 3.4e-5 absolute. That
# drift is set by the partial-sum magnitude, not by |result|, so on a
# cancellation-heavy element — where `torch.isclose`'s `atol + rtol * |golden|`
# bound collapses to roughly `atol` — it exceeds the 1e-5 default; this is what
# made `test_matmul_mixed_add_btranspose` flake on a single element in 2048. Note
# it needs NO K-split — a single full-K `TMATMUL` already shows it — so every
# FP32 randn matmul here is exposed, not just the K-split cases PR #1945
# right-sized. Against the 1e-4 floor that peak drift is 0.34x, i.e. ~3x margin
# even where the golden is ~0 and rtol contributes nothing.
_FP32_MATMUL_RTOL = 1e-4
_FP32_MATMUL_ATOL = 1e-4


@pytest.mark.platforms("a2a3", "a5")
@pytest.mark.parametrize("split_k", [False, True], ids=["matmul", "matmul_acc"])
def test_fp32_matmul_clears_inherited_hf32(test_config, monkeypatch, split_k):
    """A device cube entry must clear HF32 even when the preceding task enabled it."""
    generate_wrapper = pto_backend._generate_kernel_wrapper

    def poison_inherited_mode(func, ptoas_code, **kwargs):
        source = generate_wrapper(func, ptoas_code, **kwargs)
        marker = "    set_atomic_none();\n"
        assert marker in source
        # Emulate the incoming register state before the entry's own reset.
        poison = "#if defined(__DAV_CUBE__)\n    set_ctrl(sbitset1(get_ctrl(), pto::MAD_MODE_BIT));\n#endif\n"
        return source.replace(marker, marker + poison, 1)

    monkeypatch.setattr(pto_backend, "_generate_kernel_wrapper", poison_inherited_mode)

    @pl.jit
    def fp32_matmul(
        a: pl.Tensor[[256, 256], pl.FP32],
        b: pl.Tensor[[256, 256], pl.FP32],
        c: pl.Out[pl.Tensor[[256, 256], pl.FP32]],
    ):
        for mb in pl.parallel(0, 256, 64):
            for nb in pl.parallel(0, 256, 64):
                with pl.at(level=pl.Level.CORE_GROUP):
                    if split_k:
                        acc = pl.create_tensor([64, 64], dtype=pl.FP32)
                        for kb in pl.range(4):
                            k0 = kb * 64
                            lhs = a[mb : mb + 64, k0 : k0 + 64]
                            rhs = b[k0 : k0 + 64, nb : nb + 64]
                            acc = pl.matmul_acc(acc, lhs, rhs, init_cond=(kb == 0))
                    else:
                        acc = pl.matmul(a[mb : mb + 64, :], b[:, nb : nb + 64])
                    c[mb : mb + 64, nb : nb + 64] = acc
        return c

    generator = torch.Generator().manual_seed(0)
    a = torch.randn(256, 256, generator=generator)
    b = torch.randn(256, 256, generator=generator)
    out = torch.full((256, 256), float("nan"))
    if test_config.codegen_only:
        fp32_matmul.compile(config=test_config)
    else:
        compiled = fp32_matmul.compile(a, b, out, config=test_config)
        compiled(a, b, out, config=test_config)
        torch.testing.assert_close(out, a @ b, rtol=1e-3, atol=1e-3)


@pytest.mark.platforms("a5")
@pytest.mark.parametrize("mode", ["round_even", "round_away"])
@pytest.mark.parametrize("split_k", [False, True], ids=["matmul", "matmul_acc"])
def test_hf32_rounding_and_fp32_restoration(test_config, mode, split_k):
    """Halfway inputs distinguish both rounding modes and detect leaked HF32 state."""

    @pl.jit
    def kernel(
        a: pl.Tensor[[32, 64], pl.FP32],
        b: pl.Tensor[[64, 32], pl.FP32],
        hf: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
        fp: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
    ):
        with pl.at(level=pl.Level.CORE_GROUP):
            if split_k:
                acc = pl.create_tensor([32, 32], dtype=pl.FP32)
                for k in pl.range(0, 64, 32):
                    av = a[:, k : k + 32]
                    bv = b[k : k + 32, :]
                    acc = pl.matmul_acc(acc, av, bv, init_cond=(k == 0), tf32_mode=mode)
            else:
                acc = pl.matmul(a, b, tf32_mode=mode)
            hf[:] = acc
            fp[:] = pl.matmul_acc(acc, a, b)
        return hf, fp

    if test_config.codegen_only:
        kernel.compile(config=test_config)
        return

    # Positive and negative halfway values, with both even and odd retained
    # mantissas. Every output has exactly two nonzero products, so the golden
    # is independent of the hardware's reduction order.
    values = torch.tensor([1 + 2**-11, 1 + 3 * 2**-11, -1 - 2**-11, -1 - 3 * 2**-11])
    rounded = torch.tensor([1.0, 1 + 2**-9, -1.0, -1 - 2**-9])
    rhs_rounded = 1.0
    if mode == "round_away":
        rounded = torch.tensor([1 + 2**-10, 1 + 2**-9, -1 - 2**-10, -1 - 2**-9])
        rhs_rounded = 1 + 2**-10
    a = values.repeat(8).reshape(32, 1).expand(32, 64).contiguous()
    b = torch.eye(32).repeat(2, 1) * (1 + 2**-11)
    expected_hf = (2 * rounded.repeat(8) * rhs_rounded).reshape(32, 1).expand(32, 32)
    expected_fp = (2 * values.repeat(8) * (1 + 2**-11)).reshape(32, 1).expand(32, 32)
    expected_fp = expected_hf + expected_fp
    hf = torch.empty(32, 32)
    fp = torch.empty(32, 32)
    compiled = kernel.compile(a, b, hf, fp, config=test_config)
    for _ in range(2):
        compiled(a, b, hf, fp, config=test_config)
        torch.testing.assert_close(hf, expected_hf, rtol=0, atol=0)
        torch.testing.assert_close(fp, expected_fp, rtol=0, atol=0)


@pl.jit
def explicit_valid_shape_matmul(
    a: pl.Tensor[[17, 128], pl.FP16],
    b: pl.Tensor[[128, 24], pl.FP16],
    out: pl.Out[pl.Tensor[[17, 24], pl.FP32]],
):
    """Explicit physical boxes need no user-written set_validshape on the product."""
    with pl.at(level=pl.Level.CORE_GROUP):
        av = pl.slice(a, [32, 128], [0, 0], valid_shape=[17, 128], clamp=True)
        bv = pl.slice(b, [128, 32], [0, 0], valid_shape=[128, 24], clamp=True)
        c = pl.matmul(av, bv, out_dtype=pl.FP32)
        out = pl.assemble(out, c, [0, 0])
    return out


def test_explicit_valid_shape_matmul(test_config):
    """Small integer inputs give an exact FP32 golden for the partial M/N store."""
    a = (torch.arange(17 * 128).reshape(17, 128) % 5 - 2).to(torch.float16)
    b = (torch.arange(128 * 24).reshape(128, 24) % 7 - 3).to(torch.float16)
    out = torch.full((17, 24), float("nan"), dtype=torch.float32)
    compiled = explicit_valid_shape_matmul.compile(a, b, out, config=test_config)
    compiled(a, b, out, config=test_config)
    if not test_config.codegen_only:
        torch.testing.assert_close(out, a.float() @ b.float(), rtol=0, atol=0)


def test_explicit_valid_shape_matmul_carry(test_config):
    """A fresh split-K carry preserves its valid rectangle and leaves padding untouched."""

    @pl.jit
    def split_k(
        a: pl.Tensor[[17, 256], pl.FP16],
        b: pl.Tensor[[256, 24], pl.FP16],
        out: pl.InOut[pl.Tensor[[64, 32], pl.FP32]],
    ):
        with pl.at(level=pl.Level.CORE_GROUP):
            acc = pl.create_tensor([64, 32], dtype=pl.FP32)
            for k in pl.range(0, 256, 128):
                av = pl.slice(a, [64, 128], [0, k], valid_shape=[17, 128], clamp=True)
                bv = pl.slice(b, [128, 32], [k, 0], valid_shape=[128, 24], clamp=True)
                if k != 0:
                    acc = pl.matmul_acc(acc, av, bv)
                else:
                    acc = pl.matmul(av, bv, out_dtype=pl.FP32)
            out = pl.assemble(out, acc, [0, 0])
        return out

    a = (torch.arange(17 * 256).reshape(17, 256) % 5 - 2).to(torch.float16)
    b = (torch.arange(256 * 24).reshape(256, 24) % 7 - 3).to(torch.float16)
    out = torch.full((64, 32), -777.0, dtype=torch.float32)
    expected = out.clone()
    expected[:17, :24] = a.float() @ b.float()
    compiled = split_k.compile(a, b, out, config=test_config)
    compiled(a, b, out, config=test_config)
    if not test_config.codegen_only:
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.platforms("a2a3", "a2a3sim")
@pytest.mark.parametrize(
    ("rows_per_tile", "valid_columns"),
    [(64, 32), (16, 32), (64, 24)],
    ids=["runtime-rows", "single-fractal", "column-tail"],
)
def test_predicated_split_k_valid_extents(test_config, rows_per_tile, valid_columns):
    """Predicated carries preserve row pitch and the product's valid rectangle."""

    @pl.jit
    def split_k(
        a: pl.Tensor[[rows_per_tile, 512], pl.FP32],
        w: pl.Tensor[[32, 512], pl.FP32],
        rows: pl.Scalar[pl.INDEX],
        out: pl.InOut[pl.Tensor[[rows_per_tile, 32], pl.FP32]],
    ):
        for _ in pl.spmd(1, name_hint="predicated_narrow_acc"):
            if valid_columns == 32:
                valid_rows = pl.min(rows_per_tile, rows)
            else:
                valid_rows = rows_per_tile
            acc = pl.create_tensor([rows_per_tile, 32], dtype=pl.FP32)
            for kb in pl.pipeline(0, 2, stage=2):
                k0 = kb * 256
                lhs = pl.slice(a, [rows_per_tile, 256], [0, k0], valid_shape=[valid_rows, 256])
                rhs = pl.slice(w, [32, 256], [0, k0], valid_shape=[valid_columns, 256])
                acc = pl.matmul_acc(acc, lhs, rhs, b_trans=True, init_cond=(kb == 0))
            out[0:rows_per_tile, 0:32] = acc
        return out

    a = (torch.arange(rows_per_tile * 512, dtype=torch.float32).reshape(rows_per_tile, 512) % 5) - 2
    w = (torch.arange(32 * 512, dtype=torch.float32).reshape(32, 512) % 7) - 3
    product = a @ w.T
    out = torch.empty((rows_per_tile, 32), dtype=torch.float32)
    compiled = split_k.compile(a, w, rows_per_tile, out, config=test_config)
    # 16 and 17 straddle the first N-fractal pitch change. The untouched GM
    # tail checks that the store uses the product extent on each axis.
    row_counts = (rows_per_tile,)
    if valid_columns == 32:
        row_counts = (7, 16) if rows_per_tile == 16 else (7, 16, 17, 64)
    for rows in row_counts:
        out.fill_(-777)
        compiled(a, w, rows, out, config=test_config)
        if not test_config.codegen_only:
            expected = torch.full_like(out, -777)
            expected[:rows, :valid_columns] = product[:rows, :valid_columns]
            torch.testing.assert_close(out, expected, rtol=0, atol=0)


def _planner_tag(planner: MemoryPlanner) -> str:
    return {
        MemoryPlanner.PYPTO: "pypto",
        MemoryPlanner.DSA_RP: "dsa_rp",
        MemoryPlanner.PTOAS: "ptoas",
    }[planner]


_AUTOL0_PLANNERS = [
    pytest.param(MemoryPlanner.PYPTO, id="pypto"),
    pytest.param(MemoryPlanner.DSA_RP, id="dsa_rp"),
    pytest.param(MemoryPlanner.PTOAS, id="ptoas"),
]


def _choose_a2a3_l0(
    m: int,
    k: int,
    n: int,
    *,
    planner: MemoryPlanner,
    bytes_a: int,
    bytes_b: int,
    reduction_iterations: int = 1,
    reduction_pipeline_stages: int = 1,
    independent_output_tiles: bool = False,
    direct_store: bool = False,
) -> _core_passes.l0_tile_chooser.L0TileResult:
    """Mirror AutoTileMatmulL0's calibrated 910 chooser configuration.

    The device tests assert this design point before checking numerics, so a
    cost-model change cannot silently turn a named K-split / A-stationary /
    B-stationary case into a different schedule while leaving the golden pass.
    """
    cfg = _core_passes.l0_tile_chooser.L0TileConfig()
    cfg.M, cfg.K, cfg.N = m, k, n
    cfg.l0a_bytes = cfg.l0b_bytes = 64 * 1024
    cfg.l0c_bytes = 128 * 1024
    cfg.bytes_a, cfg.bytes_b, cfg.bytes_c = bytes_a, bytes_b, 4
    cfg.reduction_iterations = reduction_iterations
    cfg.reduction_pipeline_stages = reduction_pipeline_stages
    cfg.independent_output_tiles = independent_output_tiles
    cfg.price_direct_store_edges = direct_store
    cfg.allow_a_stationary = True
    cfg.allow_b_stationary = True
    cfg.allow_double_buffer_c = planner == MemoryPlanner.PTOAS
    cfg.allow_k_boundary = True
    return _core_passes.l0_tile_chooser.choose_l0_tile(cfg)


def _printed_through_auto_tile(
    program: Any,
    planner: MemoryPlanner,
    *,
    enable_pypto_l0c_double_buffer: bool = False,
) -> str:
    """Run the production tensor-to-tile prefix through AutoTile for structural checks."""
    _backend.reset_for_testing()
    _backend.set_backend_type(BackendType.Ascend910)
    with passes.PassContext(
        [],
        memory_planner=planner,
        enable_pypto_l0c_double_buffer=enable_pypto_l0c_double_buffer,
    ):
        for make_pass in (
            passes.inline_functions,
            passes.unroll_loops,
            passes.ctrl_flow_transform,
            passes.convert_to_ssa,
            passes.simplify,
            passes.normalize_stmt_structure,
            passes.flatten_call_expr,
            passes.outline_hierarchy_scopes,
            passes.outline_incore_scopes,
            passes.outline_cluster_scopes,
            passes.convert_tensor_to_tile_ops,
            passes.optimize_orch_tensors,
            passes.lower_composite_ops,
            passes.flatten_tile_nd_to_2d,
            passes.auto_tile_matmul_l0,
        ):
            program = make_pass()(program)
    return ir.python_print(program)


class TestMatmul(PTOTestCase):
    """Matmul: C = A @ B."""

    __test__ = False

    def __init__(self, m: int = 64, k: int = 64, n: int = 64, *, platform: str | None = None, config=None):
        super().__init__(config, platform=platform)
        if config is None:
            self.config.rtol = _FP32_MATMUL_RTOL
            self.config.atol = _FP32_MATMUL_ATOL
        self.M = m
        self.K = k
        self.N = n

    def get_name(self) -> str:
        return f"matmul_{self.M}x{self.K}x{self.N}"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [self.M, self.K], DataType.FP32, init_value=torch.randn),
            TensorSpec("b", [self.K, self.N], DataType.FP32, init_value=torch.randn),
            TensorSpec("c", [self.M, self.N], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        M, K, N = self.M, self.K, self.N

        @pl.program
        class MatmulProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def matmul(
                self,
                a: pl.Tensor[[M, K], pl.FP32],
                b: pl.Tensor[[K, N], pl.FP32],
                c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                tile_a_l1 = pl.load(a, offsets=[0, 0], shapes=[M, K], target_memory=pl.MemorySpace.Mat)
                tile_b_l1 = pl.load(b, offsets=[0, 0], shapes=[K, N], target_memory=pl.MemorySpace.Mat)
                tile_a_l0a = pl.move(tile_a_l1, target_memory=pl.MemorySpace.Left)
                tile_b_l0b = pl.move(tile_b_l1, target_memory=pl.MemorySpace.Right)
                tile_c_l0c = pl.matmul(tile_a_l0a, tile_b_l0b)
                out_c = pl.store(tile_c_l0c, offsets=[0, 0], output_tensor=c)
                return out_c

            @pl.function(type=pl.FunctionType.Orchestration)
            def orchestrator(
                self,
                a: pl.Tensor[[M, K], pl.FP32],
                b: pl.Tensor[[K, N], pl.FP32],
                out_c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                out_c = self.matmul(a, b, out_c)
                return out_c

        return MatmulProgram

    def compute_expected(self, tensors, params=None):
        tensors["c"][:] = torch.matmul(tensors["a"], tensors["b"])


class TestMatmulBTranspose(PTOTestCase):
    """Matmul with B transposed: C = A @ B^T.

    B is stored as [N, K] in memory and transposed during the load to L1.
    """

    __test__ = False

    def __init__(self, m: int = 64, k: int = 64, n: int = 64, *, platform: str | None = None, config=None):
        super().__init__(config, platform=platform)
        if config is None:
            self.config.rtol = _FP32_MATMUL_RTOL
            self.config.atol = _FP32_MATMUL_ATOL
        self.M = m
        self.K = k
        self.N = n

    def get_name(self) -> str:
        return f"matmul_btranspose_{self.M}x{self.K}x{self.N}"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [self.M, self.K], DataType.FP32, init_value=torch.randn),
            TensorSpec("b", [self.N, self.K], DataType.FP32, init_value=torch.randn),
            TensorSpec("c", [self.M, self.N], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        M, K, N = self.M, self.K, self.N

        @pl.program
        class MatmulBTransposeProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def matmul_btranspose(
                self,
                a: pl.Tensor[[M, K], pl.FP32],
                b: pl.Tensor[[N, K], pl.FP32],
                c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                tile_a_l1 = pl.load(a, offsets=[0, 0], shapes=[M, K], target_memory=pl.MemorySpace.Mat)
                tile_b_nat = pl.load(b, offsets=[0, 0], shapes=[N, K], target_memory=pl.MemorySpace.Mat)
                tile_b_l1 = pl.tile.transpose_view(tile_b_nat)
                tile_a_l0a = pl.move(tile_a_l1, target_memory=pl.MemorySpace.Left)
                tile_b_l0b = pl.move(tile_b_l1, target_memory=pl.MemorySpace.Right)
                tile_c_l0c = pl.matmul(tile_a_l0a, tile_b_l0b)
                out_c = pl.store(tile_c_l0c, offsets=[0, 0], output_tensor=c)
                return out_c

            @pl.function(type=pl.FunctionType.Orchestration)
            def orchestrator(
                self,
                a: pl.Tensor[[M, K], pl.FP32],
                b: pl.Tensor[[N, K], pl.FP32],
                out_c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                out_c = self.matmul_btranspose(a, b, out_c)
                return out_c

        return MatmulBTransposeProgram

    def compute_expected(self, tensors, params=None):
        tensors["c"][:] = torch.matmul(tensors["a"].to(torch.float32), tensors["b"].to(torch.float32).T)


class TestMatmulATranspose(PTOTestCase):
    """Matmul with A transposed: C = A^T @ B.

    A is stored as [K, M] in memory and transposed during the load to L1.
    """

    __test__ = False

    def __init__(self, m: int = 64, k: int = 64, n: int = 64, *, platform: str | None = None, config=None):
        super().__init__(config, platform=platform)
        if config is None:
            self.config.rtol = _FP32_MATMUL_RTOL
            self.config.atol = _FP32_MATMUL_ATOL
        self.M = m
        self.K = k
        self.N = n

    def get_name(self) -> str:
        return f"matmul_atranspose_{self.M}x{self.K}x{self.N}"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [self.K, self.M], DataType.FP32, init_value=torch.randn),
            TensorSpec("b", [self.K, self.N], DataType.FP32, init_value=torch.randn),
            TensorSpec("c", [self.M, self.N], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        M, K, N = self.M, self.K, self.N

        @pl.program
        class MatmulATransposeProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def matmul_atranspose(
                self,
                a: pl.Tensor[[K, M], pl.FP32],
                b: pl.Tensor[[K, N], pl.FP32],
                c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                tile_a_nat = pl.load(a, offsets=[0, 0], shapes=[K, M], target_memory=pl.MemorySpace.Mat)
                tile_a_l1 = pl.tile.transpose_view(tile_a_nat)
                tile_b_l1 = pl.load(b, offsets=[0, 0], shapes=[K, N], target_memory=pl.MemorySpace.Mat)
                tile_a_l0a = pl.move(tile_a_l1, target_memory=pl.MemorySpace.Left)
                tile_b_l0b = pl.move(tile_b_l1, target_memory=pl.MemorySpace.Right)
                tile_c_l0c = pl.matmul(tile_a_l0a, tile_b_l0b)
                out_c = pl.store(tile_c_l0c, offsets=[0, 0], output_tensor=c)
                return out_c

            @pl.function(type=pl.FunctionType.Orchestration)
            def orchestrator(
                self,
                a: pl.Tensor[[K, M], pl.FP32],
                b: pl.Tensor[[K, N], pl.FP32],
                out_c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                out_c = self.matmul_atranspose(a, b, out_c)
                return out_c

        return MatmulATransposeProgram

    def compute_expected(self, tensors, params=None):
        tensors["c"][:] = torch.matmul(tensors["a"].to(torch.float32).T, tensors["b"].to(torch.float32))


class TestMatmulABTranspose(PTOTestCase):
    """Matmul with both A and B transposed: C = A^T @ B^T.

    A is stored as [K, M] and B as [N, K] in memory, both transposed during load.
    """

    __test__ = False

    def __init__(self, m: int = 64, k: int = 64, n: int = 64, *, platform: str | None = None, config=None):
        super().__init__(config, platform=platform)
        if config is None:
            self.config.rtol = _FP32_MATMUL_RTOL
            self.config.atol = _FP32_MATMUL_ATOL
        self.M = m
        self.K = k
        self.N = n

    def get_name(self) -> str:
        return f"matmul_abtranspose_{self.M}x{self.K}x{self.N}"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [self.K, self.M], DataType.FP32, init_value=torch.randn),
            TensorSpec("b", [self.N, self.K], DataType.FP32, init_value=torch.randn),
            TensorSpec("c", [self.M, self.N], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        M, K, N = self.M, self.K, self.N

        @pl.program
        class MatmulABTransposeProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def matmul_abtranspose(
                self,
                a: pl.Tensor[[K, M], pl.FP32],
                b: pl.Tensor[[N, K], pl.FP32],
                c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                tile_a_nat = pl.load(a, offsets=[0, 0], shapes=[K, M], target_memory=pl.MemorySpace.Mat)
                tile_a_l1 = pl.tile.transpose_view(tile_a_nat)
                tile_b_nat = pl.load(b, offsets=[0, 0], shapes=[N, K], target_memory=pl.MemorySpace.Mat)
                tile_b_l1 = pl.tile.transpose_view(tile_b_nat)
                tile_a_l0a = pl.move(tile_a_l1, target_memory=pl.MemorySpace.Left)
                tile_b_l0b = pl.move(tile_b_l1, target_memory=pl.MemorySpace.Right)
                tile_c_l0c = pl.matmul(tile_a_l0a, tile_b_l0b)
                out_c = pl.store(tile_c_l0c, offsets=[0, 0], output_tensor=c)
                return out_c

            @pl.function(type=pl.FunctionType.Orchestration)
            def orchestrator(
                self,
                a: pl.Tensor[[K, M], pl.FP32],
                b: pl.Tensor[[N, K], pl.FP32],
                out_c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                out_c = self.matmul_abtranspose(a, b, out_c)
                return out_c

        return MatmulABTransposeProgram

    def compute_expected(self, tensors, params=None):
        tensors["c"][:] = torch.matmul(tensors["a"].to(torch.float32).T, tensors["b"].to(torch.float32).T)


class TestMatmulAutoL0(PTOTestCase):
    """Matmul on Mat-resident tiles — AutoTileMatmulL0 inserts L0 splits.

    Unlike ``TestMatmul`` (which moves to Left/Right explicitly and gives the
    pass nothing to do), this case calls ``pl.matmul`` on L1 tiles, mirroring
    the pattern used in models such as qwen3_decode. The parametrized shapes
    are chooser-pinned to a K-only split under every memory planner.
    """

    __test__ = False

    def __init__(
        self,
        m: int = 64,
        k: int = 128,
        n: int = 128,
        *,
        memory_planner: MemoryPlanner | None = None,
        platform: str | None = None,
        config=None,
    ):
        super().__init__(config, platform=platform, memory_planner=memory_planner)
        self.M = m
        self.K = k
        self.N = n
        self._planner = memory_planner

    def get_name(self) -> str:
        return f"matmul_autol0_{_planner_tag(self._planner)}_{self.M}x{self.K}x{self.N}"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [self.M, self.K], DataType.FP32, init_value=torch.randn),
            TensorSpec("b", [self.K, self.N], DataType.FP32, init_value=torch.randn),
            TensorSpec("c", [self.M, self.N], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        M, K, N = self.M, self.K, self.N

        @pl.program
        class MatmulAutoL0Program:
            @pl.function(type=pl.FunctionType.InCore)
            def matmul(
                self,
                a: pl.Tensor[[M, K], pl.FP32],
                b: pl.Tensor[[K, N], pl.FP32],
                c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                tile_a = pl.load(a, offsets=[0, 0], shapes=[M, K], target_memory=pl.MemorySpace.Mat)
                tile_b = pl.load(b, offsets=[0, 0], shapes=[K, N], target_memory=pl.MemorySpace.Mat)
                tile_c = pl.matmul(tile_a, tile_b)
                out_c = pl.store(tile_c, offsets=[0, 0], output_tensor=c)
                return out_c

            @pl.function(type=pl.FunctionType.Orchestration)
            def orchestrator(
                self,
                a: pl.Tensor[[M, K], pl.FP32],
                b: pl.Tensor[[K, N], pl.FP32],
                out_c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                out_c = self.matmul(a, b, out_c)
                return out_c

        return MatmulAutoL0Program

    def compute_expected(self, tensors, params=None):
        tensors["c"][:] = torch.matmul(tensors["a"], tensors["b"])


class TestMatmulAutoL0BF16(PTOTestCase):
    """BF16 matmul on Mat-resident tiles with FP32 accumulator.

    Mirrors the per-matmul shape in qwen3_decode kv_proj/q_proj
    (M=BATCH=16, K=K_CHUNK=128, N=OUT_CHUNK=256), where AutoTileMatmulL0 is
    expected to K-split (k=64, 2 iterations) because K*N exceeds L0b/2.
    """

    __test__ = False

    def __init__(
        self,
        m: int = 16,
        k: int = 128,
        n: int = 256,
        *,
        memory_planner: MemoryPlanner | None = None,
        platform: str | None = None,
        config=None,
    ):
        super().__init__(config, platform=platform, memory_planner=memory_planner)
        self.M = m
        self.K = k
        self.N = n
        self._planner = memory_planner

    def get_name(self) -> str:
        return f"matmul_autol0_bf16_{_planner_tag(self._planner)}_{self.M}x{self.K}x{self.N}"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [self.M, self.K], DataType.BF16, init_value=torch.randn),
            TensorSpec("b", [self.K, self.N], DataType.BF16, init_value=torch.randn),
            TensorSpec("c", [self.M, self.N], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        M, K, N = self.M, self.K, self.N

        @pl.program
        class MatmulAutoL0BF16Program:
            @pl.function(type=pl.FunctionType.InCore)
            def matmul(
                self,
                a: pl.Tensor[[M, K], pl.BF16],
                b: pl.Tensor[[K, N], pl.BF16],
                c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                tile_a = pl.load(a, offsets=[0, 0], shapes=[M, K], target_memory=pl.MemorySpace.Mat)
                tile_b = pl.load(b, offsets=[0, 0], shapes=[K, N], target_memory=pl.MemorySpace.Mat)
                tile_c = pl.matmul(tile_a, tile_b)
                out_c = pl.store(tile_c, offsets=[0, 0], output_tensor=c)
                return out_c

            @pl.function(type=pl.FunctionType.Orchestration)
            def orchestrator(
                self,
                a: pl.Tensor[[M, K], pl.BF16],
                b: pl.Tensor[[K, N], pl.BF16],
                out_c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                out_c = self.matmul(a, b, out_c)
                return out_c

        return MatmulAutoL0BF16Program

    def compute_expected(self, tensors, params=None):
        tensors["c"][:] = torch.matmul(tensors["a"].to(torch.float32), tensors["b"].to(torch.float32))


class TestMatmulAutoL0NonAlignedK(PTOTestCase):
    """BF16 matmul whose K is not a multiple of the chosen tile k — the
    AutoTileMatmulL0 K-boundary peel (non-divisor k).

    M=128, N=192, K=688 (bf16): K=688 is 16-aligned but its only 16-aligned divisors
    are 16 and 688 (688 = 16·43), so the roofline chooser picks a non-divisor k rather
    than a tiny k=16 — here k=80, pipelining floor(688/80)=8 full K-blocks (640) and
    peeling a straight-line ``matmul_acc`` tail of 688-640=48.  Every tile dim (k=80,
    tail 48, K=688) stays 16-aligned — ptoas requires 16-aligned tile cols, so the
    operand dimensions themselves must be 16-aligned (non-16-aligned dims are not
    supported).  The [128, 192] FP32 output fits L0c (no M/N grid) and the [128, 688]
    + [688, 192] Mat operands fit L1, so this is a clean K-only peel.

    N is 192 (not 128) on purpose: at N=128 the chooser picks a *k=128* peel whose
    codegen emits an acc->acc ``pto.tmov`` (the peeled loop-carried accumulator move
    that MemoryReuse coalescing / #1924 removes) which ptoas rejects on a2a3.  N=192
    caps the L0B-bound k at 80, so the chosen peel stays on the codegen-clean path
    while still exercising the non-divisor K-boundary peel."""

    __test__ = False

    def __init__(
        self,
        m: int = 128,
        k: int = 688,
        n: int = 192,
        *,
        memory_planner: MemoryPlanner | None = None,
        platform: str | None = None,
        config=None,
    ):
        super().__init__(config, platform=platform, memory_planner=memory_planner)
        self.M = m
        self.K = k
        self.N = n
        self._planner = memory_planner

    def get_name(self) -> str:
        return f"matmul_autol0_nonaligned_k_{_planner_tag(self._planner)}_{self.M}x{self.K}x{self.N}"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [self.M, self.K], DataType.BF16, init_value=torch.randn),
            TensorSpec("b", [self.K, self.N], DataType.BF16, init_value=torch.randn),
            TensorSpec("c", [self.M, self.N], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        M, K, N = self.M, self.K, self.N

        @pl.program
        class NonAlignedKProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def matmul(
                self,
                a: pl.Tensor[[M, K], pl.BF16],
                b: pl.Tensor[[K, N], pl.BF16],
                c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                tile_a = pl.load(a, offsets=[0, 0], shapes=[M, K], target_memory=pl.MemorySpace.Mat)
                tile_b = pl.load(b, offsets=[0, 0], shapes=[K, N], target_memory=pl.MemorySpace.Mat)
                tile_c = pl.matmul(tile_a, tile_b)
                return pl.store(tile_c, offsets=[0, 0], output_tensor=c)

            @pl.function(type=pl.FunctionType.Orchestration)
            def orchestrator(
                self,
                a: pl.Tensor[[M, K], pl.BF16],
                b: pl.Tensor[[K, N], pl.BF16],
                out_c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                return self.matmul(a, b, out_c)

        return NonAlignedKProgram

    def compute_expected(self, tensors, params=None):
        tensors["c"][:] = torch.matmul(tensors["a"].to(torch.float32), tensors["b"].to(torch.float32))


class TestMatmulAutoL0AStationary(PTOTestCase):
    """Historical BF16 A-stationary workloads, now selected with single-C.

    The calling test checks each shape's actual stationarity. A-stationary
    holds A in L0A and pipelines B; historical shapes may instead select an
    output-stationary plan when automatic dbC is excluded.
    """

    __test__ = False

    def __init__(
        self,
        m: int = 272,
        k: int = 64,
        n: int = 272,
        *,
        memory_planner: MemoryPlanner | None = None,
        platform: str | None = None,
        config=None,
    ):
        super().__init__(config, platform=platform, memory_planner=memory_planner)
        self.M = m
        self.K = k
        self.N = n
        self._planner = memory_planner

    def get_name(self) -> str:
        return f"matmul_autol0_a_stationary_{_planner_tag(self._planner)}_{self.M}x{self.K}x{self.N}"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [self.M, self.K], DataType.BF16, init_value=torch.randn),
            TensorSpec("b", [self.K, self.N], DataType.BF16, init_value=torch.randn),
            TensorSpec("c", [self.M, self.N], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        M, K, N = self.M, self.K, self.N

        @pl.program
        class AStationaryProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def matmul(
                self,
                a: pl.Tensor[[M, K], pl.BF16],
                b: pl.Tensor[[K, N], pl.BF16],
                c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                tile_a = pl.load(a, offsets=[0, 0], shapes=[M, K], target_memory=pl.MemorySpace.Mat)
                tile_b = pl.load(b, offsets=[0, 0], shapes=[K, N], target_memory=pl.MemorySpace.Mat)
                tile_c = pl.matmul(tile_a, tile_b)
                return pl.store(tile_c, offsets=[0, 0], output_tensor=c)

            @pl.function(type=pl.FunctionType.Orchestration)
            def orchestrator(
                self,
                a: pl.Tensor[[M, K], pl.BF16],
                b: pl.Tensor[[K, N], pl.BF16],
                out_c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                return self.matmul(a, b, out_c)

        return AStationaryProgram

    def compute_expected(self, tensors, params=None):
        tensors["c"][:] = torch.matmul(tensors["a"].to(torch.float32), tensors["b"].to(torch.float32))


class TestChainedMatmulMatScratch(PTOTestCase):
    """Chained matmul ``x = (a @ b) @ e`` with the intermediate kept on-chip in an
    L1/Mat scratch — AutoTileMatmulL0's Mat-scratch assembly path.

    a=[256,256] @ b=[256,256] -> c=[256,256]; c is oversized for L0c and consumed
    ONLY as a matmul operand (after a bf16 cast), so the pass tiles it into a
    [256,256] Mat scratch via per-sub-tile Acc->Mat assembles (the bf16 downcast
    fused into the FIXPIPE writeback), and the consumer d = cb @ e (e=[256,64])
    reads the scratch from L1.  No DDR round-trip (the L0C->L1->L0A trip).  Dims are
    chosen so both matmuls are output-stationary (matching 32 KB L0 buffer shapes),
    so the producer's L0 buffers pack into the consumer's in MemoryReuse."""

    __test__ = False

    def __init__(
        self,
        m: int = 256,
        k: int = 256,
        nmid: int = 256,
        n: int = 64,
        *,
        memory_planner: MemoryPlanner | None = None,
        enable_pypto_l0c_double_buffer: bool | None = None,
        platform: str | None = None,
        config=None,
    ):
        super().__init__(
            config,
            platform=platform,
            memory_planner=memory_planner,
            enable_pypto_l0c_double_buffer=enable_pypto_l0c_double_buffer,
        )
        self.M = m
        self.K = k
        self.NMID = nmid
        self.N = n
        self._planner = memory_planner

    def get_name(self) -> str:
        return (
            f"chained_matmul_mat_scratch_{_planner_tag(self._planner)}_{self.M}x{self.K}x{self.NMID}x{self.N}"
        )

    def define_tensors(self) -> list[TensorSpec]:
        M, K, NMID, N = self.M, self.K, self.NMID, self.N

        # Activation `a` is natural; the weights `b`/`e` are scaled by 1/sqrt(fan-in)
        # so the intermediate and the output stay O(1) (the gate_up s-test pattern).
        # With |out| ~ O(1) the inherent bf16 rounding error sits under atol=2e-2 even
        # on the chain's cancellation elements -- unscaled randn gives |out| ~ 170, at
        # which a per-element allclose intermittently fails on those near-zero elements
        # (a numerically-correct bf16 (a@b)@e chain differs from torch only by fp32
        # accumulation order, which flips a few intermediates across a bf16 boundary).
        # Seeded generators make the data deterministic (the harness does not seed torch).
        def seeded(rows, cols, seed, scale=1.0):
            return torch.randn(rows, cols, generator=torch.Generator().manual_seed(seed)) * scale

        return [
            TensorSpec("a", [M, K], DataType.BF16, init_value=lambda: seeded(M, K, 1)),
            TensorSpec("b", [K, NMID], DataType.BF16, init_value=lambda: seeded(K, NMID, 2, 1 / K**0.5)),
            TensorSpec("e", [NMID, N], DataType.BF16, init_value=lambda: seeded(NMID, N, 3, 1 / NMID**0.5)),
            TensorSpec("out", [M, N], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        M, K, NMID, N = self.M, self.K, self.NMID, self.N

        @pl.program
        class ChainedMatScratchProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def chained(
                self,
                a: pl.Tensor[[M, K], pl.BF16],
                b: pl.Tensor[[K, NMID], pl.BF16],
                e: pl.Tensor[[NMID, N], pl.BF16],
                out: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                tile_a = pl.load(a, offsets=[0, 0], shapes=[M, K], target_memory=pl.MemorySpace.Mat)
                tile_b = pl.load(b, offsets=[0, 0], shapes=[K, NMID], target_memory=pl.MemorySpace.Mat)
                c = pl.matmul(tile_a, tile_b, out_dtype=pl.FP32)  # [M, NMID] -> Mat scratch
                cb = pl.cast(c, pl.BF16, mode="rint")  # downcast fused into FIXPIPE writeback
                tile_e = pl.load(e, offsets=[0, 0], shapes=[NMID, N], target_memory=pl.MemorySpace.Mat)
                d = pl.matmul(cb, tile_e, out_dtype=pl.FP32)  # consumes the scratch on-chip
                return pl.store(d, offsets=[0, 0], output_tensor=out)

            @pl.function(type=pl.FunctionType.Orchestration)
            def orchestrator(
                self,
                a: pl.Tensor[[M, K], pl.BF16],
                b: pl.Tensor[[K, NMID], pl.BF16],
                e: pl.Tensor[[NMID, N], pl.BF16],
                out_c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                return self.chained(a, b, e, out_c)

        return ChainedMatScratchProgram

    def compute_expected(self, tensors, params=None):
        a = tensors["a"].to(torch.float32)
        b = tensors["b"].to(torch.float32)
        e = tensors["e"].to(torch.float32)
        c_bf16 = torch.matmul(a, b).to(torch.bfloat16).to(torch.float32)  # FIXPIPE downcast to bf16
        tensors["out"][:] = torch.matmul(c_bf16, e)


class TestMatmulAutoL0BStationary(PTOTestCase):
    """Historical BF16 B-stationary workloads, now selected with single-C.

    The calling test checks each shape's actual stationarity. B-stationary
    holds B in L0B and pipelines A; historical shapes may instead select an
    output-stationary plan when automatic dbC is excluded.
    """

    __test__ = False

    def __init__(
        self,
        m: int = 256,
        k: int = 64,
        n: int = 272,
        *,
        memory_planner: MemoryPlanner | None = None,
        platform: str | None = None,
        config=None,
    ):
        super().__init__(config, platform=platform, memory_planner=memory_planner)
        self.M = m
        self.K = k
        self.N = n
        self._planner = memory_planner

    def get_name(self) -> str:
        return f"matmul_autol0_b_stationary_{_planner_tag(self._planner)}_{self.M}x{self.K}x{self.N}"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [self.M, self.K], DataType.BF16, init_value=torch.randn),
            TensorSpec("b", [self.K, self.N], DataType.BF16, init_value=torch.randn),
            TensorSpec("c", [self.M, self.N], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        M, K, N = self.M, self.K, self.N

        @pl.program
        class BStationaryProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def matmul(
                self,
                a: pl.Tensor[[M, K], pl.BF16],
                b: pl.Tensor[[K, N], pl.BF16],
                c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                tile_a = pl.load(a, offsets=[0, 0], shapes=[M, K], target_memory=pl.MemorySpace.Mat)
                tile_b = pl.load(b, offsets=[0, 0], shapes=[K, N], target_memory=pl.MemorySpace.Mat)
                return pl.store(pl.matmul(tile_a, tile_b), offsets=[0, 0], output_tensor=c)

            @pl.function(type=pl.FunctionType.Orchestration)
            def orchestrator(
                self,
                a: pl.Tensor[[M, K], pl.BF16],
                b: pl.Tensor[[K, N], pl.BF16],
                out_c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                return self.matmul(a, b, out_c)

        return BStationaryProgram

    def compute_expected(self, tensors, params=None):
        tensors["c"][:] = torch.matmul(tensors["a"].to(torch.float32), tensors["b"].to(torch.float32))


class TestMatmulAutoL0MNGrid(PTOTestCase):
    """BF16 matmul whose [M, N] output exceeds L0c — AutoTileMatmulL0 tiles it into an
    output-stationary M/N grid stored to DDR (the DirectGmPlacer path).

    M=512, N=512, K=64 (bf16): the [512, 512] FP32 output (1 MiB) far exceeds L0c, so
    the chooser picks (256, 128, 64) output-stationary → a 2×4 grid of full-K [256, 128]
    sub-tiles, each stored to its DDR offset.  Validates the M/N grid + direct-store on
    device (the other AutoL0 s-tests are K-only)."""

    __test__ = False

    def __init__(
        self,
        m: int = 512,
        k: int = 64,
        n: int = 512,
        *,
        memory_planner: MemoryPlanner | None = None,
        platform: str | None = None,
        config=None,
    ):
        super().__init__(config, platform=platform, memory_planner=memory_planner)
        self.M = m
        self.K = k
        self.N = n
        self._planner = memory_planner

    def get_name(self) -> str:
        return f"matmul_autol0_mn_grid_{_planner_tag(self._planner)}_{self.M}x{self.K}x{self.N}"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [self.M, self.K], DataType.BF16, init_value=torch.randn),
            TensorSpec("b", [self.K, self.N], DataType.BF16, init_value=torch.randn),
            TensorSpec("c", [self.M, self.N], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        M, K, N = self.M, self.K, self.N

        @pl.program
        class MNGridProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def matmul(
                self,
                a: pl.Tensor[[M, K], pl.BF16],
                b: pl.Tensor[[K, N], pl.BF16],
                c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                tile_a = pl.load(a, offsets=[0, 0], shapes=[M, K], target_memory=pl.MemorySpace.Mat)
                tile_b = pl.load(b, offsets=[0, 0], shapes=[K, N], target_memory=pl.MemorySpace.Mat)
                return pl.store(pl.matmul(tile_a, tile_b), offsets=[0, 0], output_tensor=c)

            @pl.function(type=pl.FunctionType.Orchestration)
            def orchestrator(
                self,
                a: pl.Tensor[[M, K], pl.BF16],
                b: pl.Tensor[[K, N], pl.BF16],
                out_c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                return self.matmul(a, b, out_c)

        return MNGridProgram

    def compute_expected(self, tensors, params=None):
        tensors["c"][:] = torch.matmul(tensors["a"].to(torch.float32), tensors["b"].to(torch.float32))


class TestMatmulAutoL0MNBoundaryPeel(PTOTestCase):
    """BF16 matmul whose chosen tile does not divide M/N — the L-shaped boundary peel.

    M=272, N=416, K=32 (bf16): output [272, 416] exceeds L0c; the chooser picks
    (144, 208, 32) output-stationary.  144 does not divide 272, so the pass pipelines
    the ``[0,144)×[0,416)`` interior and peels the ``[144,272)`` M-tail into straight-line
    partial tiles (no collapse to a tiny exact-divisor tile).  Validates the boundary
    peel on device."""

    __test__ = False

    def __init__(
        self,
        m: int = 272,
        k: int = 32,
        n: int = 416,
        *,
        memory_planner: MemoryPlanner | None = None,
        platform: str | None = None,
        config=None,
    ):
        super().__init__(config, platform=platform, memory_planner=memory_planner)
        self.M = m
        self.K = k
        self.N = n
        self._planner = memory_planner

    def get_name(self) -> str:
        return f"matmul_autol0_mn_boundary_peel_{_planner_tag(self._planner)}_{self.M}x{self.K}x{self.N}"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [self.M, self.K], DataType.BF16, init_value=torch.randn),
            TensorSpec("b", [self.K, self.N], DataType.BF16, init_value=torch.randn),
            TensorSpec("c", [self.M, self.N], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        M, K, N = self.M, self.K, self.N

        @pl.program
        class MNBoundaryPeelProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def matmul(
                self,
                a: pl.Tensor[[M, K], pl.BF16],
                b: pl.Tensor[[K, N], pl.BF16],
                c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                tile_a = pl.load(a, offsets=[0, 0], shapes=[M, K], target_memory=pl.MemorySpace.Mat)
                tile_b = pl.load(b, offsets=[0, 0], shapes=[K, N], target_memory=pl.MemorySpace.Mat)
                return pl.store(pl.matmul(tile_a, tile_b), offsets=[0, 0], output_tensor=c)

            @pl.function(type=pl.FunctionType.Orchestration)
            def orchestrator(
                self,
                a: pl.Tensor[[M, K], pl.BF16],
                b: pl.Tensor[[K, N], pl.BF16],
                out_c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                return self.matmul(a, b, out_c)

        return MNBoundaryPeelProgram

    def compute_expected(self, tensors, params=None):
        tensors["c"][:] = torch.matmul(tensors["a"].to(torch.float32), tensors["b"].to(torch.float32))


class TestMatmulOuterPipelinedBF16(PTOTestCase):
    """BF16 matmul mirroring qwen3 kv_proj's outer-pl.pipeline + if/else pattern.

    A single matmul call gets wrapped in a hand-coded ``pl.pipeline(stage=2)``
    over K_total/K_chunk chunks: ``kb == 0`` does ``pl.matmul`` (init), all
    later iterations do ``pl.matmul_acc``.  AutoTileMatmulL0 then K-tiles the
    inner per-chunk matmul into a 2-iter loop, producing the same nested
    pipeline shape as kv_proj (outer stage=2 around inner stage=2 with
    if/else in between).
    """

    __test__ = False

    def __init__(
        self,
        m: int = 16,
        k_chunk: int = 192,
        n: int = 128,
        num_chunks: int = 8,
        *,
        memory_planner: MemoryPlanner | None = None,
        platform: str | None = None,
        config=None,
    ):
        super().__init__(config, platform=platform, memory_planner=memory_planner)
        self.M = m
        self.K_CHUNK = k_chunk
        self.N = n
        self.NUM_CHUNKS = num_chunks
        self.K = k_chunk * num_chunks
        self._planner = memory_planner

    def get_name(self) -> str:
        return (
            f"matmul_outer_pipe_bf16_{_planner_tag(self._planner)}_"
            f"{self.M}x{self.K}x{self.N}_chunks{self.NUM_CHUNKS}"
        )

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [self.M, self.K], DataType.BF16, init_value=torch.randn),
            TensorSpec("b", [self.K, self.N], DataType.BF16, init_value=torch.randn),
            TensorSpec("c", [self.M, self.N], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        M, K, N, K_CHUNK, NUM_CHUNKS = self.M, self.K, self.N, self.K_CHUNK, self.NUM_CHUNKS

        @pl.program
        class OuterPipeBF16Program:
            @pl.function(type=pl.FunctionType.Orchestration)
            def orchestrator(
                self,
                a: pl.Tensor[[M, K], pl.BF16],
                b: pl.Tensor[[K, N], pl.BF16],
                out_c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                with pl.at(level=pl.Level.CORE_GROUP, name_hint="outer_pipe_matmul"):
                    acc = pl.create_tensor([M, N], dtype=pl.FP32)
                    for kb in pl.pipeline(NUM_CHUNKS, stage=2):
                        k0 = kb * K_CHUNK
                        tile_a = a[:, k0 : k0 + K_CHUNK]
                        tile_b = b[k0 : k0 + K_CHUNK, 0:N]
                        if kb == 0:
                            acc = pl.matmul(tile_a, tile_b, out_dtype=pl.FP32)
                        else:
                            acc = pl.matmul_acc(acc, tile_a, tile_b)
                    out_c = pl.assemble(out_c, acc, [0, 0])
                return out_c

        return OuterPipeBF16Program

    def compute_expected(self, tensors, params=None):
        tensors["c"][:] = torch.matmul(tensors["a"].to(torch.float32), tensors["b"].to(torch.float32))


# ---------------------------------------------------------------------------
# Dual-accumulator gate/up pipeline matmul_acc (#1352 regression)
# Kernel dimensions match gate_up_silu in qwen3_32b_decode_scope3.py.
# ---------------------------------------------------------------------------
_GATE_UP_BATCH_TILE = 16
_GATE_UP_K_CHUNK = 128
_GATE_UP_MLP_OUT_CHUNK = 256
_GATE_UP_NUM_CHUNKS = 4  # total K chunks; prolog uses 2, pipeline(2,4,stage=2) does 2


class TestPipelineMatmulAccGateUp(PTOTestCase):
    """Dual-accumulator gate/up matmul via matmul_acc + pl.pipeline(stage=2).

    Runtime regression for #1352: acc→acc pto.tmov in pipeline matmul_acc.

    Reproduces the gate_up_silu pattern from the Qwen3-32B decode kernel that
    triggered the bug: two independent accumulators (gate_acc, up_acc) are built
    inside a ``pl.at(CORE_GROUP, explicit shard boundaries)`` scope, each following the
    prolog-then-pipeline pattern::

        gate_acc = pl.matmul(x_chunk_0, wg_0, out_dtype=pl.FP32)
        gate_acc = pl.matmul_acc(gate_acc, x_chunk_1, wg_1)
        for kb in pl.pipeline(2, NUM_CHUNKS, stage=2):
            gate_acc = pl.matmul_acc(gate_acc, x_chunk_k, wg_k)

    Computes::

        gate_result[B, N] = x @ wg       (BF16 inputs, FP32 accum)
        up_result[B, N]   = x @ wu       (BF16 inputs, FP32 accum)
        out[B, N]         = (gate_result * up_result), cast to BF16

    Three conditions combine to expose the bug:

    1. **Mat-resident inputs** — ``pl.slice`` passes Mat-space tiles to
       ``pl.matmul`` / ``pl.matmul_acc``, so AutoTileMatmulL0 sees them and
       inserts an inner K-loop (K_CHUNK=128, N=256 → effective L0B = 32 KB <
       128×256×2 B = 64 KB, so ChooseL0Tile picks K_L0=64).

    2. **pl.pipeline(stage=2)** — LowerPipelineLoops replicates the loop body,
       compounding the IterArg nesting around the ``_l0_c`` accumulator variable
       introduced by AutoTileMatmulL0.

    3. **CORE_GROUP + explicit UP_DOWN shard boundaries** — the AIC/AIV split causes MemoryReuse to
       run only on the AIC function.  gate is consumed (to Vec) before the up
       pipeline, so up *reuses* gate's freed Acc buffer.  Before the fix,
       MemoryReuse's greedy pass retyped up's producer/init vars onto gate's
       buffer but left up's loop-carried iter_arg/return_var on its own buffer,
       splitting the chain; YieldFixupMutator then bridged the two Acc buffers
       with ``tile.move acc→acc`` ops that ptoas rejects on Ascend 910 with
       ``'pto.tmov' op expects a supported tmov address-space pair for this
       target``.  The fix (``AlignLoopCarriesToInitMutator`` in
       ``src/ir/transforms/memory_reuse_pass.cpp``) re-aligns loop-carried
       MemRefs to their reused init top-down, so the whole up chain lands on the
       single reused Acc buffer and no acc→acc move is ever inserted.

    Explicit ``pl.split_aiv(2, mode=UP_DOWN)`` regions with ``pl.aiv_shard``
    at C->V crossings create the AIC/AIV split. No ``auto_chunk`` is used;
    K-pipeline iterations belong to the same cube accumulation.

    Usage note on sequential consumption
    -------------------------------------
    Because MemoryReuse legitimately reuses *one* physical Acc buffer for both
    gate_acc and up_acc (gate is dead by the time up runs), the final add must
    read each accumulator **at the point where that buffer holds its correct
    value**:

    - After the gate pipeline completes, the buffer = gate result.
      → cast gate_acc to BF16 (Vec space) **before** the up pipeline starts.
    - After the up pipeline completes, the buffer = up result.
      → read up_acc **after** the up pipeline.

    This is exactly the access order used in the Qwen3-32B gate_up_silu kernel:
    gate is consumed (cast + silu) between the two pipeline loops, so by the time
    the up pipeline overwrites the shared buffer the gate value has already been
    saved.
    """

    __test__ = False

    def __init__(
        self,
        batch: int = _GATE_UP_BATCH_TILE,
        k_chunk: int = _GATE_UP_K_CHUNK,
        n: int = _GATE_UP_MLP_OUT_CHUNK,
        num_chunks: int = _GATE_UP_NUM_CHUNKS,
        *,
        platform: str | None = None,
        config=None,
    ):
        super().__init__(config, platform=platform)
        self.BATCH = batch
        self.K_CHUNK = k_chunk
        self.N = n
        self.NUM_CHUNKS = num_chunks
        self.K = k_chunk * num_chunks

    def get_name(self) -> str:
        return f"pipeline_matmul_acc_gate_up_{self.BATCH}x{self.K}x{self.N}_chunks{self.NUM_CHUNKS}"

    def define_tensors(self) -> list[TensorSpec]:
        K = self.K
        return [
            TensorSpec(
                "x", [self.BATCH, K], DataType.BF16, init_value=lambda: (torch.rand(self.BATCH, K) - 0.5) * 2
            ),
            TensorSpec(
                "wg", [K, self.N], DataType.BF16, init_value=lambda: (torch.rand(K, self.N) - 0.5) / K**0.5
            ),
            TensorSpec(
                "wu", [K, self.N], DataType.BF16, init_value=lambda: (torch.rand(K, self.N) - 0.5) / K**0.5
            ),
            TensorSpec("out", [self.BATCH, self.N], DataType.BF16, is_output=True),
        ]

    def get_program(self) -> Any:
        BATCH = self.BATCH
        K_CHUNK = self.K_CHUNK
        N = self.N
        NUM_CHUNKS = self.NUM_CHUNKS

        @pl.jit
        def pipeline_gate_up(
            x: pl.Tensor[[BATCH, K_CHUNK * NUM_CHUNKS], pl.BF16],
            wg: pl.Tensor[[K_CHUNK * NUM_CHUNKS, N], pl.BF16],
            wu: pl.Tensor[[K_CHUNK * NUM_CHUNKS, N], pl.BF16],
            out: pl.Out[pl.Tensor[[BATCH, N], pl.BF16]],
        ) -> pl.Tensor[[BATCH, N], pl.BF16]:
            # Mirror the exact gate_up_silu structure from qwen3_32b:
            # Explicit UP_DOWN boundaries trigger the AIC/AIV split that causes
            # MemoryReuse to run on the AIC function, where the two
            # concurrent same-shape accumulators expose the MemRef-base
            # mismatch that triggers the acc→acc pto.tmov bug (#1352).
            #
            # out_tile is a separate DDR BF16 staging tensor used as an
            # intermediate write target before the final assemble into the
            # caller-provided ``out``.  Assembling a BF16 Vec tile directly
            # into the caller's DDR ND tensor (via TStore NZ→ND) fails with
            # a layout mismatch on A2/A3; routing through a fresh DDR
            # staging tensor (allocated here via pl.create_tensor) and then
            # assembling that into ``out`` avoids the restriction.  The
            # name "out_tile" is historical; this is a Tensor, not a Tile.
            out_tile = pl.create_tensor([BATCH, N], dtype=pl.BF16)

            with pl.at(
                level=pl.Level.CORE_GROUP,
                name_hint="gate_up_pipeline_acc",
            ):
                # Prolog: unrolled first two K_CHUNK slices
                x0 = pl.slice(x, [BATCH, K_CHUNK], [0, 0])
                x1 = pl.slice(x, [BATCH, K_CHUNK], [0, K_CHUNK])
                wg0 = pl.slice(wg, [K_CHUNK, N], [0, 0])
                wg1 = pl.slice(wg, [K_CHUNK, N], [K_CHUNK, 0])
                wu0 = pl.slice(wu, [K_CHUNK, N], [0, 0])
                wu1 = pl.slice(wu, [K_CHUNK, N], [K_CHUNK, 0])

                # Gate projection — mirrors the exact structure in qwen3_32b
                # gate_up_silu: each of gate and up has its OWN independent
                # pl.pipeline loop.  Two separate pipeline loops over the
                # same K range produce two independent IterArg chains for
                # gate_acc and up_acc.  LowerPipelineLoops replicates each
                # loop body separately, making MemoryReuse more likely to
                # leave the _l0_c bases of gate and up ununified with the
                # outer acc bases — the condition that exposes #1352.
                gate_acc = pl.matmul(x0, wg0, out_dtype=pl.FP32)
                gate_acc = pl.matmul_acc(gate_acc, x1, wg1)
                for kb in pl.pipeline(2, NUM_CHUNKS, stage=2):
                    k0 = kb * K_CHUNK
                    xk = pl.slice(x, [BATCH, K_CHUNK], [0, k0])
                    wgk = pl.slice(wg, [K_CHUNK, N], [k0, 0])
                    gate_acc = pl.matmul_acc(gate_acc, xk, wgk)

                # --- match the exact Qwen3-32B consumption ordering ---
                # In the model, gate_acc is first consumed by:
                #   sigmoid = recip(add(exp(neg(gate_acc)), 1.0))
                # which is a Vec operation that forces the compiler to
                # emit a tpush for gate_acc BEFORE the up pipeline starts.
                # Without this intermediate use, both tpushes would be
                # scheduled after both pipelines, so gate_acc's tpop would
                # read the shared Acc buffer = up_final (wrong).
                #
                # Here we approximate sigmoid with a no-op-equivalent
                # pl.add(gate_acc, 0.0) that forces the tpush between the
                # two pipelines.  gate_fp32 is a Vec FP32 tile that
                # correctly captures gate_final at this point.
                for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                    gate_half = pl.aiv_shard(gate_acc)
                    gate_fp32 = pl.add(gate_half, 0.0)

                # Up projection — independent pipeline loop, same shape.
                # AIC overwrites the shared Acc buffer with up values here;
                # gate_fp32 is already in Vec space so it is unaffected.
                up_acc = pl.matmul(x0, wu0, out_dtype=pl.FP32)
                up_acc = pl.matmul_acc(up_acc, x1, wu1)
                for kb in pl.pipeline(2, NUM_CHUNKS, stage=2):
                    k0 = kb * K_CHUNK
                    xk = pl.slice(x, [BATCH, K_CHUNK], [0, k0])
                    wuk = pl.slice(wu, [K_CHUNK, N], [k0, 0])
                    up_acc = pl.matmul_acc(up_acc, xk, wuk)

                # gate_fp32 × up_acc (FP32 tmul, supported on A2/A3).
                # up_acc's tpush happens after the up pipeline, reading
                # the shared Acc buffer = up_final ✓.
                for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                    up_half = pl.aiv_shard(up_acc)
                    combined = pl.mul(gate_fp32, up_half)
                    combined_bf16 = pl.cast(combined, pl.BF16)
                    out_tile = pl.assemble(out_tile, combined_bf16, [lane * (BATCH // 2), 0])

            out = pl.assemble(out, out_tile, [0, 0])
            return out

        return pipeline_gate_up.specialize()

    def compute_expected(self, tensors, params=None):
        x = tensors["x"].to(torch.float32)
        wg = tensors["wg"].to(torch.float32)
        wu = tensors["wu"].to(torch.float32)
        gate = torch.matmul(x, wg)
        up = torch.matmul(x, wu)
        tensors["out"][:] = (gate * up).to(torch.bfloat16)


# =============================================================================
# pytest test functions
# =============================================================================

_MATMUL_SHAPES = [(64, 64, 64), (128, 64, 128), (64, 128, 64)]
_TRANSPOSE_SHAPES = [(64, 64, 64), (128, 64, 128), (64, 128, 64), (32, 64, 32)]
# Every row is (M, K, N, chosen k). These shapes remain K-only single-C plans
# even when the PTOAS planner permits automatic accumulator double buffering.
_AUTOL0_K_SPLIT_SHAPES = [
    (16, 128, 128, 64),
    (64, 192, 128, 64),
    (64, 384, 256, 32),
    (128, 384, 64, 64),
]
# Tolerance for AutoL0 K-split: HW reduces K chunks in a different order than
# torch's BLAS reference. The resulting FP32 drift scales with K and reaches
# ~1.6e-5 for the K=384 coverage near cancellation, where rtol contributes
# little; keep a strict relative tolerance but allow the expected absolute drift.
_AUTOL0_RTOL = 1e-4
_AUTOL0_ATOL = 5e-5
# BF16 matmul mirroring qwen3_decode kv_proj/q_proj per-matmul shape
# (BATCH=16, K_CHUNK=128, OUT_CHUNK=256). Same 2-iter K-loop, BF16 inputs +
# FP32 accumulator.
_AUTOL0_BF16_SHAPES = [(16, 128, 256)]


class TestSharedKVMatmul(PTOTestCase):
    """``qk = q @ kv^T`` and ``pv = p @ kv`` where a NON-SQUARE ``kv`` [N, K] is
    one sliced, shared operand feeding both b_trans=True and b_trans=False.

    A single sliced ``kv`` is consumed by both a b_trans=True and a b_trans=False
    matmul (issue #1776). The compiler must emit ONE GM->L1 load and reinterpret
    it for the transposed use via a zero-copy ``tile.transpose_view`` view (NZ<->ZN)
    aliasing the same L1 buffer. Because ``kv`` is non-square, ``qk`` and ``pv``
    have different shapes and cannot be summed, so each is a separate output.
    """

    __test__ = False

    def __init__(self, m: int = 16, k: int = 64, n: int = 128, *, platform: str | None = None, config=None):
        super().__init__(config, platform=platform)
        self.M = m
        self.K = k
        self.N = n  # non-square kv [N, K]

    def get_name(self) -> str:
        return f"shared_kv_matmul_{self.M}x{self.K}x{self.N}"

    def define_tensors(self) -> list[TensorSpec]:
        M, K, N = self.M, self.K, self.N
        return [
            TensorSpec("q", [M, K], DataType.FP32, init_value=torch.randn),
            TensorSpec("p", [M, N], DataType.FP32, init_value=torch.randn),
            # Sliced down to [N, K] so the load is a real (partial) tensor.slice.
            TensorSpec("kv_src", [2 * N, K], DataType.FP32, init_value=torch.randn),
            TensorSpec("c_qk", [M, N], DataType.FP32, is_output=True),
            TensorSpec("c_pv", [M, K], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        M, K, N = self.M, self.K, self.N
        NN = 2 * N

        @pl.program
        class SharedKVProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def shared_kv(
                self,
                q: pl.Tensor[[M, K], pl.FP32],
                p: pl.Tensor[[M, N], pl.FP32],
                kv_src: pl.Tensor[[NN, K], pl.FP32],
                c_qk: pl.Out[pl.Tensor[[M, N], pl.FP32]],
                c_pv: pl.Out[pl.Tensor[[M, K], pl.FP32]],
            ) -> tuple[pl.Tensor[[M, N], pl.FP32], pl.Tensor[[M, K], pl.FP32]]:
                # ONE sliced NON-SQUARE KV consumed by both matmuls -> ONE GM->L1 load.
                kv = kv_src[0:N, 0:K]
                # b_trans=True reads kv transposed via a zero-copy tile.transpose_view view.
                qk = pl.matmul(q, kv, b_trans=True, out_dtype=pl.FP32)  # [M, N]
                # b_trans=False reads the same buffer in its natural orientation.
                pv = pl.matmul(p, kv, out_dtype=pl.FP32)  # [M, K]
                c_qk = pl.assemble(c_qk, qk, offset=[0, 0])
                c_pv = pl.assemble(c_pv, pv, offset=[0, 0])
                return c_qk, c_pv

            @pl.function(type=pl.FunctionType.Orchestration)
            def orchestrator(
                self,
                q: pl.Tensor[[M, K], pl.FP32],
                p: pl.Tensor[[M, N], pl.FP32],
                kv_src: pl.Tensor[[NN, K], pl.FP32],
                out_qk: pl.Out[pl.Tensor[[M, N], pl.FP32]],
                out_pv: pl.Out[pl.Tensor[[M, K], pl.FP32]],
            ) -> tuple[pl.Tensor[[M, N], pl.FP32], pl.Tensor[[M, K], pl.FP32]]:
                out_qk, out_pv = self.shared_kv(q, p, kv_src, out_qk, out_pv)
                return out_qk, out_pv

        return SharedKVProgram

    def compute_expected(self, tensors, params=None):
        q = tensors["q"].to(torch.float32)
        p = tensors["p"].to(torch.float32)
        kv = tensors["kv_src"][: self.N, : self.K].to(torch.float32)
        tensors["c_qk"][:] = torch.matmul(q, kv.T)
        tensors["c_pv"][:] = torch.matmul(p, kv)


class TestATransMatmul(PTOTestCase):
    """``c = a^T @ b`` via a 2D ``a_trans=True`` matmul (issue #1776).

    The LHS/Left cube operand loads in its NATURAL (NZ) orientation and is
    reinterpreted by a zero-copy ``tile.transpose_view`` view (NZ<->ZN), exactly
    mirroring the b_trans path but on the A operand. Only the b_trans view path
    had numerical coverage; this validates that the A-operand NZ<->ZN duality is
    numerically equivalent on real hardware.
    """

    __test__ = False

    def __init__(self, m: int = 16, k: int = 64, n: int = 128, *, platform: str | None = None, config=None):
        super().__init__(config, platform=platform)
        self.M = m
        self.K = k
        self.N = n

    def get_name(self) -> str:
        return f"a_trans_matmul_{self.M}x{self.K}x{self.N}"

    def define_tensors(self) -> list[TensorSpec]:
        M, K, N = self.M, self.K, self.N
        return [
            TensorSpec("a", [K, M], DataType.FP32, init_value=torch.randn),
            TensorSpec("b", [K, N], DataType.FP32, init_value=torch.randn),
            TensorSpec("c", [M, N], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        M, K, N = self.M, self.K, self.N

        @pl.program
        class ATransProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def a_trans_mm(
                self,
                a: pl.Tensor[[K, M], pl.FP32],
                b: pl.Tensor[[K, N], pl.FP32],
                c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                # a_trans=True: a loads natural (NZ) and is reinterpreted as its
                # transpose via a zero-copy tile.transpose_view view (NZ<->ZN).
                cm = pl.matmul(a, b, a_trans=True, out_dtype=pl.FP32)  # a^T @ b -> [M, N]
                out_c = pl.assemble(c, cm, offset=[0, 0])
                return out_c

            @pl.function(type=pl.FunctionType.Orchestration)
            def orchestrator(
                self,
                a: pl.Tensor[[K, M], pl.FP32],
                b: pl.Tensor[[K, N], pl.FP32],
                c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                out_c = self.a_trans_mm(a, b, c)
                return out_c

        return ATransProgram

    def compute_expected(self, tensors, params=None):
        a = tensors["a"].to(torch.float32)
        b = tensors["b"].to(torch.float32)
        tensors["c"][:] = torch.matmul(a.T, b)


class TestMixedAddBTrans(PTOTestCase):
    """Mixed-kernel probe: a Vec compute result feeds a ``b_trans=True`` 2D matmul.

    ``bt = b0 + b1`` is a vector (Vec/UB) op result; ``c = a @ bt^T``. The
    transposed operand originates from a compute op, NOT a load, so the
    transpose cannot ride a transposed load. This exercises whether the 2D
    ``tile.transpose_view`` + Vec->Mat ``tile.move`` path transposes a
    compute-sourced operand correctly. Probe for the ND batch_matmul migration.
    """

    __test__ = False

    def __init__(self, m: int = 16, k: int = 64, n: int = 128, *, platform: str | None = None, config=None):
        super().__init__(config, platform=platform)
        if config is None:
            self.config.rtol = _FP32_MATMUL_RTOL
            self.config.atol = _FP32_MATMUL_ATOL
        self.M = m
        self.K = k
        self.N = n

    def get_name(self) -> str:
        return f"mixed_add_btrans_{self.M}x{self.K}x{self.N}"

    def define_tensors(self) -> list[TensorSpec]:
        M, K, N = self.M, self.K, self.N
        return [
            TensorSpec("a", [M, K], DataType.FP32, init_value=torch.randn),
            TensorSpec("b0", [N, K], DataType.FP32, init_value=torch.randn),
            TensorSpec("b1", [N, K], DataType.FP32, init_value=torch.randn),
            TensorSpec("c", [M, N], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        M, K, N = self.M, self.K, self.N

        @pl.program
        class MixedAddBTransProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def mixed_add_btrans(
                self,
                a: pl.Tensor[[M, K], pl.FP32],
                b0: pl.Tensor[[N, K], pl.FP32],
                b1: pl.Tensor[[N, K], pl.FP32],
                c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                bt = pl.add(b0, b1)  # Vec compute -> [N, K]
                cm = pl.matmul(a, bt, b_trans=True, out_dtype=pl.FP32)  # a @ bt^T -> [M, N]
                out_c = pl.assemble(c, cm, offset=[0, 0])
                return out_c

            @pl.function(type=pl.FunctionType.Orchestration)
            def orchestrator(
                self,
                a: pl.Tensor[[M, K], pl.FP32],
                b0: pl.Tensor[[N, K], pl.FP32],
                b1: pl.Tensor[[N, K], pl.FP32],
                out_c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                out_c = self.mixed_add_btrans(a, b0, b1, out_c)
                return out_c

        return MixedAddBTransProgram

    def compute_expected(self, tensors, params=None):
        a = tensors["a"].to(torch.float32)
        bt = tensors["b0"].to(torch.float32) + tensors["b1"].to(torch.float32)
        tensors["c"][:] = torch.matmul(a, bt.T)


class TestMatmulOperations:
    """Test suite for matrix multiplication (matmul) operations."""

    @pytest.mark.parametrize("platform", PLATFORMS)
    @pytest.mark.parametrize("m,k,n", _MATMUL_SHAPES)
    def test_matmul(self, test_runner, platform, m, k, n):
        """Test matmul with configurable matrix dimensions."""
        result = test_runner.run(TestMatmul(m=m, k=k, n=n, platform=platform))
        assert result.passed, f"Test failed: {result.error}"

    @pytest.mark.parametrize("platform", PLATFORMS)
    @pytest.mark.parametrize("m,k,n", _TRANSPOSE_SHAPES)
    def test_matmul_btranspose(self, test_runner, platform, m, k, n):
        """Test matmul with B transposed (C = A @ B^T)."""
        result = test_runner.run(TestMatmulBTranspose(m=m, k=k, n=n, platform=platform))
        assert result.passed, f"Test failed: {result.error}"

    @pytest.mark.parametrize("platform", PLATFORMS)
    @pytest.mark.parametrize("m,k,n", _TRANSPOSE_SHAPES)
    def test_matmul_atranspose(self, test_runner, platform, m, k, n):
        """Test matmul with A transposed (C = A^T @ B)."""
        result = test_runner.run(TestMatmulATranspose(m=m, k=k, n=n, platform=platform))
        assert result.passed, f"Test failed: {result.error}"

    @pytest.mark.parametrize("platform", PLATFORMS)
    @pytest.mark.parametrize("m,k,n", _TRANSPOSE_SHAPES)
    def test_matmul_abtranspose(self, test_runner, platform, m, k, n):
        """Test matmul with both A and B transposed (C = A^T @ B^T)."""
        result = test_runner.run(TestMatmulABTranspose(m=m, k=k, n=n, platform=platform))
        assert result.passed, f"Test failed: {result.error}"

    @pytest.mark.parametrize("platform", PLATFORMS)
    @pytest.mark.parametrize("m,k,n", [(16, 64, 128)])
    def test_matmul_mixed_add_btranspose(self, test_runner, platform, m, k, n):
        """Mixed-kernel: a Vec compute (add) result feeds a b_trans=True 2D matmul."""
        result = test_runner.run(TestMixedAddBTrans(m=m, k=k, n=n, platform=platform))
        assert result.passed, f"Test failed: {result.error}"

    def test_matmulacc(self, test_config):
        """Test matmul_acc_64 (@pl.jit): K=64 split into two K=32 chunks."""
        matmul_acc_64._cache.clear()
        torch.manual_seed(0)
        a = torch.randn(64, 64, dtype=torch.float32)
        b = torch.randn(64, 64, dtype=torch.float32)
        c = torch.zeros((64, 64), dtype=torch.float32)
        compiled = matmul_acc_64.compile(a, b, c, config=test_config)
        compiled(a, b, c, config=test_config)
        expected = torch.matmul(a, b)
        assert torch.allclose(c, expected, rtol=1e-3, atol=1e-3), (
            f"matmul_acc_64 failed: max diff = {(c - expected).abs().max().item()}"
        )

    @pytest.mark.platforms("a2a3", "a2a3sim")
    @pytest.mark.parametrize("platform", PLATFORMS)
    @pytest.mark.parametrize("planner", _AUTOL0_PLANNERS)
    @pytest.mark.parametrize("m,k,n,l0_k", _AUTOL0_K_SPLIT_SHAPES)
    def test_matmul_autol0(self, test_runner, platform, planner, m, k, n, l0_k):
        """910 FP32 operands — calibrated K-split schedules under every planner."""
        choice = _choose_a2a3_l0(m, k, n, planner=planner, bytes_a=4, bytes_b=4, direct_store=True)
        assert (choice.m, choice.n, choice.k) == (m, n, l0_k)
        assert choice.stationarity == _core_passes.l0_tile_chooser.Stationarity.OutputStationary
        assert not choice.double_buffer_c
        assert choice.k < k, "the system case must exercise a real K split"
        cfg = RunConfig(platform=platform, rtol=_AUTOL0_RTOL, atol=_AUTOL0_ATOL)
        result = test_runner.run(
            TestMatmulAutoL0(
                m=m,
                k=k,
                n=n,
                memory_planner=planner,
                platform=platform,
                config=cfg,
            )
        )
        assert result.passed, f"Test failed: {result.error}"

    @pytest.mark.parametrize("platform", PLATFORMS)
    @pytest.mark.parametrize("planner", _AUTOL0_PLANNERS)
    @pytest.mark.parametrize("m,k,n", _AUTOL0_BF16_SHAPES)
    def test_matmul_autol0_bf16(self, test_runner, platform, planner, m, k, n):
        """BF16 matmul on Mat-resident operands — qwen3 kv_proj per-matmul shape."""
        cfg = RunConfig(platform=platform, rtol=_AUTOL0_RTOL, atol=_AUTOL0_ATOL)
        result = test_runner.run(
            TestMatmulAutoL0BF16(
                m=m,
                k=k,
                n=n,
                memory_planner=planner,
                platform=platform,
                config=cfg,
            )
        )
        assert result.passed, f"Test failed: {result.error}"

    # --- Roofline-chooser paths: K-boundary peel, operand-stationary, Mat-scratch ---

    @pytest.mark.parametrize("platform", PLATFORMS)
    @pytest.mark.parametrize("planner", _AUTOL0_PLANNERS)
    def test_matmul_autol0_nonaligned_k(self, test_runner, platform, planner):
        """Non-divisor k (128x688x192): AutoTileMatmulL0 pipelines the 8 full k=80
        blocks and peels a straight-line matmul_acc tail of 48 (all 16-aligned).
        Validates the K-boundary peel numerically on device. (N=192 keeps the pick on
        the k=80 codegen-clean peel; see the case class docstring.)"""
        cfg = RunConfig(platform=platform, rtol=2e-3, atol=2e-3)
        result = test_runner.run(
            TestMatmulAutoL0NonAlignedK(
                memory_planner=planner,
                platform=platform,
                config=cfg,
            )
        )
        assert result.passed, f"Test failed: {result.error}"

    @pytest.mark.platforms("a2a3", "a2a3sim")
    @pytest.mark.parametrize("platform", PLATFORMS)
    @pytest.mark.parametrize(
        "planner,m,k,n,expected_tile",
        [
            pytest.param(MemoryPlanner.PYPTO, 256, 128, 544, (256, 128, 128), id="pypto"),
            pytest.param(MemoryPlanner.DSA_RP, 48, 352, 96, (48, 96, 32), id="dsa_rp"),
            pytest.param(MemoryPlanner.PTOAS, 48, 352, 96, (48, 32, 352), id="ptoas"),
        ],
    )
    def test_matmul_autol0_a_stationary(self, test_runner, platform, planner, m, k, n, expected_tile):
        """Keep the historical shapes with planner-specific accumulator policy."""
        choice = _choose_a2a3_l0(m, k, n, planner=planner, bytes_a=2, bytes_b=2, direct_store=True)
        assert (choice.m, choice.n, choice.k) == expected_tile
        expected_stationarity = (
            _core_passes.l0_tile_chooser.Stationarity.AStationary
            if planner != MemoryPlanner.DSA_RP
            else _core_passes.l0_tile_chooser.Stationarity.OutputStationary
        )
        assert choice.stationarity == expected_stationarity
        assert choice.double_buffer_c == (planner == MemoryPlanner.PTOAS)
        cfg = RunConfig(platform=platform, rtol=2e-3, atol=2e-3)
        result = test_runner.run(
            TestMatmulAutoL0AStationary(
                m=m,
                k=k,
                n=n,
                memory_planner=planner,
                platform=platform,
                config=cfg,
            )
        )
        assert result.passed, f"Test failed: {result.error}"

    @pytest.mark.parametrize(
        "planner,platform",
        [
            pytest.param(
                planner,
                platform,
                id=f"{_planner_tag(planner)}-{platform}",
                # A false skipif also disables this harness's batch discovery.
                # Attach a skip only to the diagnosed planner/target pair.
                marks=pytest.mark.skip(
                    reason=(
                        "Pre-existing PTOAS A5 Left packing: the 64-KiB producer followed by two "
                        "32-KiB consumer buffers requests 96 KiB against 64 KiB; native Tile/Buffer "
                        "regressions track this exact overflow as a strict expected failure"
                    ),
                )
                if planner == MemoryPlanner.PTOAS and platform in ("a5", "a5sim")
                else (),
            )
            for planner in (MemoryPlanner.PYPTO, MemoryPlanner.DSA_RP, MemoryPlanner.PTOAS)
            for platform in ALL_PLATFORM_IDS
        ],
    )
    def test_chained_matmul_mat_scratch(self, test_runner, platform, planner):
        """Chained (a@b)@e with the oversized intermediate kept on-chip in an L1/Mat
        scratch (per-sub-tile Acc->Mat assembles, bf16 downcast fused), consumed by
        the second matmul from L1 — no DDR round-trip. Validates the Mat-scratch
        assembly path numerically on device. Weights are scaled 1/sqrt(fan-in) so the
        bf16 intermediate keeps the output O(1) (see define_tensors) -- a per-element
        allclose at rtol=atol=2e-2 is then robust on the chain's cancellation elements."""
        cfg = RunConfig(platform=platform, rtol=2e-2, atol=2e-2)
        result = test_runner.run(
            TestChainedMatmulMatScratch(
                memory_planner=planner,
                platform=platform,
                config=cfg,
            )
        )
        assert result.passed, f"Test failed: {result.error}"

    @pytest.mark.platforms("a2a3", "a2a3sim")
    @pytest.mark.parametrize("platform", PLATFORMS)
    def test_chained_matmul_mat_scratch_issue_1908_dsa_rp_dbc(self, test_runner, platform):
        """DSA_RP retains the single-C operand-stationary #1908 layout.

        The producer's held 64 KiB L0B panel precedes the consumer's two
        smaller pipelined L0B buffers. DSA_RP must retain the chooser-selected
        operand-stationary schedule without automatic dbC and execute correctly.
        """
        planner = MemoryPlanner.DSA_RP
        case = TestChainedMatmulMatScratch(
            m=128,
            k=128,
            nmid=512,
            n=64,
            memory_planner=planner,
            platform=platform,
            config=RunConfig(platform=platform, rtol=2e-2, atol=2e-2),
        )
        printed = _printed_through_auto_tile(case.get_program(), planner)
        assert "pl.range(" in printed
        assert "pipeline_double_buffer_c" not in printed

        result = test_runner.run(case)
        assert result.passed, f"Test failed: {result.error}"

    @pytest.mark.platforms("a2a3", "a2a3sim")
    @pytest.mark.parametrize("platform", PLATFORMS)
    @pytest.mark.parametrize(
        "planner,m,k,n,expected_tile",
        [
            pytest.param(MemoryPlanner.PYPTO, 192, 64, 512, (64, 512, 64), id="pypto"),
            pytest.param(MemoryPlanner.DSA_RP, 64, 80, 256, (64, 256, 16), id="dsa_rp"),
            pytest.param(MemoryPlanner.PTOAS, 64, 80, 256, (32, 256, 80), id="ptoas"),
        ],
    )
    def test_matmul_autol0_b_stationary(self, test_runner, platform, planner, m, k, n, expected_tile):
        """Keep the historical shapes with planner-specific accumulator policy."""
        choice = _choose_a2a3_l0(m, k, n, planner=planner, bytes_a=2, bytes_b=2, direct_store=True)
        assert (choice.m, choice.n, choice.k) == expected_tile
        expected_stationarity = (
            _core_passes.l0_tile_chooser.Stationarity.BStationary
            if planner != MemoryPlanner.DSA_RP
            else _core_passes.l0_tile_chooser.Stationarity.OutputStationary
        )
        assert choice.stationarity == expected_stationarity
        assert choice.double_buffer_c == (planner == MemoryPlanner.PTOAS)
        cfg = RunConfig(platform=platform, rtol=2e-3, atol=2e-3)
        result = test_runner.run(
            TestMatmulAutoL0BStationary(
                m=m,
                k=k,
                n=n,
                memory_planner=planner,
                platform=platform,
                config=cfg,
            )
        )
        assert result.passed, f"Test failed: {result.error}"

    @pytest.mark.parametrize("platform", PLATFORMS)
    @pytest.mark.parametrize("planner", _AUTOL0_PLANNERS)
    def test_matmul_autol0_mn_grid(self, test_runner, platform, planner):
        """Output-stationary M/N grid stored to DDR (512x512x64) — the DirectGmPlacer
        path on a large output (the other AutoL0 s-tests are K-only)."""
        cfg = RunConfig(platform=platform, rtol=2e-3, atol=2e-3)
        result = test_runner.run(
            TestMatmulAutoL0MNGrid(
                memory_planner=planner,
                platform=platform,
                config=cfg,
            )
        )
        assert result.passed, f"Test failed: {result.error}"

    @pytest.mark.parametrize("platform", PLATFORMS)
    @pytest.mark.parametrize("planner", _AUTOL0_PLANNERS)
    def test_matmul_autol0_mn_boundary_peel(self, test_runner, platform, planner):
        """M/N grid whose tile does not divide M/N (272x416x32) — the L-shaped boundary
        peeled into straight-line partial tiles."""
        cfg = RunConfig(platform=platform, rtol=2e-3, atol=2e-3)
        result = test_runner.run(
            TestMatmulAutoL0MNBoundaryPeel(
                memory_planner=planner,
                platform=platform,
                config=cfg,
            )
        )
        assert result.passed, f"Test failed: {result.error}"

    @pytest.mark.parametrize("platform", PLATFORMS)
    @pytest.mark.parametrize("planner", _AUTOL0_PLANNERS)
    def test_matmul_outer_pipelined_bf16(self, test_runner, platform, planner):
        """qwen3 kv_proj-shaped pattern: outer pl.pipeline(stage=2) wrapping
        if/else matmul/matmul_acc with AutoTileMatmulL0 K-tiling inside. This was
        previously skipped for a device hang; run it under every planner to guard
        the loop-carried accumulator and nested-pipeline fixes."""
        cfg = RunConfig(platform=platform, rtol=2e-3, atol=2e-3)
        case = TestMatmulOuterPipelinedBF16(
            memory_planner=planner,
            platform=platform,
            config=cfg,
        )
        # PyPTO/DSA-RP choose the complete canonical reduction once. PTOAS
        # retains ordinary per-call K tiling for backend-placement compatibility.
        canonical_schedule = planner != MemoryPlanner.PTOAS
        choice = _choose_a2a3_l0(
            case.M,
            case.K_CHUNK,
            case.N,
            planner=planner,
            bytes_a=2,
            bytes_b=2,
            reduction_iterations=case.NUM_CHUNKS if canonical_schedule else 1,
            reduction_pipeline_stages=2 if canonical_schedule else 1,
            independent_output_tiles=canonical_schedule,
        )
        assert not choice.double_buffer_c, "the nested-pipeline case must retain a K-only inner split"
        assert choice.k < case.K_CHUNK, "the inner per-chunk matmul must be K-tiled"
        printed = _printed_through_auto_tile(case.get_program(), planner)
        outer_pipeline = f"pl.pipeline({case.NUM_CHUNKS}, stage=2"
        inner_pipeline = f"pl.pipeline(0, {case.K_CHUNK}, {choice.k},"
        assert printed.count(outer_pipeline) == 1
        assert printed.count(inner_pipeline) == 2, "both outer if/else branches need an inner K pipeline"
        lines = printed.splitlines()
        outer_i = next(i for i, line in enumerate(lines) if outer_pipeline in line)
        inner_indices = [i for i, line in enumerate(lines) if inner_pipeline in line]
        outer_indent = len(lines[outer_i]) - len(lines[outer_i].lstrip())
        assert all(
            i > outer_i and len(lines[i]) - len(lines[i].lstrip()) > outer_indent for i in inner_indices
        )
        result = test_runner.run(case)
        assert result.passed, f"Test failed: {result.error}"

    @pytest.mark.parametrize("platform", PLATFORMS)
    def test_pipeline_matmul_acc_gate_up(self, test_runner, platform):
        """gate+up dual-accumulator matmul_acc with pl.pipeline(stage=2) (#1352).

        This reproduces the exact gate_up_silu kernel shape from Qwen3-32B
        that triggered 'pto.tmov expects a supported tmov address-space pair'
        on Ascend 910.  Without the MemoryReuse fix (AlignLoopCarriesToInit)
        the kernel fails to compile; with the fix the up accumulator's chain
        lands on a single reused Acc buffer, so no acc→acc move is emitted and
        the kernel compiles and produces numerically correct results.
        """
        # BF16 output: product of two scaled matmul results (~K=512 accumulations).
        # Inputs are scaled (weights by 1/sqrt(K)) to keep output magnitude small,
        # matching the qwen3_32b_decode_scope3 initialization pattern.
        cfg = RunConfig(rtol=1e-3, atol=1e-3)
        result = test_runner.run(TestPipelineMatmulAccGateUp(platform=platform, config=cfg))
        assert result.passed, f"Test failed: {result.error}"

    # --- Shared-KV / NZ<->ZN b_trans view test (#1776) -------------------------

    @pytest.mark.parametrize("platform", PLATFORMS)
    @pytest.mark.parametrize("m,k,n", [(16, 64, 128), (16, 128, 64)])
    def test_shared_kv_matmul(self, test_runner, platform, m, k, n):
        """One GM->L1 load + zero-copy NZ<->ZN view feeding QK and PV over a
        NON-SQUARE kv [N, K]; both outputs must match.

        FP32 cube matmul vs torch fp32 golden differs by accumulation-order rounding,
        so use a realistic tolerance rather than bit-exact.
        """
        cfg = RunConfig(platform=platform, rtol=1e-3, atol=1e-3)
        result = test_runner.run(TestSharedKVMatmul(m=m, k=k, n=n, platform=platform, config=cfg))
        assert result.passed, f"Test failed: {result.error}"

    # --- a_trans NZ<->ZN view test (#1776) -------------------------------------

    @pytest.mark.parametrize("platform", PLATFORMS)
    @pytest.mark.parametrize("m,k,n", [(16, 64, 128), (16, 128, 64)])
    def test_a_trans_matmul(self, test_runner, platform, m, k, n):
        """2D a_trans=True matmul: the LHS loads natural and is reinterpreted by a
        zero-copy NZ<->ZN view on the Left cube operand, mirroring the b_trans
        view but on the A side (#1776). Validates a_trans view numerics."""
        cfg = RunConfig(platform=platform, rtol=1e-3, atol=1e-3)
        result = test_runner.run(TestATransMatmul(m=m, k=k, n=n, platform=platform, config=cfg))
        assert result.passed, f"Test failed: {result.error}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
