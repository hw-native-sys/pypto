# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""End-to-end test for issue #1564: cube matmul -> per-row scatter to distinct
GM rows fused in one ``CORE_GROUP`` scope.

A single ``pl.matmul`` writes its FP32 result into a scope-local
``create_tensor`` (``kv_final``); a per-row loop then casts each row and
scatters it to a **distinct, strided** GM row of ``cache`` (row ``b * CACHE``).
On Ascend910 this lowers to an AIC cube kernel (the matmul, storing ``kv_final``
to GM) and an AIV vector kernel (the scatter, reading ``kv_final`` back from GM).

Two independent codegen bugs corrupted the output (both fixed in this change):

1. **Scratch aliased onto the output.** ``FuseCreateAssembleToSlice`` resolved
   the windowed group call's return to the first ``Out``/``InOut`` param, which
   was the ``InOut`` scratch ``kv_final``, and fused its ``tensor.create`` into a
   ``tensor.slice`` of ``cache``. The FP32 matmul result then landed on top of
   the BF16 output. Fixed by matching the return root by shape+dtype.
2. **Missing cube->vector fence.** ``ExpandMixedKernel`` only fenced a GM
   store/load pair in the same body, so the top-level cube store feeding the
   in-loop vector load got no tpush/tpop. The AIV raced ahead and read
   ``kv_final`` before the matmul store landed, so the first scatter iterations
   (``b = 0, 1`` -> rows 0 and 256) came back zero. Fixed by hoisting the fence
   tpop before the consumer loop.

**Why these inputs are discriminating.** ``x[b, :] = b + 1`` (row-constant,
distinct per row) and ``w`` is all-ones, so ``kv_final[b, :] = 64 * (b + 1)`` —
distinct per row and exactly representable in BF16 (≤ 4 significant bits), so the
cast is bit-exact and the golden matches without tolerance slack. The unwritten
rows of ``cache`` stay zero. Any row that regresses (a raced cube->vec read, or
an FP32 scratch byte scribbled over the output) mismatches the golden at once.
"""

from typing import Any

import pypto.language as pl
import pytest
import torch
from harness import st
from harness.core.harness import PLATFORMS, DataType, PTOTestCase, TensorSpec
from pypto.ir.pass_manager import OptimizationStrategy

# Shapes match the issue repro exactly.
B = 16
H = 64
CACHE = 256


def _make_x() -> torch.Tensor:
    """``[B, H]`` row-constant BF16: ``x[b, j] = b + 1`` (distinct per row, exact)."""
    rows = torch.arange(B, dtype=torch.float32).reshape(B, 1) + 1.0
    return rows.expand(B, H).contiguous().to(torch.bfloat16)


def _make_kv_final() -> torch.Tensor:
    """``[B, H]`` row-constant FP32: ``kv_final[b, j] = b + 1`` (distinct per row)."""
    rows = torch.arange(B, dtype=torch.float32).reshape(B, 1) + 1.0
    return rows.expand(B, H).contiguous()


@pl.program
class FusedMatmulScatterProgram:
    """matmul -> store kv_final -> per-row cast + scatter, all in one CORE_GROUP scope."""

    @pl.function(type=pl.FunctionType.Opaque)
    def fused(
        self,
        x: pl.Tensor[[B, H], pl.BF16],
        w: pl.Tensor[[H, H], pl.BF16],
        cache: pl.InOut[pl.Tensor[[B * CACHE, H], pl.BF16]],
    ) -> pl.Tensor[[B * CACHE, H], pl.BF16]:
        kv_final = pl.create_tensor([B, H], dtype=pl.FP32)
        with pl.at(level=pl.Level.CORE_GROUP):
            kv_final[:, :] = pl.matmul(x, w, out_dtype=pl.FP32)  # cube matmul, whole-tile store
            for b in pl.range(B):  # per-row scatter to distinct cache rows
                cache[b * CACHE : b * CACHE + 1, :] = pl.cast(
                    kv_final[b : b + 1, :], target_type=pl.BF16, mode="rint"
                )
        return cache


@pl.program
class FusedMatmulScatterNoSplitProgram:
    """Exact #1564 repro: identical to ``FusedMatmulScatterProgram`` but the scope
    requests ``pl.split(pl.SplitMode.NONE)``. This was the originally-reported
    failing variant.

    The failure was never split-mode-specific: ``NONE`` and ``LEFT_RIGHT`` lower
    to the same orchestration and the same cube->vector GM handoff, so both hit
    the two bugs described in the module docstring — the FP32 scratch ``kv_final``
    aliased onto ``cache`` (``FuseCreateAssembleToSlice``) and the unfenced
    cube->vector read race (``ExpandMixedKernel``). Both variants are kept as
    regression coverage; both must pass."""

    @pl.function(type=pl.FunctionType.Opaque)
    def fused(
        self,
        x: pl.Tensor[[B, H], pl.BF16],
        w: pl.Tensor[[H, H], pl.BF16],
        cache: pl.InOut[pl.Tensor[[B * CACHE, H], pl.BF16]],
    ) -> pl.Tensor[[B * CACHE, H], pl.BF16]:
        kv_final = pl.create_tensor([B, H], dtype=pl.FP32)
        with pl.at(level=pl.Level.CORE_GROUP, optimizations=[pl.split(pl.SplitMode.NONE)]):
            kv_final[:, :] = pl.matmul(x, w, out_dtype=pl.FP32)  # cube matmul, whole-tile store
            for b in pl.range(B):  # per-row scatter to distinct cache rows
                cache[b * CACHE : b * CACHE + 1, :] = pl.cast(
                    kv_final[b : b + 1, :], target_type=pl.BF16, mode="rint"
                )
        return cache


@pl.program
class ScatterOnlyProgram:
    """Cube-free isolation of #1564: kv_final is a direct input (no matmul), so
    the only work is the AIV per-row scatter under the no-split dual-AIV path.
    A PASS here while FusedMatmulScatterProgram FAILS points at the cube->vec
    kv_final handoff (RAW sync); a FAIL here points at the AIV scatter itself."""

    @pl.function(type=pl.FunctionType.Opaque)
    def fused(
        self,
        kv_final: pl.Tensor[[B, H], pl.FP32],
        cache: pl.InOut[pl.Tensor[[B * CACHE, H], pl.BF16]],
    ) -> pl.Tensor[[B * CACHE, H], pl.BF16]:
        with pl.at(level=pl.Level.CORE_GROUP, optimizations=[pl.split(pl.SplitMode.NONE)]):
            for b in pl.range(B):  # per-row scatter to distinct cache rows
                cache[b * CACHE : b * CACHE + 1, :] = pl.cast(
                    kv_final[b : b + 1, :], target_type=pl.BF16, mode="rint"
                )
        return cache


class FusedMatmulScatterTestCase(PTOTestCase):
    """Issue #1564 repro: matmul -> per-row scatter to distinct GM rows."""

    def get_name(self) -> str:
        return "fused_matmul_scatter_1564"

    def get_strategy(self) -> OptimizationStrategy:
        return OptimizationStrategy.Default

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("x", [B, H], DataType.BF16, init_value=_make_x),
            TensorSpec("w", [H, H], DataType.BF16, init_value=lambda: torch.ones(H, H, dtype=torch.bfloat16)),
            TensorSpec("cache", [B * CACHE, H], DataType.BF16, init_value=torch.zeros, is_output=True),
        ]

    def get_program(self) -> Any:
        return FusedMatmulScatterProgram

    def compute_expected(self, tensors, params=None):
        out = (tensors["x"].float() @ tensors["w"].float()).to(tensors["cache"].dtype)
        cache = tensors["cache"]
        cache.zero_()  # unwritten rows stay zero (matches device output init)
        for b in range(B):
            cache[b * CACHE] = out[b]


class FusedMatmulScatterNoSplitTestCase(FusedMatmulScatterTestCase):
    """Issue #1564 exact repro under ``SplitMode.NONE`` — the failing variant.

    Same tensors and golden as ``FusedMatmulScatterTestCase``; only the program
    (and thus the requested split mode) differs."""

    def get_name(self) -> str:
        return "fused_matmul_scatter_1564_nosplit"

    def get_program(self) -> Any:
        return FusedMatmulScatterNoSplitProgram


class ScatterOnlyTestCase(PTOTestCase):
    """Cube-free diagnostic: kv_final is a direct input, only the AIV scatter runs."""

    def get_name(self) -> str:
        return "scatter_only_1564_diagnostic"

    def get_strategy(self) -> OptimizationStrategy:
        return OptimizationStrategy.Default

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("kv_final", [B, H], DataType.FP32, init_value=_make_kv_final),
            TensorSpec("cache", [B * CACHE, H], DataType.BF16, init_value=torch.zeros, is_output=True),
        ]

    def get_program(self) -> Any:
        return ScatterOnlyProgram

    def compute_expected(self, tensors, params=None):
        kv = tensors["kv_final"].to(tensors["cache"].dtype)
        cache = tensors["cache"]
        cache.zero_()  # unwritten rows stay zero (matches device output init)
        for b in range(B):
            cache[b * CACHE] = kv[b]


@pytest.mark.platforms("a2a3", reason="issue #1564 CORE_GROUP repro targets Ascend910 GM scatter lowering")
class TestFusedMatmulScatterCoreGroup:
    """matmul -> per-row scatter to distinct GM rows fused in one CORE_GROUP scope."""

    @pytest.mark.parametrize("platform", PLATFORMS)
    def test_fused_matmul_scatter(self, test_runner, platform):
        result = test_runner.run(FusedMatmulScatterTestCase(platform=platform))
        assert result.passed, f"Test failed: {result.error}"


@pytest.mark.platforms("a2a3", reason="issue #1564 CORE_GROUP repro targets Ascend910 GM scatter lowering")
class TestFusedMatmulScatterNoSplit:
    """Issue #1564 exact repro: matmul -> per-row scatter under SplitMode.NONE."""

    @pytest.mark.parametrize("platform", PLATFORMS)
    def test_fused_matmul_scatter_nosplit(self, test_runner, platform):
        result = test_runner.run(FusedMatmulScatterNoSplitTestCase(platform=platform))
        assert result.passed, f"Test failed: {result.error}"


@pytest.mark.platforms("a2a3", reason="issue #1564 CORE_GROUP repro targets Ascend910 GM scatter lowering")
class TestScatterOnlyDiagnostic:
    """Cube-free isolation: per-row scatter of a direct input (no matmul)."""

    @pytest.mark.parametrize("platform", PLATFORMS)
    def test_scatter_only(self, test_runner, platform):
        result = test_runner.run(ScatterOnlyTestCase(platform=platform))
        assert result.passed, f"Test failed: {result.error}"


@pl.jit
def partitioned_matmul_gm_epilogue(
    a: pl.Tensor[[128, 512], pl.BF16],
    b: pl.Tensor[[512, 128], pl.BF16],
    out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
):
    """Issue #2745: four cube stores precede eight vector loads in one task."""
    tmp = pl.create_tensor([128, 128], dtype=pl.FP32)
    with pl.spmd(1):
        _idx = pl.tile.get_block_idx()
        for block in pl.unroll(4):
            row = block * 32
            value = pl.matmul(a[row : row + 32, :], b, out_dtype=pl.FP32)
            tmp[row : row + 32, :] = value
        for row in pl.range(0, 128, 16):
            out[row : row + 16, :] = pl.add(tmp[row : row + 16, :], 1.0)
    return out


def _partitioned_matmul_case(distinct_partitions: bool):
    # The all-ones case reproduces the issue verbatim. Distinct partitions also
    # catch missing or reordered payloads when the partitions travel over C2V.
    def make_a():
        a = torch.ones(128, 512, dtype=torch.bfloat16)
        if distinct_partitions:
            a *= (torch.arange(128) // 32 + 1).reshape(128, 1)
        return a

    def golden(tensors):
        return {"out": tensors["a"].float() @ tensors["b"].float() + 1.0}

    return st.case(
        partitioned_matmul_gm_epilogue,
        inputs={
            "a": st.tensor((128, 512), torch.bfloat16, init=make_a),
            "b": st.ones((512, 128), torch.bfloat16),
            "out": st.zeros((128, 128), torch.float32),
        },
        name=f"partitioned_matmul_gm_sync_{'distinct' if distinct_partitions else 'ones'}",
        golden=golden,
        rtol=0,
        atol=0,
    )


@pytest.mark.platforms("a5", "a5sim", reason="A5 direct C2V promotion of partitioned intermediates")
@st.cases(_partitioned_matmul_case(False), _partitioned_matmul_case(True))
def test_partitioned_matmul_gm_sync(case_run):
    case_run.assert_passed()


def _padded_c2v_case(row: int, col: int, shape: tuple[int, int] = (16, 16), valid: tuple[int, int] = (8, 8)):
    tile_rows, tile_cols = shape
    valid_rows, valid_cols = valid

    @pl.jit.incore
    def kernel(
        a: pl.Tensor[[32, 32], pl.BF16],
        b: pl.Tensor[[32, 32], pl.BF16],
        scratch: pl.InOut[pl.Tensor[[32, 32], pl.FP32]],
        out: pl.Out[pl.Tensor[[valid_rows, valid_cols], pl.FP32]],
        row_offset: pl.Scalar[pl.INT32],
        col_offset: pl.Scalar[pl.INT32],
    ):
        lhs_mat = pl.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        lhs = pl.move(lhs_mat, target_memory=pl.Mem.Left)
        rhs_mat = pl.load(b, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        rhs = pl.move(rhs_mat, target_memory=pl.Mem.Right)
        acc = pl.matmul(lhs, rhs)
        scratch = pl.store(acc, [0, 0], scratch)
        value = pl.load(
            scratch,
            [row_offset, col_offset],
            [tile_rows, tile_cols],
            valid_shape=[pl.const(valid_rows, pl.INT32), pl.const(valid_cols, pl.INT32)],
        )
        result = pl.add(value, 1.0)
        out = pl.store(result, [0, 0], out)
        return scratch, out

    @pl.jit
    def entry(
        a: pl.Tensor,
        b: pl.Tensor,
        out: pl.Out[pl.Tensor],
        row_offset: pl.Scalar[pl.INT32],
        col_offset: pl.Scalar[pl.INT32],
    ):
        scratch = pl.create_tensor([32, 32], dtype=pl.FP32)
        scratch, out = kernel(a, b, scratch, out, row_offset, col_offset)
        return out

    def golden(tensors):
        product = tensors["a"].float() @ tensors["b"].float()
        return {"out": product[row : row + valid_rows, col : col + valid_cols] + 1.0}

    # Distinct rows and columns expose offset mistakes and invalid padding
    # leaking into the stored result; all expected values are exact in FP32.
    return st.case(
        entry,
        inputs={
            "a": st.tensor(
                (32, 32),
                torch.bfloat16,
                init=lambda: (torch.arange(32) + 1)
                .reshape(32, 1)
                .expand(32, 32)
                .to(torch.bfloat16)
                .contiguous(),
            ),
            "b": st.tensor(
                (32, 32),
                torch.bfloat16,
                init=lambda: (torch.arange(32) + 1)
                .reshape(1, 32)
                .expand(32, 32)
                .to(torch.bfloat16)
                .contiguous(),
            ),
            "out": st.zeros((valid_rows, valid_cols), torch.float32),
            "row_offset": row,
            "col_offset": col,
        },
        name=f"padded_c2v_{row}_{col}",
        golden=golden,
        rtol=0,
        atol=0,
    )


@pytest.mark.platforms("a5", "a5sim", reason="A5 direct C2V promotion of padded tail loads")
@st.cases(
    pytest.param(
        _padded_c2v_case(24, 0),
        marks=pytest.mark.platform_xfail(
            "a5",
            reason="C2V [16, 16] padded tail exceeds [8, 16] physical row bound on A5",
            strict=True,
        ),
    ),
    pytest.param(
        _padded_c2v_case(0, 24),
        marks=pytest.mark.platform_xfail(
            "a5",
            reason="C2V [16, 16] padded tail exceeds [16, 8] physical col bound on A5",
            strict=True,
        ),
    ),
    pytest.param(
        _padded_c2v_case(24, 24),
        marks=pytest.mark.platform_xfail(
            "a5",
            reason="C2V [16, 16] padded tail exceeds [8, 8] physical tile bound on A5",
            strict=True,
        ),
    ),
    pytest.param(
        _padded_c2v_case(0, 7, (32, 1), (32, 1)),
        marks=pytest.mark.skip(
            reason="unaligned col_offset=7 single-col C2V tail stalls on A5 silicon (507018)"
        ),
    ),
    pytest.param(
        _padded_c2v_case(24, 7, (16, 1), (8, 1)),
        marks=pytest.mark.skip(
            reason="unaligned col_offset=7 single-col C2V tail stalls on A5 silicon (507018)"
        ),
    ),
)
def test_padded_c2v_tail(case_run):
    case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
