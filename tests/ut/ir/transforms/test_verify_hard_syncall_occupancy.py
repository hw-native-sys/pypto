# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compile-time occupancy + sync_start check for hard-form ``pl.system.syncall`` (issue #1935).

A hard (FFTS) ``syncall`` waits for every physical core of its ``core_type`` to
reach the barrier, so the enclosing ``pl.spmd`` must satisfy two conditions:

1. **Full occupancy** — fill all those cores exactly (one block per core); a
   partial launch leaves unlaunched cores that never reach the barrier.
2. **sync_start=True** — all blocks co-resident at once; without it the runtime
   may dispatch blocks in waves and the barrier deadlocks even at full occupancy.

Either gap deadlocks on device (507018). The ``HardSyncallOccupancy`` verifier
(produced by ``SplitVectorKernel``, in ``GetVerifiedProperties()``) rejects both
at compile time.

Tests drive the Default pipeline on Ascend910 (48 VECTOR / 24 CUBE) and Ascend950 (72 VECTOR / 36 CUBE).
"""

import pypto
import pypto.language as pl
import pytest
from pypto import backend, codegen, ir
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.pypto_core import passes

TR = TC = 128


def _run(program_cls, backend_type=backend.BackendType.Ascend910) -> None:
    """Compile a program through the target backend's Default pipeline."""
    backend.reset_for_testing()
    backend.set_backend_type(backend_type)
    pm = PassManager.get_strategy(OptimizationStrategy.Default)
    pm.run_passes(program_cls)


# A hard barrier now requires BOTH full occupancy and sync_start=True, so the
# primary builders launch with the literal ``sync_start=True`` (occupancy-only
# rejection tests still fail on occupancy first, before the sync_start check).
# The ``_no_sync`` variants below launch without it to exercise the sync_start
# rejection. Each variant lives in its OWN builder function: the DSL parser needs
# a ``sync_start=`` boolean *literal*, and ``inspect.getsource`` (used by
# ``@pl.program``) locates a class by qualname — two same-named classes in one
# function would both resolve to the first one's source.
def _aiv_program(n: int):
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def add(
            self,
            a: pl.Tensor[[n * TR, TC], pl.FP32],
            b: pl.Tensor[[n * TR, TC], pl.FP32],
            out: pl.Out[pl.Tensor[[n * TR, TC], pl.FP32]],
        ) -> pl.Tensor[[n * TR, TC], pl.FP32]:
            i = pl.tile.get_block_idx()
            o = i * TR
            ta = pl.load(a, [o, 0], [TR, TC])
            tb = pl.load(b, [o, 0], [TR, TC])
            pl.system.syncall(core_type=pl.KernelType.AIV)  # HARD barrier
            out = pl.store(pl.add(ta, tb), [o, 0], out)
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def orchestrator(
            self,
            a: pl.Tensor[[n * TR, TC], pl.FP32],
            b: pl.Tensor[[n * TR, TC], pl.FP32],
            out: pl.Out[pl.Tensor[[n * TR, TC], pl.FP32]],
        ) -> pl.Tensor[[n * TR, TC], pl.FP32]:
            with pl.spmd(n, sync_start=True):
                out = self.add(a, b, out)
            return out

    return Prog


def _aiv_program_no_sync(n: int):
    """Full-occupancy AIV launch WITHOUT sync_start — exercises the sync_start check."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def add(
            self,
            a: pl.Tensor[[n * TR, TC], pl.FP32],
            b: pl.Tensor[[n * TR, TC], pl.FP32],
            out: pl.Out[pl.Tensor[[n * TR, TC], pl.FP32]],
        ) -> pl.Tensor[[n * TR, TC], pl.FP32]:
            i = pl.tile.get_block_idx()
            o = i * TR
            ta = pl.load(a, [o, 0], [TR, TC])
            tb = pl.load(b, [o, 0], [TR, TC])
            pl.system.syncall(core_type=pl.KernelType.AIV)  # HARD barrier
            out = pl.store(pl.add(ta, tb), [o, 0], out)
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def orchestrator(
            self,
            a: pl.Tensor[[n * TR, TC], pl.FP32],
            b: pl.Tensor[[n * TR, TC], pl.FP32],
            out: pl.Out[pl.Tensor[[n * TR, TC], pl.FP32]],
        ) -> pl.Tensor[[n * TR, TC], pl.FP32]:
            with pl.spmd(n):  # no sync_start (DSL default False)
                out = self.add(a, b, out)
            return out

    return Prog


def _soft_program(n: int):
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def add(
            self,
            a: pl.Tensor[[n * TR, TC], pl.FP32],
            b: pl.Tensor[[n * TR, TC], pl.FP32],
            ws: pl.Tensor[[16], pl.INT32],
            out: pl.Out[pl.Tensor[[n * TR, TC], pl.FP32]],
        ) -> pl.Tensor[[n * TR, TC], pl.FP32]:
            i = pl.tile.get_block_idx()
            o = i * TR
            ta = pl.load(a, [o, 0], [TR, TC])
            tb = pl.load(b, [o, 0], [TR, TC])
            pl.system.syncall(
                mode=pl.SyncAllMode.SOFT,
                core_type=pl.KernelType.AIV,
                gm_workspace=ws,
                used_cores=n,
            )
            out = pl.store(pl.add(ta, tb), [o, 0], out)
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def orchestrator(
            self,
            a: pl.Tensor[[n * TR, TC], pl.FP32],
            b: pl.Tensor[[n * TR, TC], pl.FP32],
            ws: pl.Tensor[[16], pl.INT32],
            out: pl.Out[pl.Tensor[[n * TR, TC], pl.FP32]],
        ) -> pl.Tensor[[n * TR, TC], pl.FP32]:
            with pl.spmd(n):
                out = self.add(a, b, ws, out)
            return out

    return Prog


def _mixed_program(n: int):
    M = K = NN = 64

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def mixed(
            self,
            a: pl.Tensor[[M, K], pl.FP16],
            b: pl.Tensor[[K, NN], pl.FP16],
            bias: pl.Tensor[[M, NN], pl.FP32],
            out: pl.Out[pl.Tensor[[M, NN], pl.FP32]],
        ) -> pl.Tensor[[M, NN], pl.FP32]:
            ta = pl.load(a, [0, 0], [M, K], target_memory=pl.Mem.Mat)
            tb = pl.load(b, [0, 0], [K, NN], target_memory=pl.Mem.Mat)
            tal = pl.move(ta, target_memory=pl.Mem.Left)
            tbl = pl.move(tb, target_memory=pl.Mem.Right)
            tc = pl.matmul(tal, tbl)
            tcv = pl.move(tc, target_memory=pl.Mem.Vec)
            tbias = pl.load(bias, [0, 0], [M, NN])
            tsum = pl.add(tcv, tbias)
            pl.system.syncall(core_type=pl.KernelType.MIX)  # HARD mix barrier
            out = pl.store(tsum, [0, 0], out)
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def orchestrator(
            self,
            a: pl.Tensor[[M, K], pl.FP16],
            b: pl.Tensor[[K, NN], pl.FP16],
            bias: pl.Tensor[[M, NN], pl.FP32],
            out: pl.Out[pl.Tensor[[M, NN], pl.FP32]],
        ) -> pl.Tensor[[M, NN], pl.FP32]:
            with pl.spmd(n, sync_start=True):
                out = self.mixed(a, b, bias, out)
            return out

    return Prog


def _mixed_program_no_sync(n: int):
    """Full-occupancy mixed-kernel launch WITHOUT sync_start — exercises the sync_start check."""
    M = K = NN = 64

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def mixed(
            self,
            a: pl.Tensor[[M, K], pl.FP16],
            b: pl.Tensor[[K, NN], pl.FP16],
            bias: pl.Tensor[[M, NN], pl.FP32],
            out: pl.Out[pl.Tensor[[M, NN], pl.FP32]],
        ) -> pl.Tensor[[M, NN], pl.FP32]:
            ta = pl.load(a, [0, 0], [M, K], target_memory=pl.Mem.Mat)
            tb = pl.load(b, [0, 0], [K, NN], target_memory=pl.Mem.Mat)
            tal = pl.move(ta, target_memory=pl.Mem.Left)
            tbl = pl.move(tb, target_memory=pl.Mem.Right)
            tc = pl.matmul(tal, tbl)
            tcv = pl.move(tc, target_memory=pl.Mem.Vec)
            tbias = pl.load(bias, [0, 0], [M, NN])
            tsum = pl.add(tcv, tbias)
            pl.system.syncall(core_type=pl.KernelType.MIX)  # HARD mix barrier
            out = pl.store(tsum, [0, 0], out)
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def orchestrator(
            self,
            a: pl.Tensor[[M, K], pl.FP16],
            b: pl.Tensor[[K, NN], pl.FP16],
            bias: pl.Tensor[[M, NN], pl.FP32],
            out: pl.Out[pl.Tensor[[M, NN], pl.FP32]],
        ) -> pl.Tensor[[M, NN], pl.FP32]:
            with pl.spmd(n):  # no sync_start (DSL default False)
                out = self.mixed(a, b, bias, out)
            return out

    return Prog


def _bare_kernel_program():
    """A hard-syncall InCore kernel with no pl.spmd launch (mirrors the codegen UT)."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel_syncall(
            self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            tile = pl.load(x, [0, 0], [16, 16])
            pl.system.syncall(core_type=pl.KernelType.AIV)
            updated = pl.store(tile, [0, 0], out)
            return updated

    return Prog


def _aiv_default_mix_program_dual_dispatch_false(n: int):
    """As ``_aiv_default_mix_program``, but the kernel states ``dual_aiv_dispatch=False``.

    ``False`` means "NOT dual-dispatched", so this is a standalone AIV launch and the
    mix barrier is just as unsatisfiable as in the plain case. The verifier used to key
    on ``HasAttr``, which is true for a present-but-false attr, and so skipped the check
    on exactly the kernels the attr says are *not* dual-dispatched.
    """

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def add(
            self,
            a: pl.Tensor[[n * TR, TC], pl.FP32],
            b: pl.Tensor[[n * TR, TC], pl.FP32],
            out: pl.Out[pl.Tensor[[n * TR, TC], pl.FP32]],
        ) -> pl.Tensor[[n * TR, TC], pl.FP32]:
            pl.func_attr({"dual_aiv_dispatch": False})
            i = pl.tile.get_block_idx()
            o = i * TR
            ta = pl.load(a, [o, 0], [TR, TC])
            tb = pl.load(b, [o, 0], [TR, TC])
            # Default core_type is MIX — no AIC participants in an AIV launch.
            pl.system.syncall()
            out = pl.store(pl.add(ta, tb), [o, 0], out)
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def orchestrator(
            self,
            a: pl.Tensor[[n * TR, TC], pl.FP32],
            b: pl.Tensor[[n * TR, TC], pl.FP32],
            out: pl.Out[pl.Tensor[[n * TR, TC], pl.FP32]],
        ) -> pl.Tensor[[n * TR, TC], pl.FP32]:
            with pl.spmd(n):
                out = self.add(a, b, out)
            return out

    return Prog


def _aiv_default_mix_program(n: int):
    """Pure-AIV kernel with the DEFAULT (mix) hard barrier — unsatisfiable in an AIV launch."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def add(
            self,
            a: pl.Tensor[[n * TR, TC], pl.FP32],
            b: pl.Tensor[[n * TR, TC], pl.FP32],
            out: pl.Out[pl.Tensor[[n * TR, TC], pl.FP32]],
        ) -> pl.Tensor[[n * TR, TC], pl.FP32]:
            i = pl.tile.get_block_idx()
            o = i * TR
            ta = pl.load(a, [o, 0], [TR, TC])
            tb = pl.load(b, [o, 0], [TR, TC])
            # Default core_type is MIX — no AIC participants in an AIV launch.
            pl.system.syncall()
            out = pl.store(pl.add(ta, tb), [o, 0], out)
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def orchestrator(
            self,
            a: pl.Tensor[[n * TR, TC], pl.FP32],
            b: pl.Tensor[[n * TR, TC], pl.FP32],
            out: pl.Out[pl.Tensor[[n * TR, TC], pl.FP32]],
        ) -> pl.Tensor[[n * TR, TC], pl.FP32]:
            with pl.spmd(n):
                out = self.add(a, b, out)
            return out

    return Prog


def _spmd_submit_program(n: int):
    """pl.spmd_submit(..., core_num=n) — the block count rides on the Submit node."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def add(
            self,
            a: pl.Tensor[[n * TR, TC], pl.FP32],
            b: pl.Tensor[[n * TR, TC], pl.FP32],
            out: pl.Out[pl.Tensor[[n * TR, TC], pl.FP32]],
        ) -> pl.Tensor[[n * TR, TC], pl.FP32]:
            i = pl.tile.get_block_idx()
            o = i * TR
            ta = pl.load(a, [o, 0], [TR, TC])
            tb = pl.load(b, [o, 0], [TR, TC])
            pl.system.syncall(core_type=pl.KernelType.AIV)
            out = pl.store(pl.add(ta, tb), [o, 0], out)
            return out

        @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
        def orchestrator(
            self,
            a: pl.Tensor[[n * TR, TC], pl.FP32],
            b: pl.Tensor[[n * TR, TC], pl.FP32],
            out: pl.Out[pl.Tensor[[n * TR, TC], pl.FP32]],
        ) -> pl.Tensor[[n * TR, TC], pl.FP32]:
            with pl.manual_scope():
                out, _tid = pl.spmd_submit(self.add, a, b, out, core_num=n, sync_start=True)
            return out

    return Prog


def _spmd_submit_program_no_sync(n: int):
    """Full-occupancy pl.spmd_submit WITHOUT sync_start — exercises the Submit sync_start check."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def add(
            self,
            a: pl.Tensor[[n * TR, TC], pl.FP32],
            b: pl.Tensor[[n * TR, TC], pl.FP32],
            out: pl.Out[pl.Tensor[[n * TR, TC], pl.FP32]],
        ) -> pl.Tensor[[n * TR, TC], pl.FP32]:
            i = pl.tile.get_block_idx()
            o = i * TR
            ta = pl.load(a, [o, 0], [TR, TC])
            tb = pl.load(b, [o, 0], [TR, TC])
            pl.system.syncall(core_type=pl.KernelType.AIV)
            out = pl.store(pl.add(ta, tb), [o, 0], out)
            return out

        @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
        def orchestrator(
            self,
            a: pl.Tensor[[n * TR, TC], pl.FP32],
            b: pl.Tensor[[n * TR, TC], pl.FP32],
            out: pl.Out[pl.Tensor[[n * TR, TC], pl.FP32]],
        ) -> pl.Tensor[[n * TR, TC], pl.FP32]:
            with pl.manual_scope():
                out, _tid = pl.spmd_submit(self.add, a, b, out, core_num=n)  # no sync_start
            return out

    return Prog


def _cluster_spmd_program(n: int):
    """pl.cluster() wrapping pl.spmd(n) — unwrapped to a Group carrying a core_num attr."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def add(
            self,
            a: pl.Tensor[[n * TR, TC], pl.FP32],
            b: pl.Tensor[[n * TR, TC], pl.FP32],
            out: pl.Out[pl.Tensor[[n * TR, TC], pl.FP32]],
        ) -> pl.Tensor[[n * TR, TC], pl.FP32]:
            i = pl.tile.get_block_idx()
            o = i * TR
            ta = pl.load(a, [o, 0], [TR, TC])
            tb = pl.load(b, [o, 0], [TR, TC])
            pl.system.syncall(core_type=pl.KernelType.AIV)
            out = pl.store(pl.add(ta, tb), [o, 0], out)
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def orchestrator(
            self,
            a: pl.Tensor[[n * TR, TC], pl.FP32],
            b: pl.Tensor[[n * TR, TC], pl.FP32],
            out: pl.Out[pl.Tensor[[n * TR, TC], pl.FP32]],
        ) -> pl.Tensor[[n * TR, TC], pl.FP32]:
            with pl.cluster():
                with pl.spmd(n, sync_start=True):
                    out = self.add(a, b, out)
            return out

    return Prog


def _cluster_spmd_program_no_sync(n: int):
    """Full-occupancy pl.cluster()-nested pl.spmd, no sync_start — exercises the Group check."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def add(
            self,
            a: pl.Tensor[[n * TR, TC], pl.FP32],
            b: pl.Tensor[[n * TR, TC], pl.FP32],
            out: pl.Out[pl.Tensor[[n * TR, TC], pl.FP32]],
        ) -> pl.Tensor[[n * TR, TC], pl.FP32]:
            i = pl.tile.get_block_idx()
            o = i * TR
            ta = pl.load(a, [o, 0], [TR, TC])
            tb = pl.load(b, [o, 0], [TR, TC])
            pl.system.syncall(core_type=pl.KernelType.AIV)
            out = pl.store(pl.add(ta, tb), [o, 0], out)
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def orchestrator(
            self,
            a: pl.Tensor[[n * TR, TC], pl.FP32],
            b: pl.Tensor[[n * TR, TC], pl.FP32],
            out: pl.Out[pl.Tensor[[n * TR, TC], pl.FP32]],
        ) -> pl.Tensor[[n * TR, TC], pl.FP32]:
            with pl.cluster():
                with pl.spmd(n):  # no sync_start (DSL default False)
                    out = self.add(a, b, out)
            return out

    return Prog


# ---------------------------------------------------------------------------
# Launch-shape query widths. `pl.system.available_aiv_count()` /
# `available_cluster_count()` resolve on device to that core type's own count,
# so they fill it by construction — the verifier accepts them without a count
# comparison, and rejects the query for the *other* core type.
# ---------------------------------------------------------------------------


def _aiv_query_program():
    """AIV launch sized by available_aiv_count() — full occupancy by construction."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def add(
            self,
            a: pl.Tensor[[48 * TR, TC], pl.FP32],
            b: pl.Tensor[[48 * TR, TC], pl.FP32],
            out: pl.Out[pl.Tensor[[48 * TR, TC], pl.FP32]],
        ) -> pl.Tensor[[48 * TR, TC], pl.FP32]:
            i = pl.tile.get_block_idx()
            o = i * TR
            ta = pl.load(a, [o, 0], [TR, TC])
            tb = pl.load(b, [o, 0], [TR, TC])
            pl.system.syncall(core_type=pl.KernelType.AIV)  # HARD barrier
            out = pl.store(pl.add(ta, tb), [o, 0], out)
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def orchestrator(
            self,
            a: pl.Tensor[[48 * TR, TC], pl.FP32],
            b: pl.Tensor[[48 * TR, TC], pl.FP32],
            out: pl.Out[pl.Tensor[[48 * TR, TC], pl.FP32]],
        ) -> pl.Tensor[[48 * TR, TC], pl.FP32]:
            with pl.spmd(pl.system.available_aiv_count(), sync_start=True):
                out = self.add(a, b, out)
            return out

    return Prog


def _aiv_query_program_no_sync():
    """Same, without sync_start — occupancy holds but co-residency does not."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def add(
            self,
            a: pl.Tensor[[48 * TR, TC], pl.FP32],
            b: pl.Tensor[[48 * TR, TC], pl.FP32],
            out: pl.Out[pl.Tensor[[48 * TR, TC], pl.FP32]],
        ) -> pl.Tensor[[48 * TR, TC], pl.FP32]:
            i = pl.tile.get_block_idx()
            o = i * TR
            ta = pl.load(a, [o, 0], [TR, TC])
            tb = pl.load(b, [o, 0], [TR, TC])
            pl.system.syncall(core_type=pl.KernelType.AIV)  # HARD barrier
            out = pl.store(pl.add(ta, tb), [o, 0], out)
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def orchestrator(
            self,
            a: pl.Tensor[[48 * TR, TC], pl.FP32],
            b: pl.Tensor[[48 * TR, TC], pl.FP32],
            out: pl.Out[pl.Tensor[[48 * TR, TC], pl.FP32]],
        ) -> pl.Tensor[[48 * TR, TC], pl.FP32]:
            with pl.spmd(pl.system.available_aiv_count()):  # no sync_start (DSL default False)
                out = self.add(a, b, out)
            return out

    return Prog


def _aiv_wrong_query_program():
    """AIV launch sized by the *cluster* count — fills AICs, not the 48 AIVs."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def add(
            self,
            a: pl.Tensor[[48 * TR, TC], pl.FP32],
            b: pl.Tensor[[48 * TR, TC], pl.FP32],
            out: pl.Out[pl.Tensor[[48 * TR, TC], pl.FP32]],
        ) -> pl.Tensor[[48 * TR, TC], pl.FP32]:
            i = pl.tile.get_block_idx()
            o = i * TR
            ta = pl.load(a, [o, 0], [TR, TC])
            tb = pl.load(b, [o, 0], [TR, TC])
            pl.system.syncall(core_type=pl.KernelType.AIV)  # HARD barrier
            out = pl.store(pl.add(ta, tb), [o, 0], out)
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def orchestrator(
            self,
            a: pl.Tensor[[48 * TR, TC], pl.FP32],
            b: pl.Tensor[[48 * TR, TC], pl.FP32],
            out: pl.Out[pl.Tensor[[48 * TR, TC], pl.FP32]],
        ) -> pl.Tensor[[48 * TR, TC], pl.FP32]:
            with pl.spmd(pl.system.available_cluster_count(), sync_start=True):
                out = self.add(a, b, out)
            return out

    return Prog


def _mixed_query_program(width: str, *, barrier: str = "MIX", bidirectional: bool = False):
    """One mixed-kernel block occupies a cluster, including its AIV participants."""
    load_a = "ta = pl.load(a, [0, 0], [64, 64], target_memory=pl.Mem.Mat)"
    if bidirectional:
        load_a = (
            "va = pl.load(a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)\n"
            "        ta = pl.move(va, target_memory=pl.Mem.Mat)"
        )
    return pl.parse(f"""
import pypto.language as pl

@pl.program
class Prog:
    @pl.function(type=pl.FunctionType.InCore)
    def mixed(
        self,
        a: pl.Tensor[[64, 64], pl.FP16],
        b: pl.Tensor[[64, 64], pl.FP16],
        bias: pl.Tensor[[64, 64], pl.FP32],
        out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
    ) -> pl.Tensor[[64, 64], pl.FP32]:
        {load_a}
        tb = pl.load(b, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        tal = pl.move(ta, target_memory=pl.Mem.Left)
        tbl = pl.move(tb, target_memory=pl.Mem.Right)
        tc = pl.matmul(tal, tbl)
        tcv = pl.move(tc, target_memory=pl.Mem.Vec)
        tbias = pl.load(bias, [0, 0], [64, 64])
        tsum = pl.add(tcv, tbias)
        pl.system.syncall(core_type=pl.KernelType.{barrier})
        out = pl.store(tsum, [0, 0], out)
        return out

    @pl.function(type=pl.FunctionType.Orchestration)
    def orchestrator(
        self,
        a: pl.Tensor[[64, 64], pl.FP16],
        b: pl.Tensor[[64, 64], pl.FP16],
        bias: pl.Tensor[[64, 64], pl.FP32],
        out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
    ) -> pl.Tensor[[64, 64], pl.FP32]:
        with pl.spmd({width}, sync_start=True):
            out = self.mixed(a, b, bias, out)
        return out
""")


def _legacy_function_attr_program(dispatch_spec: str):
    """A legacy Function-level launch spec (core_num on a hand-written Spmd wrapper).

    No pass produces this carrier any more — the spec rides the dispatch — but
    hand-written and deserialized IR can still spell it, so the verifier keeps
    reading it as a fallback. ``dispatch_spec`` is the literal dispatch suffix,
    so a caller can either omit a spec (legacy attr applies) or override it.
    """
    n, tr, tc = 24, TR, TC
    return pl.parse(f"""
import pypto.language as pl

@pl.program
class LegacyProg:
    @pl.function(type=pl.FunctionType.InCore)
    def add(self, a: pl.Tensor[[{n * tr}, {tc}], pl.FP32], b: pl.Tensor[[{n * tr}, {tc}], pl.FP32],
            out: pl.Out[pl.Tensor[[{n * tr}, {tc}], pl.FP32]]) -> pl.Tensor[[{n * tr}, {tc}], pl.FP32]:
        i = pl.tile.get_block_idx()
        o = i * {tr}
        ta = pl.load(a, [o, 0], [{tr}, {tc}])
        tb = pl.load(b, [o, 0], [{tr}, {tc}])
        pl.system.syncall(core_type=pl.KernelType.AIV)
        out = pl.store(pl.add(ta, tb), [o, 0], out)
        return out

    @pl.function(type=pl.FunctionType.Spmd, attrs={{"core_num": {n}}})
    def wrap(self, a: pl.Tensor[[{n * tr}, {tc}], pl.FP32], b: pl.Tensor[[{n * tr}, {tc}], pl.FP32],
             out: pl.Out[pl.Tensor[[{n * tr}, {tc}], pl.FP32]]) -> pl.Tensor[[{n * tr}, {tc}], pl.FP32]:
        out = self.add(a, b, out)
        return out

    @pl.function(type=pl.FunctionType.Orchestration)
    def orchestrator(self,
                     a: pl.Tensor[[{n * tr}, {tc}], pl.FP32],
                     b: pl.Tensor[[{n * tr}, {tc}], pl.FP32],
                     out: pl.Out[pl.Tensor[[{n * tr}, {tc}], pl.FP32]],
                     ) -> pl.Tensor[[{n * tr}, {tc}], pl.FP32]:
        out = self.wrap(a, b, out{dispatch_spec})
        return out
""")


class TestHardSyncallOccupancy:
    """Compile-time occupancy + sync_start check for the hard (FFTS) syncall (issue #1935)."""

    def test_partial_aiv_occupancy_rejected(self):
        """pl.spmd(24) < 48 AIV cores + hard aiv_only barrier is rejected at compile time."""
        with pytest.raises(pypto.Error, match="fill all 48 AIV cores"):
            _run(_aiv_program(24))

    def test_full_aiv_occupancy_accepted(self):
        """pl.spmd(48, sync_start=True) at full AIV occupancy compiles cleanly."""
        _run(_aiv_program(48))

    def test_over_aiv_occupancy_rejected(self):
        """pl.spmd(96) > 48 AIV cores is rejected (hard barrier needs exactly-full occupancy)."""
        with pytest.raises(pypto.Error, match="fill all 48 AIV cores"):
            _run(_aiv_program(96))

    def test_full_aiv_occupancy_without_sync_start_rejected(self):
        """pl.spmd(48) at full occupancy but without sync_start is rejected (blocks not co-resident)."""
        with pytest.raises(pypto.Error, match="sync_start=True"):
            _run(_aiv_program_no_sync(48))

    def test_soft_form_not_checked(self):
        """The soft (GM-polling) form works at partial occupancy and is not rejected."""
        _run(_soft_program(4))

    def test_bare_kernel_without_spmd_not_checked(self):
        """A hard-syncall kernel with no pl.spmd launch is not an occupancy target."""
        _run(_bare_kernel_program())

    def test_mixed_full_occupancy_accepted(self):
        """Mixed kernel + hard mix barrier at pl.spmd(24, sync_start=True) compiles cleanly."""
        _run(_mixed_program(24))

    def test_mixed_partial_occupancy_rejected(self):
        """Mixed kernel + hard mix barrier at pl.spmd(12) < 24 core-groups is rejected."""
        with pytest.raises(pypto.Error, match="core-groups"):
            _run(_mixed_program(12))

    def test_mixed_full_occupancy_without_sync_start_rejected(self):
        """Mixed kernel at full 24 core-groups but without sync_start is rejected."""
        with pytest.raises(pypto.Error, match="sync_start=True"):
            _run(_mixed_program_no_sync(24))

    def test_standalone_default_mix_barrier_rejected(self):
        """A pure-AIV kernel with the default (mix) hard barrier can never complete (no AIC)."""
        with pytest.raises(pypto.Error, match="can never complete"):
            _run(_aiv_default_mix_program(48))

    def test_standalone_default_mix_barrier_rejected_with_dual_dispatch_false(self):
        """``dual_aiv_dispatch=False`` states the kernel is NOT dual-dispatched — still checked.

        Regression: the guard read ``HasAttr``, which is true for a present-but-false
        attr, so an explicit ``False`` suppressed the very check it should have left on.
        """
        with pytest.raises(pypto.Error, match="can never complete"):
            _run(_aiv_default_mix_program_dual_dispatch_false(48))

    def test_spmd_submit_partial_occupancy_rejected(self):
        """pl.spmd_submit(core_num=24) carries the block count on the Submit — still checked."""
        with pytest.raises(pypto.Error, match="fill all 48 AIV cores"):
            _run(_spmd_submit_program(24))

    def test_spmd_submit_full_occupancy_accepted(self):
        """pl.spmd_submit(core_num=48, sync_start=True) at full AIV occupancy compiles cleanly."""
        _run(_spmd_submit_program(48))

    def test_spmd_submit_full_occupancy_without_sync_start_rejected(self):
        """pl.spmd_submit(core_num=48) at full occupancy but without sync_start is rejected."""
        with pytest.raises(pypto.Error, match="sync_start=True"):
            _run(_spmd_submit_program_no_sync(48))

    def test_cluster_spmd_partial_occupancy_rejected(self):
        """pl.cluster()-nested pl.spmd(24) (a Group with core_num) is checked and rejected."""
        with pytest.raises(pypto.Error, match="fill all 48 AIV cores"):
            _run(_cluster_spmd_program(24))

    def test_cluster_spmd_full_occupancy_accepted(self):
        """pl.cluster()-nested pl.spmd(48, sync_start=True) at full AIV occupancy compiles cleanly."""
        _run(_cluster_spmd_program(48))

    def test_cluster_spmd_full_occupancy_without_sync_start_rejected(self):
        """pl.cluster()-nested pl.spmd(48) at full occupancy but without sync_start is rejected."""
        with pytest.raises(pypto.Error, match="sync_start=True"):
            _run(_cluster_spmd_program_no_sync(48))

    @pytest.mark.parametrize("kind", ["Graph", "Orchestration"])
    @pytest.mark.parametrize(
        ("width", "accepted"),
        [
            ("pl.cast(pl.system.available_aiv_count(), pl.INT32)", True),
            ("pl.cast(pl.system.available_aiv_count(), pl.INT64)", True),
            ("pl.min(48, pl.system.available_aiv_count())", True),
            ("pl.min(20, pl.system.available_aiv_count())", False),
        ],
    )
    def test_resource_widths_require_full_hard_syncall_occupancy(self, kind, width, accepted):
        program = pl.parse(f"""
import pypto.language as pl

@pl.program
class Cohort:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self, x: pl.Tensor[[8192, 128], pl.FP32], out: pl.InOut[pl.Tensor[[8192, 128], pl.FP32]],
    ) -> pl.Tensor[[8192, 128], pl.FP32]:
        row = pl.tile.get_block_idx() * 128
        t = pl.load(x, [row, 0], [128, 128])
        pl.system.syncall(core_type=pl.KernelType.AIV)
        return pl.store(t, [row, 0], out)

    @pl.function(type=pl.FunctionType.{kind})
    def launch(
        self, x: pl.Tensor[[8192, 128], pl.FP32], out: pl.InOut[pl.Tensor[[8192, 128], pl.FP32]],
    ) -> pl.Tensor[[8192, 128], pl.FP32]:
        with pl.manual_scope():
            out, _done = pl.spmd_submit(self.kernel, x, out, core_num={width}, sync_start=True)
        return out

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, x: pl.Tensor[[8192, 128], pl.FP32], out: pl.InOut[pl.Tensor[[8192, 128], pl.FP32]],
    ) -> pl.Tensor[[8192, 128], pl.FP32]:
        return self.launch(x, out)
""")
        with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
            if accepted:
                _run(program)
            else:
                with pytest.raises(pypto.Error, match="does not guarantee full occupancy"):
                    _run(program)

    def test_aiv_query_width_accepted(self):
        """A launch sized by available_aiv_count() fills the AIVs by construction."""
        _run(_aiv_query_program())

    def test_aiv_query_width_without_sync_start_rejected(self):
        """Occupancy from the query still does not imply co-residency."""
        with pytest.raises(pypto.Error, match="sync_start=True"):
            _run(_aiv_query_program_no_sync())

    def test_aiv_launch_with_cluster_query_rejected(self):
        """available_cluster_count() sizes an AIV-only launch to the AIC count — rejected."""
        with pytest.raises(pypto.Error, match=r"available_cluster_count\(\).*available_aiv_count\(\)"):
            _run(_aiv_wrong_query_program())

    def test_mixed_query_width_accepted(self):
        """A mixed launch sized by available_cluster_count() fills every core-group."""
        _run(_mixed_query_program("pl.system.available_cluster_count()"))

    def test_mixed_launch_with_aiv_query_rejected(self):
        """available_aiv_count() sizes a mixed launch to the AIV count — rejected."""
        with pytest.raises(pypto.Error, match=r"available_aiv_count\(\).*available_cluster_count\(\)"):
            _run(_mixed_query_program("pl.system.available_aiv_count()"))

    @pytest.mark.parametrize(
        "width",
        [
            "pl.system.available_cluster_count()",
            "pl.min(36, pl.system.available_cluster_count())",
            "pl.max(1, pl.system.available_cluster_count())",
        ],
    )
    def test_a5_mixed_aiv_barrier_accepts_full_cluster_width(self, width):
        _run(_mixed_query_program(width, barrier="AIV"), backend.BackendType.Ascend950)

    @pytest.mark.parametrize("barrier", ["MIX", "AIV"])
    @pytest.mark.parametrize("bidirectional", [False, True])
    def test_a5_mixed_hard_barrier_uses_both_vector_lanes(self, barrier, bidirectional):
        """The native FIFO has one consumer, but both AIV lanes must reach the barrier."""
        backend.reset_for_testing()
        backend.set_backend_type(backend.BackendType.Ascend950)
        program = _mixed_query_program(
            "pl.system.available_cluster_count()", barrier=barrier, bidirectional=bidirectional
        )
        assert isinstance(program, ir.Program)
        lowered = PassManager(OptimizationStrategy.Default).run_passes(program)
        (aic,) = [f for f in lowered.functions.values() if f.func_type == ir.FunctionType.AIC]
        (aiv,) = [f for f in lowered.functions.values() if f.func_type == ir.FunctionType.AIV]
        assert aiv.attrs.get("dual_aiv_dispatch")
        setup = ir.flatten_to_stmts(aiv.body)
        (init,) = [
            s.expr
            for s in setup
            if isinstance(s, ir.EvalStmt)
            and isinstance(s.expr, ir.Call)
            and s.expr.op.name == ir.get_op("system.aiv_initialize_pipe").name
        ]
        assert init.kwargs["dir_mask"] == (3 if bidirectional else 1)
        (lanes,) = [s for s in setup if isinstance(s, ir.IfStmt)]
        (primary,) = [
            s.expr
            for s in lanes.then_body.stmts.stmts
            if isinstance(s, ir.EvalStmt)
            and isinstance(s.expr, ir.Call)
            and s.expr.op.name == ir.get_op("system.syncall").name
        ]
        secondary, exit_stmt = lanes.else_body.stmts.stmts
        assert isinstance(secondary, ir.EvalStmt) and isinstance(exit_stmt, ir.ReturnStmt)
        ir.assert_structural_equal(primary, secondary.expr)

        orch = lowered.get_function("orchestrator")
        assert orch is not None
        generated = codegen.generate_orchestration(lowered, orch)
        ids = {r.code_name: r.func_id for r in generated.kernel_registrations}
        assert f"= {{{ids[aic.name]}, {ids[aiv.name]}, {ids[aiv.name]}}};" in generated.code
        assert "set_require_sync_start(true)" in generated.code

    def test_a5_mixed_aiv_barrier_rejects_cluster_cap_below_target_maximum(self):
        width = "pl.min(32, pl.system.available_cluster_count())"
        with pytest.raises(pypto.Error, match=r"capped at 32.*target supports up to 36 clusters"):
            _run(_mixed_query_program(width, barrier="AIV"), backend.BackendType.Ascend950)

    def test_a5_mixed_aiv_barrier_rejects_lower_bound_above_one(self):
        width = "pl.max(32, pl.system.available_cluster_count())"
        with pytest.raises(pypto.Error, match="does not guarantee full occupancy"):
            _run(_mixed_query_program(width, barrier="AIV"), backend.BackendType.Ascend950)

    def test_ascend910_mixed_aiv_barrier_accepts_cap_above_target_maximum(self):
        width = "pl.min(32, pl.system.available_cluster_count())"
        _run(_mixed_query_program(width, barrier="AIV"), backend.BackendType.Ascend910)

    def test_a5_mixed_aiv_barrier_rejects_width_equal_to_aiv_count(self):
        width = "pl.min(72, pl.system.available_aiv_count())"
        with pytest.raises(pypto.Error, match=r"available_aiv_count\(\).*available_cluster_count\(\)"):
            _run(_mixed_query_program(width, barrier="AIV"), backend.BackendType.Ascend950)

    def test_legacy_function_attr_is_used_when_dispatch_has_no_spec(self):
        """A Function-level core_num still governs a dispatch that carries none."""
        with pytest.raises(pypto.Error, match="fill all 48 AIV cores"):
            _run(_legacy_function_attr_program(""))

    def test_dispatch_spec_overrides_a_legacy_function_attr(self):
        """The dispatch wins, matching EffectiveLaunchSpec's precedence.

        A stale ``core_num=24`` on the callee must not reject a launch that
        codegen actually emits as 48 blocks with sync_start — the verifier would
        otherwise reject a program that compiles and runs correctly.
        """
        _run(_legacy_function_attr_program(', attrs={"core_num": 48, "sync_start": True}'))

    @pytest.mark.parametrize("backend_type", [backend.BackendType.Ascend950, backend.BackendType.Ascend910])
    @pytest.mark.parametrize("standalone_style", ["spmd_scope", "spmd_submit"])
    def test_shared_aiv_function_isolated_between_standalone_and_mixed_group(
        self, backend_type, standalone_style
    ):
        """Sharing an AIV hard-barrier helper with a mixed Group must not corrupt standalone launches."""
        if standalone_style == "spmd_scope":
            standalone_launch = (
                "with pl.spmd(pl.system.available_aiv_count(), sync_start=True):\n"
                "            out_s = self.shared_vec(x, out_s)"
            )
        else:
            standalone_launch = (
                "with pl.manual_scope():\n"
                "            out_s, _done = pl.spmd_submit(\n"
                "                self.shared_vec, x, out_s, "
                "core_num=pl.system.available_aiv_count(), sync_start=True\n"
                "            )"
            )
        program = pl.parse(f"""
import pypto.language as pl

@pl.program
class SharedAiv:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(
        self, x: pl.Tensor[[16, 64], pl.FP32], out: pl.Out[pl.Tensor[[16, 64], pl.FP32]]
    ) -> pl.Tensor[[16, 64], pl.FP32]:
        return out

    @pl.function(type=pl.FunctionType.AIV)
    def shared_vec(
        self, x: pl.Tensor[[16, 64], pl.FP32], out: pl.Out[pl.Tensor[[16, 64], pl.FP32]]
    ) -> pl.Tensor[[16, 64], pl.FP32]:
        t = pl.tile.load(x, [0, 0], [16, 64], target_memory=pl.Mem.Vec)
        pl.system.syncall(core_type=pl.KernelType.AIV)
        return pl.tile.store(t, [0, 0], out)

    @pl.function(type=pl.FunctionType.Group)
    def paired(
        self, x: pl.Tensor[[16, 64], pl.FP32], out: pl.Out[pl.Tensor[[16, 64], pl.FP32]]
    ) -> pl.Tensor[[16, 64], pl.FP32]:
        self.cube(x, out)
        return self.shared_vec(x, out)

    @pl.function(type=pl.FunctionType.Orchestration)
    def orchestrator(
        self,
        x: pl.Tensor[[16, 64], pl.FP32],
        out_s: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
        out_m: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
    ) -> pl.Tuple[pl.Tensor[[16, 64], pl.FP32], pl.Tensor[[16, 64], pl.FP32]]:
        {standalone_launch}
        with pl.spmd(pl.system.available_cluster_count(), sync_start=True):
            out_m = self.paired(x, out_m)
        return out_s, out_m
""")
        backend.reset_for_testing()
        backend.set_backend_type(backend_type)
        assert isinstance(program, ir.Program)
        lowered = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)

        standalone = lowered.get_function("shared_vec")
        assert standalone is not None
        assert not standalone.attrs.get("dual_aiv_dispatch", False)
        adapters = [
            f
            for f in lowered.functions.values()
            if f.func_type == ir.FunctionType.AIV and f.name != "shared_vec"
        ]
        assert len(adapters) == 1
        assert adapters[0].attrs.get("dual_aiv_dispatch") is True

        orch = lowered.get_function("orchestrator")
        assert orch is not None
        generated = codegen.generate_orchestration(lowered, orch)
        ids = {r.code_name: r.func_id for r in generated.kernel_registrations}
        assert f"rt_submit_aiv_task({ids['shared_vec']}," in generated.code
        assert f"= {{{ids['paired_aic_adapter']}, {ids[adapters[0].name]}, {ids[adapters[0].name]}}};" in (
            generated.code
        )

    @pytest.mark.parametrize(
        ("width", "sync_start", "barrier", "match"),
        [
            pytest.param(
                "pl.system.available_cluster_count()", True, "AIV", None, id="cluster-width-accepted"
            ),
            pytest.param(
                "pl.system.available_aiv_count()",
                True,
                "AIV",
                r"available_aiv_count\(\).*available_cluster_count\(\)",
                id="aiv-width-rejected",
            ),
            pytest.param(
                "pl.system.available_cluster_count()",
                False,
                "AIV",
                "sync_start=True",
                id="missing-sync-start",
            ),
            pytest.param("2", False, "MIX", "can never complete", id="dual-aiv-mix-rejected"),
        ],
    )
    def test_standalone_dual_aiv_syncall_checks_cluster_occupancy_and_core_type(
        self, width, sync_start, barrier, match
    ):
        """Standalone dual-AIV launches (MixedKernels{INVALID, id, id}) occupy clusters with 0 AIC cores."""
        sync_arg = ", sync_start=True" if sync_start else ""
        program = pl.parse(f"""
import pypto.language as pl

@pl.program
class StandaloneDualAiv:
    @pl.function(type=pl.FunctionType.Opaque)
    def main(
        self, x: pl.Tensor[[16, 64], pl.FP32], out: pl.Out[pl.Tensor[[16, 64], pl.FP32]]
    ) -> pl.Tensor[[16, 64], pl.FP32]:
        with pl.spmd({width}{sync_arg}):
            _b = pl.tile.get_block_idx()
            for lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                if lane == 0:
                    t = pl.load(x, [0, 0], [16, 64], target_memory=pl.Mem.Vec)
                    out = pl.store(t, [0, 0], out)
                pl.system.syncall(core_type=pl.KernelType.{barrier})
        return out
""")
        if match is None:
            _run(program, backend.BackendType.Ascend950)
        else:
            with pytest.raises(pypto.Error, match=match):
                _run(program, backend.BackendType.Ascend950)

    @pytest.mark.parametrize("barrier", ["MIX", "AIV"])
    def test_mixed_group_rejects_explicit_dual_dispatch_false_on_hard_barrier(self, barrier):
        """Mixed Group with explicit dual_aiv_dispatch=False cannot complete a hard MIX/AIV barrier."""
        aic_barrier = "pl.system.syncall(core_type=pl.KernelType.MIX)\n        " if barrier == "MIX" else ""
        program = pl.parse(f"""
import pypto.language as pl

@pl.program
class OptOutMixed:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self, out: pl.Out[pl.Tensor[[16, 64], pl.FP32]]) -> pl.Tensor[[16, 64], pl.FP32]:
        {aic_barrier}return out

    @pl.function(type=pl.FunctionType.AIV)
    def vector(self, out: pl.Out[pl.Tensor[[16, 64], pl.FP32]]) -> pl.Tensor[[16, 64], pl.FP32]:
        pl.func_attr({{"dual_aiv_dispatch": False}})
        pl.system.syncall(core_type=pl.KernelType.{barrier})
        return out

    @pl.function(type=pl.FunctionType.Group)
    def paired(self, out: pl.Out[pl.Tensor[[16, 64], pl.FP32]]) -> pl.Tensor[[16, 64], pl.FP32]:
        self.cube(out)
        return self.vector(out)

    @pl.function(type=pl.FunctionType.Orchestration)
    def orchestrator(self, out: pl.Out[pl.Tensor[[16, 64], pl.FP32]]) -> pl.Tensor[[16, 64], pl.FP32]:
        with pl.spmd(pl.system.available_cluster_count(), sync_start=True):
            out = self.paired(out)
        return out
""")
        with pytest.raises(pypto.Error, match="not dual-AIV dispatched"):
            _run(program, backend.BackendType.Ascend950)

    @pytest.mark.parametrize("missing_side", ["aiv", "aic"])
    def test_mixed_group_rejects_one_sided_hard_mix_barrier(self, missing_side):
        """A hard MIX barrier in a mixed Group must appear on both AIC and AIV sub-kernels."""
        aic_body = (
            "pl.system.syncall(core_type=pl.KernelType.MIX)\n        return out"
            if missing_side == "aiv"
            else "return out"
        )
        aiv_body = (
            "pl.system.syncall(core_type=pl.KernelType.MIX)\n        return out"
            if missing_side == "aic"
            else "return out"
        )
        program = pl.parse(f"""
import pypto.language as pl

@pl.program
class OneSidedMix:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self, out: pl.Out[pl.Tensor[[16, 64], pl.FP32]]) -> pl.Tensor[[16, 64], pl.FP32]:
        {aic_body}

    @pl.function(type=pl.FunctionType.AIV)
    def vector(self, out: pl.Out[pl.Tensor[[16, 64], pl.FP32]]) -> pl.Tensor[[16, 64], pl.FP32]:
        {aiv_body}

    @pl.function(type=pl.FunctionType.Group)
    def paired(self, out: pl.Out[pl.Tensor[[16, 64], pl.FP32]]) -> pl.Tensor[[16, 64], pl.FP32]:
        self.cube(out)
        return self.vector(out)

    @pl.function(type=pl.FunctionType.Orchestration)
    def orchestrator(self, out: pl.Out[pl.Tensor[[16, 64], pl.FP32]]) -> pl.Tensor[[16, 64], pl.FP32]:
        with pl.spmd(pl.system.available_cluster_count(), sync_start=True):
            out = self.paired(out)
        return out
""")
        expected_missing = "AIV sub-kernel" if missing_side == "aiv" else "AIC sub-kernel"
        with pytest.raises(pypto.Error, match=f"{expected_missing}.*has no hard mix syncall"):
            _run(program, backend.BackendType.Ascend950)

    def test_a5_mixed_loop_nested_hard_barrier_lowers_with_skeleton(self):
        """Loop-nested hard barrier in an A5 mixed kernel lowers cleanly with an AIV1 loop skeleton."""
        program = pl.parse("""
import pypto.language as pl

@pl.program
class LoopNestedMixedBarrier:
    @pl.function(type=pl.FunctionType.InCore)
    def mixed(
        self,
        a: pl.Tensor[[64, 64], pl.FP16],
        b: pl.Tensor[[64, 64], pl.FP16],
        out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
    ) -> pl.Tensor[[64, 64], pl.FP32]:
        for step in pl.range(2):
            lhs = pl.load(a, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
            rhs = pl.load(b, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
            acc = pl.matmul(pl.move(lhs, target_memory=pl.Mem.Left), pl.move(rhs, target_memory=pl.Mem.Right))
            vec = pl.tile.move(
                acc, target_memory=pl.Mem.Vec, blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.none_box
            )
            out = pl.store(pl.add(vec, 1.0), [0, 0], out)
            pl.system.syncall(core_type=pl.KernelType.MIX)
        return out

    @pl.function(type=pl.FunctionType.Orchestration)
    def orchestrator(
        self,
        a: pl.Tensor[[64, 64], pl.FP16],
        b: pl.Tensor[[64, 64], pl.FP16],
        out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
    ) -> pl.Tensor[[64, 64], pl.FP32]:
        with pl.spmd(pl.system.available_cluster_count(), sync_start=True):
            out = self.mixed(a, b, out)
        return out
""")
        backend.reset_for_testing()
        backend.set_backend_type(backend.BackendType.Ascend950)
        assert isinstance(program, ir.Program)
        lowered = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
        (aic,) = [f for f in lowered.functions.values() if f.func_type == ir.FunctionType.AIC]
        (aiv,) = [f for f in lowered.functions.values() if f.func_type == ir.FunctionType.AIV]
        assert aiv.attrs.get("dual_aiv_dispatch") is True

        (lane_if,) = [s for s in ir.flatten_to_stmts(aiv.body) if isinstance(s, ir.IfStmt)]
        else_stmts = ir.flatten_to_stmts(lane_if.else_body.stmts)
        (else_loop,) = [s for s in else_stmts if isinstance(s, ir.ForStmt)]
        assert else_loop.kind == ir.ForKind.Sequential
        (else_barrier,) = [
            s.expr
            for s in ir.flatten_to_stmts(else_loop.body.stmts)
            if isinstance(s, ir.EvalStmt)
            and isinstance(s.expr, ir.Call)
            and s.expr.op.name == ir.get_op("system.syncall").name
        ]
        assert else_barrier.kwargs["core_type"] == "mix"

        orch = lowered.get_function("orchestrator")
        assert orch is not None
        generated = codegen.generate_orchestration(lowered, orch)
        ids = {r.code_name: r.func_id for r in generated.kernel_registrations}
        assert f"= {{{ids[aic.name]}, {ids[aiv.name]}, {ids[aiv.name]}}};" in generated.code


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
