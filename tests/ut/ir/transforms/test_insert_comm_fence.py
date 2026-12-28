# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: F722, F821

"""Unit tests for the ``InsertCommFence`` pass, as Before/Expected structural comparisons.

The pass enforces the data-before-signal contract. The ``notify`` itself needs no marker.

* **After every local publishing write** — a ``pl.store`` or cached scalar write
  into a window-bound destination, or a ``get`` into a window-bound local
  destination: a region ``pl.system.cacheinvalid(...)`` immediately followed by
  ``pl.system.fence()`` (unit ``[1, ...]`` region at the written coordinates for
  cached scalar ``tensor.write`` with whole-GM fallback for impure coordinates;
  full-shape zero-offset region for DMA ``tile.store`` / ``get``; and untagged
  whole-GM fallback for MX-layout targets).
* **After every bypass / remote publishing write** — ``remote_store``, ``put``,
  or ``DCACHE_BYPASS`` scalar ``tensor.write`` to a window: only
  ``pl.system.fence()``.
* **After every opaque publishing write** — a ``Submit``, or a call to an
  unregistered user function: a whole-GM ``pl.system.cacheinvalid()`` followed by
  ``pl.system.fence()``.
* **Before a cached payload access** following A5 HBG entry, a signal wait,
  GET completion or syncall, emit one whole-GM ``pl.system.cacheinvalid()``.

Each test builds a ``Before`` program, runs the pass, and structurally compares
the result against a hand-written ``Expected``. The pass runs inside
``passes.PassContext([])`` so the autouse verification context is bypassed —
mirroring ``test_stamp_tfree_split.py``.
"""

from textwrap import indent

import pypto
import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import backend, ir
from pypto.pypto_core import passes

N = 8


def _apply(program):
    """Run insert_comm_fence with verification disabled."""
    with passes.PassContext([]):
        return passes.insert_comm_fence()(program)


def test_window_store_then_notify():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            inp: pl.Tensor[[1, N], pl.FP32],
            win: pld.DistributedTensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
        ):
            local = pl.load(inp, [0, 0], [1, N])
            pl.store(local, [0, 0], win)  # publishing: win is window-bound
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            inp: pl.Tensor[[1, N], pl.FP32],
            win: pld.DistributedTensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
        ):
            local = pl.load(inp, [0, 0], [1, N])
            pl.store(local, [0, 0], win)
            pl.system.cacheinvalid(win, [1, N], [0, 0])
            pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    ir.assert_structural_equal(_apply(Before), Expected)


def test_window_store_with_channel_scale_then_notify():
    # Per-channel FIXPIPE writeback is also a local publishing write.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            lhs: pl.Tensor[[32, 64], pl.INT8],
            rhs: pl.Tensor[[64, 32], pl.INT8],
            scale: pl.Tensor[[1, 32], pl.UINT64],
            win: pld.DistributedTensor[[32, 32], pl.FP16],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
        ):
            a = pl.tile.load(lhs, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
            b = pl.tile.load(rhs, [0, 0], [64, 32], target_memory=pl.Mem.Mat)
            c = pl.tile.matmul(pl.tile.move(a, pl.Mem.Left), pl.tile.move(b, pl.Mem.Right))
            fp_mat = pl.tile.load(scale, [0, 0], [1, 32], target_memory=pl.Mem.Mat)
            fp = pl.tile.move(fp_mat, pl.Mem.Scaling)
            pl.tile.store(c, [0, 0], win, pre_quant=fp)
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            lhs: pl.Tensor[[32, 64], pl.INT8],
            rhs: pl.Tensor[[64, 32], pl.INT8],
            scale: pl.Tensor[[1, 32], pl.UINT64],
            win: pld.DistributedTensor[[32, 32], pl.FP16],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
        ):
            a = pl.tile.load(lhs, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
            b = pl.tile.load(rhs, [0, 0], [64, 32], target_memory=pl.Mem.Mat)
            c = pl.tile.matmul(pl.tile.move(a, pl.Mem.Left), pl.tile.move(b, pl.Mem.Right))
            fp_mat = pl.tile.load(scale, [0, 0], [1, 32], target_memory=pl.Mem.Mat)
            fp = pl.tile.move(fp_mat, pl.Mem.Scaling)
            pl.tile.store(c, [0, 0], win, pre_quant=fp)
            pl.system.cacheinvalid(win, [32, 32], [0, 0])
            pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    ir.assert_structural_equal(_apply(Before), Expected)


def test_scalar_write_to_window_then_notify():
    # ConvertTensorToTileOps deliberately keeps `tensor.write` unconverted when its
    # destination is a DistributedTensor (codegen lowers it to `pto.store`),
    # so the pass must recognise it as a publishing write like `tile.store`.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            win: pld.DistributedTensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.FP32],
        ):
            pl.write(win, [0, 0], val)  # publishing: win is window-bound
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            win: pld.DistributedTensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.FP32],
        ):
            pl.write(win, [0, 0], val)
            pl.system.cacheinvalid(win, [1, 1], [0, 0])
            pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    ir.assert_structural_equal(_apply(Before), Expected)


def test_scalar_write_to_plain_tensor_is_not_published():
    # Same op, plain Tensor destination: no peer can remote_load it, so no marker.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            plain: pl.Tensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.FP32],
        ):
            pl.write(plain, [0, 0], val)
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    ir.assert_structural_equal(_apply(Before), Before)


def test_remote_store_gets_fence_only():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            inp: pl.Tensor[[1, N], pl.FP32],
            dst: pld.DistributedTensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
        ):
            local = pl.load(inp, [0, 0], [1, N])
            pld.tile.remote_store(local, target=dst, peer=peer, offsets=[0, 0])
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            inp: pl.Tensor[[1, N], pl.FP32],
            dst: pld.DistributedTensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
        ):
            local = pl.load(inp, [0, 0], [1, N])
            pld.tile.remote_store(local, target=dst, peer=peer, offsets=[0, 0])
            pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    ir.assert_structural_equal(_apply(Before), Expected)


def test_plain_tensor_store_no_markers():
    # A plain (non-window) store is not a publishing write; nothing is inserted.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            inp: pl.Tensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            outp: pl.Out[pl.Tensor[[1, N], pl.FP32]],
            peer: pl.Scalar[pl.INT32],
        ):
            local = pl.load(inp, [0, 0], [1, N])
            pl.store(local, [0, 0], outp)  # plain tensor — not published to a peer
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    ir.assert_structural_equal(_apply(Before), Before)


def test_multiple_window_stores_each_get_cacheinvalid_and_fence():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            inp: pl.Tensor[[1, N], pl.FP32],
            win: pld.DistributedTensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
        ):
            local = pl.load(inp, [0, 0], [1, N])
            pl.store(local, [0, 0], win)
            pl.store(local, [0, 0], win)
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            inp: pl.Tensor[[1, N], pl.FP32],
            win: pld.DistributedTensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
        ):
            local = pl.load(inp, [0, 0], [1, N])
            pl.store(local, [0, 0], win)
            pl.system.cacheinvalid(win, [1, N], [0, 0])
            pl.system.fence()
            pl.store(local, [0, 0], win)
            pl.system.cacheinvalid(win, [1, N], [0, 0])
            pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    ir.assert_structural_equal(_apply(Before), Expected)


def test_two_distinct_windows_each_gets_cacheinvalid():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            inp: pl.Tensor[[1, N], pl.FP32],
            win_a: pld.DistributedTensor[[1, N], pl.FP32],
            win_b: pld.DistributedTensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
        ):
            local = pl.load(inp, [0, 0], [1, N])
            pl.store(local, [0, 0], win_a)
            pl.store(local, [0, 0], win_b)
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            inp: pl.Tensor[[1, N], pl.FP32],
            win_a: pld.DistributedTensor[[1, N], pl.FP32],
            win_b: pld.DistributedTensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
        ):
            local = pl.load(inp, [0, 0], [1, N])
            pl.store(local, [0, 0], win_a)
            pl.system.cacheinvalid(win_a, [1, N], [0, 0])
            pl.system.fence()
            pl.store(local, [0, 0], win_b)
            pl.system.cacheinvalid(win_b, [1, N], [0, 0])
            pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    ir.assert_structural_equal(_apply(Before), Expected)


def test_write_inside_if_branch():
    # The window store lives inside the branch; its cacheinvalid + fence are
    # emitted right after it, in the branch. The outer notify needs no marker.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            inp: pl.Tensor[[1, N], pl.FP32],
            win: pld.DistributedTensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            cond: pl.Scalar[pl.BOOL],
        ):
            local = pl.load(inp, [0, 0], [1, N])
            if cond:
                pl.store(local, [0, 0], win)
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            inp: pl.Tensor[[1, N], pl.FP32],
            win: pld.DistributedTensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            cond: pl.Scalar[pl.BOOL],
        ):
            local = pl.load(inp, [0, 0], [1, N])
            if cond:
                pl.store(local, [0, 0], win)
                pl.system.cacheinvalid(win, [1, N], [0, 0])
                pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    ir.assert_structural_equal(_apply(Before), Expected)


def test_notify_inside_if_write_before():
    # The write is before the if; its cacheinvalid + fence release the data for the
    # conditional notify, which needs no marker of its own.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            inp: pl.Tensor[[1, N], pl.FP32],
            win: pld.DistributedTensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            cond: pl.Scalar[pl.BOOL],
        ):
            local = pl.load(inp, [0, 0], [1, N])
            pl.store(local, [0, 0], win)
            if cond:
                pld.system.notify(
                    target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd
                )

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            inp: pl.Tensor[[1, N], pl.FP32],
            win: pld.DistributedTensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            cond: pl.Scalar[pl.BOOL],
        ):
            local = pl.load(inp, [0, 0], [1, N])
            pl.store(local, [0, 0], win)
            pl.system.cacheinvalid(win, [1, N], [0, 0])
            pl.system.fence()
            if cond:
                pld.system.notify(
                    target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd
                )

    ir.assert_structural_equal(_apply(Before), Expected)


def test_notify_inside_loop_after_write():
    # The pre-loop write's cacheinvalid + fence releases the data for the loop's
    # notify — even across the loop boundary. The notify gets nothing.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            inp: pl.Tensor[[1, N], pl.FP32],
            win: pld.DistributedTensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
        ):
            local = pl.load(inp, [0, 0], [1, N])
            pl.store(local, [0, 0], win)
            for i in pl.range(N):
                pld.system.notify(target=signal, peer=i, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            inp: pl.Tensor[[1, N], pl.FP32],
            win: pld.DistributedTensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
        ):
            local = pl.load(inp, [0, 0], [1, N])
            pl.store(local, [0, 0], win)
            pl.system.cacheinvalid(win, [1, N], [0, 0])
            pl.system.fence()
            for i in pl.range(N):
                pld.system.notify(target=signal, peer=i, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    ir.assert_structural_equal(_apply(Before), Expected)


def test_loop_back_edge_notify_then_write():
    # for { notify; store } — the tail store gets its cacheinvalid + fence; that
    # fence (previous / final iteration) covers the notify.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            inp: pl.Tensor[[1, N], pl.FP32],
            win: pld.DistributedTensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
        ):
            local = pl.load(inp, [0, 0], [1, N])
            for i in pl.range(N):
                pld.system.notify(
                    target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd
                )
                pl.store(local, [0, 0], win)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            inp: pl.Tensor[[1, N], pl.FP32],
            win: pld.DistributedTensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
        ):
            local = pl.load(inp, [0, 0], [1, N])
            for i in pl.range(N):
                pld.system.notify(
                    target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd
                )
                pl.store(local, [0, 0], win)
                pl.system.cacheinvalid(win, [1, N], [0, 0])
                pl.system.fence()

    ir.assert_structural_equal(_apply(Before), Expected)


def test_combo_ring_barrier_idiom():
    # for s: { for p: (if p != me: notify); store } — the ring-allreduce barrier.
    # Only the tail store gets a marker; the conditional barrier notify gets none.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            inp: pl.Tensor[[1, N], pl.FP32],
            win: pld.DistributedTensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            me: pl.Scalar[pl.INT32],
        ):
            local = pl.load(inp, [0, 0], [1, N])
            for _s in pl.range(N - 1):
                for p in pl.range(N):
                    if p != me:
                        pld.system.notify(
                            target=signal, peer=p, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd
                        )
                pl.store(local, [0, 0], win)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            inp: pl.Tensor[[1, N], pl.FP32],
            win: pld.DistributedTensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            me: pl.Scalar[pl.INT32],
        ):
            local = pl.load(inp, [0, 0], [1, N])
            for _s in pl.range(N - 1):
                for p in pl.range(N):
                    if p != me:
                        pld.system.notify(
                            target=signal, peer=p, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd
                        )
                pl.store(local, [0, 0], win)
                pl.system.cacheinvalid(win, [1, N], [0, 0])
                pl.system.fence()

    ir.assert_structural_equal(_apply(Before), Expected)


def test_combo_two_phase_loops():
    # for { notify; store }; for { notify; store } — reduce-scatter then allgather.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            inp: pl.Tensor[[1, N], pl.FP32],
            win: pld.DistributedTensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
        ):
            local = pl.load(inp, [0, 0], [1, N])
            for _s in pl.range(N):
                pld.system.notify(
                    target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd
                )
                pl.store(local, [0, 0], win)
            for _t in pl.range(N):
                pld.system.notify(
                    target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd
                )
                pl.store(local, [0, 0], win)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            inp: pl.Tensor[[1, N], pl.FP32],
            win: pld.DistributedTensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
        ):
            local = pl.load(inp, [0, 0], [1, N])
            for _s in pl.range(N):
                pld.system.notify(
                    target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd
                )
                pl.store(local, [0, 0], win)
                pl.system.cacheinvalid(win, [1, N], [0, 0])
                pl.system.fence()
            for _t in pl.range(N):
                pld.system.notify(
                    target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd
                )
                pl.store(local, [0, 0], win)
                pl.system.cacheinvalid(win, [1, N], [0, 0])
                pl.system.fence()

    ir.assert_structural_equal(_apply(Before), Expected)


def test_wait_then_read_inserts_whole_gm_cacheinvalid():
    # Consume side: a whole-GM cacheinvalid right after the wait, before the read.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            out: pl.Out[pl.Tensor[[1, 1], pl.INT32]],
        ):
            pld.system.wait(signal=signal, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Ge)
            val: pl.Scalar[pl.INT32] = pl.read(signal, [0, 0])
            pl.write(out, [0, 0], val)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            out: pl.Out[pl.Tensor[[1, 1], pl.INT32]],
        ):
            pld.system.wait(signal=signal, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Ge)
            pl.system.cacheinvalid()
            val: pl.Scalar[pl.INT32] = pl.read(signal, [0, 0])
            pl.write(out, [0, 0], val)

    ir.assert_structural_equal(_apply(Before), Expected)


def test_notify_wait_read_handshake():
    # notify; wait; read — the notify needs nothing; only the wait gets a whole-GM
    # cacheinvalid before the read.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            out: pl.Out[pl.Tensor[[1, 1], pl.INT32]],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.Set)
            pld.system.wait(signal=signal, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Ge)
            val: pl.Scalar[pl.INT32] = pl.read(signal, [0, 0])
            pl.write(out, [0, 0], val)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            out: pl.Out[pl.Tensor[[1, 1], pl.INT32]],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.Set)
            pld.system.wait(signal=signal, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Ge)
            pl.system.cacheinvalid()
            val: pl.Scalar[pl.INT32] = pl.read(signal, [0, 0])
            pl.write(out, [0, 0], val)

    ir.assert_structural_equal(_apply(Before), Expected)


def test_pure_wait_loop_gets_single_whole_gm_cacheinvalid():
    # A wait-all loop (`for src: if src != me: wait(...)`, the mesh composite's
    # per-barrier wait loop) performs no memory access between the waits, so ONE
    # whole-GM cacheinvalid after the loop is equivalent to one after every wait
    # — and (P-1) whole-cache flushes become 1 per barrier generation.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            signal: pld.DistributedTensor[[1, N], pl.INT32],
            nranks: pl.Scalar[pl.INT32],
            me: pl.Scalar[pl.INT32],
            out: pl.Out[pl.Tensor[[1, 1], pl.INT32]],
        ):
            for src in pl.range(nranks):
                if src != me:
                    pld.system.wait(signal=signal, offsets=[0, src], expected=1, cmp=pld.WaitCmp.Ge)
            val: pl.Scalar[pl.INT32] = pl.read(signal, [0, 0])
            pl.write(out, [0, 0], val)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            signal: pld.DistributedTensor[[1, N], pl.INT32],
            nranks: pl.Scalar[pl.INT32],
            me: pl.Scalar[pl.INT32],
            out: pl.Out[pl.Tensor[[1, 1], pl.INT32]],
        ):
            for src in pl.range(nranks):
                if src != me:
                    pld.system.wait(signal=signal, offsets=[0, src], expected=1, cmp=pld.WaitCmp.Ge)
            pl.system.cacheinvalid()
            val: pl.Scalar[pl.INT32] = pl.read(signal, [0, 0])
            pl.write(out, [0, 0], val)

    ir.assert_structural_equal(_apply(Before), Expected)


def test_consecutive_waits_share_one_whole_gm_cacheinvalid():
    # Two consecutive waits with no intervening memory access share ONE
    # whole-GM cacheinvalid after the run.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            signal: pld.DistributedTensor[[1, 2], pl.INT32],
            out: pl.Out[pl.Tensor[[1, 1], pl.INT32]],
        ):
            pld.system.wait(signal=signal, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Ge)
            pld.system.wait(signal=signal, offsets=[0, 1], expected=1, cmp=pld.WaitCmp.Ge)
            val: pl.Scalar[pl.INT32] = pl.read(signal, [0, 0])
            pl.write(out, [0, 0], val)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            signal: pld.DistributedTensor[[1, 2], pl.INT32],
            out: pl.Out[pl.Tensor[[1, 1], pl.INT32]],
        ):
            pld.system.wait(signal=signal, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Ge)
            pld.system.wait(signal=signal, offsets=[0, 1], expected=1, cmp=pld.WaitCmp.Ge)
            pl.system.cacheinvalid()
            val: pl.Scalar[pl.INT32] = pl.read(signal, [0, 0])
            pl.write(out, [0, 0], val)

    ir.assert_structural_equal(_apply(Before), Expected)


def test_bare_wait_loop_without_consumer_needs_no_invalidate():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            signal: pld.DistributedTensor[[1, N], pl.INT32],
            nranks: pl.Scalar[pl.INT32],
            me: pl.Scalar[pl.INT32],
        ):
            for src in pl.range(nranks):
                if src != me:
                    pld.system.wait(signal=signal, offsets=[0, src], expected=1, cmp=pld.WaitCmp.Ge)

    _assert_comm_equal(Before, Before)


def test_wait_reaches_cached_condition_on_back_edge_and_read_on_exit():
    # The previous iteration may have waited. Both the next condition and
    # the read on loop exit must see fresh data.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            signal: pld.DistributedTensor[[1, N], pl.INT32],
            nranks: pl.Scalar[pl.INT32],
            out: pl.Out[pl.Tensor[[1, 1], pl.INT32]],
        ):
            for src in pl.range(nranks):
                if pl.read(signal, [0, src]) != 0:
                    pld.system.wait(signal=signal, offsets=[0, src], expected=1, cmp=pld.WaitCmp.Ge)
            val: pl.Scalar[pl.INT32] = pl.read(signal, [0, 0])
            pl.write(out, [0, 0], val)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            signal: pld.DistributedTensor[[1, N], pl.INT32],
            nranks: pl.Scalar[pl.INT32],
            out: pl.Out[pl.Tensor[[1, 1], pl.INT32]],
        ):
            for src in pl.range(nranks):
                pl.system.cacheinvalid()
                if pl.read(signal, [0, src]) != 0:
                    pld.system.wait(signal=signal, offsets=[0, src], expected=1, cmp=pld.WaitCmp.Ge)
            pl.system.cacheinvalid()
            val: pl.Scalar[pl.INT32] = pl.read(signal, [0, 0])
            pl.write(out, [0, 0], val)

    ir.assert_structural_equal(_apply(Before), Expected)


def test_wait_free_loop_is_left_untouched():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            nranks: pl.Scalar[pl.INT32],
            out: pl.Out[pl.Tensor[[1, 1], pl.INT32]],
        ):
            for _ in pl.range(nranks):
                pass
            val: pl.Scalar[pl.INT32] = pl.read(out, [0, 0])
            pl.write(out, [0, 0], val)

    ir.assert_structural_equal(_apply(Before), Before)


def test_wait_free_loop_as_bare_body_is_left_untouched():
    # Same guarantee when the wait-free loop is the SOLE body of the function
    # (no enclosing SeqStmts): the bare-body path must not add a whole-GM
    # cacheinvalid after it either.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            signal: pld.DistributedTensor[[1, N], pl.INT32],
            nranks: pl.Scalar[pl.INT32],
            me: pl.Scalar[pl.INT32],
        ):
            for _ in pl.range(nranks):
                pass

    ir.assert_structural_equal(_apply(Before), Before)


def test_if_with_empty_branches_is_left_untouched():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            nranks: pl.Scalar[pl.INT32],
            cond: pl.Scalar[pl.BOOL],
            out: pl.Out[pl.Tensor[[1, 1], pl.INT32]],
        ):
            for _ in pl.range(nranks):
                if cond:
                    pass
            val: pl.Scalar[pl.INT32] = pl.read(out, [0, 0])
            pl.write(out, [0, 0], val)

    ir.assert_structural_equal(_apply(Before), Before)


def test_conditional_wait_with_empty_else_reaches_post_loop_read():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            signal: pld.DistributedTensor[[1, N], pl.INT32],
            nranks: pl.Scalar[pl.INT32],
            me: pl.Scalar[pl.INT32],
            out: pl.Out[pl.Tensor[[1, 1], pl.INT32]],
        ):
            for src in pl.range(nranks):
                if src != me:
                    pld.system.wait(signal=signal, offsets=[0, src], expected=1, cmp=pld.WaitCmp.Ge)
                else:
                    pass
            val: pl.Scalar[pl.INT32] = pl.read(signal, [0, 0])
            pl.write(out, [0, 0], val)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            signal: pld.DistributedTensor[[1, N], pl.INT32],
            nranks: pl.Scalar[pl.INT32],
            me: pl.Scalar[pl.INT32],
            out: pl.Out[pl.Tensor[[1, 1], pl.INT32]],
        ):
            for src in pl.range(nranks):
                if src != me:
                    pld.system.wait(signal=signal, offsets=[0, src], expected=1, cmp=pld.WaitCmp.Ge)
                else:
                    pass
            pl.system.cacheinvalid()
            val: pl.Scalar[pl.INT32] = pl.read(signal, [0, 0])
            pl.write(out, [0, 0], val)

    ir.assert_structural_equal(_apply(Before), Expected)


def test_bare_barrier_notify_no_marker():
    # A pure barrier notify (no data) needs nothing.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    ir.assert_structural_equal(_apply(Before), Before)


def test_orchestration_function_untouched():
    # The data-before-signal contract is InCore-only. An Orchestration function
    # dispatches tasks via cross-function calls; those are not GM publishing
    # writes, and inserting an InCore system.cacheinvalid there is rejected by
    # orchestration codegen. The pass must leave such functions unchanged.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def worker(self, x: pl.Tensor[[1, N], pl.FP32], out: pl.Out[pl.Tensor[[1, N], pl.FP32]]):
            local = pl.load(x, [0, 0], [1, N])
            pl.store(local, [0, 0], out)

        @pl.function(type=pl.FunctionType.Orchestration)
        def orch(self, x: pl.Tensor[[1, N], pl.FP32], out: pl.Out[pl.Tensor[[1, N], pl.FP32]]):
            self.worker(x, out)

    After = _apply(Before)
    # The Orchestration `orch` must be byte-for-byte unchanged (no markers); the
    # InCore `worker` (a plain store, not window-bound) is also unchanged.
    ir.assert_structural_equal(After, Before)


def test_opaque_cross_function_call_gets_whole_gm_marker():
    # A call to a user function is an opaque publishing write: its body is not
    # analysed here and it has no single addressable region, so the pass emits a
    # conservative whole-GM `cacheinvalid()` + `fence()` after it.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def helper(self, x: pl.Tensor[[1, N], pl.FP32], out: pl.Out[pl.Tensor[[1, N], pl.FP32]]):
            local = pl.load(x, [0, 0], [1, N])
            pl.store(local, [0, 0], out)

        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            inp: pl.Tensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            outp: pl.Out[pl.Tensor[[1, N], pl.FP32]],
            peer: pl.Scalar[pl.INT32],
        ):
            self.helper(inp, outp)
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def helper(self, x: pl.Tensor[[1, N], pl.FP32], out: pl.Out[pl.Tensor[[1, N], pl.FP32]]):
            local = pl.load(x, [0, 0], [1, N])
            pl.store(local, [0, 0], out)

        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            inp: pl.Tensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            outp: pl.Out[pl.Tensor[[1, N], pl.FP32]],
            peer: pl.Scalar[pl.INT32],
        ):
            self.helper(inp, outp)
            pl.system.cacheinvalid()
            pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    ir.assert_structural_equal(_apply(Before), Expected)


def test_idempotent():
    # Re-running the pass on already-marked IR inserts nothing.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            inp: pl.Tensor[[1, N], pl.FP32],
            win: pld.DistributedTensor[[1, N], pl.FP32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
        ):
            local = pl.load(inp, [0, 0], [1, N])
            pl.store(local, [0, 0], win)
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    once = _apply(Before)
    twice = _apply(once)
    ir.assert_structural_equal(twice, once)


@pytest.mark.parametrize(
    "ascend_backend,runtime,entry_acquire",
    [
        (backend.BackendType.Ascend950, passes.RuntimeKind.HOST_BUILD_GRAPH, True),
        (backend.BackendType.Ascend950, passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER, False),
        (backend.BackendType.Ascend910, passes.RuntimeKind.HOST_BUILD_GRAPH, False),
    ],
    indirect=["ascend_backend"],
)
def test_cached_gm_at_task_entry(ascend_backend, runtime, entry_acquire):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def scalar_read(self, data: pl.Tensor[[8], pl.INT32]):
            if pl.read(data, [0]) > 0:
                pl.system.fence()

        @pl.function(type=pl.FunctionType.AIV)
        def partial_write(self, data: pl.Out[pl.Tensor[[8], pl.INT32]], value: pl.Scalar[pl.INT32]):
            pl.write(data, [1], value)

        @pl.function(type=pl.FunctionType.AIV)
        def copy(self, src: pl.Tensor[[1, 8], pl.INT32], dst: pl.Out[pl.Tensor[[1, 8], pl.INT32]]):
            pl.store(pl.load(src, [0, 0], [1, 8]), [0, 0], dst)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def scalar_read(self, data: pl.Tensor[[8], pl.INT32]):
            pl.system.cacheinvalid()
            if pl.read(data, [0]) > 0:
                pl.system.fence()

        @pl.function(type=pl.FunctionType.AIV)
        def partial_write(self, data: pl.Out[pl.Tensor[[8], pl.INT32]], value: pl.Scalar[pl.INT32]):
            pl.system.cacheinvalid()
            pl.write(data, [1], value)

        @pl.function(type=pl.FunctionType.AIV)
        def copy(self, src: pl.Tensor[[1, 8], pl.INT32], dst: pl.Out[pl.Tensor[[1, 8], pl.INT32]]):
            pl.store(pl.load(src, [0, 0], [1, 8]), [0, 0], dst)

    with passes.PassContext([], runtime=runtime):
        after = passes.insert_comm_fence()(Before)
        ir.assert_structural_equal(after, Expected if entry_acquire else Before)
        ir.assert_structural_equal(passes.insert_comm_fence()(after), after)


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
def test_hbg_entry_skips_dcache_bypass_only_kernels(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def bypass_read_only(self, flags: pl.Tensor[[8], pl.INT32]):
            if pl.read(flags, [0], cache=pl.CachePolicy.DCACHE_BYPASS) > 0:
                pl.system.fence()

        @pl.function(type=pl.FunctionType.AIV)
        def bypass_write_only(self, flags: pl.Out[pl.Tensor[[8], pl.INT32]], value: pl.Scalar[pl.INT32]):
            pl.write(flags, [1], value, cache=pl.CachePolicy.DCACHE_BYPASS)

        @pl.function(type=pl.FunctionType.AIV)
        def bypass_with_dma(
            self,
            src: pl.Tensor[[1, 8], pl.INT32],
            flags: pl.Tensor[[8], pl.INT32],
            dst: pl.Out[pl.Tensor[[1, 8], pl.INT32]],
            out: pl.Out[pl.Tensor[[8], pl.INT32]],
        ):
            pl.store(pl.load(src, [0, 0], [1, 8]), [0, 0], dst)
            v = pl.read(flags, [0], cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.write(out, [0], v, cache=pl.CachePolicy.DCACHE_BYPASS)

        @pl.function(type=pl.FunctionType.AIV)
        def mixed_bypass_and_cached_read(
            self, flags: pl.Tensor[[8], pl.INT32], data: pl.Tensor[[8], pl.INT32]
        ):
            if pl.read(flags, [0], cache=pl.CachePolicy.DCACHE_BYPASS) > 0:
                if pl.read(data, [0]) > 0:
                    pl.system.fence()

        @pl.function(type=pl.FunctionType.AIV)
        def mixed_bypass_with_cached_index(
            self, flags: pl.Tensor[[8], pl.INT32], idx: pl.Tensor[[1], pl.INDEX]
        ):
            if pl.read(flags, [pl.read(idx, [0])], cache=pl.CachePolicy.DCACHE_BYPASS) > 0:
                pl.system.fence()

        @pl.function(type=pl.FunctionType.AIV)
        def mixed_bypass_and_cached_write(
            self,
            flags: pl.Out[pl.Tensor[[8], pl.INT32]],
            out: pl.Out[pl.Tensor[[8], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            pl.write(flags, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.write(out, [0], value)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def bypass_read_only(self, flags: pl.Tensor[[8], pl.INT32]):
            if pl.read(flags, [0], cache=pl.CachePolicy.DCACHE_BYPASS) > 0:
                pl.system.fence()

        @pl.function(type=pl.FunctionType.AIV)
        def bypass_write_only(self, flags: pl.Out[pl.Tensor[[8], pl.INT32]], value: pl.Scalar[pl.INT32]):
            pl.write(flags, [1], value, cache=pl.CachePolicy.DCACHE_BYPASS)

        @pl.function(type=pl.FunctionType.AIV)
        def bypass_with_dma(
            self,
            src: pl.Tensor[[1, 8], pl.INT32],
            flags: pl.Tensor[[8], pl.INT32],
            dst: pl.Out[pl.Tensor[[1, 8], pl.INT32]],
            out: pl.Out[pl.Tensor[[8], pl.INT32]],
        ):
            pl.store(pl.load(src, [0, 0], [1, 8]), [0, 0], dst)
            v = pl.read(flags, [0], cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.write(out, [0], v, cache=pl.CachePolicy.DCACHE_BYPASS)

        @pl.function(type=pl.FunctionType.AIV)
        def mixed_bypass_and_cached_read(
            self, flags: pl.Tensor[[8], pl.INT32], data: pl.Tensor[[8], pl.INT32]
        ):
            if pl.read(flags, [0], cache=pl.CachePolicy.DCACHE_BYPASS) > 0:
                pl.system.cacheinvalid()
                if pl.read(data, [0]) > 0:
                    pl.system.fence()

        @pl.function(type=pl.FunctionType.AIV)
        def mixed_bypass_with_cached_index(
            self, flags: pl.Tensor[[8], pl.INT32], idx: pl.Tensor[[1], pl.INDEX]
        ):
            pl.system.cacheinvalid()
            if pl.read(flags, [pl.read(idx, [0])], cache=pl.CachePolicy.DCACHE_BYPASS) > 0:
                pl.system.fence()

        @pl.function(type=pl.FunctionType.AIV)
        def mixed_bypass_and_cached_write(
            self,
            flags: pl.Out[pl.Tensor[[8], pl.INT32]],
            out: pl.Out[pl.Tensor[[8], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            pl.write(flags, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.system.cacheinvalid()
            pl.write(out, [0], value)

    _assert_comm_equal(Before, Expected, runtime=passes.RuntimeKind.HOST_BUILD_GRAPH)


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
def test_wait_with_only_dcache_bypass_access_needs_no_invalidate(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def wait_with_bypass_guard(
            self,
            flags: pl.Tensor[[4], pl.INT32],
            sig: pld.DistributedTensor[[4, 1], pl.INT32],
        ):
            for p in pl.range(4):
                if pl.read(flags, [p], cache=pl.CachePolicy.DCACHE_BYPASS) > 0:
                    pld.system.wait(signal=sig, offsets=[p, 0], expected=1, cmp=pld.WaitCmp.Ge)

        @pl.function(type=pl.FunctionType.AIV)
        def wait_with_bypass_for_bound(
            self,
            flags: pl.Tensor[[4], pl.INT32],
            sig: pld.DistributedTensor[[4, 1], pl.INT32],
        ):
            for p in pl.range(pl.cast(pl.read(flags, [0], cache=pl.CachePolicy.DCACHE_BYPASS), pl.INDEX)):
                pld.system.wait(signal=sig, offsets=[p, 0], expected=1, cmp=pld.WaitCmp.Ge)

        @pl.function(type=pl.FunctionType.AIV)
        def wait_with_bypass_while_cond(
            self,
            flags: pl.Tensor[[4], pl.INT32],
            sig: pld.DistributedTensor[[4, 1], pl.INT32],
        ):
            while pl.read(flags, [0], cache=pl.CachePolicy.DCACHE_BYPASS) > 0:
                pld.system.wait(signal=sig, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Ge)

        @pl.function(type=pl.FunctionType.AIV)
        def consecutive_waits_with_bypass_operand(
            self,
            flags: pl.Tensor[[4], pl.INT32],
            sig: pld.DistributedTensor[[4, 1], pl.INT32],
        ):
            pld.system.wait(signal=sig, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Ge)
            pld.system.wait(
                signal=sig,
                offsets=[1, 0],
                expected=pl.read(flags, [0], cache=pl.CachePolicy.DCACHE_BYPASS),
                cmp=pld.WaitCmp.Ge,
            )

    _assert_comm_equal(Before, Before)


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
def test_hbg_entry_skips_dcache_bypass_while_poll_and_aic_pipeline(ascend_backend, default_pass_manager):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def poll_while_and_write(
            self,
            flag: pl.Tensor[[1], pl.INT32],
            payload: pl.Tensor[[1], pl.INT32],
            out: pl.Out[pl.Tensor[[1], pl.INT32]],
        ):
            while pl.read(flag, [0], cache=pl.CachePolicy.DCACHE_BYPASS) == 0:
                pass
            pl.system.fence()
            val = pl.read(payload, [0], cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.write(out, [0], val, cache=pl.CachePolicy.DCACHE_BYPASS)

        @pl.function(type=pl.FunctionType.AIC)
        def aic_bypass_publish(
            self,
            payload: pl.Out[pl.Tensor[[1], pl.INT32]],
            flag: pl.Out[pl.Tensor[[1], pl.INT32]],
        ):
            pl.write(payload, [0], 42, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.system.fence()
            pl.write(flag, [0], 1, cache=pl.CachePolicy.DCACHE_BYPASS)

    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        _assert_pipeline_ir(Before, Before, default_pass_manager)


def _assert_pipeline_ir(before, expected, pass_manager):
    after = pass_manager.run_passes(before)
    # Lower the hand-written reference with the same pipeline, keeping its markers intact.
    for transform in pass_manager.passes:
        if transform.get_name() != "InsertCommFence":
            expected = transform(expected)
    ir.assert_structural_equal(after, expected)
    ir.assert_structural_equal(passes.insert_comm_fence()(after), after)


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    "runtime", [passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER, passes.RuntimeKind.HOST_BUILD_GRAPH]
)
def test_only_get_completion_acquires_local_payload(ascend_backend, runtime, default_pass_manager):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def send(self, local: pl.Tensor[[32], pl.FP32], remote: pld.DistributedTensor[[32], pl.FP32]):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            event = pld.tensor.put_async_event(remote, 1, local, session)[1]
            alias = event
            pld.system.wait_event(alias)

        @pl.function(type=pl.FunctionType.AIV)
        def exchange(
            self,
            local: pl.Tensor[[32], pl.FP32],
            remote: pld.DistributedTensor[[32], pl.FP32],
            other_dst: pl.Tensor[[32], pl.FP32],
            dst: pl.Tensor[[32], pl.FP32],
            out: pl.Out[pl.Tensor[[1], pl.FP32]],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            first_put = pld.tensor.put_async_event(remote, 1, local, session)[1]
            sent = pld.tensor.put_async_event(remote, 1, local, session)[1]
            first_get = pld.tensor.get_async_event(other_dst, 1, remote, session)[1]
            fetched = pld.tensor.get_async_event(dst, 1, remote, session)[1]
            pld.system.wait_event(first_get, session)
            pld.system.wait_event(first_put, session)
            pld.system.wait_event(fetched, session)
            pld.system.wait_event(sent, session)
            pl.write(out, [0], pl.read(dst, [0]))

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def send(self, local: pl.Tensor[[32], pl.FP32], remote: pld.DistributedTensor[[32], pl.FP32]):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            event = pld.tensor.put_async_event(remote, 1, local, session)[1]
            alias = event
            pld.system.wait_event(alias)

        @pl.function(type=pl.FunctionType.AIV)
        def exchange(
            self,
            local: pl.Tensor[[32], pl.FP32],
            remote: pld.DistributedTensor[[32], pl.FP32],
            other_dst: pl.Tensor[[32], pl.FP32],
            dst: pl.Tensor[[32], pl.FP32],
            out: pl.Out[pl.Tensor[[1], pl.FP32]],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            first_put = pld.tensor.put_async_event(remote, 1, local, session)[1]
            sent = pld.tensor.put_async_event(remote, 1, local, session)[1]
            first_get = pld.tensor.get_async_event(other_dst, 1, remote, session)[1]
            fetched = pld.tensor.get_async_event(dst, 1, remote, session)[1]
            pld.system.wait_event(first_get, session)
            pld.system.wait_event(first_put, session)
            pld.system.wait_event(fetched, session)
            pld.system.wait_event(sent, session)
            # Both GET waits share one untagged, whole-GM acquire at the first cached read.
            pl.system.cacheinvalid()
            pl.write(out, [0], pl.read(dst, [0]))

    with passes.PassContext([], runtime=runtime):
        _assert_pipeline_ir(Before, Expected, default_pass_manager)


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    "middle_read, consumer",
    [
        (False, "read"),
        (True, "read"),
        (False, "dma"),
        (False, "write"),
        (False, "explicit_invalidate"),
        (False, "explicit_fence"),
    ],
)
def test_acquire_at_first_cached_consumer(ascend_backend, default_pass_manager, middle_read, consumer):
    acquire = "pl.system.cacheinvalid()"
    middle = "pl.write(out, [0], pl.read(first, [0]))" if middle_read else ""
    # The middle Scalar write targets `out`, and the PUT below reads `first`.
    # Distinct parameters are not distinct storage -- PyPTO has no runtime
    # `noalias` contract -- so that write may land in the PUT's payload and
    # must be published before URMA reads it. InsertCommFence cannot scope the
    # release to `first`, and emits a whole-GM clean plus a fence.
    put_release = f"{acquire}\npl.system.fence()\n" if middle_read else ""
    read = "pl.write(out, [1], pl.read(second, [0]))"
    write = "pl.write(out, [1], value)"
    dma = "pl.store(pl.load(second, [0], [32]), [0], out)"
    # Each pair spells out the original consumer and its expected acquire placement.
    final, expected_final = {
        "read": (read, f"{acquire}\n{read}"),
        "explicit_invalidate": (f"{acquire}\n{read}", f"{acquire}\n{read}"),
        "explicit_fence": (f"pl.system.fence()\n{read}", f"pl.system.fence()\n{acquire}\n{read}"),
        "dma": (dma, dma),
        "write": (write, f"{acquire}\n{write}"),
    }[consumer]
    source = """
@pl.program
class {name}:
    @pl.function(type=pl.FunctionType.AIV)
    def exchange(self, first: pl.Tensor[[32], pl.FP32], second: pl.Tensor[[32], pl.FP32],
                 remote: pld.DistributedTensor[[32], pl.FP32], out: pl.Out[pl.Tensor[[32], pl.FP32]],
                 value: pl.Scalar[pl.FP32]):
        session = pld.system.make_session(pld.get_comm_ctx(remote))
        g1 = pld.tensor.get_async_event(first, 1, remote, session)[1]
        pld.system.wait_event(g1)
{middle}
{put_release}        p = pld.tensor.put_async_event(remote, 1, first, session)[1]
        pld.system.wait_event(p)
        g2 = pld.tensor.get_async_event(second, 1, remote, session)[1]
        pld.system.wait_event(g2)
{final}
"""
    Before = pl.parse_program(
        source.format(
            name="Before", middle=indent(middle, " " * 8), put_release="", final=indent(final, " " * 8)
        )
    )
    expected_middle = f"{acquire}\n{middle}" if middle_read else ""

    def _expected(name, release):
        return pl.parse_program(
            source.format(
                name=name,
                middle=indent(expected_middle, " " * 8),
                put_release=indent(release, " " * 8),
                final=indent(expected_final, " " * 8),
            )
        )

    with passes.PassContext([], runtime=passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER):
        # The Gather payload release is driven by the lowered tile form, so it
        # appears in the pipeline result but not when the pass runs alone on
        # this tensor-level IR.
        ir.assert_structural_equal(passes.insert_comm_fence()(Before), _expected("Expected", ""))
        _assert_pipeline_ir(Before, _expected("ExpectedLowered", put_release), default_pass_manager)


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    "runtime", [passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER, passes.RuntimeKind.HOST_BUILD_GRAPH]
)
def test_gather_put_async_after_dcache_bypass_write_uses_fence_only(
    ascend_backend, runtime, default_pass_manager
):
    entry_acquire = runtime == passes.RuntimeKind.HOST_BUILD_GRAPH

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def bypass_then_put(
            self,
            remote: pld.DistributedTensor[[32], pl.INT32],
            local: pl.InOut[pl.Tensor[[32], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            pl.write(local, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            ev = pld.tensor.put_async_event(remote, 1, local, session)[1]
            pld.system.wait_event(ev, session)

        @pl.function(type=pl.FunctionType.AIV)
        def bypass_with_manual_fence_then_put(
            self,
            remote: pld.DistributedTensor[[32], pl.INT32],
            local: pl.InOut[pl.Tensor[[32], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            pl.write(local, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.system.fence()
            ev = pld.tensor.put_async_event(remote, 1, local, session)[1]
            pld.system.wait_event(ev, session)

        @pl.function(type=pl.FunctionType.AIV)
        def cached_then_bypass_then_put(
            self,
            remote: pld.DistributedTensor[[32], pl.INT32],
            other: pl.InOut[pl.Tensor[[32], pl.INT32]],
            local: pl.InOut[pl.Tensor[[32], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            pl.write(other, [0], value)
            pl.write(local, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            ev = pld.tensor.put_async_event(remote, 1, local, session)[1]
            pld.system.wait_event(ev, session)

        @pl.function(type=pl.FunctionType.AIV)
        def bypass_then_cached_then_put(
            self,
            remote: pld.DistributedTensor[[32], pl.INT32],
            other: pl.InOut[pl.Tensor[[32], pl.INT32]],
            local: pl.InOut[pl.Tensor[[32], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            pl.write(local, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.write(other, [0], value)
            ev = pld.tensor.put_async_event(remote, 1, local, session)[1]
            pld.system.wait_event(ev, session)

        @pl.function(type=pl.FunctionType.AIV)
        def cached_then_fence_then_bypass_then_put(
            self,
            remote: pld.DistributedTensor[[32], pl.INT32],
            other: pl.InOut[pl.Tensor[[32], pl.INT32]],
            local: pl.InOut[pl.Tensor[[32], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            pl.write(other, [0], value)
            pl.system.fence()
            pl.write(local, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            ev = pld.tensor.put_async_event(remote, 1, local, session)[1]
            pld.system.wait_event(ev, session)

        @pl.function(type=pl.FunctionType.AIV)
        def bypass_then_repeated_put(
            self,
            remote: pld.DistributedTensor[[32], pl.INT32],
            local: pl.InOut[pl.Tensor[[32], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            pl.write(local, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            ev0 = pld.tensor.put_async_event(remote, 1, local, session)[1]
            ev1 = pld.tensor.put_async_event(remote, 2, local, session)[1]
            pld.system.wait_event(ev0, session)
            pld.system.wait_event(ev1, session)

        @pl.function(type=pl.FunctionType.AIV)
        def bypass_window_write_then_put(
            self,
            remote: pld.DistributedTensor[[32], pl.INT32],
            local_win: pl.InOut[pld.DistributedTensor[[32], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            pl.write(local_win, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            ev = pld.tensor.put_async_event(remote, 1, local_win, session)[1]
            pld.system.wait_event(ev, session)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def bypass_then_put(
            self,
            remote: pld.DistributedTensor[[32], pl.INT32],
            local: pl.InOut[pl.Tensor[[32], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            pl.write(local, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.system.fence()
            ev = pld.tensor.put_async_event(remote, 1, local, session)[1]
            pld.system.wait_event(ev, session)

        @pl.function(type=pl.FunctionType.AIV)
        def bypass_with_manual_fence_then_put(
            self,
            remote: pld.DistributedTensor[[32], pl.INT32],
            local: pl.InOut[pl.Tensor[[32], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            pl.write(local, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.system.fence()
            ev = pld.tensor.put_async_event(remote, 1, local, session)[1]
            pld.system.wait_event(ev, session)

        @pl.function(type=pl.FunctionType.AIV)
        def cached_then_bypass_then_put(
            self,
            remote: pld.DistributedTensor[[32], pl.INT32],
            other: pl.InOut[pl.Tensor[[32], pl.INT32]],
            local: pl.InOut[pl.Tensor[[32], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            if entry_acquire:
                pl.system.cacheinvalid()
            pl.write(other, [0], value)
            pl.write(local, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.system.cacheinvalid()
            pl.system.fence()
            ev = pld.tensor.put_async_event(remote, 1, local, session)[1]
            pld.system.wait_event(ev, session)

        @pl.function(type=pl.FunctionType.AIV)
        def bypass_then_cached_then_put(
            self,
            remote: pld.DistributedTensor[[32], pl.INT32],
            other: pl.InOut[pl.Tensor[[32], pl.INT32]],
            local: pl.InOut[pl.Tensor[[32], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            pl.write(local, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            if entry_acquire:
                pl.system.cacheinvalid()
            pl.write(other, [0], value)
            pl.system.cacheinvalid()
            pl.system.fence()
            ev = pld.tensor.put_async_event(remote, 1, local, session)[1]
            pld.system.wait_event(ev, session)

        @pl.function(type=pl.FunctionType.AIV)
        def cached_then_fence_then_bypass_then_put(
            self,
            remote: pld.DistributedTensor[[32], pl.INT32],
            other: pl.InOut[pl.Tensor[[32], pl.INT32]],
            local: pl.InOut[pl.Tensor[[32], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            if entry_acquire:
                pl.system.cacheinvalid()
            pl.write(other, [0], value)
            pl.system.fence()
            pl.write(local, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.system.cacheinvalid()
            pl.system.fence()
            ev = pld.tensor.put_async_event(remote, 1, local, session)[1]
            pld.system.wait_event(ev, session)

        @pl.function(type=pl.FunctionType.AIV)
        def bypass_then_repeated_put(
            self,
            remote: pld.DistributedTensor[[32], pl.INT32],
            local: pl.InOut[pl.Tensor[[32], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            pl.write(local, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.system.fence()
            ev0 = pld.tensor.put_async_event(remote, 1, local, session)[1]
            ev1 = pld.tensor.put_async_event(remote, 2, local, session)[1]
            pld.system.wait_event(ev0, session)
            pld.system.wait_event(ev1, session)

        @pl.function(type=pl.FunctionType.AIV)
        def bypass_window_write_then_put(
            self,
            remote: pld.DistributedTensor[[32], pl.INT32],
            local_win: pl.InOut[pld.DistributedTensor[[32], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            pl.write(local_win, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.system.fence()
            ev = pld.tensor.put_async_event(remote, 1, local_win, session)[1]
            pld.system.wait_event(ev, session)

    with passes.PassContext([], runtime=runtime):
        _assert_pipeline_ir(Before, Expected, default_pass_manager)

    # Without a spurious cacheinvalid before put_async, a stale cached read after
    # a DCACHE_BYPASS write and put_async is still diagnosed by VerifyScalarStaleReads.
    @pl.program
    class StaleAfterPut:
        @pl.function(type=pl.FunctionType.AIV)
        def f(
            self,
            remote: pld.DistributedTensor[[32], pl.INT32],
            local: pl.InOut[pl.Tensor[[32], pl.INT32]],
            out: pl.Out[pl.Tensor[[1], pl.INT32]],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            old = pl.read(local, [0])
            pl.write(local, [0], old + old, cache=pl.CachePolicy.DCACHE_BYPASS)
            ev = pld.tensor.put_async_event(remote, 1, local, session)[1]
            pld.system.wait_event(ev, session)
            pl.write(out, [0], pl.read(local, [0]))

    with passes.PassContext([], runtime=runtime), pytest.raises(pypto.Error, match="may read a stale value"):
        default_pass_manager.run_passes(StaleAfterPut)

    # Crossing a GET wait_event or signal wait after a fenced DCACHE_BYPASS write
    # emits an untagged whole-GM acquire invalidate and passes VerifyScalarStaleReads
    # on both TENSORMAP_AND_RINGBUFFER and HOST_BUILD_GRAPH.
    @pl.program
    class PutThenAcquireReuse:
        @pl.function(type=pl.FunctionType.AIV)
        def put_then_get_wait_event(
            self,
            remote: pld.DistributedTensor[[32], pl.INT32],
            local: pl.InOut[pl.Tensor[[32], pl.INT32]],
            out: pl.Out[pl.Tensor[[1], pl.INT32]],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            old = pl.read(local, [0])
            pl.write(local, [0], old + old, cache=pl.CachePolicy.DCACHE_BYPASS)
            ev_put = pld.tensor.put_async_event(remote, 1, local, session)[1]
            pld.system.wait_event(ev_put, session)
            ev_get = pld.tensor.get_async_event(local, 1, remote, session)[1]
            pld.system.wait_event(ev_get, session)
            pl.write(out, [0], pl.read(local, [0]))

        @pl.function(type=pl.FunctionType.AIV)
        def put_then_signal_wait(
            self,
            remote: pld.DistributedTensor[[32], pl.INT32],
            sig: pld.DistributedTensor[[4, 1], pl.INT32],
            local: pl.InOut[pl.Tensor[[32], pl.INT32]],
            out: pl.Out[pl.Tensor[[1], pl.INT32]],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            old = pl.read(local, [0])
            pl.write(local, [0], old + old, cache=pl.CachePolicy.DCACHE_BYPASS)
            ev = pld.tensor.put_async_event(remote, 1, local, session)[1]
            pld.system.wait_event(ev, session)
            pld.system.wait(signal=sig, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Ge)
            pl.write(out, [0], pl.read(local, [0]))

    with passes.PassContext([], runtime=runtime):
        compiled = default_pass_manager.run_passes(PutThenAcquireReuse)
        get_ir = str(compiled["put_then_get_wait_event"])
        wait_ir = str(compiled["put_then_signal_wait"])
        expected_ci = 2 if entry_acquire else 1
        assert get_ir.count("pl.system.cacheinvalid()") == expected_ci
        assert "comm_acquire" not in get_ir
        assert wait_ir.count("pl.system.cacheinvalid()") == expected_ci
        assert "comm_acquire" not in wait_ir

    # Unfenced DCACHE_BYPASS writes before signal wait or GET wait_event must still
    # be rejected: AcquireBarrier only advances FencedStale, never unfenced Stale.
    @pl.program
    class UnfencedBypassBeforeSignalWait:
        @pl.function(type=pl.FunctionType.AIV)
        def f(
            self,
            sig: pld.DistributedTensor[[4, 1], pl.INT32],
            local: pl.InOut[pl.Tensor[[32], pl.INT32]],
            out: pl.Out[pl.Tensor[[1], pl.INT32]],
        ):
            old = pl.read(local, [0])
            pl.write(local, [0], old + old, cache=pl.CachePolicy.DCACHE_BYPASS)
            pld.system.wait(signal=sig, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Ge)
            pl.write(out, [0], pl.read(local, [0]))

    @pl.program
    class UnfencedBypassBeforeGetWaitEvent:
        @pl.function(type=pl.FunctionType.AIV)
        def f(
            self,
            remote: pld.DistributedTensor[[32], pl.INT32],
            local: pl.InOut[pl.Tensor[[32], pl.INT32]],
            out: pl.Out[pl.Tensor[[1], pl.INT32]],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            old = pl.read(local, [0])
            pl.write(local, [0], old + old, cache=pl.CachePolicy.DCACHE_BYPASS)
            ev_get = pld.tensor.get_async_event(local, 1, remote, session)[1]
            pld.system.wait_event(ev_get, session)
            pl.write(out, [0], pl.read(local, [0]))

    with passes.PassContext([], runtime=runtime), pytest.raises(pypto.Error, match="may read a stale value"):
        default_pass_manager.run_passes(UnfencedBypassBeforeSignalWait)
    with passes.PassContext([], runtime=runtime), pytest.raises(pypto.Error, match="may read a stale value"):
        default_pass_manager.run_passes(UnfencedBypassBeforeGetWaitEvent)

    # Anti-piggybacking: a DCACHE_BYPASS write *after* a GET wait_event (even if
    # fenced) cannot rely on the earlier GET's deferred acquire invalidate.
    @pl.program
    class BypassWriteAfterGetEvent:
        @pl.function(type=pl.FunctionType.AIV)
        def f(
            self,
            remote: pld.DistributedTensor[[32], pl.INT32],
            other: pl.InOut[pl.Tensor[[32], pl.INT32]],
            local: pl.InOut[pl.Tensor[[32], pl.INT32]],
            out: pl.Out[pl.Tensor[[1], pl.INT32]],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            old = pl.read(local, [0])
            ev_get = pld.tensor.get_async_event(other, 1, remote, session)[1]
            pld.system.wait_event(ev_get, session)
            pl.write(local, [0], old + old, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.system.fence()
            pl.write(out, [0], pl.read(local, [0]))

    with passes.PassContext([], runtime=runtime), pytest.raises(pypto.Error, match="may read a stale value"):
        default_pass_manager.run_passes(BypassWriteAfterGetEvent)


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
def test_gather_put_async_nested_cached_write_in_bypass_stays_conservative(ascend_backend):
    # In standalone unflattened IR, a cached write chained inside the target operand of a
    # DCACHE_BYPASS write must not be downgraded to fence-only before put_async.
    source = """
@pl.program
class {name}:
    @pl.function(type=pl.FunctionType.AIV)
    def chained(
        self,
        remote: pld.DistributedTensor[[32], pl.INT32],
        local: pl.InOut[pl.Tensor[[32], pl.INT32]],
        value: pl.Scalar[pl.INT32],
    ):
        session = pld.system.make_session(pld.get_comm_ctx(remote))
        pl.write(pl.write(local, [1], value), [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
{release}        _put_res = pld.tensor.put_async_event(remote, 1, local, session)
"""
    Before = pl.parse_program(source.format(name="Before", release=""))
    Expected = pl.parse_program(
        source.format(
            name="Expected", release="        pl.system.cacheinvalid()\n        pl.system.fence()\n"
        )
    )
    _assert_comm_equal(Before, Expected)


@pytest.mark.parametrize(
    "loop,exit_stmt,release_inside,release_after",
    [
        ("for i in pl.range(0)", "", False, False),
        ("for i in pl.range(1)", "", False, True),
        ("for i in pl.range(4)", "", True, True),
        ("for i in pl.range(n)", "continue", True, True),
        ("for i in pl.range(n)", "break", False, True),
        ("for i in pl.range(n)", "return", False, False),
        ("while pl.read(other, [0]) > 0", "continue", True, True),
    ],
)
def test_async_put_loop_publishes_writes_on_reachable_edges(loop, exit_stmt, release_inside, release_after):
    # The write to a different parameter can still alias the PUT source. A
    # break reaches only the final PUT, a return reaches neither PUT.
    source = """
@pl.program
class {name}:
    @pl.function(type=pl.FunctionType.AIV)
    def send(self, local: pl.Tensor[[32], pl.INT32], remote: pl.InOut[pld.DistributedTensor[[32], pl.INT32]],
             other: pl.InOut[pl.Tensor[[32], pl.INT32]], n: pl.Scalar[pl.INT32]):
        session = pld.system.make_session(pld.get_comm_ctx(remote))
        {loop}:
{inside}            pair = pld.tensor.put_async_event(remote, 1, local, session)
            pld.system.wait_event(pair[1])
            if n > 1:
                pl.write(other, [0], 0)
                {exit_stmt}
{after}        last = pld.tensor.put_async_event(remote, 1, local, session)
        pld.system.wait_event(last[1])
"""
    release = "pl.system.cacheinvalid()\npl.system.fence()\n"
    before = pl.parse_program(
        source.format(name="Before", loop=loop, exit_stmt=exit_stmt, inside="", after="")
    )
    expected = pl.parse_program(
        source.format(
            name="Expected",
            loop=loop,
            exit_stmt=exit_stmt,
            inside=indent(release, " " * 12) if release_inside else "",
            after=indent(release, " " * 8) if release_after else "",
        )
    )
    _assert_comm_equal(before, expected)


@pytest.mark.parametrize("bound", ["0", "1", "15", "n"])
@pytest.mark.parametrize("bypass", [False, True])
def test_async_put_loop_hoists_incoming_release(bound, bypass):
    # A dynamic loop publishes even on its skip path. A statically empty
    # loop has no reachable PUT, so only the tail needs the release.
    source = """
@pl.program
class {name}:
    @pl.function(type=pl.FunctionType.AIV)
    def send(self, local: pl.InOut[pl.Tensor[[32], pl.INT32]],
             remote: pl.InOut[pld.DistributedTensor[[32], pl.INT32]], n: pl.Scalar[pl.INT32]):
        session = pld.system.make_session(pld.get_comm_ctx(remote))
        pl.write(local, [0], n{policy})
{entry}        for i in pl.range({bound}):
            pair = pld.tensor.put_async_event(remote, 1, local, session)
            pld.system.wait_event(pair[1])
{after}        last = pld.tensor.put_async_event(remote, 1, local, session)
        pld.system.wait_event(last[1])
"""
    policy = ", cache=pl.CachePolicy.DCACHE_BYPASS" if bypass else ""
    release = "        pl.system.fence()\n"
    if not bypass:
        release = "        pl.system.cacheinvalid()\n" + release
    before = pl.parse_program(source.format(name="Before", bound=bound, policy=policy, entry="", after=""))
    expected = pl.parse_program(
        source.format(
            name="Expected",
            bound=bound,
            policy=policy,
            entry=release if bound != "0" else "",
            after=release if bound == "0" else "",
        )
    )
    _assert_comm_equal(before, expected)


def test_async_put_release_precedes_outermost_read_only_loop():
    source = """
@pl.program
class {name}:
    @pl.function(type=pl.FunctionType.AIV)
    def send(self, local: pl.InOut[pl.Tensor[[32], pl.INT32]],
             remote: pl.InOut[pld.DistributedTensor[[32], pl.INT32]], n: pl.Scalar[pl.INT32]):
        session = pld.system.make_session(pld.get_comm_ctx(remote))
        pl.write(local, [0], n)
{entry}        for i in pl.range(n):
            while pl.read(local, [0]) > 0:
                if i > 0:
                    pair = pld.tensor.put_async_event(remote, 1, local, session)
                    pld.system.wait_event(pair[1])
                break
        last = pld.tensor.put_async_event(remote, 1, local, session)
        pld.system.wait_event(last[1])
"""
    before = pl.parse_program(source.format(name="Before", entry=""))
    expected = pl.parse_program(
        source.format(name="Expected", entry="        pl.system.cacheinvalid()\n        pl.system.fence()\n")
    )
    _assert_comm_equal(before, expected)


def test_async_put_release_stays_inside_loop_with_a_new_write():
    # A clean entry would only need a fence for the bypass store. The
    # cached write reaching the first iteration still needs a cache clean.
    source = """
@pl.program
class {name}:
    @pl.function(type=pl.FunctionType.AIV)
    def send(self, local: pl.InOut[pl.Tensor[[32], pl.INT32]],
             remote: pl.InOut[pld.DistributedTensor[[32], pl.INT32]], n: pl.Scalar[pl.INT32]):
        session = pld.system.make_session(pld.get_comm_ctx(remote))
        pl.write(local, [0], n)
        for i in pl.range(15):
            pl.write(local, [1], n, cache=pl.CachePolicy.DCACHE_BYPASS)
{inside}            pair = pld.tensor.put_async_event(remote, 1, local, session)
            pld.system.wait_event(pair[1])
"""
    before = pl.parse_program(source.format(name="Before", inside=""))
    expected = pl.parse_program(
        source.format(
            name="Expected", inside="            pl.system.cacheinvalid()\n            pl.system.fence()\n"
        )
    )
    _assert_comm_equal(before, expected)


def test_async_put_loop_reuses_explicit_release():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def send(
            self,
            local: pl.InOut[pl.Tensor[[32], pl.INT32]],
            remote: pl.InOut[pld.DistributedTensor[[32], pl.INT32]],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            pl.write(local, [0], 1)
            for _i in pl.range(15):
                pl.system.cacheinvalid()
                pl.system.fence()
                pair = pld.tensor.put_async_event(remote, 1, local, session)
                pld.system.wait_event(pair[1])

    _assert_comm_equal(Before, Before)


def test_async_put_nested_loop_releases_bypass_store_before_next_put():
    # The inner back edge and its exit both carry a bypass write. The PUT
    # after the inner loop releases it before the outer loop repeats or exits.
    source = """
@pl.program
class {name}:
    @pl.function(type=pl.FunctionType.AIV)
    def send(self, local: pl.InOut[pl.Tensor[[32], pl.INT32]],
             remote: pl.InOut[pld.DistributedTensor[[32], pl.INT32]], n: pl.Scalar[pl.INT32]):
        session = pld.system.make_session(pld.get_comm_ctx(remote))
        for i in pl.range(n):
            for j in pl.range(3):
{inside}                pair = pld.tensor.put_async_event(remote, 1, local, session)
                pld.system.wait_event(pair[1])
                pl.write(local, [0], n, cache=pl.CachePolicy.DCACHE_BYPASS)
{outside}            tail = pld.tensor.put_async_event(remote, 1, local, session)
            pld.system.wait_event(tail[1])
        last = pld.tensor.put_async_event(remote, 1, local, session)
        pld.system.wait_event(last[1])
"""
    before = pl.parse_program(source.format(name="Before", inside="", outside=""))
    expected = pl.parse_program(
        source.format(
            name="Expected",
            inside="                pl.system.fence()\n",
            outside="            pl.system.fence()\n",
        )
    )
    _assert_comm_equal(before, expected)


@pytest.mark.parametrize(
    "bound, conditional, hoist",
    [("1024", False, True), ("0", False, False), ("n", False, True), ("1024", True, True)],
)
def test_get_acquire_before_loop_consumer(bound, conditional, hoist):
    read = "pl.write(out, [i], pl.read(dst, [0]))"
    acquire = "pl.system.cacheinvalid()"
    loop = f"for i in pl.range({bound}):"
    if conditional:
        loop += "\n    if skip == 0:"
    body_indent = " " * (8 if conditional else 4)
    before_loop = f"{loop}\n{indent(read, body_indent)}"
    expected_loop = f"{acquire}\n{before_loop}" if hoist else before_loop
    source = """
@pl.program
class {name}:
    @pl.function(type=pl.FunctionType.AIV)
    def exchange(self, dst: pl.Tensor[[32], pl.INT32], remote: pld.DistributedTensor[[32], pl.INT32],
                 out: pl.Out[pl.Tensor[[1024], pl.INT32]], n: pl.Scalar[pl.INT32], skip: pl.Scalar[pl.INT32]):
        session = pld.system.make_session(pld.get_comm_ctx(remote))
        event = pld.tensor.get_async_event(dst, 1, remote, session)[1]
        pld.system.wait_event(event)
{loop}
"""
    Before = pl.parse_program(source.format(name="Before", loop=indent(before_loop, " " * 8)))
    Expected = pl.parse_program(source.format(name="Expected", loop=indent(expected_loop, " " * 8)))
    with passes.PassContext([], runtime=passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER):
        after = passes.insert_comm_fence()(passes.convert_to_ssa()(Before))
        ir.assert_structural_equal(after, passes.convert_to_ssa()(Expected))
        ir.assert_structural_equal(passes.insert_comm_fence()(after), after)


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
def test_get_acquire_reaches_branch_join_and_loop_back_edge(ascend_backend, default_pass_manager):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def exchange(
            self,
            dst: pl.Tensor[[32], pl.FP32],
            remote: pld.DistributedTensor[[32], pl.FP32],
            out: pl.Out[pl.Tensor[[32], pl.FP32]],
            n: pl.Scalar[pl.INT32],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            for i in pl.range(n):
                pl.write(out, [i], pl.read(dst, [0]))
                if i > 0:
                    event = pld.tensor.get_async_event(dst, 1, remote, session)[1]
                    pld.system.wait_event(event)
            pl.write(out, [0], pl.read(dst, [0]))

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def exchange(
            self,
            dst: pl.Tensor[[32], pl.FP32],
            remote: pld.DistributedTensor[[32], pl.FP32],
            out: pl.Out[pl.Tensor[[32], pl.FP32]],
            n: pl.Scalar[pl.INT32],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            for i in pl.range(n):
                pl.system.cacheinvalid()
                pl.write(out, [i], pl.read(dst, [0]))
                if i > 0:
                    event = pld.tensor.get_async_event(dst, 1, remote, session)[1]
                    pld.system.wait_event(event)
            pl.system.cacheinvalid()
            pl.write(out, [0], pl.read(dst, [0]))

    with passes.PassContext([], runtime=passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER):
        ir.assert_structural_equal(passes.insert_comm_fence()(Before), Expected)
        _assert_pipeline_ir(Before, Expected, default_pass_manager)


def test_get_acquire_before_cached_branch_result():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def exchange(
            self,
            dst: pl.Tensor[[32], pl.INT32],
            remote: pld.DistributedTensor[[32], pl.INT32],
            use_dst: pl.Scalar[pl.BOOL],
        ) -> pl.Scalar[pl.INT32]:
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            event = pld.tensor.get_async_event(dst, 1, remote, session)[1]
            pld.system.wait_event(event)
            if use_dst:
                result = pl.yield_(pl.read(dst, [0]))
            else:
                result = pl.yield_(pl.const(0, pl.INT32))
            return result

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def exchange(
            self,
            dst: pl.Tensor[[32], pl.INT32],
            remote: pld.DistributedTensor[[32], pl.INT32],
            use_dst: pl.Scalar[pl.BOOL],
        ) -> pl.Scalar[pl.INT32]:
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            event = pld.tensor.get_async_event(dst, 1, remote, session)[1]
            pld.system.wait_event(event)
            if use_dst:
                pl.system.cacheinvalid()
                result = pl.yield_(pl.read(dst, [0]))
            else:
                result = pl.yield_(pl.const(0, pl.INT32))
            return result

    # A branch with no statements can still read cached GM when it yields its result.
    with passes.PassContext([], runtime=passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER):
        after = passes.insert_comm_fence()(Before)
        ir.assert_structural_equal(after, Expected)
        ir.assert_structural_equal(passes.insert_comm_fence()(after), after)


def test_cached_while_condition_acquires_on_continue_and_fallthrough():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def poll(
            self,
            src: pld.DistributedTensor[[32], pl.INT32],
            dst: pl.Tensor[[32], pl.INT32],
            skip: pl.Scalar[pl.BOOL],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(src))
            while pl.read(dst, [0]) > 0:
                event = pld.tensor.get_async_event(dst, 1, src, session)[1]
                pld.system.wait_event(event)
                if skip:
                    continue

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def poll(
            self,
            src: pld.DistributedTensor[[32], pl.INT32],
            dst: pl.Tensor[[32], pl.INT32],
            skip: pl.Scalar[pl.BOOL],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(src))
            while pl.read(dst, [0]) > 0:
                event = pld.tensor.get_async_event(dst, 1, src, session)[1]
                pld.system.wait_event(event)
                if skip:
                    pl.system.cacheinvalid()
                    continue
                pl.system.cacheinvalid()

    with passes.PassContext([], runtime=passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER):
        after = passes.insert_comm_fence()(passes.convert_to_ssa()(Before))
        ir.assert_structural_equal(after, passes.convert_to_ssa()(Expected))
        ir.assert_structural_equal(passes.insert_comm_fence()(after), after)


def test_nested_carry_reads_cached_initial_value_only_at_loop_entry():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def poll(
            self, dst: pl.Tensor[[32], pl.INT32], src: pld.DistributedTensor[[32], pl.INT32]
        ) -> pl.Scalar[pl.INT32]:
            session = pld.system.make_session(pld.get_comm_ctx(src))
            first = pld.tensor.get_async_event(dst, 1, src, session)[1]
            pld.system.wait_event(first)
            for (value,) in pl.while_(init_values=(pl.read(dst, [0]),)):
                pl.cond(value > 0)
                for _, (inner,) in pl.range(2, init_values=(value,)):
                    event = pld.tensor.get_async_event(dst, 1, src, session)[1]
                    pld.system.wait_event(event)
                    next_value = pl.yield_(inner - 1)
                result = pl.yield_(next_value)
            return result

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def poll(
            self, dst: pl.Tensor[[32], pl.INT32], src: pld.DistributedTensor[[32], pl.INT32]
        ) -> pl.Scalar[pl.INT32]:
            session = pld.system.make_session(pld.get_comm_ctx(src))
            first = pld.tensor.get_async_event(dst, 1, src, session)[1]
            pld.system.wait_event(first)
            pl.system.cacheinvalid()
            for (value,) in pl.while_(init_values=(pl.read(dst, [0]),)):
                pl.cond(value > 0)
                for _, (inner,) in pl.range(2, init_values=(value,)):
                    event = pld.tensor.get_async_event(dst, 1, src, session)[1]
                    pld.system.wait_event(event)
                    next_value = pl.yield_(inner - 1)
                result = pl.yield_(next_value)
            return result

    with passes.PassContext([], runtime=passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER):
        ir.assert_structural_equal(passes.insert_comm_fence()(Before), Expected)


def _assert_comm_equal(before, expected, *, runtime=passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER):
    with passes.PassContext([], runtime=runtime):
        after = passes.insert_comm_fence()(before)
        ir.assert_structural_equal(after, expected)
        ir.assert_structural_equal(passes.insert_comm_fence()(after), after)


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
def test_entry_reuses_whole_gm_acquire_after_preamble(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def cast_preamble(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _source_row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def cast_preamble_tagged(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _source_row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            pl.system.cacheinvalid(comm_acquire=True)
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def arange_preamble(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _worker = pl.tile.get_block_idx()
            _lanes = pl.tile.arange(0, [1, 64], dtype=pl.INT32)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def arange_preamble_tagged(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _worker = pl.tile.get_block_idx()
            _lanes = pl.tile.arange(0, [1, 64], dtype=pl.INT32)
            pl.system.cacheinvalid(comm_acquire=True)
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def dim_preamble(self, data: pl.Tensor[[1, 64], pl.INT32]):
            size = pl.tensor.dim(data, 1)
            _row = pl.cast(size + 1, pl.INT32)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def dim_preamble_tagged(self, data: pl.Tensor[[1, 64], pl.INT32]):
            size = pl.tensor.dim(data, 1)
            _row = pl.cast(size + 1, pl.INT32)
            pl.system.cacheinvalid(comm_acquire=True)
            _value = pl.read(data, [0, 0])

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def cast_preamble(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _source_row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def cast_preamble_tagged(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _source_row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def arange_preamble(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _worker = pl.tile.get_block_idx()
            _lanes = pl.tile.arange(0, [1, 64], dtype=pl.INT32)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def arange_preamble_tagged(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _worker = pl.tile.get_block_idx()
            _lanes = pl.tile.arange(0, [1, 64], dtype=pl.INT32)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def dim_preamble(self, data: pl.Tensor[[1, 64], pl.INT32]):
            size = pl.tensor.dim(data, 1)
            _row = pl.cast(size + 1, pl.INT32)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def dim_preamble_tagged(self, data: pl.Tensor[[1, 64], pl.INT32]):
            size = pl.tensor.dim(data, 1)
            _row = pl.cast(size + 1, pl.INT32)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

    _assert_comm_equal(Before, Expected, runtime=passes.RuntimeKind.HOST_BUILD_GRAPH)


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
def test_entry_defers_until_cached_payload_access(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def after_tile_load(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            _tile = pl.load(data, [0, 0], [1, 64])
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_tile_store(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            tile = pl.tile.arange(0, [1, 64], dtype=pl.INT32)
            pl.store(tile, [0, 0], data)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_scalar_read(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            _first = pl.read(data, [0, 0])
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_scalar_write(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            pl.write(data, [0, 1], n)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_nested_scalar_read(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            _idx = pl.cast(pl.read(data, [0, 0]) + 1, pl.INT32)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_fence(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            pl.system.fence()
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_barrier(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            pl.system.barrier(pipe=pl.PipeType.ALL)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_region_cacheinvalid(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            pl.system.cacheinvalid(data, [1, 64], [0, 0])
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_syncall(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_if(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            if n > 0:
                pl.system.cacheinvalid()
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_for(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            for _i in pl.range(n):
                pl.system.cacheinvalid()
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_split_aiv(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            for _lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                pl.system.cacheinvalid()
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_get_comm_ctx(
            self, data: pl.Tensor[[1, 64], pl.INT32], remote: pld.DistributedTensor[[1, 64], pl.INT32]
        ):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            _ctx = pld.get_comm_ctx(remote)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_wait(
            self, data: pl.Tensor[[1, 64], pl.INT32], remote: pld.DistributedTensor[[1, 64], pl.INT32]
        ):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            pld.system.wait(signal=remote, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Ge)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def after_tile_load(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            _tile = pl.load(data, [0, 0], [1, 64])
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_tile_store(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            tile = pl.tile.arange(0, [1, 64], dtype=pl.INT32)
            pl.store(tile, [0, 0], data)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_scalar_read(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            pl.system.cacheinvalid()
            _first = pl.read(data, [0, 0])
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_scalar_write(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            pl.system.cacheinvalid()
            pl.write(data, [0, 1], n)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_nested_scalar_read(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            pl.system.cacheinvalid()
            _idx = pl.cast(pl.read(data, [0, 0]) + 1, pl.INT32)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_fence(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            pl.system.fence()
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_barrier(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            pl.system.barrier(pipe=pl.PipeType.ALL)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_region_cacheinvalid(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            pl.system.cacheinvalid(data, [1, 64], [0, 0])
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_syncall(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_if(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            if n > 0:
                pl.system.cacheinvalid()
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_for(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            for _i in pl.range(n):
                pl.system.cacheinvalid()
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_split_aiv(self, data: pl.Tensor[[1, 64], pl.INT32]):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            for _lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                pl.system.cacheinvalid()
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_get_comm_ctx(
            self, data: pl.Tensor[[1, 64], pl.INT32], remote: pld.DistributedTensor[[1, 64], pl.INT32]
        ):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            _ctx = pld.get_comm_ctx(remote)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def after_wait(
            self, data: pl.Tensor[[1, 64], pl.INT32], remote: pld.DistributedTensor[[1, 64], pl.INT32]
        ):
            _row = pl.cast(pl.tile.get_block_idx(), pl.INT32)
            pld.system.wait(signal=remote, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Ge)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

    _assert_comm_equal(Before, Expected, runtime=passes.RuntimeKind.HOST_BUILD_GRAPH)


def test_syncall_scalar_publication_and_partial_write_acquire():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def hard_aiv(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            if n == 0:
                pl.write(data, [0, 1], n)
            pl.system.syncall(mode=pl.SyncAllMode.HARD, core_type=pl.KernelType.AIV)
            _tile = pl.load(data, [0, 0], [1, 64])
            pl.write(data, [0, 1], n)
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIC)
        def hard_aic(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            if n == 0:
                pl.write(data, [0, 1], n)
            pl.system.syncall(mode=pl.SyncAllMode.HARD, core_type=pl.KernelType.AIC)
            _tile = pl.load(data, [0, 0], [1, 64])
            pl.write(data, [0, 1], n)
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.InCore)
        def hard_mix(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            if n == 0:
                pl.write(data, [0, 1], n)
            pl.system.syncall(mode=pl.SyncAllMode.HARD, core_type=pl.KernelType.MIX)
            _tile = pl.load(data, [0, 0], [1, 64])
            pl.write(data, [0, 1], n)
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def soft_aiv(
            self, data: pl.Tensor[[1, 64], pl.INT32], ws: pl.Tensor[[16], pl.INT32], n: pl.Scalar[pl.INT32]
        ):
            if n == 0:
                pl.write(data, [0, 1], n)
            pl.system.syncall(
                mode=pl.SyncAllMode.SOFT, core_type=pl.KernelType.AIV, gm_workspace=ws, used_cores=4
            )
            _tile = pl.load(data, [0, 0], [1, 64])
            pl.write(data, [0, 1], n)
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIC)
        def soft_aic(
            self, data: pl.Tensor[[1, 64], pl.INT32], ws: pl.Tensor[[16], pl.INT32], n: pl.Scalar[pl.INT32]
        ):
            if n == 0:
                pl.write(data, [0, 1], n)
            pl.system.syncall(
                mode=pl.SyncAllMode.SOFT, core_type=pl.KernelType.AIC, gm_workspace=ws, used_cores=4
            )
            _tile = pl.load(data, [0, 0], [1, 64])
            pl.write(data, [0, 1], n)
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.InCore)
        def soft_mix(
            self, data: pl.Tensor[[1, 64], pl.INT32], ws: pl.Tensor[[16], pl.INT32], n: pl.Scalar[pl.INT32]
        ):
            if n == 0:
                pl.write(data, [0, 1], n)
            pl.system.syncall(
                mode=pl.SyncAllMode.SOFT, core_type=pl.KernelType.MIX, gm_workspace=ws, used_cores=4
            )
            _tile = pl.load(data, [0, 0], [1, 64])
            pl.write(data, [0, 1], n)
            _value = pl.read(data, [0, 0])

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def hard_aiv(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            if n == 0:
                pl.write(data, [0, 1], n)
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(mode=pl.SyncAllMode.HARD, core_type=pl.KernelType.AIV)
            _tile = pl.load(data, [0, 0], [1, 64])
            pl.system.cacheinvalid()
            pl.write(data, [0, 1], n)
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIC)
        def hard_aic(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            if n == 0:
                pl.write(data, [0, 1], n)
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(mode=pl.SyncAllMode.HARD, core_type=pl.KernelType.AIC)
            _tile = pl.load(data, [0, 0], [1, 64])
            pl.system.cacheinvalid()
            pl.write(data, [0, 1], n)
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.InCore)
        def hard_mix(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            if n == 0:
                pl.write(data, [0, 1], n)
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(mode=pl.SyncAllMode.HARD, core_type=pl.KernelType.MIX)
            _tile = pl.load(data, [0, 0], [1, 64])
            pl.system.cacheinvalid()
            pl.write(data, [0, 1], n)
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def soft_aiv(
            self, data: pl.Tensor[[1, 64], pl.INT32], ws: pl.Tensor[[16], pl.INT32], n: pl.Scalar[pl.INT32]
        ):
            if n == 0:
                pl.write(data, [0, 1], n)
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(
                mode=pl.SyncAllMode.SOFT, core_type=pl.KernelType.AIV, gm_workspace=ws, used_cores=4
            )
            _tile = pl.load(data, [0, 0], [1, 64])
            pl.system.cacheinvalid()
            pl.write(data, [0, 1], n)
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIC)
        def soft_aic(
            self, data: pl.Tensor[[1, 64], pl.INT32], ws: pl.Tensor[[16], pl.INT32], n: pl.Scalar[pl.INT32]
        ):
            if n == 0:
                pl.write(data, [0, 1], n)
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(
                mode=pl.SyncAllMode.SOFT, core_type=pl.KernelType.AIC, gm_workspace=ws, used_cores=4
            )
            _tile = pl.load(data, [0, 0], [1, 64])
            pl.system.cacheinvalid()
            pl.write(data, [0, 1], n)
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.InCore)
        def soft_mix(
            self, data: pl.Tensor[[1, 64], pl.INT32], ws: pl.Tensor[[16], pl.INT32], n: pl.Scalar[pl.INT32]
        ):
            if n == 0:
                pl.write(data, [0, 1], n)
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(
                mode=pl.SyncAllMode.SOFT, core_type=pl.KernelType.MIX, gm_workspace=ws, used_cores=4
            )
            _tile = pl.load(data, [0, 0], [1, 64])
            pl.system.cacheinvalid()
            pl.write(data, [0, 1], n)
            _value = pl.read(data, [0, 0])

    _assert_comm_equal(Before, Expected)


@pytest.mark.parametrize(
    "ascend_backend", [backend.BackendType.Ascend910, backend.BackendType.Ascend950], indirect=True
)
def test_syncall_tile_store_uses_one_fence(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def unplaced(self, data: pl.Tensor[[1, 64], pl.INT32]):
            tile = pl.tile.create([1, 64], dtype=pl.INT32)
            pl.store(tile, [0, 0], data)
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIV)
        def unplaced_manual(self, data: pl.Tensor[[1, 64], pl.INT32]):
            tile = pl.tile.create([1, 64], dtype=pl.INT32)
            pl.store(tile, [0, 0], data)
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIV)
        def vec_store(self, data: pl.Tensor[[1, 64], pl.INT32]):
            tile = pl.tile.create([1, 64], dtype=pl.INT32, target_memory=pl.MemorySpace.Vec)
            pl.store(tile, [0, 0], data)
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIV)
        def vec_store_manual(self, data: pl.Tensor[[1, 64], pl.INT32]):
            tile = pl.tile.create([1, 64], dtype=pl.INT32, target_memory=pl.MemorySpace.Vec)
            pl.store(tile, [0, 0], data)
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIC)
        def acc_store(self, data: pl.Tensor[[1, 64], pl.INT32]):
            tile = pl.tile.create([1, 64], dtype=pl.INT32, target_memory=pl.MemorySpace.Acc)
            pl.store(tile, [0, 0], data)
            pl.system.syncall(core_type=pl.KernelType.AIC)
            pl.system.syncall(core_type=pl.KernelType.AIC)

        @pl.function(type=pl.FunctionType.AIC)
        def acc_store_manual(self, data: pl.Tensor[[1, 64], pl.INT32]):
            tile = pl.tile.create([1, 64], dtype=pl.INT32, target_memory=pl.MemorySpace.Acc)
            pl.store(tile, [0, 0], data)
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIC)
            pl.system.syncall(core_type=pl.KernelType.AIC)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def unplaced(self, data: pl.Tensor[[1, 64], pl.INT32]):
            tile = pl.tile.create([1, 64], dtype=pl.INT32)
            pl.store(tile, [0, 0], data)
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIV)
        def unplaced_manual(self, data: pl.Tensor[[1, 64], pl.INT32]):
            tile = pl.tile.create([1, 64], dtype=pl.INT32)
            pl.store(tile, [0, 0], data)
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIV)
        def vec_store(self, data: pl.Tensor[[1, 64], pl.INT32]):
            tile = pl.tile.create([1, 64], dtype=pl.INT32, target_memory=pl.MemorySpace.Vec)
            pl.store(tile, [0, 0], data)
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIV)
        def vec_store_manual(self, data: pl.Tensor[[1, 64], pl.INT32]):
            tile = pl.tile.create([1, 64], dtype=pl.INT32, target_memory=pl.MemorySpace.Vec)
            pl.store(tile, [0, 0], data)
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIC)
        def acc_store(self, data: pl.Tensor[[1, 64], pl.INT32]):
            tile = pl.tile.create([1, 64], dtype=pl.INT32, target_memory=pl.MemorySpace.Acc)
            pl.store(tile, [0, 0], data)
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIC)
            pl.system.syncall(core_type=pl.KernelType.AIC)

        @pl.function(type=pl.FunctionType.AIC)
        def acc_store_manual(self, data: pl.Tensor[[1, 64], pl.INT32]):
            tile = pl.tile.create([1, 64], dtype=pl.INT32, target_memory=pl.MemorySpace.Acc)
            pl.store(tile, [0, 0], data)
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIC)
            pl.system.syncall(core_type=pl.KernelType.AIC)

    _assert_comm_equal(Before, Expected)


def test_syncall_reuses_manual_markers():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def clean_and_fence(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            pl.write(data, [0, 1], n)
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def clean_only(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            pl.write(data, [0, 1], n)
            pl.system.cacheinvalid()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def clean_then_load(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            pl.write(data, [0, 1], n)
            pl.system.cacheinvalid()
            _tile = pl.load(data, [0, 0], [1, 64])
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def fence_only(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            pl.write(data, [0, 1], n)
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def comm_acquire_tagged(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            pl.write(data, [0, 1], n)
            pl.system.cacheinvalid(comm_acquire=True)
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def region_clean_and_fence(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            pl.write(data, [0, 1], n)
            pl.system.cacheinvalid(data, [1, 64], [0, 0])
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def clean_and_fence(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            pl.write(data, [0, 1], n)
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def clean_only(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            pl.write(data, [0, 1], n)
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def clean_then_load(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            pl.write(data, [0, 1], n)
            pl.system.cacheinvalid()
            _tile = pl.load(data, [0, 0], [1, 64])
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def fence_only(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            pl.write(data, [0, 1], n)
            pl.system.fence()
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def comm_acquire_tagged(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            pl.write(data, [0, 1], n)
            pl.system.cacheinvalid(comm_acquire=True)
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def region_clean_and_fence(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            pl.write(data, [0, 1], n)
            pl.system.cacheinvalid(data, [1, 64], [0, 0])
            pl.system.fence()
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

    _assert_comm_equal(Before, Expected)


def test_syncall_reuses_comm_acquire_marker():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def upgrades_pending_acquire(self, data: pl.Tensor[[1, 64], pl.INT32]):
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid(comm_acquire=True)
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def keeps_tag_without_pending_acquire(self, data: pl.Tensor[[1, 64], pl.INT32]):
            pl.system.cacheinvalid(comm_acquire=True)
            pl.system.syncall(core_type=pl.KernelType.AIV)
            _value = pl.read(data, [0, 0])

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def upgrades_pending_acquire(self, data: pl.Tensor[[1, 64], pl.INT32]):
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def keeps_tag_without_pending_acquire(self, data: pl.Tensor[[1, 64], pl.INT32]):
            pl.system.cacheinvalid(comm_acquire=True)
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

    _assert_comm_equal(Before, Expected)


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
def test_soft_syncall_mte_loop_has_no_cache_maintenance(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def read_only_loop(
            self, data: pl.Tensor[[1, 64], pl.INT32], ws: pl.Tensor[[16], pl.INT32], n: pl.Scalar[pl.INT32]
        ):
            for _i in pl.range(n):
                pl.system.syncall(mode=pl.SyncAllMode.SOFT, gm_workspace=ws, used_cores=n)
                _tile = pl.load(data, [0, 0], [1, 64])

        @pl.function(type=pl.FunctionType.AIV)
        def store_loop(
            self, data: pl.Tensor[[1, 64], pl.INT32], ws: pl.Tensor[[16], pl.INT32], n: pl.Scalar[pl.INT32]
        ):
            for _i in pl.range(n):
                pl.system.syncall(mode=pl.SyncAllMode.SOFT, gm_workspace=ws, used_cores=n)
                tile = pl.load(data, [0, 0], [1, 64])
                pl.store(tile, [0, 0], data)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def read_only_loop(
            self, data: pl.Tensor[[1, 64], pl.INT32], ws: pl.Tensor[[16], pl.INT32], n: pl.Scalar[pl.INT32]
        ):
            for _i in pl.range(n):
                pl.system.syncall(mode=pl.SyncAllMode.SOFT, gm_workspace=ws, used_cores=n)
                _tile = pl.load(data, [0, 0], [1, 64])

        @pl.function(type=pl.FunctionType.AIV)
        def store_loop(
            self, data: pl.Tensor[[1, 64], pl.INT32], ws: pl.Tensor[[16], pl.INT32], n: pl.Scalar[pl.INT32]
        ):
            for _i in pl.range(n):
                pl.system.fence()
                pl.system.syncall(mode=pl.SyncAllMode.SOFT, gm_workspace=ws, used_cores=n)
                tile = pl.load(data, [0, 0], [1, 64])
                pl.store(tile, [0, 0], data)

    _assert_comm_equal(Before, Expected, runtime=passes.RuntimeKind.HOST_BUILD_GRAPH)


def test_syncall_joins_distinct_write_channels():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            tile = pl.load(data, [0, 0], [1, 64])
            if n > 0:
                pl.store(tile, [0, 0], data)
            else:
                pl.write(data, [0, 1], n)
            pl.system.syncall(core_type=pl.KernelType.AIV)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def main(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            tile = pl.load(data, [0, 0], [1, 64])
            if n > 0:
                pl.store(tile, [0, 0], data)
            else:
                pl.write(data, [0, 1], n)
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)

    _assert_comm_equal(Before, Expected)


def test_syncall_hoists_release_for_incoming_write():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def sync(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            pl.write(data, [0, 1], n)
            for _i in pl.range(n):
                pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.syncall(core_type=pl.KernelType.AIV)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def sync(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            pl.write(data, [0, 1], n)
            pl.system.cacheinvalid()
            pl.system.fence()
            for _i in pl.range(n):
                pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.syncall(core_type=pl.KernelType.AIV)

    _assert_comm_equal(Before, Expected)


def test_syncall_publish_on_loop_edges():
    # A continue can reach either barrier. A break reaches only the outer
    # barrier, and a return reaches neither.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def on_break(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            for _i in pl.range(n):
                pl.system.syncall(core_type=pl.KernelType.AIV)
                if n > 1:
                    pl.write(data, [0, 1], n)
                    break
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIV)
        def on_continue(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            for _i in pl.range(n):
                pl.system.syncall(core_type=pl.KernelType.AIV)
                if n > 1:
                    pl.write(data, [0, 1], n)
                    continue
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIV)
        def on_return(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            for _i in pl.range(n):
                pl.system.syncall(core_type=pl.KernelType.AIV)
                if n > 1:
                    pl.write(data, [0, 1], n)
                    return
            pl.system.syncall(core_type=pl.KernelType.AIV)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def on_break(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            for _i in pl.range(n):
                pl.system.syncall(core_type=pl.KernelType.AIV)
                if n > 1:
                    pl.system.cacheinvalid()
                    pl.write(data, [0, 1], n)
                    break
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIV)
        def on_continue(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            for _i in pl.range(n):
                pl.system.cacheinvalid()
                pl.system.fence()
                pl.system.syncall(core_type=pl.KernelType.AIV)
                if n > 1:
                    pl.system.cacheinvalid()
                    pl.write(data, [0, 1], n)
                    continue
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIV)
        def on_return(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            for _i in pl.range(n):
                pl.system.syncall(core_type=pl.KernelType.AIV)
                if n > 1:
                    pl.system.cacheinvalid()
                    pl.write(data, [0, 1], n)
                    return
            pl.system.syncall(core_type=pl.KernelType.AIV)

    _assert_comm_equal(Before, Expected)


def test_syncall_zero_trip_loop_and_large_span_trip_count():
    max_i64 = (1 << 63) - 1

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def zero_trip_no_leak(self, data: pl.Tensor[[1, 64], pl.INT32]):
            for _i in pl.range(0):
                pl.system.syncall(core_type=pl.KernelType.AIV)
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def large_span_two_trips(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            for _i in pl.range(-max_i64, max_i64, max_i64):
                pl.write(data, [0, 1], n)
                pl.system.syncall(core_type=pl.KernelType.AIV)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def zero_trip_no_leak(self, data: pl.Tensor[[1, 64], pl.INT32]):
            for _i in pl.range(0):
                pl.system.syncall(core_type=pl.KernelType.AIV)
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def large_span_two_trips(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            for _i in pl.range(-max_i64, max_i64, max_i64):
                pl.system.cacheinvalid()
                pl.write(data, [0, 1], n)
                pl.system.cacheinvalid()
                pl.system.fence()
                pl.system.syncall(core_type=pl.KernelType.AIV)

    _assert_comm_equal(Before, Expected)


def test_syncall_while_acquires_before_condition_on_both_back_edges():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            while pl.read(data, [0, 0]) > 0:
                pl.system.syncall(core_type=pl.KernelType.AIV)
                if n > 0:
                    continue

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def main(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            while pl.read(data, [0, 0]) > 0:
                pl.system.syncall(core_type=pl.KernelType.AIV)
                if n > 0:
                    pl.system.cacheinvalid()
                    continue
                pl.system.cacheinvalid()

    _assert_comm_equal(Before, Expected)


def test_syncall_acquire_hoists_before_read_loop():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def positive_trip_hoists(self, data: pl.Tensor[[1, 64], pl.INT32]):
            pl.system.syncall(core_type=pl.KernelType.AIV)
            for _i in pl.range(4):
                _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def dynamic_trip_hoists(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            pl.system.syncall(core_type=pl.KernelType.AIV)
            for _i in pl.range(n):
                _value = pl.read(data, [0, 0])

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def positive_trip_hoists(self, data: pl.Tensor[[1, 64], pl.INT32]):
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            for _i in pl.range(4):
                _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def dynamic_trip_hoists(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            for _i in pl.range(n):
                _value = pl.read(data, [0, 0])

    _assert_comm_equal(Before, Expected)


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    "loop",
    [
        "for i in pl.range(n):\n    for j in pl.range(n):\n        _v = pl.read(data, [i, j])",
        "while n > 0:\n    _v = pl.read(data, [0, 0])",
    ],
)
def test_hbg_wait_and_syncall_share_one_acquire_after_dma_before_loop(ascend_backend, loop):
    source = """
@pl.program
class {name}:
    @pl.function(type=pl.FunctionType.AIV)
    def consume(self, signal: pld.DistributedTensor[[1, 1], pl.INT32],
                window: pld.DistributedTensor[[8, 64], pl.BF16],
                data: pl.Tensor[[8, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
        pld.system.wait(signal, [0, 0], expected=1, cmp=pld.WaitCmp.Ge)
        pl.system.syncall(core_type=pl.KernelType.AIV)
        _tile = pld.tile.remote_load(window, 1, [0, 0], [1, 64])
{acquire}
{loop}
        _next = pl.read(data, [0, 0])
"""
    before = pl.parse_program(source.format(name="Before", loop=indent(loop, " " * 8), acquire=""))
    expected = pl.parse_program(
        source.format(name="Expected", loop=indent(loop, " " * 8), acquire="        pl.system.cacheinvalid()")
    )
    _assert_comm_equal(before, expected, runtime=passes.RuntimeKind.HOST_BUILD_GRAPH)


def test_signal_wait_inside_loop_refreshes_acquire_each_iteration():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def consume(self, signal: pld.DistributedTensor[[1, 8], pl.INT32], data: pl.Tensor[[8], pl.INT32]):
            for i in pl.range(8):
                pld.system.wait(signal, [0, i], expected=1, cmp=pld.WaitCmp.Ge)
                _tile = pl.load(data, [0], [8])
                _v = pl.read(data, [i])

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def consume(self, signal: pld.DistributedTensor[[1, 8], pl.INT32], data: pl.Tensor[[8], pl.INT32]):
            for i in pl.range(8):
                pld.system.wait(signal, [0, i], expected=1, cmp=pld.WaitCmp.Ge)
                _tile = pl.load(data, [0], [8])
                pl.system.cacheinvalid()
                _v = pl.read(data, [i])

    _assert_comm_equal(Before, Expected)


def test_syncall_acquire_reuses_manual_invalidate_inside_positive_trip_loop():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(self, data: pl.Tensor[[1, 64], pl.INT32]):
            pl.system.syncall(core_type=pl.KernelType.AIV)
            for _i in pl.range(4):
                pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

    _assert_comm_equal(Before, Before)


def test_syncall_reads_soft_participant_count_before_starting_next_acquire():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(self, data: pl.Tensor[[1, 64], pl.INT32], ws: pl.Tensor[[16], pl.INT32]):
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.syncall(mode=pl.SyncAllMode.SOFT, gm_workspace=ws, used_cores=pl.read(data, [0, 0]))
            _value = pl.read(data, [0, 0])

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def main(self, data: pl.Tensor[[1, 64], pl.INT32], ws: pl.Tensor[[16], pl.INT32]):
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            pl.system.syncall(mode=pl.SyncAllMode.SOFT, gm_workspace=ws, used_cores=pl.read(data, [0, 0]))
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

    _assert_comm_equal(Before, Expected)


def test_syncall_acquire_before_branch_yield():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            pl.system.syncall(core_type=pl.KernelType.AIV)
            if n > 0:
                _value = pl.yield_(pl.read(data, [0, 0]))
            else:
                _value = pl.yield_(n)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def main(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            pl.system.syncall(core_type=pl.KernelType.AIV)
            if n > 0:
                pl.system.cacheinvalid()
                _value = pl.yield_(pl.read(data, [0, 0]))
            else:
                _value = pl.yield_(n)

    _assert_comm_equal(Before, Expected)


def test_syncall_publishes_distributed_dma_once():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def remote_store(
            self, data: pl.Tensor[[1, 64], pl.INT32], remote: pld.DistributedTensor[[1, 64], pl.INT32]
        ):
            tile = pl.load(data, [0, 0], [1, 64])
            pld.tile.remote_store(tile, target=remote, peer=1, offsets=[0, 0])
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIV)
        def tile_put(
            self, data: pl.Tensor[[1, 64], pl.INT32], remote: pld.DistributedTensor[[1, 64], pl.INT32]
        ):
            tile = pl.load(data, [0, 0], [1, 64])
            pld.tile.put(remote, 1, data, tile)
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIV)
        def tensor_put(
            self, data: pl.Tensor[[1, 64], pl.INT32], remote: pld.DistributedTensor[[1, 64], pl.INT32]
        ):
            _tile = pl.load(data, [0, 0], [1, 64])
            pld.tensor.put(remote, 1, data)
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIV)
        def tile_get(
            self, data: pl.Tensor[[1, 64], pl.INT32], remote: pld.DistributedTensor[[1, 64], pl.INT32]
        ):
            tile = pl.load(data, [0, 0], [1, 64])
            pld.tile.get(data, 1, remote, tile)
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIV)
        def tensor_get(
            self, data: pl.Tensor[[1, 64], pl.INT32], remote: pld.DistributedTensor[[1, 64], pl.INT32]
        ):
            _tile = pl.load(data, [0, 0], [1, 64])
            pld.tensor.get(data, 1, remote)
            pl.system.syncall(core_type=pl.KernelType.AIV)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def remote_store(
            self, data: pl.Tensor[[1, 64], pl.INT32], remote: pld.DistributedTensor[[1, 64], pl.INT32]
        ):
            tile = pl.load(data, [0, 0], [1, 64])
            pld.tile.remote_store(tile, target=remote, peer=1, offsets=[0, 0])
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIV)
        def tile_put(
            self, data: pl.Tensor[[1, 64], pl.INT32], remote: pld.DistributedTensor[[1, 64], pl.INT32]
        ):
            tile = pl.load(data, [0, 0], [1, 64])
            pld.tile.put(remote, 1, data, tile)
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIV)
        def tensor_put(
            self, data: pl.Tensor[[1, 64], pl.INT32], remote: pld.DistributedTensor[[1, 64], pl.INT32]
        ):
            _tile = pl.load(data, [0, 0], [1, 64])
            pld.tensor.put(remote, 1, data)
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIV)
        def tile_get(
            self, data: pl.Tensor[[1, 64], pl.INT32], remote: pld.DistributedTensor[[1, 64], pl.INT32]
        ):
            tile = pl.load(data, [0, 0], [1, 64])
            pld.tile.get(data, 1, remote, tile)
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIV)
        def tensor_get(
            self, data: pl.Tensor[[1, 64], pl.INT32], remote: pld.DistributedTensor[[1, 64], pl.INT32]
        ):
            _tile = pl.load(data, [0, 0], [1, 64])
            pld.tensor.get(data, 1, remote)
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)

    _assert_comm_equal(Before, Expected)


def test_syncall_ignores_async_get_and_put_submissions():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(self, local: pl.Tensor[[32], pl.FP32], remote: pld.DistributedTensor[[32], pl.FP32]):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            ev_get = pld.tensor.get_async_event(local, 1, remote, session)[1]
            ev_put = pld.tensor.put_async_event(remote, 1, local, session)[1]
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pld.system.wait_event(ev_get, session)
            pld.system.wait_event(ev_put, session)

    _assert_comm_equal(Before, Before)


@pytest.mark.parametrize(
    "ascend_backend,gm_pipe",
    [(backend.BackendType.Ascend910, True), (backend.BackendType.Ascend950, False)],
    indirect=["ascend_backend"],
)
def test_syncall_publishes_gm_backed_pipe_push(ascend_backend, gm_pipe):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def push_to_aic(self):
            tile = pl.tile.create([16, 16], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            pl.tile.tpush_to_aic(tile, split=0)
            pl.system.syncall(core_type=pl.KernelType.MIX)

        @pl.function(type=pl.FunctionType.AIC)
        def push_to_aiv(self):
            tile = pl.tile.create([16, 16], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            pl.tile.tpush_to_aiv(tile, split=0)
            pl.system.syncall(core_type=pl.KernelType.MIX)

    @pl.program
    class ExpectedWithFence:
        @pl.function(type=pl.FunctionType.AIV)
        def push_to_aic(self):
            tile = pl.tile.create([16, 16], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            pl.tile.tpush_to_aic(tile, split=0)
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.MIX)

        @pl.function(type=pl.FunctionType.AIC)
        def push_to_aiv(self):
            tile = pl.tile.create([16, 16], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            pl.tile.tpush_to_aiv(tile, split=0)
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.MIX)

    _assert_comm_equal(Before, ExpectedWithFence if gm_pipe else Before)


def test_syncall_skippable_scope_preserves_pending_write():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            pl.write(data, [0, 1], n)
            for _lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                pl.system.cacheinvalid()
                pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def main(self, data: pl.Tensor[[1, 64], pl.INT32], n: pl.Scalar[pl.INT32]):
            pl.write(data, [0, 1], n)
            for _lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                pl.system.cacheinvalid()
                pl.system.fence()
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)

    _assert_comm_equal(Before, Expected)


def test_syncall_reuses_tagged_acquire_inside_skippable_scope():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(self, data: pl.Tensor[[1, 64], pl.INT32]):
            pl.system.syncall(core_type=pl.KernelType.AIV)
            for _lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                pl.system.cacheinvalid(comm_acquire=True)
                _value = pl.read(data, [0, 0])
            _next = pl.read(data, [0, 1])

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def main(self, data: pl.Tensor[[1, 64], pl.INT32]):
            pl.system.syncall(core_type=pl.KernelType.AIV)
            for _lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                pl.system.cacheinvalid()
                _value = pl.read(data, [0, 0])
            pl.system.cacheinvalid()
            _next = pl.read(data, [0, 1])

    _assert_comm_equal(Before, Expected)


def test_syncall_reg_scope_with_only_ub_writes():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(self):
            pl.system.syncall(core_type=pl.KernelType.AIV)
            tile = pl.tile.create([64], dtype=pl.INT32, target_memory=pl.Mem.Vec)
            with pl.reg_scope():
                vec = pl.reg.load(tile, lanes=64)
                _out = pl.reg.store(tile, value=vec)
            pl.system.syncall(core_type=pl.KernelType.AIV)

    _assert_comm_equal(Before, Before)


def test_syncall_evaluates_writing_operand_before_release():
    # The caller cannot rely on count being read-only. Its call must execute
    # before the clean and fence, even when the pass runs before FlattenCallExpr.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def count(self, ws: pl.Tensor[[16], pl.INT32]) -> pl.Scalar[pl.INT32]:
            return pl.read(ws, [0])

        @pl.function(type=pl.FunctionType.AIV)
        def main(self, ws: pl.Tensor[[16], pl.INT32]):
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.syncall(mode=pl.SyncAllMode.SOFT, gm_workspace=ws, used_cores=self.count(ws))

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def count(self, ws: pl.Tensor[[16], pl.INT32]) -> pl.Scalar[pl.INT32]:
            return pl.read(ws, [0])

        @pl.function(type=pl.FunctionType.AIV)
        def main(self, ws: pl.Tensor[[16], pl.INT32]):
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            used = self.count(ws)
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(mode=pl.SyncAllMode.SOFT, gm_workspace=ws, used_cores=used)

    _assert_comm_equal(Before, Expected)


def test_syncall_simt_launch_checks_writable_storage_and_cached_loads():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.SIMT)
        def update_tile(self, dst: pl.InOut[pl.Tile[[8, 8], pl.FP32, pl.Mem.Vec]]):
            pl.simt.store(dst, (0, 0), pl.const(9.0, pl.FP32))

        @pl.function(type=pl.FunctionType.AIV)
        def launch_tile(self, dst: pl.Tile[[8, 8], pl.FP32, pl.Mem.Vec]):
            _updated = pl.simt.launch(self.update_tile, dst, block_dims=(64, 1, 1), result_param_indices=(0,))
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.SIMT)
        def update_gm(self, dst: pl.InOut[pl.Tensor[[8, 8], pl.FP32]]):
            pl.simt.store(dst, (0, 0), pl.const(9.0, pl.FP32))

        @pl.function(type=pl.FunctionType.AIV)
        def launch_gm(self, dst: pl.Tensor[[8, 8], pl.FP32]):
            _updated = pl.simt.launch(self.update_gm, dst, block_dims=(64, 1, 1), result_param_indices=(0,))
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.SIMT)
        def read_gm_cached(
            self, src: pl.Tensor[[8, 8], pl.FP32], dst: pl.InOut[pl.Tile[[8, 8], pl.FP32, pl.Mem.Vec]]
        ):
            val = pl.simt.load(src, (0, 0), l1cache="cache")
            pl.simt.store(dst, (0, 0), val)

        @pl.function(type=pl.FunctionType.AIV)
        def launch_cached_after_syncall(
            self, src: pl.Tensor[[8, 8], pl.FP32], dst: pl.Tile[[8, 8], pl.FP32, pl.Mem.Vec]
        ):
            pl.system.syncall(core_type=pl.KernelType.AIV)
            _updated = pl.simt.launch(
                self.read_gm_cached, src, dst, block_dims=(64, 1, 1), result_param_indices=(1,)
            )

        @pl.function(type=pl.FunctionType.SIMT)
        def read_gm_uncached(
            self, src: pl.Tensor[[8, 8], pl.FP32], dst: pl.InOut[pl.Tile[[8, 8], pl.FP32, pl.Mem.Vec]]
        ):
            val = pl.simt.load(src, (0, 0), l1cache="uncache")
            pl.simt.store(dst, (0, 0), val)

        @pl.function(type=pl.FunctionType.AIV)
        def launch_uncached_after_syncall(
            self, src: pl.Tensor[[8, 8], pl.FP32], dst: pl.Tile[[8, 8], pl.FP32, pl.Mem.Vec]
        ):
            pl.system.syncall(core_type=pl.KernelType.AIV)
            _updated = pl.simt.launch(
                self.read_gm_uncached, src, dst, block_dims=(64, 1, 1), result_param_indices=(1,)
            )

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.SIMT)
        def update_tile(self, dst: pl.InOut[pl.Tile[[8, 8], pl.FP32, pl.Mem.Vec]]):
            pl.simt.store(dst, (0, 0), pl.const(9.0, pl.FP32))

        @pl.function(type=pl.FunctionType.AIV)
        def launch_tile(self, dst: pl.Tile[[8, 8], pl.FP32, pl.Mem.Vec]):
            _updated = pl.simt.launch(self.update_tile, dst, block_dims=(64, 1, 1), result_param_indices=(0,))
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.SIMT)
        def update_gm(self, dst: pl.InOut[pl.Tensor[[8, 8], pl.FP32]]):
            pl.simt.store(dst, (0, 0), pl.const(9.0, pl.FP32))

        @pl.function(type=pl.FunctionType.AIV)
        def launch_gm(self, dst: pl.Tensor[[8, 8], pl.FP32]):
            _updated = pl.simt.launch(self.update_gm, dst, block_dims=(64, 1, 1), result_param_indices=(0,))
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.SIMT)
        def read_gm_cached(
            self, src: pl.Tensor[[8, 8], pl.FP32], dst: pl.InOut[pl.Tile[[8, 8], pl.FP32, pl.Mem.Vec]]
        ):
            val = pl.simt.load(src, (0, 0), l1cache="cache")
            pl.simt.store(dst, (0, 0), val)

        @pl.function(type=pl.FunctionType.AIV)
        def launch_cached_after_syncall(
            self, src: pl.Tensor[[8, 8], pl.FP32], dst: pl.Tile[[8, 8], pl.FP32, pl.Mem.Vec]
        ):
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            _updated = pl.simt.launch(
                self.read_gm_cached, src, dst, block_dims=(64, 1, 1), result_param_indices=(1,)
            )

        @pl.function(type=pl.FunctionType.SIMT)
        def read_gm_uncached(
            self, src: pl.Tensor[[8, 8], pl.FP32], dst: pl.InOut[pl.Tile[[8, 8], pl.FP32, pl.Mem.Vec]]
        ):
            val = pl.simt.load(src, (0, 0), l1cache="uncache")
            pl.simt.store(dst, (0, 0), val)

        @pl.function(type=pl.FunctionType.AIV)
        def launch_uncached_after_syncall(
            self, src: pl.Tensor[[8, 8], pl.FP32], dst: pl.Tile[[8, 8], pl.FP32, pl.Mem.Vec]
        ):
            pl.system.syncall(core_type=pl.KernelType.AIV)
            _updated = pl.simt.launch(
                self.read_gm_uncached, src, dst, block_dims=(64, 1, 1), result_param_indices=(1,)
            )

    _assert_comm_equal(Before, Expected)


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
def test_syncall_dcache_bypass_write_uses_fence_only(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def bypass_only_handoff(
            self,
            flags: pl.InOut[pl.Tensor[[8], pl.INT32]],
            out: pl.Out[pl.Tensor[[8], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            pl.write(flags, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.system.syncall(core_type=pl.KernelType.AIV)
            v = pl.read(flags, [0], cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.write(out, [0], v, cache=pl.CachePolicy.DCACHE_BYPASS)

        @pl.function(type=pl.FunctionType.AIV)
        def bypass_write_cached_read(
            self,
            flags: pl.InOut[pl.Tensor[[8], pl.INT32]],
            out: pl.Out[pl.Tensor[[8], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            pl.write(flags, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.system.syncall(core_type=pl.KernelType.AIV)
            v = pl.read(flags, [0])
            pl.write(out, [0], v, cache=pl.CachePolicy.DCACHE_BYPASS)

        @pl.function(type=pl.FunctionType.AIV)
        def bypass_with_manual_fence(
            self,
            flags: pl.InOut[pl.Tensor[[8], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            pl.write(flags, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIV)
        def mixed_branch_cached_and_bypass(
            self,
            flags: pl.InOut[pl.Tensor[[8], pl.INT32]],
            other: pl.InOut[pl.Tensor[[8], pl.INT32]],
            cond: pl.Scalar[pl.BOOL],
            value: pl.Scalar[pl.INT32],
        ):
            if cond:
                pl.write(other, [0], value)
            else:
                pl.write(flags, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIV)
        def bypass_in_loop(
            self,
            flags: pl.InOut[pl.Tensor[[8], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            for _ in pl.range(3):
                pl.write(flags, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
                pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIV)
        def soft_syncall_bypass_only(
            self,
            flags: pl.InOut[pl.Tensor[[8], pl.INT32]],
            ws: pl.InOut[pl.Tensor[[16], pl.INT32]],
            out: pl.Out[pl.Tensor[[8], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            pl.write(flags, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.system.syncall(
                mode=pl.SyncAllMode.SOFT, gm_workspace=ws, used_cores=8, core_type=pl.KernelType.AIV
            )
            v = pl.read(flags, [0], cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.write(out, [0], v, cache=pl.CachePolicy.DCACHE_BYPASS)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def bypass_only_handoff(
            self,
            flags: pl.InOut[pl.Tensor[[8], pl.INT32]],
            out: pl.Out[pl.Tensor[[8], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            pl.write(flags, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            v = pl.read(flags, [0], cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.write(out, [0], v, cache=pl.CachePolicy.DCACHE_BYPASS)

        @pl.function(type=pl.FunctionType.AIV)
        def bypass_write_cached_read(
            self,
            flags: pl.InOut[pl.Tensor[[8], pl.INT32]],
            out: pl.Out[pl.Tensor[[8], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            pl.write(flags, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            v = pl.read(flags, [0])
            pl.write(out, [0], v, cache=pl.CachePolicy.DCACHE_BYPASS)

        @pl.function(type=pl.FunctionType.AIV)
        def bypass_with_manual_fence(
            self,
            flags: pl.InOut[pl.Tensor[[8], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            pl.write(flags, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIV)
        def mixed_branch_cached_and_bypass(
            self,
            flags: pl.InOut[pl.Tensor[[8], pl.INT32]],
            other: pl.InOut[pl.Tensor[[8], pl.INT32]],
            cond: pl.Scalar[pl.BOOL],
            value: pl.Scalar[pl.INT32],
        ):
            if cond:
                pl.system.cacheinvalid()
                pl.write(other, [0], value)
            else:
                pl.write(flags, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIV)
        def bypass_in_loop(
            self,
            flags: pl.InOut[pl.Tensor[[8], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            for _ in pl.range(3):
                pl.write(flags, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
                pl.system.fence()
                pl.system.syncall(core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.AIV)
        def soft_syncall_bypass_only(
            self,
            flags: pl.InOut[pl.Tensor[[8], pl.INT32]],
            ws: pl.InOut[pl.Tensor[[16], pl.INT32]],
            out: pl.Out[pl.Tensor[[8], pl.INT32]],
            value: pl.Scalar[pl.INT32],
        ):
            pl.write(flags, [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.system.fence()
            pl.system.syncall(
                mode=pl.SyncAllMode.SOFT, gm_workspace=ws, used_cores=8, core_type=pl.KernelType.AIV
            )
            v = pl.read(flags, [0], cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.write(out, [0], v, cache=pl.CachePolicy.DCACHE_BYPASS)

    _assert_comm_equal(Before, Expected, runtime=passes.RuntimeKind.HOST_BUILD_GRAPH)

    # In standalone unflattened IR, a nested cached write inside a DCACHE_BYPASS
    # write before syncall must still emit cacheinvalid + fence.
    nested_source = """
@pl.program
class {name}:
    @pl.function(type=pl.FunctionType.AIV)
    def f(self, flags: pl.InOut[pl.Tensor[[8], pl.INT32]], value: pl.Scalar[pl.INT32]):
{entry}        pl.write(pl.write(flags, [1], value), [0], value, cache=pl.CachePolicy.DCACHE_BYPASS)
{release}        pl.system.syncall(core_type=pl.KernelType.AIV)
"""
    nested_before = pl.parse_program(nested_source.format(name="Before", entry="", release=""))
    nested_expected = pl.parse_program(
        nested_source.format(
            name="Expected",
            entry="        pl.system.cacheinvalid()\n",
            release="        pl.system.cacheinvalid()\n        pl.system.fence()\n",
        )
    )
    _assert_comm_equal(nested_before, nested_expected, runtime=passes.RuntimeKind.HOST_BUILD_GRAPH)


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("kind", ["inline", "submit"])
def test_entry_and_syncall_markers_around_opaque_body(ascend_backend, kind):
    span = ir.Span.unknown()
    if kind == "inline":
        opaque = ir.InlineStmt("update_payload()", ir.InlineLanguage.Python, span)
    else:
        submit = ir.Submit(ir.GlobalVar("update_payload"), [], [], ir.ScalarType(pl.TASK_ID), span)
        opaque = ir.EvalStmt(submit, span)

    def sync():
        return ir.EvalStmt(pl.system.syncall(), span)

    def clean():
        return ir.EvalStmt(pl.system.cacheinvalid(), span)

    def fence():
        return ir.EvalStmt(pl.system.fence(), span)

    def program(stmts):
        kernel = ir.Function("kernel", [], [], ir.SeqStmts(stmts, span), span, ir.FunctionType.AIV)
        return ir.Program([kernel], "Kernel", span)

    _assert_comm_equal(
        program([opaque, clean(), fence()]),
        program([clean(), opaque, clean(), fence()]),
        runtime=passes.RuntimeKind.HOST_BUILD_GRAPH,
    )
    _assert_comm_equal(
        program([sync(), opaque, sync()]),
        program([sync(), clean(), opaque, clean(), fence(), sync()]),
    )


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
def test_syncall_preserves_comm_acquire_tag_without_reachable_cached_consumer(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def pure_tile_kernel(self, data: pl.Tensor[[1, 64], pl.INT32]):
            pl.system.syncall()
            pl.system.cacheinvalid(comm_acquire=True)
            _tile = pl.load(data, [0, 0], [1, 64])

        @pl.function(type=pl.FunctionType.AIV)
        def superseded_by_second_syncall(self, data: pl.Tensor[[1, 64], pl.INT32]):
            pl.system.syncall()
            pl.system.cacheinvalid(comm_acquire=True)
            pl.system.syncall()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def loop_back_edge_consumer(self, data: pl.Tensor[[1, 64], pl.INT32]):
            for _i in pl.range(4):
                _value = pl.read(data, [0, 0])
                pl.system.syncall()
                pl.system.cacheinvalid(comm_acquire=True)

        @pl.function(type=pl.FunctionType.AIV)
        def non_candidate_comm_acquire_preserves_liveness(self, data: pl.Tensor[[1, 64], pl.INT32]):
            pl.system.syncall()
            pl.system.cacheinvalid(comm_acquire=True)
            _tile = pl.load(data, [0, 0], [1, 64])
            pl.system.cacheinvalid(comm_acquire=True)
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def for_continue_last_trip_reaches_post_loop_read(self, data: pl.Tensor[[1, 64], pl.INT32]):
            for _i in pl.range(1):
                pl.system.syncall()
                pl.system.cacheinvalid(comm_acquire=True)
                continue
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def while_iter_args_init_consumes_comm_acquire(self, data: pl.Tensor[[1, 64], pl.INT32]):
            pl.system.syncall()
            pl.system.cacheinvalid(comm_acquire=True)
            for (value,) in pl.while_(init_values=(pl.read(data, [0, 0]),)):
                pl.cond(value > 0)
                _next = pl.yield_(value - 1)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def pure_tile_kernel(self, data: pl.Tensor[[1, 64], pl.INT32]):
            pl.system.syncall()
            pl.system.cacheinvalid(comm_acquire=True)
            _tile = pl.load(data, [0, 0], [1, 64])

        @pl.function(type=pl.FunctionType.AIV)
        def superseded_by_second_syncall(self, data: pl.Tensor[[1, 64], pl.INT32]):
            pl.system.syncall()
            pl.system.cacheinvalid(comm_acquire=True)
            pl.system.syncall()
            pl.system.cacheinvalid()
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def loop_back_edge_consumer(self, data: pl.Tensor[[1, 64], pl.INT32]):
            for _i in pl.range(4):
                _value = pl.read(data, [0, 0])
                pl.system.syncall()
                pl.system.cacheinvalid()

        @pl.function(type=pl.FunctionType.AIV)
        def non_candidate_comm_acquire_preserves_liveness(self, data: pl.Tensor[[1, 64], pl.INT32]):
            pl.system.syncall()
            pl.system.cacheinvalid()
            _tile = pl.load(data, [0, 0], [1, 64])
            pl.system.cacheinvalid(comm_acquire=True)
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def for_continue_last_trip_reaches_post_loop_read(self, data: pl.Tensor[[1, 64], pl.INT32]):
            for _i in pl.range(1):
                pl.system.syncall()
                pl.system.cacheinvalid()
                continue
            _value = pl.read(data, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def while_iter_args_init_consumes_comm_acquire(self, data: pl.Tensor[[1, 64], pl.INT32]):
            pl.system.syncall()
            pl.system.cacheinvalid()
            for (value,) in pl.while_(init_values=(pl.read(data, [0, 0]),)):
                pl.cond(value > 0)
                _next = pl.yield_(value - 1)

    _assert_comm_equal(Before, Expected)


@pytest.mark.parametrize("col", [0, 15, 16, 17, 31, 32])
def test_window_scalar_release_cache_line_boundary(col):
    # INT32 elements cross 64B cache lines at indices 16 and 32.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            win: pld.DistributedTensor[[1, 64], pl.INT32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(win, [0, col], val)
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            win: pld.DistributedTensor[[1, 64], pl.INT32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(win, [0, col], val)
            pl.system.cacheinvalid(win, [1, 1], [0, col])
            pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    after = _apply(Before)
    ir.assert_structural_equal(after, Expected)
    ir.assert_structural_equal(_apply(after), after)


@pytest.mark.parametrize(
    "dtype, col",
    [
        pytest.param(pl.FP16, 32, id="fp16-64B"),
        pytest.param(pl.FP32, 16, id="fp32-64B"),
        pytest.param(pl.INT64, 8, id="int64-64B"),
    ],
)
def test_window_scalar_release_dtype_boundary(dtype, col):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            win: pld.DistributedTensor[[1, 64], dtype],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[dtype],
        ):
            pl.write(win, [0, col], val)
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            win: pld.DistributedTensor[[1, 64], dtype],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[dtype],
        ):
            pl.write(win, [0, col], val)
            pl.system.cacheinvalid(win, [1, 1], [0, col])
            pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    ir.assert_structural_equal(_apply(Before), Expected)


def test_window_scalar_release_dynamic_index():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            win: pld.DistributedTensor[[1, 64], pl.INT32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            idx: pl.Scalar[pl.INDEX],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(win, [0, idx], val)
            for i in pl.range(4):
                pl.write(win, [0, i * 2 + 1], val)
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            win: pld.DistributedTensor[[1, 64], pl.INT32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            idx: pl.Scalar[pl.INDEX],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(win, [0, idx], val)
            pl.system.cacheinvalid(win, [1, 1], [0, idx])
            pl.system.fence()
            for i in pl.range(4):
                pl.write(win, [0, i * 2 + 1], val)
                pl.system.cacheinvalid(win, [1, 1], [0, i * 2 + 1])
                pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    after = _apply(Before)
    ir.assert_structural_equal(after, Expected)
    ir.assert_structural_equal(_apply(after), after)


def test_window_scalar_release_multidimensional_and_1d():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f2d(
            self,
            win: pld.DistributedTensor[[4, 32], pl.INT32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(win, [1, 3], val)
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

        @pl.function(type=pl.FunctionType.InCore)
        def f1d(
            self,
            win: pld.DistributedTensor[[64], pl.INT32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(win, [16], val)
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f2d(
            self,
            win: pld.DistributedTensor[[4, 32], pl.INT32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(win, [1, 3], val)
            pl.system.cacheinvalid(win, [1, 1], [1, 3])
            pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

        @pl.function(type=pl.FunctionType.InCore)
        def f1d(
            self,
            win: pld.DistributedTensor[[64], pl.INT32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(win, [16], val)
            pl.system.cacheinvalid(win, [1], [16])
            pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    ir.assert_structural_equal(_apply(Before), Expected)


def test_window_scalar_release_strided_view(default_pass_manager):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            win: pl.InOut[pld.DistributedTensor[[1, 64], pl.INT32]],
            signal: pl.InOut[pld.DistributedTensor[[1, 1], pl.INT32]],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            sub = pl.tensor.view(win, [1, 16], offsets=[0, 1], steps=[1, 2])
            pl.write(sub, [0, 8], val)
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            win: pl.InOut[pld.DistributedTensor[[1, 64], pl.INT32]],
            signal: pl.InOut[pld.DistributedTensor[[1, 1], pl.INT32]],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            sub = pl.tensor.view(win, [1, 16], offsets=[0, 1], steps=[1, 2])
            pl.write(sub, [0, 8], val)
            pl.system.cacheinvalid(sub, [1, 1], [0, 8])
            pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    _assert_pipeline_ir(Before, Expected, default_pass_manager)


def test_window_scalar_release_rebound_alias_and_repeated_writes():
    before = pl.parse_program(
        """
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def f(
        self,
        win: pld.DistributedTensor[[1, 64], pl.INT32],
        signal: pld.DistributedTensor[[1, 1], pl.INT32],
        peer: pl.Scalar[pl.INT32],
        val: pl.Scalar[pl.INT32],
    ):
        win2 = pl.write(win, [0, 16], val)
        pl.system.cacheinvalid(win2, [1, 1], [0, 16])
        pl.system.fence()
        _win3 = pl.write(win2, [0, 32], val)
        pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)
"""
    )
    expected = pl.parse_program(
        """
@pl.program
class Expected:
    @pl.function(type=pl.FunctionType.InCore)
    def f(
        self,
        win: pld.DistributedTensor[[1, 64], pl.INT32],
        signal: pld.DistributedTensor[[1, 1], pl.INT32],
        peer: pl.Scalar[pl.INT32],
        val: pl.Scalar[pl.INT32],
    ):
        win2 = pl.write(win, [0, 16], val)
        pl.system.cacheinvalid(win2, [1, 1], [0, 16])
        pl.system.fence()
        _win3 = pl.write(win2, [0, 32], val)
        pl.system.cacheinvalid(win2, [1, 1], [0, 32])
        pl.system.fence()
        pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)
"""
    )

    after = _apply(before)
    ir.assert_structural_equal(after, expected)
    ir.assert_structural_equal(_apply(after), after)


def test_window_scalar_release_control_flow():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            win: pld.DistributedTensor[[1, 64], pl.INT32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            cond: pl.Scalar[pl.BOOL],
            val: pl.Scalar[pl.INT32],
        ):
            if cond:
                pl.write(win, [0, 16], val)
            for i in pl.range(2):
                for j in pl.range(2):
                    win = pl.write(win, [0, 16 + i * 16 + j], val)
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            win: pld.DistributedTensor[[1, 64], pl.INT32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            cond: pl.Scalar[pl.BOOL],
            val: pl.Scalar[pl.INT32],
        ):
            if cond:
                pl.write(win, [0, 16], val)
                pl.system.cacheinvalid(win, [1, 1], [0, 16])
                pl.system.fence()
            for i in pl.range(2):
                for j in pl.range(2):
                    win = pl.write(win, [0, 16 + i * 16 + j], val)
                    pl.system.cacheinvalid(win, [1, 1], [0, 16 + i * 16 + j])
                    pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    after = _apply(Before)
    ir.assert_structural_equal(after, Expected)
    ir.assert_structural_equal(_apply(after), after)


def test_window_scalar_release_wrong_existing_offset_is_not_reused():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            win: pld.DistributedTensor[[1, 64], pl.INT32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(win, [0, 16], val)
            pl.system.cacheinvalid(win, [1, 64], [0, 0])
            pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            win: pld.DistributedTensor[[1, 64], pl.INT32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(win, [0, 16], val)
            pl.system.cacheinvalid(win, [1, 1], [0, 16])
            pl.system.fence()
            pl.system.cacheinvalid(win, [1, 64], [0, 0])
            pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    after = _apply(Before)
    ir.assert_structural_equal(after, Expected)
    ir.assert_structural_equal(_apply(after), after)


def test_window_scalar_release_partial_existing_markers_completed():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def missing_fence(
            self,
            win: pld.DistributedTensor[[1, 64], pl.INT32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(win, [0, 16], val)
            pl.system.cacheinvalid(win, [1, 4], [0, 16])
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

        @pl.function(type=pl.FunctionType.InCore)
        def missing_cmo(
            self,
            win: pld.DistributedTensor[[1, 64], pl.INT32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(win, [0, 16], val)
            pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

        @pl.function(type=pl.FunctionType.InCore)
        def existing_whole_gm(
            self,
            win: pld.DistributedTensor[[1, 64], pl.INT32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(win, [0, 16], val)
            pl.system.cacheinvalid()
            pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

        @pl.function(type=pl.FunctionType.InCore)
        def tagged_acquire_not_reused(
            self,
            win: pld.DistributedTensor[[1, 64], pl.INT32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(win, [0, 16], val)
            pl.system.cacheinvalid(comm_acquire=True)
            pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def missing_fence(
            self,
            win: pld.DistributedTensor[[1, 64], pl.INT32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(win, [0, 16], val)
            pl.system.cacheinvalid(win, [1, 4], [0, 16])
            pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

        @pl.function(type=pl.FunctionType.InCore)
        def missing_cmo(
            self,
            win: pld.DistributedTensor[[1, 64], pl.INT32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(win, [0, 16], val)
            pl.system.cacheinvalid(win, [1, 1], [0, 16])
            pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

        @pl.function(type=pl.FunctionType.InCore)
        def existing_whole_gm(
            self,
            win: pld.DistributedTensor[[1, 64], pl.INT32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(win, [0, 16], val)
            pl.system.cacheinvalid()
            pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

        @pl.function(type=pl.FunctionType.InCore)
        def tagged_acquire_not_reused(
            self,
            win: pld.DistributedTensor[[1, 64], pl.INT32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(win, [0, 16], val)
            pl.system.cacheinvalid(win, [1, 1], [0, 16])
            pl.system.fence()
            pl.system.cacheinvalid(comm_acquire=True)
            pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    after = _apply(Before)
    ir.assert_structural_equal(after, Expected)
    ir.assert_structural_equal(_apply(after), after)


def test_window_scalar_release_impure_coordinate_uses_whole_gm_fallback():
    # Standalone IR before FlattenCallExpr: an inline tensor.read in the index
    # must not be duplicated into system.cacheinvalid; fall back to whole-GM.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            win: pld.DistributedTensor[[1, 64], pl.INT32],
            idx_buf: pl.Tensor[[1], pl.INDEX],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(win, [0, pl.read(idx_buf, [0])], val)
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            win: pld.DistributedTensor[[1, 64], pl.INT32],
            idx_buf: pl.Tensor[[1], pl.INDEX],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(win, [0, pl.read(idx_buf, [0])], val)
            pl.system.cacheinvalid()
            pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    after = _apply(Before)
    ir.assert_structural_equal(after, Expected)
    ir.assert_structural_equal(_apply(after), after)


def test_window_scalar_bypass_write_gets_fence_only_and_preserves_stale_read_check(default_pass_manager):
    # DCACHE_BYPASS window write bypasses D-cache directly to GM (like remote_store):
    # emit only system.fence() so we avoid a spurious DCCI and keep VerifyScalarStaleReads parity.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            win: pl.InOut[pld.DistributedTensor[[1, 64], pl.INT32]],
            signal: pl.InOut[pld.DistributedTensor[[1, 1], pl.INT32]],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(win, [0, 16], val, cache=pl.CachePolicy.DCACHE_BYPASS)
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            win: pl.InOut[pld.DistributedTensor[[1, 64], pl.INT32]],
            signal: pl.InOut[pld.DistributedTensor[[1, 1], pl.INT32]],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(win, [0, 16], val, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    after = _apply(Before)
    ir.assert_structural_equal(after, Expected)
    ir.assert_structural_equal(_apply(after), after)

    # Mixed cached read -> DCACHE_BYPASS write -> cached read on a window must still be diagnosed.
    @pl.program
    class StaleWindowRead:
        @pl.function(type=pl.FunctionType.AIV)
        def f(
            self,
            win: pl.InOut[pld.DistributedTensor[[1, 64], pl.INT32]],
            out: pl.Out[pl.Tensor[[1], pl.INT32]],
        ):
            old = pl.read(win, [0, 16])
            pl.write(win, [0, 16], old + old, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.write(out, [0], pl.read(win, [0, 16]))

    with pytest.raises(pypto.Error, match="may read a stale value"):
        default_pass_manager.run_passes(StaleWindowRead)

    # Bare single-statement branch body with DCACHE_BYPASS window write gets fence-only too.
    @pl.program
    class BareBypass:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            win: pl.InOut[pld.DistributedTensor[[1, 64], pl.INT32]],
            cond: pl.Scalar[pl.BOOL],
            val: pl.Scalar[pl.INT32],
        ):
            if cond:
                pl.write(win, [0, 16], val, cache=pl.CachePolicy.DCACHE_BYPASS)

    @pl.program
    class BareBypassExpected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            win: pl.InOut[pld.DistributedTensor[[1, 64], pl.INT32]],
            cond: pl.Scalar[pl.BOOL],
            val: pl.Scalar[pl.INT32],
        ):
            if cond:
                pl.write(win, [0, 16], val, cache=pl.CachePolicy.DCACHE_BYPASS)
                pl.system.fence()

    after_bare = _apply(BareBypass)
    ir.assert_structural_equal(after_bare, BareBypassExpected)
    ir.assert_structural_equal(_apply(after_bare), after_bare)


def test_mx_layout_window_tile_store_falls_back_to_whole_gm():
    # Region system.cacheinvalid rejects MX-layout tensors, so a local publishing
    # tile.store into an MX-layout window must fall back to untagged whole-GM + fence.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            src: pl.Tensor[[32, 128], pl.BF16],
            win: pl.InOut[pld.DistributedTensor[[32, 4], pl.FP8E8M0, pl.MX_A_ZZ]],
            signal: pl.InOut[pld.DistributedTensor[[1, 1], pl.INT32]],
            peer: pl.Scalar[pl.INT32],
        ):
            _data, scale = pl.quant_mx(pl.load(src, [0, 0], [32, 128]), group_axis=1)
            pl.store(scale, [0, 0], win)
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            src: pl.Tensor[[32, 128], pl.BF16],
            win: pl.InOut[pld.DistributedTensor[[32, 4], pl.FP8E8M0, pl.MX_A_ZZ]],
            signal: pl.InOut[pld.DistributedTensor[[1, 1], pl.INT32]],
            peer: pl.Scalar[pl.INT32],
        ):
            _data, scale = pl.quant_mx(pl.load(src, [0, 0], [32, 128]), group_axis=1)
            pl.store(scale, [0, 0], win)
            pl.system.cacheinvalid()
            pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    after = _apply(Before)
    ir.assert_structural_equal(after, Expected)
    ir.assert_structural_equal(_apply(after), after)


def test_window_scalar_release_iter_arg_coordinate_and_target_not_walked():
    # An IterArg initialized from an impure pl.read(...) is already bound at loop
    # entry; reusing it must emit a unit-shaped region without walking initValue_.
    before = pl.parse_program(
        """
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def f(
        self,
        win: pld.DistributedTensor[[1, 64], pl.INT32],
        idx_buf: pl.Tensor[[1], pl.INDEX],
        signal: pld.DistributedTensor[[1, 1], pl.INT32],
        peer: pl.Scalar[pl.INT32],
        val: pl.Scalar[pl.INT32],
    ):
        for _i, (cur_win, cur_idx) in pl.range(2, init_values=(win, pl.read(idx_buf, [0]))):
            next_win = pl.write(cur_win, [0, cur_idx], val)
            _w_out, _idx_out = pl.yield_(next_win, cur_idx)
        pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)
"""
    )
    expected = pl.parse_program(
        """
@pl.program
class Expected:
    @pl.function(type=pl.FunctionType.InCore)
    def f(
        self,
        win: pld.DistributedTensor[[1, 64], pl.INT32],
        idx_buf: pl.Tensor[[1], pl.INDEX],
        signal: pld.DistributedTensor[[1, 1], pl.INT32],
        peer: pl.Scalar[pl.INT32],
        val: pl.Scalar[pl.INT32],
    ):
        for _i, (cur_win, cur_idx) in pl.range(2, init_values=(win, pl.read(idx_buf, [0]))):
            next_win = pl.write(cur_win, [0, cur_idx], val)
            pl.system.cacheinvalid(cur_win, [1, 1], [0, cur_idx])
            pl.system.fence()
            _w_out, _idx_out = pl.yield_(next_win, cur_idx)
        pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)
"""
    )

    after = _apply(before)
    ir.assert_structural_equal(after, expected)
    ir.assert_structural_equal(_apply(after), after)


def test_window_scalar_release_pure_query_calls_and_bare_impure_fallback():
    # Pure allowlisted query calls (get_block_idx, rank) stay unit-region.
    @pl.program
    class PureCalls:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            win: pld.DistributedTensor[[1, 64], pl.INT32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(win, [0, pl.cast(pl.get_block_idx(), pl.INDEX)], val)
            ctx = pld.system.get_comm_ctx(win)
            pl.write(win, [0, pl.cast(pld.system.rank(ctx), pl.INDEX)], val)
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    @pl.program
    class PureCallsExpected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            win: pld.DistributedTensor[[1, 64], pl.INT32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(win, [0, pl.cast(pl.get_block_idx(), pl.INDEX)], val)
            pl.system.cacheinvalid(win, [1, 1], [0, pl.cast(pl.get_block_idx(), pl.INDEX)])
            pl.system.fence()
            ctx = pld.system.get_comm_ctx(win)
            pl.write(win, [0, pl.cast(pld.system.rank(ctx), pl.INDEX)], val)
            pl.system.cacheinvalid(win, [1, 1], [0, pl.cast(pld.system.rank(ctx), pl.INDEX)])
            pl.system.fence()
            pld.system.notify(target=signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    after = _apply(PureCalls)
    ir.assert_structural_equal(after, PureCallsExpected)
    ir.assert_structural_equal(_apply(after), after)

    # Bare body with impure coordinate falls back to whole-GM + fence and stays idempotent.
    @pl.program
    class BareImpure:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            win: pld.DistributedTensor[[1, 64], pl.INT32],
            idx_buf: pl.Tensor[[1], pl.INDEX],
            cond: pl.Scalar[pl.BOOL],
            val: pl.Scalar[pl.INT32],
        ):
            if cond:
                pl.write(win, [0, pl.read(idx_buf, [0])], val)

    @pl.program
    class BareImpureExpected:
        @pl.function(type=pl.FunctionType.InCore)
        def f(
            self,
            win: pld.DistributedTensor[[1, 64], pl.INT32],
            idx_buf: pl.Tensor[[1], pl.INDEX],
            cond: pl.Scalar[pl.BOOL],
            val: pl.Scalar[pl.INT32],
        ):
            if cond:
                pl.write(win, [0, pl.read(idx_buf, [0])], val)
                pl.system.cacheinvalid()
                pl.system.fence()

    after_bare = _apply(BareImpure)
    ir.assert_structural_equal(after_bare, BareImpureExpected)
    ir.assert_structural_equal(_apply(after_bare), after_bare)


def test_window_scalar_release_noaccess_warp_collective_falls_back_to_whole_gm():
    # SIMT warp collectives carry ExecutionMemoryAccessEvidence::NoAccess yet must
    # NOT be duplicated into system.cacheinvalid; fall back to whole-GM instead.
    span = ir.Span.unknown()
    dist_ty = ir.DistributedTensorType([1, 64], ir.DataType.INT32)
    ib = ir.IRBuilder()
    with ib.function("f", type=ir.FunctionType.InCore) as f:
        win = f.param("win", dist_ty)
        pred = f.param("pred", ir.ScalarType(ir.DataType.BOOL))
        val = f.param("val", ir.ScalarType(ir.DataType.INT32))
        ballot = ir.create_op_call("simt.vote_ballot", [pred], span)
        idx = ir.Cast(ballot, ir.DataType.INDEX, span)
        zero = ir.ConstInt(0, ir.DataType.INDEX, span)
        ib.eval_stmt(ir.create_op_call("tensor.write", [win, ir.MakeTuple([zero, idx], span), val], span))
    prog = ir.Program([f.get_result()], "WarpCollectiveFallback", span)
    after = _apply(prog)
    func = after["f"]
    assert func is not None and isinstance(func.body, ir.SeqStmts)
    stmts = list(func.body.stmts)
    assert len(stmts) == 3
    assert isinstance(stmts[1], ir.EvalStmt) and isinstance(stmts[1].expr, ir.Call)
    assert isinstance(stmts[2], ir.EvalStmt) and isinstance(stmts[2].expr, ir.Call)
    ci = stmts[1].expr
    assert ci.op.name == ir.get_op("system.cacheinvalid").name
    assert len(ci.args) == 0, f"expected whole-GM fallback for simt.vote_ballot, got {ci}"
    assert stmts[2].expr.op.name == ir.get_op("system.fence").name
    ir.assert_structural_equal(_apply(after), after)


def test_opaque_write_partial_marker_completion():
    # Opaque cross-function call uses the same 3-way release completion:
    # missing fence appends only fence, bare fence inserts only whole-GM CMO,
    # and tagged comm_acquire=True is never reused.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def helper(self, win: pld.DistributedTensor[[1, 64], pl.INT32]):
            pass

        @pl.function(type=pl.FunctionType.InCore)
        def missing_fence(self, win: pld.DistributedTensor[[1, 64], pl.INT32]):
            self.helper(win)
            pl.system.cacheinvalid()

        @pl.function(type=pl.FunctionType.InCore)
        def missing_cmo(self, win: pld.DistributedTensor[[1, 64], pl.INT32]):
            self.helper(win)
            pl.system.fence()

        @pl.function(type=pl.FunctionType.InCore)
        def tagged_acquire(self, win: pld.DistributedTensor[[1, 64], pl.INT32]):
            self.helper(win)
            pl.system.cacheinvalid(comm_acquire=True)
            pl.system.fence()

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore)
        def helper(self, win: pld.DistributedTensor[[1, 64], pl.INT32]):
            pass

        @pl.function(type=pl.FunctionType.InCore)
        def missing_fence(self, win: pld.DistributedTensor[[1, 64], pl.INT32]):
            self.helper(win)
            pl.system.cacheinvalid()
            pl.system.fence()

        @pl.function(type=pl.FunctionType.InCore)
        def missing_cmo(self, win: pld.DistributedTensor[[1, 64], pl.INT32]):
            self.helper(win)
            pl.system.cacheinvalid()
            pl.system.fence()

        @pl.function(type=pl.FunctionType.InCore)
        def tagged_acquire(self, win: pld.DistributedTensor[[1, 64], pl.INT32]):
            self.helper(win)
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.cacheinvalid(comm_acquire=True)
            pl.system.fence()

    after = _apply(Before)
    ir.assert_structural_equal(after, Expected)
    ir.assert_structural_equal(_apply(after), after)


@pytest.mark.parametrize(
    "ascend_backend", [backend.BackendType.Ascend910, backend.BackendType.Ascend950], indirect=True
)
@pytest.mark.parametrize("op", ["AtomicAdd", "Set"])
@pytest.mark.parametrize(
    "write, release",
    [
        ("", ""),
        ("pl.store(row, [0, 0], stats)", "pl.system.fence()"),
        ("pl.write(stats, [0, 0], peer)", "pl.system.cacheinvalid()\npl.system.fence()"),
    ],
)
def test_notify_publishes_only_its_signal_line(ascend_backend, op, write, release):
    source = """
@pl.program
class {name}:
    @pl.function(type=pl.FunctionType.AIV)
    def publish(self, signal: pld.DistributedTensor[[1, 1], pl.INT32],
                stats: pl.Tensor[[1, 64], pl.INT32], peer: pl.Scalar[pl.INT32]):
        row = pl.tile.full([1, 64], dtype=pl.INT32, value=1)
        {write}
        pld.system.notify(signal, peer, [0, 0], 1, op=pld.NotifyOp.{op})
{release}
        pl.system.syncall(core_type=pl.KernelType.AIV)
"""
    before = pl.parse_program(source.format(name="Before", op=op, write=write, release=""))
    expected = pl.parse_program(
        source.format(name="Expected", op=op, write=write, release=indent(release, " " * 8))
    )
    _assert_comm_equal(before, expected)


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
def test_a5_hbg_dma_only_comm_elides_whole_cache_dcci(ascend_backend):
    @pl.program
    class MeshPull:
        @pl.function(type=pl.FunctionType.AIV)
        def pull_only(
            self,
            window: pld.DistributedTensor[[8, 64], pl.BF16],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            stats: pl.Tensor[[1, 64], pl.FP32],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.system.notify(signal, peer, [0, 0], 1, op=pld.NotifyOp.AtomicAdd)
            pld.system.wait(signal, [0, 0], expected=1, cmp=pld.WaitCmp.Ge)
            pl.system.syncall(core_type=pl.KernelType.AIV)
            _peer_tile = pld.tile.remote_load(
                window, peer, [0, 0], [1, 64], cache=pl.CachePolicy.NOT_ALLOC_KEEP
            )
            _after = pl.load(stats, [0, 0], [1, 64])

        @pl.function(type=pl.FunctionType.AIV)
        def prefetch_only(self, data: pl.Tensor[[1, 4096], pl.FP32]):
            ctx = pl.prefetch.make_context()
            event = pl.prefetch.async_prefetch(data, ctx)
            session = pl.prefetch.session(ctx)
            pl.prefetch.wait(event, session)
            _tile = pl.load(data, [0, 0], [1, 128])

    _assert_comm_equal(MeshPull, MeshPull, runtime=passes.RuntimeKind.HOST_BUILD_GRAPH)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
