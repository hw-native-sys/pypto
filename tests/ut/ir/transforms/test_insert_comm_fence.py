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

The pass enforces the ptoas data-before-signal contract with purely-local rules
(verified on ptoas 0.50); the ``notify`` itself needs no marker:

* **After every local publishing write** — a ``pl.store`` or scalar write into a
  window-bound destination, or a ``get`` into a window-bound local destination: a
  whole-tensor region ``pl.system.cacheinvalid(target, shape, [0, ...])``
  immediately followed by ``pl.system.fence()``.
* **After every remote publishing write** — ``remote_store`` / ``put``: only
  ``pl.system.fence()``.
* **After every opaque publishing write** — a ``Submit``, or a call to an
  unregistered user function: a whole-GM ``pl.system.cacheinvalid()`` followed by
  ``pl.system.fence()``.
* **After a signal or GET wait**: a whole-GM ``pl.system.cacheinvalid()`` (no args).

Each test builds a ``Before`` program, runs the pass, and structurally compares
the result against a hand-written ``Expected``. The pass runs inside
``passes.PassContext([])`` so the autouse verification context is bypassed —
mirroring ``test_stamp_tfree_split.py``.
"""

from textwrap import indent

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
            pl.system.cacheinvalid(win, [1, N], [0, 0])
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
            pl.system.cacheinvalid(comm_acquire=True)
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
            pl.system.cacheinvalid(comm_acquire=True)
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
            pl.system.cacheinvalid(comm_acquire=True)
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
            pl.system.cacheinvalid(comm_acquire=True)
            val: pl.Scalar[pl.INT32] = pl.read(signal, [0, 0])
            pl.write(out, [0, 0], val)

    ir.assert_structural_equal(_apply(Before), Expected)


def test_bare_pure_wait_loop_batches_to_single_invalidate():
    # A pure wait-loop as the SOLE body of the function (no enclosing SeqStmts)
    # must still batch: the per-wait invalidates inside the loop are suppressed
    # while visiting the bare body, and exactly ONE whole-GM cacheinvalid lands
    # after the loop — not one per wait plus one after.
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

    @pl.program
    class Expected:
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
            pl.system.cacheinvalid(comm_acquire=True)

    ir.assert_structural_equal(_apply(Before), Expected)


def test_control_expression_read_prevents_batching():
    # A wait-loop whose control expression reads GM (an `if` condition on
    # `pl.read`, which lowers to a cached `tensor.read`) is NOT pure: deferring
    # the consume-side invalidate past the control read could let it observe
    # stale peer data. Each wait keeps its own whole-GM cacheinvalid.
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
                if pl.read(signal, [0, src]) != 0:
                    pld.system.wait(signal=signal, offsets=[0, src], expected=1, cmp=pld.WaitCmp.Ge)
                    pl.system.cacheinvalid(comm_acquire=True)
            val: pl.Scalar[pl.INT32] = pl.read(signal, [0, 0])
            pl.write(out, [0, 0], val)

    ir.assert_structural_equal(_apply(Before), Expected)


def test_wait_free_loop_is_left_untouched():
    # A loop whose body has NO wait anywhere (here: empty) is not a pure
    # wait-loop. Before the tri-state fix the empty SeqStmts body was vacuously
    # "wait-only", so the pass appended a whole-GM cacheinvalid after it — a new
    # ENTIRE_DATA_CACHE flush where the pre-pass code emitted nothing, in a pass
    # whose point is removing flushes. It must be left untouched.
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
    # `if c: pass` has no wait either (the empty then-branch is vacuously
    # wait-only), so the loop must not be treated as a pure wait-loop.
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


def test_if_with_wait_and_empty_else_is_still_pure():
    # `if c: wait else: <empty>` must stay a pure wait-loop: the empty else
    # classifies kPureNoWait and must NOT disqualify the loop (no memory access
    # occurs on that path either). ONE whole-GM cacheinvalid after the loop.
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
            pl.system.cacheinvalid(comm_acquire=True)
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
    entry_acquire = runtime == passes.RuntimeKind.HOST_BUILD_GRAPH

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def send(self, local: pl.Tensor[[32], pl.FP32], remote: pld.DistributedTensor[[32], pl.FP32]):
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            event = pld.tile.put_async(remote, 1, local, session)[1]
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
            first_put = pld.tile.put_async(remote, 1, local, session)[1]
            sent = pld.tile.put_async(remote, 1, local, session)[1]
            first_get = pld.tile.get_async(other_dst, 1, remote, session)[1]
            fetched = pld.tile.get_async(dst, 1, remote, session)[1]
            pld.system.wait_event(first_get, session)
            pld.system.wait_event(first_put, session)
            pld.system.wait_event(fetched, session)
            pld.system.wait_event(sent, session)
            pl.write(out, [0], pl.read(dst, [0]))

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def send(self, local: pl.Tensor[[32], pl.FP32], remote: pld.DistributedTensor[[32], pl.FP32]):
            if entry_acquire:
                pl.system.cacheinvalid()
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            event = pld.tile.put_async(remote, 1, local, session)[1]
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
            if entry_acquire:
                pl.system.cacheinvalid()
            session = pld.system.make_session(pld.get_comm_ctx(remote))
            first_put = pld.tile.put_async(remote, 1, local, session)[1]
            sent = pld.tile.put_async(remote, 1, local, session)[1]
            first_get = pld.tile.get_async(other_dst, 1, remote, session)[1]
            fetched = pld.tile.get_async(dst, 1, remote, session)[1]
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
        g1 = pld.tile.get_async(first, 1, remote, session)[1]
        pld.system.wait_event(g1)
{middle}
{put_release}        p = pld.tile.put_async(remote, 1, first, session)[1]
        pld.system.wait_event(p)
        g2 = pld.tile.get_async(second, 1, remote, session)[1]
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


@pytest.mark.parametrize(
    "bound, conditional, hoist",
    [("1024", False, True), ("0", False, False), ("n", False, False), ("1024", True, False)],
)
def test_get_acquire_before_guaranteed_loop_consumer(bound, conditional, hoist):
    read = "pl.write(out, [i], pl.read(dst, [0]))"
    acquire = "pl.system.cacheinvalid()"
    loop = f"for i in pl.range({bound}):"
    if conditional:
        loop += "\n    if skip == 0:"
    body_indent = " " * (8 if conditional else 4)
    before_loop = f"{loop}\n{indent(read, body_indent)}"
    if hoist:
        expected_loop = f"{acquire}\n{before_loop}"
    else:
        expected_loop = f"{loop}\n{indent(acquire, body_indent)}\n{indent(read, body_indent)}"
    source = """
@pl.program
class {name}:
    @pl.function(type=pl.FunctionType.AIV)
    def exchange(self, dst: pl.Tensor[[32], pl.INT32], remote: pld.DistributedTensor[[32], pl.INT32],
                 out: pl.Out[pl.Tensor[[1024], pl.INT32]], n: pl.Scalar[pl.INT32], skip: pl.Scalar[pl.INT32]):
        session = pld.system.make_session(pld.get_comm_ctx(remote))
        event = pld.tile.get_async(dst, 1, remote, session)[1]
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
                    event = pld.tile.get_async(dst, 1, remote, session)[1]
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
                    event = pld.tile.get_async(dst, 1, remote, session)[1]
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
            event = pld.tile.get_async(dst, 1, remote, session)[1]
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
            event = pld.tile.get_async(dst, 1, remote, session)[1]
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
                event = pld.tile.get_async(dst, 1, src, session)[1]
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
                event = pld.tile.get_async(dst, 1, src, session)[1]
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
            first = pld.tile.get_async(dst, 1, src, session)[1]
            pld.system.wait_event(first)
            for (value,) in pl.while_(init_values=(pl.read(dst, [0]),)):
                pl.cond(value > 0)
                for _, (inner,) in pl.range(2, init_values=(value,)):
                    event = pld.tile.get_async(dst, 1, src, session)[1]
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
            first = pld.tile.get_async(dst, 1, src, session)[1]
            pld.system.wait_event(first)
            pl.system.cacheinvalid()
            for (value,) in pl.while_(init_values=(pl.read(dst, [0]),)):
                pl.cond(value > 0)
                for _, (inner,) in pl.range(2, init_values=(value,)):
                    event = pld.tile.get_async(dst, 1, src, session)[1]
                    pld.system.wait_event(event)
                    next_value = pl.yield_(inner - 1)
                result = pl.yield_(next_value)
            return result

    with passes.PassContext([], runtime=passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER):
        ir.assert_structural_equal(passes.insert_comm_fence()(Before), Expected)


# These cases compare the complete body, including empty stretches between
# markers. A second pass must preserve the same IR in every case.
def _check_comm_body(
    before, expected, *, function_type="AIV", runtime=passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER
):
    def program(body):
        return pl.parse_program(
            f"""
@pl.program
class Kernel:
    @pl.function(type=pl.FunctionType.{function_type})
    def main(self, data: pl.Tensor[[1, 64], pl.INT32], ws: pl.Tensor[[16], pl.INT32],
             n: pl.Scalar[pl.INT32], remote: pld.DistributedTensor[[1, 64], pl.INT32]):
{indent(body, " " * 8)}
"""
        )

    with passes.PassContext([], runtime=runtime):
        after = passes.insert_comm_fence()(program(before))
        ir.assert_structural_equal(after, program(expected))
        ir.assert_structural_equal(passes.insert_comm_fence()(after), after)


_CLEAN = "pl.system.cacheinvalid()"
_FENCE = "pl.system.fence()"
_RELEASE = f"{_CLEAN}\n{_FENCE}"
_SYNC = "pl.system.syncall(core_type=pl.KernelType.AIV)"
_READ = "value = pl.read(data, [0, 0])"
_WRITE = "pl.write(data, [0, 1], n)"
_LOAD = "tile = pl.load(data, [0, 0], [1, 64])"
_STORE = "pl.store(tile, [0, 0], data)"


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("tagged", [False, True])
@pytest.mark.parametrize(
    "preamble",
    [
        "source_row = pl.cast(0, pl.INT32)",
        "worker = pl.tile.get_block_idx()\nlanes = pl.tile.arange(0, [1, 64], dtype=pl.INT32)",
        "size = pl.tensor.dim(data, 1)\nrow = pl.cast(size + 1, pl.INT32)",
    ],
)
def test_entry_reuses_whole_gm_acquire_after_preamble(ascend_backend, tagged, preamble):
    marker = "pl.system.cacheinvalid(comm_acquire=True)" if tagged else _CLEAN
    _check_comm_body(
        f"{preamble}\n{marker}\n{_READ}",
        f"{preamble}\n{_CLEAN}\n{_READ}",
        runtime=passes.RuntimeKind.HOST_BUILD_GRAPH,
    )


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    "boundary",
    [
        _LOAD,
        f"tile = pl.tile.arange(0, [1, 64], dtype=pl.INT32)\n{_STORE}",
        _READ,
        _WRITE,
        "row = pl.cast(pl.read(data, [0, 0]) + 1, pl.INT32)",
        _FENCE,
        "pl.system.barrier(pipe=pl.PipeType.ALL)",
        "pl.system.cacheinvalid(data, [1, 64], [0, 0])",
        _SYNC,
        f"if n > 0:\n    {_CLEAN}",
        f"for i in pl.range(n):\n    {_CLEAN}",
        f"for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):\n    {_CLEAN}",
        "ctx = pld.get_comm_ctx(remote)",
        "pld.system.wait(signal=remote, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Ge)",
    ],
)
def test_entry_stops_at_first_effect_or_control_flow(ascend_backend, boundary):
    before = f"row = pl.cast(0, pl.INT32)\n{boundary}\n{_CLEAN}\n{_READ}"
    _check_comm_body(before, f"{_CLEAN}\n{before}", runtime=passes.RuntimeKind.HOST_BUILD_GRAPH)


@pytest.mark.parametrize("mode", ["HARD", "SOFT"])
@pytest.mark.parametrize("core_type", ["AIV", "AIC", "MIX"])
def test_syncall_scalar_publication_and_partial_write_acquire(mode, core_type):
    args = ", gm_workspace=ws, used_cores=4" if mode == "SOFT" else ""
    barrier = f"pl.system.syncall(mode=pl.SyncAllMode.{mode}, core_type=pl.KernelType.{core_type}{args})"
    before = f"if n == 0:\n    {_WRITE}\n{barrier}\n{_LOAD}\n{_WRITE}\n{_READ}"
    expected = f"if n == 0:\n    {_WRITE}\n{_RELEASE}\n{barrier}\n{_LOAD}\n{_CLEAN}\n{_WRITE}\n{_READ}"
    _check_comm_body(before, expected, function_type="InCore" if core_type == "MIX" else core_type)


@pytest.mark.parametrize("space", [None, "Vec", "Acc"])
@pytest.mark.parametrize("manual_fence", [False, True])
def test_syncall_tile_store_uses_one_fence(space, manual_fence):
    kwarg = f", target_memory=pl.MemorySpace.{space}" if space else ""
    store = f"tile = pl.tile.create([1, 64], dtype=pl.INT32{kwarg})\n{_STORE}"
    barrier = _SYNC.replace("AIV", "AIC") if space == "Acc" else _SYNC
    tail = f"{barrier}\n{barrier}"
    manual = f"{_FENCE}\n" if manual_fence else ""
    _check_comm_body(
        f"{store}\n{manual}{tail}",
        f"{store}\n{_FENCE}\n{tail}",
        function_type="AIC" if space == "Acc" else "AIV",
    )


@pytest.mark.parametrize(
    "manual, missing",
    [
        (_RELEASE, ""),
        (_CLEAN, _FENCE),
        (f"{_CLEAN}\n{_LOAD}", _FENCE),
        (_FENCE, _RELEASE),
        ("pl.system.cacheinvalid(comm_acquire=True)", _RELEASE),
        (f"pl.system.cacheinvalid(data, [1, 64], [0, 0])\n{_FENCE}", _RELEASE),
    ],
)
def test_syncall_reuses_manual_markers(manual, missing):
    before = f"{_WRITE}\n{manual}\n{_SYNC}\n{_CLEAN}\n{_READ}"
    expected = before.replace(_SYNC, f"{missing}\n{_SYNC}") if missing else before
    _check_comm_body(before, expected)


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("writes", [False, True])
def test_soft_syncall_mte_loop_has_no_cache_maintenance(ascend_backend, writes):
    barrier = "pl.system.syncall(mode=pl.SyncAllMode.SOFT, gm_workspace=ws, used_cores=n)"
    work = f"{_LOAD}\n{_STORE}" if writes else _LOAD
    body = f"{barrier}\n{work}"
    expected = f"{_FENCE}\n{body}" if writes else body
    _check_comm_body(
        f"for i in pl.range(n):\n{indent(body, '    ')}",
        f"for i in pl.range(n):\n{indent(expected, '    ')}",
        runtime=passes.RuntimeKind.HOST_BUILD_GRAPH,
    )


def test_syncall_joins_distinct_write_channels():
    branch = f"{_LOAD}\nif n > 0:\n    {_STORE}\nelse:\n    {_WRITE}"
    _check_comm_body(f"{branch}\n{_SYNC}", f"{branch}\n{_RELEASE}\n{_SYNC}")


@pytest.mark.parametrize("exit_stmt", ["break", "continue", "return"])
def test_syncall_publish_on_loop_edges(exit_stmt):
    # A continue can reach either barrier. A break reaches only the outer
    # barrier, and a return reaches neither.
    body = f"{_SYNC}\nif n > 1:\n    {_WRITE}\n    {exit_stmt}"
    inner = f"{_RELEASE}\n{_SYNC}" if exit_stmt == "continue" else _SYNC
    expected_body = f"{inner}\nif n > 1:\n    {_CLEAN}\n    {_WRITE}\n    {exit_stmt}"
    outer = _SYNC if exit_stmt == "return" else f"{_RELEASE}\n{_SYNC}"
    _check_comm_body(
        f"for i in pl.range(n):\n{indent(body, '    ')}\n{_SYNC}",
        f"for i in pl.range(n):\n{indent(expected_body, '    ')}\n{outer}",
    )


def test_syncall_while_acquires_before_condition_on_both_back_edges():
    loop = "while pl.read(data, [0, 0]) > 0:"
    _check_comm_body(
        f"{loop}\n    {_SYNC}\n    if n > 0:\n        continue",
        f"{loop}\n    {_SYNC}\n    if n > 0:\n        {_CLEAN}\n        continue\n    {_CLEAN}",
    )


@pytest.mark.parametrize("bound,hoist", [("4", True), ("n", False)])
def test_syncall_acquire_at_guaranteed_consumer(bound, hoist):
    loop = f"for i in pl.range({bound}):"
    expected = f"{_CLEAN}\n{loop}\n    {_READ}" if hoist else f"{loop}\n    {_CLEAN}\n    {_READ}"
    _check_comm_body(f"{_SYNC}\n{loop}\n    {_READ}", f"{_SYNC}\n{expected}")


def test_syncall_acquire_reuses_manual_invalidate_inside_positive_trip_loop():
    before = f"{_SYNC}\nfor i in pl.range(4):\n    {_CLEAN}\n{_READ}"
    _check_comm_body(before, before)


def test_syncall_reads_soft_participant_count_before_starting_next_acquire():
    soft = "pl.system.syncall(mode=pl.SyncAllMode.SOFT, gm_workspace=ws, used_cores=pl.read(data, [0, 0]))"
    _check_comm_body(f"{_SYNC}\n{soft}\n{_READ}", f"{_SYNC}\n{_CLEAN}\n{soft}\n{_CLEAN}\n{_READ}")


def test_syncall_acquire_before_branch_yield():
    result = "value = pl.yield_(pl.read(data, [0, 0]))"
    branch = f"{_SYNC}\nif n > 0:\n    {result}\nelse:\n    value = pl.yield_(n)"
    _check_comm_body(branch, branch.replace(result, f"{_CLEAN}\n    {result}"))


@pytest.mark.parametrize(
    "transfer",
    [
        "pld.tile.remote_store(tile, target=remote, peer=1, offsets=[0, 0])",
        "pld.tile.put(remote, 1, data, tile)",
        "pld.tensor.put(remote, 1, data)",
        "pld.tile.get(data, 1, remote, tile)",
        "pld.tensor.get(data, 1, remote)",
    ],
)
def test_syncall_publishes_distributed_dma_once(transfer):
    setup = f"{_LOAD}\n{transfer}"
    _check_comm_body(f"{setup}\n{_SYNC}", f"{setup}\n{_FENCE}\n{_SYNC}")


@pytest.mark.parametrize(
    "ascend_backend,gm_pipe",
    [(backend.BackendType.Ascend910, True), (backend.BackendType.Ascend950, False)],
    indirect=["ascend_backend"],
)
@pytest.mark.parametrize("direction", ["aic", "aiv"])
def test_syncall_publishes_gm_backed_pipe_push(ascend_backend, gm_pipe, direction):
    source_space, core = ("Acc", "AIC") if direction == "aiv" else ("Vec", "AIV")
    push = (
        f"tile = pl.tile.create([16, 16], dtype=pl.FP32, target_memory=pl.Mem.{source_space})\n"
        f"pl.tile.tpush_to_{direction}(tile, split=0)"
    )
    barrier = "pl.system.syncall(core_type=pl.KernelType.MIX)"
    expected = f"{push}\n{_FENCE}\n{barrier}" if gm_pipe else f"{push}\n{barrier}"
    _check_comm_body(f"{push}\n{barrier}", expected, function_type=core)


def test_syncall_skippable_scope_preserves_pending_write():
    scope = "for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):"
    before = f"{_WRITE}\n{scope}\n    {_CLEAN}\n    {_FENCE}\n{_SYNC}"
    _check_comm_body(before, before.replace(_SYNC, f"{_RELEASE}\n{_SYNC}"))


def test_syncall_reg_scope_with_only_ub_writes():
    region = (
        "tile = pl.tile.create([64], dtype=pl.INT32, target_memory=pl.Mem.Vec)\n"
        "with pl.reg_scope():\n"
        "    vec = pl.reg.load(tile, lanes=64)\n    out = pl.reg.store(tile, value=vec)"
    )
    before = f"{_SYNC}\n{region}\n{_SYNC}"
    _check_comm_body(before, before)


def test_syncall_evaluates_writing_operand_before_release():
    source = """
@pl.program
class Kernel:
    @pl.function(type=pl.FunctionType.AIV)
    def count(self, ws: pl.Tensor[[16], pl.INT32]) -> pl.Scalar[pl.INT32]:
        return pl.read(ws, [0])

    @pl.function(type=pl.FunctionType.AIV)
    def main(self, ws: pl.Tensor[[16], pl.INT32]):
"""
    sync = "pl.system.syncall(mode=pl.SyncAllMode.SOFT, gm_workspace=ws, used_cores="
    # The caller cannot rely on count being read-only. Its call must execute
    # before the clean and fence, even when the pass runs before FlattenCallExpr.
    before = f"{_SYNC}\n{sync}self.count(ws))"
    expected = f"{_SYNC}\n{_CLEAN}\nused = self.count(ws)\n{_RELEASE}\n{sync}used)"
    with passes.PassContext([], runtime=passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER):
        after = passes.insert_comm_fence()(pl.parse_program(source + indent(before, " " * 8)))
        ir.assert_structural_equal(after, pl.parse_program(source + indent(expected, " " * 8)))
        ir.assert_structural_equal(passes.insert_comm_fence()(after), after)


@pytest.mark.parametrize("gm", [False, True])
def test_syncall_simt_launch_checks_writable_storage(gm):
    storage = "pl.Tensor[[8, 8], pl.FP32]" if gm else "pl.Tile[[8, 8], pl.FP32, pl.Mem.Vec]"
    source = f"""
@pl.program
class Kernel:
    @pl.function(type=pl.FunctionType.SIMT)
    def update(self, dst: pl.InOut[{storage}]):
        pl.simt.store(dst, (0, 0), pl.const(9.0, pl.FP32))

    @pl.function(type=pl.FunctionType.AIV)
    def main(self, dst: {storage}):
        updated = pl.simt.launch(self.update, dst, block_dims=(64, 1, 1), result_param_indices=(0,))
"""
    before = pl.parse_program(source + indent(_SYNC, " " * 8))
    expected_tail = f"{_RELEASE}\n{_SYNC}" if gm else _SYNC
    with passes.PassContext([], runtime=passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER):
        after = passes.insert_comm_fence()(before)
        ir.assert_structural_equal(after, pl.parse_program(source + indent(expected_tail, " " * 8)))
        ir.assert_structural_equal(passes.insert_comm_fence()(after), after)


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

    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        after = passes.insert_comm_fence()(program([opaque, clean(), fence()]))
        ir.assert_structural_equal(after, program([clean(), opaque, clean(), fence()]))
        ir.assert_structural_equal(passes.insert_comm_fence()(after), after)

    with passes.PassContext([], runtime=passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER):
        after = passes.insert_comm_fence()(program([sync(), opaque, sync()]))
        ir.assert_structural_equal(after, program([sync(), clean(), opaque, clean(), fence(), sync()]))
        ir.assert_structural_equal(passes.insert_comm_fence()(after), after)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
