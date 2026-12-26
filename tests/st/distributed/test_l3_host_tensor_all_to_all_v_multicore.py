# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L3 ST: HOST-orchestrated ``pld.tensor.all_to_all_v`` with ``core_num > 1``.

RFC #2521 K2. The entry derives the admitted block count
``B = CalAllToAllVBlocks(P, L)`` from the rank count and the requested
``core_num = L``, rejects a signal narrower than ``B``, and launches exactly
``B`` blocks with ``require_sync_start``. This ST is the on-device counterpart
of the unit tests, which only assert the *generated source text* of that
derivation.

What each case proves, and what it does not:

* **Correctness under ``B > 1``** — the personalised exchange still produces the
  right rank-ordered result when more than one block participates. This is the
  main regression barrier: the barrier is addressed per block
  (``peer * stride + block_idx``), so a broken lane scheme hangs or mis-syncs.
* **Every admitted block finished** — after the call each rank reads back the
  ``B`` signal lanes it used and asserts they are all zero. The kernel's credit
  epilogue drops both of a call's credits (one ``AtomicAdd(-2)`` per lane), so a
  lane at zero proves the block owning it started *and* completed its epilogue.
* **Signal reuse across calls** — two back-to-back calls through ONE signal at
  ``B > 1``. Stale credits from round 1 would let round 2's barrier pass
  spuriously and the receive would read peers' data too early, which the output
  check catches. Each round carries a distinct value offset so a stale round-1
  result cannot match its golden.
* **``stride < B`` is rejected before launch** — the negative case. Requesting
  ``L`` that maps to more blocks than the signal is wide must fail explicitly
  rather than hang or silently under-deliver.

Two further cases close RFC #2521 §13.3's observability ask from the device log:

* **The three quantities are reported** —
  ``test_reports_requested_admitted_and_active_lanes`` asserts the entry's one
  ``LOG_TIMING`` line per call, carrying ``requested_core_num=L`` /
  ``launched_core_num=B`` / ``active_lanes=min(B, stride)``.
* **The submit width is ``B``, never ``L``, and over-capacity is atomic** —
  ``test_rejects_over_capacity_admission`` asks for a ``B`` above the device's
  AIV count with ``L != B``, and asserts the runtime's own submit-time message:
  ``require_sync_start block_num=B > limit=<aiv_count>`` with the platform's
  ``REQUIRE_SYNC_START_INVALID`` code (100301 on A2/A3, 7 on A5).
  That is the width the runtime was about to launch, and the failure happens *at
  submit*, before any block is admitted.

``dep_gen``'s ``tasks[].block_num`` is **not** a surface for the width: on this
rail's submit path it records the default ``1`` regardless of the launch spec, so
the evidence above comes from the runtime's submit-time check instead.

ST coverage: P=2 and P=4 (skips when fewer devices are available).
``p2-l6-b6-ragged-k3`` additionally pins the RFC #2521 32-byte interior boundary
rule on device: with K=3 its one-row split would start a lane at byte 88 under an
element-count split, i.e. mid-cache-line - only the aligned `SplitAligned` split
keeps every non-empty lane's TPUT 32-byte aligned.
"""

import functools
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from harness import st
from pypto.runtime import RunConfig

SIZE = 64
MAX_RECV = 4


def _admitted_blocks(n_ranks: int, core_num: int) -> int:
    """RFC #2521 frozen item #3's mapping, mirrored here for the expectations.

    Kept as an independent restatement of ``CalAllToAllVBlocks`` so a case's
    expected block count does not come from the code under test.
    """
    if n_ranks <= 0 or core_num <= 0:
        raise ValueError(f"need positive P and L, got P={n_ranks}, L={core_num}")
    return core_num if core_num < n_ranks else (core_num // n_ranks) * n_ranks


def _build_host_all_to_all_v_multicore_reuse_program(
    n_ranks: int,
    max_recv: int,
    core_num: int,
    signal_stride: int,
):
    """Two straight-line ``all_to_all_v`` calls sharing ONE signal, at ``B > 1``.

    The two calls live in a single HOST orchestration, over the same
    ``stage`` / ``data`` / ``signal`` / ``counts`` / ``recv`` windows, so round 2
    meets whatever credits round 1 left behind. Two separate ``compiled(...)``
    invocations cannot test that: each builds and tears down its own worker and
    re-runs window allocation, so no state survives to leak.

    The rounds are written out rather than looped — the HOST rail rejects a
    collective nested in a ``for``/``while`` — and every window is re-bound
    (``pld.window(...)`` again over the same buffer) before each use, because the
    InOut-use discipline kills a variable once a user function has consumed it
    as ``Out``.

    Unlike the single-round program this one does **not** read the signal back.
    The multicore allreduce reuse ST documents why: a ``TWAIT(Eq 0)`` between
    dispatches can observe a stale cached lane. Output correctness is the
    definitive proof anyway — if the per-lane epilogue fails to drop round 1's
    credits, round 2's barrier passes spuriously and reads peers' data before it
    lands, so round 2's payload will not match its golden.
    """
    nr = n_ranks
    mr = max_recv
    total = nr * mr
    cores = core_num
    stride = signal_stride

    @pl.jit.incore
    def stage_step(
        inp: pl.Tensor[[total, SIZE], pl.FP32],
        stage: pl.Out[pld.DistributedTensor[[total, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[total, SIZE], pl.FP32]:
        for row in pl.range(total):
            chunk = pl.load(inp, [row, 0], [1, SIZE])
            stage = pl.store(chunk, [row, 0], stage)
        return stage

    @pl.jit
    def stage_orch(
        inp: pl.Tensor[[total, SIZE], pl.FP32],
        stage: pl.Out[pld.DistributedTensor[[total, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[total, SIZE], pl.FP32]:
        return stage_step(inp, stage)

    @pl.jit.incore
    def fill_counts_step(
        counts_row: pl.Tensor[[nr, 1], pl.INT32],
        counts: pl.Out[pld.DistributedTensor[[nr, 1], pl.INT32]],
    ) -> pld.DistributedTensor[[nr, 1], pl.INT32]:
        for d in pl.range(nr):
            v = pl.read(counts_row, [d, 0])
            pl.write(counts, [d, 0], v)
        return counts

    @pl.jit
    def fill_counts_orch(
        counts_row: pl.Tensor[[nr, 1], pl.INT32],
        counts: pl.Out[pld.DistributedTensor[[nr, 1], pl.INT32]],
    ) -> pld.DistributedTensor[[nr, 1], pl.INT32]:
        return fill_counts_step(counts_row, counts)

    @pl.jit.incore
    def consume_step(
        data: pld.DistributedTensor[[total, SIZE], pl.FP32],
        recv_counts: pld.DistributedTensor[[nr, 1], pl.INT32],
        out: pl.Out[pl.Tensor[[total, SIZE], pl.FP32]],
        recv_out: pl.Out[pl.Tensor[[nr, 1], pl.INT32]],
    ) -> tuple[pl.Tensor[[total, SIZE], pl.FP32], pl.Tensor[[nr, 1], pl.INT32]]:
        # Same partition-the-slot discipline as the single-round program: a
        # pl.Out tensor is write-only on the device, so every row must be
        # written or it returns undefined memory instead of window content.
        for src in pl.range(nr):
            n_rows_i32 = pl.read(recv_counts, [src, 0])
            pl.write(recv_out, [src, 0], n_rows_i32)
            n_rows = pl.cast(n_rows_i32, pl.INDEX)
            base = src * mr
            for r in pl.range(n_rows):
                flat_row = base + r
                chunk = pl.load(data, [flat_row, 0], [1, SIZE])
                out = pl.store(chunk, [flat_row, 0], out)
            for r in pl.range(n_rows, mr):
                flat_row = base + r
                chunk = pl.load(data, [flat_row, 0], [1, SIZE])
                out = pl.store(chunk, [flat_row, 0], out)
        return out, recv_out

    @pl.jit
    def consume_orch(
        data: pld.DistributedTensor[[total, SIZE], pl.FP32],
        recv_counts: pld.DistributedTensor[[nr, 1], pl.INT32],
        out: pl.Out[pl.Tensor[[total, SIZE], pl.FP32]],
        recv_out: pl.Out[pl.Tensor[[nr, 1], pl.INT32]],
    ) -> tuple[pl.Tensor[[total, SIZE], pl.FP32], pl.Tensor[[nr, 1], pl.INT32]]:
        return consume_step(data, recv_counts, out, recv_out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[2, nr, total, SIZE], pl.FP32],
        send_counts: pl.Tensor[[nr, nr, 1], pl.INT32],
        outputs: pl.Out[pl.Tensor[[2, nr, total, SIZE], pl.FP32]],
        recv_outputs: pl.Out[pl.Tensor[[2, nr, nr, 1], pl.INT32]],
    ) -> tuple[pl.Tensor[[2, nr, total, SIZE], pl.FP32], pl.Tensor[[2, nr, nr, 1], pl.INT32]]:
        input_buf = pld.alloc_window_buffer(total * SIZE * pl.FP32.get_byte())
        data_buf = pld.alloc_window_buffer(total * SIZE * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(nr * stride * pl.INT32.get_byte())
        counts_buf = pld.alloc_window_buffer(nr * pl.INT32.get_byte())
        recv_buf = pld.alloc_window_buffer(nr * pl.INT32.get_byte())

        for r in pl.range(pld.world_size()):
            counts = pld.window(counts_buf, [nr, 1], dtype=pl.INT32)
            fill_counts_orch(send_counts[r], counts, device=r)

        # Round 1.
        for r in pl.range(pld.world_size()):
            stage = pld.window(input_buf, [total, SIZE], dtype=pl.FP32)
            stage_orch(inputs[0, r], stage, device=r)
        stage = pld.window(input_buf, [total, SIZE], dtype=pl.FP32)
        data = pld.window(data_buf, [total, SIZE], dtype=pl.FP32)
        signal = pld.window(signal_buf, [nr, stride], dtype=pl.INT32)
        counts = pld.window(counts_buf, [nr, 1], dtype=pl.INT32)
        recv = pld.window(recv_buf, [nr, 1], dtype=pl.INT32)
        data = pld.tensor.all_to_all_v(stage, data, signal, counts, recv, core_num=cores)
        for r in pl.range(pld.world_size()):
            (_out, _recv), read_done = pl.submit(
                consume_orch, data, recv, outputs[0, r], recv_outputs[0, r], worker=r
            )
            # The next collective can write this rank's data and receive counts
            # only after its local consumer has finished reading both windows.
            stage = pld.window(input_buf, [total, SIZE], dtype=pl.FP32)
            _stage, _staged = pl.submit(stage_orch, inputs[1, r], stage, worker=r, deps=[read_done])

        # Round 2 — the SAME signal, never reset. Stale credits from round 1
        # would let this call's barrier fall through early.
        stage = pld.window(input_buf, [total, SIZE], dtype=pl.FP32)
        data = pld.window(data_buf, [total, SIZE], dtype=pl.FP32)
        signal = pld.window(signal_buf, [nr, stride], dtype=pl.INT32)
        counts = pld.window(counts_buf, [nr, 1], dtype=pl.INT32)
        recv = pld.window(recv_buf, [nr, 1], dtype=pl.INT32)
        data = pld.tensor.all_to_all_v(stage, data, signal, counts, recv, core_num=cores)
        for r in pl.range(pld.world_size()):
            consume_orch(data, recv, outputs[1, r], recv_outputs[1, r], device=r)

        return outputs, recv_outputs

    return host_orch


def _build_host_all_to_all_v_multicore_program(
    n_ranks: int,
    max_recv: int,
    core_num: int,
    signal_stride: int,
):
    """Build an N-rank HOST-orchestrated ``all_to_all_v`` program at ``core_num`` blocks."""
    nr = n_ranks
    mr = max_recv
    total = nr * mr
    cores = core_num
    stride = signal_stride
    # A [nr, stride] INT32 tile.load fails ptoas 32-byte row alignment whenever
    # `stride * 4` is not a multiple of 32 (stride=2 is 8 bytes), so stage the
    # readback to a padded column count and bound it with valid_shape — the same
    # idiom the multicore allreduce ST uses for its signal readback.
    signal_stage_cols = ((signal_stride + 7) // 8) * 8
    # The lanes the kernel actually uses: `active_blocks = min(block_num, stride)`
    # with `block_num == B` and `stride >= B`, so exactly B.
    admitted = _admitted_blocks(nr, cores)
    # The signal row is `stride` wide, so the readback may only wait on lanes the
    # row actually has. `stride >= admitted` in every case the entry admits, but
    # test_rejects_signal_stride_below_admitted_blocks builds this program with
    # `stride < admitted` on purpose: without the clamp that case would address
    # past the end of its own peer row and into the next peer's counters. It is
    # masked today only because the entry aborts the dispatch before consume
    # runs, so the clamp is what keeps that negative test failing cleanly rather
    # than corrupting the window if the entry's stride reject ever regresses.
    waited_lanes = min(admitted, signal_stride)

    @pl.jit.incore
    def stage_step(
        inp: pl.Tensor[[total, SIZE], pl.FP32],
        stage: pl.Out[pld.DistributedTensor[[total, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[total, SIZE], pl.FP32]:
        for row in pl.range(total):
            chunk = pl.load(inp, [row, 0], [1, SIZE])
            stage = pl.store(chunk, [row, 0], stage)
        return stage

    @pl.jit
    def stage_orch(
        inp: pl.Tensor[[total, SIZE], pl.FP32],
        stage: pl.Out[pld.DistributedTensor[[total, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[total, SIZE], pl.FP32]:
        return stage_step(inp, stage)

    @pl.jit.incore
    def fill_counts_step(
        counts_row: pl.Tensor[[nr, 1], pl.INT32],
        counts: pl.Out[pld.DistributedTensor[[nr, 1], pl.INT32]],
    ) -> pld.DistributedTensor[[nr, 1], pl.INT32]:
        # Scalar read/write — a [1,1] INT32 tile.load/store fails ptoas
        # 32-byte row alignment (4 bytes); same pitfall the InCore
        # all_to_all_v intrinsic ST avoids for recv_counts.
        for d in pl.range(nr):
            v = pl.read(counts_row, [d, 0])
            pl.write(counts, [d, 0], v)
        return counts

    @pl.jit
    def fill_counts_orch(
        counts_row: pl.Tensor[[nr, 1], pl.INT32],
        counts: pl.Out[pld.DistributedTensor[[nr, 1], pl.INT32]],
    ) -> pld.DistributedTensor[[nr, 1], pl.INT32]:
        return fill_counts_step(counts_row, counts)

    @pl.jit.incore
    def consume_step(
        data: pld.DistributedTensor[[total, SIZE], pl.FP32],
        recv_counts: pld.DistributedTensor[[nr, 1], pl.INT32],
        signal: pld.DistributedTensor[[nr, stride], pl.INT32],
        out: pl.Out[pl.Tensor[[total, SIZE], pl.FP32]],
        recv_out: pl.Out[pl.Tensor[[nr, 1], pl.INT32]],
        signal_out: pl.Out[pl.Tensor[[nr, stride], pl.INT32]],
    ) -> None:
        # Two loops whose row ranges partition each sender's slot, so every
        # row of the window reaches `out` exactly once and `out` ends up
        # FULLY written. That matters: a `pl.Out` tensor is write-only on
        # the device (the host buffer is never uploaded), so a row the
        # kernel skipped would come back as undefined memory rather than as
        # window content — and the host-side tail check would be inspecting
        # that, not the window.
        #   [base, base + recv_counts[src])       valid -- checked vs golden
        #   [base + recv_counts[src], base + mr)  tail  -- bounded-transfer check
        for src in pl.range(nr):
            n_rows_i32 = pl.read(recv_counts, [src, 0])
            pl.write(recv_out, [src, 0], n_rows_i32)
            n_rows = pl.cast(n_rows_i32, pl.INDEX)
            base = src * mr
            for r in pl.range(n_rows):
                flat_row = base + r
                chunk = pl.load(data, [flat_row, 0], [1, SIZE])
                out = pl.store(chunk, [flat_row, 0], out)
            for r in pl.range(n_rows, mr):
                flat_row = base + r
                chunk = pl.load(data, [flat_row, 0], [1, SIZE])
                out = pl.store(chunk, [flat_row, 0], out)

        # The kernel's credit epilogue drops both credits each admitted
        # block took on its own lane, so a used lane reads back zero once
        # that block has completed. Lanes >= admitted were never touched by
        # the kernel, so they read back zero as well — which is why the
        # host-side assertion covers the used lanes only and cannot, on its
        # own, distinguish B from L blocks.
        # TWAIT performs the cache invalidation required for a reliable
        # device-side observation of a lane another rank wrote.
        ctx = pld.get_comm_ctx(signal)
        my_rank = pld.rank(ctx)
        for peer in pl.range(nr):
            if peer != my_rank:
                for lane in pl.range(waited_lanes):
                    pld.system.wait(
                        signal=signal,
                        offsets=[peer, lane],
                        expected=0,
                        cmp=pld.WaitCmp.Eq,
                    )

        signal_values = pl.load(
            signal,
            [0, 0],
            [nr, signal_stage_cols],
            valid_shape=[nr, stride],
        )
        pl.store(signal_values, [0, 0], signal_out)

    @pl.jit
    def consume_orch(
        data: pld.DistributedTensor[[total, SIZE], pl.FP32],
        recv_counts: pld.DistributedTensor[[nr, 1], pl.INT32],
        signal: pld.DistributedTensor[[nr, stride], pl.INT32],
        out: pl.Out[pl.Tensor[[total, SIZE], pl.FP32]],
        recv_out: pl.Out[pl.Tensor[[nr, 1], pl.INT32]],
        signal_out: pl.Out[pl.Tensor[[nr, stride], pl.INT32]],
    ) -> None:
        consume_step(data, recv_counts, signal, out, recv_out, signal_out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[nr, total, SIZE], pl.FP32],
        send_counts: pl.Tensor[[nr, nr, 1], pl.INT32],
        outputs: pl.Out[pl.Tensor[[nr, total, SIZE], pl.FP32]],
        recv_outputs: pl.Out[pl.Tensor[[nr, nr, 1], pl.INT32]],
        signal_outputs: pl.Out[pl.Tensor[[nr, nr, stride], pl.INT32]],
    ) -> None:
        input_buf = pld.alloc_window_buffer(total * SIZE * pl.FP32.get_byte())
        data_buf = pld.alloc_window_buffer(total * SIZE * pl.FP32.get_byte())
        # One INT32 per (peer, admitted block); stride >= B is what the
        # entry validates before it launches.
        signal_buf = pld.alloc_window_buffer(nr * stride * pl.INT32.get_byte())
        # Peers pull ONE word per rank from this window (scalar ld_dev read),
        # so the [NR, 1] INT32 vector is the whole requirement — no fixed-
        # width TLOAD unit set.
        counts_buf = pld.alloc_window_buffer(nr * pl.INT32.get_byte())
        recv_buf = pld.alloc_window_buffer(nr * pl.INT32.get_byte())

        for r in pl.range(pld.world_size()):
            stage = pld.window(input_buf, [total, SIZE], dtype=pl.FP32)
            stage_orch(inputs[r], stage, device=r)

        for r in pl.range(pld.world_size()):
            counts = pld.window(counts_buf, [nr, 1], dtype=pl.INT32)
            fill_counts_orch(send_counts[r], counts, device=r)

        stage = pld.window(input_buf, [total, SIZE], dtype=pl.FP32)
        data = pld.window(data_buf, [total, SIZE], dtype=pl.FP32)
        signal = pld.window(signal_buf, [nr, stride], dtype=pl.INT32)
        counts = pld.window(counts_buf, [nr, 1], dtype=pl.INT32)
        recv = pld.window(recv_buf, [nr, 1], dtype=pl.INT32)
        data = pld.tensor.all_to_all_v(stage, data, signal, counts, recv, core_num=cores)

        for r in pl.range(pld.world_size()):
            consume_orch(data, recv, signal, outputs[r], recv_outputs[r], signal_outputs[r], device=r)

    return host_orch


def _make_inputs(n_ranks: int, max_recv: int, round_offset: float = 0.0) -> torch.Tensor:
    """Rank r sends to dest d: rows ``dest*mr + k`` carrying ``r*1000 + d*100 + k*10 + j%10``.

    Same golden formula as the single-block HOST ST, offset per round so a stale
    earlier round cannot match the current round's expectation.
    """
    nr = n_ranks
    mr = max_recv
    total = nr * mr
    inputs = torch.zeros((nr, total, SIZE), dtype=torch.float32)
    for r in range(nr):
        for d in range(nr):
            n_rows = nr - d
            base = d * mr
            for k in range(n_rows):
                for j in range(SIZE):
                    inputs[r, base + k, j] = round_offset + float(r * 1000 + d * 100 + k * 10 + j % 10)
    return inputs


def _make_reuse_inputs(n_ranks: int, max_recv: int, rounds: int) -> torch.Tensor:
    return torch.stack([_make_inputs(n_ranks, max_recv, round_offset=rd * 10000.0) for rd in range(rounds)])


def _make_send_counts(n_ranks: int) -> torch.Tensor:
    """Rank r sends ``nr - d`` rows to destination d — variable, runtime-dependent."""
    nr = n_ranks
    send_counts = torch.zeros((nr, nr, 1), dtype=torch.int32)
    for r in range(nr):
        for d in range(nr):
            send_counts[r, d, 0] = nr - d
    return send_counts


def _compute_single_round_golden(
    inputs: torch.Tensor, send_counts: torch.Tensor, signal_outputs: torch.Tensor, mr: int
) -> dict[str, torch.Tensor]:
    nr = inputs.shape[0]
    expected_out = torch.zeros_like(inputs)
    expected_recv = torch.zeros_like(send_counts)
    for rank in range(nr):
        for src in range(nr):
            n_rows = int(send_counts[src, rank, 0].item())
            expected_recv[rank, src, 0] = n_rows
            base = src * mr
            for k in range(n_rows):
                expected_out[rank, base + k, :] = inputs[src, rank * mr + k, :]
    return {
        "outputs": expected_out,
        "recv_outputs": expected_recv,
        "signal_outputs": torch.zeros_like(signal_outputs),
    }


def _compute_reuse_golden(
    inputs: torch.Tensor, send_counts: torch.Tensor, mr: int
) -> dict[str, torch.Tensor]:
    rounds, nr = inputs.shape[0], inputs.shape[1]
    expected_out = torch.zeros_like(inputs)
    expected_recv = torch.zeros((rounds, nr, nr, 1), dtype=torch.int32)
    for rd in range(rounds):
        for rank in range(nr):
            for src in range(nr):
                n_rows = int(send_counts[src, rank, 0].item())
                expected_recv[rd, rank, src, 0] = n_rows
                base = src * mr
                for k in range(n_rows):
                    expected_out[rd, rank, base + k, :] = inputs[rd, src, rank * mr + k, :]
    return {"outputs": expected_out, "recv_outputs": expected_recv}


def _make_mc_comparator(
    nr: int, mr: int, core_num: int, signal_stride: int
) -> Callable[[dict[str, torch.Tensor], dict[str, torch.Tensor]], None]:
    admitted = _admitted_blocks(nr, core_num)
    label = f"P={nr} L={core_num} B={admitted} stride={signal_stride}"

    def _compare(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]) -> None:
        outputs = actual["outputs"]
        recv_outputs = actual["recv_outputs"]
        signal_outputs = actual["signal_outputs"]
        exp_outputs = expected["outputs"]
        exp_recv = expected["recv_outputs"]

        for rank in range(nr):
            for src in range(nr):
                n_rows = int(exp_recv[rank, src, 0].item())
                assert int(recv_outputs[rank, src, 0].item()) == n_rows, (
                    f"{label}: rank={rank} src={src}: recv_counts="
                    f"{int(recv_outputs[rank, src, 0].item())} != expected={n_rows}"
                )
                base = src * mr
                for k in range(n_rows):
                    expected_row = exp_outputs[rank, base + k, :]
                    got_row = outputs[rank, base + k, :]
                    assert torch.allclose(got_row, expected_row, atol=1e-5), (
                        f"{label}: rank={rank} src={src} row={k}: "
                        f"max diff = {(got_row - expected_row).abs().max().item()}"
                    )

        # Every lane the kernel used must be back to zero: the credit epilogue
        # drops both credits per lane, so zero proves the owning block started
        # and completed. Lanes >= admitted are untouched and read zero too, so
        # this asserts the used range only.
        for rank in range(nr):
            for peer in range(nr):
                if peer == rank:
                    continue
                used = signal_outputs[rank, peer, :admitted]
                assert torch.all(used == 0), (
                    f"{label}: receiver={rank} sender={peer} lane not self-cleared: "
                    f"got {signal_outputs[rank, peer].tolist()}"
                )

    return _compare


def _make_reuse_comparator(
    nr: int, mr: int, core_num: int, signal_stride: int, rounds: int = 2
) -> Callable[[dict[str, torch.Tensor], dict[str, torch.Tensor]], None]:
    admitted = _admitted_blocks(nr, core_num)
    label = f"reuse P={nr} L={core_num} B={admitted} stride={signal_stride}"

    def _compare(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]) -> None:
        outputs = actual["outputs"]
        recv_outputs = actual["recv_outputs"]
        exp_outputs = expected["outputs"]
        exp_recv = expected["recv_outputs"]
        for rd in range(rounds):
            for rank in range(nr):
                for src in range(nr):
                    n_rows = int(exp_recv[rd, rank, src, 0].item())
                    assert int(recv_outputs[rd, rank, src, 0].item()) == n_rows, (
                        f"{label} round {rd}: rank={rank} src={src}: recv_counts="
                        f"{int(recv_outputs[rd, rank, src, 0].item())}, expected {n_rows}"
                    )
                    base = src * mr
                    for k in range(n_rows):
                        expected_row = exp_outputs[rd, rank, base + k, :]
                        got_row = outputs[rd, rank, base + k, :]
                        assert torch.allclose(got_row, expected_row, atol=1e-5), (
                            f"{label} round {rd}: rank={rank} src={src} row={k}: "
                            f"got {got_row[:4]}, expected {expected_row[:4]}"
                        )

    return _compare


def _snapshot_logs() -> tuple[Path | None, dict[Path, int]]:
    """Snapshot the exported device-log dir (``ASCEND_PROCESS_LOG_PATH``), if any.

    The ST runner exports one, so the DFX lines below are checkable on hardware;
    without it the cases fall back to whatever non-log evidence they have. Each
    file's current size is recorded, not just its path, so a log file that an
    earlier case in the same process already created still contributes the lines
    this case appended to it.
    """
    root = os.environ.get("ASCEND_PROCESS_LOG_PATH")
    if not root or not Path(root).is_dir():
        return None, {}
    base = Path(root)
    return base, {path: path.stat().st_size for path in base.rglob("*.log")}


def _new_log_lines(root: Path | None, before: dict[Path, int]) -> list[str]:
    """Every line written into the device-log dir since ``before`` was taken."""
    if root is None:
        return []
    lines: list[str] = []
    for path in sorted(root.rglob("*.log")):
        with path.open("rb") as stream:
            stream.seek(before.get(path, 0))
            lines.extend(stream.read().decode(errors="ignore").splitlines())
    return lines


_CASE_META: dict[str, tuple[int, int, int]] = {}


def _make_mc_case(n_ranks: int, core_num: int, signal_stride: int, name_suffix: str) -> st.Case:
    mr = MAX_RECV
    total = n_ranks * mr
    case_name = f"l3_host_all_to_all_v_mc_{name_suffix}"
    _CASE_META[case_name] = (n_ranks, core_num, signal_stride)
    return st.case(
        functools.partial(_build_host_all_to_all_v_multicore_program, n_ranks, mr, core_num, signal_stride),
        name=case_name,
        inputs={
            "inputs": st.tensor(
                (n_ranks, total, SIZE), pl.FP32, init=functools.partial(_make_inputs, n_ranks, mr)
            ),
            "send_counts": st.tensor(
                (n_ranks, n_ranks, 1), pl.INT32, init=functools.partial(_make_send_counts, n_ranks)
            ),
            "outputs": st.zeros((n_ranks, total, SIZE), pl.FP32),
            "recv_outputs": st.zeros((n_ranks, n_ranks, 1), pl.INT32),
            "signal_outputs": st.zeros((n_ranks, n_ranks, signal_stride), pl.INT32),
        },
        golden=lambda t, m=mr: _compute_single_round_golden(
            t["inputs"], t["send_counts"], t["signal_outputs"], m
        ),
        compare=_make_mc_comparator(n_ranks, mr, core_num, signal_stride),
    )


def _make_mc_reuse_param(n_ranks: int, core_num: int, signal_stride: int, param_id: str) -> Any:
    rounds = 2
    mr = MAX_RECV
    total = n_ranks * mr
    safe_id = param_id.replace("-", "_")
    return pytest.param(
        st.case(
            functools.partial(
                _build_host_all_to_all_v_multicore_reuse_program, n_ranks, mr, core_num, signal_stride
            ),
            name=f"l3_host_all_to_all_v_mc_{safe_id}",
            inputs={
                "inputs": st.tensor(
                    (rounds, n_ranks, total, SIZE),
                    pl.FP32,
                    init=functools.partial(_make_reuse_inputs, n_ranks, mr, rounds),
                ),
                "send_counts": st.tensor(
                    (n_ranks, n_ranks, 1), pl.INT32, init=functools.partial(_make_send_counts, n_ranks)
                ),
                "outputs": st.zeros((rounds, n_ranks, total, SIZE), pl.FP32),
                "recv_outputs": st.zeros((rounds, n_ranks, n_ranks, 1), pl.INT32),
            },
            golden=lambda t, m=mr: _compute_reuse_golden(t["inputs"], t["send_counts"], m),
            compare=_make_reuse_comparator(n_ranks, mr, core_num, signal_stride, rounds),
        ),
        marks=pytest.mark.multi_card(n_ranks),
        id=param_id,
    )


_CASE_P2_L2_B2 = _make_mc_case(2, 2, 2, "p2_l2_b2_equals_p")
_CASE_P2_L5_B4 = _make_mc_case(2, 5, 4, "p2_l5_b4_greater_than_p")
_CASE_P2_L6_B6 = _make_mc_case(2, 6, 6, "p2_l6_b6_ragged_k3")
_CASE_P4_L2_B2 = _make_mc_case(4, 2, 2, "p4_l2_b2_less_than_p")
_CASE_P4_L10_B8 = _make_mc_case(4, 10, 8, "p4_l10_b8_greater_than_p")
_CASE_P2_L2_S3 = _make_mc_case(2, 2, 3, "p2_l2_b2_stride_wider_than_b")


def _make_stage1_only_param(n_ranks: int, core_num: int, signal_stride: int, param_id: str) -> Any:
    safe_id = param_id.replace("-", "_")
    case_name = f"l3_host_all_to_all_v_mc_{safe_id}"
    _CASE_META[case_name] = (n_ranks, core_num, signal_stride)
    return pytest.param(
        st.case(
            functools.partial(
                _build_host_all_to_all_v_multicore_program, n_ranks, MAX_RECV, core_num, signal_stride
            ),
            name=case_name,
        ),
        marks=pytest.mark.multi_card(n_ranks),
        id=param_id,
    )


class TestL3HostTensorAllToAllVMulticore:
    """L3 distributed runtime: HOST ``all_to_all_v`` with ``core_num > 1`` (RFC #2521 K2)."""

    @st.cases(
        pytest.param(_CASE_P2_L2_B2, marks=pytest.mark.multi_card(2), id="p2-l2-b2-equals-p"),
        pytest.param(_CASE_P2_L5_B4, marks=pytest.mark.multi_card(2), id="p2-l5-b4-greater-than-p"),
        pytest.param(_CASE_P2_L6_B6, marks=pytest.mark.multi_card(2), id="p2-l6-b6-ragged-k3"),
        pytest.param(_CASE_P4_L2_B2, marks=pytest.mark.multi_card(4), id="p4-l2-b2-less-than-p"),
        pytest.param(_CASE_P4_L10_B8, marks=pytest.mark.multi_card(4), id="p4-l10-b8-greater-than-p"),
        pytest.param(_CASE_P2_L2_S3, marks=pytest.mark.multi_card(2), id="p2-l2-b2-stride-wider-than-b"),
    )
    def test_multicore_output_and_used_lanes(self, case_run):
        """Correct exchange at ``B > 1``, plus every used lane self-cleared to zero."""
        case_run.assert_passed()

    @st.cases(
        _make_mc_reuse_param(2, 5, 4, "reuse-p2-l5-b4"),
        _make_mc_reuse_param(4, 10, 8, "reuse-p4-l10-b8"),
    )
    def test_multicore_signal_reuse(self, case_run):
        """Two back-to-back collectives through ONE signal at ``B > 1``."""
        case_run.assert_passed()

    @pytest.mark.stages("compile")
    @st.cases(
        _make_stage1_only_param(4, 10, 4, "p4-l10-b8-stride4-too-narrow"),
        _make_stage1_only_param(2, 5, 2, "p2-l5-b4-stride2-too-narrow"),
    )
    def test_rejects_signal_stride_below_admitted_blocks(self, case_run, test_config):
        """A signal narrower than ``B`` must fail before launch, not hang.

        Frozen item #9's completion criterion: ``signal stride < B`` is rejected
        before launch. The check lives in the generated entry, which reports a
        fatal runtime argument error and submits no AIV task — so the failure
        surfaces from the dispatch rather than as a hang or as wrong output.
        """
        case_run.assert_passed()
        nr, core_num, signal_stride = _CASE_META[case_run.case.name]
        mr = MAX_RECV
        total = nr * mr
        admitted = _admitted_blocks(nr, core_num)
        assert signal_stride < admitted, "case is malformed: stride must be too narrow for B"

        compiled = case_run.compiled
        inputs = _make_inputs(nr, mr)
        send_counts = _make_send_counts(nr)
        outputs = torch.zeros((nr, total, SIZE), dtype=torch.float32)
        recv_outputs = torch.zeros((nr, nr, 1), dtype=torch.int32)
        signal_outputs = torch.zeros((nr, nr, signal_stride), dtype=torch.int32)

        with pytest.raises(RuntimeError):
            compiled(
                inputs,
                send_counts,
                outputs,
                recv_outputs,
                signal_outputs,
                config=RunConfig(platform=test_config.platform),
            )

    @pytest.mark.stages("compile")
    @st.cases(
        pytest.param(_CASE_P2_L5_B4, marks=pytest.mark.multi_card(2), id="p2-l5-b4"),
        pytest.param(_CASE_P4_L10_B8, marks=pytest.mark.multi_card(4), id="p4-l10-b8"),
        pytest.param(_CASE_P2_L2_S3, marks=pytest.mark.multi_card(2), id="p2-l2-b2-stride-wider-than-b"),
    )
    def test_reports_requested_admitted_and_active_lanes(self, case_run, test_config):
        """RFC #2521 §13.3: ``L``, ``B`` and the active lane count are observable.

        The entry is the single ``L -> B`` site, so it reports all three quantities
        on one ``LOG_TIMING`` line per call. Asserted from the device log rather
        than from the generated source, so the check covers the runtime's log sink
        wiring too. ``active_lanes`` is ``min(B, stride)`` — the kernel's own
        ``active_blocks`` under the launch contract (``block_num == B``; an
        over-capacity request is rejected at submit, see the case below).
        """
        case_run.assert_passed()
        nr, core_num, signal_stride = _CASE_META[case_run.case.name]
        mr = MAX_RECV
        total = nr * mr
        admitted = _admitted_blocks(nr, core_num)
        active = min(admitted, signal_stride)
        label = f"dfx P={nr} L={core_num} B={admitted} stride={signal_stride}"

        compiled = case_run.compiled
        inputs = _make_inputs(nr, mr)
        send_counts = _make_send_counts(nr)
        outputs = torch.zeros((nr, total, SIZE), dtype=torch.float32)
        recv_outputs = torch.zeros((nr, nr, 1), dtype=torch.int32)
        signal_outputs = torch.zeros((nr, nr, signal_stride), dtype=torch.int32)

        log_root, before = _snapshot_logs()
        compiled(
            inputs,
            send_counts,
            outputs,
            recv_outputs,
            signal_outputs,
            config=RunConfig(platform=test_config.platform),
        )
        lines = _new_log_lines(log_root, before)
        if log_root is None:
            pytest.skip("no ASCEND_PROCESS_LOG_PATH exported: the entry's DFX line cannot be read")

        expected = (
            f"requested_core_num={core_num} launched_core_num={admitted} active_lanes={active} nranks={nr}"
        )
        assert any(expected in line for line in lines), (
            f"{label}: no entry DFX line carrying '{expected}' among {len(lines)} new log line(s)"
        )

    @pytest.mark.stages("compile")
    @st.cases(_make_stage1_only_param(2, 51, 50, "p2-l51-b50-over-capacity"))
    def test_rejects_over_capacity_admission(self, case_run, test_config):
        """``B`` above the device's AIV count fails at submit, never partially starts.

        K2 §11.2's *"failure to admit ``B`` atomically raises rather than partially
        starting"* criterion, and — because the runtime prints the width it is about
        to launch — the *"launches only ``B``, never ``L``"* criterion with it.
        """
        case_run.assert_passed()
        nr, core_num, signal_stride = _CASE_META[case_run.case.name]
        mr = MAX_RECV
        total = nr * mr
        admitted = _admitted_blocks(nr, core_num)
        assert signal_stride >= admitted, "case is malformed: our own stride check must pass"
        label = f"over-capacity P={nr} L={core_num} B={admitted}"

        compiled = case_run.compiled
        inputs = _make_inputs(nr, mr)
        send_counts = _make_send_counts(nr)
        outputs = torch.zeros((nr, total, SIZE), dtype=torch.float32)
        recv_outputs = torch.zeros((nr, nr, 1), dtype=torch.int32)
        signal_outputs = torch.zeros((nr, nr, signal_stride), dtype=torch.int32)

        log_root, before = _snapshot_logs()
        code = 100301 if test_config.platform in ("a2a3", "a2a3sim") else 7
        match = rf"failed with code -{code}\b" if test_config.platform.endswith("sim") else None
        with pytest.raises(RuntimeError, match=match):
            compiled(
                inputs,
                send_counts,
                outputs,
                recv_outputs,
                signal_outputs,
                config=RunConfig(platform=test_config.platform),
            )

        if log_root is None or test_config.platform.endswith("sim"):
            return  # Only hardware publishes the DFX records to the exported device log directory.

        lines = _new_log_lines(log_root, before)
        fatal = f"FATAL(code={code})"
        assert any(fatal in line and "require_sync_start" in line for line in lines), (
            f"{label}: no '{fatal} ... require_sync_start' line among {len(lines)} new log line(s)"
        )
        assert any(f"require_sync_start block_num={admitted} > limit=" in line for line in lines), (
            f"{label}: the rejected width is not B={admitted}; "
            f"expected 'require_sync_start block_num={admitted} > limit='"
        )
        assert not any(f"block_num={core_num}" in line for line in lines), (
            f"{label}: the runtime saw L={core_num} as a launch width"
        )
        expected = (
            f"requested_core_num={core_num} launched_core_num={admitted} "
            f"active_lanes={min(admitted, signal_stride)} nranks={nr}"
        )
        assert any(expected in line for line in lines), f"{label}: no entry DFX line carrying '{expected}'"


if __name__ == "__main__":
    pytest.main([__file__, "-v", *sys.argv[1:]])
