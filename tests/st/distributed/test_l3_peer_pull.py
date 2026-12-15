# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise ring pulls with repeated self-slot reuse and rank-ordered FP32 sums."""

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from pypto import ir
from pypto.backend import BackendType
from pypto.ir import DistributedCompiledProgram, DistributedConfig
from pypto.runtime import ExecutionMode

EPOCHS = 128
WIDTH = 32
SIGNAL_PITCH = 8  # One 32-byte slot per rank and phase.


def build_peer_pull(nranks: int, store_cache: pl.CachePolicy) -> ir.Program:
    @pl.program
    class PeerPull:
        @pl.function(type=pl.FunctionType.InCore)
        def exchange(
            self,
            src: pl.Tensor[[EPOCHS, WIDTH], pl.FP32],
            window: pl.InOut[pld.DistributedTensor[[1, WIDTH], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[2 * nranks, SIGNAL_PITCH], pl.INT32]],
            received: pl.Out[pl.Tensor[[EPOCHS * nranks, WIDTH], pl.FP32]],
            sums: pl.Out[pl.Tensor[[EPOCHS, WIDTH], pl.FP32]],
        ):
            ctx = pld.get_comm_ctx(window)
            rank = pld.rank(ctx)
            size = pld.nranks(ctx)
            for epoch in pl.range(EPOCHS):
                generation = pl.cast(epoch + 1, pl.INT32)
                local = pl.load(src, [epoch, 0], [1, WIDTH])
                window = pl.tile.store(local, [0, 0], window, cache=store_cache)
                for step in pl.range(1, size):
                    peer = pld.ring_peer(rank, step, size)
                    # Different senders can share a 64-byte scalar cache line.
                    # Atomic increments let each sender publish its own counter
                    # without a dirty line overwriting another sender's slot.
                    pld.system.notify(signal, peer, [rank, 0], 1, op=pld.NotifyOp.AtomicAdd)

                base = epoch * nranks
                received = pl.store(local, [base + rank, 0], received)
                for step in pl.range(1, size):
                    peer = pld.ring_peer(rank, step, size)
                    pld.system.wait(signal, [peer, 0], generation, cmp=pld.WaitCmp.Ge)
                    tile = pld.tile.peer_pull(window, peer, [0, 0], [1, WIDTH])
                    received = pl.store(tile, [base + peer, 0], received)

                # Retire the staging stores before reading the rows back for reduction.
                pl.system.fence()
                acc = pl.load(received, [base, 0], [1, WIDTH])
                for logical_rank in pl.range(1, size):
                    row = pl.load(received, [base + logical_rank, 0], [1, WIDTH])
                    acc = pl.add(acc, row)
                sums = pl.store(acc, [epoch, 0], sums)

                # A second generation counter prevents an early publisher from
                # reusing its window while another rank still reads this epoch.
                for step in pl.range(1, size):
                    peer = pld.ring_peer(rank, step, size)
                    pld.system.notify(signal, peer, [nranks + rank, 0], 1, op=pld.NotifyOp.AtomicAdd)
                for peer in pl.range(size):
                    if peer != rank:
                        pld.system.wait(signal, [nranks + peer, 0], generation, cmp=pld.WaitCmp.Ge)

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(
            self,
            src: pl.Tensor[[EPOCHS, WIDTH], pl.FP32],
            window: pl.InOut[pld.DistributedTensor[[1, WIDTH], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[2 * nranks, SIGNAL_PITCH], pl.INT32]],
            received: pl.Out[pl.Tensor[[EPOCHS * nranks, WIDTH], pl.FP32]],
            sums: pl.Out[pl.Tensor[[EPOCHS, WIDTH], pl.FP32]],
        ):
            self.exchange(src, window, signal, received, sums)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(
            self,
            inputs: pl.Tensor[[nranks, EPOCHS, WIDTH], pl.FP32],
            received: pl.Out[pl.Tensor[[nranks, EPOCHS * nranks, WIDTH], pl.FP32]],
            sums: pl.Out[pl.Tensor[[nranks, EPOCHS, WIDTH], pl.FP32]],
        ):
            data_buf = pld.alloc_window_buffer(WIDTH * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(2 * nranks * SIGNAL_PITCH * pl.INT32.get_byte())
            for rank in pl.range(pld.world_size()):
                window = pld.window(data_buf, [1, WIDTH], dtype=pl.FP32)
                signal = pld.window(signal_buf, [2 * nranks, SIGNAL_PITCH], dtype=pl.INT32)
                self.chip(inputs[rank], window, signal, received[rank], sums[rank], device=rank)

    return PeerPull


def check_peer_pull(compiled: DistributedCompiledProgram, nranks: int) -> None:
    src = torch.arange(nranks * EPOCHS * WIDTH, dtype=torch.float32).view(nranks, EPOCHS, WIDTH)
    # The first two ranks lose low bits when added, so rank-rotated sums can
    # differ. Vary the low bits in every epoch to detect stale peer loads.
    src[0] = float(2**24) + (src[0] % 32) * 2
    src[1] = (src[1] % 63) + 1
    src[2:nranks] -= float(2**24)
    expected_rows = src.transpose(0, 1).reshape(-1, WIDTH)
    expected_sum = src[0].clone()
    for rank in range(1, nranks):
        expected_sum.add_(src[rank])

    received = torch.full((nranks, EPOCHS * nranks, WIDTH), torch.nan).share_memory_()
    sums = torch.full((nranks, EPOCHS, WIDTH), torch.nan).share_memory_()
    src.share_memory_()
    with compiled.prepare(persistent=True, l2_transport="mailbox") as run:
        for _ in range(3):
            received.fill_(torch.nan)
            sums.fill_(torch.nan)
            run(src, received, sums)
            for rank in range(nranks):
                assert torch.equal(received[rank].view(torch.int32), expected_rows.view(torch.int32)), rank
                assert torch.equal(sums[rank].view(torch.int32), expected_sum.view(torch.int32)), rank


@pytest.mark.parametrize("nranks", [2, 4])
@pytest.mark.parametrize("store_cache", [pl.CachePolicy.DEFAULT, pl.CachePolicy.NOT_ALLOC_CLEAN])
def test_peer_pull(test_config, device_ids, nranks, store_cache):
    if test_config.platform not in ("a5", "a5sim") or len(device_ids) < nranks:
        pytest.skip(f"peer pull requires {nranks} A5 devices")
    mode = ExecutionMode.SIM if test_config.platform.endswith("sim") else ExecutionMode.ONBOARD
    compiled = ir.compile(
        build_peer_pull(nranks, store_cache),
        backend_type=BackendType.Ascend950,
        execution_mode=mode,
        distributed_config=DistributedConfig(device_ids=device_ids[:nranks], num_sub_workers=0),
    )
    assert isinstance(compiled, DistributedCompiledProgram)
    check_peer_pull(compiled, nranks)
