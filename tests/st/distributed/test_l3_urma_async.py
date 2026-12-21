# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L3 distributed st: asynchronous URMA put/get — task-dependency completion.

V1 completion is owned by the enclosing task: returning from ``put_async`` /
``get_async`` does not mean the data has moved. A later task consumes the
destination as ``In``, and that task dependency is the ordering point.

One exchange covers both directions. Each rank fills its own row in ``src`` and
``data``, pushes the ``data`` row into every peer (PUT), overwrites its local
``data`` row only after the transfer task has retired, then pulls every peer's
``src`` row into ``recv`` (GET) and copies both windows to host-visible output.
The overwrite makes an early release observable: if the PUT task were released
at its in-core finish, the peer would receive the overwritten bytes. The local
row therefore carries the overwrite value while the peer rows carry the first
value; the golden reflects both.

The reduced cases pin the transfer stages: ``test_put_only`` runs one PUT per
peer with a minimal notification handshake, and
``test_put_get_no_handshake`` runs PUT and GET together with no notification.
Both keep the program small enough to attribute a device fault to a single
stage.

**Hardware.** The generated helper includes ``backend/urma/urma_completion_kernel.h``,
which exists only for A5 (Ascend 950) silicon; there is no simulator backend.
Run on A5 TMR with two or four cards:

    pytest tests/st/distributed/test_l3_urma_async.py -v \
        --platform=a5 --device=0,1

Compiled with CANN 9.1.0; record the runtime and pypto commits with the result.
This hardware acceptance suite skips under ``--codegen-only``; compiler-only
coverage lives in ``tests/ut/codegen/distributed/``. A skip on a non-A5 host or
in codegen-only mode is not evidence of runtime correctness.
"""

import functools
import json
import os
import sys
from pathlib import Path

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from harness import st
from pypto.ir import DistributedCompiledProgram, DistributedConfig
from pypto.runtime import RunConfig

pytestmark = pytest.mark.skipif(
    "config.getoption('--codegen-only')",
    reason="URMA async hardware acceptance requires device execution",
)

SIZE = 4096
REPEATS = 3


def _rank_inputs(n_ranks: int, *, round_index: int = 0) -> torch.Tensor:
    """Rank r fills only its own row: input[r, r, j] = base + r*1000 + j."""
    inputs = torch.zeros((n_ranks, n_ranks, SIZE), dtype=torch.float32)
    base = round_index * 10000
    for r in range(n_ranks):
        inputs[r, r, :] = torch.arange(SIZE, dtype=torch.float32) + base + r * 1000
    return inputs


def _expected_exchange(n_ranks: int, *, round_index: int = 0) -> torch.Tensor:
    """Every rank ends with every row: out[rank, d, j] = base + d*1000 + j."""
    base = round_index * 10000
    d = torch.arange(n_ranks, dtype=torch.float32).view(1, -1, 1)
    j = torch.arange(SIZE, dtype=torch.float32).view(1, 1, -1)
    return (d * 1000 + j + base).expand(n_ranks, n_ranks, SIZE).contiguous()


def _expected_put(n_ranks: int, *, round_index: int = 0) -> torch.Tensor:
    """Peer rows keep v1; the local row was overwritten with v2 after completion."""
    expected = _expected_exchange(n_ranks, round_index=round_index)
    overwritten = _expected_exchange(n_ranks, round_index=round_index + 1)
    for r in range(n_ranks):
        expected[r, r, :] = overwritten[r, r, :]
    return expected


def _build_urma_exchange(n_ranks: int):
    """Build the host orchestrator; the kernels are shared by every case."""

    @pl.jit.incore
    def fill_src(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        src: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(src)
        my_rank = pld.rank(ctx)
        row = pl.load(inp, [my_rank, 0], [1, SIZE])
        return pl.store(row, [my_rank, 0], src)

    @pl.jit.incore
    def stage_put(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(data)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        row = pl.load(inp, [my_rank, 0], [1, SIZE])
        data = pl.store(row, [my_rank, 0], data)
        for peer in pl.range(nranks):
            if peer != my_rank:
                pld.tensor.put_async(
                    data,
                    peer=peer,
                    src=data,
                    dst_offsets=[my_rank, 0],
                    src_offsets=[my_rank, 0],
                    shape=[1, SIZE],
                    engine=pld.CommEngine.URMA,
                )
        return data

    @pl.jit.incore
    def overwrite_after_completion(
        inp2: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(data)
        my_rank = pld.rank(ctx)
        row = pl.load(inp2, [my_rank, 0], [1, SIZE])
        return pl.store(row, [my_rank, 0], data)

    @pl.jit.incore
    def announce(
        src: pld.DistributedTensor[[n_ranks, SIZE], pl.FP32],
        data: pld.DistributedTensor[[n_ranks, SIZE], pl.FP32],
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
    ) -> pld.DistributedTensor[[n_ranks, 1], pl.INT32]:
        # `src` is unused: passing the filled window makes this task depend on
        # fill_src, so the notification cannot reach a peer before this rank
        # publishes its own source row.
        ctx = pld.get_comm_ctx(signal)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        for peer in pl.range(nranks):
            if peer != my_rank:
                pld.system.notify(
                    signal,
                    peer=peer,
                    offsets=[my_rank, 0],
                    value=1,
                    op=pld.NotifyOp.Set,
                )
        return signal

    @pl.jit.incore
    def await_peers(
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
    ) -> pld.DistributedTensor[[n_ranks, 1], pl.INT32]:
        ctx = pld.get_comm_ctx(signal)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        for peer in pl.range(nranks):
            if peer != my_rank:
                pld.system.wait(
                    signal=signal,
                    offsets=[peer, 0],
                    expected=1,
                    cmp=pld.WaitCmp.Ge,
                )
        return signal

    @pl.jit.incore
    def fetch(
        src: pld.DistributedTensor[[n_ranks, SIZE], pl.FP32],
        signal: pld.DistributedTensor[[n_ranks, 1], pl.INT32],
        recv: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(recv)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        own = pl.load(src, [my_rank, 0], [1, SIZE])
        recv = pl.store(own, [my_rank, 0], recv)
        for peer in pl.range(nranks):
            if peer != my_rank:
                pld.tensor.get_async(
                    recv,
                    peer=peer,
                    src=src,
                    dst_offsets=[peer, 0],
                    src_offsets=[peer, 0],
                    shape=[1, SIZE],
                    engine=pld.CommEngine.URMA,
                )
        return recv

    @pl.jit.incore
    def readback_put(
        data: pld.DistributedTensor[[n_ranks, SIZE], pl.FP32],
        signal: pld.DistributedTensor[[n_ranks, 1], pl.INT32],
        out: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pl.Tensor[[n_ranks, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(data)
        for row in pl.range(pld.nranks(ctx)):
            chunk = pl.load(data, [row, 0], [1, SIZE])
            out = pl.store(chunk, [row, 0], out)
        return out

    @pl.jit.incore
    def readback_get(
        recv: pld.DistributedTensor[[n_ranks, SIZE], pl.FP32],
        signal: pld.DistributedTensor[[n_ranks, 1], pl.INT32],
        out: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pl.Tensor[[n_ranks, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(recv)
        for row in pl.range(pld.nranks(ctx)):
            chunk = pl.load(recv, [row, 0], [1, SIZE])
            # Mixed compute after completion: the read is only valid once the
            # GET task has retired.
            value = pl.add(chunk, 1.0)
            out = pl.store(value, [row, 0], out)
        return out

    @pl.jit
    def chip_orch(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        inp2: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
        src: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
        recv: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
        out_put: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
        out_get: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
    ) -> None:
        filled = fill_src(inp, src)
        staged = stage_put(inp, data)
        # Ordered after stage_put's completion by the InOut -> In dependency.
        overwritten = overwrite_after_completion(inp2, staged)
        announced = announce(filled, overwritten, signal)
        waited = await_peers(announced)
        fetched = fetch(filled, waited, recv)
        readback_put(overwritten, waited, out_put)
        readback_get(fetched, waited, out_get)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32],
        inputs2: pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32],
        outputs_put: pl.Out[pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]],
        outputs_get: pl.Out[pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]],
    ) -> None:
        data_buf = pld.alloc_window_buffer(n_ranks * SIZE * pl.FP32.get_byte())
        src_buf = pld.alloc_window_buffer(n_ranks * SIZE * pl.FP32.get_byte())
        recv_buf = pld.alloc_window_buffer(n_ranks * SIZE * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(n_ranks * pl.INT32.get_byte())
        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [n_ranks, SIZE], dtype=pl.FP32)
            src = pld.window(src_buf, [n_ranks, SIZE], dtype=pl.FP32)
            recv = pld.window(recv_buf, [n_ranks, SIZE], dtype=pl.FP32)
            sig = pld.window(signal_buf, [n_ranks, 1], dtype=pl.INT32)
            chip_orch(inputs[r], inputs2[r], data, src, recv, sig, outputs_put[r], outputs_get[r], device=r)

    return host_orch


def _build_put_only(n_ranks: int):
    """Build the canonical FP32 PUT-only exchange."""
    return _build_put_only_typed(n_ranks, pl.FP32)


def _build_put_get_no_handshake(n_ranks: int):
    """PUT and GET in one program without a cross-rank notification.

    Both readbacks are ordered after this rank's own PUT, but nothing orders
    them after the peers' fills or incoming PUTs. Only each rank's local row
    is deterministic in either result; the handshake cases check peer rows.
    """

    @pl.jit.incore
    def publish(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(data)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        row = pl.load(inp, [my_rank, 0], [1, SIZE])
        data = pl.store(row, [my_rank, 0], data)
        for peer in pl.range(nranks):
            if peer != my_rank:
                pld.tensor.put_async(
                    data,
                    peer=peer,
                    src=data,
                    dst_offsets=[my_rank, 0],
                    src_offsets=[my_rank, 0],
                    shape=[1, SIZE],
                    engine=pld.CommEngine.URMA,
                )
        return data

    @pl.jit.incore
    def fetch(
        data: pld.DistributedTensor[[n_ranks, SIZE], pl.FP32],
        recv: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(recv)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        own = pl.load(data, [my_rank, 0], [1, SIZE])
        recv = pl.store(own, [my_rank, 0], recv)
        for peer in pl.range(nranks):
            if peer != my_rank:
                pld.tensor.get_async(
                    recv,
                    peer=peer,
                    src=data,
                    dst_offsets=[peer, 0],
                    src_offsets=[peer, 0],
                    shape=[1, SIZE],
                    engine=pld.CommEngine.URMA,
                )
        return recv

    @pl.jit.incore
    def readback(
        window: pld.DistributedTensor[[n_ranks, SIZE], pl.FP32],
        out: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pl.Tensor[[n_ranks, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(window)
        for row in pl.range(pld.nranks(ctx)):
            chunk = pl.load(window, [row, 0], [1, SIZE])
            out = pl.store(chunk, [row, 0], out)
        return out

    @pl.jit
    def chip_orch(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
        recv: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
        out_put: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
        out_get: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
    ) -> None:
        published = publish(inp, data)
        fetched = fetch(published, recv)
        readback(published, out_put)
        readback(fetched, out_get)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32],
        outputs_put: pl.Out[pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]],
        outputs_get: pl.Out[pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]],
    ) -> None:
        data_buf = pld.alloc_window_buffer(n_ranks * SIZE * pl.FP32.get_byte())
        recv_buf = pld.alloc_window_buffer(n_ranks * SIZE * pl.FP32.get_byte())
        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [n_ranks, SIZE], dtype=pl.FP32)
            recv = pld.window(recv_buf, [n_ranks, SIZE], dtype=pl.FP32)
            chip_orch(inputs[r], data, recv, outputs_put[r], outputs_get[r], device=r)

    return host_orch


def _execute(test_config: RunConfig, compiled, n_ranks: int, round_index: int):
    inputs = _rank_inputs(n_ranks, round_index=round_index)
    inputs2 = _rank_inputs(n_ranks, round_index=round_index + 1)
    outputs_put = torch.zeros((n_ranks, n_ranks, SIZE), dtype=torch.float32)
    outputs_get = torch.zeros((n_ranks, n_ranks, SIZE), dtype=torch.float32)
    compiled(
        inputs,
        inputs2,
        outputs_put,
        outputs_get,
        config=RunConfig(platform=test_config.platform),
    )
    return outputs_put, outputs_get


def _build_put_only_typed(n_ranks: int, dtype):
    """PUT-only exchange in an arbitrary element type.

    Mirrors the FP32 ladder with a single transfer set, so a second dtype can
    be checked without a second full exchange.
    """

    @pl.jit.incore
    def publish(
        inp: pl.Tensor[[n_ranks, SIZE], dtype],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], dtype]],
    ) -> pld.DistributedTensor[[n_ranks, SIZE], dtype]:
        ctx = pld.get_comm_ctx(data)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        row = pl.load(inp, [my_rank, 0], [1, SIZE])
        data = pl.store(row, [my_rank, 0], data)
        for peer in pl.range(nranks):
            if peer != my_rank:
                pld.tensor.put_async(
                    data,
                    peer=peer,
                    src=data,
                    dst_offsets=[my_rank, 0],
                    src_offsets=[my_rank, 0],
                    shape=[1, SIZE],
                    engine=pld.CommEngine.URMA,
                )
        return data

    @pl.jit.incore
    def announce(
        data: pld.DistributedTensor[[n_ranks, SIZE], dtype],
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
    ) -> pld.DistributedTensor[[n_ranks, 1], pl.INT32]:
        ctx = pld.get_comm_ctx(signal)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        for peer in pl.range(nranks):
            if peer != my_rank:
                pld.system.notify(
                    signal,
                    peer=peer,
                    offsets=[my_rank, 0],
                    value=1,
                    op=pld.NotifyOp.Set,
                )
        return signal

    @pl.jit.incore
    def await_peers(
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
    ) -> pld.DistributedTensor[[n_ranks, 1], pl.INT32]:
        ctx = pld.get_comm_ctx(signal)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        for peer in pl.range(nranks):
            if peer != my_rank:
                pld.system.wait(
                    signal=signal,
                    offsets=[peer, 0],
                    expected=1,
                    cmp=pld.WaitCmp.Ge,
                )
        return signal

    @pl.jit.incore
    def readback(
        data: pld.DistributedTensor[[n_ranks, SIZE], dtype],
        signal: pld.DistributedTensor[[n_ranks, 1], pl.INT32],
        out: pl.Out[pl.Tensor[[n_ranks, SIZE], dtype]],
    ) -> pl.Tensor[[n_ranks, SIZE], dtype]:
        ctx = pld.get_comm_ctx(data)
        for row in pl.range(pld.nranks(ctx)):
            chunk = pl.load(data, [row, 0], [1, SIZE])
            out = pl.store(chunk, [row, 0], out)
        return out

    @pl.jit
    def chip_orch(
        inp: pl.Tensor[[n_ranks, SIZE], dtype],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], dtype]],
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
        out: pl.Out[pl.Tensor[[n_ranks, SIZE], dtype]],
    ) -> None:
        published = publish(inp, data)
        announced = announce(published, signal)
        waited = await_peers(announced)
        readback(published, waited, out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[n_ranks, n_ranks, SIZE], dtype],
        outputs: pl.Out[pl.Tensor[[n_ranks, n_ranks, SIZE], dtype]],
    ) -> pl.Tensor[[n_ranks, n_ranks, SIZE], dtype]:
        data_buf = pld.alloc_window_buffer(n_ranks * SIZE * dtype.get_byte())
        signal_buf = pld.alloc_window_buffer(n_ranks * pl.INT32.get_byte())
        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [n_ranks, SIZE], dtype=dtype)
            sig = pld.window(signal_buf, [n_ranks, 1], dtype=pl.INT32)
            chip_orch(inputs[r], data, sig, outputs[r], device=r)
        return outputs

    return host_orch


def _build_bad_peer(n_ranks: int):
    """A PUT whose peer is the domain's own rank count, which is out of range."""

    @pl.jit.incore
    def publish(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(data)
        my_rank = pld.rank(ctx)
        row = pl.load(inp, [my_rank, 0], [1, SIZE])
        data = pl.store(row, [my_rank, 0], data)
        pld.tensor.put_async(
            data,
            peer=pld.nranks(ctx),
            src=data,
            dst_offsets=[my_rank, 0],
            src_offsets=[my_rank, 0],
            shape=[1, SIZE],
            engine=pld.CommEngine.URMA,
        )
        return data

    @pl.jit
    def chip_orch(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
        out: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
    ) -> None:
        publish(inp, data)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32],
        outputs: pl.Out[pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]],
    ) -> pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]:
        data_buf = pld.alloc_window_buffer(n_ranks * SIZE * pl.FP32.get_byte())
        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [n_ranks, SIZE], dtype=pl.FP32)
            chip_orch(inputs[r], data, outputs[r], device=r)
        return outputs

    return host_orch


def _build_undersized_window(n_ranks: int):
    """A window view whose backing allocation is four bytes short."""

    @pl.jit.incore
    def publish(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]:
        return data

    @pl.jit
    def chip_orch(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
        out: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
    ) -> None:
        publish(inp, data)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32],
        outputs: pl.Out[pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]],
    ) -> pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]:
        data_buf = pld.alloc_window_buffer(n_ranks * SIZE * pl.FP32.get_byte() - 4)
        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [n_ranks, SIZE], dtype=pl.FP32)
            chip_orch(inputs[r], data, outputs[r], device=r)
        return outputs

    return host_orch


def _build_out_of_range(n_ranks: int):
    """A PUT whose runtime column offset lands past the tensor's own extent."""

    @pl.jit.incore
    def publish(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(data)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        row = pl.load(inp, [my_rank, 0], [1, SIZE])
        data = pl.store(row, [my_rank, 0], data)
        # nranks * SIZE is one full row past the last valid column.
        col = nranks * SIZE
        pld.tensor.put_async(
            data,
            peer=1 - my_rank,
            src=data,
            dst_offsets=[my_rank, 0],
            src_offsets=[0, col],
            shape=[1, SIZE],
            engine=pld.CommEngine.URMA,
        )
        return data

    @pl.jit
    def chip_orch(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
        out: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
    ) -> None:
        publish(inp, data)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32],
        outputs: pl.Out[pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]],
    ) -> pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]:
        data_buf = pld.alloc_window_buffer(n_ranks * SIZE * pl.FP32.get_byte())
        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [n_ranks, SIZE], dtype=pl.FP32)
            chip_orch(inputs[r], data, outputs[r], device=r)
        return outputs

    return host_orch


def _invalid_chip_orch(n_ranks: int, publish):
    """Wrap a single publish kernel as the chip orchestrator."""

    @pl.jit
    def chip_orch(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
        out: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
    ) -> None:
        publish(inp, data)

    return chip_orch


def _invalid_host_orch(n_ranks: int, chip_orch):
    """Host orchestrator for a one-window rejection program."""

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32],
        outputs: pl.Out[pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]],
    ) -> pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]:
        data_buf = pld.alloc_window_buffer(n_ranks * SIZE * pl.FP32.get_byte())
        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [n_ranks, SIZE], dtype=pl.FP32)
            chip_orch(inputs[r], data, outputs[r], device=r)
        return outputs

    return host_orch


def _build_self_peer(n_ranks: int):
    """A PUT whose peer is the issuing rank."""

    @pl.jit.incore
    def publish(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(data)
        my_rank = pld.rank(ctx)
        row = pl.load(inp, [my_rank, 0], [1, SIZE])
        data = pl.store(row, [my_rank, 0], data)
        pld.tensor.put_async(
            data,
            peer=my_rank,
            src=data,
            dst_offsets=[my_rank, 0],
            src_offsets=[my_rank, 0],
            shape=[1, SIZE],
            engine=pld.CommEngine.URMA,
        )
        return data

    return _invalid_host_orch(n_ranks, _invalid_chip_orch(n_ranks, publish))


def _build_tile_self_peer(n_ranks: int, *, use_get: bool):
    """A tile-level PUT (`pypto_urma_gather_put`) or GET (`pypto_urma_scatter_get`)
    whose peer is the issuing rank.

    `pypto_urma_gather_put`'s guard checked `peer < 0 || peer >= rankNum` but
    never `peer == rankId`, unlike `pypto_urma_transfer_impl` (the tensor
    adapter, see `_build_self_peer` above). `pypto_urma_scatter_get` (merged
    #3572) had the identical pre-existing gap.
    """

    @pl.jit.incore
    def publish(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(data)
        my_rank = pld.rank(ctx)
        session = pld.system.make_session(ctx)
        row = pl.load(inp, [my_rank, 0], [1, SIZE])
        data = pl.store(row, [my_rank, 0], data)
        src = pl.tensor.view(data, [1, SIZE], offsets=[my_rank, 0])
        dst = pl.tensor.view(data, [1, SIZE], offsets=[my_rank, 0])
        if use_get:
            _after, event = pld.tile.get_async(dst, my_rank, src, session)
        else:
            _after, event = pld.tile.put_async(dst, my_rank, src, session)
        pld.system.defer_wait_event(event, session)
        return data

    return _invalid_host_orch(n_ranks, _invalid_chip_orch(n_ranks, publish))


def _build_tile_session_reuse(n_ranks: int):
    """Gather-PUT one row to two peers with one reusable session and two deferrals."""

    @pl.jit.incore
    def publish(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]:
        data_ctx = pld.get_comm_ctx(data)
        rank = pld.rank(data_ctx)
        row = pl.load(inp, [rank, 0], [1, SIZE])
        data = pl.store(row, [rank, 0], data)
        _session = pld.system.make_session(data_ctx)
        duplicate = pld.system.make_session(data_ctx)
        src = pl.tensor.view(data, [1, SIZE], offsets=[rank, 0])
        dst = pl.tensor.view(data, [1, SIZE], offsets=[rank, 0])
        for peer_offset in pl.range(1, 3):
            peer = (rank + peer_offset) % n_ranks
            _after, event = pld.tile.put_async(dst, peer, src, duplicate)
            pld.system.defer_wait_event(event, duplicate)
        return data

    @pl.jit.incore
    def rendezvous_readback(
        data: pld.DistributedTensor[[n_ranks, SIZE], pl.FP32],
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
        out: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
    ) -> None:
        signal_ctx = pld.get_comm_ctx(signal)
        rank = pld.rank(signal_ctx)
        for peer in pl.range(n_ranks):
            if peer != rank:
                pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.Set)
        for peer in pl.range(n_ranks):
            if peer != rank:
                pld.system.wait(signal, offsets=[peer, 0], expected=1, cmp=pld.WaitCmp.Ge)
        for row in pl.range(n_ranks):
            values = pl.load(data, [row, 0], [1, SIZE])
            out = pl.store(values, [row, 0], out)

    @pl.jit
    def chip_orch(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
        out: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
    ) -> None:
        published = publish(inp, data)
        rendezvous_readback(published, signal, out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32],
        outputs: pl.Out[pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]],
    ) -> pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]:
        data_buf = pld.alloc_window_buffer(n_ranks * SIZE * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(n_ranks * pl.INT32.get_byte())
        for rank in pl.range(pld.world_size()):
            data = pld.window(data_buf, [n_ranks, SIZE], dtype=pl.FP32)
            signal = pld.window(signal_buf, [n_ranks, 1], dtype=pl.INT32)
            chip_orch(inputs[rank], data, signal, outputs[rank], device=rank)
        return outputs

    return host_orch


def _build_deferred_put_after_controlled_get(n_ranks: int):
    """A deferred Gather PUT on the very session a native controlled GET has just dirtied.

    PTOAS writes a native submission's controls onto the
    session and never restores them (``ptoas_urma_prepare``), and the adapter's
    ``can_submit`` admits a session only while ``cqePolicy``, ``submitMode`` and
    ``rt.urma.batchWqeCount`` hold their defaults. What makes the combination work is that
    ``pypto_urma_gather_put`` calls ``pypto_urma_set_deferred_defaults`` first, which resets
    ``cqePolicy``, ``submitMode`` and ``batchSize`` -- note that is *not* the same three:
    the pending-batch counter ``rt.urma.batchWqeCount`` is deliberately left alone, since
    dropping it would lose submissions. That reset is a PyPTO implementation detail, not a
    contract, so this case fails loudly if it is ever dropped.

    Both submissions therefore share **one** session on purpose. Separate sessions would
    leave the PUT on a clean one and exercise nothing -- the merge carve-out keeps them
    apart, so the PUT would never meet the GET's modified state.
    """
    window_rows = n_ranks + 1
    scratch_row = n_ranks

    @pl.jit.incore
    def publish(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[window_rows, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[window_rows, SIZE], pl.FP32]:
        data_ctx = pld.get_comm_ctx(data)
        rank = pld.rank(data_ctx)
        peer = (rank + 1) % n_ranks
        row = pl.load(inp, [rank, 0], [1, SIZE])
        data = pl.store(row, [rank, 0], data)

        # One session for both submissions, deliberately. Two sessions would leave the PUT
        # on a clean one and exercise nothing.
        session = pld.system.make_session(data_ctx)

        # A self-completing controlled GET. `cqe_policy` is the *only* control it carries,
        # on purpose: that is the one a merge rule keyed on submit_mode/batch_size alone
        # would miss, and Final alone is enough to leave the session outside the defaults
        # `can_submit` requires. Immediate submission plus wait_event lets the run finalize.
        # The payload lands in a scratch row no assertion reads: its arrival is not the
        # point, and nothing orders it against the peer's own store.
        get_dst = pl.tensor.view(data, [1, SIZE], offsets=[scratch_row, 0])
        get_src = pl.tensor.view(data, [1, SIZE], offsets=[peer, 0])
        _fetched, fetch_event = pld.tile.get_async(
            get_dst, peer, get_src, session, cqe_policy=pld.UrmaCqePolicy.Final
        )
        _fetch_ok = pld.system.wait_event(fetch_event)

        # The payload under test: a deferred Gather PUT that must run on a clean session.
        src = pl.tensor.view(data, [1, SIZE], offsets=[rank, 0])
        dst = pl.tensor.view(data, [1, SIZE], offsets=[rank, 0])
        _after, event = pld.tile.put_async(dst, peer, src, session)
        pld.system.defer_wait_event(event, session)
        return data

    @pl.jit.incore
    def rendezvous_readback(
        data: pld.DistributedTensor[[window_rows, SIZE], pl.FP32],
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
        out: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
    ) -> None:
        signal_ctx = pld.get_comm_ctx(signal)
        rank = pld.rank(signal_ctx)
        for peer in pl.range(n_ranks):
            if peer != rank:
                pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.Set)
        for peer in pl.range(n_ranks):
            if peer != rank:
                pld.system.wait(signal, offsets=[peer, 0], expected=1, cmp=pld.WaitCmp.Ge)
        # The scratch row is excluded because its contents are not deterministic, not
        # because they are unavailable: the GET above is waited on, but it reads the peer's
        # row at a point no barrier orders against the peer's own store.
        for row in pl.range(n_ranks):
            values = pl.load(data, [row, 0], [1, SIZE])
            out = pl.store(values, [row, 0], out)

    @pl.jit
    def chip_orch(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[window_rows, SIZE], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
        out: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
    ) -> None:
        published = publish(inp, data)
        rendezvous_readback(published, signal, out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32],
        outputs: pl.Out[pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]],
    ) -> pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]:
        data_buf = pld.alloc_window_buffer(window_rows * SIZE * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(n_ranks * pl.INT32.get_byte())
        for rank in pl.range(pld.world_size()):
            data = pld.window(data_buf, [window_rows, SIZE], dtype=pl.FP32)
            signal = pld.window(signal_buf, [n_ranks, 1], dtype=pl.INT32)
            chip_orch(inputs[rank], data, signal, outputs[rank], device=rank)
        return outputs

    return host_orch


def _build_zero_length(n_ranks: int):
    """A PUT whose runtime transfer extent is zero."""

    @pl.jit.incore
    def publish(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(data)
        my_rank = pld.rank(ctx)
        row = pl.load(inp, [my_rank, 0], [1, SIZE])
        data = pl.store(row, [my_rank, 0], data)
        zero = my_rank - my_rank
        pld.tensor.put_async(
            data,
            peer=1 - my_rank,
            src=data,
            dst_offsets=[my_rank, 0],
            src_offsets=[my_rank, 0],
            shape=[1, zero],
            engine=pld.CommEngine.URMA,
        )
        return data

    return _invalid_host_orch(n_ranks, _invalid_chip_orch(n_ranks, publish))


def _build_negative_offset(n_ranks: int):
    """A PUT with a negative runtime column offset on the odd rank."""

    @pl.jit.incore
    def publish(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(data)
        my_rank = pld.rank(ctx)
        row = pl.load(inp, [my_rank, 0], [1, SIZE])
        data = pl.store(row, [my_rank, 0], data)
        col = 0 - my_rank
        pld.tensor.put_async(
            data,
            peer=1 - my_rank,
            src=data,
            dst_offsets=[my_rank, 0],
            src_offsets=[my_rank, col],
            shape=[1, HALF],
            engine=pld.CommEngine.URMA,
        )
        return data

    return _invalid_host_orch(n_ranks, _invalid_chip_orch(n_ranks, publish))


def _typed_inputs(n_ranks: int, dtype, step: int):
    inputs = torch.zeros((n_ranks, n_ranks, SIZE), dtype=dtype)
    for r in range(n_ranks):
        inputs[r, r, :] = torch.arange(SIZE, dtype=dtype) + r * step
    return inputs


def _typed_expected(n_ranks: int, dtype, step: int):
    d = torch.arange(n_ranks, dtype=dtype).view(1, -1, 1)
    j = torch.arange(SIZE, dtype=dtype).view(1, 1, -1)
    return (d * step + j).expand(n_ranks, n_ranks, SIZE).contiguous()


def _assert_invalid_compiled(
    compiled,
    test_config: RunConfig,
    capfd,
    expected_error: str = "ASYNC_COMPLETION_INVALID",
) -> None:
    """Require a runtime rejection on a Stage 1 precompiled invalid program.

    A5 reports the scheduler classification in the device log, but the
    distributed Python runner can surface the subsequent lane-poisoned or
    cleanup exception instead. Match the stable host-level contract and
    verify the scheduler-specific code in captured device diagnostics.
    """
    n_ranks = len(compiled._distributed_config.device_ids)
    inputs = _rank_inputs(n_ranks)
    outputs = torch.zeros((n_ranks, n_ranks, SIZE), dtype=torch.float32)
    with pytest.raises(RuntimeError):
        compiled(inputs, outputs, config=RunConfig(platform=test_config.platform))
    assert expected_error in capfd.readouterr().err


HALF = SIZE // 2


def _build_get_only(n_ranks: int):
    """Each rank fills its own row, then pulls every peer's row into ``recv``."""

    @pl.jit.incore
    def fill(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        src: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(src)
        my_rank = pld.rank(ctx)
        row = pl.load(inp, [my_rank, 0], [1, SIZE])
        return pl.store(row, [my_rank, 0], src)

    @pl.jit.incore
    def announce(
        src: pld.DistributedTensor[[n_ranks, SIZE], pl.FP32],
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
    ) -> pld.DistributedTensor[[n_ranks, 1], pl.INT32]:
        ctx = pld.get_comm_ctx(signal)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        for peer in pl.range(nranks):
            if peer != my_rank:
                pld.system.notify(
                    signal,
                    peer=peer,
                    offsets=[my_rank, 0],
                    value=1,
                    op=pld.NotifyOp.Set,
                )
        return signal

    @pl.jit.incore
    def await_peers(
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
    ) -> pld.DistributedTensor[[n_ranks, 1], pl.INT32]:
        ctx = pld.get_comm_ctx(signal)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        for peer in pl.range(nranks):
            if peer != my_rank:
                pld.system.wait(
                    signal=signal,
                    offsets=[peer, 0],
                    expected=1,
                    cmp=pld.WaitCmp.Ge,
                )
        return signal

    @pl.jit.incore
    def fetch(
        src: pld.DistributedTensor[[n_ranks, SIZE], pl.FP32],
        signal: pld.DistributedTensor[[n_ranks, 1], pl.INT32],
        recv: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(recv)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        own = pl.load(src, [my_rank, 0], [1, SIZE])
        recv = pl.store(own, [my_rank, 0], recv)
        for peer in pl.range(nranks):
            if peer != my_rank:
                pld.tensor.get_async(
                    recv,
                    peer=peer,
                    src=src,
                    dst_offsets=[peer, 0],
                    src_offsets=[peer, 0],
                    shape=[1, SIZE],
                    engine=pld.CommEngine.URMA,
                )
        return recv

    @pl.jit.incore
    def readback(
        recv: pld.DistributedTensor[[n_ranks, SIZE], pl.FP32],
        out: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pl.Tensor[[n_ranks, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(recv)
        for row in pl.range(pld.nranks(ctx)):
            chunk = pl.load(recv, [row, 0], [1, SIZE])
            out = pl.store(chunk, [row, 0], out)
        return out

    @pl.jit
    def chip_orch(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        src: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
        recv: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
        out: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
    ) -> None:
        filled = fill(inp, src)
        announced = announce(filled, signal)
        waited = await_peers(announced)
        fetched = fetch(filled, waited, recv)
        readback(fetched, out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32],
        outputs: pl.Out[pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]],
    ) -> pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]:
        src_buf = pld.alloc_window_buffer(n_ranks * SIZE * pl.FP32.get_byte())
        recv_buf = pld.alloc_window_buffer(n_ranks * SIZE * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(n_ranks * pl.INT32.get_byte())
        for r in pl.range(pld.world_size()):
            src = pld.window(src_buf, [n_ranks, SIZE], dtype=pl.FP32)
            recv = pld.window(recv_buf, [n_ranks, SIZE], dtype=pl.FP32)
            sig = pld.window(signal_buf, [n_ranks, 1], dtype=pl.INT32)
            chip_orch(inputs[r], src, recv, sig, outputs[r], device=r)
        return outputs

    return host_orch


def _build_dynamic_subregion(n_ranks: int):
    """PUT a half-row whose column offset is a runtime value.

    Each rank writes its own row's upper half at a column derived from its
    rank, so the offset is not a compile-time constant and the runtime
    per-dimension guard has to accept it.
    """

    @pl.jit.incore
    def publish(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(data)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        row = pl.load(inp, [my_rank, 0], [1, SIZE])
        data = pl.store(row, [my_rank, 0], data)
        col = my_rank
        for peer in pl.range(nranks):
            if peer != my_rank:
                pld.tensor.put_async(
                    data,
                    peer=peer,
                    src=data,
                    dst_offsets=[my_rank, col],
                    src_offsets=[my_rank, col],
                    shape=[1, HALF],
                    engine=pld.CommEngine.URMA,
                )
        return data

    @pl.jit.incore
    def announce(
        data: pld.DistributedTensor[[n_ranks, SIZE], pl.FP32],
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
    ) -> pld.DistributedTensor[[n_ranks, 1], pl.INT32]:
        ctx = pld.get_comm_ctx(signal)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        for peer in pl.range(nranks):
            if peer != my_rank:
                pld.system.notify(
                    signal,
                    peer=peer,
                    offsets=[my_rank, 0],
                    value=1,
                    op=pld.NotifyOp.Set,
                )
        return signal

    @pl.jit.incore
    def await_peers(
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
    ) -> pld.DistributedTensor[[n_ranks, 1], pl.INT32]:
        ctx = pld.get_comm_ctx(signal)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        for peer in pl.range(nranks):
            if peer != my_rank:
                pld.system.wait(
                    signal=signal,
                    offsets=[peer, 0],
                    expected=1,
                    cmp=pld.WaitCmp.Ge,
                )
        return signal

    @pl.jit.incore
    def readback(
        data: pld.DistributedTensor[[n_ranks, SIZE], pl.FP32],
        signal: pld.DistributedTensor[[n_ranks, 1], pl.INT32],
        out: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pl.Tensor[[n_ranks, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(data)
        for row in pl.range(pld.nranks(ctx)):
            chunk = pl.load(data, [row, 0], [1, SIZE])
            out = pl.store(chunk, [row, 0], out)
        return out

    @pl.jit
    def chip_orch(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
        out: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
    ) -> None:
        published = publish(inp, data)
        announced = announce(published, signal)
        waited = await_peers(announced)
        readback(published, waited, out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32],
        outputs: pl.Out[pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]],
    ) -> pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]:
        data_buf = pld.alloc_window_buffer(n_ranks * SIZE * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(n_ranks * pl.INT32.get_byte())
        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [n_ranks, SIZE], dtype=pl.FP32)
            sig = pld.window(signal_buf, [n_ranks, 1], dtype=pl.INT32)
            chip_orch(inputs[r], data, sig, outputs[r], device=r)
        return outputs

    return host_orch


def _build_burst(n_ranks: int, repeats: int = 8):
    """Submit several transfers back to back from one task."""

    @pl.jit.incore
    def publish(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(data)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        row = pl.load(inp, [my_rank, 0], [1, SIZE])
        data = pl.store(row, [my_rank, 0], data)
        for _ in pl.range(repeats):
            for peer in pl.range(nranks):
                if peer != my_rank:
                    pld.tensor.put_async(
                        data,
                        peer=peer,
                        src=data,
                        dst_offsets=[my_rank, 0],
                        src_offsets=[my_rank, 0],
                        shape=[1, SIZE],
                        engine=pld.CommEngine.URMA,
                    )
        return data

    @pl.jit.incore
    def announce(
        data: pld.DistributedTensor[[n_ranks, SIZE], pl.FP32],
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
    ) -> pld.DistributedTensor[[n_ranks, 1], pl.INT32]:
        ctx = pld.get_comm_ctx(signal)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        for peer in pl.range(nranks):
            if peer != my_rank:
                pld.system.notify(
                    signal,
                    peer=peer,
                    offsets=[my_rank, 0],
                    value=1,
                    op=pld.NotifyOp.Set,
                )
        return signal

    @pl.jit.incore
    def await_peers(
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
    ) -> pld.DistributedTensor[[n_ranks, 1], pl.INT32]:
        ctx = pld.get_comm_ctx(signal)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        for peer in pl.range(nranks):
            if peer != my_rank:
                pld.system.wait(
                    signal=signal,
                    offsets=[peer, 0],
                    expected=1,
                    cmp=pld.WaitCmp.Ge,
                )
        return signal

    @pl.jit.incore
    def readback(
        data: pld.DistributedTensor[[n_ranks, SIZE], pl.FP32],
        signal: pld.DistributedTensor[[n_ranks, 1], pl.INT32],
        out: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pl.Tensor[[n_ranks, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(data)
        for row in pl.range(pld.nranks(ctx)):
            chunk = pl.load(data, [row, 0], [1, SIZE])
            out = pl.store(chunk, [row, 0], out)
        return out

    @pl.jit
    def chip_orch(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
        out: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
    ) -> None:
        published = publish(inp, data)
        announced = announce(published, signal)
        waited = await_peers(announced)
        readback(published, waited, out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32],
        outputs: pl.Out[pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]],
    ) -> pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]:
        data_buf = pld.alloc_window_buffer(n_ranks * SIZE * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(n_ranks * pl.INT32.get_byte())
        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [n_ranks, SIZE], dtype=pl.FP32)
            sig = pld.window(signal_buf, [n_ranks, 1], dtype=pl.INT32)
            chip_orch(inputs[r], data, sig, outputs[r], device=r)
        return outputs

    return host_orch


def _compare_exact_outputs(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]) -> None:
    for name, got in actual.items():
        ref = expected[name]
        assert torch.equal(got, ref), (
            f"{name} mismatch: max diff = {(got.float() - ref.float()).abs().max().item()}"
        )


def _compare_local_diagonal_rows(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]) -> None:
    outputs_put = actual["outputs_put"]
    outputs_get = actual["outputs_get"]
    exp_put = expected["outputs_put"]
    exp_get = expected["outputs_get"]
    for r in range(outputs_put.shape[0]):
        assert torch.allclose(outputs_put[r, r], exp_put[r, r]), (
            f"PUT local row mismatch on rank {r}: "
            f"max diff = {(outputs_put[r, r] - exp_put[r, r]).abs().max().item()}"
        )
        assert torch.allclose(outputs_get[r, r], exp_get[r, r]), (
            f"GET local row mismatch on rank {r}: "
            f"max diff = {(outputs_get[r, r] - exp_get[r, r]).abs().max().item()}"
        )


def _expected_tile_session_reuse(n_ranks: int) -> torch.Tensor:
    expected = torch.zeros((n_ranks, n_ranks, SIZE), dtype=torch.float32)
    values = torch.arange(SIZE, dtype=torch.float32)
    for receiver in range(n_ranks):
        for source in (receiver, (receiver - 1) % n_ranks, (receiver - 2) % n_ranks):
            expected[receiver, source, :] = values + source * 1000
    return expected


def _expected_deferred_put_after_controlled_get(n_ranks: int) -> torch.Tensor:
    expected = torch.zeros((n_ranks, n_ranks, SIZE), dtype=torch.float32)
    values = torch.arange(SIZE, dtype=torch.float32)
    for receiver in range(n_ranks):
        for source in (receiver, (receiver - 1) % n_ranks):
            expected[receiver, source, :] = values + source * 1000
    return expected


def _expected_dynamic_subregion(n_ranks: int) -> torch.Tensor:
    expected = torch.zeros((n_ranks, n_ranks, SIZE), dtype=torch.float32)
    for r in range(n_ranks):
        expected[r, r, :] = torch.arange(SIZE, dtype=torch.float32) + r * 1000
    for d in range(n_ranks):
        for r in range(n_ranks):
            if r == d:
                continue
            for j in range(HALF):
                expected[r, d, d + j] = d * 1000 + d + j
    return expected


def _make_exchange_case(n_ranks: int) -> st.Case:
    return st.case(
        functools.partial(_build_urma_exchange, n_ranks),
        inputs={
            "inputs": st.tensor(
                (n_ranks, n_ranks, SIZE),
                pl.FP32,
                init=functools.partial(_rank_inputs, n_ranks),
            ),
            "inputs2": st.tensor(
                (n_ranks, n_ranks, SIZE),
                pl.FP32,
                init=functools.partial(_rank_inputs, n_ranks, round_index=1),
            ),
            "outputs_put": st.zeros((n_ranks, n_ranks, SIZE), pl.FP32),
            "outputs_get": st.zeros((n_ranks, n_ranks, SIZE), pl.FP32),
        },
        golden=lambda _t, n=n_ranks: {
            "outputs_put": _expected_put(n),
            "outputs_get": _expected_exchange(n) + 1.0,
        },
        rtol=1e-5,
        atol=1e-8,
        name=f"urma_async_exchange_p{n_ranks}",
    )


def _build_put_stress_program(source: str, tile_size: int):
    return _build_local_async(f"gather_put_{source}_src", "store", tile_size=tile_size)


_EXCHANGE_P2_CASE = _make_exchange_case(2)
_EXCHANGE_P4_CASE = _make_exchange_case(4)

_PUT_STRESS_CASES = [
    pytest.param(
        st.case(
            functools.partial(_build_put_stress_program, source, tile_size),
            name=f"urma_put_barrier_stress_{source}_{tile_tag}",
        ),
        id=f"{source}-{tile_tag}",
    )
    for source in ("registered", "plain")
    for tile_size, tile_tag in ((4096, "stock"), (32768, "8x"))
]


@pytest.mark.platforms("a5", reason="URMA async transfers require the A5 backend")
class TestL3UrmaAsync:
    """Asynchronous URMA PUT/GET and task-completion ordering on A5 silicon.

    The cases execute on A5 TMR hardware, and are skipped by the platform
    filter on a2a3 hosts. A skip is not evidence of correctness.

    The ordering checks are value-based: an early release of the consumer
    would change the observed rows, but the assertions do not read scheduler
    state. A scheduler-side trace is the direct evidence and is not wired.
    """

    @st.cases(
        pytest.param(_EXCHANGE_P2_CASE, marks=pytest.mark.multi_card(2)),
        pytest.param(_EXCHANGE_P4_CASE, marks=pytest.mark.multi_card(4)),
    )
    def test_exchange_values(self, case_run):
        case_run.assert_passed()

    @st.cases(
        *[
            pytest.param(
                st.case(
                    functools.partial(_build_put_only, nr),
                    inputs={
                        "inputs": st.tensor(
                            (nr, nr, SIZE), pl.FP32, init=functools.partial(_rank_inputs, nr)
                        ),
                        "outputs": st.zeros((nr, nr, SIZE), pl.FP32),
                    },
                    golden=lambda _t, n=nr: _expected_exchange(n),
                    rtol=1e-5,
                    atol=1e-8,
                    name=f"urma_async_put_only_p{nr}",
                ),
                marks=pytest.mark.multi_card(nr),
            )
            for nr in (2, 4)
        ]
    )
    def test_put_only(self, case_run):
        """A single URMA PUT per peer, with no GET and a minimal handshake."""
        case_run.assert_passed()

    @pytest.mark.multi_card(4)
    @st.cases(
        st.case(
            functools.partial(_build_tile_session_reuse, 4),
            inputs={
                "inputs": st.tensor((4, 4, SIZE), pl.FP32, init=functools.partial(_rank_inputs, 4)),
                "outputs": st.zeros((4, 4, SIZE), pl.FP32),
            },
            golden=lambda _t: _expected_tile_session_reuse(4),
            compare=_compare_exact_outputs,
            name="urma_tile_session_reuse_p4",
        ),
    )
    def test_tile_session_reuse_across_two_peers(self, case_run):
        """One materialized session services two Gather PUT peers and both deferrals."""
        case_run.assert_passed()

    @pytest.mark.multi_card(2)
    @st.cases(
        st.case(
            functools.partial(_build_deferred_put_after_controlled_get, 2),
            inputs={
                "inputs": st.tensor((2, 2, SIZE), pl.FP32, init=functools.partial(_rank_inputs, 2)),
                "outputs": st.zeros((2, 2, SIZE), pl.FP32),
            },
            golden=lambda _t: _expected_deferred_put_after_controlled_get(2),
            compare=_compare_exact_outputs,
            name="urma_deferred_put_after_controlled_get_p2",
        ),
    )
    def test_deferred_put_runs_on_a_session_a_controlled_get_dirtied(self, case_run):
        """The deferred adapter normalises a session a native submission left non-default.

        Coverage the suite lacked: every other case keeps to one route. The payload
        assertions are on the PUT, which must land correctly even though the session it
        runs on carries ``cqePolicy = Final`` from the GET immediately before it.
        """
        case_run.assert_passed()

    @pytest.mark.multi_card(2)
    @st.cases(
        st.case(
            functools.partial(_build_put_get_no_handshake, 2),
            inputs={
                "inputs": st.tensor((2, 2, SIZE), pl.FP32, init=functools.partial(_rank_inputs, 2)),
                "outputs_put": st.zeros((2, 2, SIZE), pl.FP32),
                "outputs_get": st.zeros((2, 2, SIZE), pl.FP32),
            },
            golden=lambda _t: {
                "outputs_put": _expected_exchange(2),
                "outputs_get": _expected_exchange(2),
            },
            compare=_compare_local_diagonal_rows,
            name="urma_put_get_no_handshake_p2",
        ),
    )
    def test_put_get_no_handshake(self, case_run):
        """PUT and GET without a notification: only local rows are deterministic."""
        case_run.assert_passed()

    @pytest.mark.multi_card(2)
    @pytest.mark.stages("compile")
    @st.cases(*_PUT_STRESS_CASES)
    def test_put_barrier_stress(self, case_run, test_config):
        """Store a fresh payload and submit Gather PUT in the same kernel.

        Both tile sizes must observe the new payload in every round. Override
        PYPTO_PUT_STRESS_ROUNDS to run more rounds.
        """
        _check_gather_put_payloads(case_run.compiled, test_config)

    @pytest.mark.multi_card(2)
    @pytest.mark.stages("compile")
    @st.cases(_EXCHANGE_P2_CASE)
    def test_exchange_repeated(self, case_run, test_config):
        """Repeated calls must each observe their own payload."""
        compiled = case_run.compiled
        n_ranks = 2
        for round_index in range(REPEATS):
            outputs_put, outputs_get = _execute(test_config, compiled, n_ranks, round_index)
            expected_put = _expected_put(n_ranks, round_index=round_index)
            expected_get = _expected_exchange(n_ranks, round_index=round_index) + 1.0
            assert torch.allclose(outputs_put, expected_put), (
                f"repeated PUT round {round_index} mismatch: "
                f"max diff = {(outputs_put - expected_put).abs().max().item()}"
            )
            assert torch.allclose(outputs_get, expected_get), (
                f"repeated GET round {round_index} mismatch: "
                f"max diff = {(outputs_get - expected_get).abs().max().item()}"
            )

    @st.cases(
        *[
            pytest.param(
                st.case(
                    functools.partial(_build_put_only_typed, nr, pl.FP16),
                    inputs={
                        "inputs": st.tensor(
                            (nr, nr, SIZE),
                            pl.FP16,
                            init=functools.partial(_typed_inputs, nr, torch.float16, 100),
                        ),
                        "outputs": st.zeros((nr, nr, SIZE), pl.FP16),
                    },
                    golden=lambda _t, n=nr: _typed_expected(n, torch.float16, step=100),
                    compare=_compare_exact_outputs,
                    name=f"urma_async_put_only_fp16_p{nr}",
                ),
                marks=pytest.mark.multi_card(nr),
            )
            for nr in (2, 4)
        ]
    )
    def test_put_only_fp16(self, case_run):
        """A second element type crosses the same PUT path.

        The values exercise FP16 rounding (some exceed 2048 in the wider
        ladder); the input and golden are built with the same dtype
        arithmetic, so this checks the transfer path bit-exactly rather than
        acting as an independent FP16 math oracle.
        """
        case_run.assert_passed()

    @pytest.mark.multi_card(2)
    @pytest.mark.stages("compile")
    @st.cases(st.case(functools.partial(_build_bad_peer, 2), name="urma_invalid_peer_p2"))
    def test_invalid_peer_fails_loudly(self, case_run, test_config, capfd):
        """A runtime peer equal to the domain's rank count is rejected."""
        _assert_invalid_compiled(case_run.compiled, test_config, capfd)

    @pytest.mark.multi_card(2)
    @pytest.mark.stages("compile")
    @st.cases(st.case(functools.partial(_build_out_of_range, 2), name="urma_out_of_range_p2"))
    def test_out_of_range_region_fails_loudly(self, case_run, test_config, capfd):
        """A runtime subregion past the tensor's own extent is rejected."""
        _assert_invalid_compiled(case_run.compiled, test_config, capfd)

    @st.cases(
        *[
            pytest.param(
                st.case(
                    functools.partial(_build_get_only, nr),
                    inputs={
                        "inputs": st.tensor(
                            (nr, nr, SIZE), pl.FP32, init=functools.partial(_rank_inputs, nr)
                        ),
                        "outputs": st.zeros((nr, nr, SIZE), pl.FP32),
                    },
                    golden=lambda _t, n=nr: _expected_exchange(n),
                    rtol=1e-5,
                    atol=1e-8,
                    name=f"urma_async_get_only_p{nr}",
                ),
                marks=pytest.mark.multi_card(nr),
            )
            for nr in (2, 4)
        ]
    )
    def test_get_only(self, case_run):
        """GET on its own: every rank pulls every peer's row into recv."""
        case_run.assert_passed()

    @st.cases(
        *[
            pytest.param(
                st.case(
                    functools.partial(_build_dynamic_subregion, nr),
                    inputs={
                        "inputs": st.tensor(
                            (nr, nr, SIZE), pl.FP32, init=functools.partial(_rank_inputs, nr)
                        ),
                        "outputs": st.zeros((nr, nr, SIZE), pl.FP32),
                    },
                    golden=lambda _t, n=nr: _expected_dynamic_subregion(n),
                    rtol=1e-5,
                    atol=1e-8,
                    name=f"urma_async_dynamic_subregion_p{nr}",
                ),
                marks=pytest.mark.multi_card(nr),
            )
            for nr in (2, 4)
        ]
    )
    def test_dynamic_subregion(self, case_run):
        """A half-row transferred at a runtime column offset.

        The offset is `rank`, so the runtime per-dimension guard sees a value
        that is not a compile-time constant. Only the transferred half of each
        row is written; the rest of the window stays zero.
        """
        case_run.assert_passed()

    @pytest.mark.multi_card(2)
    @st.cases(
        st.case(
            functools.partial(_build_burst, 2),
            inputs={
                "inputs": st.tensor((2, 2, SIZE), pl.FP32, init=functools.partial(_rank_inputs, 2)),
                "outputs": st.zeros((2, 2, SIZE), pl.FP32),
            },
            golden=lambda _t: _expected_exchange(2),
            rtol=1e-5,
            atol=1e-8,
            name="urma_async_burst_submissions_p2",
        ),
    )
    def test_burst_submissions(self, case_run):
        """Eight transfers submitted from one task share the completion slab."""
        case_run.assert_passed()

    @pytest.mark.multi_card(2)
    @st.cases(
        st.case(
            functools.partial(_build_put_only_typed, 2, pl.INT32),
            inputs={
                "inputs": st.tensor(
                    (2, 2, SIZE), pl.INT32, init=functools.partial(_typed_inputs, 2, torch.int32, 100)
                ),
                "outputs": st.zeros((2, 2, SIZE), pl.INT32),
            },
            golden=lambda _t: _typed_expected(2, torch.int32, step=100),
            compare=_compare_exact_outputs,
            name="urma_async_put_only_int32_p2",
        ),
    )
    def test_put_only_int32(self, case_run):
        """A third element type crosses the PUT path."""
        case_run.assert_passed()

    @pytest.mark.multi_card(2)
    @pytest.mark.stages("compile")
    @st.cases(st.case(functools.partial(_build_self_peer, 2), name="urma_self_peer_p2"))
    def test_self_peer_fails_loudly(self, case_run, test_config, capfd):
        """A PUT addressed to the issuing rank is rejected."""
        _assert_invalid_compiled(case_run.compiled, test_config, capfd)

    @pytest.mark.multi_card(2)
    @pytest.mark.stages("compile")
    @st.cases(
        pytest.param(
            st.case(
                functools.partial(_build_tile_self_peer, 2, use_get=False),
                name="urma_tile_self_peer_gather_put_p2",
            ),
            id="gather_put",
        ),
        pytest.param(
            st.case(
                functools.partial(_build_tile_self_peer, 2, use_get=True),
                name="urma_tile_self_peer_scatter_get_p2",
            ),
            id="scatter_get",
        ),
    )
    def test_tile_self_peer_fails_loudly(self, case_run, test_config, capfd):
        """A tile-level PUT/GET addressed to the issuing rank is rejected — see
        `_build_tile_self_peer` for the gap this regression-tests."""
        _assert_invalid_compiled(case_run.compiled, test_config, capfd)

    @pytest.mark.multi_card(2)
    @pytest.mark.stages("compile")
    @st.cases(st.case(functools.partial(_build_zero_length, 2), name="urma_zero_length_p2"))
    def test_zero_length_fails_loudly(self, case_run, test_config, capfd):
        """A runtime transfer extent of zero is rejected."""
        _assert_invalid_compiled(case_run.compiled, test_config, capfd)

    @pytest.mark.multi_card(2)
    @pytest.mark.stages("compile")
    @st.cases(st.case(functools.partial(_build_negative_offset, 2), name="urma_negative_offset_p2"))
    def test_negative_offset_fails_loudly(self, case_run, test_config, capfd):
        """A negative runtime column offset is rejected."""
        _assert_invalid_compiled(case_run.compiled, test_config, capfd)

    @pytest.mark.multi_card(2)
    @pytest.mark.stages("compile")
    @st.cases(st.case(functools.partial(_build_burst, 2, repeats=65), name="urma_capacity_overflow_p2"))
    def test_capacity_overflow_fails_loudly(self, case_run, test_config, capfd):
        """More than 64 registered submissions from one task is rejected."""
        _assert_invalid_compiled(
            case_run.compiled,
            test_config,
            capfd,
            expected_error="ASYNC_REGISTRATION_FAILED",
        )

    @pytest.mark.multi_card(2)
    def test_undersized_window_fails_at_compile_time(self, test_config, device_ids):
        """A window view larger than its backing allocation is rejected before codegen."""
        n_ranks = 2
        inputs = _rank_inputs(n_ranks)
        outputs = torch.zeros((n_ranks, n_ranks, SIZE), dtype=torch.float32)
        host_orch = _build_undersized_window(n_ranks)
        with pytest.raises(ValueError, match="exceeds backing window slot"):
            host_orch.warmup(
                inputs,
                outputs,
                config=RunConfig(
                    platform=test_config.platform,
                    distributed_config=DistributedConfig(device_ids=device_ids[:n_ranks], num_sub_workers=0),
                ),
            )


def _build_early_resolve(n_ranks: int):
    """Build a PUT exchange whose transfer dispatch opts into early resolve.

    The ``pl.at`` block is outlined into the transfer task; the hint lets the
    scheduler pre-stage its consumers, but the consumer body must not enter
    before the transfer retires. The overwrite-after-completion pattern makes
    an early body entry observable in the golden.
    """

    @pl.jit.incore
    def overwrite_after_completion(
        inp2: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(data)
        my_rank = pld.rank(ctx)
        row = pl.load(inp2, [my_rank, 0], [1, SIZE])
        return pl.store(row, [my_rank, 0], data)

    @pl.jit.incore
    def announce(
        data: pld.DistributedTensor[[n_ranks, SIZE], pl.FP32],
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
    ) -> pld.DistributedTensor[[n_ranks, 1], pl.INT32]:
        ctx = pld.get_comm_ctx(signal)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        for peer in pl.range(nranks):
            if peer != my_rank:
                pld.system.notify(
                    signal,
                    peer=peer,
                    offsets=[my_rank, 0],
                    value=1,
                    op=pld.NotifyOp.Set,
                )
        return signal

    @pl.jit.incore
    def await_peers(
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
    ) -> pld.DistributedTensor[[n_ranks, 1], pl.INT32]:
        ctx = pld.get_comm_ctx(signal)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        for peer in pl.range(nranks):
            if peer != my_rank:
                pld.system.wait(
                    signal=signal,
                    offsets=[peer, 0],
                    expected=1,
                    cmp=pld.WaitCmp.Ge,
                )
        return signal

    @pl.jit.incore
    def readback(
        data: pld.DistributedTensor[[n_ranks, SIZE], pl.FP32],
        signal: pld.DistributedTensor[[n_ranks, 1], pl.INT32],
        out: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pl.Tensor[[n_ranks, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(data)
        for row in pl.range(pld.nranks(ctx)):
            chunk = pl.load(data, [row, 0], [1, SIZE])
            out = pl.store(chunk, [row, 0], out)
        return out

    @pl.jit
    def chip_orch(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        inp2: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
        out: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
    ) -> None:
        # A17: the scheduler may pre-stage this task's consumers; the consumer
        # body must still not enter before the transfer retires.
        with pl.at(level=pl.Level.CORE_GROUP, allow_early_resolve=True):
            ctx = pld.get_comm_ctx(data)
            my_rank = pld.rank(ctx)
            nranks = pld.nranks(ctx)
            row = pl.load(inp, [my_rank, 0], [1, SIZE])
            data = pl.store(row, [my_rank, 0], data)
            for peer in pl.range(nranks):
                if peer != my_rank:
                    pld.tensor.put_async(
                        data,
                        peer=peer,
                        src=data,
                        dst_offsets=[my_rank, 0],
                        src_offsets=[my_rank, 0],
                        shape=[1, SIZE],
                        engine=pld.CommEngine.URMA,
                    )
        overwritten = overwrite_after_completion(inp2, data)
        announced = announce(overwritten, signal)
        waited = await_peers(announced)
        readback(overwritten, waited, out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32],
        inputs2: pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32],
        outputs: pl.Out[pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]],
    ) -> pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]:
        data_buf = pld.alloc_window_buffer(n_ranks * SIZE * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(n_ranks * pl.INT32.get_byte())
        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [n_ranks, SIZE], dtype=pl.FP32)
            sig = pld.window(signal_buf, [n_ranks, 1], dtype=pl.INT32)
            chip_orch(inputs[r], inputs2[r], data, sig, outputs[r], device=r)
        return outputs

    return host_orch


@pytest.mark.platforms("a5", reason="URMA async transfers require the A5 backend")
class TestL3UrmaAsyncEarlyResolve:
    @pytest.mark.multi_card(2)
    @pytest.mark.dfx(dep_gen=True)
    @st.cases(
        st.case(
            functools.partial(_build_early_resolve, 2),
            inputs={
                "inputs": st.tensor((2, 2, SIZE), pl.FP32, init=functools.partial(_rank_inputs, 2)),
                "inputs2": st.tensor(
                    (2, 2, SIZE), pl.FP32, init=functools.partial(_rank_inputs, 2, round_index=1)
                ),
                "outputs": st.zeros((2, 2, SIZE), pl.FP32),
            },
            golden=lambda _t: _expected_put(2),
            rtol=1e-5,
            atol=1e-8,
            name="urma_early_resolve_p2",
        ),
    )
    def test_early_resolve_does_not_release_early(self, case_run):
        """A17: early dispatch must not let the consumer enter its body early."""
        case_run.assert_passed()
        for r in range(2):
            deps_path = case_run.dfx(f"rank{r}/d0/deps.json")
            deps = json.loads(deps_path.read_text())
            assert any(task.get("early_dispatch") is True for task in deps.get("tasks", [])), (
                f"rank {r}: no early_dispatch task in {deps_path}"
            )


def _build_producer_compute(n_ranks: int):
    """A PUT exchange with compute before and after the async submission (A15)."""

    @pl.jit.incore
    def compute_put(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
        extra: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
    ) -> tuple[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32], pl.Tensor[[n_ranks, SIZE], pl.FP32]]:
        ctx = pld.get_comm_ctx(data)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        row = pl.load(inp, [my_rank, 0], [1, SIZE])
        row = pl.add(row, 1.0)  # compute before submission
        data = pl.store(row, [my_rank, 0], data)
        for peer in pl.range(nranks):
            if peer != my_rank:
                pld.tensor.put_async(
                    data,
                    peer=peer,
                    src=data,
                    dst_offsets=[my_rank, 0],
                    src_offsets=[my_rank, 0],
                    shape=[1, SIZE],
                    engine=pld.CommEngine.URMA,
                )
        after = pl.add(row, 2.0)  # compute after submission
        extra = pl.store(after, [my_rank, 0], extra)
        return data, extra

    @pl.jit.incore
    def announce(
        data: pld.DistributedTensor[[n_ranks, SIZE], pl.FP32],
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
    ) -> pld.DistributedTensor[[n_ranks, 1], pl.INT32]:
        ctx = pld.get_comm_ctx(signal)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        for peer in pl.range(nranks):
            if peer != my_rank:
                pld.system.notify(
                    signal,
                    peer=peer,
                    offsets=[my_rank, 0],
                    value=1,
                    op=pld.NotifyOp.Set,
                )
        return signal

    @pl.jit.incore
    def await_peers(
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
    ) -> pld.DistributedTensor[[n_ranks, 1], pl.INT32]:
        ctx = pld.get_comm_ctx(signal)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        for peer in pl.range(nranks):
            if peer != my_rank:
                pld.system.wait(
                    signal=signal,
                    offsets=[peer, 0],
                    expected=1,
                    cmp=pld.WaitCmp.Ge,
                )
        return signal

    @pl.jit.incore
    def readback(
        data: pld.DistributedTensor[[n_ranks, SIZE], pl.FP32],
        signal: pld.DistributedTensor[[n_ranks, 1], pl.INT32],
        out: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
    ) -> pl.Tensor[[n_ranks, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(data)
        for row in pl.range(pld.nranks(ctx)):
            chunk = pl.load(data, [row, 0], [1, SIZE])
            out = pl.store(chunk, [row, 0], out)
        return out

    @pl.jit
    def chip_orch(
        inp: pl.Tensor[[n_ranks, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[n_ranks, SIZE], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
        out: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
        extra: pl.Out[pl.Tensor[[n_ranks, SIZE], pl.FP32]],
    ) -> None:
        staged, _ = compute_put(inp, data, extra)
        announced = announce(staged, signal)
        waited = await_peers(announced)
        readback(staged, waited, out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32],
        outputs: pl.Out[pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]],
        extras: pl.Out[pl.Tensor[[n_ranks, n_ranks, SIZE], pl.FP32]],
    ) -> None:
        data_buf = pld.alloc_window_buffer(n_ranks * SIZE * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(n_ranks * pl.INT32.get_byte())
        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [n_ranks, SIZE], dtype=pl.FP32)
            sig = pld.window(signal_buf, [n_ranks, 1], dtype=pl.INT32)
            chip_orch(inputs[r], data, sig, outputs[r], extras[r], device=r)

    return host_orch


def _producer_compute_golden(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    inputs = tensors["inputs"]
    n_ranks = inputs.shape[0]
    extras = torch.zeros_like(inputs)
    for r in range(n_ranks):
        extras[r, r, :] = inputs[r, r, :] + 3.0
    return {"outputs": _expected_exchange(n_ranks) + 1.0, "extras": extras}


def _compare_producer_compute(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]) -> None:
    outputs = actual["outputs"]
    extras = actual["extras"]
    exp_outputs = expected["outputs"]
    exp_extras = expected["extras"]
    assert torch.allclose(outputs, exp_outputs), (
        f"producer-compute PUT mismatch: max diff = {(outputs - exp_outputs).abs().max().item()}"
    )
    n_ranks = extras.shape[0]
    for r in range(n_ranks):
        assert torch.allclose(extras[r, r, :], exp_extras[r, r, :]), (
            f"rank {r}: post-submission compute mismatch"
        )
        others = [d for d in range(n_ranks) if d != r]
        assert torch.count_nonzero(extras[r, others, :]) == 0, f"rank {r}: unexpected extra rows"


@pytest.mark.platforms("a5", reason="URMA async transfers require the A5 backend")
class TestL3UrmaAsyncProducerCompute:
    @pytest.mark.multi_card(2)
    @st.cases(
        st.case(
            functools.partial(_build_producer_compute, 2),
            inputs={
                "inputs": st.tensor((2, 2, SIZE), pl.FP32, init=functools.partial(_rank_inputs, 2)),
                "outputs": st.zeros((2, 2, SIZE), pl.FP32),
                "extras": st.zeros((2, 2, SIZE), pl.FP32),
            },
            golden=_producer_compute_golden,
            compare=_compare_producer_compute,
            name="urma_producer_compute_p2",
        ),
    )
    def test_producer_compute_before_and_after_submission(self, case_run):
        """A15: compute before and after the async submission stays correct."""
        case_run.assert_passed()


CHUNK_ROWS = 65537
CHUNK_COLS = 1024
# 65537 x 1024 x 4 = 268,439,552 bytes = 256 MiB + 4 KiB, just above the
# runtime's kUrmaMaxWqeTransferBytes chunk limit.
CHUNK_BYTES = CHUNK_ROWS * CHUNK_COLS * pl.FP32.get_byte()


def _chunk_inputs(n_ranks: int) -> torch.Tensor:
    """A row-varying pattern so a misordered or short chunk is visible."""
    rows = (torch.arange(CHUNK_ROWS, dtype=torch.float32) % CHUNK_COLS).view(-1, 1)
    inputs = torch.empty((n_ranks, CHUNK_ROWS, CHUNK_COLS), dtype=torch.float32)
    for r in range(n_ranks):
        inputs[r] = rows + r * 10000.0
    return inputs


def _build_chunked_put(n_ranks: int):
    """A full-window PUT larger than the runtime's 256 MiB chunk limit (A16)."""

    @pl.jit.incore
    def fill_and_put(
        inp: pl.Tensor[[CHUNK_ROWS, CHUNK_COLS], pl.FP32],
        src: pl.InOut[pld.DistributedTensor[[CHUNK_ROWS, CHUNK_COLS], pl.FP32]],
        dst: pl.InOut[pld.DistributedTensor[[CHUNK_ROWS, CHUNK_COLS], pl.FP32]],
    ) -> tuple[
        pld.DistributedTensor[[CHUNK_ROWS, CHUNK_COLS], pl.FP32],
        pld.DistributedTensor[[CHUNK_ROWS, CHUNK_COLS], pl.FP32],
    ]:
        ctx = pld.get_comm_ctx(src)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        for r in pl.range(CHUNK_ROWS):
            row = pl.load(inp, [r, 0], [1, CHUNK_COLS])
            src = pl.store(row, [r, 0], src)
        for peer in pl.range(nranks):
            if peer != my_rank:
                # Full-slice form: nbytes is CHUNK_BYTES, above the chunk limit.
                pld.tensor.put_async(dst, peer=peer, src=src)
        return src, dst

    @pl.jit.incore
    def announce(
        src: pld.DistributedTensor[[CHUNK_ROWS, CHUNK_COLS], pl.FP32],
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
    ) -> pld.DistributedTensor[[n_ranks, 1], pl.INT32]:
        # `src` is unused: it makes this task depend on the transfer task.
        ctx = pld.get_comm_ctx(signal)
        my_rank = pld.rank(ctx)
        nranks = pld.nranks(ctx)
        for peer in pl.range(nranks):
            if peer != my_rank:
                pld.system.notify(
                    signal,
                    peer=peer,
                    offsets=[my_rank, 0],
                    value=1,
                    op=pld.NotifyOp.Set,
                )
        return signal

    @pl.jit.incore
    def await_peers(
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
    ) -> pld.DistributedTensor[[n_ranks, 1], pl.INT32]:
        my_rank = pld.rank(pld.get_comm_ctx(signal))
        nranks = pld.nranks(pld.get_comm_ctx(signal))
        for peer in pl.range(nranks):
            if peer != my_rank:
                pld.system.wait(
                    signal=signal,
                    offsets=[peer, 0],
                    expected=1,
                    cmp=pld.WaitCmp.Ge,
                )
        return signal

    @pl.jit.incore
    def readback(
        dst: pld.DistributedTensor[[CHUNK_ROWS, CHUNK_COLS], pl.FP32],
        signal: pld.DistributedTensor[[n_ranks, 1], pl.INT32],
        out: pl.Out[pl.Tensor[[CHUNK_ROWS, CHUNK_COLS], pl.FP32]],
    ) -> pl.Tensor[[CHUNK_ROWS, CHUNK_COLS], pl.FP32]:
        # `signal` is unused: it makes this task depend on await_peers.
        for r in pl.range(CHUNK_ROWS):
            row = pl.load(dst, [r, 0], [1, CHUNK_COLS])
            out = pl.store(row, [r, 0], out)
        return out

    @pl.jit
    def chip_orch(
        inp: pl.Tensor[[CHUNK_ROWS, CHUNK_COLS], pl.FP32],
        dst: pl.InOut[pld.DistributedTensor[[CHUNK_ROWS, CHUNK_COLS], pl.FP32]],
        src: pl.InOut[pld.DistributedTensor[[CHUNK_ROWS, CHUNK_COLS], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[n_ranks, 1], pl.INT32]],
        out: pl.Out[pl.Tensor[[CHUNK_ROWS, CHUNK_COLS], pl.FP32]],
    ) -> None:
        staged, dst = fill_and_put(inp, src, dst)
        announced = announce(staged, signal)
        waited = await_peers(announced)
        readback(dst, waited, out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[n_ranks, CHUNK_ROWS, CHUNK_COLS], pl.FP32],
        outputs: pl.Out[pl.Tensor[[n_ranks, CHUNK_ROWS, CHUNK_COLS], pl.FP32]],
    ) -> pl.Tensor[[n_ranks, CHUNK_ROWS, CHUNK_COLS], pl.FP32]:
        src_buf = pld.alloc_window_buffer(CHUNK_BYTES)
        dst_buf = pld.alloc_window_buffer(CHUNK_BYTES)
        signal_buf = pld.alloc_window_buffer(n_ranks * pl.INT32.get_byte())
        for r in pl.range(pld.world_size()):
            src = pld.window(src_buf, [CHUNK_ROWS, CHUNK_COLS], dtype=pl.FP32)
            dst = pld.window(dst_buf, [CHUNK_ROWS, CHUNK_COLS], dtype=pl.FP32)
            sig = pld.window(signal_buf, [n_ranks, 1], dtype=pl.INT32)
            chip_orch(inputs[r], dst, src, sig, outputs[r], device=r)
        return outputs

    return host_orch


@pytest.mark.platforms("a5", reason="URMA async transfers require the A5 backend")
class TestL3UrmaAsyncChunking:
    @pytest.mark.multi_card(2)
    @st.cases(
        st.case(
            functools.partial(_build_chunked_put, 2),
            inputs={
                "inputs": st.tensor((2, CHUNK_ROWS, CHUNK_COLS), pl.FP32, init=lambda: _chunk_inputs(2)),
                "outputs": st.zeros((2, CHUNK_ROWS, CHUNK_COLS), pl.FP32),
            },
            golden=lambda t: t["inputs"].flip(0).contiguous(),
            compare=_compare_exact_outputs,
            name="urma_chunked_put_p2",
        ),
    )
    def test_put_above_urma_chunk_limit(self, case_run):
        """A16: a >256 MiB PUT is chunked by the runtime and arrives intact."""
        case_run.assert_passed()


def _build_two_window_put(*, use_final: bool):
    half = SIZE // 2

    @pl.jit.incore
    def send_pair(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        status: pl.InOut[pl.Tensor[[1, SIZE], pl.FP32]],
        x: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
        y: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
    ) -> tuple[
        pl.Tensor[[1, SIZE], pl.FP32],
        pld.DistributedTensor[[1, SIZE], pl.FP32],
        pld.DistributedTensor[[1, SIZE], pl.FP32],
    ]:
        ctx = pld.get_comm_ctx(x)
        peer = 1 - pld.rank(ctx)
        flat = pl.tensor.view(inp, [SIZE])
        left = pl.tensor.view(flat, [half], offsets=[0])
        right = pl.tensor.view(flat, [half], offsets=[half])
        # Different destination offsets make substituting the first window observable.
        dst_x = pl.tensor.view(pl.tensor.view(x, [SIZE]), [half], offsets=[half])
        dst_y = pl.tensor.view(pl.tensor.view(y, [SIZE]), [half], offsets=[0])
        s = pld.system.make_session(ctx)
        if use_final:
            s.set_config(
                cqe_policy=pld.UrmaCqePolicy.NoCqe, submit_mode=pld.AsyncSubmitMode.Defer, batch_size=2
            )
            _, _prefix = pld.tensor.put_async_event(dst_x, peer, left, session=s)
            s.set_config(cqe_policy=pld.UrmaCqePolicy.Final, submit_mode=pld.AsyncSubmitMode.DeferAndSubmit)
            _, end = pld.tensor.put_async_event(dst_y, peer, right, session=s)
            ok = pld.system.wait_event(end)
            if not ok:
                status = pl.store(pl.tile.full([1, SIZE], dtype=pl.FP32, value=-1.0), [0, 0], status)
        else:
            # Keep both events outstanding. Serial waits can hide broken queue ownership.
            _, first = pld.tensor.put_async_event(dst_x, peer, left, session=s)
            t = pld.system.make_session(pld.get_comm_ctx(y))
            _, second = pld.tensor.put_async_event(dst_y, peer, right, session=t)
            ok1 = pld.system.wait_event(first)
            ok2 = pld.system.wait_event(second)
            if not ok1:
                status = pl.store(pl.tile.full([1, half], dtype=pl.FP32, value=-1.0), [0, 0], status)
            if not ok2:
                status = pl.store(pl.tile.full([1, half], dtype=pl.FP32, value=-1.0), [0, half], status)
        return status, x, y

    @pl.jit.incore
    def receive_pair(
        x: pld.DistributedTensor[[1, SIZE], pl.FP32],
        y: pld.DistributedTensor[[1, SIZE], pl.FP32],
        done: pl.InOut[pld.DistributedTensor[[1, 16], pl.INT32]],
        out: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
    ) -> tuple[pld.DistributedTensor[[1, 16], pl.INT32], pl.Tensor[[1, SIZE], pl.FP32]]:
        # Each peer publishes after its local waits. Clear the signal for the next run.
        peer = 1 - pld.rank(pld.get_comm_ctx(done))
        pld.system.notify(done, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.Set)
        pld.system.wait(done, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Ge)
        done = pl.store(pl.tile.full([1, 16], dtype=pl.INT32, value=0), [0, 0], done)
        out = pl.store(pl.load(x, [0, half], [1, half]), [0, 0], out)
        out = pl.store(pl.load(y, [0, 0], [1, half]), [0, half], out)
        return done, out

    @pl.jit
    def chip_orch(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        status: pl.InOut[pl.Tensor[[1, SIZE], pl.FP32]],
        x: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
        y: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
        done: pl.InOut[pld.DistributedTensor[[1, 16], pl.INT32]],
        out: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
    ) -> None:
        _, sent_x, sent_y = send_pair(inp, status, x, y)
        receive_pair(sent_x, sent_y, done, out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[2, 1, SIZE], pl.FP32],
        status: pl.InOut[pl.Tensor[[2, 1, SIZE], pl.FP32]],
        outputs: pl.Out[pl.Tensor[[2, 1, SIZE], pl.FP32]],
    ) -> None:
        x_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
        y_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
        done_buf = pld.alloc_window_buffer(64)
        for rank in pl.range(pld.world_size()):
            x = pld.window(x_buf, [1, SIZE], dtype=pl.FP32)
            y = pld.window(y_buf, [1, SIZE], dtype=pl.FP32)
            done = pld.window(done_buf, [1, 16], dtype=pl.INT32)
            chip_orch(inputs[rank], status[rank], x, y, done, outputs[rank], worker=rank)

    return host_orch


def _build_controlled_put(*, nocqe_prefix: bool, row_loop: bool = False, configured: bool = False):
    row = SIZE // 16
    quarter = SIZE // 4
    half = SIZE // 2

    @pl.jit.incore
    def fill(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[2, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[2, SIZE], pl.FP32]:
        return pl.store(pl.load(inp, [0, 0], [1, SIZE]), [0, 0], data)

    @pl.jit.incore
    def rendezvous(
        # Ordering-only input: run the rendezvous after the preceding data writer.
        dep: pl.Tensor[[2, SIZE], pl.FP32],
        signal: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
    ) -> pld.DistributedTensor[[2, 1], pl.INT32]:
        rank = pld.rank(pld.get_comm_ctx(signal))
        peer = 1 - rank
        pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.Set)
        pld.system.wait(signal, offsets=[peer, 0], expected=1, cmp=pld.WaitCmp.Ge)
        return signal

    @pl.jit.incore
    def controlled_put(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        # Ordering-only input: both ranks must finish initialization before PUT.
        ready: pld.DistributedTensor[[2, 1], pl.INT32],
        scratch: pl.InOut[pl.Tensor[[1, SIZE], pl.FP32]],
        data: pl.InOut[pld.DistributedTensor[[2, SIZE], pl.FP32]],
    ) -> tuple[pl.Tensor[[1, SIZE], pl.FP32], pld.DistributedTensor[[2, SIZE], pl.FP32]]:
        ctx = pld.get_comm_ctx(data)
        peer = 1 - pld.rank(ctx)
        session = pld.system.make_session(ctx)
        flat_src = pl.tensor.view(inp, [SIZE])
        flat_dst = pl.tensor.view(data, [2 * SIZE])
        if row_loop:
            # Compare the same 15 + 1 publication schedule on one peer and jetty.
            # The last row carries the Final payload and covers the preceding prefix.
            if configured:
                session.set_config(
                    cqe_policy=pld.UrmaCqePolicy.NoCqe, submit_mode=pld.AsyncSubmitMode.Defer, batch_size=16
                )
            for index in pl.range(15):
                src = pl.tensor.view(flat_src, [row], offsets=[index * row])
                dst = pl.tensor.view(flat_dst, [row], offsets=[SIZE + index * row])
                if configured:
                    pld.tensor.put_async_event(dst, peer, src, session=session)
                else:
                    pld.tile.put_async(
                        dst,
                        peer,
                        src,
                        session,
                        cqe_policy=pld.UrmaCqePolicy.NoCqe,
                        submit_mode=pld.AsyncSubmitMode.Defer,
                        batch_size=16,
                    )
            src_final = pl.tensor.view(flat_src, [row], offsets=[15 * row])
            dst_final = pl.tensor.view(flat_dst, [row], offsets=[SIZE + 15 * row])
            if configured:
                session.set_config(
                    cqe_policy=pld.UrmaCqePolicy.Final, submit_mode=pld.AsyncSubmitMode.DeferAndSubmit
                )
                _, event = pld.tensor.put_async_event(dst_final, peer, src_final, session=session)
            else:
                _, event = pld.tile.put_async(
                    dst_final,
                    peer,
                    src_final,
                    session,
                    cqe_policy=pld.UrmaCqePolicy.Final,
                    submit_mode=pld.AsyncSubmitMode.DeferAndSubmit,
                )
            ok = pld.system.wait_event(event)
            if not ok:
                scratch = pl.store(pl.tile.full([1, SIZE], dtype=pl.FP32, value=-1.0), [0, 0], scratch)
        elif nocqe_prefix:
            # Keep the prefix and Final on the same session and peer so the Final
            # covers this queue's NoCqe writes. With batch_size omitted, the prefix
            # stays staged until DeferAndSubmit publishes it with the last quarter.
            for index in pl.unroll(3):
                src = pl.tensor.view(flat_src, [quarter], offsets=[index * quarter])
                dst = pl.tensor.view(flat_dst, [quarter], offsets=[SIZE + index * quarter])
                pld.tile.put_async(
                    dst,
                    peer,
                    src,
                    session,
                    cqe_policy=pld.UrmaCqePolicy.NoCqe,
                    submit_mode=pld.AsyncSubmitMode.Defer,
                )
            src_final = pl.tensor.view(flat_src, [quarter], offsets=[3 * quarter])
            dst_final = pl.tensor.view(flat_dst, [quarter], offsets=[SIZE + 3 * quarter])
            _, event = pld.tile.put_async(
                dst_final,
                peer,
                src_final,
                session,
                cqe_policy=pld.UrmaCqePolicy.Final,
                submit_mode=pld.AsyncSubmitMode.DeferAndSubmit,
            )
            ok = pld.system.wait_event(event)
            if not ok:
                scratch = pl.store(pl.tile.full([1, SIZE], dtype=pl.FP32, value=-1.0), [0, 0], scratch)
        else:
            # The first PUT stages one request below 8. The second call compares
            # its threshold of 2 with the queue's accumulated count and publishes
            # both requests. Issue both before waiting: a wait never flushes work.
            left = pl.tensor.view(flat_dst, [half], offsets=[SIZE])
            first = pl.tensor.view(flat_src, [half], offsets=[0])
            _, e1 = pld.tile.put_async(
                left, peer, first, session, submit_mode=pld.AsyncSubmitMode.Defer, batch_size=8
            )
            right = pl.tensor.view(flat_dst, [half], offsets=[SIZE + half])
            second = pl.tensor.view(flat_src, [half], offsets=[half])
            _, e2 = pld.tile.put_async(
                right, peer, second, session, submit_mode=pld.AsyncSubmitMode.Defer, batch_size=2
            )
            ok1 = pld.system.wait_event(e1)
            ok2 = pld.system.wait_event(e2)
            if (not ok1) or (not ok2):
                scratch = pl.store(pl.tile.full([1, SIZE], dtype=pl.FP32, value=-1.0), [0, 0], scratch)
        return scratch, data

    @pl.jit.incore
    def readback(
        data: pl.Tensor[[2, SIZE], pl.FP32],
        # Ordering-only input: the peer must finish PUT before local readback.
        done: pld.DistributedTensor[[2, 1], pl.INT32],
        out: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
    ) -> pl.Tensor[[1, SIZE], pl.FP32]:
        return pl.store(pl.load(data, [1, 0], [1, SIZE]), [0, 0], out)

    @pl.jit
    def chip_orch(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        scratch: pl.InOut[pl.Tensor[[1, SIZE], pl.FP32]],
        data: pl.InOut[pld.DistributedTensor[[2, SIZE], pl.FP32]],
        ready: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        done: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        out: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
    ) -> None:
        initialized = fill(inp, data)
        ready_signal = rendezvous(initialized, ready)
        _, transferred = controlled_put(inp, ready_signal, scratch, initialized)
        done_signal = rendezvous(transferred, done)
        readback(transferred, done_signal, out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[2, 1, SIZE], pl.FP32],
        scratch: pl.InOut[pl.Tensor[[2, 1, SIZE], pl.FP32]],
        outputs: pl.Out[pl.Tensor[[2, 1, SIZE], pl.FP32]],
    ) -> None:
        data_buf = pld.alloc_window_buffer(2 * SIZE * pl.FP32.get_byte())
        ready_buf = pld.alloc_window_buffer(64)
        done_buf = pld.alloc_window_buffer(64)
        for rank in pl.range(pld.world_size()):
            data = pld.window(data_buf, [2, SIZE], dtype=pl.FP32)
            ready = pld.window(ready_buf, [2, 1], dtype=pl.INT32)
            done = pld.window(done_buf, [2, 1], dtype=pl.INT32)
            chip_orch(inputs[rank], scratch[rank], data, ready, done, outputs[rank], device=rank)

    return host_orch


def _build_controlled_get(*, nocqe_prefix: bool, tile_size: int = SIZE, configured: bool = False):
    SIZE = tile_size  # noqa: N806 - closed over by IR shape annotations
    quarter = SIZE // 4
    half = SIZE // 2
    rank_stride = float(SIZE)
    half_stride = float(half)

    @pl.jit.incore
    def controlled_get(
        data: pld.DistributedTensor[[1, SIZE], pl.FP32],
        ready: pld.DistributedTensor[[2, 8], pl.INT32],
        scratch: pl.InOut[pl.Tensor[[1, SIZE], pl.FP32]],
    ) -> pl.Tensor[[1, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(data)
        peer = 1 - pld.rank(ctx)
        session = pld.system.make_session(ctx)
        flat_src = pl.tensor.view(data, [SIZE])
        flat_dst = pl.tensor.view(scratch, [SIZE])
        if nocqe_prefix:
            for index in pl.unroll(3):
                src = pl.tensor.view(flat_src, [quarter], offsets=[index * quarter])
                dst = pl.tensor.view(flat_dst, [quarter], offsets=[index * quarter])
                pld.tile.get_async(
                    dst,
                    peer,
                    src,
                    session,
                    cqe_policy=pld.UrmaCqePolicy.NoCqe,
                    submit_mode=pld.AsyncSubmitMode.Defer,
                )
            src_final = pl.tensor.view(flat_src, [quarter], offsets=[3 * quarter])
            dst_final = pl.tensor.view(flat_dst, [quarter], offsets=[3 * quarter])
            _, event = pld.tile.get_async(
                dst_final,
                peer,
                src_final,
                session,
                cqe_policy=pld.UrmaCqePolicy.Final,
                submit_mode=pld.AsyncSubmitMode.DeferAndSubmit,
            )
            ok = pld.system.wait_event(event)
            if not ok:
                pl.store(pl.tile.full([1, 8], dtype=pl.FP32, value=-1.0), [0, 0], scratch)
        else:
            # Both calls target the same peer and default single jetty. Only the second threshold publishes.
            left = pl.tensor.view(flat_dst, [half], offsets=[0])
            first = pl.tensor.view(flat_src, [half], offsets=[0])
            if configured:
                session.set_config(submit_mode=pld.AsyncSubmitMode.Defer, batch_size=8)
                _, e1 = pld.tensor.get_async_event(left, peer, first, session=session)
            else:
                _, e1 = pld.tile.get_async(
                    left, peer, first, session, submit_mode=pld.AsyncSubmitMode.Defer, batch_size=8
                )
            right = pl.tensor.view(flat_dst, [half], offsets=[half])
            second = pl.tensor.view(flat_src, [half], offsets=[half])
            if configured:
                session.set_config(submit_mode=pld.AsyncSubmitMode.Defer, batch_size=2)
                _, e2 = pld.tensor.get_async_event(right, peer, second, session=session)
            else:
                _, e2 = pld.tile.get_async(
                    right, peer, second, session, submit_mode=pld.AsyncSubmitMode.Defer, batch_size=2
                )
            ok1 = pld.system.wait_event(e1)
            ok2 = pld.system.wait_event(e2)
            if not ok1:
                pl.store(pl.tile.full([1, 8], dtype=pl.FP32, value=-1.0), [0, 0], scratch)
            if not ok2:
                pl.store(pl.tile.full([1, 8], dtype=pl.FP32, value=-1.0), [0, half], scratch)
        # The per-rank input ramps differ by SIZE and change each host round.
        # Read both halves on the issuing AIV after the final completion.
        local_base = pl.read(data, [0, 0])
        peer_base = local_base + rank_stride
        if peer == 0:
            peer_base = local_base - rank_stride
        if (pl.read(scratch, [0, 0]) != peer_base) or (
            pl.read(scratch, [0, half]) != peer_base + half_stride
        ):
            pl.store(pl.tile.full([1, 8], dtype=pl.FP32, value=-1.0), [0, 0], scratch)
        return scratch

    return controlled_get


def _build_gather_put_from_scratch(window_rows: int, gather_pattern: str, *, tile_size: int):
    """Build the plain-GM PUT cases, including source reuse after a successful wait."""
    SIZE = tile_size  # noqa: N806 - closed over by IR shape annotations
    repeated_put = gather_pattern == "repeat"
    readonly_put = gather_pattern == "readonly"
    alias_put = gather_pattern == "alias"
    tensor_wait = gather_pattern == "tensor_wait"
    wait_put = tensor_wait or gather_pattern == "wait"

    @pl.jit.incore
    def gather_put_from_scratch(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        ready: pld.DistributedTensor[[2, 8], pl.INT32],
        scratch: pl.InOut[pl.Tensor[[1, SIZE], pl.FP32]],
        data: pl.InOut[pld.DistributedTensor[[window_rows, SIZE], pl.FP32]],
    ) -> tuple[pl.Tensor[[1, SIZE], pl.FP32], pld.DistributedTensor[[window_rows, SIZE], pl.FP32]]:
        ctx = pld.get_comm_ctx(data)
        session = pld.system.make_session(ctx)
        dst = pl.tensor.view(data, [1, SIZE], offsets=[1, 0])
        peer = 1 - pld.rank(ctx)
        if readonly_put:
            src = inp
        else:
            src = pl.store(pl.load(inp, [0, 0], [1, SIZE]), [0, 0], scratch)
        if alias_put:
            transfer_src = pl.tensor.view(src, [1, SIZE], offsets=[0, 0])
        else:
            transfer_src = src
        if tensor_wait:
            _, event = pld.tensor.put_async_event(dst, peer, transfer_src, session=session)
        else:
            _, event = pld.tile.put_async(dst, peer, transfer_src, session)
        if wait_put:
            # Reuse the source on the issuing AIV as soon as the PUT succeeds.
            # The peer must still see the original payload, never this sentinel.
            ok = pld.system.wait_event(event)
            if ok:
                scratch = pl.store(pl.tile.full([1, SIZE], dtype=pl.FP32, value=-1.0), [0, 0], scratch)
        else:
            pld.system.defer_wait_event(event, session)
        if repeated_put:
            dst_next = pl.tensor.view(data, [1, SIZE], offsets=[2, 0])
            _, next_event = pld.tile.put_async(dst_next, peer, src, session)
            pld.system.defer_wait_event(next_event, session)
        return scratch, data

    return gather_put_from_scratch


def _build_local_async(case: str, gather_pattern: str = "store", *, tile_size: int = SIZE):
    """Exchange peer data using ordinary GM or a second row of the registered window."""
    SIZE = tile_size  # noqa: N806 - closed over by IR shape annotations
    registered_dst = case == "scatter_get_registered_dst"
    tensor_put = case == "tensor_put_event"
    tensor_get = case in ("tensor_get_event", "tensor_get_wait")
    native_get = case == "tensor_get_wait"
    scatter_into_scratch = case == "scatter_get_plain_dst"
    gather_from_scratch = case == "gather_put_plain_src"
    gather = gather_from_scratch or case == "gather_put_registered_src"
    repeated_put = gather_pattern == "repeat"
    window_rows = 3 if repeated_put else (2 if registered_dst or gather else 1)
    output_rows = 2 if repeated_put else 1
    readback_row = window_rows - output_rows

    @pl.jit.incore
    def fill(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[window_rows, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[window_rows, SIZE], pl.FP32]:
        return pl.store(pl.load(inp, [0, 0], [1, SIZE]), [0, 0], data)

    @pl.jit.incore
    def rendezvous(
        dep: pl.Tensor[[window_rows, SIZE], pl.FP32],
        signal: pl.InOut[pld.DistributedTensor[[2, 8], pl.INT32]],
    ) -> pld.DistributedTensor[[2, 8], pl.INT32]:
        # dep orders publication after its producer's asynchronous completion.
        rank = pld.rank(pld.get_comm_ctx(signal))
        peer = 1 - rank
        pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.Set)
        pld.system.wait(signal, offsets=[peer, 0], expected=1, cmp=pld.WaitCmp.Ge)
        # Persistent workers reuse both signal windows. Clear the local flag
        # after observing the peer so the next invocation waits for fresh data.
        # Each signal occupies one aligned 32-byte row for the local store.
        return pl.store(pl.tile.full([1, 8], dtype=pl.INT32, value=0), [peer, 0], signal)

    @pl.jit.incore
    def put_local(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        ready: pld.DistributedTensor[[2, 8], pl.INT32],
        data: pl.InOut[pld.DistributedTensor[[window_rows, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[window_rows, SIZE], pl.FP32]:
        peer = 1 - pld.rank(pld.get_comm_ctx(data))
        # inp is a normal device allocation, never a communication-window view.
        if tensor_put:
            session = pld.system.make_session(pld.get_comm_ctx(data))
            after, event = pld.tensor.put_async_event(data, peer, inp, session=session)
            pld.system.defer_wait_event(event)
            return after
        else:
            return pld.tensor.put_async(data, peer, inp)

    @pl.jit.incore
    def get_local(
        data: pld.DistributedTensor[[window_rows, SIZE], pl.FP32],
        ready: pld.DistributedTensor[[2, 8], pl.INT32],
        scratch: pl.InOut[pl.Tensor[[1, SIZE], pl.FP32]],
    ) -> pl.Tensor[[1, SIZE], pl.FP32]:
        ctx = pld.get_comm_ctx(data)
        peer = 1 - pld.rank(ctx)
        if tensor_get:
            session = pld.system.make_session(ctx)
            after, event = pld.tensor.get_async_event(scratch, peer, data, session=session)
            if native_get:
                ok = pld.system.wait_event(event)
                if not ok:
                    # Peer inputs are positive. Poison the checked payload on a failed wait.
                    after = pl.store(pl.tile.full([1, SIZE], dtype=pl.FP32, value=-1.0), [0, 0], after)
            else:
                pld.system.defer_wait_event(event, session)
            return after
        elif scatter_into_scratch:
            session = pld.system.make_session(ctx)
            after, event = pld.tile.get_async(scratch, peer, data, session)
            pld.system.defer_wait_event(event, session)
            return after
        else:
            return pld.tensor.get_async(scratch, peer, data)

    fetch_local = (
        _build_controlled_get(
            nocqe_prefix=case == "scatter_get_nocqe_final",
            tile_size=SIZE,
            configured=case == "session_get_batch_commit",
        )
        if case in ("scatter_get_nocqe_final", "scatter_get_batch_commit", "session_get_batch_commit")
        else get_local
    )

    @pl.jit.incore
    def scatter_get_local(
        ready: pld.DistributedTensor[[2, 8], pl.INT32],
        data: pl.InOut[pld.DistributedTensor[[window_rows, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[window_rows, SIZE], pl.FP32]:
        # Read the peer's first row into the local window's second row.
        ctx = pld.get_comm_ctx(data)
        session = pld.system.make_session(ctx)
        src = pl.tensor.view(data, [1, SIZE], offsets=[0, 0])
        dst = pl.tensor.view(data, [1, SIZE], offsets=[1, 0])
        _after, event = pld.tile.get_async(dst, 1 - pld.rank(ctx), src, session)
        pld.system.defer_wait_event(event, session)
        return data

    @pl.jit.incore
    def gather_put_local(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        ready: pld.DistributedTensor[[2, 8], pl.INT32],
        data: pl.InOut[pld.DistributedTensor[[window_rows, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[window_rows, SIZE], pl.FP32]:
        # The mirror of scatter_get_local: PUT's window-bound endpoint is the
        # destination, so the offset is taken from dst and re-based onto the peer.
        ctx = pld.get_comm_ctx(data)
        session = pld.system.make_session(ctx)
        src = pl.tensor.view(data, [1, SIZE], offsets=[0, 0])
        dst = pl.tensor.view(data, [1, SIZE], offsets=[1, 0])
        peer = 1 - pld.rank(ctx)
        src = pl.store(pl.load(inp, [0, 0], [1, SIZE]), [0, 0], src)
        _after, event = pld.tile.put_async(dst, peer, src, session)
        pld.system.defer_wait_event(event, session)
        return data

    gather_put_from_scratch = _build_gather_put_from_scratch(window_rows, gather_pattern, tile_size=SIZE)

    @pl.jit.incore
    def readback(
        data: pl.Tensor[[window_rows, SIZE], pl.FP32],
        done: pld.DistributedTensor[[2, 8], pl.INT32],
        out: pl.Out[pl.Tensor[[output_rows, SIZE], pl.FP32]],
    ) -> pl.Tensor[[output_rows, SIZE], pl.FP32]:
        return pl.store(pl.load(data, [readback_row, 0], [output_rows, SIZE]), [0, 0], out)

    @pl.jit
    def chip_put(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        scratch: pl.InOut[pl.Tensor[[1, SIZE], pl.FP32]],
        data: pl.InOut[pld.DistributedTensor[[window_rows, SIZE], pl.FP32]],
        ready: pl.InOut[pld.DistributedTensor[[2, 8], pl.INT32]],
        done: pl.InOut[pld.DistributedTensor[[2, 8], pl.INT32]],
        out: pl.Out[pl.Tensor[[output_rows, SIZE], pl.FP32]],
    ) -> None:
        initialized = fill(inp, data)
        ready_signal = rendezvous(initialized, ready)
        transferred = put_local(inp, ready_signal, initialized)
        done_signal = rendezvous(transferred, done)
        readback(transferred, done_signal, out)

    @pl.jit
    def chip_get(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        scratch: pl.InOut[pl.Tensor[[1, SIZE], pl.FP32]],
        data: pl.InOut[pld.DistributedTensor[[window_rows, SIZE], pl.FP32]],
        ready: pl.InOut[pld.DistributedTensor[[2, 8], pl.INT32]],
        done: pl.InOut[pld.DistributedTensor[[2, 8], pl.INT32]],
        out: pl.Out[pl.Tensor[[output_rows, SIZE], pl.FP32]],
    ) -> None:
        initialized = fill(inp, data)
        ready_signal = rendezvous(initialized, ready)
        transferred = fetch_local(initialized, ready_signal, scratch)
        done_signal = rendezvous(transferred, done)
        readback(transferred, done_signal, out)

    @pl.jit
    def chip_scatter_get(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        scratch: pl.InOut[pl.Tensor[[1, SIZE], pl.FP32]],
        data: pl.InOut[pld.DistributedTensor[[window_rows, SIZE], pl.FP32]],
        ready: pl.InOut[pld.DistributedTensor[[2, 8], pl.INT32]],
        done: pl.InOut[pld.DistributedTensor[[2, 8], pl.INT32]],
        out: pl.Out[pl.Tensor[[output_rows, SIZE], pl.FP32]],
    ) -> None:
        initialized = fill(inp, data)
        ready_signal = rendezvous(initialized, ready)
        transferred = scatter_get_local(ready_signal, initialized)
        done_signal = rendezvous(transferred, done)
        readback(transferred, done_signal, out)

    @pl.jit
    def chip_gather_put(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        scratch: pl.InOut[pl.Tensor[[1, SIZE], pl.FP32]],
        data: pl.InOut[pld.DistributedTensor[[window_rows, SIZE], pl.FP32]],
        ready: pl.InOut[pld.DistributedTensor[[2, 8], pl.INT32]],
        done: pl.InOut[pld.DistributedTensor[[2, 8], pl.INT32]],
        out: pl.Out[pl.Tensor[[output_rows, SIZE], pl.FP32]],
    ) -> None:
        # Seed a distinct payload so a stale read fails the correctness check.
        initialized = fill(scratch, data)
        ready_signal = rendezvous(initialized, ready)
        if gather_from_scratch:
            _, transferred = gather_put_from_scratch(inp, ready_signal, scratch, initialized)
        else:
            transferred = gather_put_local(inp, ready_signal, initialized)
        done_signal = rendezvous(transferred, done)
        readback(transferred, done_signal, out)

    chip_orch = {
        "put_plain_src": chip_put,
        "tensor_put_event": chip_put,
        "tensor_get_event": chip_get,
        "tensor_get_wait": chip_get,
        "get_plain_dst": chip_get,
        "scatter_get_registered_dst": chip_scatter_get,
        "scatter_get_plain_dst": chip_get,
        "scatter_get_nocqe_final": chip_get,
        "scatter_get_batch_commit": chip_get,
        "session_get_batch_commit": chip_get,
        "gather_put_registered_src": chip_gather_put,
        "gather_put_plain_src": chip_gather_put,
    }[case]

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[2, 1, SIZE], pl.FP32],
        scratch: pl.InOut[pl.Tensor[[2, 1, SIZE], pl.FP32]],
        outputs: pl.Out[pl.Tensor[[2, output_rows, SIZE], pl.FP32]],
    ) -> None:
        data_buf = pld.alloc_window_buffer(window_rows * SIZE * pl.FP32.get_byte())
        ready_buf = pld.alloc_window_buffer(64)
        done_buf = pld.alloc_window_buffer(64)
        for rank in pl.range(pld.world_size()):
            data = pld.window(data_buf, [window_rows, SIZE], dtype=pl.FP32)
            ready = pld.window(ready_buf, [2, 8], dtype=pl.INT32)
            done = pld.window(done_buf, [2, 8], dtype=pl.INT32)
            chip_orch(inputs[rank], scratch[rank], data, ready, done, outputs[rank], device=rank)

    return host_orch


def _check_gather_put_payloads(compiled, test_config: RunConfig, *, check_source_reuse: bool = False) -> None:
    """Check every peer payload over successive submissions to one prepared worker."""
    param_infos, _, _ = compiled._get_metadata()
    tile_size = int(param_infos[0].shape[2])
    output_rows = int(param_infos[2].shape[1])
    inputs = torch.arange(2 * tile_size, dtype=torch.float32).reshape(2, 1, tile_size).share_memory_()
    scratch = torch.full_like(inputs, -17).share_memory_()
    outputs = torch.zeros((2, output_rows, tile_size), dtype=torch.float32).share_memory_()
    rounds = int(os.environ.get("PYPTO_PUT_STRESS_ROUNDS", str(REPEATS)))
    run_config = RunConfig(platform=test_config.platform)
    artifact_name = compiled.output_dir.name
    # Keep the worker and registered domains alive across stress rounds.
    with compiled.prepare(run_config, persistent=True) as worker:
        for round_index in range(rounds):
            inputs.add_(10000)
            scratch.fill_(-17)
            outputs.zero_()
            worker(inputs, scratch, outputs, config=run_config)
            if check_source_reuse:
                assert torch.all(scratch == -1), "PUT wait failed or the source was not reused"
            torch.testing.assert_close(
                outputs,
                inputs.flip(0).expand_as(outputs),
                rtol=0,
                atol=0,
                msg=lambda message: f"{artifact_name} round {round_index}/{rounds}: {message}",
            )


@pytest.mark.platforms("a5", reason="URMA async transfers require the A5 backend")
@pytest.mark.multi_card(2)
@pytest.mark.stages("compile")
@st.cases(
    *[
        pytest.param(
            st.case(
                functools.partial(_build_local_async, "gather_put_plain_src", pattern),
                name=f"urma_gather_put_payload_control_{pattern}",
            ),
            id=pattern,
        )
        for pattern in ("readonly", "repeat", "alias", "wait", "tensor_wait")
    ]
)
def test_gather_put_payload_control(case_run, test_config):
    """Check peer payloads across source aliasing, repeated reads and reuse after a native wait."""
    _check_gather_put_payloads(
        case_run.compiled, test_config, check_source_reuse=case_run.case.name.endswith("_wait")
    )


_SCRATCH_DST_CASES = (
    "tensor_get_event",
    "tensor_get_wait",
    "get_plain_dst",
    "scatter_get_plain_dst",
    "scatter_get_nocqe_final",
    "scatter_get_batch_commit",
    "session_get_batch_commit",
)

_PLAIN_LOCAL_ENDPOINT_NAMES = (
    "tensor_put_event",
    "put_plain_src",
    "scatter_get_registered_dst",
    "gather_put_registered_src",
    *_SCRATCH_DST_CASES,
)


@pytest.mark.platforms("a5", reason="URMA async transfers require the A5 backend")
@pytest.mark.multi_card(2)
@pytest.mark.stages("compile")
@st.cases(
    *[
        pytest.param(
            st.case(
                functools.partial(_build_local_async, endpoint_case),
                name=f"urma_plain_local_async_{endpoint_case}",
            ),
            id=endpoint_case,
        )
        for endpoint_case in _PLAIN_LOCAL_ENDPOINT_NAMES
    ]
)
def test_plain_local_async_endpoint(case_run, test_config):
    """The consumer reads the peer data after the transfer task completes."""
    compiled = case_run.compiled
    is_scratch_dst = case_run.case.name.endswith(_SCRATCH_DST_CASES)
    inputs = torch.arange(2 * SIZE, dtype=torch.float32).reshape(2, 1, SIZE)
    scratch = torch.full_like(inputs, -17)
    outputs = torch.zeros_like(inputs)
    for round_index in range(REPEATS):
        inputs.add_(10000)
        scratch.fill_(-17)
        outputs.zero_()
        compiled(inputs, scratch, outputs, config=RunConfig(platform=test_config.platform))
        assert torch.equal(outputs, inputs.flip(0)), f"round {round_index}: local endpoint mismatch"
        if is_scratch_dst:
            assert torch.equal(scratch, inputs.flip(0)), f"round {round_index}: GET destination mismatch"


@pytest.mark.platforms("a5", reason="URMA async transfers require the A5 backend")
@pytest.mark.multi_card(2)
@pytest.mark.stages("compile")
@st.cases(
    *[
        pytest.param(
            st.case(
                functools.partial(
                    _build_controlled_put,
                    nocqe_prefix=case == "gather_put_nocqe_final",
                    row_loop=case in ("session_put_rows", "tile_put_rows"),
                    configured=case == "session_put_rows",
                ),
                name=f"urma_{case}",
            ),
            id=case,
        )
        for case in ("gather_put_nocqe_final", "gather_put_batch_commit", "session_put_rows", "tile_put_rows")
    ],
    pytest.param(
        st.case(functools.partial(_build_two_window_put, use_final=False), name="urma_pair"), id="two_windows"
    ),
    pytest.param(
        st.case(functools.partial(_build_two_window_put, use_final=True), name="urma_pair_final"),
        id="two_windows_final",
    ),
)
def test_controlled_gather_put(case_run, test_config):
    """Check PUT completion for deferred batches and two windows sharing one workspace.

    ``status`` is a separate GM buffer, not the transfer destination window, so
    the WAIT boolean is asserted independently of payload equality (issue #3808).
    """
    inputs = torch.arange(2 * SIZE, dtype=torch.float32).reshape(2, 1, SIZE)
    status = torch.zeros_like(inputs)
    outputs = torch.zeros_like(inputs)
    compiled = case_run.compiled
    for round_index in range(REPEATS):
        inputs.add_(10000)
        status.zero_()
        outputs.zero_()
        compiled(inputs, status, outputs, config=RunConfig(platform=test_config.platform))
        assert torch.all(status == 0), f"round {round_index}: controlled PUT wait reported failure"
        assert torch.equal(outputs, inputs.flip(0)), f"round {round_index}: controlled PUT mismatch"


def _replay_plain_local_async(
    output_dir: str, device_ids: list[int], cases: tuple[str, ...] = ("put_plain_src", "get_plain_dst")
) -> None:
    """Replay card-free prebuilt artifacts and inputs under a two-device allocation."""
    root = Path(output_dir)
    results = []
    for name in cases:
        compiled = DistributedCompiledProgram.from_dir(
            root / name,
            distributed_config=DistributedConfig(device_ids=device_ids, num_sub_workers=0),
        )
        for round_index, (inputs, scratch, outputs, expected) in enumerate(
            torch.load(root / "inputs.pt", weights_only=True)
        ):
            compiled(inputs, scratch, outputs, config=RunConfig(platform="a5"))
            assert torch.equal(outputs, expected), f"{name} round {round_index}: output mismatch"
            if name in _SCRATCH_DST_CASES:
                assert torch.equal(scratch, expected), f"GET round {round_index}: destination mismatch"
            result = dict(
                case=name,
                round=round_index,
                ranks=2,
                bytes_per_rank=SIZE * 4,
                max_abs_error=float((outputs - expected).abs().max()),
                passed=True,
            )
            results.append(result)
            print(json.dumps(result), flush=True)
    (root / "results.json").write_text(json.dumps(dict(devices=device_ids, results=results), indent=2) + "\n")


if __name__ == "__main__":
    pytest.main([__file__, "-v", *sys.argv[1:]])
