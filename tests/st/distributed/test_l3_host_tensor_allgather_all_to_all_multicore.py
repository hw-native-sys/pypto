# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Multicore HOST allgather + all_to_all regression (Chunk 2).

Full implementation of the Chunk 1 scaffold. Each test builds a
``@pl.program`` that stages per-rank chunks, dispatches the composite
collective with ``core_num > 1`` (new HOST builtin AIV grid), and verifies:

- Output correctness (per-rank chunks arrive at the right slot)
- Per-lane signal self-clear (each active block's lane returns to 0)
- No deadlock at ``active_blocks > 1``

Shape mirrors ``test_l3_host_tensor_broadcast_reduce_scatter_multicore.py``,
adapted for the push family's destination-slice partition.
"""

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from pypto.ir import DistributedConfig
from pypto.runtime import RunConfig


def _build_multicore_allgather_program(n_ranks: int, size: int, core_num: int, signal_stride: int):
    """Build a @pl.program that dispatches multicore HOST allgather.

    Each rank stages its own [1, size] chunk in a window, then calls
    ``pld.tensor.allgather(stage, data, signal, core_num=core_num)``.
    The kernel pushes this rank's row into every peer's ``data[my_rank, :]``
    via per-destination-slice partition.
    """
    nr = n_ranks
    sz = size
    cores = core_num
    stride = signal_stride
    stage_rows = 8 if sz == 1 else 1
    stage_cols = 1 if sz == 1 else ((sz + 7) // 8) * 8
    signal_stage_cols = ((signal_stride + 7) // 8) * 8
    consume_rows = 8 if sz == 1 else nr
    consume_cols = 1 if sz == 1 else ((sz + 7) // 8) * 8

    @pl.jit.incore
    def publish_step(
        inp: pl.Tensor[[1, sz], pl.FP32],
        stage: pl.InOut[pld.DistributedTensor[[1, sz], pl.FP32]],
    ) -> pld.DistributedTensor[[1, sz], pl.FP32]:
        local = pl.load(inp, [0, 0], [stage_rows, stage_cols], valid_shape=[1, sz])
        return pl.store(local, [0, 0], stage)

    @pl.jit
    def publish_orch(
        inp: pl.Tensor[[1, sz], pl.FP32],
        stage: pl.InOut[pld.DistributedTensor[[1, sz], pl.FP32]],
    ) -> pld.DistributedTensor[[1, sz], pl.FP32]:
        return publish_step(inp, stage)

    @pl.jit.incore
    def consume_step(
        data: pld.DistributedTensor[[nr, sz], pl.FP32],
        signal: pld.DistributedTensor[[nr, stride], pl.INT32],
        out: pl.Out[pl.Tensor[[nr, sz], pl.FP32]],
        signal_out: pl.Out[pl.Tensor[[nr, stride], pl.INT32]],
    ) -> tuple[pl.Tensor[[nr, sz], pl.FP32], pl.Tensor[[nr, stride], pl.INT32]]:
        ctx = pld.get_comm_ctx(signal)
        my_rank = pld.rank(ctx)
        for peer in pl.range(nr):
            if peer != my_rank:
                for lane in pl.range(cores):
                    pld.system.wait(
                        signal=signal,
                        offsets=[peer, lane],
                        expected=0,
                        cmp=pld.WaitCmp.Eq,
                    )
        gathered = pl.load(data, [0, 0], [consume_rows, consume_cols], valid_shape=[nr, sz])
        out = pl.store(gathered, [0, 0], out)
        signal_values = pl.load(signal, [0, 0], [nr, signal_stage_cols], valid_shape=[nr, stride])
        signal_out = pl.store(signal_values, [0, 0], signal_out)
        return out, signal_out

    @pl.jit
    def consume_orch(
        data: pld.DistributedTensor[[nr, sz], pl.FP32],
        signal: pld.DistributedTensor[[nr, stride], pl.INT32],
        out: pl.Out[pl.Tensor[[nr, sz], pl.FP32]],
        signal_out: pl.Out[pl.Tensor[[nr, stride], pl.INT32]],
    ) -> tuple[pl.Tensor[[nr, sz], pl.FP32], pl.Tensor[[nr, stride], pl.INT32]]:
        return consume_step(data, signal, out, signal_out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[nr, 1, sz], pl.FP32],
        outputs: pl.Out[pl.Tensor[[nr, nr, sz], pl.FP32]],
        signal_outputs: pl.Out[pl.Tensor[[nr, nr, stride], pl.INT32]],
    ) -> tuple[pl.Tensor[[nr, nr, sz], pl.FP32], pl.Tensor[[nr, nr, stride], pl.INT32]]:
        stage_buf = pld.alloc_window_buffer(sz * pl.FP32.get_byte())
        data_buf = pld.alloc_window_buffer(nr * sz * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(pld.world_size() * stride * pl.INT32.get_byte())

        for rank in pl.range(pld.world_size()):
            stage = pld.window(stage_buf, [1, sz], dtype=pl.FP32)
            publish_orch(inputs[rank], stage, device=rank)

        stage = pld.window(stage_buf, [1, sz], dtype=pl.FP32)
        data = pld.window(data_buf, [nr, sz], dtype=pl.FP32)
        signal = pld.window(signal_buf, [pld.world_size(), stride], dtype=pl.INT32)
        data = pld.tensor.allgather(stage, data, signal, core_num=cores)

        for rank in pl.range(pld.world_size()):
            consume_orch(data, signal, outputs[rank], signal_outputs[rank], device=rank)
        return outputs, signal_outputs

    return host_orch


def _build_multicore_all_to_all_program(n_ranks: int, size: int, core_num: int, signal_stride: int):
    """Build a @pl.program that dispatches multicore HOST all_to_all.

    Each rank stages a [NR, size] input (``input[dest, :]`` is the chunk for
    rank ``dest``), then calls ``pld.tensor.all_to_all(input, data, signal,
    core_num=core_num)``. The kernel pushes ``input[dest]`` → peer ``dest``'s
    ``data[my_rank, :]`` via the same per-destination-slice partition.
    """
    nr = n_ranks
    sz = size
    cores = core_num
    stride = signal_stride
    stage_rows = 8 if sz == 1 else nr
    stage_cols = 1 if sz == 1 else ((sz + 7) // 8) * 8
    signal_stage_cols = ((signal_stride + 7) // 8) * 8
    consume_rows = 8 if sz == 1 else nr
    consume_cols = 1 if sz == 1 else ((sz + 7) // 8) * 8

    @pl.jit.incore
    def publish_step(
        inp: pl.Tensor[[nr, sz], pl.FP32],
        stage: pl.InOut[pld.DistributedTensor[[nr, sz], pl.FP32]],
    ) -> pld.DistributedTensor[[nr, sz], pl.FP32]:
        local = pl.load(inp, [0, 0], [stage_rows, stage_cols], valid_shape=[nr, sz])
        return pl.store(local, [0, 0], stage)

    @pl.jit
    def publish_orch(
        inp: pl.Tensor[[nr, sz], pl.FP32],
        stage: pl.InOut[pld.DistributedTensor[[nr, sz], pl.FP32]],
    ) -> pld.DistributedTensor[[nr, sz], pl.FP32]:
        return publish_step(inp, stage)

    @pl.jit.incore
    def consume_step(
        data: pld.DistributedTensor[[nr, sz], pl.FP32],
        signal: pld.DistributedTensor[[nr, stride], pl.INT32],
        out: pl.Out[pl.Tensor[[nr, sz], pl.FP32]],
        signal_out: pl.Out[pl.Tensor[[nr, stride], pl.INT32]],
    ) -> tuple[pl.Tensor[[nr, sz], pl.FP32], pl.Tensor[[nr, stride], pl.INT32]]:
        ctx = pld.get_comm_ctx(signal)
        my_rank = pld.rank(ctx)
        for peer in pl.range(nr):
            if peer != my_rank:
                for lane in pl.range(cores):
                    pld.system.wait(
                        signal=signal,
                        offsets=[peer, lane],
                        expected=0,
                        cmp=pld.WaitCmp.Eq,
                    )
        received = pl.load(data, [0, 0], [consume_rows, consume_cols], valid_shape=[nr, sz])
        out = pl.store(received, [0, 0], out)
        signal_values = pl.load(signal, [0, 0], [nr, signal_stage_cols], valid_shape=[nr, stride])
        signal_out = pl.store(signal_values, [0, 0], signal_out)
        return out, signal_out

    @pl.jit
    def consume_orch(
        data: pld.DistributedTensor[[nr, sz], pl.FP32],
        signal: pld.DistributedTensor[[nr, stride], pl.INT32],
        out: pl.Out[pl.Tensor[[nr, sz], pl.FP32]],
        signal_out: pl.Out[pl.Tensor[[nr, stride], pl.INT32]],
    ) -> tuple[pl.Tensor[[nr, sz], pl.FP32], pl.Tensor[[nr, stride], pl.INT32]]:
        return consume_step(data, signal, out, signal_out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[nr, nr, sz], pl.FP32],
        outputs: pl.Out[pl.Tensor[[nr, nr, sz], pl.FP32]],
        signal_outputs: pl.Out[pl.Tensor[[nr, nr, stride], pl.INT32]],
    ) -> tuple[pl.Tensor[[nr, nr, sz], pl.FP32], pl.Tensor[[nr, nr, stride], pl.INT32]]:
        stage_buf = pld.alloc_window_buffer(nr * sz * pl.FP32.get_byte())
        data_buf = pld.alloc_window_buffer(nr * sz * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(pld.world_size() * stride * pl.INT32.get_byte())

        for rank in pl.range(pld.world_size()):
            stage = pld.window(stage_buf, [nr, sz], dtype=pl.FP32)
            publish_orch(inputs[rank], stage, device=rank)

        stage = pld.window(stage_buf, [nr, sz], dtype=pl.FP32)
        data = pld.window(data_buf, [nr, sz], dtype=pl.FP32)
        signal = pld.window(signal_buf, [pld.world_size(), stride], dtype=pl.INT32)
        data = pld.tensor.all_to_all(stage, data, signal, core_num=cores)

        for rank in pl.range(pld.world_size()):
            consume_orch(data, signal, outputs[rank], signal_outputs[rank], device=rank)
        return outputs, signal_outputs

    return host_orch


# ============================================================================
# allgather multicore
# ============================================================================


class TestL3HostTensorAllGatherMulticore:
    """Multicore HOST allgather regression gate."""

    @pytest.mark.parametrize(
        ("n_ranks", "core_num", "size", "signal_stride"),
        [
            pytest.param(2, 2, 1, 2, id="p2-c2-idle-lane"),
            pytest.param(2, 4, 4127, 6, id="p2-c4-wide-stride"),
            pytest.param(4, 2, 1041, 2, id="p4-c2-multichunk"),
            pytest.param(4, 2, 260, 2, id="p4-c2-tail-260"),
            pytest.param(4, 3, 1024, 3, id="p4-c3-uneven-dest-slice"),
        ],
    )
    def test_multicore_output_and_signal_lanes(
        self, test_config, device_ids, n_ranks, core_num, size, signal_stride
    ):
        if len(device_ids) < n_ranks:
            pytest.skip(f"multicore host allgather P={n_ranks} needs {n_ranks} devices, got {device_ids}")

        inputs = torch.stack(
            [
                torch.arange(r * 1000.0, r * 1000.0 + size, dtype=torch.float32).reshape(1, size)
                for r in range(n_ranks)
            ]
        )
        outputs = torch.zeros((n_ranks, n_ranks, size), dtype=torch.float32)
        signal_outputs = torch.zeros((n_ranks, n_ranks, signal_stride), dtype=torch.int32)

        host_orch = _build_multicore_allgather_program(n_ranks, size, core_num, signal_stride)
        compiled = host_orch.compile(
            inputs,
            outputs,
            signal_outputs,
            config=RunConfig(
                platform=test_config.platform,
                distributed_config=DistributedConfig(device_ids=device_ids[:n_ranks], num_sub_workers=0),
            ),
        )
        compiled(inputs, outputs, signal_outputs, config=RunConfig(platform=test_config.platform))

        # Every rank's output[src] must equal input[src, 0] (that rank's own chunk).
        expected = torch.stack([inputs[:, 0]] * n_ranks)
        assert torch.allclose(outputs, expected, rtol=1e-4, atol=1e-5), (
            f"multicore host allgather P={n_ranks}, C={core_num}, size={size} mismatch: "
            f"max diff = {(outputs - expected).abs().max().item()}"
        )
        for rank in range(n_ranks):
            for peer in range(n_ranks):
                if peer == rank:
                    continue
                assert torch.all(signal_outputs[rank, peer, :core_num] == 0), (
                    f"signal lane not self-cleared for P={n_ranks}, C={core_num}, size={size}, "
                    f"stride={signal_stride}, receiver={rank}, sender={peer}: "
                    f"got {signal_outputs[rank, peer].tolist()}"
                )


# ============================================================================
# all_to_all multicore
# ============================================================================


class TestL3HostTensorAllToAllMulticore:
    """Multicore HOST all_to_all regression gate."""

    @pytest.mark.parametrize(
        ("n_ranks", "core_num", "size", "signal_stride"),
        [
            pytest.param(2, 2, 1, 2, id="p2-c2-idle-lane"),
            pytest.param(2, 4, 4127, 6, id="p2-c4-wide-stride"),
            pytest.param(4, 2, 1041, 2, id="p4-c2-multichunk"),
            pytest.param(4, 2, 260, 2, id="p4-c2-tail-260"),
            pytest.param(4, 3, 1024, 3, id="p4-c3-uneven-dest-slice"),
        ],
    )
    def test_multicore_output_and_signal_lanes(
        self, test_config, device_ids, n_ranks, core_num, size, signal_stride
    ):
        if len(device_ids) < n_ranks:
            pytest.skip(f"multicore host all_to_all P={n_ranks} needs {n_ranks} devices, got {device_ids}")

        # inputs[rank, dest, :] is the payload rank sends to dest.
        inputs = torch.stack(
            [
                torch.stack(
                    [
                        torch.arange(
                            rank * 10000.0 + dest * 1000.0,
                            rank * 10000.0 + dest * 1000.0 + size,
                            dtype=torch.float32,
                        )
                        for dest in range(n_ranks)
                    ]
                )
                for rank in range(n_ranks)
            ]
        )
        outputs = torch.zeros((n_ranks, n_ranks, size), dtype=torch.float32)
        signal_outputs = torch.zeros((n_ranks, n_ranks, signal_stride), dtype=torch.int32)

        host_orch = _build_multicore_all_to_all_program(n_ranks, size, core_num, signal_stride)
        compiled = host_orch.compile(
            inputs,
            outputs,
            signal_outputs,
            config=RunConfig(
                platform=test_config.platform,
                distributed_config=DistributedConfig(device_ids=device_ids[:n_ranks], num_sub_workers=0),
            ),
        )
        compiled(inputs, outputs, signal_outputs, config=RunConfig(platform=test_config.platform))

        # Every rank's output[src] must equal input[src, my_rank]
        # — the chunk that src sent to this rank.
        expected = torch.stack(
            [torch.stack([inputs[src, my_rank] for src in range(n_ranks)]) for my_rank in range(n_ranks)]
        )
        assert torch.allclose(outputs, expected, rtol=1e-4, atol=1e-5), (
            f"multicore host all_to_all P={n_ranks}, C={core_num}, size={size} mismatch: "
            f"max diff = {(outputs - expected).abs().max().item()}"
        )
        for rank in range(n_ranks):
            for peer in range(n_ranks):
                if peer == rank:
                    continue
                assert torch.all(signal_outputs[rank, peer, :core_num] == 0), (
                    f"signal lane not self-cleared for P={n_ranks}, C={core_num}, size={size}, "
                    f"stride={signal_stride}, receiver={rank}, sender={peer}: "
                    f"got {signal_outputs[rank, peer].tolist()}"
                )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
