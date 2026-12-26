# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L3 distributed ST: host-orchestrator ``pld.tensor.broadcast`` builtin dispatch."""

import sys
from typing import Any

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from harness import st

SIZE = 64
ROOT_RANK = 0
NR = pl.dynamic("NR")


def _expected_broadcast(inputs: torch.Tensor, root: int = ROOT_RANK) -> torch.Tensor:
    root_row = inputs[root, 0]
    return torch.stack([root_row] * inputs.shape[0]).unsqueeze(1)


def _make_rank_inputs(n_ranks: int, round_offset: float = 0.0) -> torch.Tensor:
    """Build distinct per-rank rows; ``round_offset`` distinguishes reuse rounds."""
    rows = [
        torch.arange(r * 100.0 + round_offset, r * 100.0 + round_offset + SIZE, dtype=torch.float32).reshape(
            1, SIZE
        )
        for r in range(n_ranks)
    ]
    return torch.stack(rows)


@pl.jit.incore
def publish_step(
    inp: pl.Tensor[[1, SIZE], pl.FP32],
    data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
    my_rank: pl.Scalar[pl.INT32],
) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
    if my_rank == ROOT_RANK:
        local = pl.load(inp, [0, 0], [1, SIZE])
        return pl.store(local, [0, 0], data)
    return data


@pl.jit
def publish_orch(
    inp: pl.Tensor[[1, SIZE], pl.FP32],
    data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
    my_rank: pl.Scalar[pl.INT32],
) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
    return publish_step(inp, data, my_rank)


@pl.jit.incore
def consume_step(
    data: pld.DistributedTensor[[1, SIZE], pl.FP32],
    out: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
) -> pl.Tensor[[1, SIZE], pl.FP32]:
    acc = pl.load(data, [0, 0], [1, SIZE])
    return pl.store(acc, [0, 0], out)


@pl.jit
def consume_orch(
    data: pld.DistributedTensor[[1, SIZE], pl.FP32],
    out: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
) -> pl.Tensor[[1, SIZE], pl.FP32]:
    return consume_step(data, out)


@pl.jit.host
def host_orch(
    inputs: pl.Tensor[[NR, 1, SIZE], pl.FP32],
    outputs: pl.Out[pl.Tensor[[NR, 1, SIZE], pl.FP32]],
) -> pl.Tensor[[NR, 1, SIZE], pl.FP32]:
    data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
    signal_buf = pld.alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())

    for r in pl.range(pld.world_size()):
        data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
        publish_orch(inputs[r], data, r, device=r)

    data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
    signal = pld.window(signal_buf, [pld.world_size()], dtype=pl.INT32)
    data = pld.tensor.broadcast(data, signal, root=ROOT_RANK)

    for r in pl.range(pld.world_size()):
        consume_orch(data, outputs[r], device=r)

    return outputs


def _build_host_broadcast_signal_reuse_program():
    """Host broadcast reusing ONE signal buffer across 2 back-to-back calls.

    The self-clearing epilogue restores the AtomicAdd cells to 0 after each
    call; without it the second call's Ge(1) wait passes on stale credits.
    """
    ROUNDS = 2

    @pl.jit.incore
    def publish_step(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
        my_rank: pl.Scalar[pl.INT32],
    ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
        if my_rank == ROOT_RANK:
            local = pl.load(inp, [0, 0], [1, SIZE])
            return pl.store(local, [0, 0], data)
        return data

    @pl.jit
    def publish_orch(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
        my_rank: pl.Scalar[pl.INT32],
    ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
        return publish_step(inp, data, my_rank)

    @pl.jit.incore
    def consume_step(
        data: pld.DistributedTensor[[1, SIZE], pl.FP32],
        out: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
    ) -> pl.Tensor[[1, SIZE], pl.FP32]:
        acc = pl.load(data, [0, 0], [1, SIZE])
        return pl.store(acc, [0, 0], out)

    @pl.jit
    def consume_orch(
        data: pld.DistributedTensor[[1, SIZE], pl.FP32],
        out: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
    ) -> pl.Tensor[[1, SIZE], pl.FP32]:
        return consume_step(data, out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[ROUNDS, NR, 1, SIZE], pl.FP32],
        outputs: pl.Out[pl.Tensor[[ROUNDS, NR, 1, SIZE], pl.FP32]],
    ) -> pl.Tensor[[ROUNDS, NR, 1, SIZE], pl.FP32]:
        data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())
        signal = pld.window(signal_buf, [pld.world_size()], dtype=pl.INT32)

        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
            publish_orch(inputs[0, r], data, r, worker=r)

        for rd in pl.range(ROUNDS):
            data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
            data = pld.tensor.broadcast(data, signal, root=ROOT_RANK)
            for r in pl.range(pld.world_size()):
                _out, read_done = pl.submit(consume_orch, data, outputs[rd, r], worker=r)
                # Finish reading this rank's result before overwriting its window.
                if rd + 1 < ROUNDS:
                    next_data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
                    _data, _published = pl.submit(
                        publish_orch, inputs[rd + 1, r], next_data, r, worker=r, deps=[read_done]
                    )
        return outputs

    return host_orch


_HOST_BROADCAST_REUSE = _build_host_broadcast_signal_reuse_program()


def _make_broadcast_reuse_param(n_ranks: int) -> Any:
    rounds = 2
    return pytest.param(
        st.case(
            _HOST_BROADCAST_REUSE,
            name=f"l3_host_broadcast_signal_reuse_p{n_ranks}",
            inputs={
                "inputs": st.tensor(
                    (rounds, n_ranks, 1, SIZE),
                    pl.FP32,
                    init=lambda: torch.stack(
                        [_make_rank_inputs(n_ranks, round_offset=rd * 10000.0) for rd in range(rounds)]
                    ),
                ),
                "outputs": st.zeros((rounds, n_ranks, 1, SIZE), pl.FP32),
            },
            golden=lambda t: torch.stack(
                [_expected_broadcast(t["inputs"][rd]) for rd in range(t["inputs"].shape[0])]
            ),
            atol=1e-8,
        ),
        marks=pytest.mark.multi_card(n_ranks),
        id=str(n_ranks),
    )


class TestL3HostTensorBroadcast:
    @pytest.mark.multi_card(2)
    @st.cases(
        st.case(
            host_orch,
            name="l3_host_broadcast_p2",
            inputs={
                "inputs": st.tensor((2, 1, SIZE), pl.FP32, init=lambda: _make_rank_inputs(2)),
                "outputs": st.zeros((2, 1, SIZE), pl.FP32),
            },
            golden=lambda t: _expected_broadcast(t["inputs"]),
            atol=1e-8,
        ),
    )
    def test_host_tensor_broadcast(self, case_run):
        case_run.assert_passed()
        assert case_run.work_dir is not None

        variant_dir = case_run.work_dir / "next_levels" / "builtin.tensor.broadcast__root0__fp32"
        assert variant_dir.is_dir()
        assert (variant_dir / "kernel_config.py").is_file()

    @st.cases(_make_broadcast_reuse_param(2), _make_broadcast_reuse_param(4))
    def test_host_tensor_broadcast_signal_reuse(self, case_run):
        """Reuse ONE signal buffer across 2 back-to-back broadcast calls."""
        case_run.assert_passed()
        assert case_run.work_dir is not None

        variant_dir = case_run.work_dir / "next_levels" / "builtin.tensor.broadcast__root0__fp32"
        assert variant_dir.is_dir()


if __name__ == "__main__":
    pytest.main([__file__, "-v", *sys.argv[1:]])
