# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L3 distributed ST: host-orchestrator ``pld.tensor.reduce_scatter`` builtin dispatch."""

import sys
from typing import Any

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from harness import st

SIZE = 64
NR = pl.dynamic("world_size")


def _expected_reduce_scatter(inputs: torch.Tensor, n_ranks: int) -> torch.Tensor:
    chunks = [sum(inputs[r, j] for r in range(n_ranks)) for j in range(n_ranks)]
    return torch.stack(chunks).reshape(n_ranks, 1, SIZE)


def _make_rank_inputs(n_ranks: int, round_offset: float = 0.0) -> torch.Tensor:
    """Build distinct per-rank rows; ``round_offset`` distinguishes reuse rounds."""
    rows = [
        torch.arange(
            r * 100.0 + round_offset, r * 100.0 + round_offset + n_ranks * SIZE, dtype=torch.float32
        ).reshape(n_ranks, SIZE)
        for r in range(n_ranks)
    ]
    return torch.stack(rows)


@pl.program
class HostTensorReduceScatter:
    @pl.function(type=pl.FunctionType.InCore)
    def publish_step(
        self,
        inp: pl.Tensor[[NR, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[NR, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[NR, SIZE], pl.FP32]:
        for j in pl.range(NR):
            chunk = pl.load(inp, [j, 0], [1, SIZE])
            data = pl.store(chunk, [j, 0], data)
        return data

    @pl.function(type=pl.FunctionType.Orchestration)
    def publish_orch(
        self,
        inp: pl.Tensor[[NR, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[NR, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[NR, SIZE], pl.FP32]:
        return self.publish_step(inp, data)

    @pl.function(type=pl.FunctionType.InCore)
    def consume_step(
        self,
        data: pld.DistributedTensor[[NR, SIZE], pl.FP32],
        out: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
        my_rank: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[1, SIZE], pl.FP32]:
        acc = pl.load(data, [my_rank, 0], [1, SIZE])
        return pl.store(acc, [0, 0], out)

    @pl.function(type=pl.FunctionType.Orchestration)
    def consume_orch(
        self,
        data: pld.DistributedTensor[[NR, SIZE], pl.FP32],
        out: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
        my_rank: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[1, SIZE], pl.FP32]:
        return self.consume_step(data, out, my_rank)

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host_orch(
        self,
        inputs: pl.Tensor[[NR, NR, SIZE], pl.FP32],
        outputs: pl.Out[pl.Tensor[[NR, 1, SIZE], pl.FP32]],
    ) -> pl.Tensor[[NR, 1, SIZE], pl.FP32]:
        data_buf = pld.alloc_window_buffer(NR * SIZE * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())

        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [NR, SIZE], dtype=pl.FP32)
            self.publish_orch(inputs[r], data, device=r)

        data = pld.window(data_buf, [NR, SIZE], dtype=pl.FP32)
        signal = pld.window(signal_buf, [pld.world_size()], dtype=pl.INT32)
        data = pld.tensor.reduce_scatter(data, signal, op=pld.ReduceOp.Sum)

        for r in pl.range(pld.world_size()):
            self.consume_orch(data, outputs[r], r, device=r)

        return outputs


def _build_host_reduce_scatter_signal_reuse_program():
    """Host reduce_scatter reusing ONE signal buffer across 2 back-to-back calls.

    The self-clearing epilogue restores the AtomicAdd cells to 0 after each
    call; without it the second call's Ge(1) wait passes on stale credits.
    """
    ROUNDS = 2

    @pl.program
    class HostTensorReduceScatterSignalReuse:
        @pl.function(type=pl.FunctionType.InCore)
        def publish_step(
            self,
            inp: pl.Tensor[[NR, SIZE], pl.FP32],
            data: pl.InOut[pld.DistributedTensor[[NR, SIZE], pl.FP32]],
        ) -> pld.DistributedTensor[[NR, SIZE], pl.FP32]:
            for j in pl.range(NR):
                chunk = pl.load(inp, [j, 0], [1, SIZE])
                data = pl.store(chunk, [j, 0], data)
            return data

        @pl.function(type=pl.FunctionType.Orchestration)
        def publish_orch(
            self,
            inp: pl.Tensor[[NR, SIZE], pl.FP32],
            data: pl.InOut[pld.DistributedTensor[[NR, SIZE], pl.FP32]],
        ) -> pld.DistributedTensor[[NR, SIZE], pl.FP32]:
            return self.publish_step(inp, data)

        @pl.function(type=pl.FunctionType.InCore)
        def consume_step(
            self,
            data: pld.DistributedTensor[[NR, SIZE], pl.FP32],
            out: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
            my_rank: pl.Scalar[pl.INT32],
        ) -> pl.Tensor[[1, SIZE], pl.FP32]:
            acc = pl.load(data, [my_rank, 0], [1, SIZE])
            return pl.store(acc, [0, 0], out)

        @pl.function(type=pl.FunctionType.Orchestration)
        def consume_orch(
            self,
            data: pld.DistributedTensor[[NR, SIZE], pl.FP32],
            out: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
            my_rank: pl.Scalar[pl.INT32],
        ) -> pl.Tensor[[1, SIZE], pl.FP32]:
            return self.consume_step(data, out, my_rank)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(
            self,
            inputs: pl.Tensor[[ROUNDS, NR, NR, SIZE], pl.FP32],
            outputs: pl.Out[pl.Tensor[[ROUNDS, NR, 1, SIZE], pl.FP32]],
        ) -> pl.Tensor[[ROUNDS, NR, 1, SIZE], pl.FP32]:
            data_buf = pld.alloc_window_buffer(NR * SIZE * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())
            signal = pld.window(signal_buf, [pld.world_size()], dtype=pl.INT32)

            for r in pl.range(pld.world_size()):
                data = pld.window(data_buf, [NR, SIZE], dtype=pl.FP32)
                self.publish_orch(inputs[0, r], data, worker=r)

            for rd in pl.range(ROUNDS):
                data = pld.window(data_buf, [NR, SIZE], dtype=pl.FP32)
                data = pld.tensor.reduce_scatter(data, signal, op=pld.ReduceOp.Sum)
                for r in pl.range(pld.world_size()):
                    _out, read_done = pl.submit(self.consume_orch, data, outputs[rd, r], r, worker=r)
                    # Finish reading this rank's result before overwriting its window.
                    if rd + 1 < ROUNDS:
                        next_data = pld.window(data_buf, [NR, SIZE], dtype=pl.FP32)
                        _data, _published = pl.submit(
                            self.publish_orch, inputs[rd + 1, r], next_data, worker=r, deps=[read_done]
                        )
            return outputs

    return HostTensorReduceScatterSignalReuse


def _make_reduce_scatter_reuse_param(n_ranks: int) -> Any:
    rounds = 2
    return pytest.param(
        st.case(
            _build_host_reduce_scatter_signal_reuse_program,
            name=f"l3_host_reduce_scatter_signal_reuse_p{n_ranks}",
            inputs={
                "inputs": st.tensor(
                    (rounds, n_ranks, n_ranks, SIZE),
                    pl.FP32,
                    init=lambda: torch.stack(
                        [_make_rank_inputs(n_ranks, round_offset=rd * 10000.0) for rd in range(rounds)]
                    ),
                ),
                "outputs": st.zeros((rounds, n_ranks, 1, SIZE), pl.FP32),
            },
            golden=lambda t: torch.stack(
                [_expected_reduce_scatter(t["inputs"][rd], n_ranks) for rd in range(t["inputs"].shape[0])]
            ),
            atol=1e-8,
        ),
        marks=pytest.mark.multi_card(n_ranks),
        id=str(n_ranks),
    )


class TestL3HostTensorReduceScatter:
    @pytest.mark.multi_card(2)
    @st.cases(
        st.case(
            HostTensorReduceScatter,
            name="l3_host_reduce_scatter_p2",
            inputs={
                "inputs": st.tensor((2, 2, SIZE), pl.FP32, init=lambda: _make_rank_inputs(2)),
                "outputs": st.zeros((2, 1, SIZE), pl.FP32),
            },
            golden=lambda t: _expected_reduce_scatter(t["inputs"], 2),
            atol=1e-8,
        ),
    )
    def test_host_tensor_reduce_scatter(self, case_run):
        case_run.assert_passed()
        assert case_run.work_dir is not None

        variant_dir = case_run.work_dir / "next_levels" / "builtin.tensor.reduce_scatter__sum__fp32"
        assert variant_dir.is_dir()
        assert (variant_dir / "kernel_config.py").is_file()

    @st.cases(_make_reduce_scatter_reuse_param(2), _make_reduce_scatter_reuse_param(4))
    def test_host_tensor_reduce_scatter_signal_reuse(self, case_run):
        """Reuse ONE signal buffer across 2 back-to-back reduce_scatter calls."""
        case_run.assert_passed()
        assert case_run.work_dir is not None

        variant_dir = case_run.work_dir / "next_levels" / "builtin.tensor.reduce_scatter__sum__fp32"
        assert variant_dir.is_dir()


if __name__ == "__main__":
    pytest.main([__file__, "-v", *sys.argv[1:]])
