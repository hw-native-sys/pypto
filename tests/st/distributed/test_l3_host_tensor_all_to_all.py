# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L3 distributed ST: host-orchestrator ``pld.tensor.all_to_all`` builtin dispatch.

Validates the HOST-level all-to-all collective lowers through
``LowerHostTensorCollectives`` and produces correct rank-ordered personalized
exchange via the hand-written ``builtin.tensor.all_to_all`` kernel.

The HOST lowering path detects ``pld.tensor.all_to_all`` in ``host_orch`` and
lowers it to ``builtin.tensor.all_to_all`` per chip.  The exchange uses a
push-based TPUT pattern with TWO DISTINCT windows:

  1. **Stage** (``stage_step``): each rank writes its per-destination chunks
     into ``stage_buf`` — a window used ONLY as a TPUT source, never as an
     incoming-push destination.
  2. **All-to-all** (``builtin.tensor.all_to_all``): kernel pushes
     ``stage_buf[dest, :]`` to each peer's ``data_buf`` window via in-kernel
     TPUT and synchronises visibility.
  3. **Consume** (``consume_step``): each rank reads its own ``data_buf``
     window via ``pl.load`` (peers already placed their chunks there via
     in-kernel TPUT).

``stage_buf`` and ``data_buf`` must be separate windows — reusing one buffer
for both roles is a genuine cross-process data race (see the builtin kernel
template's kernel.cpp.in for the full explanation).

ST coverage: P=2 and P=4 (skips when fewer devices are available).
"""

import sys
from typing import Any

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from harness import st

SIZE = 64
NR = pl.dynamic("world_size")


def _expected_all_to_all(inputs: torch.Tensor) -> torch.Tensor:
    """Golden: output[rank, src, j] = inputs[src, rank, j] (rank src's chunk
    destined for rank ``rank`` lands in rank's slot ``src``). Input-dependent so
    distinct per-round data propagates to the expected output."""
    return inputs.permute(1, 0, 2)


def _make_rank_inputs(n_ranks: int, round_offset: float = 0.0, *, size: int = SIZE) -> torch.Tensor:
    """Each rank r fills input[r, d, j] = r * 1000 + d * 100 + j (+ round_offset)."""
    r = torch.arange(n_ranks, dtype=torch.float32).view(-1, 1, 1)
    d = torch.arange(n_ranks, dtype=torch.float32).view(1, -1, 1)
    j = torch.arange(size, dtype=torch.float32).view(1, 1, -1)
    return round_offset + r * 1000 + d * 100 + j


@pl.program
class HostTensorAllToAll:
    @pl.function(type=pl.FunctionType.InCore)
    def stage_step(
        self,
        inp: pl.Tensor[[NR, SIZE], pl.FP32],
        stage: pl.Out[pld.DistributedTensor[[NR, SIZE], pl.FP32]],
        my_rank: pl.Scalar[pl.INT32],
    ):
        for dest in pl.range(NR):
            chunk = pl.load(inp, [dest, 0], [1, SIZE])
            stage = pl.store(chunk, [dest, 0], stage)

    @pl.function(type=pl.FunctionType.Orchestration)
    def stage_orch(
        self,
        inp: pl.Tensor[[NR, SIZE], pl.FP32],
        stage: pl.Out[pld.DistributedTensor[[NR, SIZE], pl.FP32]],
        my_rank: pl.Scalar[pl.INT32],
    ):
        self.stage_step(inp, stage, my_rank)

    @pl.function(type=pl.FunctionType.InCore)
    def consume_step(
        self,
        data: pld.DistributedTensor[[NR, SIZE], pl.FP32],
        out: pl.Out[pl.Tensor[[NR, SIZE], pl.FP32]],
    ) -> pl.Tensor[[NR, SIZE], pl.FP32]:
        for src in pl.range(NR):
            row = pl.load(data, [src, 0], [1, SIZE])
            out = pl.store(row, [src, 0], out)
        return out

    @pl.function(type=pl.FunctionType.Orchestration)
    def consume_orch(
        self,
        data: pld.DistributedTensor[[NR, SIZE], pl.FP32],
        out: pl.Out[pl.Tensor[[NR, SIZE], pl.FP32]],
    ) -> pl.Tensor[[NR, SIZE], pl.FP32]:
        return self.consume_step(data, out)

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host_orch(
        self,
        inputs: pl.Tensor[[NR, NR, SIZE], pl.FP32],
        outputs: pl.Out[pl.Tensor[[NR, NR, SIZE], pl.FP32]],
    ) -> pl.Tensor[[NR, NR, SIZE], pl.FP32]:
        stage_buf = pld.alloc_window_buffer(pld.world_size() * SIZE * pl.FP32.get_byte())
        data_buf = pld.alloc_window_buffer(pld.world_size() * SIZE * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())

        for r in pl.range(pld.world_size()):
            stage = pld.window(stage_buf, [pld.world_size(), SIZE], dtype=pl.FP32)
            self.stage_orch(inputs[r], stage, r, device=r)

        stage = pld.window(stage_buf, [pld.world_size(), SIZE], dtype=pl.FP32)
        data = pld.window(data_buf, [pld.world_size(), SIZE], dtype=pl.FP32)
        signal = pld.window(signal_buf, [pld.world_size()], dtype=pl.INT32)
        data = pld.tensor.all_to_all(stage, data, signal)

        for r in pl.range(pld.world_size()):
            self.consume_orch(data, outputs[r], device=r)

        return outputs


def _build_host_all_to_all_signal_reuse_program(size: int):
    """Host all_to_all reusing ONE signal buffer across 2 back-to-back calls.

    The self-clearing epilogue restores the AtomicAdd(+1) cells to 0 after each
    call; without it the second call's Ge(1) wait passes on the stale
    satisfied cell.
    """
    ROUNDS = 2
    # Align local staging to 32 bytes while keeping the transferred row exact.
    stage_cols = (size + 7) // 8 * 8

    @pl.program
    class HostTensorAllToAllSignalReuse:
        @pl.function(type=pl.FunctionType.InCore)
        def stage_step(
            self,
            inp: pl.Tensor[[NR, size], pl.FP32],
            stage: pl.Out[pld.DistributedTensor[[NR, size], pl.FP32]],
        ):
            for dest in pl.range(NR):
                chunk = pl.load(inp, [dest, 0], [1, stage_cols], valid_shape=[1, size])
                stage = pl.store(chunk, [dest, 0], stage)

        @pl.function(type=pl.FunctionType.Orchestration)
        def stage_orch(
            self,
            inp: pl.Tensor[[NR, size], pl.FP32],
            stage: pl.Out[pld.DistributedTensor[[NR, size], pl.FP32]],
        ):
            self.stage_step(inp, stage)

        @pl.function(type=pl.FunctionType.InCore)
        def consume_step(
            self,
            data: pld.DistributedTensor[[NR, size], pl.FP32],
            out: pl.Out[pl.Tensor[[NR, size], pl.FP32]],
        ) -> pl.Tensor[[NR, size], pl.FP32]:
            for src in pl.range(NR):
                row = pl.load(data, [src, 0], [1, stage_cols], valid_shape=[1, size])
                out = pl.store(row, [src, 0], out)
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def consume_orch(
            self,
            data: pld.DistributedTensor[[NR, size], pl.FP32],
            out: pl.Out[pl.Tensor[[NR, size], pl.FP32]],
        ) -> pl.Tensor[[NR, size], pl.FP32]:
            return self.consume_step(data, out)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(
            self,
            inputs: pl.Tensor[[ROUNDS, NR, NR, size], pl.FP32],
            outputs: pl.Out[pl.Tensor[[ROUNDS, NR, NR, size], pl.FP32]],
        ) -> pl.Tensor[[ROUNDS, NR, NR, size], pl.FP32]:
            stage_buf_1 = pld.alloc_window_buffer(pld.world_size() * size * pl.FP32.get_byte())
            stage_buf_2 = pld.alloc_window_buffer(pld.world_size() * size * pl.FP32.get_byte())
            data_buf_1 = pld.alloc_window_buffer(pld.world_size() * size * pl.FP32.get_byte())
            data_buf_2 = pld.alloc_window_buffer(pld.world_size() * size * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())
            signal = pld.window(signal_buf, [pld.world_size()], dtype=pl.INT32)

            # Round 1 — distinct stage/data windows per round, ONE shared signal.
            for r in pl.range(pld.world_size()):
                stage = pld.window(stage_buf_1, [pld.world_size(), size], dtype=pl.FP32)
                self.stage_orch(inputs[0, r], stage, device=r)
            stage = pld.window(stage_buf_1, [pld.world_size(), size], dtype=pl.FP32)
            data = pld.window(data_buf_1, [pld.world_size(), size], dtype=pl.FP32)
            data = pld.tensor.all_to_all(stage, data, signal)
            for r in pl.range(pld.world_size()):
                self.consume_orch(data, outputs[0, r], device=r)

            # Round 2 — reuse the same signal.
            for r in pl.range(pld.world_size()):
                stage = pld.window(stage_buf_2, [pld.world_size(), size], dtype=pl.FP32)
                self.stage_orch(inputs[1, r], stage, device=r)
            stage = pld.window(stage_buf_2, [pld.world_size(), size], dtype=pl.FP32)
            data = pld.window(data_buf_2, [pld.world_size(), size], dtype=pl.FP32)
            data = pld.tensor.all_to_all(stage, data, signal)
            for r in pl.range(pld.world_size()):
                self.consume_orch(data, outputs[1, r], device=r)
            return outputs

    return HostTensorAllToAllSignalReuse


def _make_all_to_all_param(n_ranks: int) -> Any:
    return pytest.param(
        st.case(
            HostTensorAllToAll,
            name=f"l3_host_all_to_all_p{n_ranks}",
            inputs={
                "inputs": st.tensor(
                    (n_ranks, n_ranks, SIZE),
                    pl.FP32,
                    init=lambda: _make_rank_inputs(n_ranks),
                ),
                "outputs": st.zeros((n_ranks, n_ranks, SIZE), pl.FP32),
            },
            golden=lambda t: _expected_all_to_all(t["inputs"]),
            atol=1e-8,
        ),
        marks=pytest.mark.multi_card(n_ranks),
        id=str(n_ranks),
    )


def _make_all_to_all_reuse_param(n_ranks: int, size: int = SIZE) -> Any:
    rounds = 2
    suffix = "" if size == SIZE else f"_width_{size}"
    return pytest.param(
        st.case(
            lambda: _build_host_all_to_all_signal_reuse_program(size),
            name=f"l3_host_all_to_all_signal_reuse_p{n_ranks}{suffix}",
            inputs={
                "inputs": st.tensor(
                    (rounds, n_ranks, n_ranks, size),
                    pl.FP32,
                    init=lambda: torch.stack(
                        [
                            _make_rank_inputs(n_ranks, round_offset=rd * 10000.0, size=size)
                            for rd in range(rounds)
                        ]
                    ),
                ),
                "outputs": st.zeros((rounds, n_ranks, n_ranks, size), pl.FP32),
            },
            golden=lambda t: torch.stack(
                [_expected_all_to_all(t["inputs"][rd]) for rd in range(t["inputs"].shape[0])]
            ),
            atol=1e-8,
        ),
        marks=pytest.mark.multi_card(n_ranks),
        id=f"{n_ranks}{suffix}",
    )


class TestL3HostTensorAllToAll:
    """L3 distributed runtime: HOST-level all-to-all via builtin dispatch."""

    @st.cases(_make_all_to_all_param(2), _make_all_to_all_param(4))
    def test_host_tensor_all_to_all(self, case_run):
        """Compile and run host-level all-to-all for P in {2, 4}."""
        case_run.assert_passed()
        assert case_run.work_dir is not None

        variant_dir = case_run.work_dir / "next_levels" / "builtin.tensor.all_to_all__fp32"
        assert variant_dir.is_dir(), f"expected {variant_dir}"
        assert (variant_dir / "kernel_config.py").is_file()

    @st.cases(_make_all_to_all_reuse_param(2), _make_all_to_all_reuse_param(4))
    def test_host_tensor_all_to_all_signal_reuse(self, case_run):
        """Reuse ONE signal buffer across 2 back-to-back all_to_all calls."""
        case_run.assert_passed()
        assert case_run.work_dir is not None

        variant_dir = case_run.work_dir / "next_levels" / "builtin.tensor.all_to_all__fp32"
        assert variant_dir.is_dir()

    @st.cases(
        _make_all_to_all_reuse_param(2, 16383),
        _make_all_to_all_reuse_param(4, 16384),
        _make_all_to_all_reuse_param(2, 16385),
    )
    def test_host_tensor_all_to_all_transfer_boundary(self, case_run):
        """Reuse the signal below, at and one element past two 8,192-element transfers."""
        case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v", *sys.argv[1:]])
