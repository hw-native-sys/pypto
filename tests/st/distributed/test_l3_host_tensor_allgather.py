# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L3 distributed ST: host-orchestrator ``pld.tensor.allgather`` builtin dispatch.

Validates the HOST-level allgather collective lowers through
``LowerHostTensorCollectives`` and produces correct rank-ordered gathered data.

The HOST lowering path detects ``pld.tensor.allgather`` in ``host_orch`` and
lowers it to ``builtin.tensor.allgather`` per chip.  The exchange uses a
push-based TPUT pattern with TWO DISTINCT windows (same constraint as
``all_to_all``):

  1. **Publish** (``publish_step``): each rank stores its single chunk at
     ``stage_buf[0, :]`` — a per-rank ``[1, SIZE]`` window used ONLY as a
     TPUT source.
  2. **Allgather** (``builtin.tensor.allgather``): kernel pushes
     ``stage_buf[0, :]`` to every peer's ``data_buf[my_rank, :]``
     via in-kernel TPUT and synchronises visibility.
  3. **Consume** (``consume_step``): each rank reads its own ``data_buf``
     window via ``pl.load`` (peers already placed their chunks there).

``stage_buf`` (``[1, SIZE]``) and ``data_buf`` (``[NR, SIZE]``) must be
separate windows — reusing one buffer for both roles is a genuine
cross-process data race.

ST coverage: P=2 and P=4 (skips when fewer devices are available).
"""

import re
import sys
from typing import Any

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from harness import st

SIZE = 64
NR = pl.dynamic("world_size")


def _expected_allgather(inputs: torch.Tensor, n_ranks: int) -> torch.Tensor:
    gathered = torch.stack([inputs[r, 0] for r in range(n_ranks)])
    return torch.stack([gathered] * n_ranks).unsqueeze(1)


def _make_rank_inputs(n_ranks: int, round_offset: float = 0.0, *, size: int = SIZE) -> torch.Tensor:
    """Build distinct per-rank rows; ``round_offset`` distinguishes reuse rounds."""
    rows = [
        torch.arange(r * 100.0 + round_offset, r * 100.0 + round_offset + size, dtype=torch.float32).reshape(
            1, size
        )
        for r in range(n_ranks)
    ]
    return torch.stack(rows)


def _build_host_allgather_program():
    @pl.jit.incore
    def publish_step(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        stage: pl.Out[pld.DistributedTensor[[1, SIZE], pl.FP32]],
        my_rank: pl.Scalar[pl.INT32],
        nranks: pl.Scalar[pl.INT32],
    ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
        # Stage local chunk at row 0 of this rank's [1, SIZE] window; kernel
        # pushes stage[0,:] to every peer's target[my_rank,:].
        chunk = pl.load(inp, [0, 0], [1, SIZE])
        stage = pl.store(chunk, [0, 0], stage)
        return stage

    @pl.jit
    def publish_orch(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        stage: pl.Out[pld.DistributedTensor[[1, SIZE], pl.FP32]],
        my_rank: pl.Scalar[pl.INT32],
        nranks: pl.Scalar[pl.INT32],
    ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
        return publish_step(inp, stage, my_rank, nranks)

    @pl.jit.incore
    def consume_step(
        data: pld.DistributedTensor[[NR, SIZE], pl.FP32],
        out: pl.Out[pl.Tensor[[1, NR, SIZE], pl.FP32]],
        nranks: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[1, NR, SIZE], pl.FP32]:
        for j in pl.range(nranks):
            # Local read — data was already pushed into our window by peers
            # via in-kernel TPUT.  No TGET needed.
            row = pl.load(data, [j, 0], [1, SIZE])
            out = pl.store(row, [0, j, 0], out)
        return out

    @pl.jit
    def consume_orch(
        data: pld.DistributedTensor[[NR, SIZE], pl.FP32],
        out: pl.Out[pl.Tensor[[1, NR, SIZE], pl.FP32]],
        nranks: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[1, NR, SIZE], pl.FP32]:
        return consume_step(data, out, nranks)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[NR, 1, SIZE], pl.FP32],
        outputs: pl.Out[pl.Tensor[[NR, 1, NR, SIZE], pl.FP32]],
    ) -> pl.Tensor[[NR, 1, NR, SIZE], pl.FP32]:
        # stage is a per-rank [1, SIZE] staging window (this rank's chunk only);
        # data is the [NR, SIZE] result window peers push into.
        stage_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
        data_buf = pld.alloc_window_buffer(pld.world_size() * SIZE * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())

        for r in pl.range(pld.world_size()):
            stage = pld.window(stage_buf, [1, SIZE], dtype=pl.FP32)
            publish_orch(inputs[r], stage, r, pl.cast(pld.world_size(), pl.INT32), device=r)

        stage = pld.window(stage_buf, [1, SIZE], dtype=pl.FP32)
        data = pld.window(data_buf, [pld.world_size(), SIZE], dtype=pl.FP32)
        # 1-D signal matches the NPU-passing host all_to_all ST.
        signal = pld.window(signal_buf, [pld.world_size()], dtype=pl.INT32)
        data = pld.tensor.allgather(stage, data, signal)

        for r in pl.range(pld.world_size()):
            consume_orch(data, outputs[r], pl.cast(pld.world_size(), pl.INT32), device=r)

        return outputs

    return host_orch


def _build_host_allgather_signal_reuse_program(size: int):
    """Host allgather reusing ONE signal buffer across 2 back-to-back calls.

    The self-clearing epilogue restores the AtomicAdd(+1) cells to 0 after each
    call; without it the second call's Ge(1) wait passes on the stale
    satisfied cell.
    """
    ROUNDS = 2
    # Align local staging to 32 bytes while keeping the transferred row exact.
    stage_cols = (size + 7) // 8 * 8

    @pl.jit.incore
    def publish_step(
        inp: pl.Tensor[[1, size], pl.FP32],
        stage: pl.Out[pld.DistributedTensor[[1, size], pl.FP32]],
        my_rank: pl.Scalar[pl.INT32],
        nranks: pl.Scalar[pl.INT32],
    ) -> pld.DistributedTensor[[1, size], pl.FP32]:
        chunk = pl.load(inp, [0, 0], [1, stage_cols], valid_shape=[1, size])
        stage = pl.store(chunk, [0, 0], stage)
        return stage

    @pl.jit
    def publish_orch(
        inp: pl.Tensor[[1, size], pl.FP32],
        stage: pl.Out[pld.DistributedTensor[[1, size], pl.FP32]],
        my_rank: pl.Scalar[pl.INT32],
        nranks: pl.Scalar[pl.INT32],
    ) -> pld.DistributedTensor[[1, size], pl.FP32]:
        return publish_step(inp, stage, my_rank, nranks)

    @pl.jit.incore
    def consume_step(
        data: pld.DistributedTensor[[NR, size], pl.FP32],
        out: pl.Out[pl.Tensor[[1, NR, size], pl.FP32]],
        nranks: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[1, NR, size], pl.FP32]:
        for j in pl.range(nranks):
            row = pl.load(data, [j, 0], [1, stage_cols], valid_shape=[1, size])
            out = pl.store(row, [0, j, 0], out)
        return out

    @pl.jit
    def consume_orch(
        data: pld.DistributedTensor[[NR, size], pl.FP32],
        out: pl.Out[pl.Tensor[[1, NR, size], pl.FP32]],
        nranks: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[1, NR, size], pl.FP32]:
        return consume_step(data, out, nranks)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[ROUNDS, NR, 1, size], pl.FP32],
        outputs: pl.Out[pl.Tensor[[ROUNDS, NR, 1, NR, size], pl.FP32]],
    ) -> pl.Tensor[[ROUNDS, NR, 1, NR, size], pl.FP32]:
        stage_buf_1 = pld.alloc_window_buffer(size * pl.FP32.get_byte())
        stage_buf_2 = pld.alloc_window_buffer(size * pl.FP32.get_byte())
        data_buf_1 = pld.alloc_window_buffer(pld.world_size() * size * pl.FP32.get_byte())
        data_buf_2 = pld.alloc_window_buffer(pld.world_size() * size * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())
        signal = pld.window(signal_buf, [pld.world_size()], dtype=pl.INT32)

        # Round 1 — distinct stage/data windows per round, ONE shared signal.
        for r in pl.range(pld.world_size()):
            stage = pld.window(stage_buf_1, [1, size], dtype=pl.FP32)
            publish_orch(inputs[0, r], stage, r, pl.cast(pld.world_size(), pl.INT32), device=r)
        stage = pld.window(stage_buf_1, [1, size], dtype=pl.FP32)
        data = pld.window(data_buf_1, [pld.world_size(), size], dtype=pl.FP32)
        data = pld.tensor.allgather(stage, data, signal)
        for r in pl.range(pld.world_size()):
            consume_orch(data, outputs[0, r], pl.cast(pld.world_size(), pl.INT32), device=r)

        # Round 2 — reuse the same signal.
        for r in pl.range(pld.world_size()):
            stage = pld.window(stage_buf_2, [1, size], dtype=pl.FP32)
            publish_orch(inputs[1, r], stage, r, pl.cast(pld.world_size(), pl.INT32), device=r)
        stage = pld.window(stage_buf_2, [1, size], dtype=pl.FP32)
        data = pld.window(data_buf_2, [pld.world_size(), size], dtype=pl.FP32)
        data = pld.tensor.allgather(stage, data, signal)
        for r in pl.range(pld.world_size()):
            consume_orch(data, outputs[1, r], pl.cast(pld.world_size(), pl.INT32), device=r)
        return outputs

    return host_orch


_HOST_ALLGATHER = _build_host_allgather_program()


def _make_allgather_param(n_ranks: int) -> Any:
    return pytest.param(
        st.case(
            _HOST_ALLGATHER,
            name=f"l3_host_allgather_p{n_ranks}",
            inputs={
                "inputs": st.tensor((n_ranks, 1, SIZE), pl.FP32, init=lambda: _make_rank_inputs(n_ranks)),
                "outputs": st.zeros((n_ranks, 1, n_ranks, SIZE), pl.FP32),
            },
            golden=lambda t: _expected_allgather(t["inputs"], n_ranks),
            atol=1e-8,
        ),
        marks=pytest.mark.multi_card(n_ranks),
        id=str(n_ranks),
    )


def _make_allgather_reuse_param(n_ranks: int, size: int = SIZE) -> Any:
    rounds = 2
    suffix = "" if size == SIZE else f"_width_{size}"
    return pytest.param(
        st.case(
            _build_host_allgather_signal_reuse_program(size),
            name=f"l3_host_allgather_signal_reuse_p{n_ranks}{suffix}",
            inputs={
                "inputs": st.tensor(
                    (rounds, n_ranks, 1, size),
                    pl.FP32,
                    init=lambda: torch.stack(
                        [
                            _make_rank_inputs(n_ranks, round_offset=rd * 10000.0, size=size)
                            for rd in range(rounds)
                        ]
                    ),
                ),
                "outputs": st.zeros((rounds, n_ranks, 1, n_ranks, size), pl.FP32),
            },
            golden=lambda t: torch.stack(
                [_expected_allgather(t["inputs"][rd], n_ranks) for rd in range(t["inputs"].shape[0])]
            ),
            atol=1e-8,
        ),
        marks=pytest.mark.multi_card(n_ranks),
        id=f"{n_ranks}{suffix}",
    )


class TestL3HostTensorAllGather:
    @st.cases(_make_allgather_param(2), _make_allgather_param(4))
    def test_host_tensor_allgather(self, case_run):
        case_run.assert_passed()
        assert case_run.work_dir is not None

        # pld.tensor.allgather on HOST lowers to builtin.tensor.allgather
        # per chip (concurrent cross-chip TPUT + barrier).
        variant_dir = case_run.work_dir / "next_levels" / "builtin.tensor.allgather__fp32"
        assert variant_dir.is_dir()
        assert (variant_dir / "kernel_config.py").is_file()

        orch_src = (case_run.work_dir / "orchestration" / "host_orch.py").read_text()
        # The runtime tracks dependencies by storage base. Rows of one tensor would
        # serialize all ranks, so each rank needs its own allocation to make progress.
        token = re.search(r'yield "([^"]+_ord)", .*, max\(world_size, 1\)', orch_src)
        assert token is not None, "expected a separate ordering token per rank"
        submits = [line for line in orch_src.splitlines() if "orch.submit_next_level(" in line]
        assert any("builtin.tensor.allgather" in line for line in submits), submits
        for submit in submits:
            dispatch = re.search(r"(_ta_\d+), config, worker=(\w+)", submit)
            assert dispatch is not None, submit
            args, rank = dispatch.groups()
            expected_token = f'{args}.add_tensor(tensors["{token.group(1)}"][{rank}], TensorArgType.INOUT)'
            assert expected_token in orch_src, f"dispatch without its per-rank token: {submit.strip()}"

    @st.cases(_make_allgather_reuse_param(2), _make_allgather_reuse_param(4))
    def test_host_tensor_allgather_signal_reuse(self, case_run):
        """Reuse ONE signal buffer across 2 back-to-back allgather calls."""
        case_run.assert_passed()
        assert case_run.work_dir is not None

        variant_dir = case_run.work_dir / "next_levels" / "builtin.tensor.allgather__fp32"
        assert variant_dir.is_dir()

    @st.cases(
        _make_allgather_reuse_param(2, 16383),
        _make_allgather_reuse_param(4, 16384),
        _make_allgather_reuse_param(2, 16385),
    )
    def test_host_tensor_allgather_transfer_boundary(self, case_run):
        """Reuse the signal below, at and one element past two 8,192-element transfers."""
        case_run.assert_passed()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"] + sys.argv[1:]))
