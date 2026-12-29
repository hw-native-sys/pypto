# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L3 distributed ST: host-orchestrator ``pld.tensor.allreduce(mode="ring")`` builtin dispatch."""

import functools
import json
import sys
from typing import Any

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from harness import st

SIZE = 256
STAGE_CHUNK = 8192
DTYPE_BYTES = 4  # fp32


def _expected_allreduce(inputs: torch.Tensor) -> torch.Tensor:
    reduced = inputs.sum(dim=0)
    return torch.stack([reduced] * inputs.shape[0])


def _stage_shape(size: int) -> tuple[int, int]:
    """Stage-in/out tile shape, mirroring the InCore composite ring ST.

    ``size == 1`` uses a 32-byte ``[8, 1]`` tile (one UB row) so the window
    buffer store/load stays within alignment; larger sizes chunk the buffer
    into ``STAGE_CHUNK``-wide sub-tiles to keep the VEC tile under the
    platform memory limit for large ragged lengths (e.g. 65537). The tile
    width is rounded up to a 32-byte row alignment (cols * dtype_bytes
    multiple of 32) so PTOAS ``pto.alloc_tile`` accepts it even when the
    ragged length itself is unaligned (e.g. 17 or 4097).
    """
    if size == 1:
        return 32 // DTYPE_BYTES, 1
    alignment = 32 // DTYPE_BYTES
    stage_cols = min(STAGE_CHUNK, ((size + alignment - 1) // alignment) * alignment)
    return 1, stage_cols


def _make_rank_inputs(n_ranks: int, size: int = SIZE, round_offset: float = 0.0) -> torch.Tensor:
    """Build distinct per-rank rows; ``round_offset`` distinguishes reuse rounds."""
    rows = [
        torch.arange(r * 100.0 + round_offset, r * 100.0 + round_offset + size, dtype=torch.float32).reshape(
            1, size
        )
        for r in range(n_ranks)
    ]
    return torch.stack(rows)


def _build_host_ring_allreduce_program(n_ranks: int, size: int = SIZE, cores: int = 1, lanes: int = 1):
    total_rounds = 2 * (n_ranks - 1) + 1
    stage_rows, stage_cols = _stage_shape(size)

    @pl.jit.incore
    def publish_step(
        inp: pl.Tensor[[1, size], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[1, size], pl.FP32]],
    ) -> pld.DistributedTensor[[1, size], pl.FP32]:
        # Stage-in: copy local input into this rank's window slot in
        # UB-bounded chunks (valid-shape tail for ragged lengths).
        for col, (data_iter,) in pl.range(0, size, stage_cols, init_values=(data,)):
            valid = pl.min(stage_cols, size - col)
            local = pl.load(inp, [0, col], [stage_rows, stage_cols], valid_shape=[1, valid])
            data_iter = pl.store(local, [0, col], data_iter)
            staged_data = pl.yield_(data_iter)
        return staged_data

    @pl.jit
    def publish_orch(
        inp: pl.Tensor[[1, size], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[1, size], pl.FP32]],
    ) -> pld.DistributedTensor[[1, size], pl.FP32]:
        return publish_step(inp, data)

    @pl.jit.incore
    def consume_step(
        data: pld.DistributedTensor[[1, size], pl.FP32],
        out: pl.Out[pl.Tensor[[1, size], pl.FP32]],
    ) -> pl.Tensor[[1, size], pl.FP32]:
        # Stage-out: copy the reduced result from the window slot to the
        # local output in UB-bounded chunks.
        for col, (out_iter,) in pl.range(0, size, stage_cols, init_values=(out,)):
            valid = pl.min(stage_cols, size - col)
            acc = pl.load(data, [0, col], [stage_rows, stage_cols], valid_shape=[1, valid])
            out_iter = pl.store(acc, [0, col], out_iter)
            staged_out = pl.yield_(out_iter)
        return staged_out

    @pl.jit
    def consume_orch(
        data: pld.DistributedTensor[[1, size], pl.FP32],
        out: pl.Out[pl.Tensor[[1, size], pl.FP32]],
    ) -> pl.Tensor[[1, size], pl.FP32]:
        return consume_step(data, out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[n_ranks, 1, size], pl.FP32],
        outputs: pl.Out[pl.Tensor[[n_ranks, 1, size], pl.FP32]],
    ) -> pl.Tensor[[n_ranks, 1, size], pl.FP32]:
        data_buf = pld.alloc_window_buffer(size * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(total_rounds * n_ranks * lanes * pl.INT32.get_byte())

        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [1, size], dtype=pl.FP32)
            publish_orch(inputs[r], data, device=r)

        data = pld.window(data_buf, [1, size], dtype=pl.FP32)
        signal = pld.window(signal_buf, [total_rounds, n_ranks * lanes], dtype=pl.INT32)
        data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, mode="ring", core_num=cores)

        for r in pl.range(pld.world_size()):
            consume_orch(data, outputs[r], device=r)

        return outputs

    return host_orch


def _build_host_ring_allreduce_signal_reuse_program(n_ranks: int):
    """Host ring allreduce reusing ONE signal buffer across 3 back-to-back calls.

    Same self-clearing-credit-barrier intent as the mesh reuse test; the ring
    signal is the [2*(NR-1)+1, NR] per-round matrix and every used row is reset by
    the epilogue.
    """
    total_rounds = 2 * (n_ranks - 1) + 1
    rounds = 3

    @pl.jit.incore
    def publish_step(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
        local = pl.load(inp, [0, 0], [1, SIZE])
        return pl.store(local, [0, 0], data)

    @pl.jit
    def publish_orch(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
        return publish_step(inp, data)

    @pl.jit.incore
    def consume_step(
        data: pld.DistributedTensor[[1, SIZE], pl.FP32],
        out: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
    ) -> pl.Tensor[[1, SIZE], pl.FP32]:
        reduced = pl.load(data, [0, 0], [1, SIZE])
        return pl.store(reduced, [0, 0], out)

    @pl.jit
    def consume_orch(
        data: pld.DistributedTensor[[1, SIZE], pl.FP32],
        out: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
    ) -> pl.Tensor[[1, SIZE], pl.FP32]:
        return consume_step(data, out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[rounds, n_ranks, 1, SIZE], pl.FP32],
        outputs: pl.Out[pl.Tensor[[rounds, n_ranks, 1, SIZE], pl.FP32]],
    ) -> pl.Tensor[[rounds, n_ranks, 1, SIZE], pl.FP32]:
        data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(total_rounds * n_ranks * pl.INT32.get_byte())
        signal = pld.window(signal_buf, [total_rounds, n_ranks], dtype=pl.INT32)

        # Round 1 — every round below reuses the shared ``signal``.
        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
            publish_orch(inputs[0, r], data, device=r)
        data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
        data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, mode="ring")
        for r in pl.range(pld.world_size()):
            # Finish reading the local result before reusing its data window.
            _out, read_done = pl.submit(consume_orch, data, outputs[0, r], worker=r)
            next_data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
            _data, _published = pl.submit(publish_orch, inputs[1, r], next_data, worker=r, deps=[read_done])

        data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
        data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, mode="ring")
        for r in pl.range(pld.world_size()):
            _out, read_done = pl.submit(consume_orch, data, outputs[1, r], worker=r)
            next_data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
            _data, _published = pl.submit(publish_orch, inputs[2, r], next_data, worker=r, deps=[read_done])

        data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
        data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, mode="ring")
        for r in pl.range(pld.world_size()):
            consume_orch(data, outputs[2, r], device=r)

        return outputs

    return host_orch


def _make_ring_param(n_ranks: int) -> Any:
    return pytest.param(
        st.case(
            functools.partial(_build_host_ring_allreduce_program, n_ranks),
            name=f"l3_host_allreduce_ring_p{n_ranks}",
            inputs={
                "inputs": st.tensor(
                    (n_ranks, 1, SIZE), pl.FP32, init=functools.partial(_make_rank_inputs, n_ranks)
                ),
                "outputs": st.zeros((n_ranks, 1, SIZE), pl.FP32),
            },
            golden=lambda t: _expected_allreduce(t["inputs"]),
            atol=1e-8,
        ),
        marks=pytest.mark.multi_card(n_ranks),
        id=str(n_ranks),
    )


_MULTICORE_TRACE_META: dict[str, tuple[int, int]] = {}


def _make_ring_ragged_param(n_ranks: int, size: int, cores: int = 1, lanes: int = 1) -> Any:
    suffix = "" if (cores == 1 and lanes == 1) else f"_c{cores}_l{lanes}"
    case_name = f"l3_host_allreduce_ring_ragged_p{n_ranks}_sz{size}{suffix}"
    if cores > 1:
        _MULTICORE_TRACE_META[case_name] = (n_ranks, cores)
    return pytest.param(
        st.case(
            functools.partial(_build_host_ring_allreduce_program, n_ranks, size, cores, lanes),
            name=case_name,
            inputs={
                "inputs": st.tensor(
                    (n_ranks, 1, size), pl.FP32, init=functools.partial(_make_rank_inputs, n_ranks, size)
                ),
                "outputs": st.zeros((n_ranks, 1, size), pl.FP32),
            },
            golden=lambda t: _expected_allreduce(t["inputs"]),
            atol=1e-8,
        ),
        marks=pytest.mark.multi_card(n_ranks),
        id=f"{n_ranks}-{size}-{cores}-{lanes}",
    )


def _make_reuse_inputs(n_ranks: int, rounds: int) -> torch.Tensor:
    return torch.stack([_make_rank_inputs(n_ranks, round_offset=rd * 10000.0) for rd in range(rounds)])


def _make_ring_reuse_param(n_ranks: int) -> Any:
    rounds = 3
    return pytest.param(
        st.case(
            functools.partial(_build_host_ring_allreduce_signal_reuse_program, n_ranks),
            name=f"l3_host_allreduce_ring_signal_reuse_p{n_ranks}",
            inputs={
                "inputs": st.tensor(
                    (rounds, n_ranks, 1, SIZE),
                    pl.FP32,
                    init=functools.partial(_make_reuse_inputs, n_ranks, rounds),
                ),
                "outputs": st.zeros((rounds, n_ranks, 1, SIZE), pl.FP32),
            },
            golden=lambda t: torch.stack(
                [_expected_allreduce(t["inputs"][rd]) for rd in range(t["inputs"].shape[0])]
            ),
            atol=1e-8,
        ),
        marks=pytest.mark.multi_card(n_ranks),
        id=str(n_ranks),
    )


_SINGLE_CORE_RAGGED_PARAMS = [
    _make_ring_ragged_param(n_ranks, size, 1, 1) for n_ranks in (2, 4) for size in (1, 17, 4097, 65537)
]
_MULTICORE_RAGGED_PARAMS = [
    _make_ring_ragged_param(n_ranks, size, cores, lanes)
    for n_ranks, size, cores, lanes in ((2, 17, 4, 4), (2, 4127, 4, 6), (4, 4097, 3, 3), (4, 65537, 4, 6))
]


class TestL3HostTensorAllReduceRing:
    @st.cases(_make_ring_param(2), _make_ring_param(4))
    def test_host_tensor_allreduce_ring(self, case_run):
        case_run.assert_passed()
        assert case_run.work_dir is not None

        variant_dir = case_run.work_dir / "next_levels" / "builtin.tensor.allreduce_ring__sum__fp32"
        assert variant_dir.is_dir()
        assert (variant_dir / "kernel_config.py").is_file()

    @st.cases(*_SINGLE_CORE_RAGGED_PARAMS, *_MULTICORE_RAGGED_PARAMS)
    def test_host_tensor_allreduce_ring_ragged(self, case_run):
        """Non-divisible (ragged) and multicore HOST ring allreduce."""
        case_run.assert_passed()
        assert case_run.work_dir is not None

        variant_dir = case_run.work_dir / "next_levels" / "builtin.tensor.allreduce_ring__sum__fp32"
        assert variant_dir.is_dir()
        assert (variant_dir / "kernel_config.py").is_file()

    @pytest.mark.platforms(
        "a2a3sim",
        "a5sim",
        reason=(
            "Simulator swimlane dispatch verification checks multicore HOST ring block_num "
            "without timing thresholds"
        ),
    )
    @pytest.mark.dfx(swimlane=True)
    @st.cases(*_MULTICORE_RAGGED_PARAMS)
    def test_host_tensor_allreduce_ring_multicore_dispatch_trace(self, case_run):
        """Verify actual multi-block dispatch width for multicore HOST ring on simulator."""
        case_run.assert_passed()
        n_ranks, cores = _MULTICORE_TRACE_META[case_run.case.name]
        for rank in range(n_ranks):
            # Each rank dispatches publish, Ring, consume in that order.
            deps = case_run.dfx(f"rank{rank}/d1/deps.json")
            records_path = case_run.dfx(f"rank{rank}/d1/chip_swimlane_records.json")
            (task,) = json.loads(deps.read_text(encoding="utf-8"))["tasks"]
            assert task["block_num"] == cores
            records = json.loads(records_path.read_text(encoding="utf-8"))
            assert len({row[0] for row in records["aicore_tasks"]}) == cores

    @st.cases(_make_ring_reuse_param(2), _make_ring_reuse_param(4))
    def test_host_tensor_allreduce_ring_signal_reuse(self, case_run):
        """Reuse ONE ring signal matrix across 3 back-to-back calls."""
        case_run.assert_passed()
        assert case_run.work_dir is not None

        variant_dir = case_run.work_dir / "next_levels" / "builtin.tensor.allreduce_ring__sum__fp32"
        assert variant_dir.is_dir()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", *sys.argv[1:]]))
