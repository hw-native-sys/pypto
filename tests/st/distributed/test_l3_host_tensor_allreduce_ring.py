# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L3 distributed ST: host-orchestrator ``pld.tensor.allreduce(mode="ring")`` builtin dispatch."""

import json
import sys

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from pypto.ir import DistributedConfig
from pypto.runtime import RunConfig
from pypto.runtime.runner import _dfx_file

SIZE = 256
STAGE_CHUNK = 8192
DTYPE_BYTES = 4  # fp32


def _expected_allreduce(inputs: torch.Tensor) -> torch.Tensor:
    reduced = inputs.sum(dim=0)
    return torch.stack([reduced] * inputs.shape[0])


def _stage_shape(size: int) -> tuple:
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
    the epilogue."""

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
            consume_orch(data, outputs[0, r], device=r)

        # Round 2 — reuse the same signal.
        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
            publish_orch(inputs[1, r], data, device=r)
        data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
        data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, mode="ring")
        for r in pl.range(pld.world_size()):
            consume_orch(data, outputs[1, r], device=r)

        # Round 3 — reuse the same signal again.
        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
            publish_orch(inputs[2, r], data, device=r)
        data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
        data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, mode="ring")
        for r in pl.range(pld.world_size()):
            consume_orch(data, outputs[2, r], device=r)

        return outputs

    return host_orch


class TestL3HostTensorAllReduceRing:
    @pytest.mark.parametrize("n_ranks", [2, 4])
    def test_host_tensor_allreduce_ring(self, test_config, device_ids, n_ranks):
        if len(device_ids) < n_ranks:
            pytest.skip(f"host ring allreduce P={n_ranks} needs {n_ranks} devices, got {device_ids}")

        inputs = _make_rank_inputs(n_ranks)
        outputs = torch.zeros((n_ranks, 1, SIZE), dtype=torch.float32)

        host_orch = _build_host_ring_allreduce_program(n_ranks)
        compiled = host_orch.compile(
            inputs,
            outputs,
            config=RunConfig(
                platform=test_config.platform,
                distributed_config=DistributedConfig(
                    device_ids=device_ids[:n_ranks],
                    num_sub_workers=0,
                ),
            ),
        )

        variant_dir = compiled.output_dir / "next_levels" / "builtin.tensor.allreduce_ring__sum__fp32"
        assert variant_dir.is_dir()
        assert (variant_dir / "kernel_config.py").is_file()

        compiled(inputs, outputs, config=RunConfig(platform=test_config.platform))

        expected = _expected_allreduce(inputs)
        assert torch.allclose(outputs, expected), (
            f"host ring allreduce P={n_ranks} mismatch: max diff = {(outputs - expected).abs().max().item()}"
        )

    @pytest.mark.parametrize(
        ("n_ranks", "size", "cores", "lanes"),
        [(p, n, 1, 1) for p in (2, 4) for n in (1, 17, 4097, 65537)]
        + [(2, 17, 4, 4), (2, 4127, 4, 6), (4, 4097, 3, 3), (4, 65537, 4, 6)],
    )
    def test_host_tensor_allreduce_ring_ragged(self, test_config, device_ids, n_ranks, size, cores, lanes):
        """Non-divisible (ragged) HOST ring allreduce — the #2242 leftover.

        Sizes {1, 17, 4097, 65537} are all non-divisible by both P=2 and P=4
        (and 65537 exceeds UB), mirroring the InCore composite ring ragged ST
        (`test_l3_tensor_allreduce_ring_intrinsic.py`). The host builtin ring
        kernel partitions src into NR balanced, potentially ragged chunks and
        narrows each TPUT transfer via the staging tile's valid_shape.
        """
        if len(device_ids) < n_ranks:
            pytest.skip(f"host ring allreduce P={n_ranks} needs {n_ranks} devices, got {device_ids}")

        inputs = _make_rank_inputs(n_ranks, size)
        outputs = torch.zeros((n_ranks, 1, size), dtype=torch.float32)

        host_orch = _build_host_ring_allreduce_program(n_ranks, size, cores, lanes)
        compiled = host_orch.compile(
            inputs,
            outputs,
            config=RunConfig(
                platform=test_config.platform,
                distributed_config=DistributedConfig(
                    device_ids=device_ids[:n_ranks],
                    num_sub_workers=0,
                ),
            ),
        )

        variant_dir = compiled.output_dir / "next_levels" / "builtin.tensor.allreduce_ring__sum__fp32"
        assert variant_dir.is_dir()
        assert (variant_dir / "kernel_config.py").is_file()

        # A single block could produce the same sum. Check the actual dispatch
        # on the simulator without imposing a timing threshold on the test.
        trace = test_config.platform.endswith("sim") and cores > 1
        compiled(inputs, outputs, config=RunConfig(platform=test_config.platform, enable_chip_swimlane=trace))
        if trace:
            for rank in range(n_ranks):
                # Each rank dispatches publish, Ring, consume in that order.
                dispatch = compiled.output_dir / "dfx_outputs" / f"rank{rank}" / "d1"
                # Simpler can store the task graph and timing records under separate executions.
                deps = _dfx_file(dispatch, "deps.json")
                records_path = _dfx_file(dispatch, "chip_swimlane_records.json")
                assert deps is not None, f"Expected one deps.json under {dispatch}"
                assert records_path is not None, f"Expected one chip_swimlane_records.json under {dispatch}"
                (task,) = json.loads(deps.read_text())["tasks"]
                assert task["block_num"] == cores
                records = json.loads(records_path.read_text())
                assert len({row[0] for row in records["aicore_tasks"]}) == cores

        expected = _expected_allreduce(inputs)
        assert torch.allclose(outputs, expected), (
            f"host ring allreduce ragged P={n_ranks} size={size} mismatch: "
            f"max diff = {(outputs - expected).abs().max().item()}"
        )

    @pytest.mark.parametrize("n_ranks", [2, 4])
    def test_host_tensor_allreduce_ring_signal_reuse(self, test_config, device_ids, n_ranks):
        """Reuse ONE ring signal matrix across 3 back-to-back calls."""
        if len(device_ids) < n_ranks:
            pytest.skip(f"host ring allreduce P={n_ranks} needs {n_ranks} devices, got {device_ids}")

        rounds = 3
        # Each round carries a distinct offset so a stale round-1 result in a
        # later round (a missed epilogue reset) cannot match the round's golden.
        inputs = torch.stack([_make_rank_inputs(n_ranks, round_offset=rd * 10000.0) for rd in range(rounds)])
        outputs = torch.zeros_like(inputs)

        host_orch = _build_host_ring_allreduce_signal_reuse_program(n_ranks)
        compiled = host_orch.compile(
            inputs,
            outputs,
            config=RunConfig(
                platform=test_config.platform,
                distributed_config=DistributedConfig(
                    device_ids=device_ids[:n_ranks],
                    num_sub_workers=0,
                ),
            ),
        )
        variant_dir = compiled.output_dir / "next_levels" / "builtin.tensor.allreduce_ring__sum__fp32"
        assert variant_dir.is_dir()

        compiled(inputs, outputs, config=RunConfig(platform=test_config.platform))

        for rd in range(rounds):
            expected = _expected_allreduce(inputs[rd])
            assert torch.allclose(outputs[rd], expected), (
                f"host ring allreduce signal-reuse round {rd} P={n_ranks} mismatch: "
                f"max diff = {(outputs[rd] - expected).abs().max().item()}"
            )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", *sys.argv[1:]]))
