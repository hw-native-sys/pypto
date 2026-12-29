# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L3 ST for HOST AllReduce with multiple synchronized AIV blocks.

Each case checks the reduced FP32 output and, on device, waits for every
requested signal lane to be self-cleared back to zero.  Because the builtin
clears each lane it used (ready barrier plus per-chunk credits) before it
returns, a lane at zero proves that the owning block started and completed its
epilogue; output correctness additionally proves that active blocks processed
their block-strided chunks.  A signal-reuse variant runs two back-to-back calls
through ONE shared signal and checks output correctness for both rounds — if the
per-lane epilogue fails to self-clear, round 2's ready barrier passes spuriously
on stale credits and the reduction reads peers' data too early, producing wrong
output.
"""

import sys
from collections.abc import Callable
from typing import Any

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from harness import st


def _make_rank_inputs(n_ranks: int, size: int, round_offset: float = 0.0) -> torch.Tensor:
    rows = [
        torch.arange(
            round_offset + r * 100.0,
            round_offset + r * 100.0 + size,
            dtype=torch.float32,
        ).reshape(1, size)
        for r in range(n_ranks)
    ]
    return torch.stack(rows)


def _expected_allreduce(inputs: torch.Tensor) -> torch.Tensor:
    reduced = inputs.sum(dim=0)
    return torch.stack([reduced] * inputs.shape[0])


def _build_multicore_allreduce_program(
    n_ranks: int,
    size: int,
    core_num: int,
    signal_stride: int,
):
    nr = n_ranks
    sz = size
    cores = core_num
    stride = signal_stride
    stage_rows = 8 if size == 1 else 1
    stage_cols = 1 if size == 1 else ((size + 7) // 8) * 8
    signal_stage_cols = ((signal_stride + 7) // 8) * 8

    @pl.jit.incore
    def publish_step(
        inp: pl.Tensor[[1, sz], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[1, sz], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[nr, stride], pl.INT32]],
    ) -> None:
        local = pl.load(
            inp,
            [0, 0],
            [stage_rows, stage_cols],
            valid_shape=[1, sz],
        )
        pl.store(local, [0, 0], data)

    @pl.jit
    def publish_orch(
        inp: pl.Tensor[[1, sz], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[1, sz], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[nr, stride], pl.INT32]],
    ) -> None:
        publish_step(inp, data, signal)

    @pl.jit.incore
    def consume_step(
        data: pld.DistributedTensor[[1, sz], pl.FP32],
        signal: pld.DistributedTensor[[nr, stride], pl.INT32],
        out: pl.Out[pl.Tensor[[1, sz], pl.FP32]],
        signal_out: pl.Out[pl.Tensor[[nr, stride], pl.INT32]],
    ) -> None:
        ctx = pld.get_comm_ctx(signal)
        my_rank = pld.rank(ctx)
        for peer in pl.range(nr):
            if peer != my_rank:
                for lane in pl.range(cores):
                    # The builtin self-clears each lane it used (ready
                    # barrier plus per-chunk credits) back to zero before
                    # it returns, so a lane at zero proves that peer's
                    # block started and completed its epilogue. TWAIT
                    # performs the cache invalidation required for a
                    # reliable device-side observation.
                    pld.system.wait(
                        signal=signal,
                        offsets=[peer, lane],
                        expected=0,
                        cmp=pld.WaitCmp.Eq,
                    )

        reduced = pl.load(
            data,
            [0, 0],
            [stage_rows, stage_cols],
            valid_shape=[1, sz],
        )
        out = pl.store(reduced, [0, 0], out)

        signal_values = pl.load(
            signal,
            [0, 0],
            [nr, signal_stage_cols],
            valid_shape=[nr, stride],
        )
        pl.store(signal_values, [0, 0], signal_out)

    @pl.jit
    def consume_orch(
        data: pld.DistributedTensor[[1, sz], pl.FP32],
        signal: pld.DistributedTensor[[nr, stride], pl.INT32],
        out: pl.Out[pl.Tensor[[1, sz], pl.FP32]],
        signal_out: pl.Out[pl.Tensor[[nr, stride], pl.INT32]],
    ) -> None:
        consume_step(data, signal, out, signal_out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[nr, 1, sz], pl.FP32],
        outputs: pl.Out[pl.Tensor[[nr, 1, sz], pl.FP32]],
        signal_outputs: pl.Out[pl.Tensor[[nr, nr, stride], pl.INT32]],
    ) -> None:
        data_buf = pld.alloc_window_buffer(sz * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(pld.world_size() * stride * pl.INT32.get_byte())

        for rank in pl.range(pld.world_size()):
            data = pld.window(data_buf, [1, sz], dtype=pl.FP32)
            signal = pld.window(signal_buf, [pld.world_size(), stride], dtype=pl.INT32)
            publish_orch(inputs[rank], data, signal, device=rank)

        data = pld.window(data_buf, [1, sz], dtype=pl.FP32)
        signal = pld.window(signal_buf, [pld.world_size(), stride], dtype=pl.INT32)
        data = pld.tensor.allreduce(
            data,
            signal,
            op=pld.ReduceOp.Sum,
            core_num=cores,
        )

        for rank in pl.range(pld.world_size()):
            consume_orch(
                data,
                signal,
                outputs[rank],
                signal_outputs[rank],
                device=rank,
            )

    return host_orch


def _build_multicore_allreduce_signal_reuse(
    n_ranks: int,
    size: int,
    core_num: int,
    signal_stride: int,
):
    """Multicore host allreduce reusing ONE signal across 2 back-to-back calls.

    Both rounds pass the same ``signal`` window to ``pld.tensor.allreduce`` with
    ``core_num`` blocks.  The per-lane self-clearing epilogue must restore every
    lane to zero after round 1, or round 2's ready barrier would pass spuriously
    on stale credits and the reduction could read peers' data too early.

    Verified indirectly through output correctness: if the signal is not properly
    self-cleared after round 1, round 2's Ge(1) ready barrier passes before
    peers have published their data, producing wrong output.  No on-device signal
    readback — TWAIT(Eq 0) on a non-coherent NPU risks reading stale cached
    values from a previous AIV task dispatch, and the sim executor is
    sequentially consistent so the definitive proof is the NPU developer gate.
    """
    nr = n_ranks
    sz = size
    cores = core_num
    stride = signal_stride
    stage_rows = 8 if size == 1 else 1
    stage_cols = 1 if size == 1 else ((size + 7) // 8) * 8

    @pl.jit.incore
    def publish_step(
        inp: pl.Tensor[[1, sz], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[1, sz], pl.FP32]],
    ) -> pld.DistributedTensor[[1, sz], pl.FP32]:
        local = pl.load(
            inp,
            [0, 0],
            [stage_rows, stage_cols],
            valid_shape=[1, sz],
        )
        return pl.store(local, [0, 0], data)

    @pl.jit
    def publish_orch(
        inp: pl.Tensor[[1, sz], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[1, sz], pl.FP32]],
    ) -> pld.DistributedTensor[[1, sz], pl.FP32]:
        return publish_step(inp, data)

    @pl.jit.incore
    def consume_step(
        data: pld.DistributedTensor[[1, sz], pl.FP32],
        out: pl.Out[pl.Tensor[[1, sz], pl.FP32]],
    ) -> pl.Tensor[[1, sz], pl.FP32]:
        reduced = pl.load(
            data,
            [0, 0],
            [stage_rows, stage_cols],
            valid_shape=[1, sz],
        )
        return pl.store(reduced, [0, 0], out)

    @pl.jit
    def consume_orch(
        data: pld.DistributedTensor[[1, sz], pl.FP32],
        out: pl.Out[pl.Tensor[[1, sz], pl.FP32]],
    ) -> pl.Tensor[[1, sz], pl.FP32]:
        return consume_step(data, out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[2, nr, 1, sz], pl.FP32],
        outputs: pl.Out[pl.Tensor[[2, nr, 1, sz], pl.FP32]],
    ) -> pl.Tensor[[2, nr, 1, sz], pl.FP32]:
        data_buf = pld.alloc_window_buffer(sz * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(pld.world_size() * stride * pl.INT32.get_byte())
        signal = pld.window(signal_buf, [pld.world_size(), stride], dtype=pl.INT32)

        # Round 1.
        for rank in pl.range(pld.world_size()):
            data = pld.window(data_buf, [1, sz], dtype=pl.FP32)
            publish_orch(inputs[0, rank], data, device=rank)
        data = pld.window(data_buf, [1, sz], dtype=pl.FP32)
        data = pld.tensor.allreduce(
            data,
            signal,
            op=pld.ReduceOp.Sum,
            core_num=cores,
        )
        for rank in pl.range(pld.world_size()):
            # Finish reading the local result before reusing its data window.
            _out, read_done = pl.submit(consume_orch, data, outputs[0, rank], worker=rank)
            next_data = pld.window(data_buf, [1, sz], dtype=pl.FP32)
            _data, _published = pl.submit(
                publish_orch, inputs[1, rank], next_data, worker=rank, deps=[read_done]
            )

        data = pld.window(data_buf, [1, sz], dtype=pl.FP32)
        data = pld.tensor.allreduce(
            data,
            signal,
            op=pld.ReduceOp.Sum,
            core_num=cores,
        )
        for rank in pl.range(pld.world_size()):
            consume_orch(data, outputs[1, rank], device=rank)
        return outputs

    return host_orch


def _make_mc_allreduce_comparator(
    n_ranks: int,
    core_num: int,
    size: int,
    signal_stride: int,
) -> Callable[[dict[str, torch.Tensor], dict[str, torch.Tensor]], None]:
    def _compare(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]) -> None:
        outputs = actual["outputs"]
        expected_outputs = expected["outputs"]
        assert torch.allclose(outputs, expected_outputs, rtol=1e-4, atol=1e-5), (
            f"multicore host allreduce P={n_ranks}, C={core_num}, size={size} mismatch: "
            f"max diff = {(outputs - expected_outputs).abs().max().item()}"
        )
        signal_outputs = actual["signal_outputs"]
        for rank in range(n_ranks):
            for peer in range(n_ranks):
                if peer == rank:
                    continue
                assert torch.all(signal_outputs[rank, peer, :core_num] == 0), (
                    f"signal lane not self-cleared for P={n_ranks}, C={core_num}, size={size}, "
                    f"stride={signal_stride}, receiver={rank}, sender={peer}: "
                    f"got {signal_outputs[rank, peer].tolist()}"
                )

    return _compare


def _make_mc_allreduce_param(
    n_ranks: int,
    core_num: int,
    size: int,
    signal_stride: int,
    param_id: str,
) -> Any:
    safe_id = param_id.replace("-", "_")
    return pytest.param(
        st.case(
            _build_multicore_allreduce_program(n_ranks, size, core_num, signal_stride),
            name=f"l3_host_allreduce_mc_{safe_id}",
            inputs={
                "inputs": st.tensor(
                    (n_ranks, 1, size),
                    pl.FP32,
                    init=lambda: _make_rank_inputs(n_ranks, size),
                ),
                "outputs": st.zeros((n_ranks, 1, size), pl.FP32),
                "signal_outputs": st.zeros((n_ranks, n_ranks, signal_stride), pl.INT32),
            },
            golden=lambda t: {
                "outputs": _expected_allreduce(t["inputs"]),
                "signal_outputs": torch.zeros_like(t["signal_outputs"]),
            },
            compare=_make_mc_allreduce_comparator(n_ranks, core_num, size, signal_stride),
        ),
        marks=pytest.mark.multi_card(n_ranks),
        id=param_id,
    )


def _make_mc_allreduce_reuse_param(
    n_ranks: int,
    core_num: int,
    size: int,
    signal_stride: int,
    param_id: str,
) -> Any:
    rounds = 2
    safe_id = param_id.replace("-", "_")
    return pytest.param(
        st.case(
            _build_multicore_allreduce_signal_reuse(n_ranks, size, core_num, signal_stride),
            name=f"l3_host_allreduce_mc_{safe_id}",
            inputs={
                "inputs": st.tensor(
                    (rounds, n_ranks, 1, size),
                    pl.FP32,
                    init=lambda: torch.stack(
                        [_make_rank_inputs(n_ranks, size, round_offset=rd * 10000.0) for rd in range(rounds)]
                    ),
                ),
                "outputs": st.zeros((rounds, n_ranks, 1, size), pl.FP32),
            },
            golden=lambda t: torch.stack(
                [_expected_allreduce(t["inputs"][rd]) for rd in range(t["inputs"].shape[0])]
            ),
            rtol=1e-4,
            atol=1e-5,
        ),
        marks=pytest.mark.multi_card(n_ranks),
        id=param_id,
    )


class TestL3HostTensorAllReduceMulticore:
    @st.cases(
        _make_mc_allreduce_param(2, 2, 1, 2, "p2-c2-idle-lane"),
        _make_mc_allreduce_param(2, 4, 4127, 6, "p2-c4-wide-stride"),
        _make_mc_allreduce_param(4, 2, 1041, 2, "p4-c2-multichunk"),
        # 64 KiB is four full 4,096-element stripes. Eight blocks still use the small tile.
        _make_mc_allreduce_param(2, 4, 16383, 4, "p2-c4-below-cutoff"),
        _make_mc_allreduce_param(4, 4, 16384, 4, "p4-c4-at-cutoff"),
        _make_mc_allreduce_param(2, 8, 16384, 8, "p2-c8-too-few-stripes"),
    )
    def test_multicore_output_and_signal_lanes(self, case_run):
        case_run.assert_passed()

    @st.cases(
        _make_mc_allreduce_reuse_param(2, 2, 1, 2, "reuse-p2-c2-idle-lane"),
        _make_mc_allreduce_reuse_param(2, 4, 4127, 6, "reuse-p2-c4-wide-stride"),
        # Only block zero processes a second tile. Its extra credit must also be cleared.
        _make_mc_allreduce_reuse_param(2, 4, 16385, 6, "reuse-p2-c4-wide-tail"),
    )
    def test_multicore_allreduce_signal_reuse(self, case_run):
        """Reuse ONE multicore signal across 2 back-to-back allreduce calls."""
        case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v", *sys.argv[1:]])
