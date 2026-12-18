# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L3 distributed ST: variable-size all-to-all via ``pld.tensor.all_to_all_v`` intrinsic.

Validates the variable-size composite all-to-all intrinsic (MPI_Alltoallv pattern)
produces the correct rank-ordered personalized exchange, and that ``recv_counts``
publishes the receive-side counts (no hardcoded ``n_rows = nr - rank`` on device).

The intrinsic takes five arguments with flat 2D layouts for ptoas compatibility:
  - ``input`` (Tensor [NR*MAX_RECV, SIZE]) — per-destination chunks
  - ``target`` (DistributedTensor [NR*MAX_RECV, SIZE]) — flat 2D staging window
  - ``signal`` (DistributedTensor INT32 [NR, 1]) — barrier
  - ``send_counts`` (Tensor INT32 [NR, 1]) — rows to send to each destination,
    read at runtime and clamped to MAX_RECV
  - ``recv_counts`` (DistributedTensor INT32 [NR, 1]) — after the barrier,
    ``recv_counts[src, 0]`` holds how many rows ``src`` sent here (MPI_Alltoallv
    recvcounts, published via ``pld.system.notify``), so the receiver can skip
    unwritten holes without hardcoding

Window-as-result pattern: the intrinsic returns the target window, and the caller
reads back with ``pl.load`` — exactly the same pattern as the symmetric
``pld.tensor.all_to_all``.

The TPUT engine transfers exactly the rows being sent — the transfer shape is
[rows, SIZE], where ``rows = clamp(send_counts[dest], 0, MAX_RECV)`` is read at
runtime — using a bounded 2-D staging tile that it auto-chunks through.
PTOAS accepts dynamic partition-view dims on ``pto.comm.tput``, so the padding
up to MAX_RECV never crosses the interconnect. The receiver uses the published
recv_counts to identify valid rows and skip unwritten window holes.

The shared staging tile is a bounded ``[stage_rows, stage_cols]`` tile whose
area fits one 16-KiB chunk; TPUT 2-D-slides larger transfers through it.

ST coverage: **P=2** (default CI / 2-device hosts) and **P=4** (any four
devices), with widths 17, 4097, and 65537 plus count boundaries 0, 1, and
``MAX_RECV``.
"""

import sys

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from harness import st

SIZE = 64
STAGE_CHUNK = 4096
MAX_RECV = 4


def _build_all_to_all_v_program(n_ranks: int, max_recv: int, size: int = SIZE):
    """Build an N-rank variable-size all-to-all program."""
    nr = n_ranks
    mr = max_recv
    SIZE = size
    total = nr * mr

    @pl.jit.incore
    def exchange_step(
        inp: pl.Tensor[[total, SIZE], pl.FP32],
        counts: pl.Tensor[[nr, 1], pl.INT32],
        data: pl.InOut[pld.DistributedTensor[[total, SIZE], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        recv_counts: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        out: pl.Out[pl.Tensor[[total, SIZE], pl.FP32]],
        recv_out: pl.Out[pl.Tensor[[nr, 1], pl.INT32]],
    ) -> None:
        """Push variable rows per peer, then read the window via published counts."""
        result = pld.tensor.all_to_all_v(inp, data, signal, counts, recv_counts)
        # Copy the complete receive window through a bounded, aligned tile. The
        # valid and tail row ranges partition each sender's slot, preserving the
        # bounded-transfer assertion while supporting arbitrary SIZE.
        for src in pl.range(nr):
            n_rows_i32 = pl.read(recv_counts, [src, 0])
            pl.write(recv_out, [src, 0], n_rows_i32)
            n_rows = pl.cast(n_rows_i32, pl.INDEX)
            base = src * mr
            for r in pl.range(n_rows):
                flat_row = base + r
                for col in pl.range(0, SIZE, STAGE_CHUNK):
                    valid = pl.min(STAGE_CHUNK, SIZE - col)
                    chunk = pl.load(result, [flat_row, col], [1, STAGE_CHUNK], valid_shape=[1, valid])
                    pl.store(chunk, [flat_row, col], out)
            for r in pl.range(n_rows, mr):
                flat_row = base + r
                for col in pl.range(0, SIZE, STAGE_CHUNK):
                    valid = pl.min(STAGE_CHUNK, SIZE - col)
                    chunk = pl.load(result, [flat_row, col], [1, STAGE_CHUNK], valid_shape=[1, valid])
                    pl.store(chunk, [flat_row, col], out)

    @pl.jit
    def chip_orch(
        inp: pl.Tensor[[total, SIZE], pl.FP32],
        counts: pl.Tensor[[nr, 1], pl.INT32],
        data: pl.InOut[pld.DistributedTensor[[total, SIZE], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        recv_counts: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        out: pl.Out[pl.Tensor[[total, SIZE], pl.FP32]],
        recv_out: pl.Out[pl.Tensor[[nr, 1], pl.INT32]],
    ) -> None:
        exchange_step(inp, counts, data, signal, recv_counts, out, recv_out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[nr, total, SIZE], pl.FP32],
        send_counts: pl.Tensor[[nr, nr, 1], pl.INT32],
        outputs: pl.Out[pl.Tensor[[nr, total, SIZE], pl.FP32]],
        recv_outputs: pl.Out[pl.Tensor[[nr, nr, 1], pl.INT32]],
    ) -> tuple[pl.Tensor[[nr, total, SIZE], pl.FP32], pl.Tensor[[nr, nr, 1], pl.INT32]]:
        data_buf = pld.alloc_window_buffer(total * SIZE * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(nr * pl.INT32.get_byte())
        recv_buf = pld.alloc_window_buffer(nr * pl.INT32.get_byte())

        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [total, SIZE], dtype=pl.FP32)
            sig = pld.window(signal_buf, [nr, 1], dtype=pl.INT32)
            recv = pld.window(recv_buf, [nr, 1], dtype=pl.INT32)
            chip_orch(
                inputs[r],
                send_counts[r],
                data,
                sig,
                recv,
                outputs[r],
                recv_outputs[r],
                device=r,
            )
        return outputs, recv_outputs

    return host_orch


def _build_all_to_all_v_reuse_program(n_ranks: int, max_recv: int, size: int, iterations: int):
    """Repeat the intrinsic inside one InCore task, retaining all three windows."""
    nr = n_ranks
    total = nr * max_recv

    @pl.jit.incore
    def exchange_many(
        inp: pl.Tensor[[total, size], pl.FP32],
        counts: pl.Tensor[[iterations * nr, 1], pl.INT32],
        current_counts: pl.InOut[pl.Tensor[[nr, 1], pl.INT32]],
        data: pl.InOut[pld.DistributedTensor[[total, size], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        recv_counts: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        out: pl.Out[pl.Tensor[[total, size], pl.FP32]],
        recv_out: pl.Out[pl.Tensor[[iterations * nr, 1], pl.INT32]],
        samples: pl.Out[pl.Tensor[[iterations * total, 2], pl.FP32]],
    ) -> None:
        for step in pl.range(iterations):
            for peer in pl.range(nr):
                value = pl.read(counts, [step * nr + peer, 0])
                pl.write(current_counts, [peer, 0], value)
            result = pld.tensor.all_to_all_v(inp, data, signal, current_counts, recv_counts)
            for src in pl.range(nr):
                n_rows_i32 = pl.read(recv_counts, [src, 0])
                pl.write(recv_out, [step * nr + src, 0], n_rows_i32)
                n_rows = pl.cast(n_rows_i32, pl.INDEX)
                for r in pl.range(n_rows):
                    flat_row = src * max_recv + r
                    head = pl.read(result, [flat_row, 0])
                    tail = pl.read(result, [flat_row, size - 1])
                    pl.write(samples, [step * total + flat_row, 0], head)
                    pl.write(samples, [step * total + flat_row, 1], tail)
                    for col in pl.range(0, size, 4096):
                        valid = pl.min(4096, size - col)
                        chunk = pl.load(result, [flat_row, col], [1, 4096], valid_shape=[1, valid])
                        pl.store(chunk, [flat_row, col], out)

    @pl.jit
    def chip_orch(
        inp: pl.Tensor[[total, size], pl.FP32],
        counts: pl.Tensor[[iterations * nr, 1], pl.INT32],
        current_counts: pl.InOut[pl.Tensor[[nr, 1], pl.INT32]],
        data: pl.InOut[pld.DistributedTensor[[total, size], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        recv_counts: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        out: pl.Out[pl.Tensor[[total, size], pl.FP32]],
        recv_out: pl.Out[pl.Tensor[[iterations * nr, 1], pl.INT32]],
        samples: pl.Out[pl.Tensor[[iterations * total, 2], pl.FP32]],
    ) -> None:
        exchange_many(
            inp,
            counts,
            current_counts,
            data,
            signal,
            recv_counts,
            out,
            recv_out,
            samples,
        )

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[nr, total, size], pl.FP32],
        send_counts: pl.Tensor[[nr, iterations * nr, 1], pl.INT32],
        current_counts: pl.InOut[pl.Tensor[[nr, nr, 1], pl.INT32]],
        outputs: pl.Out[pl.Tensor[[nr, total, size], pl.FP32]],
        recv_outputs: pl.Out[pl.Tensor[[nr, iterations * nr, 1], pl.INT32]],
        samples: pl.Out[pl.Tensor[[nr, iterations * total, 2], pl.FP32]],
    ) -> None:
        data_buf = pld.alloc_window_buffer(total * size * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(nr * pl.INT32.get_byte())
        recv_buf = pld.alloc_window_buffer(nr * pl.INT32.get_byte())
        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [total, size], dtype=pl.FP32)
            sig = pld.window(signal_buf, [nr, 1], dtype=pl.INT32)
            recv = pld.window(recv_buf, [nr, 1], dtype=pl.INT32)
            chip_orch(
                inputs[r],
                send_counts[r],
                current_counts[r],
                data,
                sig,
                recv,
                outputs[r],
                recv_outputs[r],
                samples[r],
                device=r,
            )

    return host_orch


def _effective_rows(count: int, max_recv: int) -> int:
    """Rows the kernel actually transfers and publishes: ``clamp(count, 0, MAX_RECV)``."""
    return max(0, min(count, max_recv))


def _make_basic_payload(nr: int, mr: int, size: int) -> torch.Tensor:
    inputs = torch.zeros((nr, nr * mr, size), dtype=torch.float32)
    columns = torch.arange(size, dtype=torch.float32) % 10
    for r in range(nr):
        for d in range(nr):
            n_rows = nr - d
            base = d * mr
            for k in range(n_rows):
                inputs[r, base + k, :] = float(r * 1000 + d * 100 + k * 10) + columns
    return inputs


def _make_basic_send_counts(nr: int) -> torch.Tensor:
    send_counts = torch.zeros((nr, nr, 1), dtype=torch.int32)
    for r in range(nr):
        for d in range(nr):
            send_counts[r, d, 0] = nr - d
    return send_counts


def _golden_basic(tensors: dict[str, torch.Tensor], nr: int, mr: int) -> dict[str, torch.Tensor]:
    inputs = tensors["inputs"]
    send_counts = tensors["send_counts"]
    expected_out = torch.zeros_like(tensors["outputs"])
    expected_recv = torch.zeros_like(tensors["recv_outputs"])
    for rank in range(nr):
        for src in range(nr):
            n_rows = _effective_rows(int(send_counts[src, rank, 0].item()), mr)
            expected_recv[rank, src, 0] = n_rows
            base = src * mr
            for k in range(n_rows):
                expected_out[rank, base + k, :] = inputs[src, rank * mr + k, :]
    return {"outputs": expected_out, "recv_outputs": expected_recv}


def _compare_basic(
    actual: dict[str, torch.Tensor],
    expected: dict[str, torch.Tensor],
    nr: int,
    mr: int,
    *,
    check_zero_tail: bool = False,
) -> None:
    recv_outputs = actual["recv_outputs"]
    expected_recv = expected["recv_outputs"]
    outputs = actual["outputs"]
    expected_out = expected["outputs"]
    for rank in range(nr):
        for src in range(nr):
            n_rows = int(expected_recv[rank, src, 0].item())
            got_count = int(recv_outputs[rank, src, 0].item())
            assert got_count == n_rows, (
                f"P={nr} rank={rank} src={src}: recv_counts={got_count} != expected={n_rows}"
            )
            base = src * mr
            for k in range(n_rows):
                expected_row = expected_out[rank, base + k, :]
                got_row = outputs[rank, base + k, :]
                assert torch.allclose(got_row, expected_row, atol=1e-5), (
                    f"P={nr} rank={rank} src={src} row={k}: "
                    f"max diff = {(got_row - expected_row).abs().max().item()}"
                )
            if check_zero_tail:
                for k in range(n_rows, mr):
                    got_row = outputs[rank, base + k, :]
                    assert torch.all(got_row == 0.0), (
                        f"P={nr} rank={rank} src={src} row={k}: an untransferred row is "
                        f"not zero (got {got_row[:4].tolist()}...)"
                    )


def _make_reuse_payload(nr: int, mr: int, size: int) -> torch.Tensor:
    inputs = torch.zeros((nr, nr * mr, size), dtype=torch.float32)
    columns = torch.arange(size, dtype=torch.float32) % 10
    for src in range(nr):
        for dest in range(nr):
            for row in range(mr):
                inputs[src, dest * mr + row] = src * 1000 + dest * 100 + row * 10 + columns
    return inputs


def _make_reuse_send_counts(nr: int, mr: int, iterations: int) -> torch.Tensor:
    send_counts = torch.zeros((nr, iterations * nr, 1), dtype=torch.int32)
    count_cycle = [-2, 0, 1, mr, mr + 3, 2]
    for src in range(nr):
        for dest in range(nr):
            for step in range(iterations):
                send_counts[src, step * nr + dest, 0] = count_cycle[
                    (step + src + 2 * dest) % len(count_cycle)
                ]
    return send_counts


def _golden_reuse(
    tensors: dict[str, torch.Tensor], nr: int, mr: int, size: int, iterations: int
) -> dict[str, torch.Tensor]:
    total = nr * mr
    inputs = tensors["inputs"]
    send_counts = tensors["send_counts"]
    expected_current = send_counts[:, (iterations - 1) * nr : iterations * nr, :].clone()
    expected_out = torch.zeros_like(tensors["outputs"])
    expected_recv = torch.zeros_like(tensors["recv_outputs"])
    expected_samples = torch.zeros_like(tensors["samples"])
    for step in range(iterations):
        for rank in range(nr):
            for src in range(nr):
                n_rows = _effective_rows(int(send_counts[src, step * nr + rank, 0]), mr)
                expected_recv[rank, step * nr + src, 0] = n_rows
                for row in range(n_rows):
                    src_row = inputs[src, rank * mr + row]
                    expected_samples[rank, step * total + src * mr + row] = src_row[[0, size - 1]]
                    expected_out[rank, src * mr + row] = src_row
    return {
        "current_counts": expected_current,
        "outputs": expected_out,
        "recv_outputs": expected_recv,
        "samples": expected_samples,
    }


def _compare_reuse(
    actual: dict[str, torch.Tensor],
    expected: dict[str, torch.Tensor],
    nr: int,
    mr: int,
    iterations: int,
) -> None:
    total = nr * mr
    recv_outputs = actual["recv_outputs"]
    expected_recv = expected["recv_outputs"]
    samples = actual["samples"]
    expected_samples = expected["samples"]
    outputs = actual["outputs"]
    expected_out = expected["outputs"]
    for step in range(iterations):
        for rank in range(nr):
            for src in range(nr):
                n_rows = int(expected_recv[rank, step * nr + src, 0])
                got_count = int(recv_outputs[rank, step * nr + src, 0])
                assert got_count == n_rows, (
                    f"step={step} P={nr} rank={rank} src={src}: recv_counts={got_count} != expected={n_rows}"
                )
                for row in range(n_rows):
                    exp_sample = expected_samples[rank, step * total + src * mr + row]
                    got_sample = samples[rank, step * total + src * mr + row]
                    assert torch.allclose(got_sample, exp_sample, atol=1e-5), (
                        f"step={step} P={nr} rank={rank} src={src} row={row}: "
                        f"head/tail={got_sample.tolist()} != {exp_sample.tolist()}"
                    )
                    if step == iterations - 1:
                        exp_row = expected_out[rank, src * mr + row]
                        got_row = outputs[rank, src * mr + row]
                        assert torch.allclose(got_row, exp_row, atol=1e-5), (
                            f"step={step} P={nr} rank={rank} src={src} row={row}: "
                            f"max diff={(got_row - exp_row).abs().max().item()}"
                        )


# Count matrices exercising the boundaries of the clamp. Each entry maps
# (n_ranks, max_recv) -> an [nr][nr] matrix of raw (unclamped) send counts.
_SKEW_CASES = {
    "zero_and_full": lambda nr, mr: [[0 if d % 2 == 0 else mr for d in range(nr)] for _ in range(nr)],
    "one_and_full": lambda nr, mr: [[1 if d % 2 == 0 else mr for d in range(nr)] for _ in range(nr)],
    "over_capacity": lambda nr, mr: [[mr + 3 for _ in range(nr)] for _ in range(nr)],
    "negative": lambda nr, mr: [[-2 if d % 2 == 0 else mr for d in range(nr)] for _ in range(nr)],
}


def _make_skew_payload(nr: int, mr: int, case_name: str) -> torch.Tensor:
    salt = (sorted(_SKEW_CASES).index(case_name) + 1) * 100000 + nr * 10000
    inputs = torch.zeros((nr, nr * mr, SIZE), dtype=torch.float32)
    columns = torch.arange(SIZE, dtype=torch.float32) % 10
    for r in range(nr):
        for d in range(nr):
            base = d * mr
            for k in range(mr):
                inputs[r, base + k, :] = float(salt + r * 1000 + d * 100 + k * 10) + columns
    return inputs


def _make_skew_send_counts(nr: int, mr: int, case_name: str) -> torch.Tensor:
    raw = _SKEW_CASES[case_name](nr, mr)
    send_counts = torch.zeros((nr, nr, 1), dtype=torch.int32)
    for r in range(nr):
        for d in range(nr):
            send_counts[r, d, 0] = raw[r][d]
    return send_counts


@st.cases(
    *[
        pytest.param(
            st.case(
                _build_all_to_all_v_program(n_ranks, MAX_RECV, size),
                inputs={
                    "inputs": st.tensor(
                        (n_ranks, n_ranks * MAX_RECV, size),
                        pl.FP32,
                        init=lambda r=n_ranks, s=size: _make_basic_payload(r, MAX_RECV, s),
                    ),
                    "send_counts": st.tensor(
                        (n_ranks, n_ranks, 1),
                        pl.INT32,
                        init=lambda r=n_ranks: _make_basic_send_counts(r),
                    ),
                    "outputs": st.zeros((n_ranks, n_ranks * MAX_RECV, size), pl.FP32),
                    "recv_outputs": st.zeros((n_ranks, n_ranks, 1), pl.INT32),
                },
                name=f"l3_tensor_all_to_all_v_intrinsic_p{n_ranks}_n{size}",
                golden=lambda t, r=n_ranks: _golden_basic(t, r, MAX_RECV),
                compare=lambda actual, expected, r=n_ranks: _compare_basic(actual, expected, r, MAX_RECV),
            ),
            marks=pytest.mark.multi_card(n_ranks),
        )
        for size in (17, 4097, 65537)
        for n_ranks in (2, 4)
    ]
)
def test_all_to_all_v_intrinsic(case_run):
    """Compile and run variable-size all-to-all for P=2 or P=4."""
    case_run.assert_passed()


_REUSE_ITERATIONS = 64


@st.cases(
    *[
        pytest.param(
            st.case(
                _build_all_to_all_v_reuse_program(n_ranks, MAX_RECV, size, _REUSE_ITERATIONS),
                inputs={
                    "inputs": st.tensor(
                        (n_ranks, n_ranks * MAX_RECV, size),
                        pl.FP32,
                        init=lambda r=n_ranks, s=size: _make_reuse_payload(r, MAX_RECV, s),
                    ),
                    "send_counts": st.tensor(
                        (n_ranks, _REUSE_ITERATIONS * n_ranks, 1),
                        pl.INT32,
                        init=lambda r=n_ranks: _make_reuse_send_counts(r, MAX_RECV, _REUSE_ITERATIONS),
                    ),
                    "current_counts": st.zeros((n_ranks, n_ranks, 1), pl.INT32),
                    "outputs": st.zeros((n_ranks, n_ranks * MAX_RECV, size), pl.FP32),
                    "recv_outputs": st.zeros((n_ranks, _REUSE_ITERATIONS * n_ranks, 1), pl.INT32),
                    "samples": st.zeros((n_ranks, _REUSE_ITERATIONS * n_ranks * MAX_RECV, 2), pl.FP32),
                },
                name=f"l3_tensor_all_to_all_v_reuse_{tag}",
                golden=lambda t, r=n_ranks, s=size: _golden_reuse(t, r, MAX_RECV, s, _REUSE_ITERATIONS),
                compare=lambda actual, expected, r=n_ranks: _compare_reuse(
                    actual, expected, r, MAX_RECV, _REUSE_ITERATIONS
                ),
            ),
            marks=pytest.mark.multi_card(n_ranks),
        )
        for n_ranks, size, tag in (
            (2, 65537, "p2_wide"),
            (4, 17, "p4_shared_cache_line"),
        )
    ]
)
def test_all_to_all_v_reuses_windows(case_run):
    """Publish changing counts before each exchange reuses the same windows."""
    case_run.assert_passed()


@st.cases(
    *[
        pytest.param(
            st.case(
                _build_all_to_all_v_program(n_ranks, MAX_RECV),
                inputs={
                    "inputs": st.tensor(
                        (n_ranks, n_ranks * MAX_RECV, SIZE),
                        pl.FP32,
                        init=lambda r=n_ranks, c=skew_case: _make_skew_payload(r, MAX_RECV, c),
                    ),
                    "send_counts": st.tensor(
                        (n_ranks, n_ranks, 1),
                        pl.INT32,
                        init=lambda r=n_ranks, c=skew_case: _make_skew_send_counts(r, MAX_RECV, c),
                    ),
                    "outputs": st.zeros((n_ranks, n_ranks * MAX_RECV, SIZE), pl.FP32),
                    "recv_outputs": st.zeros((n_ranks, n_ranks, 1), pl.INT32),
                },
                name=f"l3_tensor_all_to_all_v_skew_{skew_case}_p{n_ranks}",
                golden=lambda t, r=n_ranks: _golden_basic(t, r, MAX_RECV),
                compare=lambda actual, expected, r=n_ranks: _compare_basic(
                    actual, expected, r, MAX_RECV, check_zero_tail=True
                ),
            ),
            marks=pytest.mark.multi_card(n_ranks),
        )
        for skew_case in sorted(_SKEW_CASES)
        for n_ranks in (2, 4)
    ]
)
def test_all_to_all_v_skewed_counts(case_run):
    """Boundary coverage for the runtime-sized transfer: 0, 1, capacity, over, negative."""
    case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v", *sys.argv[1:]])
