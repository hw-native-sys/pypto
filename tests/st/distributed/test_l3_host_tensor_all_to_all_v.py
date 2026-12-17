# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L3 distributed ST: host-orchestrator ``pld.tensor.all_to_all_v`` builtin dispatch.

Validates the HOST-level variable-size all-to-all (MPI_Alltoallv pattern) lowers
through ``LowerHostTensorCollectives`` and produces correct rank-ordered
personalized exchange via the hand-written ``builtin.tensor.all_to_all_v``
kernel — the HOST-orchestrated counterpart of the InCore-only
``test_l3_tensor_all_to_all_v_intrinsic.py``.

The HOST lowering path detects ``pld.tensor.all_to_all_v`` in ``host_orch`` and
lowers it to ``builtin.tensor.all_to_all_v`` per chip. The exchange uses a
push-based TPUT pattern with FIVE window-bound resources:

  1. **Stage** (``stage_step``): each rank writes its per-destination chunks
     into ``input_buf`` — a window used ONLY as a TPUT source, never as an
     incoming-push destination (same discipline as symmetric all_to_all's HOST
     builtin).
  2. **Fill counts** (``fill_counts_step``): each rank writes its own
     per-destination send counts into ``counts_buf``. This staging step only
     exists because the HOST builtin narrows ``send_counts`` from the InCore
     composite's ``Tensor``-or-``DistributedTensor`` contract down to a strict
     window-bound ``DistributedTensor`` — ``EmitBuiltinWindowCollectiveDispatch``
     has no dispatch path for a plain ``Tensor`` arg. A real ergonomic cost of
     the narrowing, not a test artifact.
  3. **All-to-all-v** (``builtin.tensor.all_to_all_v``): the kernel pushes only
     ``rows = clamp(send_counts[dest], 0, MAX_RECV)`` rows per destination into
     ``data_buf`` — the padding up to ``MAX_RECV`` never crosses the wire —
     pulls ONE scalar word per peer from that peer's own ``send_counts`` window
     after Barrier A and clamps the raw value reader-side into
     ``recv_counts[src, 0]``, then synchronises a second time: a credit-based
     barrier pair (+1 / wait >= 1 before the pull; +1 / wait >= 2 before
     return, with a single -2 per slot at the end) that also protects the
     counts' lifetime and the receive-window reuse across back-to-back
     invocations. The clamp is two-sided and identical to
     ``LowerTensorAllToAllVRule``'s, keeping the HOST and InCore rails
     bit-for-bit identical on the wire for every input.
  4. **Consume** (``consume_step``): each rank reads ``recv_counts`` to learn
     how many rows each source actually sent, then reads back only those valid
     rows from ``data_buf``.

``input_buf``, ``data_buf``, ``signal_buf``, ``counts_buf``, and ``recv_buf``
must all be allocated inside the SAME host_orch comm-domain scope —
``EmitBuiltinWindowCollectiveDispatch`` requires every window-bound arg of one
builtin call to share a comm-domain handle.

The HOST kernel derives ``MAX_RECV`` at entry from the runtime rank count
(``target.shape[0] / nranks``), so the per-destination block size is always
consistent with the devices actually running. The program is still built via
a factory function per parametrized rank count (signal/counts shapes are
per-rank-count), matching ``test_l3_tensor_all_to_all_v_intrinsic.py``'s
pattern.

ST coverage: P=2 and P=4 (skips when fewer devices are available).
"""

import sys
from collections.abc import Callable
from typing import Any

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from harness import st

SIZE = 64
MAX_RECV = 4
# Multi-tile payloads: K1 pushes with ONE TPUT per destination and delegates
# re-chunking to the intrinsic against the kernel's staging tile, so a case
# with blocks wider than ``kTileCount`` is needed to catch truncation.
WIDE_MAX_RECV = 16
_KTILE_COUNT = 256


def _build_host_all_to_all_v_program(n_ranks: int, max_recv: int):
    """Build an N-rank HOST-orchestrated variable-size all-to-all program."""
    nr = n_ranks
    mr = max_recv
    total = nr * mr

    @pl.jit.incore
    def stage_step(
        inp: pl.Tensor[[total, SIZE], pl.FP32],
        stage: pl.Out[pld.DistributedTensor[[total, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[total, SIZE], pl.FP32]:
        for row in pl.range(total):
            chunk = pl.load(inp, [row, 0], [1, SIZE])
            stage = pl.store(chunk, [row, 0], stage)
        return stage

    @pl.jit
    def stage_orch(
        inp: pl.Tensor[[total, SIZE], pl.FP32],
        stage: pl.Out[pld.DistributedTensor[[total, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[total, SIZE], pl.FP32]:
        return stage_step(inp, stage)

    @pl.jit.incore
    def fill_counts_step(
        counts_row: pl.Tensor[[nr, 1], pl.INT32],
        counts: pl.Out[pld.DistributedTensor[[nr, 1], pl.INT32]],
    ) -> pld.DistributedTensor[[nr, 1], pl.INT32]:
        # Scalar read/write — a [1,1] INT32 tile.load/store fails ptoas
        # 32-byte row alignment (4 bytes); same pitfall the InCore
        # all_to_all_v intrinsic ST avoids for recv_counts.
        for d in pl.range(nr):
            v = pl.read(counts_row, [d, 0])
            pl.write(counts, [d, 0], v)
        return counts

    @pl.jit
    def fill_counts_orch(
        counts_row: pl.Tensor[[nr, 1], pl.INT32],
        counts: pl.Out[pld.DistributedTensor[[nr, 1], pl.INT32]],
    ) -> pld.DistributedTensor[[nr, 1], pl.INT32]:
        return fill_counts_step(counts_row, counts)

    @pl.jit.incore
    def consume_step(
        data: pld.DistributedTensor[[total, SIZE], pl.FP32],
        # Written by the collective (pulled from each source's send_counts
        # window); recv_counts[src, 0] is the count the consumer reads.
        recv_counts: pld.DistributedTensor[[nr, 1], pl.INT32],
        out: pl.Out[pl.Tensor[[total, SIZE], pl.FP32]],
        recv_out: pl.Out[pl.Tensor[[nr, 1], pl.INT32]],
    ) -> tuple[pl.Tensor[[total, SIZE], pl.FP32], pl.Tensor[[nr, 1], pl.INT32]]:
        # Two loops whose row ranges partition each sender's slot, so every
        # row of the window reaches `out` exactly once and `out` ends up
        # FULLY written. That matters: a `pl.Out` tensor is write-only on
        # the device (the host buffer is never uploaded), so a row the
        # kernel skipped would come back as undefined memory rather than as
        # window content — and the host-side tail check would be inspecting
        # that, not the window.
        #   [base, base + recv_counts[src])       valid -- checked vs golden
        #   [base + recv_counts[src], base + mr)  tail  -- bounded-transfer check
        for src in pl.range(nr):
            n_rows_i32 = pl.read(recv_counts, [src, 0])
            pl.write(recv_out, [src, 0], n_rows_i32)
            n_rows = pl.cast(n_rows_i32, pl.INDEX)
            base = src * mr
            for r in pl.range(n_rows):
                flat_row = base + r
                chunk = pl.load(data, [flat_row, 0], [1, SIZE])
                out = pl.store(chunk, [flat_row, 0], out)
            for r in pl.range(n_rows, mr):
                flat_row = base + r
                chunk = pl.load(data, [flat_row, 0], [1, SIZE])
                out = pl.store(chunk, [flat_row, 0], out)
        return out, recv_out

    @pl.jit
    def consume_orch(
        data: pld.DistributedTensor[[total, SIZE], pl.FP32],
        recv_counts: pld.DistributedTensor[[nr, 1], pl.INT32],
        out: pl.Out[pl.Tensor[[total, SIZE], pl.FP32]],
        recv_out: pl.Out[pl.Tensor[[nr, 1], pl.INT32]],
    ) -> tuple[pl.Tensor[[total, SIZE], pl.FP32], pl.Tensor[[nr, 1], pl.INT32]]:
        return consume_step(data, recv_counts, out, recv_out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[nr, total, SIZE], pl.FP32],
        send_counts: pl.Tensor[[nr, nr, 1], pl.INT32],
        outputs: pl.Out[pl.Tensor[[nr, total, SIZE], pl.FP32]],
        recv_outputs: pl.Out[pl.Tensor[[nr, nr, 1], pl.INT32]],
    ) -> tuple[pl.Tensor[[nr, total, SIZE], pl.FP32], pl.Tensor[[nr, nr, 1], pl.INT32]]:
        input_buf = pld.alloc_window_buffer(total * SIZE * pl.FP32.get_byte())
        data_buf = pld.alloc_window_buffer(total * SIZE * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(nr * pl.INT32.get_byte())
        # Peers pull ONE word per rank from this window (scalar ld_dev read),
        # so the [NR, 1] INT32 vector is the whole requirement — no fixed-
        # width TLOAD unit set.
        counts_buf = pld.alloc_window_buffer(nr * pl.INT32.get_byte())
        recv_buf = pld.alloc_window_buffer(nr * pl.INT32.get_byte())

        for r in pl.range(pld.world_size()):
            stage = pld.window(input_buf, [total, SIZE], dtype=pl.FP32)
            stage_orch(inputs[r], stage, device=r)

        for r in pl.range(pld.world_size()):
            counts = pld.window(counts_buf, [nr, 1], dtype=pl.INT32)
            fill_counts_orch(send_counts[r], counts, device=r)

        stage = pld.window(input_buf, [total, SIZE], dtype=pl.FP32)
        data = pld.window(data_buf, [total, SIZE], dtype=pl.FP32)
        signal = pld.window(signal_buf, [nr, 1], dtype=pl.INT32)
        counts = pld.window(counts_buf, [nr, 1], dtype=pl.INT32)
        recv = pld.window(recv_buf, [nr, 1], dtype=pl.INT32)
        data = pld.tensor.all_to_all_v(stage, data, signal, counts, recv)

        for r in pl.range(pld.world_size()):
            consume_orch(data, recv, outputs[r], recv_outputs[r], device=r)

        return outputs, recv_outputs

    return host_orch


def _effective_rows(count: int, max_recv: int) -> int:
    """Rows actually transferred and published: ``clamp(count, 0, MAX_RECV)``."""
    return max(0, min(count, max_recv))


def _build_a2av_inputs(
    nr: int,
    mr: int,
    counts: list[list[int]],
    *,
    fill_full_slot: bool = False,
    salt: int = 0,
) -> torch.Tensor:
    total = nr * mr
    inputs = torch.zeros((nr, total, SIZE), dtype=torch.float32)
    j_mod = torch.arange(SIZE, dtype=torch.float32) % 10
    for r in range(nr):
        for d in range(nr):
            n_fill = mr if fill_full_slot else counts[r][d]
            base = d * mr
            for k in range(n_fill):
                inputs[r, base + k, :] = float(salt + r * 1000 + d * 100 + k * 10) + j_mod
    return inputs


def _build_a2av_counts_tensor(nr: int, counts: list[list[int]]) -> torch.Tensor:
    return torch.tensor(counts, dtype=torch.int32).reshape(nr, nr, 1)


def _make_a2av_golden(
    nr: int,
    mr: int,
    raw_counts: list[list[int]],
) -> Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
    def _golden(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        inputs = tensors["inputs"]
        exp_outputs = torch.zeros_like(tensors["outputs"])
        exp_recv = torch.zeros_like(tensors["recv_outputs"])
        for rank in range(nr):
            for src in range(nr):
                n_rows = _effective_rows(raw_counts[src][rank], mr)
                exp_recv[rank, src, 0] = n_rows
                base = src * mr
                for k in range(n_rows):
                    exp_outputs[rank, base + k, :] = inputs[src, rank * mr + k, :]
        return {"outputs": exp_outputs, "recv_outputs": exp_recv}

    return _golden


def _make_a2av_comparator(
    nr: int,
    mr: int,
    raw_counts: list[list[int]],
    *,
    check_zero_tail: bool,
    label: str,
) -> Callable[[dict[str, torch.Tensor], dict[str, torch.Tensor]], None]:
    def _compare(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]) -> None:
        outputs = actual["outputs"]
        recv_outputs = actual["recv_outputs"]
        exp_outputs = expected["outputs"]
        for rank in range(nr):
            for src in range(nr):
                n_rows = _effective_rows(raw_counts[src][rank], mr)
                got_count = int(recv_outputs[rank, src, 0].item())
                assert got_count == n_rows, (
                    f"{label} P={nr} rank={rank} src={src}: recv_counts={got_count} "
                    f"!= clamped({raw_counts[src][rank]}) = {n_rows}"
                )
                base = src * mr
                for k in range(n_rows):
                    expected_row = exp_outputs[rank, base + k, :]
                    got_row = outputs[rank, base + k, :]
                    assert torch.allclose(got_row, expected_row, atol=1e-5), (
                        f"{label} P={nr} rank={rank} src={src} row={k}: "
                        f"max diff = {(got_row - expected_row).abs().max().item()}"
                    )
                if check_zero_tail:
                    for k in range(n_rows, mr):
                        got_row = outputs[rank, base + k, :]
                        assert torch.all(got_row == 0.0), (
                            f"{label} P={nr} rank={rank} src={src} row={k}: an untransferred row is "
                            f"not zero — the HOST transfer is not bounded by the runtime count "
                            f"(got {got_row[:4].tolist()}...)"
                        )

    return _compare


def _make_default_a2av_param(nr: int) -> Any:
    mr = MAX_RECV
    total = nr * mr
    counts = [[nr - d for d in range(nr)] for _ in range(nr)]
    return pytest.param(
        st.case(
            _build_host_all_to_all_v_program(nr, mr),
            name=f"l3_host_all_to_all_v_p{nr}",
            inputs={
                "inputs": st.tensor(
                    (nr, total, SIZE), pl.FP32, init=lambda: _build_a2av_inputs(nr, mr, counts)
                ),
                "send_counts": st.tensor(
                    (nr, nr, 1), pl.INT32, init=lambda: _build_a2av_counts_tensor(nr, counts)
                ),
                "outputs": st.zeros((nr, total, SIZE), pl.FP32),
                "recv_outputs": st.zeros((nr, nr, 1), pl.INT32),
            },
            golden=_make_a2av_golden(nr, mr, counts),
            compare=_make_a2av_comparator(nr, mr, counts, check_zero_tail=False, label="default"),
        ),
        marks=pytest.mark.multi_card(nr),
        id=str(nr),
    )


def _make_wide_a2av_param(nr: int) -> Any:
    mr = WIDE_MAX_RECV
    total = nr * mr
    counts = [[((r + 2 * d) * 4) % (mr + 1) for d in range(nr)] for r in range(nr)]
    # The point of this case: at least one transfer must exceed one tile.
    assert any(counts[r][d] * SIZE > _KTILE_COUNT for r in range(nr) for d in range(nr))
    return pytest.param(
        st.case(
            _build_host_all_to_all_v_program(nr, mr),
            name=f"l3_host_all_to_all_v_wide_p{nr}",
            inputs={
                "inputs": st.tensor(
                    (nr, total, SIZE), pl.FP32, init=lambda: _build_a2av_inputs(nr, mr, counts)
                ),
                "send_counts": st.tensor(
                    (nr, nr, 1), pl.INT32, init=lambda: _build_a2av_counts_tensor(nr, counts)
                ),
                "outputs": st.zeros((nr, total, SIZE), pl.FP32),
                "recv_outputs": st.zeros((nr, nr, 1), pl.INT32),
            },
            golden=_make_a2av_golden(nr, mr, counts),
            compare=_make_a2av_comparator(nr, mr, counts, check_zero_tail=False, label="wide"),
        ),
        marks=pytest.mark.multi_card(nr),
        id=str(nr),
    )


class TestL3HostTensorAllToAllV:
    """L3 distributed runtime: HOST-level variable-size all-to-all via builtin dispatch."""

    @st.cases(_make_default_a2av_param(2), _make_default_a2av_param(4))
    def test_host_tensor_all_to_all_v(self, case_run):
        """Compile and run host-level all_to_all_v for P in {2, 4}.

        Each rank sends ``n_ranks - dest`` rows to each destination (variable,
        runtime-dependent counts) — same golden pattern as the InCore-only ST
        (``test_l3_tensor_all_to_all_v_intrinsic.py``).
        """
        case_run.assert_passed()
        assert case_run.work_dir is not None

        variant_dir = case_run.work_dir / "next_levels" / "builtin.tensor.all_to_all_v__fp32"
        assert variant_dir.is_dir(), f"expected {variant_dir}"
        assert (variant_dir / "kernel_config.py").is_file()

    @st.cases(_make_wide_a2av_param(2), _make_wide_a2av_param(4))
    def test_host_all_to_all_v_blocks_beyond_one_tile(self, case_run):
        """Payload blocks wider than the kernel's one-tile staging window."""
        case_run.assert_passed()


# Deliberately duplicated from the InCore ST
# (``collectives/test_l3_tensor_all_to_all_v_intrinsic.py``) rather than
# imported: the point is to drive BOTH lowering rails independently with the
# same counts against the same golden. If the rails ever diverge on the wire,
# one of the two files fails. Keep the two case tables in sync.
_SKEW_CASES = {
    "zero_and_full": lambda nr, mr: [[0 if d % 2 == 0 else mr for d in range(nr)] for _ in range(nr)],
    "one_and_full": lambda nr, mr: [[1 if d % 2 == 0 else mr for d in range(nr)] for _ in range(nr)],
    "over_capacity": lambda nr, mr: [[mr + 3 for _ in range(nr)] for _ in range(nr)],
    "negative": lambda nr, mr: [[-2 if d % 2 == 0 else mr for d in range(nr)] for _ in range(nr)],
}


def _make_skew_a2av_param(nr: int, case_name: str) -> Any:
    mr = MAX_RECV
    total = nr * mr
    raw = _SKEW_CASES[case_name](nr, mr)
    salt = (sorted(_SKEW_CASES).index(case_name) + 1) * 100000 + nr * 10000
    return pytest.param(
        st.case(
            _build_host_all_to_all_v_program(nr, mr),
            name=f"l3_host_all_to_all_v_skew_{case_name}_p{nr}",
            inputs={
                "inputs": st.tensor(
                    (nr, total, SIZE),
                    pl.FP32,
                    init=lambda: _build_a2av_inputs(nr, mr, raw, fill_full_slot=True, salt=salt),
                ),
                "send_counts": st.tensor(
                    (nr, nr, 1), pl.INT32, init=lambda: _build_a2av_counts_tensor(nr, raw)
                ),
                "outputs": st.zeros((nr, total, SIZE), pl.FP32),
                "recv_outputs": st.zeros((nr, nr, 1), pl.INT32),
            },
            golden=_make_a2av_golden(nr, mr, raw),
            compare=_make_a2av_comparator(nr, mr, raw, check_zero_tail=True, label=f"case={case_name}"),
        ),
        marks=pytest.mark.multi_card(nr),
        id=f"{nr}-{case_name}",
    )


class TestL3HostTensorAllToAllVSkew:
    """HOST-rail boundary coverage: 0, 1, capacity, over-capacity, negative counts.

    Mirrors the InCore cases in
    ``collectives/test_l3_tensor_all_to_all_v_intrinsic.py`` — same counts, same
    golden — so a wire divergence between the rails surfaces as a golden
    mismatch in one file or the other.
    """

    @st.cases(
        *(_make_skew_a2av_param(nr, case_name) for nr in (2, 4) for case_name in sorted(_SKEW_CASES)),
    )
    def test_host_all_to_all_v_skewed_counts(self, case_run):
        case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v", *sys.argv[1:]])
