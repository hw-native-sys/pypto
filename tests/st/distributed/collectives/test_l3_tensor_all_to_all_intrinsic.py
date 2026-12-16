# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L3 distributed st: N-rank all-to-all via ``pld.tensor.all_to_all`` intrinsic.

Validates the push-based composite all-to-all intrinsic produces the correct
rank-ordered personalized exchange.

The intrinsic accepts three arguments: ``input`` (Tensor [NR, SIZE]),
``target`` (DistributedTensor [NR, SIZE] window), ``signal`` (INT32 barrier),
and returns ``target`` in-place (window-as-result — same idiom as
``reduce_scatter`` / ``broadcast``).  The caller reads back from the
window into a plain output tensor for host-side verification.

ST coverage: **P=2** (default CI / 2-device hosts) and **P=4** (any four
devices). Both use the same N-rank program body.
"""

import sys

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from harness import st

STAGE_CHUNK = 4096


def _expected_all_to_all(inputs: torch.Tensor, size: int) -> torch.Tensor:
    """Golden matching simpler: output[rank, src, j] = src*1000 + rank*100 + j."""
    nranks = inputs.shape[0]
    src_idx = torch.arange(nranks, dtype=torch.float32).view(1, -1, 1)
    rank_idx = torch.arange(nranks, dtype=torch.float32).view(-1, 1, 1)
    j = torch.arange(size, dtype=torch.float32).view(1, 1, -1)
    return src_idx * 1000 + rank_idx * 100 + j


def _make_rank_inputs(n_ranks: int, size: int) -> torch.Tensor:
    """Each rank r fills input[r, d, j] = r*1000 + d*100 + j (chunk for dest d)."""
    r = torch.arange(n_ranks, dtype=torch.float32).view(-1, 1, 1)
    d = torch.arange(n_ranks, dtype=torch.float32).view(1, -1, 1)
    j = torch.arange(size, dtype=torch.float32).view(1, 1, -1)
    return r * 1000 + d * 100 + j


def _build_all_to_all_program(n_ranks: int, size: int):
    """Build an N-rank all-to-all program at call time using the intrinsic."""
    nr = n_ranks
    SIZE = size

    @pl.jit.incore
    def exchange_step(
        inp: pl.Tensor[[nr, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[nr, SIZE], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        out: pl.Out[pl.Tensor[[nr, SIZE], pl.FP32]],
    ) -> None:
        # Push-based all_to_all — intrinsic pushes chunks to peers and
        # returns data in-place (window-as-result).
        result = pld.tensor.all_to_all(inp, data, signal)
        # Read back from the window into out for host-side verification,
        # chunked through a fixed-width on-chip tile so a non-tile-aligned
        # or larger-than-UB SIZE never reserves an oversized or misaligned
        # tile (STAGE_CHUNK is a compile-time constant, always 32-byte
        # aligned; valid_shape masks the logical width actually read).
        for src in pl.range(nr):
            for col in pl.range(0, SIZE, STAGE_CHUNK):
                valid = pl.min(STAGE_CHUNK, SIZE - col)
                chunk = pl.load(result, [src, col], [1, STAGE_CHUNK], valid_shape=[1, valid])
                pl.store(chunk, [src, col], out)

    @pl.jit
    def chip_orch(
        inp: pl.Tensor[[nr, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[nr, SIZE], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        out: pl.Out[pl.Tensor[[nr, SIZE], pl.FP32]],
    ) -> None:
        exchange_step(inp, data, signal, out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[nr, nr, SIZE], pl.FP32],
        outputs: pl.Out[pl.Tensor[[nr, nr, SIZE], pl.FP32]],
    ) -> pl.Tensor[[nr, nr, SIZE], pl.FP32]:
        data_buf = pld.alloc_window_buffer(nr * SIZE * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(nr * pl.INT32.get_byte())

        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [nr, SIZE], dtype=pl.FP32)
            sig = pld.window(signal_buf, [nr, 1], dtype=pl.INT32)
            chip_orch(inputs[r], data, sig, outputs[r], device=r)
        return outputs

    return host_orch


@st.cases(
    *[
        pytest.param(
            st.case(
                _build_all_to_all_program(n_ranks, size),
                inputs={
                    "inputs": st.tensor(
                        (n_ranks, n_ranks, size),
                        pl.FP32,
                        init=lambda r=n_ranks, s=size: _make_rank_inputs(r, s),
                    ),
                    "outputs": st.zeros((n_ranks, n_ranks, size), pl.FP32),
                },
                name=f"l3_tensor_all_to_all_intrinsic_p{n_ranks}_n{size}",
                golden=lambda t, s=size: _expected_all_to_all(t["inputs"], s),
                atol=1e-8,
            ),
            marks=pytest.mark.multi_card(n_ranks),
        )
        for size in (17, 4097, 65537)
        for n_ranks in (2, 4)
    ]
)
def test_all_to_all_intrinsic(case_run):
    """Compile and run mesh all-to-all via ``pld.tensor.all_to_all`` for P=2 or P=4.

    SIZE values cover the InCore staging-tile-cap fix: 17 (unaligned,
    exercises the floor-to-32-byte-aligned-width path), 4097 (one element
    past the 4096-element/16 KiB chunk-budget boundary for FP32), and
    65537 (larger than UB).
    """
    case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v", *sys.argv[1:]])
