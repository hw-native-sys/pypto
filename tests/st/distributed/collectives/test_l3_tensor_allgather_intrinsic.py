# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L3 distributed st: N-rank allgather via ``pld.tensor.allgather`` intrinsic.

Validates the composite allgather intrinsic produces the same rank-ordered
concatenation on every rank as the hand-written ``test_l3_allgather.py``.

Push-based (3-arg): ``pld.tensor.allgather(local_data, target, signal)`` —
each rank pushes its chunk to every peer's window slot via
``pld.tile.put`` (TPUT-based); after the notify/wait barrier, the window itself
holds the gathered ``[NR, SIZE]`` result (window-as-result).  The InCore
function then reads from the window and writes into the output tensor for
host-side verification.

ST coverage: **P=2** (default CI / 2-device hosts) and **P=4** (any four
devices). Both use the same N-rank program body.
"""

import sys

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from harness import st
from pypto.ir import DistributedConfig
from pypto.runtime import RunConfig

STAGE_CHUNK = 4096


def _expected_allgather(inputs: torch.Tensor) -> torch.Tensor:
    """Rank-ordered concatenation; identical on every rank."""
    gathered = torch.cat([inputs[r, 0] for r in range(inputs.shape[0])])
    return torch.stack([gathered] * inputs.shape[0]).unsqueeze(1)


def _make_rank_inputs(n_ranks: int, size: int) -> torch.Tensor:
    """Distinct per-rank tensors so the golden concat is non-trivial."""
    rows = [
        torch.arange(r * 100.0, r * 100.0 + size, dtype=torch.float32).reshape(1, size)
        for r in range(n_ranks)
    ]
    return torch.stack(rows)


def _build_allgather_program(n_ranks: int, size: int):
    """Build an N-rank allgather program at call time using the intrinsic.

    Deferred construction lets this file collect even if the embedded body
    is rejected by the parser.
    """
    nr = n_ranks
    SIZE = size

    @pl.jit.incore
    def gather_step(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[nr, SIZE], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        out: pl.Out[pl.Tensor[[1, nr * SIZE], pl.FP32]],
    ) -> None:
        # Push-based allgather: window becomes the gathered [NR, SIZE] result.
        data = pld.tensor.allgather(inp, data, signal)
        # Stage-out: read from the gathered window into the output tensor,
        # chunked through a fixed-width on-chip tile so a non-tile-aligned
        # or larger-than-UB SIZE never reserves an oversized or misaligned
        # tile (STAGE_CHUNK is a compile-time constant, always 32-byte
        # aligned; valid_shape masks the logical width actually read).
        for r in pl.range(nr):
            for col in pl.range(0, SIZE, STAGE_CHUNK):
                valid = pl.min(STAGE_CHUNK, SIZE - col)
                chunk = pl.load(data, [r, col], [1, STAGE_CHUNK], valid_shape=[1, valid])
                pl.store(chunk, [0, r * SIZE + col], out)

    @pl.jit
    def chip_orch(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[nr, SIZE], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        out: pl.Out[pl.Tensor[[1, nr * SIZE], pl.FP32]],
    ) -> None:
        gather_step(inp, data, signal, out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[nr, 1, SIZE], pl.FP32],
        outputs: pl.Out[pl.Tensor[[nr, 1, nr * SIZE], pl.FP32]],
    ) -> pl.Tensor[[nr, 1, nr * SIZE], pl.FP32]:
        data_buf = pld.alloc_window_buffer(nr * SIZE * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(nr * pl.INT32.get_byte())

        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [nr, SIZE], dtype=pl.FP32)
            sig = pld.window(signal_buf, [nr, 1], dtype=pl.INT32)
            chip_orch(inputs[r], data, sig, outputs[r], device=r)
        return outputs

    return host_orch


def _build_allgather_in_spmd_program(n_ranks: int, size: int, blocks: int):
    """The allgather kernel dispatched from a ``blocks``-wide ``pl.spmd`` launch.

    The composite expansion never reads the block index, so every block would
    repeat the whole collective; compilation must reject it.
    """
    nr = n_ranks
    SIZE = size
    BLOCKS = blocks

    @pl.jit.incore
    def gather_step(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[nr, SIZE], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
    ) -> None:
        pld.tensor.allgather(inp, data, signal)

    @pl.jit
    def chip_orch(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[nr, SIZE], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
    ) -> None:
        with pl.spmd(BLOCKS):
            gather_step(inp, data, signal)

    @pl.jit.host
    def host_orch(inputs: pl.Tensor[[nr, 1, SIZE], pl.FP32]) -> None:
        data_buf = pld.alloc_window_buffer(nr * SIZE * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(nr * pl.INT32.get_byte())
        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [nr, SIZE], dtype=pl.FP32)
            sig = pld.window(signal_buf, [nr, 1], dtype=pl.INT32)
            chip_orch(inputs[r], data, sig, device=r)

    return host_orch


@st.cases(
    *[
        pytest.param(
            st.case(
                _build_allgather_program(n_ranks, size),
                inputs={
                    "inputs": st.tensor(
                        (n_ranks, 1, size),
                        pl.FP32,
                        init=lambda r=n_ranks, s=size: _make_rank_inputs(r, s),
                    ),
                    "outputs": st.zeros((n_ranks, 1, n_ranks * size), pl.FP32),
                },
                name=f"l3_tensor_allgather_intrinsic_p{n_ranks}_n{size}",
                golden=lambda t: _expected_allgather(t["inputs"]),
                atol=1e-8,
            ),
            marks=pytest.mark.multi_card(n_ranks),
        )
        for size in (17, 4097, 65537)
        for n_ranks in (2, 4)
    ]
)
def test_allgather_intrinsic(case_run):
    """Compile and run mesh allgather via ``pld.tensor.allgather`` for P=2 or P=4."""
    case_run.assert_passed()


def test_allgather_in_multi_block_spmd_launch_is_rejected():
    """An InCore collective in a 4-block ``pl.spmd`` launch fails to compile (no device needed)."""
    n_ranks, size = 2, 64
    program = _build_allgather_in_spmd_program(n_ranks, size, blocks=4)
    inputs = _make_rank_inputs(n_ranks, size)
    with pytest.raises(ValueError, match="pld.tensor.allgather runs inside an SPMD launch of 4 blocks"):
        program.compile(
            inputs,
            config=RunConfig(
                platform="a2a3sim",
                codegen_only=True,
                distributed_config=DistributedConfig(device_ids=[0, 1], num_sub_workers=0),
            ),
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", *sys.argv[1:]])
