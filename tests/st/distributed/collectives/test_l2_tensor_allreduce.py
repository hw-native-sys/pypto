# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Multicore mesh and ring AllReduce inside a single CHIP pipeline per rank."""

import functools
import sys
from typing import Any

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from harness import st
from pypto import DataType


def _build_l2_allreduce(  # noqa: PLR0913
    nr: int,
    size: int,
    cores: int,
    stride: int,
    dtype: DataType,
    reduce_op: pld.ReduceOp,
    *,
    mode: str = "mesh",
    runtime_width: bool = False,
    signal_ranks: int | None = None,
):
    # Keep the staging tiles aligned while preserving the ragged window shape.
    alignment = 32 // dtype.get_byte()
    cols = ((size + alignment - 1) // alignment) * alignment

    # A ring row covers one round and reserves a lane per peer and block,
    # including any spare lanes from the caller's stride.
    peers = nr if signal_ranks is None else signal_ranks
    signal_rows = 2 * (peers - 1) + 1 if mode == "ring" else peers
    signal_cols = peers * stride if mode == "ring" else stride

    @pl.jit.incore
    def stage(
        inp: pl.Tensor[[1, size], dtype],
        data: pl.InOut[pld.DistributedTensor[[1, size], dtype]],
    ) -> pld.DistributedTensor[[1, size], dtype]:
        tile = pl.load(inp, [0, 0], [1, cols], valid_shape=[1, size])
        return pl.store(tile, [0, 0], data)

    @pl.jit.incore
    def consume(
        data: pld.DistributedTensor[[1, size], dtype],
        out: pl.Out[pl.Tensor[[1, size], dtype]],
    ) -> pl.Tensor[[1, size], dtype]:
        tile = pl.load(data, [0, 0], [1, cols], valid_shape=[1, size])
        return pl.store(tile, [0, 0], out)

    @pl.jit
    def chip_pipeline(
        inp: pl.Tensor[[1, size], dtype],
        data: pl.InOut[pld.DistributedTensor[[1, size], dtype]],
        signal: pl.InOut[pld.DistributedTensor[[signal_rows, signal_cols], pl.INT32]],
        width: pl.Scalar[pl.INT16],
        out: pl.Out[pl.Tensor[[1, size], dtype]],
    ) -> None:
        data = stage(inp, data)
        # The JIT folds this branch so the static cases still exercise the integer
        # kwarg. Reuse the same signal immediately, with Sum observable after Max/Min.
        if runtime_width:
            data = pld.tensor.allreduce(data, signal, op=reduce_op, mode=mode, core_num=width)
            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, mode=mode, core_num=width)
        else:
            data = pld.tensor.allreduce(data, signal, op=reduce_op, mode=mode, core_num=cores)
            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, mode=mode, core_num=cores)
        consume(data, out)

    @pl.jit.host
    def host(
        inputs: pl.Tensor[[nr, 1, size], dtype],
        requested: pl.Tensor[[1], pl.INT16],
        outputs: pl.Out[pl.Tensor[[nr, 1, size], dtype]],
    ) -> pl.Tensor[[nr, 1, size], dtype]:
        width = pl.read(requested, [0])
        data_buf = pld.alloc_window_buffer(size * dtype.get_byte())
        signal_buf = pld.alloc_window_buffer(signal_rows * signal_cols * pl.INT32.get_byte())
        for rank in pl.range(pld.world_size()):
            data = pld.window(data_buf, [1, size], dtype=dtype)
            signal = pld.window(signal_buf, [signal_rows, signal_cols], dtype=pl.INT32)
            chip_pipeline(inputs[rank], data, signal, width, outputs[rank], worker=rank)
        return outputs

    return host


_REDUCE_FN = {
    pld.ReduceOp.Sum: torch.sum,
    pld.ReduceOp.Max: torch.amax,
    pld.ReduceOp.Min: torch.amin,
    pld.ReduceOp.Prod: torch.prod,
}


def _make_l2_inputs(nr: int, size: int, dtype: DataType) -> torch.Tensor:
    # Use small exact integers for both precisions and vary the winning rank by column.
    torch_dtype = torch.float16 if dtype == pl.FP16 else torch.float32
    return (torch.arange(nr * size).remainder(31) - 15).reshape(nr, 1, size).to(torch_dtype)


def _expected_static_allreduce(inputs: torch.Tensor, nr: int, reduce_op: pld.ReduceOp) -> torch.Tensor:
    reduce_fn = _REDUCE_FN[reduce_op]
    return (reduce_fn(inputs, dim=0) * nr).expand_as(inputs).contiguous()


def _assert_l2_chip_pipeline_layout(work_dir) -> None:
    next_levels = work_dir / "next_levels"
    assert (next_levels / "chip_pipeline").is_dir()
    assert not any(path.name.startswith("builtin.tensor.") for path in next_levels.iterdir())


def _make_signal_reuse_param(  # noqa: PLR0913
    nr: int,
    size: int,
    cores: int,
    stride: int,
    dtype: DataType,
    reduce_op: pld.ReduceOp,
    *,
    mode: str,
    param_id: str,
) -> Any:
    safe_id = param_id.replace("-", "_")
    return pytest.param(
        st.case(
            functools.partial(_build_l2_allreduce, nr, size, cores, stride, dtype, reduce_op, mode=mode),
            name=f"l2_allreduce_{mode}_{safe_id}",
            inputs={
                "inputs": st.tensor(
                    (nr, 1, size), dtype, init=functools.partial(_make_l2_inputs, nr, size, dtype)
                ),
                "requested": st.full((1,), cores, pl.INT16),
                "outputs": st.full((nr, 1, size), float("nan"), dtype),
            },
            golden=lambda t, p=nr, op=reduce_op: _expected_static_allreduce(t["inputs"], p, op),
            rtol=0.0,
            atol=0.0,
        ),
        marks=pytest.mark.multi_card(nr),
        id=param_id,
    )


@st.cases(
    _make_signal_reuse_param(2, 17, 2, 2, pl.FP32, pld.ReduceOp.Sum, mode="mesh", param_id="idle-block"),
    _make_signal_reuse_param(2, 4127, 4, 6, pl.FP32, pld.ReduceOp.Sum, mode="mesh", param_id="wide-stride"),
    _make_signal_reuse_param(
        2, 1031, 4, 4, pl.FP16, pld.ReduceOp.Max, mode="mesh", param_id="fp16-max-then-sum"
    ),
    _make_signal_reuse_param(4, 1041, 2, 2, pl.FP32, pld.ReduceOp.Sum, mode="mesh", param_id="four-ranks"),
    _make_signal_reuse_param(2, 1024, 3, 3, pl.FP32, pld.ReduceOp.Min, mode="mesh", param_id="odd-width-min"),
    _make_signal_reuse_param(2, 513, 2, 2, pl.FP16, pld.ReduceOp.Prod, mode="mesh", param_id="fp16-prod"),
)
def test_l2_allreduce_signal_reuse(case_run):
    case_run.assert_passed()
    _assert_l2_chip_pipeline_layout(case_run.work_dir)


@st.cases(
    _make_signal_reuse_param(2, 513, 1, 1, pl.FP32, pld.ReduceOp.Sum, mode="ring", param_id="ring-p2-single"),
    _make_signal_reuse_param(2, 17, 4, 4, pl.FP32, pld.ReduceOp.Sum, mode="ring", param_id="ring-p2-idle"),
    _make_signal_reuse_param(
        2, 4127, 4, 6, pl.FP32, pld.ReduceOp.Sum, mode="ring", param_id="ring-p2-wide-stride"
    ),
    _make_signal_reuse_param(
        4, 4097, 3, 3, pl.FP32, pld.ReduceOp.Sum, mode="ring", param_id="ring-p4-ragged"
    ),
)
def test_l2_ring_allreduce_signal_reuse(case_run):
    # At P=2 both neighbors are the same peer. P=4 exercises separate left
    # and right neighbors and multiple forwarding rounds before reuse.
    case_run.assert_passed()
    _assert_l2_chip_pipeline_layout(case_run.work_dir)


@pytest.mark.multi_card(2)
@pytest.mark.stages("compile")
@st.cases(
    *(
        pytest.param(
            st.case(
                functools.partial(
                    _build_l2_allreduce,
                    2,
                    4127,
                    4,
                    4,
                    pl.FP32,
                    pld.ReduceOp.Sum,
                    mode=mode,
                    runtime_width=True,
                ),
                name=f"l2_allreduce_runtime_core_num_{mode}",
            ),
            id=mode,
        )
        for mode in ("mesh", "ring")
    )
)
def test_l2_allreduce_runtime_core_num(case_run, test_config):
    case_run.assert_passed()
    _assert_l2_chip_pipeline_layout(case_run.work_dir)
    compiled = case_run.compiled

    nr, size, stride = 2, 4127, 4
    inputs = _make_l2_inputs(nr, size, pl.FP32)
    # Exercise both sides of the SPMD guard and a request with more blocks
    # than signal lanes. The participating blocks must still cover all tiles.
    widths = (1, 0, 3, -1, 4, stride + 1)
    requested = torch.tensor([widths[0]], dtype=torch.int16)
    outputs = torch.empty_like(inputs)

    def check_width(run, width):
        # Change the payload so a stale result cannot match the next golden.
        requested.fill_(width)
        inputs.add_(1)
        outputs.fill_(torch.nan)
        run(inputs, requested, outputs, config=test_config)
        # An empty launch preserves each rank's own staged data on both calls.
        expected = (torch.sum(inputs, dim=0) * nr).expand_as(outputs) if width > 0 else inputs
        torch.testing.assert_close(outputs, expected, rtol=0, atol=0)

    # Keep mesh on the original one-shot path for every width. The shared
    # worker variant showed intermittent tail mismatches on A3.
    if case_run.case.name == "l2_allreduce_runtime_core_num_mesh":
        for width in widths:
            check_width(compiled, width)
        return

    # For ring, cover one-shot dispatch before sharing buffers and forking
    # a worker for the remaining widths. Each dispatch gets a fresh domain.
    check_width(compiled, widths[0])
    for tensor in (inputs, requested, outputs):
        tensor.share_memory_()
    with compiled.prepare(config=test_config) as worker:
        for width in widths[1:]:
            check_width(worker, width)


_WRONG_SIGNAL_CASES = (
    ("mesh", 2, 1),
    ("ring", 4, 2),
)
_WRONG_SIGNAL_RANKS = {
    f"l2_allreduce_wrong_signal_{mode}_p{nr}_sr{sr}": nr for mode, nr, sr in _WRONG_SIGNAL_CASES
}


@pytest.mark.platforms(
    "a2a3sim",
    "a5sim",
    reason="Exercise fatal completion only in simulation to avoid poisoning a hardware worker",
)
@pytest.mark.stages("compile")
@st.cases(
    *(
        pytest.param(
            st.case(
                functools.partial(
                    _build_l2_allreduce,
                    nr,
                    1024,
                    2,
                    4,
                    pl.FP32,
                    pld.ReduceOp.Sum,
                    mode=mode,
                    signal_ranks=sr,
                ),
                name=f"l2_allreduce_wrong_signal_{mode}_p{nr}_sr{sr}",
            ),
            marks=pytest.mark.multi_card(nr),
            id=f"{mode}-{nr}-{sr}",
        )
        for mode, nr, sr in _WRONG_SIGNAL_CASES
    )
)
def test_chip_allreduce_rejects_wrong_signal_domain(case_run, test_config):
    # The shape is valid for a smaller domain. The bound CommContext is the
    # first source of the actual rank count on the CHIP path.
    case_run.assert_passed()
    nr = _WRONG_SIGNAL_RANKS[case_run.case.name]
    compiled = case_run.compiled
    inputs = torch.ones((nr, 1, 1024), dtype=torch.float32)
    args = (inputs, torch.tensor([2], dtype=torch.int16), torch.empty_like(inputs))
    # TensorMap surfaces INVALID_ARGS (-5). HostBuildGraph maps a failed
    # device completion to ASYNC_REGISTRATION_FAILED (-103).
    with pytest.raises(RuntimeError, match=r"failed with code -(?:5|103)\b"):
        compiled(*args, config=test_config)


if __name__ == "__main__":
    pytest.main([__file__, "-v", *sys.argv[1:]])
