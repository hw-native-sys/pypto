# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Run a fixed-size all-to-all between two compute tasks in one CHIP pipeline."""

from dataclasses import replace

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from pypto.ir import DistributedConfig


def _build_pipeline(nr: int, width: int):
    @pl.jit.incore
    def stage_step(
        inp: pl.Tensor[[nr, width], pl.FP32],
        stage: pl.InOut[pld.DistributedTensor[[nr, width], pl.FP32]],
    ) -> pld.DistributedTensor[[nr, width], pl.FP32]:
        for dest in pl.range(nr):
            row = pl.load(inp, [dest, 0], [1, width])
            stage = pl.store(row, [dest, 0], stage)
        return stage

    @pl.jit.incore
    def consume_step(
        data: pld.DistributedTensor[[nr, width], pl.FP32],
        out: pl.Out[pl.Tensor[[nr, width], pl.FP32]],
    ) -> None:
        for src in pl.range(nr):
            row = pl.load(data, [src, 0], [1, width])
            out = pl.store(row, [src, 0], out)

    @pl.jit
    def chip_pipeline(
        inp: pl.Tensor[[nr, width], pl.FP32],
        stage: pl.InOut[pld.DistributedTensor[[nr, width], pl.FP32]],
        target: pl.InOut[pld.DistributedTensor[[nr, width], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[nr, 1], pl.INT32]],
        out: pl.Out[pl.Tensor[[nr, width], pl.FP32]],
    ) -> None:
        stage = stage_step(inp, stage)
        target = pld.tensor.all_to_all(stage, target, signal)
        consume_step(target, out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[nr, nr, width], pl.FP32],
        outputs: pl.Out[pl.Tensor[[nr, nr, width], pl.FP32]],
    ) -> pl.Tensor[[nr, nr, width], pl.FP32]:
        stage_buf = pld.alloc_window_buffer(nr * width * pl.FP32.get_byte())
        target_buf = pld.alloc_window_buffer(nr * width * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(nr * pl.INT32.get_byte())
        for rank in pl.range(pld.world_size()):
            stage = pld.window(stage_buf, [nr, width], dtype=pl.FP32)
            target = pld.window(target_buf, [nr, width], dtype=pl.FP32)
            signal = pld.window(signal_buf, [nr, 1], dtype=pl.INT32)
            chip_pipeline(inputs[rank], stage, target, signal, outputs[rank], worker=rank)
        return outputs

    return host_orch


@pytest.mark.parametrize(("nr", "width"), [(2, 64), (4, 320)])
def test_l2_tensor_all_to_all(test_config, device_ids, nr, width):
    """Exercise a short row and a row with a tail beyond the builtin's 256-element tile."""
    if len(device_ids) < nr:
        pytest.skip(f"all_to_all needs {nr} devices, got {device_ids}")

    inputs = torch.arange(nr * nr * width, dtype=torch.float32).reshape(nr, nr, width)
    outputs = torch.empty_like(inputs)
    config = replace(test_config, distributed_config=DistributedConfig(device_ids=device_ids[:nr]))
    compiled = _build_pipeline(nr, width).compile(inputs, outputs, config=config)
    levels = compiled.output_dir / "next_levels"
    assert (levels / "chip_pipeline/kernels/aiv/__builtin_all_to_all__fp32.cpp").is_file()
    assert not list(levels.glob("builtin.tensor.*"))
    compiled(inputs, outputs, config=test_config)
    # Source s sends row d to row s of destination d, including self transfers.
    assert torch.equal(outputs, inputs.transpose(0, 1))


def test_l2_tensor_all_to_all_reuses_target(test_config, device_ids):
    """A fast rank must wait until every peer has consumed the previous target."""
    nr, width = 2, 64
    if len(device_ids) < nr:
        pytest.skip(f"all_to_all needs {nr} devices, got {device_ids}")

    @pl.jit.incore
    def copy_rows(
        target: pld.DistributedTensor[[nr, width], pl.FP32],
        out: pl.Out[pl.Tensor[[nr, width], pl.FP32]],
        rank: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[nr, width], pl.FP32]:
        # Keep rank 1 reading the first result while rank 0 reaches the next exchange.
        for i in pl.range(1 + rank * 10000):
            for src in pl.range(nr):
                row = pl.load(target, [src, 0], [1, width])
                out = pl.store(row, [src, 0], out)
        return out

    @pl.jit
    def exchange_twice(
        inp: pl.Tensor[[nr, width], pl.FP32],
        target: pl.InOut[pld.DistributedTensor[[nr, width], pl.FP32]],
        signal: pl.InOut[pld.DistributedTensor[[nr], pl.INT32]],
        first: pl.Out[pl.Tensor[[nr, width], pl.FP32]],
        second: pl.Out[pl.Tensor[[nr, width], pl.FP32]],
        rank: pl.Scalar[pl.INT32],
    ) -> None:
        target = pld.tensor.all_to_all(inp, target, signal)
        first = copy_rows(target, first, rank)
        # The second exchange depends on the local copy and reuses both windows.
        target = pld.tensor.all_to_all(first, target, signal)
        copy_rows(target, second, 0)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[nr, nr, width], pl.FP32],
        first: pl.Out[pl.Tensor[[nr, nr, width], pl.FP32]],
        second: pl.Out[pl.Tensor[[nr, nr, width], pl.FP32]],
    ) -> tuple[pl.Tensor[[nr, nr, width], pl.FP32], pl.Tensor[[nr, nr, width], pl.FP32]]:
        target_buf = pld.alloc_window_buffer(nr * width * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(nr * pl.INT32.get_byte())
        for rank in pl.range(pld.world_size()):
            target = pld.window(target_buf, [nr, width], dtype=pl.FP32)
            signal = pld.window(signal_buf, [nr], dtype=pl.INT32)
            exchange_twice(inputs[rank], target, signal, first[rank], second[rank], rank, worker=rank)
        return first, second

    inputs = torch.arange(nr * nr * width, dtype=torch.float32).reshape(nr, nr, width)
    first, second = torch.empty_like(inputs), torch.empty_like(inputs)
    config = replace(test_config, distributed_config=DistributedConfig(device_ids=device_ids[:nr]))
    compiled = host_orch.compile(inputs, first, second, config=config)
    compiled(inputs, first, second, config=test_config)
    # Swapping the source and destination axes twice restores the original input.
    assert torch.equal(first, inputs.transpose(0, 1))
    assert torch.equal(second, inputs)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
