# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Two-rank BF16 CCU allgather through generated modules and native registration."""

from contextlib import nullcontext

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from pypto import passes
from pypto.ir import DistributedConfig
from pypto.runtime import RunConfig


def _program(size, *, mixed_modes=False):
    @pl.jit.incore
    def stage_in(
        inp: pl.Tensor[[1, size], pl.BF16],
        data: pl.InOut[pld.DistributedTensor[[1, size], pl.BF16]],
    ) -> pld.DistributedTensor[[1, size], pl.BF16]:
        tile = pl.load(inp, [0, 0], [1, size])
        return pl.store(tile, [0, 0], data)

    @pl.jit.incore
    def stage_out(
        data: pld.DistributedTensor[[2, size], pl.BF16],
        out: pl.Out[pl.Tensor[[2, size], pl.BF16]],
    ) -> pl.Tensor[[2, size], pl.BF16]:
        for r in pl.range(2):
            tile = pl.load(data, [r, 0], [1, size])
            out = pl.store(tile, [r, 0], out)
        return out

    @pl.jit
    def chip(
        inp: pl.Tensor[[1, size], pl.BF16],
        data: pl.InOut[pld.DistributedTensor[[1, size], pl.BF16]],
        target: pl.InOut[pld.DistributedTensor[[2, size], pl.BF16]],
        signal: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        out: pl.Out[pl.Tensor[[2, size], pl.BF16]],
    ) -> None:
        data = stage_in(inp, data)
        target = pld.tensor.allgather(data, target, signal, engine=pld.CommEngine.CCU_SCHED)
        target = pld.tensor.allgather(data, target, signal, engine=pld.CommEngine.CCU_SCHED)
        stage_out(target, out)

    @pl.jit.host
    def host(
        inputs: pl.Tensor[[2, 1, size], pl.BF16],
        outputs: pl.Out[pl.Tensor[[2, 2, size], pl.BF16]],
    ) -> pl.Tensor[[2, 2, size], pl.BF16]:
        input_buf = pld.alloc_window_buffer(size * pl.BF16.get_byte())
        target_buf = pld.alloc_window_buffer(2 * size * pl.BF16.get_byte())
        signal_buf = pld.alloc_window_buffer(2 * pl.INT32.get_byte())
        for r in pl.range(2):
            data = pld.window(input_buf, [1, size], dtype=pl.BF16)
            target = pld.window(target_buf, [2, size], dtype=pl.BF16)
            signal = pld.window(signal_buf, [2, 1], dtype=pl.INT32)
            chip(inputs[r], data, target, signal, outputs[r], device=r)
        return outputs

    if not mixed_modes:
        return host

    @pl.jit
    def mixed_chip(
        inp: pl.Tensor[[1, size], pl.BF16],
        data_sched: pl.InOut[pld.DistributedTensor[[1, size], pl.BF16]],
        target_sched: pl.InOut[pld.DistributedTensor[[2, size], pl.BF16]],
        signal_sched: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        data_ms: pl.InOut[pld.DistributedTensor[[1, size], pl.BF16]],
        target_ms: pl.InOut[pld.DistributedTensor[[2, size], pl.BF16]],
        signal_ms: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        out_sched: pl.Out[pl.Tensor[[2, size], pl.BF16]],
        out_ms: pl.Out[pl.Tensor[[2, size], pl.BF16]],
    ) -> None:
        data_sched = stage_in(inp, data_sched)
        data_ms = stage_in(inp, data_ms)
        target_sched = pld.tensor.allgather(
            data_sched, target_sched, signal_sched, engine=pld.CommEngine.CCU_SCHED
        )
        target_ms = pld.tensor.allgather(data_ms, target_ms, signal_ms, engine=pld.CommEngine.CCU_MS)
        stage_out(target_sched, out_sched)
        stage_out(target_ms, out_ms)

    @pl.jit.host
    def mixed_host(
        inputs: pl.Tensor[[2, 1, size], pl.BF16],
        outputs_sched: pl.Out[pl.Tensor[[2, 2, size], pl.BF16]],
        outputs_ms: pl.Out[pl.Tensor[[2, 2, size], pl.BF16]],
    ) -> None:
        data_sched_buf = pld.alloc_window_buffer(size * pl.BF16.get_byte())
        target_sched_buf = pld.alloc_window_buffer(2 * size * pl.BF16.get_byte())
        signal_sched_buf = pld.alloc_window_buffer(2 * pl.INT32.get_byte())
        data_ms_buf = pld.alloc_window_buffer(size * pl.BF16.get_byte())
        target_ms_buf = pld.alloc_window_buffer(2 * size * pl.BF16.get_byte())
        signal_ms_buf = pld.alloc_window_buffer(2 * pl.INT32.get_byte())
        for r in pl.range(2):
            data_sched = pld.window(data_sched_buf, [1, size], dtype=pl.BF16)
            target_sched = pld.window(target_sched_buf, [2, size], dtype=pl.BF16)
            signal_sched = pld.window(signal_sched_buf, [2, 1], dtype=pl.INT32)
            data_ms = pld.window(data_ms_buf, [1, size], dtype=pl.BF16)
            target_ms = pld.window(target_ms_buf, [2, size], dtype=pl.BF16)
            signal_ms = pld.window(signal_ms_buf, [2, 1], dtype=pl.INT32)
            mixed_chip(
                inputs[r],
                data_sched,
                target_sched,
                signal_sched,
                data_ms,
                target_ms,
                signal_ms,
                outputs_sched[r],
                outputs_ms[r],
                device=r,
            )

    return mixed_host


@pytest.mark.platforms("a5")
@pytest.mark.parametrize("size", [64, 1024])
@pytest.mark.parametrize("prepared", [False, True], ids=["one-shot", "prepared"])
@pytest.mark.parametrize(
    "runtime", [passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER, passes.RuntimeKind.HOST_BUILD_GRAPH]
)
def test_ccu_bf16_allgather(test_config, device_ids, size, prepared, runtime):
    if len(device_ids) < 2:
        pytest.skip("CCU allgather requires two devices")
    inputs = (torch.arange(2 * size, dtype=torch.float32).reshape(2, 1, size) / 8 - size / 8).bfloat16()
    outputs = torch.zeros((2, 2, size), dtype=torch.bfloat16)
    if prepared:
        inputs.share_memory_()
        outputs.share_memory_()
    with passes.PassContext([], runtime=runtime):
        compiled = _program(size).compile(
            inputs,
            outputs,
            config=RunConfig(
                platform="a5",
                distributed_config=DistributedConfig(device_ids=device_ids[:2], num_sub_workers=0),
            ),
        )
    config = RunConfig(platform="a5")
    context = compiled.prepare(config=config, persistent=True) if prepared else nullcontext()
    with context as worker:
        for round_id in range(2):
            inputs.add_(round_id)
            outputs.fill_(float("nan"))
            if worker is None:
                compiled(inputs, outputs, config=config)
            else:
                worker.run(compiled, inputs, outputs, config=config)
            expected = inputs[:, 0].unsqueeze(0).expand(2, -1, -1)
            assert torch.equal(outputs, expected)


@pytest.mark.platforms("a5")
def test_ccu_bf16_allgather_mixed_domains(test_config, device_ids):
    if len(device_ids) < 2:
        pytest.skip("CCU allgather requires two devices")
    size = 4096
    inputs = torch.arange(2 * size, dtype=torch.float32).reshape(2, 1, size).bfloat16()
    outputs_sched = torch.full((2, 2, size), float("nan"), dtype=torch.bfloat16)
    outputs_ms = torch.full_like(outputs_sched, float("nan"))
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        compiled = _program(size, mixed_modes=True).compile(
            inputs,
            outputs_sched,
            outputs_ms,
            config=RunConfig(
                platform="a5",
                distributed_config=DistributedConfig(device_ids=device_ids[:2], num_sub_workers=0),
            ),
        )
    compiled(inputs, outputs_sched, outputs_ms, config=RunConfig(platform="a5"))
    expected = inputs[:, 0].unsqueeze(0).expand(2, -1, -1)
    assert torch.equal(outputs_sched, expected)
    assert torch.equal(outputs_ms, expected)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
