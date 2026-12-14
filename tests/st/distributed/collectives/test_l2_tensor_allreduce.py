# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Multicore mesh and ring AllReduce inside a single CHIP pipeline per rank."""

import sys
from dataclasses import replace

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from pypto import DataType
from pypto.ir import DistributedConfig


def _build_l2_allreduce(
    nr: int,
    size: int,
    cores: int,
    stride: int,
    dtype: DataType,
    reduce_op: pld.ReduceOp,
    *,
    mode: str = "mesh",
):
    # Keep the staging tiles aligned while preserving the ragged window shape.
    alignment = 32 // dtype.get_byte()
    cols = ((size + alignment - 1) // alignment) * alignment

    # A ring row covers one round and reserves a lane per peer and block,
    # including any spare lanes from the caller's stride.
    signal_rows = 2 * (nr - 1) + 1 if mode == "ring" else nr
    signal_cols = nr * stride if mode == "ring" else stride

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
        out: pl.Out[pl.Tensor[[1, size], dtype]],
    ) -> None:
        data = stage(inp, data)
        data = pld.tensor.allreduce(data, signal, op=reduce_op, mode=mode, core_num=cores)
        # Reuse each signal lane immediately. A second Sum remains observable
        # even after Max or Min has produced the same value on all ranks.
        data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, mode=mode, core_num=cores)
        consume(data, out)

    @pl.jit.host
    def host(
        inputs: pl.Tensor[[nr, 1, size], dtype],
        outputs: pl.Out[pl.Tensor[[nr, 1, size], dtype]],
    ) -> pl.Tensor[[nr, 1, size], dtype]:
        data_buf = pld.alloc_window_buffer(size * dtype.get_byte())
        signal_buf = pld.alloc_window_buffer(signal_rows * signal_cols * pl.INT32.get_byte())
        for rank in pl.range(pld.world_size()):
            data = pld.window(data_buf, [1, size], dtype=dtype)
            signal = pld.window(signal_buf, [signal_rows, signal_cols], dtype=pl.INT32)
            chip_pipeline(inputs[rank], data, signal, outputs[rank], worker=rank)
        return outputs

    return host


@pytest.mark.parametrize(
    ("nr", "size", "cores", "stride", "dtype", "reduce_op"),
    [
        pytest.param(2, 17, 2, 2, pl.FP32, pld.ReduceOp.Sum, id="idle-block"),
        pytest.param(2, 4127, 4, 6, pl.FP32, pld.ReduceOp.Sum, id="wide-stride"),
        pytest.param(2, 1031, 4, 4, pl.FP16, pld.ReduceOp.Max, id="fp16-max-then-sum"),
        pytest.param(4, 1041, 2, 2, pl.FP32, pld.ReduceOp.Sum, id="four-ranks"),
        pytest.param(2, 1024, 3, 3, pl.FP32, pld.ReduceOp.Min, id="odd-width-min"),
        pytest.param(2, 513, 2, 2, pl.FP16, pld.ReduceOp.Prod, id="fp16-prod"),
    ],
)
def test_l2_allreduce_signal_reuse(test_config, device_ids, nr, size, cores, stride, dtype, reduce_op):
    _check_signal_reuse(test_config, device_ids, nr, size, cores, stride, dtype, reduce_op, mode="mesh")


@pytest.mark.parametrize(
    ("nr", "size", "cores", "stride"),
    [
        pytest.param(2, 513, 1, 1, id="ring-p2-single"),
        pytest.param(2, 17, 4, 4, id="ring-p2-idle"),
        pytest.param(2, 4127, 4, 6, id="ring-p2-wide-stride"),
        pytest.param(4, 4097, 3, 3, id="ring-p4-ragged"),
    ],
)
def test_l2_ring_allreduce_signal_reuse(test_config, device_ids, nr, size, cores, stride):
    # At P=2 both neighbors are the same peer. P=4 exercises separate left
    # and right neighbors and multiple forwarding rounds before reuse.
    _check_signal_reuse(
        test_config, device_ids, nr, size, cores, stride, pl.FP32, pld.ReduceOp.Sum, mode="ring"
    )


def _check_signal_reuse(test_config, device_ids, nr, size, cores, stride, dtype, reduce_op, *, mode):
    if len(device_ids) < nr:
        pytest.skip(f"L2 allreduce needs {nr} devices, got {device_ids}")

    # Use small exact integers for both precisions and vary the winning rank by column.
    torch_dtype = torch.float16 if dtype == pl.FP16 else torch.float32
    inputs = (torch.arange(nr * size).remainder(31) - 15).reshape(nr, 1, size).to(torch_dtype)
    outputs = torch.full_like(inputs, torch.nan)
    program = _build_l2_allreduce(nr, size, cores, stride, dtype, reduce_op, mode=mode)
    compiled = program.compile(
        inputs,
        outputs,
        config=replace(
            test_config,
            distributed_config=DistributedConfig(device_ids=device_ids[:nr], num_sub_workers=0),
        ),
    )

    next_levels = compiled.output_dir / "next_levels"
    assert (next_levels / "chip_pipeline").is_dir()
    assert not any(path.name.startswith("builtin.tensor.") for path in next_levels.iterdir())
    compiled(inputs, outputs, config=test_config)

    reduce_fn = {
        pld.ReduceOp.Sum: torch.sum,
        pld.ReduceOp.Max: torch.amax,
        pld.ReduceOp.Min: torch.amin,
        pld.ReduceOp.Prod: torch.prod,
    }[reduce_op]
    reduced = reduce_fn(inputs, dim=0)
    torch.testing.assert_close(outputs, (reduced * nr).expand_as(outputs), rtol=0, atol=0)


if __name__ == "__main__":
    pytest.main([__file__, "-v", *sys.argv[1:]])
