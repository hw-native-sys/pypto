# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Compute row-wise softmax for an 8 x 64 FP32 tensor on A5.

Each hardware loop iteration loads one row into a 64-lane register.
Subtract the row maximum before exponentiation, then divide by the row sum.

Compile in an activated PyPTO/PTOAS environment.

    python examples/a5/10_register_softmax.py --save-kernels-dir build/reg-softmax

Run and check against PyTorch on an allocated A5 device.

    task-submit --device auto --run \
        'python examples/a5/10_register_softmax.py --device-id "$TASK_DEVICE"'
"""

import argparse

import pypto.language as pl
import torch
from pypto import CacheConfig
from pypto.backend import BackendType
from pypto.runtime import ExecutionMode, RunConfig


@pl.jit.incore
def register_softmax(
    src: pl.Tensor[[8, 64], pl.FP32],
    out: pl.Out[pl.Tensor[[8, 64], pl.FP32]],
) -> pl.Tensor[[8, 64], pl.FP32]:
    src_tile = pl.load(src, [0, 0], [8, 64], target_memory=pl.MemorySpace.Vec)
    src_flat = pl.reshape(src_tile, [512])
    out_flat = pl.create_tile([512], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=64)
        for row in pl.hardware_loop(8):
            values = pl.reg.load(src_flat, offset=row * 64, lanes=64)
            row_max = pl.reg.reduce_max(values, mask)
            shifted = pl.reg.sub(values, pl.reg.group_broadcast(row_max, lanes=64))
            exp_values = pl.reg.exp(shifted)
            row_sum = pl.reg.reduce_sum(exp_values, mask, reassoc=True)
            normalized = pl.reg.div(exp_values, pl.reg.group_broadcast(row_sum, lanes=64))
            _stored = pl.reg.store(out_flat, offset=row * 64, value=normalized)
    return pl.store(pl.reshape(out_flat, [8, 64]), [0, 0], out)


@pl.jit
def softmax(
    src: pl.Tensor[[8, 64], pl.FP32],
    out: pl.Out[pl.Tensor[[8, 64], pl.FP32]],
) -> pl.Tensor[[8, 64], pl.FP32]:
    return register_softmax(src, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-id", type=int, help="Allocated A5 device ID. Omit to compile only.")
    parser.add_argument("--save-kernels-dir", help="Directory for generated kernel sources")
    args = parser.parse_args()
    config = RunConfig(
        backend_type=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        device_id=0 if args.device_id is None else args.device_id,
        cache_config=CacheConfig(enabled=False),
        save_kernels_dir=args.save_kernels_dir,
        dump_passes=bool(args.save_kernels_dir),
    )
    compiled = softmax.compile(config=config)
    compiled.load()
    if args.device_id is None:
        print("OK: compiled RegScope softmax for A5")
        return

    generator = torch.Generator().manual_seed(0)
    src = torch.randn((8, 64), dtype=torch.float32, generator=generator)
    # Large row offsets still give finite probabilities after max subtraction.
    src[0] += 1000
    src[1] -= 1000
    src[2].fill_(7)
    out = torch.zeros_like(src)
    compiled(src, out, config=config)
    expected = torch.softmax(src, dim=-1)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)
    print(f"PASS RegScope softmax (max abs error: {(out - expected).abs().max().item():.3g})")


if __name__ == "__main__":
    main()
