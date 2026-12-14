# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Compile an A5 example for Reg copy, bitwise NOT, and descending indices."""

import argparse

import pypto.language as pl
from pypto import CacheConfig
from pypto.backend import BackendType
from pypto.runtime import RunConfig


@pl.jit.incore
def copy_and_not_kernel(
    src: pl.Tensor[[1, 64], pl.FP32],
    out: pl.InOut[pl.Tensor[[1, 64], pl.FP32]],
) -> pl.Tensor[[1, 64], pl.FP32]:
    source = pl.reshape(pl.load(src, [0, 0], [1, 64], target_memory=pl.MemorySpace.Vec), [64])
    result = pl.reshape(pl.load(out, [0, 0], [1, 64], target_memory=pl.MemorySpace.Vec), [64])
    with pl.reg_scope():
        values = pl.reg.load(source, lanes=64)
        all_lanes = pl.reg.full_mask(lanes=64)
        first_half = pl.reg.active_mask(32, lanes=64)
        active = pl.reg.copy_mask(all_lanes, first_half)
        inverted = pl.reg.bitwise_not(values, active)
        descending = pl.reg.index_gen(10.0, lanes=64, dtype=pl.FP32, order="descending")
        # Lanes 0..31 hold the inverted FP32 storage bits. Lanes 32..63
        # retain the corresponding values from the descending sequence.
        merged = pl.reg.copy(descending, inverted, active)
        _stored = pl.reg.store(result, value=merged)
    return pl.store(pl.reshape(result, [1, 64]), [0, 0], out)


@pl.jit
def register_copy_and_not(
    src: pl.Tensor[[1, 64], pl.FP32],
    out: pl.InOut[pl.Tensor[[1, 64], pl.FP32]],
) -> pl.Tensor[[1, 64], pl.FP32]:
    return copy_and_not_kernel(src, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-kernels-dir", default="build/register-copy")
    args = parser.parse_args()
    config = RunConfig(
        arch=BackendType.Ascend950,
        cache_config=CacheConfig(enabled=False),
        save_kernels_dir=args.save_kernels_dir,
    )
    register_copy_and_not.compile(config=config)


if __name__ == "__main__":
    main()
