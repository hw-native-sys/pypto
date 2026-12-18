# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compile three elementwise selections on 128 FP32 lanes for Ascend A5.

The output rows hold a thresholded shift, a zero clamp, and a piecewise clamp.
Run with --save-kernels-dir build/register-select to inspect the generated PTO.
"""

import argparse

import pypto.language as pl
from pypto import CacheConfig
from pypto.backend import BackendType
from pypto.runtime import ExecutionMode, RunConfig


@pl.jit.incore
def register_select(
    src: pl.Tensor[[1, 128], pl.FP32],
    dst: pl.Out[pl.Tensor[[3, 128], pl.FP32]],
    threshold: pl.Scalar[pl.FP32],
    lower: pl.Scalar[pl.FP32],
    upper: pl.Scalar[pl.FP32],
) -> pl.Tensor[[3, 128], pl.FP32]:
    src_tile = pl.load(src, [0, 0], [1, 128], target_memory=pl.Mem.Vec)
    flat = pl.reshape(src_tile, [128])
    result = pl.tile.full([384], dtype=pl.FP32, value=0.0)
    with pl.reg_scope():
        v = pl.reg.load(flat, lanes=128)
        shifted = pl.select(v > threshold, v - threshold, 0.0)
        positive = pl.select(v < 0.0, 0.0, v)
        clamped = pl.select(v < lower, lower, pl.select(v > upper, upper, v))
        result = pl.reg.store(result, 0, shifted)
        result = pl.reg.store(result, 128, positive)
        result = pl.reg.store(result, 256, clamped)
    pl.store(pl.reshape(result, [3, 128]), [0, 0], dst)
    return dst


@pl.jit
def select_rows(
    src: pl.Tensor[[1, 128], pl.FP32],
    dst: pl.Out[pl.Tensor[[3, 128], pl.FP32]],
    threshold: pl.Scalar[pl.FP32],
    lower: pl.Scalar[pl.FP32],
    upper: pl.Scalar[pl.FP32],
) -> pl.Tensor[[3, 128], pl.FP32]:
    return register_select(src, dst, threshold, lower, upper)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-kernels-dir", help="Directory for generated kernel sources")
    args = parser.parse_args()
    select_rows.compile(
        config=RunConfig(
            arch=BackendType.Ascend950,
            execution_mode=ExecutionMode.ONBOARD,
            cache_config=CacheConfig(enabled=False),
            save_kernels_dir=args.save_kernels_dir,
        )
    )
    print("Compiled the three register selections for A5.")


if __name__ == "__main__":
    main()
