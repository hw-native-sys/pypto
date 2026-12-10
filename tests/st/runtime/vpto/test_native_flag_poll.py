# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Cross-core release/acquire handshake through the persistent A5 task ABI."""

import os
import sys
from pathlib import Path

import pypto.language as pl
import pytest
import torch
from pypto.backend import BackendType
from pypto.runtime import ChipWorker, ExecutionMode, RunConfig

pytestmark = pytest.mark.platforms("a5", reason="Native scalar GM accesses require A5")


def _compile_poll(core, directory):
    @pl.jit.incore(level=core)
    def poll(
        flags: pl.InOut[pl.Tensor[[3], pl.INT32]],
        result: pl.Out[pl.Tensor[[2], pl.INT32]],
        payload: pl.Scalar[pl.INT32],
    ) -> tuple[pl.Tensor[[3], pl.INT32], pl.Tensor[[2], pl.INT32]]:
        pl.func_attr({"pto_backend": "vpto"})
        if pl.get_block_idx() == 0:
            # The consumer takes its first sample before allowing the producer to publish.
            entered = pl.tensor.read(flags, 2, cache=pl.CachePolicy.DCACHE_BYPASS)
            attempts = 0
            while entered == 0 and attempts < 1000000:
                entered = pl.tensor.read(flags, 2, cache=pl.CachePolicy.DCACHE_BYPASS)
                attempts = attempts + 1
            if entered == 1:
                pl.tensor.write(flags, 1, payload, cache=pl.CachePolicy.DCACHE_BYPASS)
                pl.system.fence()
                pl.tensor.write(flags, 0, 1, cache=pl.CachePolicy.DCACHE_BYPASS)
        else:
            ready = pl.tensor.read(flags, 0, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.tensor.write(result, 0, ready, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.system.fence()
            pl.tensor.write(flags, 2, 1, cache=pl.CachePolicy.DCACHE_BYPASS)
            retries = 0
            while ready == 0 and retries < 1000000:
                ready = pl.tensor.read(flags, 0, cache=pl.CachePolicy.DCACHE_BYPASS)
                retries = retries + 1
            if ready == 1:
                pl.system.fence()
                value = pl.tensor.read(flags, 1, cache=pl.CachePolicy.DCACHE_BYPASS)
                pl.tensor.write(result, 1, value, cache=pl.CachePolicy.DCACHE_BYPASS)
            else:
                pl.tensor.write(result, 1, -1, cache=pl.CachePolicy.DCACHE_BYPASS)
        return flags, result

    @pl.jit
    def main(
        flags: pl.InOut[pl.Tensor[[3], pl.INT32]],
        result: pl.Out[pl.Tensor[[2], pl.INT32]],
        payload: pl.Scalar[pl.INT32],
    ) -> tuple[pl.Tensor[[3], pl.INT32], pl.Tensor[[2], pl.INT32]]:
        with pl.spmd(2, sync_start=True):
            flags, result = poll(flags, result, payload)
        return flags, result

    return main.compile(
        config=RunConfig(
            backend_type=BackendType.Ascend950,
            execution_mode=ExecutionMode.ONBOARD,
            save_kernels_dir=str(directory),
        )
    )


@pytest.mark.parametrize("core", [pl.Level.AIC, pl.Level.AIV])
def test_persistent_scalar_flag_poll(core, tmp_path):
    if os.environ.get("PYPTO_RUN_VPTO_ONBOARD") != "1":
        pytest.skip("Set PYPTO_RUN_VPTO_ONBOARD=1 and PYPTO_VPTO_DEVICE_ID to run on A5")
    directory = Path(tmp_path) / core.name
    compiled = _compile_poll(core, directory)
    compiled.load()
    _run_handshake(compiled, int(os.environ["PYPTO_VPTO_DEVICE_ID"]))


def _run_handshake(compiled, device_id):
    config = RunConfig(
        backend_type=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        device_id=device_id,
    )
    with ChipWorker(config=config, runtime=compiled.runtime_name) as worker:
        handle = worker.register(compiled)
        for payload in (42, -1234567, 7654321):
            flags = torch.zeros(3, dtype=torch.int32)
            result = torch.full((2,), -99, dtype=torch.int32)
            handle(flags, result, payload)
            assert result.tolist() == [0, payload]
            assert flags.tolist() == [1, payload, 1]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", *sys.argv[1:]]))
