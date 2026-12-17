# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Verify L3 ring capacities set at Worker startup across repeated dispatches."""

import sys

import pypto.language as pl
import pytest
import torch
from pypto import ir
from pypto.ir import DistributedConfig
from pypto.runtime import RunConfig


@pl.program
class L3AddProgram:
    """L3: HOST orch → CHIP worker (``f = a + b``)."""

    @pl.function(type=pl.FunctionType.InCore)
    def tile_add(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        b: pl.Tensor[[128, 128], pl.FP32],
        f: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        tile_a = pl.load(a, [0, 0], [128, 128])
        tile_b = pl.load(b, [0, 0], [128, 128])
        tile_f = pl.add(tile_a, tile_b)
        return pl.store(tile_f, [0, 0], f)

    @pl.function(type=pl.FunctionType.Orchestration)
    def chip_orch(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        b: pl.Tensor[[128, 128], pl.FP32],
        f: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        out_f = self.tile_add(a, b, f)
        return out_f

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host_orch(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        b: pl.Tensor[[128, 128], pl.FP32],
        f: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        out_f: pl.Tensor[[128, 128], pl.FP32] = self.chip_orch(a, b, f)
        return out_f


class TestL3RingSizing:
    def test_prepared_worker_keeps_ring_capacities(self, test_config, device_ids):
        """Inherit or repeat startup capacities and reject a change before dispatch."""
        if not device_ids:
            pytest.skip("L3 ring sizing test needs at least one device")

        compiled = ir.compile(
            L3AddProgram,
            platform=test_config.platform,
            distributed_config=DistributedConfig(
                device_ids=device_ids[:1],
                num_sub_workers=0,
            ),
        )

        rc = RunConfig(
            platform=test_config.platform,
            ring_task_window=64,
            ring_heap=8 * 1024 * 1024,
            ring_dep_pool=256,
        )

        # Shared-memory host buffers MUST be allocated before prepare() so the
        # forked chip worker inherits their mappings; per-call IO is reused in
        # place across dispatches.
        host_a = torch.zeros((128, 128), dtype=torch.float32).share_memory_()
        host_b = torch.zeros((128, 128), dtype=torch.float32).share_memory_()
        host_out = torch.zeros((128, 128), dtype=torch.float32).share_memory_()

        with compiled.prepare(rc) as rt:
            with pytest.raises(ValueError, match="ring_task_window"):
                rt(host_a, host_b, host_out, config=RunConfig(ring_task_window=128))

            for a_val, b_val, config in ((2.0, 3.0, rc), (7.0, 4.0, None)):
                host_a.fill_(a_val)
                host_b.fill_(b_val)
                host_out.zero_()
                rt(host_a, host_b, host_out, config=config)

                expected = torch.full((128, 128), a_val + b_val, dtype=torch.float32)
                torch.testing.assert_close(host_out, expected, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__, "-v", *sys.argv[1:]])
