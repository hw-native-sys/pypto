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
from harness import st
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
        out_f: pl.Tensor[[128, 128], pl.FP32] = self.chip_orch(a, b, f, worker=0)
        return out_f


@pl.jit.host
def staged_add(
    x: pl.Tensor[[128, 128], pl.FP32],
    y: pl.Tensor[[128, 128], pl.FP32],
    out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
):
    tmp = pl.create_tensor([128, 128], dtype=pl.FP32)
    tmp = pl.assemble(tmp, x, [0, 0])
    with pl.at(level=pl.Level.CHIP, role=pl.Role.Orchestrator, worker=0):
        with pl.at(level=pl.Level.CORE_GROUP):
            value = pl.add(tmp, y)
            pl.assemble(out, value, [0, 0])


class TestL3RingSizing:
    @pytest.mark.platforms("a2a3sim", reason="Exercise the Simpler HOST heap boundary on the CPU simulator")
    @pytest.mark.stages("compile")
    @st.cases(st.case(staged_add, name="l3_host_heap"))
    def test_host_heap_capacity(self, case_run):
        """The 64 KiB HOST intermediate must fit even when the CHIP rings use defaults."""
        compiled = case_run.compiled
        x, y, out = [torch.full((128, 128), v).share_memory_() for v in (2.0, 3.0, 0.0)]
        size = x.numel() * x.element_size()
        with pytest.raises(RuntimeError, match="requested allocation exceeds per-ring heap size"):
            compiled(x, y, out, config=RunConfig(l3_heap_ring_size=size // 2))

        with compiled.prepare(config=RunConfig(l3_heap_ring_size=size)) as rt:
            for value in (2.0, 4.0):
                x.fill_(value)
                rt(x, y, out)
                torch.testing.assert_close(out, x + y)

    @pytest.mark.compile(num_sub_workers=0)
    @pytest.mark.stages("compile")
    @st.cases(st.case(L3AddProgram, name="l3_ring_sizing_add"))
    def test_prepared_worker_keeps_ring_capacities(self, case_run, test_config):
        """Inherit or repeat startup capacities and reject a change before dispatch."""
        compiled = case_run.compiled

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
