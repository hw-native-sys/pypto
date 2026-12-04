# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A5 device goldens for automatic synchronization and buffer reuse."""

from dataclasses import replace

import pypto.language as pl
import pytest
import torch
from pypto import passes
from pypto.backend import BackendType
from pypto.runtime import ExecutionMode


@pl.jit
def tagged_reuse(
    a: pl.Tensor[[256, 32], pl.FP32],
    out: pl.Out[pl.Tensor[[256, 32], pl.FP32]],
) -> pl.Tensor[[256, 32], pl.FP32]:
    with pl.at(level=pl.Level.CORE_GROUP):
        for row in pl.range(0, 256, 32):
            x = pl.load(a, [row, 0], [32, 32])
            alias = pl.reshape(x, [16, 64])
            y = pl.add(alias, 1.0)
            result = pl.reshape(y, [32, 32])
            pl.store(result, [row, 0], out)
    return out


@pytest.mark.platforms("a5")
@pytest.mark.parametrize("strategy", [passes.AutoSyncStrategy.EVENT, passes.AutoSyncStrategy.BUFID])
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
def test_tagged_loop_reuse_on_a5(test_config, tmp_path, strategy, planner):
    """Eight tile generations and four dispatch tags must never read stale storage."""
    artifact_dir = tmp_path / f"{strategy.name}_{planner.name}"
    config = replace(
        test_config,
        backend_type=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        save_kernels_dir=str(artifact_dir),
        sync_strategy=strategy,
        memory_planner=planner,
    )
    compiled = tagged_reuse.compile(config=config)
    # Both policies can compute this golden correctly. Check the generated kernel
    # so a compiler that silently falls back to EVENT cannot pass the BUFID case.
    emitted = "\n".join(path.read_text() for path in (artifact_dir / "ptoas").glob("*.cpp"))
    assert emitted
    uses_bufid = strategy == passes.AutoSyncStrategy.BUFID
    assert ("get_buf(" in emitted) == uses_bufid
    assert ("rls_buf(" in emitted) == uses_bufid
    if config.codegen_only:
        return

    for tag in range(4):
        # Distinct, exactly representable integers label every tile and dispatch.
        a = torch.arange(256 * 32, dtype=torch.float32).reshape(256, 32) + tag * 65536
        out = torch.full_like(a, -777)
        expected = a + 1.0
        compiled(a, out, config=config)
        torch.testing.assert_close(
            out,
            expected,
            rtol=0,
            atol=0,
            msg=f"stale tile data: strategy={strategy.name}, planner={planner.name}, dispatch={tag}",
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
