# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A5 device goldens for automatic synchronization and buffer reuse."""

import pypto.language as pl
import pytest
from harness import st
from pypto import passes

_STRATEGIES = (passes.AutoSyncStrategy.EVENT, passes.AutoSyncStrategy.BUFID)
_PLANNERS = (passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS)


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
@st.cases(
    *[
        pytest.param(
            st.case(
                tagged_reuse,
                inputs={
                    "a": st.arange(256 * 32, dtype=pl.FP32, shape=(256, 32)),
                    "out": st.full((256, 32), -777.0, pl.FP32),
                },
                name=f"tagged_reuse_{strategy.name.lower()}_{planner.name.lower()}",
                golden=lambda t: t["a"] + 1.0,
                rtol=0,
                atol=0,
            ),
            marks=pytest.mark.compile(sync_strategy=strategy, memory_planner=planner),
        )
        for strategy in _STRATEGIES
        for planner in _PLANNERS
    ]
)
def test_tagged_loop_reuse_on_a5(case_run: st.CaseRun) -> None:
    """Eight tile generations across buffer reuse must never read stale storage."""
    case_run.assert_passed()
    assert case_run.work_dir is not None

    # Both policies can compute this golden correctly. Check the generated kernel
    # so a compiler that silently falls back to EVENT cannot pass the BUFID case.
    cpp_paths = sorted((case_run.work_dir / "ptoas").glob("*.cpp"))
    if case_run.config is not None and case_run.config.codegen_only and not cpp_paths:
        return
    emitted = "\n".join(path.read_text() for path in cpp_paths)
    assert emitted
    uses_bufid = case_run.case.name.startswith("tagged_reuse_bufid_")
    assert ("get_buf(" in emitted) == uses_bufid
    assert ("rls_buf(" in emitted) == uses_bufid


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
