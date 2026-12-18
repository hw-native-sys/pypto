# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""End-to-end test for orchestration function lowering.

This test verifies the lowering pipeline for an orchestration program
implementing the formula: f = (a + b + 1)(a + b + 2)

Task Graph:
  task0: c = a + b          (kernel_add)
  task1: d = c + 1          (kernel_add_scalar)
  task2: e = c + 2          (kernel_add_scalar)
  task3: f = d * e          (kernel_mul)

Dependencies: t0->t1, t0->t2, t1->t3, t2->t3

The JIT entry is imported from examples/models/vector_dag.py to keep a single
source of truth and ensure examples are guarded by tests.
"""

import pypto.language as pl
import pytest
from examples.orchestration.vector_dag import example_orch
from harness import st


@pytest.mark.stages("compile")
@pytest.mark.compile(codegen_only=True)
@st.cases(
    st.case(
        example_orch,
        inputs={
            "a": st.full((16, 16), 2.0, pl.FP32),
            "b": st.full((16, 16), 3.0, pl.FP32),
            "f_result": st.zeros((16, 16), pl.FP32),
        },
        name="add_mul_orch",
    ),
)
def test_add_mul_orch_lowering(case_run: st.CaseRun) -> None:
    """Test orchestration lowering and codegen through the pass pipeline.

    Verifies that:
    - JIT entry compiles successfully through Stage 1 passes and codegen
    - Emitted artifacts contain 1 Orchestration C++ file and 3 outlined AIV kernels
    """
    case_run.assert_passed()
    assert case_run.work_dir is not None

    orch_files = sorted((case_run.work_dir / "orchestration").glob("*.cpp"))
    aiv_files = sorted((case_run.work_dir / "kernels" / "aiv").glob("*"))
    pto_files = sorted(case_run.work_dir.rglob("*.pto"))
    assert len(orch_files) == 1, f"expected 1 Orchestration .cpp, got {orch_files}"
    assert len(aiv_files) == 3, f"expected 3 AIV kernel files, got {aiv_files}"
    assert len(pto_files) == 3, f"expected 3 emitted .pto files, got {pto_files}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
