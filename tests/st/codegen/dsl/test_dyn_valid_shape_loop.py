# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Lowering smoke tests for the per-block loop + if/else valid_shape idiom.

``dyn_valid_shape_loop`` reads ``[n_blocks, last_valid_len, block_size]`` from
a config tensor and loops over blocks, selecting the partial valid length on
the last iteration.  All three values are runtime reads, so the loop lowers to
an ``scf.for`` with a runtime trip count and the per-iteration ``if``/``else``
to an ``scf.if`` nested inside it -- the ragged-tail idiom used by the
paged-attention kernels.

The cases below vary the config the single specialization runs with:

  * ragged tail: last block partial (``last_valid_len < block_size``)
  * uniform: every block full (``last_valid_len == block_size``), so the
    per-iteration fillpad is a no-op
"""

import pypto.language as pl
import pytest
import torch
from examples.kernels.dyn_valid_shape import BLOCK_COL, N_ROW, dyn_valid_shape_loop
from harness import st

# sij_buf holds N_ROW rows = 2 blocks of Q_TILE.
N_BLOCKS = 2


def _ragged_tail_cfg() -> torch.Tensor:
    return torch.tensor([N_BLOCKS, 48, BLOCK_COL], dtype=torch.int64)


def _uniform_blocks_cfg() -> torch.Tensor:
    return torch.tensor([N_BLOCKS, BLOCK_COL, BLOCK_COL], dtype=torch.int64)


@pytest.mark.stages("compile")
@pytest.mark.compile(codegen_only=True)
@st.cases(
    st.case(
        dyn_valid_shape_loop,
        inputs={
            "sij_buf": st.zeros((N_ROW, BLOCK_COL), pl.FP32),
            "cfg": st.tensor((3,), pl.INT64, init=_ragged_tail_cfg),
            "output": st.zeros((N_ROW, BLOCK_COL), pl.FP32),
        },
        name="dyn_valid_shape_loop_ragged_tail",
    ),
)
def test_ragged_tail(case_run: st.CaseRun) -> None:
    """Last block partial (48) -- the if/else takes its ``is_last`` branch."""
    case_run.assert_passed()
    assert case_run.work_dir is not None
    assert sorted(case_run.work_dir.rglob("*.pto")), f"expected emitted .pto under {case_run.work_dir}"


@pytest.mark.stages("compile")
@pytest.mark.compile(codegen_only=True)
@st.cases(
    st.case(
        dyn_valid_shape_loop,
        inputs={
            "sij_buf": st.zeros((N_ROW, BLOCK_COL), pl.FP32),
            "cfg": st.tensor((3,), pl.INT64, init=_uniform_blocks_cfg),
            "output": st.zeros((N_ROW, BLOCK_COL), pl.FP32),
        },
        name="dyn_valid_shape_loop_uniform_blocks",
    ),
)
def test_uniform_blocks(case_run: st.CaseRun) -> None:
    """Every block full (= BLOCK_COL) -- fillpad is a no-op on all iterations."""
    case_run.assert_passed()
    assert case_run.work_dir is not None
    assert sorted(case_run.work_dir.rglob("*.pto")), f"expected emitted .pto under {case_run.work_dir}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
