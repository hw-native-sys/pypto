# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU compilation regression for outer scalar FIFO captures in pipeline loops (#3130)."""

import functools

import pypto.language as pl
import pytest
from harness import st


@pl.jit.inline(auto_scope=False)
def conditional_offset(step: pl.Scalar[pl.INDEX]):
    if step % 2 == 0:
        offset = pl.yield_(pl.cast(0, pl.INDEX))
    else:
        offset = pl.yield_(pl.cast(16, pl.INDEX))
    return offset


@pl.jit.inline(auto_scope=False)
def direct_offset(step: pl.Scalar[pl.INDEX]):
    return step % 2 * 16


def make_entry(offset_for_step):
    @pl.jit(auto_scope=False)
    def entry(
        x: pl.Tensor[[32, 128], pl.BF16],
        weight: pl.Tensor[[128, 32], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
        marks: pl.Out[pl.Tensor[[2, 16], pl.INT32]],
    ):
        with pl.spmd(1):
            worker = pl.tile.get_block_idx()
            for _query, (previous, recent) in pl.range(
                worker,
                2,
                init_values=(pl.cast(0, pl.INDEX), pl.cast(0, pl.INDEX)),
            ):
                for step, (old, new) in pl.range(3, init_values=(previous, recent)):
                    source = offset_for_step(step)
                    if step < 2:
                        saved = pl.yield_(source)
                    else:
                        saved = pl.yield_(new)
                    if step >= 1:
                        for chunk in pl.pipeline(2, stage=2):
                            lhs = pl.load(x, [old, chunk * 64], [16, 64], target_memory=pl.MemorySpace.Mat)
                            rhs = pl.load(weight, [chunk * 64, 0], [64, 32], target_memory=pl.MemorySpace.Mat)
                            product = pl.matmul(lhs, rhs, out_dtype=pl.FP32)
                            pl.store(product, [0, 0], out)
                    old_done, new_done = pl.yield_(new, saved)
                _previous_done, _recent_done = pl.yield_(old_done, new_done)
            for lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                marker = pl.tile.full([1, 16], dtype=pl.INT32, value=1)
                pl.store(marker, [lane, 0], marks)
        return out, marks

    return entry


def make_entry_no_pipeline(offset_for_step):
    @pl.jit(auto_scope=False)
    def entry(
        x: pl.Tensor[[32, 128], pl.BF16],
        weight: pl.Tensor[[128, 32], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
        marks: pl.Out[pl.Tensor[[2, 16], pl.INT32]],
    ):
        with pl.spmd(1):
            worker = pl.tile.get_block_idx()
            for _query, (previous, recent) in pl.range(
                worker, 2, init_values=(pl.cast(0, pl.INDEX), pl.cast(0, pl.INDEX))
            ):
                for step, (old, new) in pl.range(3, init_values=(previous, recent)):
                    source = offset_for_step(step)
                    if step < 2:
                        saved = pl.yield_(source)
                    else:
                        saved = pl.yield_(new)
                    if step >= 1:
                        for chunk in pl.range(2):
                            lhs = pl.load(x, [old, chunk * 64], [16, 64], target_memory=pl.MemorySpace.Mat)
                            rhs = pl.load(weight, [chunk * 64, 0], [64, 32], target_memory=pl.MemorySpace.Mat)
                            product = pl.matmul(lhs, rhs, out_dtype=pl.FP32)
                            pl.store(product, [0, 0], out)
                    (old_done, new_done) = pl.yield_(new, saved)
                (_previous_done, _recent_done) = pl.yield_(old_done, new_done)
            for lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                marker = pl.tile.full([1, 16], dtype=pl.INT32, value=1)
                pl.store(marker, [lane, 0], marks)
        return (out, marks)

    return entry


@pytest.mark.platforms(
    "a2a3",
    "a2a3sim",
    reason="Ascend910 SPMD + split_aiv pipeline compilation regression (#3130)",
)
@pytest.mark.stages("compile")
@pytest.mark.compile(memory_planner="pypto", codegen_only=True, dump_passes=True)
@st.cases(
    *(
        pytest.param(
            st.case(
                functools.partial(factory, offset),
                name=f"fifo_offset_{offset_name}_{factory_name}",
            ),
            id=f"{offset_name}-{factory_name}",
        )
        for offset_name, offset in (("conditional", conditional_offset), ("direct", direct_offset))
        for factory_name, factory in (("pipeline", make_entry), ("range", make_entry_no_pipeline))
    )
)
def test_fifo_offset_compiles(case_run: st.CaseRun) -> None:
    # Repeated stores only exercise compilation; this kernel is never executed.
    case_run.assert_passed()
    assert case_run.work_dir is not None
    assert list(case_run.work_dir.rglob("*.pto"))
    dumps = list(case_run.work_dir.rglob("*after_LowerPipelineLoops*.py"))
    assert dumps
    assert all("__FREE_VAR" not in path.read_text(encoding="utf-8") for path in dumps)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
